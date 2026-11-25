"""Verify VisionWrapper parity against native PyTorch EmbeddingGemma2Model.

Checks:
1. Standalone VisionWrapper vs. `model.get_image_features(...)` across v70, v140, v280
   budgets and multiple aspect ratios (square, wide, tall, small).
2. End-to-end `VisionWrapper -> BackboneWrapper` vs. native `model(...)` on a single image
   and a multi-image sequence.

Usage:
    uv run python -m vision.verify_pytorch
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor

from backbone.verify_pytorch import reference_pool_and_norm
from backbone.wrapper import BackboneWrapper
from common.checkpoint import load_model, load_tokenizer, resolve_checkpoint
from common.parity import compare_embeddings
from vision.wrapper import VisionWrapper


def make_synthetic_image(width: int, height: int, seed: int) -> Image.Image:
    """Create a deterministic structured RGB image (gradients + shapes) for reproducible tests."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 255, width, dtype=np.float32)[None, :]
    y = np.linspace(0, 255, height, dtype=np.float32)[:, None]
    r = (0.6 * x + 0.4 * y) % 256
    g = (0.3 * x + 0.7 * (255 - y)) % 256
    b = rng.integers(0, 256, size=(height, width), dtype=np.uint8).astype(np.float32) * 0.25 + 0.75 * (
        (x + y) * 0.5 % 256
    )
    arr = np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def main() -> None:
    print("Loading EmbeddingGemma 2 (backbone + vision) in F32...")
    ckpt = resolve_checkpoint()
    model = load_model(dtype=torch.float32, load_vision=True, load_audio=False, attn_implementation="eager")
    image_processor = AutoImageProcessor.from_pretrained(ckpt, local_files_only=True)
    tokenizer = load_tokenizer()
    backbone = BackboneWrapper(model).eval()

    all_passed = True

    print("\n=== 1. Standalone VisionWrapper vs. model.get_image_features ===")
    test_cases = [
        (70, (512, 512), 101),
        (70, (800, 300), 102),
        (140, (512, 512), 201),
        (140, (200, 600), 202),
        (280, (512, 512), 301),
        (280, (800, 300), 302),
        (280, (96, 96), 303),
    ]

    wrappers = {budget: VisionWrapper(model, output_length=budget).eval() for budget in (70, 140, 280)}

    with torch.no_grad():
        for budget, (w, h), seed in test_cases:
            img = make_synthetic_image(w, h, seed)
            proc = image_processor(images=img, max_soft_tokens=budget, return_tensors="pt")
            pv = proc["pixel_values"]
            pos = proc["image_position_ids"]
            valid_patches = int((pos != -1).all(dim=-1).sum().item())
            valid_tokens = valid_patches // 9

            ref = model.get_image_features(pixel_values=pv, image_position_ids=pos).pooler_output[0]
            cand_full = wrappers[budget](pv, pos.to(torch.int32))
            cand = cand_full[0, :valid_tokens, :]
            pad_max = float(cand_full[0, valid_tokens:, :].abs().max().item()) if valid_tokens < budget else 0.0

            res = compare_embeddings(f"v{budget}_{w}x{h} (toks={valid_tokens})", ref.numpy(), cand.numpy())
            print(f"  {res.format_line()}  pad_max={pad_max:.3e}")
            if res.cosine_similarity < 0.999999 or res.max_abs_error > 1e-4 or pad_max > 0.0:
                all_passed = False

    print("\n=== 2. End-to-End VisionWrapper -> BackboneWrapper vs. Native PyTorch ===")
    cfg = model.config
    boi_id = cfg.boi_token_id
    eoi_id = cfg.eoi_token_id
    img_tok_id = cfg.image_token_id

    with torch.no_grad():
        img1 = make_synthetic_image(512, 512, 401)
        img2 = make_synthetic_image(800, 300, 402)
        proc1 = image_processor(images=img1, max_soft_tokens=280, return_tensors="pt")
        proc2 = image_processor(images=img2, max_soft_tokens=140, return_tensors="pt")
        n1 = int((proc1["image_position_ids"] != -1).all(dim=-1).sum().item()) // 9
        n2 = int((proc2["image_position_ids"] != -1).all(dim=-1).sum().item()) // 9

        # Build sequence: <bos> prompt <boi> <img*n1> <eoi> text <boi> <img*n2> <eoi>
        prefix = tokenizer("task: search result | query: Compare these two scenes: ", add_special_tokens=True)["input_ids"]
        mid = tokenizer(" and ", add_special_tokens=False)["input_ids"]
        seq_ids = prefix + [boi_id] + [img_tok_id] * n1 + [eoi_id] + mid + [boi_id] + [img_tok_id] * n2 + [eoi_id]
        seq_len = 512
        pad_id = cfg.text_config.pad_token_id
        padded_ids = seq_ids + [pad_id] * (seq_len - len(seq_ids))
        attn_mask = [1] * len(seq_ids) + [0] * (seq_len - len(seq_ids))

        input_ids_t = torch.tensor([padded_ids], dtype=torch.int32)
        attn_mask_t = torch.tensor([attn_mask], dtype=torch.int32)

        # Native reference: get_image_features for each image, fuse into language_model
        ref_f1 = model.get_image_features(
            pixel_values=proc1["pixel_values"], image_position_ids=proc1["image_position_ids"]
        ).pooler_output[0]
        ref_f2 = model.get_image_features(
            pixel_values=proc2["pixel_values"], image_position_ids=proc2["image_position_ids"]
        ).pooler_output[0]
        ref_media = torch.cat([ref_f1, ref_f2], dim=0)
        img_mask_1d = input_ids_t == img_tok_id
        llm_ids = torch.where(img_mask_1d, pad_id, input_ids_t.long())
        ref_inputs_embeds = model.get_input_embeddings()(llm_ids)
        ref_inputs_embeds = ref_inputs_embeds.masked_scatter(
            img_mask_1d.unsqueeze(-1).expand_as(ref_inputs_embeds), ref_media
        )
        ref_raw = model(inputs_embeds=ref_inputs_embeds, attention_mask=attn_mask_t.long())
        ref_out = reference_pool_and_norm(ref_raw.last_hidden_state, attn_mask_t)

        # Modular wrapper pipeline
        cand_f1 = wrappers[280](proc1["pixel_values"], proc1["image_position_ids"].to(torch.int32))[0, :n1, :]
        cand_f2 = wrappers[140](proc2["pixel_values"], proc2["image_position_ids"].to(torch.int32))[0, :n2, :]
        media_buf = torch.zeros((1, seq_len, cfg.text_config.hidden_size), dtype=torch.float32)
        media_buf[0, : n1 + n2, :] = torch.cat([cand_f1, cand_f2], dim=0)
        cand_out = backbone(input_ids_t, attn_mask_t, media_buf)

        res = compare_embeddings(f"multi_image_e2e (n1={n1}, n2={n2})", ref_out.numpy(), cand_out.numpy())
        print(f"  {res.format_line()}")
        if res.cosine_similarity < 0.999999 or res.max_abs_error > 1e-4:
            all_passed = False

    if not all_passed:
        raise SystemExit("PyTorch parity verification FAILED.")
    print("\nAll VisionWrapper PyTorch parity checks PASSED.")


if __name__ == "__main__":
    main()
