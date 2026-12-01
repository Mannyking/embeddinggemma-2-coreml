# EmbeddingGemma 2 Core ML — Context & Quirks Log

High-signal log of architectural pivots, non-obvious Core ML / `transformers` gotchas, and verified baselines for handoff across sessions. For the original 3-model modular blueprint, see `ARCHITECTURE_INSIGHTS.md`.

---

## Current Status

- **Checkpoint:** `google/embeddinggemma-2` cached globally in `~/.cache/huggingface/hub` (loaded offline via `common/checkpoint.py` with `local_files_only=True`).
- **Environment:** Python 3.12 (`uv`), `torch==2.15.0`, `transformers==5.24.0`, `coremltools==9.0`.
- **Commit style:** Documented in `.agents/rules/commit-style.md` (both `ARCHITECTURE_INSIGHTS.md` and `.agents/rules/commit-style.md` are locally excluded in `.git/info/exclude`).
- **Milestone 1 (Standalone Shared Backbone — 270M):** **Complete & committed (`e276049`).**
  - Export: `uv run python -m backbone.export` → `models/backbone_fp16.mlpackage` (**521 MB**, 5 static functions sharing one deduplicated FP16 weight file: `s128`, `s512`, `s2048`, `s4096`, `s8192`).
  - Precompile: `xcrun coremlcompiler compile models/backbone_fp16.mlpackage models/` → `models/backbone_fp16.mlmodelc` (**521 MB**).
  - Verify (isolated per-tier subprocesses): `uv run python -m backbone.verify_coreml --model models/backbone_fp16.mlmodelc`.
- **Milestone 2 (Standalone Vision Encoder — 167.8M):** **Complete & committed (`d20a76a`, `a42850a`).**
  - Wrapper & PyTorch parity committed (`d20a76a`): `uv run python -m vision.verify_pytorch` (`0.000e+00` standalone max error across `v70`/`v140`/`v280`, `4.47e-08` E2E multi-image).
  - Export: `uv run python -m vision.export` → `models/vision_fp16.mlpackage` (**329 MB**, 3 weight-sharing static functions: `v70`, `v140`, `v280`, default `v280`).
  - Precompile: `xcrun coremlcompiler compile models/vision_fp16.mlpackage models/` → `models/vision_fp16.mlmodelc` (**329 MB**).
  - Verify (isolated per-tier subprocesses + `MLComputePlan` + E2E): `uv run python -m vision.verify_coreml --model models/vision_fp16.mlmodelc --backbone models/backbone_fp16.mlmodelc --compare-cu`.
- **Milestone 3 (Standalone Audio Encoder — 305.6M):** **Complete & committed (`e0110d7`, `37babc3`, `a9e510d`).**
  - Wrapper & PyTorch parity (`e0110d7`): `uv run python -m audio.verify_pytorch` (`1.000000` cosine across `a8`/`a16`/`a30` from `1.5 s` to `30.0 s`, `2.35e-07` E2E `Audio → Backbone`).
  - Export (`37babc3`): `uv run python -m audio.export` → `models/audio_fp16.mlpackage` (**561 MB**, 3 weight-sharing 48-frame-aligned static functions: `a8` = `816` frames / `204` tokens, `a16` = `1632` / `408`, `a30` = `3024` / `756`, default `a8`).
  - Precompile: `xcrun coremlcompiler compile models/audio_fp16.mlpackage models/` → `models/audio_fp16.mlmodelc` (**561 MB**).
  - Verify (isolated per-tier subprocesses + `MLComputePlan` + E2E): `uv run python -m audio.verify_coreml --model models/audio_fp16.mlmodelc --backbone models/backbone_fp16.mlmodelc`.
- **Milestone 4 (Unified End-to-End `pipeline/`):** **Complete & committed (`371d6d1`).**
  - Modules: `pipeline/inputs.py` (typed items, official `TASK_PROMPTS`, Matryoshka truncation), `pipeline/preprocess.py` (tokenizer, Pillow image/frame patching, `ffmpeg`/`ffprobe` video + audio decoding, >30 s audio auto-chunking, automatic tier selection), `pipeline/runner.py` (`EmbeddingPipeline` with bounded LRU cache + CLI), `pipeline/verify_pipeline.py` (isolated Core ML vs. PyTorch F32 tri-modal suite).
  - Verify: `uv run python -m pipeline.verify_pipeline`.
- **Milestone 5 (Native Swift Package `swift/`):** **Complete & verified (uncommitted).**
  - Zero-dependency SPM package targeting `macOS 15+` / `iOS 18+` (`CoreML`, `Accelerate`, `AVFoundation`, `CoreGraphics`, `ImageIO`).
  - Library (`EmbeddingGemma2`): `GemmaTokenizer` (100% exact BPE + byte-fallback parity on `tokenizer.json`), `VisionPreprocessor` (`vImage` + `AVAssetImageGenerator`), `AudioPreprocessor` (`AVAssetReader` + `vDSP` 512-pt RFFT + 128-bin HTK mel + >30 s chunking), `MultimodalPreprocessor`, `EmbeddingPipeline` (`MLModelConfiguration.functionName` + bounded LRU cache).
  - CLI (`embeddinggemma-cli`) & XCTest parity suite (`swift test --package-path swift` against Python golden fixtures from `swift/export_golden_fixtures.py`): `text_only_query = 1.000000`, `text_plus_audio = 0.999996`, `image_wide_v140 = 0.999118`, `text_plus_image = 0.998994`, `trimodal = 0.998840`, plus native `AVFoundation` `.mp4` video + audio test.

### Verified Milestone 1 Baseline (`models/backbone_fp16.mlmodelc`, `ALL` compute units)

| Tier | Real Tokens | Load Time | Latency | Isolated Peak RSS | Cosine vs. PyTorch F32 | Max Abs Error |
|---|---|---|---|---|---|---|
| `s128` | `20` | `3.56 s` | `9.6 ms` | `4.14 GiB` | `1.000000` | `1.72e-04` |
| `s512` | `20` | `3.46 s` | `15.2 ms` | `4.13 GiB` | `1.000000` | `1.75e-04` |
| `s512` (mixed) | `380` media + text | `0.35 s` *(warm)* | `11.0 ms` | `4.06 GiB` | `0.999984` | `8.39e-04` |
| `s2048` | `1,774` | `3.51 s` | `57.3 ms` | `4.14 GiB` | `1.000000` | `2.03e-04` |
| `s4096` | `3,641` | `3.87 s` | `158.0 ms` | `4.15 GiB` | `1.000000` | `9.76e-05` |
| `s8192` | `7,413` | `3.69 s` | `512.4 ms` | `4.17 GiB` | `1.000000` | `1.03e-04` |

### Verified Milestone 2 Baseline (`models/vision_fp16.mlmodelc`, `ALL` compute units)

| Tier | Input Size (Valid Tokens) | Warm Load | Latency | Isolated Peak RSS | Cosine vs. PyTorch F32 | Pad Max |
|---|---|---|---|---|---|---|
| `v70` | `512×512` (`64`) | `0.43 s` *(cold `1.58 s`)* | `12.0 ms` | `3.92 GiB` | `0.999987` | `0.00` |
| `v140` | `512×512` (`121`) | `0.46 s` *(cold `1.54 s`)* | `24.4 ms` | `3.93 GiB` | `0.999989` | `0.00` |
| `v140` | `200×600` (`120`) | `0.21 s` | `23.9 ms` | `3.93 GiB` | `0.999993` | `0.00` |
| `v280` | `512×512` (`256`) | `0.42 s` *(cold `1.55 s`)* | `53.5 ms` | `3.94 GiB` | `0.999991` | `0.00` |
| `v280` | `800×300` (`270`) | `0.22 s` | `53.5 ms` | `3.94 GiB` | `0.999993` | `0.00` |

**End-to-End Core ML `Vision (.mlmodelc) → Backbone (.mlmodelc)` vs. PyTorch F32:**
- `single_image_v280_s512`: `cos = 0.999984`, `max_err = 6.98e-04` (`7.57 GiB` RSS with both resident)
- `multi_image_v280_v140_s512`: `cos = 0.999999`, `max_err = 1.97e-04` (`10.68 GiB` RSS with 3 functions resident)
- `video_4frames_v140_s2048`: `cos = 0.999999`, `max_err = 2.05e-04` (`7.56 GiB` RSS with both resident)

### Verified Milestone 3 Baseline (`models/audio_fp16.mlmodelc`, `ALL` compute units)

| Tier | Clip (Valid Tokens) | Warm Load *(Cold)* | Latency | Isolated Peak RSS | Cosine vs. PyTorch F32 | Pad Max |
|---|---|---|---|---|---|---|
| `a8` | `1.5 s` (`38`) | — *(1.83 s)* | `22.3 ms` | `5.30 GiB` | `0.999989` | `0.00` |
| `a8` | `8.0 s` (`200`) | `0.24 s` | `15.4 ms` | `5.26 GiB` | `0.999985` | `0.00` |
| `a16` | `12.0 s` (`300`) | — *(1.77 s)* | `24.9 ms` | `5.30 GiB` | `0.999987` | `0.00` |
| `a16` | `16.0 s` (`400`) | `0.24 s` | `19.4 ms` | `5.26 GiB` | `0.999975` | `0.00` |
| `a30` | `25.0 s` (`625`) | — *(1.79 s)* | `29.4 ms` | `5.31 GiB` | `0.999867` | `0.00` |
| `a30` | `30.0 s` (`750`) | `0.24 s` | `25.5 ms` | `5.27 GiB` | `0.999949` | `0.00` |

**End-to-End Core ML `Audio (.mlmodelc) → Backbone (.mlmodelc)` vs. PyTorch F32:**
- `single_audio_a8_s512` (`4.0 s`): `cos = 0.999999`, `max_err = 2.30e-04` (`8.90 GiB` RSS)
- `single_audio_a30_s2048` (`25.0 s`): `cos = 0.999990`, `max_err = 5.46e-04` (`8.91 GiB` RSS)
- `multi_audio_a8_a16_s2048` (`3.0 s` + `12.0 s`): `cos = 0.999996`, `max_err = 2.98e-04` (`13.69 GiB` RSS with 3 functions resident)

### Verified Unified `pipeline/` Baseline (`ALL` compute units, isolated subprocesses)

| Scenario | Backbone Tier (Tokens) | Total (Cold Load + Predict) | Peak RSS | Cosine vs. PyTorch F32 | Max Abs Error |
|---|---|---|---|---|---|
| `text_only_query_s128` (+ Matryoshka `512/256/128`) | `s128` (`19`) | `1,046 ms` | `4.34 GiB` | `1.000000` | `1.07e-04` |
| `text_plus_image_v280_s512` | `s512` (`272`) | `2,458 ms` | `7.85 GiB` | `0.999998` | `2.67e-04` |
| `text_plus_audio_a8_s512` (`5.0 s`) | `s512` (`142`) | `2,307 ms` | `9.18 GiB` | `0.999991` | `5.08e-04` |
| `long_audio_38s_chunked_s2048` (`a30` + `a8`) | `s2048` (`965`) | `3,877 ms` | `13.61 GiB` | `0.999998` | `2.41e-04` |
| `mp4_video_with_audio_ffmpeg_s2048` (`3 s .mp4`, 3× `v140` + `a8`) | `s512` (`491`) | `2,836 ms` | `12.69 GiB` | `0.999998` | `2.06e-04` |
| `trimodal_interleaved_s2048` (`Text + Img + Aud + Vid`) | `s2048` (`653`) | `3,118 ms` | `12.70 GiB` | `0.999998` | `2.11e-04` |
| `trimodal_low_memory_s2048` (`low_memory=True`, `resident=1`) | `s2048` (`653`) | `3,040 ms` | `12.70 GiB` | `0.999998` | `2.11e-04` |

> Note on `low_memory=True`: Dropping `CompiledMLModel` Python handles + `gc.collect()` keeps `resident=1`, but Core ML / Metal retains its in-process buffer pool across loads in the same process, so `ru_maxrss` remains `12.70 GiB`. True sub-6 GiB tri-modal ceilings require separate worker processes or Swift `autoreleasepool` / XPC isolation.

---

## Quirks, Pivots & Non-Obvious Gotchas

### 1. Pivot: `EnumeratedShapes` → iOS 18 Multifunction `.mlpackage`
- **What broke:** `ct.EnumeratedShapes` with buckets up to `8192` forced Core ML onto the CPU (`15,036 ms` for 512 tokens), spiked load RSS to **18.74 GiB** (pre-planning `8192 × 8192` dense attention buffers), and segfaulted (exit 139) on `2048`. (Also note: on iOS 18+, `EnumeratedShapes` requires every enumerated input to have the exact same number of shapes.)
- **What worked:** Exporting each sequence length as a strictly static function (`s128`–`s8192`) and merging via `ct.utils.MultiFunctionDescriptor` + `ct.utils.save_multifunction` keeps execution on hardware acceleration (**~1,000× faster** at 512 tokens) while sharing one deduplicated weight file (`521 MB` total, only +2 MB over a 3-tier build).

### 2. ANE FP16 `cumsum` Saturation at `2048`
- **What broke:** Computing `pos = torch.cumsum(torch.ones_like(mask[0], int32), dim=0) - 1` worked perfectly up to `s2048` (`cos=1.000000`), then silently drifted at `s4096` (`0.9898`) and `s8192` (`0.9774`). The ANE executes `cumsum` in FP16, where `2048` (`2^11`) is the largest exact consecutive integer—so `2048 + 1 == 2048` and all positions ≥ 2048 saturate.
- **Fix:** Use static `torch.arange(seq_len, dtype=torch.int32)` per multifunction tier, and keep `"cumsum"` in FP32 in `common/precision.py` so `_fuse_media_features` stays safe if a request ever has >2,048 media tokens.

### 3. Constant-Folding Trap on the `(8192 × 8192)` Sliding-Window Mask
- **What broke:** Switching directly to plain `torch.arange(seq_len)` caused Core ML to constant-fold `abs(pos[:, None] - pos[None, :]) <= 512` into `weight.bin`, bloating `.mlpackage` from **521 MB → 649 MB** (`.mlmodelc` to **1.1 GB**), adding **+850 MB** peak RSS (`4.15 → 5.00 GiB`), and tripling cold load time (`3.5s → 11.7s`).
- **Fix:** Anchor `pos` with a runtime-zero tensor derived from `attention_mask`:
  ```python
  runtime_zero = (attention_mask[0] < 0).to(torch.int32)
  pos_runtime = pos + runtime_zero
  ```
  This keeps exact `0..8191` positions while blocking constant-folding of the `(N, N)` mask—restoring **521 MB / 3.5s load / 4.14 GiB RSS** *and* **`1.000000` cosine through `s8192`**.

### 4. FP32 Precision Policy (`common/precision.py`)
- Keeping only RMSNorm ops in FP32 left `mixed_fusion_s512` at `0.9971` and `s2048` at `0.9997`.
- Extending `fp16_with_fp32_rmsnorm()` to also keep **RoPE angle math** (`cast → mul(inv_freq) → concat → cos/sin`), **`reduce_sum`**, and **`cumsum`** in FP32 raised `mixed_fusion_s512` to **`0.999984`** (12× lower error) and `s2048`–`s8192` to **`1.000000`**.

### 5. `transformers==5.24.0` & `coremltools==9.0` Specifics
- **Heterogeneous per-layer config:** Accessing `text_config.num_key_value_heads` raises `AmbiguousGlobalPerLayerAttributeError`; read `text_config.per_layer_config[i]` instead (layers `5, 11, 17, 23` are full attention with `head_dim=512, num_kv_heads=1`; the other 20 are sliding window with `head_dim=256, num_kv_heads=2`).
- **Inclusive sliding-window boundary:** Upstream `create_bidirectional_sliding_window_mask` allows `|q - k| <= 512` (inclusive `<=`, not `<`).
- **Attention scaling = `1.0`:** Because Q, K, and V are all RMSNorm'd (`q_norm`, `k_norm`, scale-free `v_norm`), attention does **not** scale by `1/√d`.
- **MIL op constraints:** `coremltools 9.0` has no converter for Python bitwise `|`, `&`, `~` (use `torch.logical_*`) and fails on `aten::Int` emitted by dynamic `.shape` unpacks (use static-rank `-1` reshapes and pass Python `int` constants like `head_dim // 2`).
- **Tokenizer vs. Processor:** `AutoProcessor` triggers `EmbeddingGemma2VideoProcessor`, which requires `torchvision` (not yet installed). Use `common.checkpoint.load_tokenizer()` for text and `AutoImageProcessor.from_pretrained(ckpt)` (pure-Pillow `Gemma4ImageProcessorPil`, no `torchvision` needed) for images/frames.
- **Core ML hardware execution:** Running `MLModel` / `CompiledMLModel` predict requires non-sandboxed execution on macOS so Core ML can reach ANE/Metal (`IOSurfaceSharedEventAddEventListener`). Always benchmark tiers in isolated Core ML-only subprocesses (`backbone/verify_coreml.py`, `vision/verify_coreml.py`) so PyTorch F32 and prior loaded functions do not inflate `ru_maxrss`.

### 6. `MLComputePlan` Placement (100% Metal GPU Across All Three Models)
- Inspecting all three compiled multifunction models with `MLComputePlan.load_from_path(..., compute_units=ALL)` showed **`2,812 / 2,812` ops on GPU** for Backbone (`s128`), **`1,877 / 1,877` ops on GPU** for Vision (`v280`), and **`1,928 / 1,928` ops on GPU** for Audio (`a8`) — zero CPU fallbacks across the entire 744.4M split.
- Why GPU over ANE: our FP32 RMSNorm ops (`cast`, `pow`, `add`, `reduce_mean`) lack ANE support (ANE is FP16-only), so Core ML places the full graph on Metal GPU to avoid hundreds of ANE↔CPU handoffs.
- `CPU_AND_NE` currently throws `"This MLModel doesn't support the multi-function description sytnax"` on multifunction `.mlmodelc` bundles.

### 7. Audio Encoder Specifics
- **Strict `< 12` local sliding window:** Unlike the Backbone's inclusive `<= 512` sliding window, `Gemma4AudioModel`'s `sliding_window_mask_function((12, 0))` uses strict `< 12` (`0 <= q - k < 12`, i.e., 11 past tokens + self = 12 total). Using `<= 12` drops PyTorch cosine to `~0.94`; strict `< 12` restores `1.000000`.
- **48-frame tier alignment (`4 × 12`):** Choosing `mel_frames` as multiples of `48` (`a8=816`, `a16=1632`, `a30=3024`) divides cleanly through both 4× subsampling and 12-token attention chunks with zero internal block padding/slicing.
- **Exact checkpoint parameter counts (`BF16`, 1,376 tensors):** Backbone `271.00M` (`521 MB`), Vision `167.76M` (`329 MB`), Audio `305.61M` (`561 MB`), Total `744.37M` (`1.41 GB` combined `.mlmodelc`).

---

## Next Up

- Commit `pipeline/` and optionally explore a native Swift Package (`swift-transformers` + `AVFoundation` + `Accelerate` + `CoreML`) using the Python pipeline's verified outputs as golden test vectors.
