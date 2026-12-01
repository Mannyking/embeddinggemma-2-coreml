# EmbeddingGemma 2 → Core ML

Core ML conversion and multimodal inference pipeline for Google's official
[`embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) checkpoint,
supporting text, image, video, and audio inputs on Apple Silicon.

For a visual walkthrough of each encoder, export findings, and per-tier
benchmarks, see [`docs/index.html`](docs/index.html).

## The Idea

Split the 744M multimodal checkpoint into three standalone, weight-sharing
multifunction FP16 Core ML packages so each modality runs only when needed and
feeds a single shared backbone:

```text
image / video frames → Vision encoder (v70 / v140 / v280) ──┐
audio clip (16 kHz)  → Audio encoder  (a8 / a16 / a30)    ──┼→ Shared backbone (s128–s8192) → 768-dim embedding
text + placeholders  ───────────────────────────────────────┘
```

Each encoder outputs 512-dimensional soft tokens that the Python `pipeline/`
trims to valid length and inserts into the text sequence in request order. The
shared backbone encodes the combined sequence, mean-pools over real tokens,
projects to 768 dimensions, and L2-normalizes the result (with optional
Matryoshka truncation to 512, 256, or 128).

## Results and Evaluation

All three multifunction FP16 `.mlmodelc` packages were verified in isolated
subprocesses against the float32 PyTorch reference across standalone tiers and
end-to-end multimodal handoffs:

| Model | Parameters | Static Tiers | Compiled Size (FP16) | Cosine vs. PyTorch F32 |
| --- | ---: | --- | ---: | ---: |
| Shared backbone | 271M | `s128`, `s512`, `s2048`, `s4096`, `s8192` | 521 MB | `0.999984`–`1.000000` |
| Vision encoder | 168M | `v70`, `v140`, `v280` | 329 MB | `0.999987`–`0.999993` |
| Audio encoder | 306M | `a8`, `a16`, `a30` | 561 MB | `0.999867`–`0.999989` |
| **Total** | **744M** | — | **1.41 GB** | **`0.999991`–`1.000000`** *(E2E)* |

RMSNorm, RoPE angle math, and sequence reductions are kept in FP32 while weights
and matmuls run in FP16.

### Comparison With the Text-Only Conversion

Compared against the earlier single-shape text-only export
([`embeddinggemma-2-text-270m-coreml`](https://github.com/Mannyking/embeddinggemma-2-text-270m-coreml)) at 512 tokens on Apple Silicon:

| Model (`512` tokens) | Storage | GPU Latency | Notes |
| --- | ---: | ---: | --- |
| Text-only `F32` (iOS 18) | 1,090 MB | `33.3 ms` | Text only, fixed 512 tokens, FP32 |
| Text-only `INT4` (iOS 18) | 176 MB | `37.1 ms` | Text only, fixed 512 tokens, block-32 weights w/ FP32 activations |
| **Multimodal `backbone_fp16` (`s512`)** | **521 MB** *(5 tiers)* | **`15.2 ms`** | Text + vision/audio fusion, `s128`–`s8192` (`9.6 ms` at `s128`) |

Use the text-only repo if you only need ≤512-token text with the smallest disk
footprint (`176 MB` INT4) or iOS 15 support. Use this repo for multimodal
inputs, longer contexts, or faster FP16 GPU inference.

## Reproduce the Packages

Requires macOS 15+, Apple Silicon, Python 3.12, `uv`, Xcode Command Line Tools
(`xcrun coremlcompiler`), `ffmpeg` (for video/audio decoding), and a local
Hugging Face cache of `google/embeddinggemma-2`.

```sh
# 1. Install pinned Python dependencies
uv sync

# 2. Export all three multifunction FP16 packages to models/
uv run python -m backbone.export
uv run python -m vision.export
uv run python -m audio.export

# 3. Compile to .mlmodelc bundles
xcrun coremlcompiler compile models/backbone_fp16.mlpackage models/
xcrun coremlcompiler compile models/vision_fp16.mlpackage models/
xcrun coremlcompiler compile models/audio_fp16.mlpackage models/

# 4. Run an embedding request or verify end-to-end parity against PyTorch
uv run python -m pipeline --text "A description"
uv run python -m pipeline.verify_pipeline
```

Standalone PyTorch and Core ML verification suites (`verify_pytorch` and
`verify_coreml`) are also available inside `backbone/`, `vision/`, and `audio/`.

## Further Reading

- [`docs/index.html`](docs/index.html): interactive architecture walkthrough, export findings, and per-tier benchmarks.
- [Official checkpoint and model card](https://huggingface.co/google/embeddinggemma-2)
- [Text-only 270M Core ML experiment](https://github.com/Mannyking/embeddinggemma-2-text-270m-coreml)
- [Core ML Tools](https://github.com/apple/coremltools)
