# OpenVINO NPU Optimization Plan

## Goal

Reduce user-visible OpenVINO NPU compilation latency without making OCR output unreliable.

This plan intentionally keeps intermediate analysis files in the repo so future work does not need to rediscover the same shape distribution and NPU constraints.

## Current Findings

- Screenshot dimensions are highly variable: 108 screenshots produced 108 unique raw sizes.
- Current RapidOCR Det preprocessing produced 73 unique exact Det shapes.
- Exact-shape precompile has poor coverage: the top 20 exact Det shapes cover only 55/108 screenshots.
- OpenVINO `CACHE_DIR` is effective on this machine: repeated compilation of the same shape dropped from seconds to tens of milliseconds in earlier measurements.
- Ultra-wide Det shapes are risky. A real OCR spot check for a `1308x165` screenshot compiled Det shape `(1, 3, 736, 5824)` and later hit `ZE_RESULT_ERROR_DEVICE_LOST`.

## Files To Keep Updated

- `scripts/analyze_screenshot_shapes.py`: computes current RapidOCR Det shapes without running OCR.
- `scripts/simulate_bucket_policy.py`: compares Det bucket policies.
- `docs/screenshot-shape-distribution.md`: current screenshot shape distribution.
- `docs/screenshot-ocr-validation.md`: actual OCR spot checks against predicted shapes.
- `docs/openvino-npu-bucket-strategy.md`: selected bucket and scaling strategy.
- `docs/openvino-npu-precompile-evaluation.md`: broader precompile evaluation.

## Implementation Steps

### Step 1: Low-risk cache layer

Implement in `server.py`:

- OpenVINO disk cache via `OCR_OPENVINO_CACHE_DIR`, default `.openvino_cache`.
- In-process compiled model LRU cache via `OCR_OPENVINO_CACHE_SIZE`, default `16`.
- Compile logs for original shape, prepared shape, compile time, eviction, and scaling.
- A lock around compile/infer because a single OpenVINO infer request is not safe for concurrent use.
- Implementation status: done in `server.py`.

Success check:

- Same shape does not recompile within the process.
- `uv sync --check`, `uv run python -m py_compile server.py`, and OpenVINO NPU discovery pass.

### Step 2: Bucket padding and large Det scaling

Implement in `server.py`:

- Enable bucket mapping by default with `OCR_OPENVINO_BUCKETS=1`.
- Det max width via `OCR_OPENVINO_DET_MAX_WIDTH`, default `4096`.
- Det max height via `OCR_OPENVINO_DET_MAX_HEIGHT`, default `4096`.
- Det bucket lists:
  - heights: `512,736,1024,1280,1536,1984,2560,3072,4096`
  - widths: `768,1024,1280,1536,1984,2560,3072,4096`
- Tensor-level Det padding to bucket shape.
- If Det height or width exceeds its configured max value, downscale the normalized Det tensor before padding.
- Crop Det output back to the non-padded prepared shape before `DBPostProcess`.
- Batch bucket padding for Cls.
- Width and batch bucket padding for Rec.
  - widths: `320,384,512,768,1024,1536,2048,3072`
  - batch sizes: `1,2,4,6`
- Implementation status: done in `server.py`.

Success check:

- Analyzer still matches RapidOCR's unbucketed Det preprocessing.
- Representative OCR calls show actual compiled Det shapes are bucket shapes, not raw exact shapes.
- Ultra-wide samples no longer compile shapes wider than `4096`.

### Step 3: Optional prewarm

Implemented as opt-in:

```text
OCR_OPENVINO_PREWARM=1
```

Prewarm only high-value bucket shapes. Do not prewarm the full Cartesian product.
- Implementation status: done in `server.py`; default is `OCR_OPENVINO_PREWARM=0`.

Success check:

- With `OCR_OPENVINO_PREWARM=1`, startup compiles or loads the selected buckets.
- With disk cache populated, startup prewarm is fast.

## Runtime Knobs

```text
OCR_OPENVINO_DEVICE=NPU
OCR_OPENVINO_CACHE_DIR=.openvino_cache
OCR_OPENVINO_CACHE_SIZE=16
OCR_OPENVINO_BUCKETS=1
OCR_OPENVINO_DET_MAX_HEIGHT=4096
OCR_OPENVINO_DET_MAX_WIDTH=4096
OCR_OPENVINO_PREWARM=0
```

## Non-goals For First Implementation

- Do not edit `.venv/` package source.
- Do not change RapidOCR model files.
- Do not force CPU fallback silently for all errors. If fallback is added, it should be explicit and logged.
- Do not implement raw-image-level Det padding first; tensor-level padding is easier to isolate and review.

## Open Questions

- Whether Rec output should crop sequence length after width bucket padding. Plain text recognition should tolerate right-side padding, but `return_word_box=True` needs separate validation.
- Whether `max_det_width=3072` is better for stability than `4096`. It downscales 28/108 current screenshots versus 13/108 for `4096`, so `4096` is the first choice.
