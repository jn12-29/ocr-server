# OpenVINO NPU Bucket Strategy

## Decision Direction

Exact-shape precompile is not enough for screenshot OCR. In the current screenshot sample, 108 readable images produce 108 unique raw sizes and 73 unique Det input shapes. A useful NPU strategy should use representative buckets, upward padding, and a cap for very wide Det inputs.

## Recommended Policy

Use three layers:

1. Keep OpenVINO disk cache and in-process compiled model cache.
2. Map inputs to a finite bucket set by upward padding.
3. For very large or ultra-wide Det inputs, scale down before bucket padding.

The current recommended Det policy is:

```text
max_det_width = 4096
max_det_height = 4096
det_height_buckets = [512, 736, 1024, 1280, 1536, 1984, 2560, 3072, 4096]
det_width_buckets = [768, 1024, 1280, 1536, 1984, 2560, 3072, 4096]
```

Rationale:

- `4096` avoids compiling and running very wide or very tall shapes such as `(1, 3, 736, 5824)`, which hit `ZE_RESULT_ERROR_DEVICE_LOST` during a real OCR spot check.
- `4096` is less aggressive than `3072`; in the screenshot sample it downscales 13/108 images instead of 28/108.
- The bucket set also includes cases not dominant in the current screenshot folder: square crops, portrait captures, normal landscape screens, document-like captures, wide strips, and ultra-wide strips.

## Simulation On Current Screenshots

Input sample:

- Root: `C:\Users\xiehui\Pictures\Screenshots`
- Readable screenshots: 108
- Unique raw sizes: 108
- Unique current Det shapes: 73

Policy comparison:

| Policy | Buckets used | Covered | Downscaled | Pixel cost vs current Det input |
| --- | ---: | ---: | ---: | ---: |
| 256 grid, no max width cap | 25 | 108/108 | 0 | 1.11x |
| Representative buckets, no cap | 23 | 108/108 | 0 | 1.15x |
| Representative buckets, `max_det_width=4096` | 23 | 108/108 | 13 | 1.06x |
| Conservative `max_det_width=3072` | 22 | 108/108 | 28 | 0.93x |

Top buckets for the recommended `4096` cap policy:

| Bucket | Count |
| --- | ---: |
| `(1, 3, 736, 4096)` | 27 |
| `(1, 3, 736, 3072)` | 15 |
| `(1, 3, 1024, 1984)` | 12 |
| `(1, 3, 1280, 1984)` | 10 |
| `(1, 3, 736, 1280)` | 7 |
| `(1, 3, 736, 2560)` | 5 |
| `(1, 3, 736, 1536)` | 4 |
| `(1, 3, 1536, 1984)` | 3 |
| `(1, 3, 736, 1024)` | 3 |
| `(1, 3, 1024, 1280)` | 3 |
| `(1, 3, 736, 1984)` | 3 |
| `(1, 3, 736, 768)` | 3 |

## Implementation Shape

### Det

Use tensor-level padding after the existing Det preprocessing step:

1. Run current RapidOCR Det preprocessing to get the actual tensor shape.
2. If the actual Det width or height exceeds its max value, reduce the tensor scale so the Det shape stays within the configured cap.
3. Round the resulting tensor shape up to the nearest configured bucket.
4. Pad the tensor to the bucket shape.
5. Run OpenVINO on the bucket shape.
6. Crop the Det output map back to the non-padded tensor area before `DBPostProcess`.

This preserves the existing box mapping for ordinary padding because postprocessing still sees the non-padded prediction map. The only behavior change is intentional downscaling for oversized Det inputs.

Do not pad Det at raw-image level as the first implementation. It would require more careful `op_record` handling and increases the risk of box-coordinate regressions.

### Cls

The classifier image size is already fixed at `(3, 48, 192)`. Bucket only the batch dimension:

```text
cls_batch_buckets = [1, 2, 4, 6]
```

Pad batch items with blank tensors and discard padded results.

### Rec

Use width buckets and optional batch buckets:

```text
rec_width_buckets = [320, 384, 512, 768, 1024, 1536, 2048, 3072]
rec_batch_buckets = [1, 2, 4, 6]
```

Plain text recognition should be safe because the recognizer already uses right-side zero padding. `return_word_box=True` needs separate validation because word-box postprocessing depends on sequence length and width ratio.

## Prewarm Set

Do not prewarm the full Cartesian product. Prewarm the most likely buckets and compile the rest on demand.

Initial Det prewarm candidates:

```text
(1, 3, 736, 4096)
(1, 3, 736, 3072)
(1, 3, 1024, 1984)
(1, 3, 1280, 1984)
(1, 3, 736, 1280)
(1, 3, 736, 2560)
(1, 3, 736, 1536)
(1, 3, 736, 1984)
(1, 3, 736, 768)
```

Initial Cls/Rec prewarm candidates:

```text
Cls: (1, 3, 48, 192), (6, 3, 48, 192)
Rec: (1, 3, 48, 320), (1, 3, 48, 512), (1, 3, 48, 768), (1, 3, 48, 1024)
```

## Validation Checklist

Current runtime enables bucket mapping by default with `OCR_OPENVINO_BUCKETS=1`. Keep these checks aligned with future changes to the bucket policy:

1. Keep compile telemetry useful enough to identify model name, actual shape, bucket shape, compile time, and whether downscaling happened.
2. Run the current 108 screenshot set through Det shape mapping and confirm every shape maps to a configured bucket.
3. Compare OCR boxes and text on a small image set before and after Det bucket padding.
4. Include ultra-wide samples such as `1308x165` to verify that `max_det_width=4096` avoids NPU device loss.
5. If NPU failures recur, add an explicit logged fallback or graceful error path rather than silently changing devices.
