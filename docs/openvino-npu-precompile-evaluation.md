# OpenVINO NPU 预编译评估报告

## 结论

预编译可以显著降低请求路径上的首次编译延迟，但不能通过“枚举所有尺寸”彻底解决问题。当前 RapidOCR 流程会产生连续变化的动态 shape，尤其是识别模型的文本行宽度和 batch 维度；如果不做 shape 归一化，预编译集合会膨胀且仍会漏命中。

当前运行路线是：

1. 启用 OpenVINO `CACHE_DIR`，让同一模型、设备、shape 在重启后从磁盘缓存加载。
2. 每个模型 session 内维护按输入 shape keyed 的 compiled model LRU cache，不只保留最后一个 shape。
3. `OCR_OPENVINO_PREWARM=1` 时启动预编译一小组高频 bucket，默认关闭。
4. 对 Rec/Cls 做宽度或 batch bucket padding，把连续 shape 收敛到有限集合。
5. 对 Det 做有限 bucket padding，并在超大或超宽输入上先等比例缩小到配置上限。

## 当前状态

本机 OpenVINO 可见设备包含：

| 设备 | 名称 |
| --- | --- |
| `NPU` | `Intel(R) AI Boost` |
| `CPU` | `Intel(R) Core(TM) Ultra 7 265K` |
| `GPU.0` | Intel iGPU |
| `GPU.1` | NVIDIA dGPU |

RapidOCR 默认 OpenVINO session 固定编译到 `CPU`。当前项目在 `server.py` 中替换了 session，使 Det、Cls、Rec 三段模型使用 OpenVINO，并默认编译到 `NPU`。

CPU 路径使用 OpenVINO 动态输入模型，启动时每个模型编译一次。NPU 路径按静态 shape 编译，并通过 OpenVINO 磁盘缓存、进程内 LRU compiled model cache、bucket padding 和可选 prewarm 降低重复编译成本。

NPU 不能直接编译 RapidOCR 默认的完全动态 ONNX 输入。直接编译原模型会失败，原因是输入维度没有上界。将模型按 NPU 路径准备后的静态 shape 做 `reshape` 后，Det、Cls、Rec 均可编译到 `NPU`。

## 实测编译时间

测试环境：

- OpenVINO：`2026.2.0`
- 设备：`Intel(R) AI Boost`
- 模型：RapidOCR PP-OCRv4 mobile ONNX
- 缓存目录：临时 `.openvino_cache_eval`

| 阶段 | 模型 shape | 首次编译 | 缓存复用 |
| --- | ---: | ---: | ---: |
| Det | `(1, 3, 736, 736)` | 1.511 s | 0.031 s |
| Det | `(1, 3, 736, 1952)` | 3.607 s | 0.040 s |
| Cls | `(1, 3, 48, 192)` | 0.749 s | 0.024 s |
| Rec | `(1, 3, 48, 320)` | 1.404 s | 0.029 s |
| Rec | `(1, 3, 48, 512)` | 1.344 s | 0.035 s |
| Rec | `(1, 3, 48, 768)` | 1.583 s | 0.047 s |

这些数据说明：

- 请求路径上首次遇到新 shape 会产生 0.7-3.6 秒级延迟。
- OpenVINO `CACHE_DIR` 对 NPU 有效，同一 shape 的第二次编译/加载降到几十毫秒。
- 预编译 6 个示例 shape 的首次总成本约 10 秒；如果磁盘缓存已存在，重启后加载成本约 0.2 秒级。

## Shape 来源分析

### 检测模型

检测输入来自整图预处理：

1. `resize_image_within_bounds` 将图片限制在全局最小/最大边界内。
2. `apply_vertical_padding` 对极矮或极宽图片加上下 padding。
3. `DetPreProcess` 按 `limit_side_len=736` 和 `limit_type=min` 缩放，并把高宽 round 到 32 的倍数。

常见输入尺寸对应的检测 shape：

| 输入 | 全局预处理后 | padding 后 | Det shape |
| --- | --- | --- | --- |
| `640x240` | `640x240` | `640x240` | `(1, 3, 736, 1952)` |
| `1280x720` | `1280x720` | `1280x720` | `(1, 3, 736, 1312)` |
| `1920x1080` | `1920x1080` | `1920x1080` | `(1, 3, 1088, 1920)` |
| `1080x1920` | `1080x1920` | `1080x1920` | `(1, 3, 1920, 1088)` |
| `1240x1754` | `1240x1754` | `1240x1754` | `(1, 3, 1760, 1248)` |
| `2480x3508` | `1408x1984` | `1408x1984` | `(1, 3, 1984, 1408)` |

检测 shape 的数量取决于用户上传图片尺寸分布。可以预编译典型屏幕截图、手机照片和 A4 文档尺寸，但无法覆盖所有任意上传尺寸。

### 方向分类模型

分类模型输入高宽固定为 `(3, 48, 192)`，但 batch 维度来自检测到的文本行数量，当前可能是 `1..6`。如果不做 batch padding，预编译需要覆盖多个 batch shape。

### 识别模型

识别模型输入高为 48，宽度来自文本行宽高比：

```text
width = int(48 * max(320 / 48, max_wh_ratio))
```

因此宽度不是固定枚举值，而是随文本 crop 的宽高比连续变化。

示例：

| 文本行宽高比 | Rec shape |
| ---: | --- |
| `1` | `(1, 3, 48, 320)` |
| `2` | `(1, 3, 48, 320)` |
| `4` | `(1, 3, 48, 320)` |
| `6.67` | `(1, 3, 48, 320)` |
| `8` | `(1, 3, 48, 384)` |
| `10` | `(1, 3, 48, 480)` |
| `12` | `(1, 3, 48, 576)` |
| `16` | `(1, 3, 48, 768)` |

识别阶段是 shape 爆炸的主要来源。只做预编译而不做 bucket，会不断遇到新宽度。

## 可选方案评估

### 方案 A：只启用 OpenVINO 磁盘缓存

做法：

- 对 `NPU` 设置 `CACHE_DIR`。
- 保持现有按真实 shape 编译。

优点：

- 改动最小。
- 跨进程重启后，同一 shape 加载很快。
- 不改变 OCR 预处理和识别结果。

缺点：

- 每个新 shape 第一次仍然慢。
- 请求尺寸分布很分散时，用户仍会感知编译延迟。

适用场景：

- 上传尺寸比较固定。
- 可接受首次请求慢，后续请求快。

### 方案 B：启动时预编译常见 shape

做法：

- 启动时为 Det、Cls、Rec 编译一组常见 shape。
- 同时打开 `CACHE_DIR`，让后续启动加载缓存。

优点：

- 高频 shape 的首次请求不再等待编译。
- 与现有 OCR 算法兼容，行为变化小。

缺点：

- 首次启动会变慢。
- shape 命中率取决于预编译列表。
- 预编译太多会增加启动时间和内存占用。

建议预编译集合：

| 模型 | 建议 shape |
| --- | --- |
| Det | `(1, 3, 736, 736)`, `(1, 3, 736, 1312)`, `(1, 3, 736, 1952)`, `(1, 3, 1088, 1920)`, `(1, 3, 1920, 1088)`, `(1, 3, 1984, 1408)` |
| Cls | `(1, 3, 48, 192)`, `(6, 3, 48, 192)` |
| Rec | `(1, 3, 48, 320)`, `(1, 3, 48, 384)`, `(1, 3, 48, 512)`, `(1, 3, 48, 768)`, `(1, 3, 48, 1024)` |

如果不做 batch padding，还要为 Cls/Rec 覆盖 batch `1..6`，预编译数量会显著增加。

### 方案 C：识别宽度 bucket + batch bucket padding

做法：

- 将识别宽度向上取整到有限 bucket，例如当前实现的 `320, 384, 512, 768, 1024, 1536, 2048, 3072`。
- 将 Rec/Cls batch padding 到有限 bucket，例如当前实现的 `1, 2, 4, 6`。
- 输出后只保留真实样本对应的结果。

优点：

- 从根源减少识别阶段新 shape。
- 预编译列表可控。
- 识别模型本身已有右侧 zero padding，向更大宽度 bucket padding 符合现有输入形式。

缺点：

- `return_word_box=True` 时，词框映射依赖 `max_wh_ratio`，需要额外校准。
- 大 bucket 会增加单次推理计算量。

适用场景：

- 服务需要稳定低延迟。
- 输入文本行宽度分布不固定。

### 方案 D：检测 tensor bucket

做法：

- 将 Det 预处理后的 tensor padding/resize 到有限 bucket，例如屏幕横图、屏幕竖图、A4 文档等。
- 对超过配置上限的 Det tensor 先等比例缩小，再 padding 到 bucket。

优点：

- 可以进一步降低 Det 新 shape 数量。

缺点：

- 会改变检测阶段缩放和 padding 记录。
- 必须严格维护框坐标映射，否则返回 boxes 会偏移。
- 可能影响检测精度和性能。

适用场景：

- 已经收集到真实请求统计，确认 Det exact shape 分布过散或超宽 shape 会影响稳定性。
- 有足够回归样本验证 boxes。

## 当前实现分层

### 缓存与多 shape 复用

目标：在不改变 OCR 结果的前提下减少重复编译。

- `OCR_OPENVINO_CACHE_DIR` 默认 `.openvino_cache`。
- 对 `Core` 设置 `NPU` 的 `CACHE_DIR`。
- 每个模型 session 内使用进程内 LRU cache，默认最多保留 16 个 compiled model。
- cache key 使用输入 shape；模型路径和设备由当前 session 隐含限定。

收益：

- 同一进程内重复 shape 不再重编译。
- 服务重启后已见过的 shape 从磁盘缓存加载。

### 启动预热

目标：把高频 shape 的编译成本移出首个用户请求。

- `OCR_OPENVINO_PREWARM=1` 时启用预热，默认关闭。
- 启动时预编译 Det 常见 bucket、Cls 固定 shape、Rec 常见宽度。
- 预热失败时记录错误并继续启动，避免单个低频 shape 阻塞服务。

收益：

- 高频场景首请求无编译等待。
- 配合磁盘缓存后，第二次启动预热很快。

### Rec/Cls bucket 化

目标：减少新 shape 的产生，而不是只提前编译。

- Rec 宽度向上取整到有限 bucket。
- Rec/Cls batch padding 到有限 batch bucket。
- 默认 `return_word_box=False`；如果需要 word box，再单独校准。

收益：

- 识别阶段 shape 数量从连续值变成有限集合。
- 预编译策略命中率明显提高。

### 检测 bucket 化

目标：控制 Det 新 shape 数量，并避免超宽 Det shape destabilize NPU execution。

- Det tensor 向上 padding 到有限 bucket。
- Det tensor 超出 `OCR_OPENVINO_DET_MAX_HEIGHT` 或 `OCR_OPENVINO_DET_MAX_WIDTH` 时先等比例缩小。
- 用 OCR 样本持续回归 boxes 坐标和识别结果。

## 风险与限制

- 预编译不能覆盖任意尺寸，必须配合 bucket 或接受漏命中。
- NPU 编译缓存与模型、shape、OpenVINO 版本、驱动和设备相关；升级后可能失效并重新编译。
- compiled model 数量过多会增加内存占用，需要 LRU 上限。
- 对检测输入做 bucket 会影响 boxes 坐标映射，是最高风险改动。
- 对识别宽度做 bucket 一般比检测 bucket 安全，但仍需回归长文本、窄文本和中英文混排样本。

## 最终建议

当前实现已经采用 `CACHE_DIR`、进程内多 shape cache、可选启动预热、Rec/Cls bucket 和 Det bucket。后续重点是用真实样本继续验证 OCR 文本、boxes、超宽输入稳定性，以及 `return_word_box=True` 场景下的 Rec 输出长度处理。
