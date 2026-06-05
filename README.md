# Local OCR Service

本项目提供一个本地 OCR HTTP 服务：

- Web 框架：FastAPI
- OCR 引擎：RapidOCR
- 推理后端：OpenVINO
- 默认设备：Intel NPU (`--device npu` 或 `OCR_OPENVINO_DEVICE=NPU`)

## 启动

同步项目环境：

```powershell
uv sync
```

启动服务：

```powershell
uv run python server.py --device npu --host 127.0.0.1 --port 8080
```

如果 NPU 兼容性不稳定，可以改用 CPU：

```powershell
uv run python server.py --device cpu --host 127.0.0.1 --port 8080
```

服务地址：

```text
http://127.0.0.1:8080/ocr
```

## 请求示例

```powershell
curl.exe -X POST "http://127.0.0.1:8080/ocr" -F "file=@test.png"
```

返回结构：

```json
{
  "texts": ["example"],
  "scores": [0.98],
  "boxes": [[[0, 0], [100, 0], [100, 32], [0, 32]]]
}
```

## 环境检查

确认 OpenVINO 能看到 NPU：

```powershell
uv run python -c "from openvino import Core; c=Core(); print(c.available_devices); print(c.get_property('NPU', 'FULL_DEVICE_NAME'))"
```

确认 `server.py` 可编译：

```powershell
uv run python -m py_compile server.py
```

## OpenVINO NPU 优化开关

默认运行策略：

```text
--device npu
OCR_OPENVINO_DEVICE=NPU
OCR_OPENVINO_CACHE_DIR=.openvino_cache
OCR_OPENVINO_CACHE_SIZE=16
OCR_OPENVINO_BUCKETS=1
OCR_OPENVINO_DET_MAX_HEIGHT=4096
OCR_OPENVINO_DET_MAX_WIDTH=4096
OCR_OPENVINO_PREWARM=0
```

说明：

- `--device cpu|npu` 是启动命令里的设备选择，优先级高于 `OCR_OPENVINO_DEVICE`。
- `OCR_OPENVINO_CACHE_DIR` 启用 OpenVINO 磁盘编译缓存。
- `--device cpu` 使用 OpenVINO 动态输入模型，启动时每个模型编译一次。
- `--device npu` 使用静态 shape 编译；`OCR_OPENVINO_CACHE_SIZE` 控制进程内 compiled model LRU 数量。
- `OCR_OPENVINO_BUCKETS=1` 会在 NPU 路径对 Det/Cls/Rec 输入做 bucket padding。
- NPU 路径下 Det 输入超过 `OCR_OPENVINO_DET_MAX_HEIGHT` 或 `OCR_OPENVINO_DET_MAX_WIDTH` 时会先等比例缩小，再 padding 到 bucket。
- `OCR_OPENVINO_PREWARM=1` 会在 NPU 路径启动时预编译一组高频 bucket，默认关闭以避免启动时间过长。

## 预编译评估

CPU 路径使用 OpenVINO 动态输入模型。Intel NPU 对当前 RapidOCR ONNX 模型需要静态 shape；NPU 路径会将请求输入映射到有限 bucket，并缓存已编译模型。不同尺寸输入的预编译、bucket 和截图分布评估见：

```text
docs/openvino-npu-optimization-plan.md
docs/openvino-npu-precompile-evaluation.md
docs/openvino-npu-bucket-strategy.md
docs/screenshot-shape-distribution.md
docs/screenshot-ocr-validation.md
```
