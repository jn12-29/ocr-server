# Local OCR Service

本项目提供一个本地 OCR HTTP 服务：

- Web 框架：FastAPI
- OCR 引擎：RapidOCR
- 推理后端：OpenVINO
- 默认设备：CPU (`--device cpu` 或 `OCR_OPENVINO_DEVICE=CPU`)

## 启动

同步项目环境：

```powershell
uv sync
```

启动服务（CPU 默认路径）：

```powershell
uv run python server.py --device cpu --host 127.0.0.1 --port 8080
```

如果要使用 Intel 核显，可以改用 `gpu0`，对应 OpenVINO `GPU.0`：

```powershell
uv run python server.py --device gpu0 --host 127.0.0.1 --port 8080
```

如果要使用 Intel NPU：

```powershell
uv run python server.py --device npu --host 127.0.0.1 --port 8080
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

确认 OpenVINO 能看到设备：

```powershell
uv run python -c "from openvino import Core; c=Core(); print(c.available_devices); [print(d, c.get_property(d, 'FULL_DEVICE_NAME')) for d in c.available_devices]"
```

确认服务模块可编译：

```powershell
uv run python -m py_compile server.py ocr_engine.py openvino_config.py openvino_session.py
```

## OpenVINO NPU 优化开关

默认运行策略：

```text
--device cpu
OCR_OPENVINO_DEVICE=CPU
OCR_OPENVINO_CACHE_DIR=.openvino_cache
OCR_OPENVINO_CACHE_SIZE=16
OCR_OPENVINO_BUCKETS=1
OCR_OPENVINO_DET_MAX_HEIGHT=4096
OCR_OPENVINO_DET_MAX_WIDTH=4096
OCR_OPENVINO_PREWARM=0
```

说明：

- `--device cpu|npu|gpu0` 是启动命令里的设备选择，优先级高于 `OCR_OPENVINO_DEVICE`。
- `OCR_OPENVINO_CACHE_DIR` 启用 OpenVINO 磁盘编译缓存。
- `--device cpu` 使用 OpenVINO 动态输入模型，启动时每个模型编译一次。
- `--device gpu0` 使用 OpenVINO `GPU.0`，也走动态输入模型，启动时每个模型编译一次。
- `--device npu` 使用静态 shape 编译；`OCR_OPENVINO_CACHE_SIZE` 控制进程内 compiled model LRU 数量。
- `OCR_OPENVINO_BUCKETS=1` 会在 NPU 路径对 Det/Cls/Rec 输入做 bucket padding。
- NPU 路径下 Det 输入超过 `OCR_OPENVINO_DET_MAX_HEIGHT` 或 `OCR_OPENVINO_DET_MAX_WIDTH` 时会先等比例缩小，再 padding 到 bucket。
- `OCR_OPENVINO_PREWARM=1` 会在 NPU 路径启动时预编译一组高频 bucket，默认关闭以避免启动时间过长。

## 预编译评估

CPU 和 GPU0 路径使用 OpenVINO 动态输入模型。Intel NPU 对当前 RapidOCR ONNX 模型需要静态 shape；NPU 路径会将请求输入映射到有限 bucket，并缓存已编译模型。不同尺寸输入的预编译、bucket 和截图分布评估见：

```text
docs/openvino-npu-optimization-plan.md
docs/openvino-npu-precompile-evaluation.md
docs/openvino-npu-bucket-strategy.md
docs/screenshot-shape-distribution.md
docs/screenshot-ocr-validation.md
```
