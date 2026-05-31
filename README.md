# Local OCR Service

本项目提供一个本地 OCR HTTP 服务：

- Web 框架：FastAPI
- OCR 引擎：RapidOCR
- 推理后端：OpenVINO
- 默认设备：Intel NPU (`OCR_OPENVINO_DEVICE=NPU`)

## 启动

同步项目环境：

```powershell
uv sync
```

启动服务：

```powershell
uv run uvicorn server:app --host 127.0.0.1 --port 8080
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

## 预编译评估

Intel NPU 对当前 RapidOCR ONNX 模型需要静态 shape。当前实现会按请求中的真实输入 shape 编译，并只保留当前 shape 的 session；不同尺寸输入的预编译和缓存策略评估见：

```text
docs/openvino-npu-precompile-evaluation.md
```
