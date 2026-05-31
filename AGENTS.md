# AGENTS.md

本项目是一个本地 FastAPI OCR 服务，当前重点是用 RapidOCR + OpenVINO 在 Intel NPU 上运行。

## 操作约束

- 沟通使用中文；代码、代码注释、命令参数和配置键保持英文。
- 改动保持小而直接，不做与 OCR 服务、OpenVINO/NPU 运行无关的重构。
- 允许在当前项目范围内安装需要的包或应用；Python 依赖优先使用 `uv` 管理，不做全局安装。
- 不要编辑 `.venv/` 内第三方包源码；需要覆盖第三方行为时，优先在项目代码中做可见补丁，并在 README 或报告中说明原因。
- README、AGENTS.md、启动命令和服务行为变化要同步更新。

## 常用命令

- 启动服务：`uv run uvicorn server:app --host 127.0.0.1 --port 8080`
- 安装依赖：`uv pip install --python .\.venv\Scripts\python.exe <package>`
- 语法检查：`.venv\Scripts\python.exe -m py_compile server.py`
- 查看 OpenVINO 设备：`.venv\Scripts\python.exe -c "from openvino import Core; c=Core(); print(c.available_devices)"`
- 查看依赖：`uv pip list --python .\.venv\Scripts\python.exe`

## 当前运行约定

- 默认 OpenVINO 设备为 `NPU`，可通过 `OCR_OPENVINO_DEVICE` 覆盖。
- RapidOCR 的 OpenVINO 原实现固定编译到 `CPU`，本项目在 `server.py` 中替换 session，使 Det/Cls/Rec 三段模型编译到指定 OpenVINO 设备。
- Intel NPU 不接受 RapidOCR 默认 ONNX 模型的完全动态 shape；当前实现按真实输入 shape 做静态 reshape 后再编译。
- 首次遇到新 shape 会有 NPU 编译延迟；相关评估见 `docs/openvino-npu-precompile-evaluation.md`。
