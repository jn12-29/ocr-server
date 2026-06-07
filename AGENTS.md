# AGENTS.md

本项目是一个本地 FastAPI OCR 服务，当前使用 RapidOCR + OpenVINO，默认走 CPU，可选 Intel NPU 和 Intel 核显 GPU0。

## 操作约束

- 沟通使用中文；代码、代码注释、命令参数和配置键保持英文。
- 改动保持小而直接，不做与 OCR 服务、OpenVINO 运行无关的重构。
- 允许在当前项目范围内安装需要的包或应用；Python 依赖使用 `uv` 的项目工作流管理，不做全局安装。
- 不要编辑 `.venv/` 内第三方包源码；需要覆盖第三方行为时，优先在项目代码中做可见补丁，并在 README 或报告中说明原因。
- README、AGENTS.md、启动命令和服务行为变化要同步更新。

## 常用命令

- 启动服务：`uv run python server.py --device cpu --host 127.0.0.1 --port 8080`
- GPU0 启动服务：`uv run python server.py --device gpu0 --host 127.0.0.1 --port 8080`
- NPU 启动服务：`uv run python server.py --device npu --host 127.0.0.1 --port 8080`
- 本机常用启动命令记录在 `run.txt`，至少保留 CPU、GPU0 和 NPU 示例。
- 同步环境：`uv sync`
- 安装依赖：`uv add <package>`
- 语法检查：`uv run python -m py_compile server.py ocr_engine.py openvino_config.py openvino_session.py`
- 查看 OpenVINO 设备：`uv run python -c "from openvino import Core; c=Core(); print(c.available_devices)"`
- 查看依赖：`uv tree`

## 当前运行约定

- 默认 OpenVINO 设备为 `CPU`，启动服务时优先通过 `--device cpu|npu|gpu0` 指定，也可通过 `OCR_OPENVINO_DEVICE` 覆盖。
- RapidOCR 的 OpenVINO 原实现固定编译到 `CPU`，本项目在 `openvino_session.py` 中替换 session，使 Det/Cls/Rec 三段模型编译到指定 OpenVINO 设备。
- CPU 路径使用 OpenVINO 动态输入模型，启动时每个模型编译一次。
- GPU0 路径映射到 OpenVINO `GPU.0`，使用动态输入模型，启动时每个模型编译一次。
- Intel NPU 不接受 RapidOCR 默认 ONNX 模型的完全动态 shape；NPU 路径会把输入映射到有限 bucket，再做静态 reshape 编译。
- NPU 路径默认启用 OpenVINO 磁盘缓存、进程内 LRU compiled model cache、Det/Cls/Rec bucket padding，以及超大 Det shape 等比例缩小。
- 运行开关见 README；预编译、截图 shape 分布和 bucket 策略见 `docs/` 下的 OpenVINO NPU 文档。
