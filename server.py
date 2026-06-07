from PIL import Image
from fastapi import FastAPI, File, UploadFile

import argparse
import io
import os
import sys

import numpy as np

from ocr_engine import create_engine
from openvino_config import normalize_openvino_device


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the local OCR service.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--device",
        choices=["cpu", "npu", "gpu0"],
        default=None,
        type=str.lower,
        help="OpenVINO device for RapidOCR models.",
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_arg_parser().parse_args(argv)


CLI_ARGS = parse_args(sys.argv[1:]) if __name__ == "__main__" else None
CONFIGURED_OPENVINO_DEVICE = (
    CLI_ARGS.device
    if CLI_ARGS is not None and CLI_ARGS.device is not None
    else os.getenv("OCR_OPENVINO_DEVICE", "CPU")
)
OPENVINO_DEVICE = normalize_openvino_device(CONFIGURED_OPENVINO_DEVICE)

engine = create_engine(OPENVINO_DEVICE)
app = FastAPI(title="Local OCR")


@app.post("/ocr")
async def ocr(file: UploadFile = File(...)):
    img = np.array(Image.open(io.BytesIO(await file.read())).convert("RGB"))
    res = engine(img)
    if res is None or res.txts is None:
        return {"texts": [], "scores": [], "boxes": []}
    return {
        "texts": list(res.txts),
        "scores": [float(s) for s in res.scores],
        "boxes": res.boxes.tolist() if res.boxes is not None else [],
    }


def main() -> None:
    args = CLI_ARGS or parse_args()

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
