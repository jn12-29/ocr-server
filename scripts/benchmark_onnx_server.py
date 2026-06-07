from __future__ import annotations

import argparse
import io

import numpy as np
from fastapi import FastAPI, File, UploadFile
from PIL import Image
from rapidocr import RapidOCR
from rapidocr.utils.typings import EngineType


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the ONNX Runtime OCR benchmark server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18080)
    return parser.parse_args()


engine = RapidOCR(
    params={
        "Det.engine_type": EngineType.ONNXRUNTIME,
        "Cls.engine_type": EngineType.ONNXRUNTIME,
        "Rec.engine_type": EngineType.ONNXRUNTIME,
    }
)
app = FastAPI(title="Local OCR ONNX Runtime Benchmark")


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
    args = parse_args()
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
