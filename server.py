from PIL import Image
from fastapi import FastAPI, File, UploadFile
from openvino import Core
from rapidocr import RapidOCR
from rapidocr.inference_engine.base import FileInfo, InferSession
from rapidocr.inference_engine.openvino.device_config import CPUConfig
from rapidocr.inference_engine.openvino.main import OpenVINOError
from rapidocr.utils.download_file import DownloadFile, DownloadFileInput
from rapidocr.utils.log import logger
from rapidocr.utils.typings import EngineType

import argparse
import math
import io
import os
import sys
from pathlib import Path
from collections import OrderedDict
from threading import RLock
from time import perf_counter
import traceback

import cv2
import numpy as np
import rapidocr.inference_engine.openvino as rapidocr_openvino
import rapidocr.inference_engine.openvino.main as rapidocr_openvino_main


def normalize_openvino_device(device_name: str) -> str:
    normalized_name = device_name.strip()
    lower_name = normalized_name.lower()
    if lower_name in {"cpu", "npu"}:
        return lower_name.upper()
    if lower_name in {"gpu0", "gpu.0"}:
        return "GPU.0"
    return normalized_name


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
DYNAMIC_OPENVINO_DEVICES = {"CPU", "GPU.0"}
OPENVINO_CACHE_DIR = os.getenv("OCR_OPENVINO_CACHE_DIR", ".openvino_cache")
OPENVINO_CACHE_SIZE = int(os.getenv("OCR_OPENVINO_CACHE_SIZE", "16"))
OPENVINO_BUCKETS = os.getenv("OCR_OPENVINO_BUCKETS", "1") != "0"
OPENVINO_PREWARM = os.getenv("OCR_OPENVINO_PREWARM", "0") == "1"

DET_MAX_HEIGHT = int(os.getenv("OCR_OPENVINO_DET_MAX_HEIGHT", "4096"))
DET_MAX_WIDTH = int(os.getenv("OCR_OPENVINO_DET_MAX_WIDTH", "4096"))
DET_HEIGHT_BUCKETS = [512, 736, 1024, 1280, 1536, 1984, 2560, 3072, 4096]
DET_WIDTH_BUCKETS = [768, 1024, 1280, 1536, 1984, 2560, 3072, 4096]
CLS_BATCH_BUCKETS = [1, 2, 4, 6]
REC_BATCH_BUCKETS = [1, 2, 4, 6]
REC_WIDTH_BUCKETS = [320, 384, 512, 768, 1024, 1536, 2048, 3072]

DET_PREWARM_SHAPES = [
    (1, 3, 736, 4096),
    (1, 3, 736, 3072),
    (1, 3, 1024, 1984),
    (1, 3, 1280, 1984),
    (1, 3, 736, 1280),
    (1, 3, 736, 2560),
    (1, 3, 736, 1536),
    (1, 3, 736, 1984),
    (1, 3, 736, 768),
]
CLS_PREWARM_SHAPES = [(1, 3, 48, 192), (6, 3, 48, 192)]
REC_PREWARM_SHAPES = [
    (1, 3, 48, 320),
    (1, 3, 48, 512),
    (1, 3, 48, 768),
    (1, 3, 48, 1024),
]


def ceil_to_bucket(value: int, buckets: list[int]) -> int | None:
    for bucket in buckets:
        if value <= bucket:
            return bucket
    return None


def floor_to_32(value: float) -> int:
    return int(math.floor(value / 32) * 32)


def resize_nchw(input_content: np.ndarray, height: int, width: int) -> np.ndarray:
    n, c, _, _ = input_content.shape
    resized = np.empty((n, c, height, width), dtype=input_content.dtype)
    for batch_id in range(n):
        for channel_id in range(c):
            resized[batch_id, channel_id] = cv2.resize(
                input_content[batch_id, channel_id],
                (width, height),
                interpolation=cv2.INTER_LINEAR,
            )
    return resized


def pad_nchw(input_content: np.ndarray, target_shape: tuple[int, int, int, int]) -> np.ndarray:
    if tuple(input_content.shape) == target_shape:
        return np.ascontiguousarray(input_content)

    padded = np.zeros(target_shape, dtype=input_content.dtype)
    n, c, h, w = input_content.shape
    padded[:n, :c, :h, :w] = input_content
    return padded


def patch_rapidocr_openvino_device(device_name: str) -> None:
    class OpenVINODeviceInferSession(InferSession):
        def __init__(self, cfg):
            model_root_dir = Path(cfg.get("model_root_dir"))
            if not model_root_dir.exists():
                raise FileNotFoundError(f"model_root_dir {model_root_dir} does not exist")

            self.core = Core()
            if ":" not in device_name and device_name not in self.core.available_devices:
                available_devices = ", ".join(self.core.available_devices)
                raise RuntimeError(
                    f"OpenVINO device {device_name!r} is not available. "
                    f"Available devices: {available_devices}"
                )

            if device_name == "CPU":
                cpu_config = CPUConfig(cfg.get("engine_cfg", {}))
                self.core.set_property("CPU", cpu_config.get_config())

            self._setup_openvino_cache(device_name)

            model_path = cfg.get("model_path", None)
            if model_path is None:
                model_info = self.get_model_url(
                    FileInfo(
                        engine_type=cfg.engine_type,
                        ocr_version=cfg.ocr_version,
                        task_type=cfg.task_type,
                        lang_type=cfg.lang_type,
                        model_type=cfg.model_type,
                    )
                )
                model_path = model_root_dir / Path(model_info["model_dir"]).name
                download_params = DownloadFileInput(
                    file_url=model_info["model_dir"],
                    sha256=model_info["SHA256"],
                    save_path=model_path,
                    logger=logger,
                )
                DownloadFile.run(download_params)

            self.device_name = device_name
            self.task_type = cfg.task_type.value
            self.model_path = Path(model_path)
            self._verify_model(self.model_path)

            logger.info(f"Using {self.model_path}")
            logger.info(f"Using OpenVINO device: {self.device_name}")
            self.model = self.core.read_model(self.model_path)
            self.session = None
            self.compiled_shape = None
            self._requests = OrderedDict()
            self._lock = RLock()
            if self.device_name in DYNAMIC_OPENVINO_DEVICES:
                self.session = self._compile_dynamic_model()

        def __call__(self, input_content: np.ndarray) -> np.ndarray:
            try:
                with self._lock:
                    if self.device_name in DYNAMIC_OPENVINO_DEVICES:
                        self.session.infer(inputs=[input_content])
                        return self.session.get_output_tensor().data.copy()

                    prepared_input, metadata = self._prepare_input(input_content)
                    self.session = self._get_request(tuple(prepared_input.shape), metadata)
                    self.compiled_shape = tuple(prepared_input.shape)
                    self.session.infer(inputs=[prepared_input])
                    output = self.session.get_output_tensor().data
                    return self._prepare_output(output, metadata).copy()
            except Exception as exc:
                error_info = traceback.format_exc()
                raise OpenVINOError(error_info) from exc

        def _setup_openvino_cache(self, device_name: str) -> None:
            if not OPENVINO_CACHE_DIR:
                return

            cache_dir = Path(OPENVINO_CACHE_DIR)
            cache_dir.mkdir(parents=True, exist_ok=True)
            try:
                supported = self.core.get_property(device_name, "SUPPORTED_PROPERTIES")
                if "CACHE_DIR" in supported:
                    self.core.set_property(device_name, {"CACHE_DIR": str(cache_dir)})
                    logger.info("Using OpenVINO cache dir: %s", cache_dir)
            except Exception as exc:
                logger.warning("OpenVINO cache dir was not enabled: %s", exc)

        def _prepare_input(self, input_content: np.ndarray):
            input_shape = tuple(int(dim) for dim in input_content.shape)
            metadata = self._map_input_shape(input_shape)
            prepared_input = input_content

            scaled_shape = metadata["scaled_shape"]
            if scaled_shape != input_shape:
                prepared_input = resize_nchw(prepared_input, scaled_shape[2], scaled_shape[3])

            prepared_shape = metadata["prepared_shape"]
            prepared_input = pad_nchw(prepared_input, prepared_shape)

            if metadata["prepared_shape"] != metadata["original_shape"]:
                logger.info(
                    "Prepared %s input: original=%s scaled=%s prepared=%s scale=%.3f",
                    self.model_path.name,
                    metadata["original_shape"],
                    metadata["scaled_shape"],
                    metadata["prepared_shape"],
                    metadata["scale"],
                )
            return prepared_input, metadata

        def _map_input_shape(self, input_shape):
            metadata = {
                "original_shape": input_shape,
                "scaled_shape": input_shape,
                "prepared_shape": input_shape,
                "scale": 1.0,
                "crop_batch": input_shape[0] if len(input_shape) == 4 else None,
                "crop_spatial": input_shape[2:] if len(input_shape) == 4 else None,
            }
            if not OPENVINO_BUCKETS or len(input_shape) != 4:
                return metadata

            if self.task_type == "det":
                return self._map_det_shape(input_shape, metadata)
            if self.task_type == "cls":
                return self._map_cls_shape(input_shape, metadata)
            if self.task_type == "rec":
                return self._map_rec_shape(input_shape, metadata)
            return metadata

        def _map_det_shape(self, input_shape, metadata):
            n, c, h, w = input_shape
            scale = min(1.0, DET_MAX_HEIGHT / h, DET_MAX_WIDTH / w)
            if scale < 1.0:
                h = max(32, floor_to_32(h * scale))
                w = max(32, floor_to_32(w * scale))
                metadata["scale"] = scale
                metadata["scaled_shape"] = (n, c, h, w)
                metadata["crop_spatial"] = (h, w)

            bucket_h = ceil_to_bucket(h, DET_HEIGHT_BUCKETS)
            bucket_w = ceil_to_bucket(w, DET_WIDTH_BUCKETS)
            if bucket_h is None or bucket_w is None:
                logger.warning("No Det bucket for shape %s; compiling exact shape", input_shape)
                return metadata

            metadata["prepared_shape"] = (n, c, bucket_h, bucket_w)
            return metadata

        def _map_cls_shape(self, input_shape, metadata):
            n, c, h, w = input_shape
            bucket_n = ceil_to_bucket(n, CLS_BATCH_BUCKETS)
            if bucket_n is None:
                return metadata
            metadata["prepared_shape"] = (bucket_n, c, h, w)
            return metadata

        def _map_rec_shape(self, input_shape, metadata):
            n, c, h, w = input_shape
            bucket_n = ceil_to_bucket(n, REC_BATCH_BUCKETS)
            bucket_w = ceil_to_bucket(w, REC_WIDTH_BUCKETS)
            if bucket_n is None or bucket_w is None:
                return metadata
            metadata["prepared_shape"] = (bucket_n, c, h, bucket_w)
            return metadata

        def _prepare_output(self, output: np.ndarray, metadata) -> np.ndarray:
            crop_batch = metadata.get("crop_batch")
            if crop_batch is not None and output.ndim >= 1:
                output = output[:crop_batch]

            if self.task_type == "det" and output.ndim == 4:
                crop_h, crop_w = metadata["crop_spatial"]
                output = output[:, :, :crop_h, :crop_w]
            return output

        def _get_request(self, input_shape, metadata):
            request = self._requests.get(input_shape)
            if request is not None:
                self._requests.move_to_end(input_shape)
                return request

            request = self._compile_for_shape(input_shape, metadata)
            self._requests[input_shape] = request
            while len(self._requests) > OPENVINO_CACHE_SIZE:
                evicted_shape, _ = self._requests.popitem(last=False)
                logger.info("Evicted OpenVINO compiled shape: %s %s", self.model_path.name, evicted_shape)
            return request

        def _compile_dynamic_model(self):
            input_shape = self.model.inputs[0].partial_shape
            start_time = perf_counter()
            logger.info(
                "Compiling %s for OpenVINO device %s with dynamic input shape %s",
                self.model_path.name,
                self.device_name,
                input_shape,
            )
            compile_model = self.core.compile_model(model=self.model, device_name=self.device_name)
            elapsed = perf_counter() - start_time
            logger.info(
                "Compiled %s dynamic shape in %.3fs",
                self.model_path.name,
                elapsed,
            )
            return compile_model.create_infer_request()

        def _compile_for_shape(self, input_shape, metadata):
            input_shape = tuple(int(dim) for dim in input_shape)
            model = self.core.read_model(self.model_path)
            model.reshape({model.inputs[0].get_any_name(): input_shape})
            start_time = perf_counter()
            logger.info(
                "Compiling %s for OpenVINO device %s with input shape %s (original=%s, scale=%.3f)",
                self.model_path.name,
                self.device_name,
                input_shape,
                metadata["original_shape"],
                metadata["scale"],
            )
            compile_model = self.core.compile_model(model=model, device_name=self.device_name)
            elapsed = perf_counter() - start_time
            logger.info(
                "Compiled %s shape %s in %.3fs",
                self.model_path.name,
                input_shape,
                elapsed,
            )
            return compile_model.create_infer_request()

        def prewarm(self, input_shape) -> None:
            if self.device_name in DYNAMIC_OPENVINO_DEVICES:
                return

            with self._lock:
                metadata = self._map_input_shape(tuple(input_shape))
                self._get_request(metadata["prepared_shape"], metadata)

        def have_key(self, key: str = "character") -> bool:
            try:
                self.get_character_list(key)
                return True
            except OpenVINOError:
                return False

        def get_character_list(self, key: str = "character"):
            framework_info = self.get_rt_info_framework()
            if framework_info is None:
                raise OpenVINOError("Failed to get runtime framework info")

            if key not in framework_info:
                raise OpenVINOError(f"Key '{key}' not found in framework info")

            val = framework_info[key]
            if not hasattr(val, "value"):
                raise OpenVINOError(
                    f"Invalid value object for key '{key}': missing 'value' attribute"
                )

            value = getattr(val, "value", None)
            if value is None:
                raise OpenVINOError(f"Value is None for key '{key}'")

            return value.splitlines()

        def get_rt_info_framework(self):
            rt_info = self.model.get_rt_info()
            if "framework" not in rt_info:
                return None
            return rt_info["framework"]

        @staticmethod
        def _verify_model(model_path):
            if model_path is None:
                raise ValueError("model_path is None!")

            model_path = Path(model_path)
            if not model_path.exists():
                raise FileNotFoundError(f"{model_path} does not exists.")

            if not model_path.is_file():
                raise FileExistsError(f"{model_path} is not a file.")

    rapidocr_openvino.OpenVINOInferSession = OpenVINODeviceInferSession
    rapidocr_openvino_main.OpenVINOInferSession = OpenVINODeviceInferSession


patch_rapidocr_openvino_device(OPENVINO_DEVICE)

engine = RapidOCR(
    params={
        "Det.engine_type": EngineType.OPENVINO,
        "Cls.engine_type": EngineType.OPENVINO,
        "Rec.engine_type": EngineType.OPENVINO,
    }
)


def prewarm_openvino(engine: RapidOCR) -> None:
    if not OPENVINO_PREWARM:
        return

    prewarm_plan = [
        (engine.text_det.session, DET_PREWARM_SHAPES),
        (engine.text_cls.session, CLS_PREWARM_SHAPES),
        (engine.text_rec.session, REC_PREWARM_SHAPES),
    ]
    for session, shapes in prewarm_plan:
        for shape in shapes:
            try:
                session.prewarm(shape)
            except Exception as exc:
                logger.warning("OpenVINO prewarm failed for %s: %s", shape, exc)


prewarm_openvino(engine)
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
