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

import io
import os
from pathlib import Path
import traceback

import numpy as np
import rapidocr.inference_engine.openvino as rapidocr_openvino
import rapidocr.inference_engine.openvino.main as rapidocr_openvino_main


OPENVINO_DEVICE = os.getenv("OCR_OPENVINO_DEVICE", "NPU")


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
            self.model_path = Path(model_path)
            self._verify_model(self.model_path)

            logger.info(f"Using {self.model_path}")
            logger.info(f"Using OpenVINO device: {self.device_name}")
            self.model = self.core.read_model(self.model_path)
            self.session = None
            self.compiled_shape = None

        def __call__(self, input_content: np.ndarray) -> np.ndarray:
            try:
                self._compile_for_shape(input_content.shape)
                self.session.infer(inputs=[input_content])
                return self.session.get_output_tensor().data
            except Exception as exc:
                error_info = traceback.format_exc()
                raise OpenVINOError(error_info) from exc

        def _compile_for_shape(self, input_shape) -> None:
            input_shape = tuple(int(dim) for dim in input_shape)
            if self.session is not None and input_shape == self.compiled_shape:
                return

            model = self.core.read_model(self.model_path)
            model.reshape({model.inputs[0].get_any_name(): input_shape})
            logger.info(
                "Compiling %s for OpenVINO device %s with input shape %s",
                self.model_path.name,
                self.device_name,
                input_shape,
            )
            compile_model = self.core.compile_model(model=model, device_name=self.device_name)
            self.session = compile_model.create_infer_request()
            self.compiled_shape = input_shape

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
