from rapidocr import RapidOCR
from rapidocr.utils.log import logger
from rapidocr.utils.typings import EngineType

from openvino_config import (
    CLS_PREWARM_SHAPES,
    DET_PREWARM_SHAPES,
    OPENVINO_PREWARM,
    REC_PREWARM_SHAPES,
)
from openvino_session import patch_rapidocr_openvino_device


def create_engine(openvino_device: str) -> RapidOCR:
    patch_rapidocr_openvino_device(openvino_device)
    engine = RapidOCR(
        params={
            "Det.engine_type": EngineType.OPENVINO,
            "Cls.engine_type": EngineType.OPENVINO,
            "Rec.engine_type": EngineType.OPENVINO,
        }
    )
    prewarm_openvino(engine)
    return engine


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
