import os


def normalize_openvino_device(device_name: str) -> str:
    normalized_name = device_name.strip()
    lower_name = normalized_name.lower()
    if lower_name in {"cpu", "npu"}:
        return lower_name.upper()
    if lower_name in {"gpu0", "gpu.0"}:
        return "GPU.0"
    return normalized_name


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
