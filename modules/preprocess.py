import time
import logging
import cv2
import numpy as np
from PIL import Image, ImageOps
from core.contracts import reply

logger = logging.getLogger(__name__)


def load(source):
    """读取上传文件、路径或字节流，修正 EXIF 方向并统一为 RGB uint8 数组。"""
    with Image.open(source) as im:
        return np.array(ImageOps.exif_transpose(im).convert("RGB"))


def _to_rgb(image):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 \
            or image.size == 0:
        raise ValueError("图片必须是 uint8 数组")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.ndim == 3:
        channels = image.shape[2]
        if channels == 1:
            return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2RGB)
        if channels == 3:
            return image.copy()
        if channels == 4:
            return cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    raise ValueError("图片必须是 H×W、H×W×1、H×W×3 或 H×W×4 的 uint8 数组")


def run(image, params=None, mask=None):
    start = time.perf_counter()
    try:
        if params is None:
            params = {}
        if not isinstance(params, dict):
            raise ValueError("params 必须是字典或 None")
        original_shape = getattr(image, "shape", None)
        out = _to_rgb(image)
        max_side = params.get("max_side", 0)
        if isinstance(max_side, bool) or not isinstance(max_side, int) \
                or max_side < 0:
            raise ValueError("max_side 必须是不小于 0 的整数")
        resized = False
        if max_side and max(out.shape[:2]) > max_side:
            h, w = out.shape[:2]
            scale = max_side / float(max(h, w))
            out = cv2.resize(
                out, (max(1, round(w * scale)), max(1, round(h * scale))),
                interpolation=cv2.INTER_AREA)
            resized = True
        return reply(out, "preprocess", start, True, "预处理完成",
                     params={"max_side": max_side},
                     original_shape=original_shape, resized=resized)
    except ValueError as exc:
        return reply(image, "preprocess", start, False, str(exc),
                     error_code="INVALID_INPUT_OR_PARAMS")
    except Exception:
        logger.exception("preprocess failed")
        return reply(image, "preprocess", start, False,
                     "预处理失败，请检查图片和运行环境",
                     error_code="PROCESS_ERROR")
