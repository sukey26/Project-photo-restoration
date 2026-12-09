import time
import logging
import cv2
import numpy as np
from core.contracts import check_inputs, number, reply

logger = logging.getLogger(__name__)


def run(image, params=None, mask=None):
    start = time.perf_counter()
    try:
        params = check_inputs(image, params)
        brightness = number(params, "brightness", 0, -50, 50)
        contrast = number(params, "contrast", 1.0, 0.5, 1.5)
        saturation = number(params, "saturation", 1.0, 0.0, 2.0)
        # 保留原项目 enhance_contrast 的直方图均衡，默认关闭
        equalize_hist = params.get("equalize_hist", False)
        if type(equalize_hist) is not bool:
            raise ValueError("equalize_hist 必须是布尔值")
        # 围绕中灰色 128 调整对比度，再叠加亮度。
        work = image.astype(np.float32)
        work = (work - 128.0) * contrast + 128.0 + brightness
        out = np.rint(np.clip(work, 0, 255)).astype(np.uint8)
        if equalize_hist:
            yuv = cv2.cvtColor(out, cv2.COLOR_RGB2YUV)
            yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
            out = cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB)
        # 默认饱和度不变时跳过色彩转换，避免无谓的舍入。
        if saturation != 1.0:
            hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV)
            channel = hsv[:, :, 1].astype(np.float32)
            hsv[:, :, 1] = np.rint(np.clip(
                channel * saturation, 0, 255)).astype(np.uint8)
            out = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        used = {"brightness": brightness, "contrast": contrast,
                "saturation": saturation, "equalize_hist": equalize_hist}
        return reply(out, "adjust", start, True, "图像调整完成",
                     params=used)
    except ValueError as exc:
        return reply(image, "adjust", start, False, str(exc),
                     error_code="INVALID_INPUT_OR_PARAMS")
    except Exception:
        logger.exception("adjust failed")
        return reply(image, "adjust", start, False,
                     "调整失败，请检查图片和运行环境",
                     error_code="PROCESS_ERROR")
