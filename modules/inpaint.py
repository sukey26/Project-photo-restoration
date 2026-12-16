import time
import logging

import cv2
import numpy as np

from core.contracts import check_inputs, number, reply
from core.mask_utils import check_mask


logger = logging.getLogger(__name__)


def run(image, params=None, mask=None):
    start = time.perf_counter()
    try:
        params = check_inputs(image, params)
        if mask is None:
            return reply(image, "inpaint", start, False,
                         "请先涂抹或上传需要修复的区域",
                         error_code="MASK_REQUIRED")
        try:
            selected = check_mask(mask, image.shape[:2])
        except ValueError as exc:
            return reply(image, "inpaint", start, False, str(exc),
                         error_code="INVALID_MASK")

        method = params.get("method", "ns")
        if method not in ("telea", "ns"):
            raise ValueError("method 只能是 telea 或 ns")

        radius = number(params, "radius", 1, 1, 5)
        flag = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS

        # 形态学闭合，填补 mask 细小缺口，再柔化边缘
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        selected = cv2.morphologyEx(selected, cv2.MORPH_CLOSE, kernel)
        mask_smooth = cv2.GaussianBlur(selected, (3, 3), 0.3)

        bgr = cv2.cvtColor(image.copy(), cv2.COLOR_RGB2BGR)
        # 轻度降噪，保住老照片颗粒，不磨平纹理
        bgr_pre = cv2.bilateralFilter(bgr, d=3, sigmaColor=8, sigmaSpace=8)

        repaired_bgr = cv2.inpaint(bgr_pre, mask_smooth, radius, flag)
        repaired_rgb = cv2.cvtColor(repaired_bgr, cv2.COLOR_BGR2RGB)

        mask_bin = (selected > 127).astype(np.uint8)
        alpha = 0.8
        blend = cv2.addWeighted(repaired_rgb, alpha, image, 1 - alpha, 0)

        out = image.copy()
        out[mask_bin > 0] = blend[mask_bin > 0]

        return reply(out, "inpaint", start, True, "局部修复完成",
                     params={"method": method, "radius": radius},
                     mask_fraction=float(np.count_nonzero(selected) / selected.size))

    except ValueError as exc:
        return reply(image, "inpaint", start, False, str(exc),
                     error_code="INVALID_INPUT_OR_PARAMS")
    except Exception:
        logger.exception("inpaint failed")
        return reply(image, "inpaint", start, False,
                     "局部修复失败，请检查图片和运行环境",
                     error_code="PROCESS_ERROR")
