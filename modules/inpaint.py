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

        # mask 精细化：收缩 + 极轻微柔化
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        mask_eroded = cv2.morphologyEx(selected, cv2.MORPH_ERODE, kernel)
        mask_smooth = cv2.GaussianBlur(mask_eroded, (3, 3), 0.3)

        bgr = cv2.cvtColor(image.copy(), cv2.COLOR_RGB2BGR)
        # 极轻降噪，保住老照片颗粒质感
        bgr_pre = cv2.bilateralFilter(bgr, d=3, sigmaColor=8, sigmaSpace=8)

        repaired_bgr = cv2.inpaint(bgr_pre, mask_smooth, radius, flag)
        repaired_rgb = cv2.cvtColor(repaired_bgr, cv2.COLOR_BGR2RGB)

        # 融合权重 0.75，优先把裂缝填上
        mask_bin = (selected > 127).astype(np.uint8)
        alpha = 0.75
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
