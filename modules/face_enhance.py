import time
import logging

from core.contracts import check_inputs, number, reply
from modules._face_common import detect_boxes, enhance_regions


logger = logging.getLogger(__name__)


def run(image, params=None, mask=None):
    start = time.perf_counter()
    try:
        params = check_inputs(image, params)
        strength = params.get("strength", 0.4)
        brightness = params.get("brightness", 0)

        # 手动范围校验
        if not (0.0 <= strength <= 1.0):
            return reply(
                image, "face_enhance", start, False,
                f"strength {strength} 非法，范围 [0.0, 1.0]",
                error_code="INVALID_INPUT_OR_PARAMS"
            )
        if not (-20 <= brightness <= 20):
            return reply(
                image, "face_enhance", start, False,
                f"brightness {brightness} 非法，范围 [-20, 20]",
                error_code="INVALID_INPUT_OR_PARAMS"
            )

        boxes, detector_params = detect_boxes(image, params)
        used = {
            "strength": strength,
            "brightness": brightness,
            "detector": detector_params
        }

        if not boxes:
            return reply(
                image, "face_enhance", start, True,
                "未检测到人脸，未执行局部增强",
                boxes=[],
                face_count=0,
                params=used,
                status="no_face"
            )

        out = enhance_regions(image, boxes, strength, brightness)
        return reply(
            out, "face_enhance", start, True,
            "人脸局部增强完成，请检查检测位置与细节",
            boxes=boxes,
            face_count=len(boxes),
            params=used,
            status="enhanced"
        )

    except FileNotFoundError as exc:
        return reply(
            image, "face_enhance", start, False, str(exc),
            error_code="DETECTOR_MISSING"
        )
    except Exception:
        logger.exception("face_enhance failed")
        return reply(
            image, "face_enhance", start, False,
            "人脸增强失败，请检查 OpenCV 版本和 XML 文件",
            error_code="PROCESS_ERROR"
        )
