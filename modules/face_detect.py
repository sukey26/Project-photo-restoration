import time
import logging
import numpy as np
from core.contracts import check_inputs, number, reply
from modules._face_common import detect_boxes

logger = logging.getLogger(__name__)


def run(image: np.ndarray, params=None, mask=None):
    """
    人脸检测对外入口
    :param image: RGB uint8 H×W×3 图像数组
    :param params: 参数字典或None
    :param mask: 统一签名占位，本模块不使用
    :return: 统一reply字典，image为干净原图副本，boxes放在metadata
    """
    start = time.perf_counter()
    try:
        params = check_inputs(image, params)

        scale = number(params, "scale_factor", 1.1, 1.05, 1.5)
        min_neighbors = int(number(params, "min_neighbors", 5, 1, 10))
        min_size = int(number(params, "min_size", 24, 24, 200))

        boxes, used_params = detect_boxes(image, {
            "scale_factor": scale,
            "min_neighbors": min_neighbors,
            "min_size": min_size
        })

        message = f"检测到 {len(boxes)} 个人脸候选框，请核对位置" if boxes else "未检测到人脸，未修改图像"
        status = "detected" if boxes else "no_face"

        return reply(
            image,
            module="face_detect",
            start=start,
            success=True,
            message=message,
            boxes=boxes,
            face_count=len(boxes),
            params=used_params,
            status=status
        )

    except FileNotFoundError as exc:
        return reply(image, "face_detect", start, False, str(exc), error_code="DETECTOR_MISSING")
    except ValueError as exc:
        return reply(image, "face_detect", start, False, str(exc), error_code="INVALID_INPUT_OR_PARAMS")
    except Exception:
        logger.exception("face_detect run error")
        return reply(
            image, "face_detect", start, False,
            "人脸检测失败，请检查 OpenCV 版本和 XML 文件",
            error_code="PROCESS_ERROR"
        )
