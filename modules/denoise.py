import time
import logging
import cv2
import numpy as np
from core.contracts import check_inputs, number, reply

logger = logging.getLogger(__name__)


def estimate_noise(image):
    """用拉普拉斯残差的 MAD 稳健估计 0~255 尺度下的噪声标准差。"""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    mad = np.median(np.abs(lap - np.median(lap)))
    # 拉普拉斯核平方和为 20，高斯分布下 MAD ≈ 0.6745σ
    return float(mad / 0.6745 / np.sqrt(20.0))


def estimate_impulse_ratio(image):
    """估计椒盐/黑白麻点占比：与 3×3 中值差异超过 80 的像素比例。"""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    med = cv2.medianBlur(gray, 3)
    diff = np.abs(gray.astype(np.int16) - med.astype(np.int16))
    return float(np.mean(diff > 80))


def run(image, params=None, mask=None):
    start = time.perf_counter()
    try:
        params = check_inputs(image, params)
        method = params.get("method", "median")
        kernel = params.get("kernel_size", 3)
        if method not in ("auto", "median", "gaussian", "nlm"):
            raise ValueError("method 只能是 auto、median、gaussian 或 nlm")
        if method != "auto" and (type(kernel) is not int
                                 or kernel not in (3, 5, 7)):
            raise ValueError("kernel_size 只能是整数 3、5、7")
        if method == "auto":
            # 先判断噪声类型：黑白麻点用中值，彩色颗粒用 NLM，干净图不动
            sigma = estimate_noise(image)
            impulse = estimate_impulse_ratio(image)
            if impulse > 0.005:
                kernel = 5 if impulse > 0.03 else 3
                out = cv2.medianBlur(image.copy(), kernel)
                used = {"method": method, "applied": "median",
                        "estimated_sigma": round(sigma, 2),
                        "impulse_ratio": round(impulse, 4),
                        "kernel_size": kernel}
            elif sigma < 1.5:
                out = image.copy()
                used = {"method": method, "applied": "none",
                        "estimated_sigma": round(sigma, 2),
                        "impulse_ratio": round(impulse, 4)}
            else:
                h = float(np.clip(sigma * 0.6, 3.0, 30.0))
                h_color = float(np.clip(sigma * 1.2, 6.0, 45.0))
                out = cv2.fastNlMeansDenoisingColored(
                    image.copy(), None, h, h_color, 7, 15)
                used = {"method": method, "applied": "nlm",
                        "estimated_sigma": round(sigma, 2),
                        "impulse_ratio": round(impulse, 4),
                        "h": round(h, 1), "h_color": round(h_color, 1),
                        "template_window": 7, "search_window": 15}
        elif method == "median":
            out = cv2.medianBlur(image.copy(), kernel)
            used = {"method": method, "kernel_size": kernel}
        elif method == "gaussian":
            sigma = number(params, "sigma", 0.0, 0.0, 3.0)
            out = cv2.GaussianBlur(
                image.copy(), (kernel, kernel), sigmaX=sigma)
            used = {"method": method, "kernel_size": kernel,
                    "sigma": sigma}
        else:
            # 保留原项目 fastNlMeansDenoisingColored 的去噪方式
            h = number(params, "h", 20.0, 0.0, 100.0)
            h_color = number(params, "h_color", 20.0, 0.0, 100.0)
            search_window = params.get("search_window", 21)
            if (type(search_window) is not int
                    or search_window < 3 or search_window % 2 == 0):
                raise ValueError("search_window 只能是大于等于 3 的奇数")
            out = cv2.fastNlMeansDenoisingColored(
                image.copy(), None, h, h_color, kernel, search_window)
            used = {"method": method, "kernel_size": kernel,
                    "h": h, "h_color": h_color,
                    "search_window": search_window}
        return reply(out, "denoise", start, True, "去噪完成",
                     params=used)
    except ValueError as exc:
        return reply(image, "denoise", start, False, str(exc),
                     error_code="INVALID_INPUT_OR_PARAMS")
    except Exception:
        logger.exception("denoise failed")
        return reply(image, "denoise", start, False,
                     "去噪失败，请检查图片和运行环境",
                     error_code="PROCESS_ERROR")
