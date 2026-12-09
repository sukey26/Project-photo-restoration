import time
import math
import numpy as np


def valid_rgb(image):
    return (isinstance(image, np.ndarray)
            and image.dtype == np.uint8 and image.ndim == 3
            and image.shape[2] == 3 and image.size > 0)


def check_inputs(image, params):
    if not valid_rgb(image):
        raise ValueError("图片必须是 RGB uint8，形状为 H×W×3")
    if params is None:
        return {}
    if not isinstance(params, dict):
        raise ValueError("params 必须是字典或 None")
    return params


def number(params, key, default, low, high):
    value = params.get(key, default)
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not low <= value <= high):
        raise ValueError(f"{key} 必须是 {low} 到 {high} 的有限数值")
    return float(value)


def reply(image, module, start, success, message, **extra):
    metadata = {"module": module, "device": "cpu",
                "elapsed_ms": round((time.perf_counter() - start) * 1000, 2)}
    metadata.update(extra)
    return {"success": success,
            "image": image.copy() if valid_rgb(image) else None,
            "message": message, "metadata": metadata}
