from functools import partial
from importlib import import_module
import logging

from modules import adjust, denoise, face_detect, face_enhance, inpaint

logger = logging.getLogger(__name__)
GPU_ADAPTERS = {"gfpgan": "models.gfpgan_adapter", "lama": "models.lama_adapter"}


def gpu_unavailable_reason(name, params):
    """Return a reason when a GPU task cannot start."""
    try:
        adapter = import_module(GPU_ADAPTERS[name])
        status = adapter.check_available(params)
        if not status["available"]:
            return "模型文件或源码缺失，请在 E 的环境中检查 PHOTO_RESTORE_E_ROOT。"
        import torch
        if not torch.cuda.is_available():
            return "当前环境检测不到 CUDA GPU，请在 E 的 GPU 主机运行。"
    except Exception:
        logger.exception("高级修复环境检查失败: %s", name)
        return "高级修复环境检查失败，请检查 E 的模型依赖和运行日志。"
    return None


def run_gpu_adapter(name, image, params=None, mask=None):
    return import_module(GPU_ADAPTERS[name]).run(image, params=params, mask=mask)


REGISTRY = {
    "adjust": adjust.run,
    "denoise": denoise.run,
    "inpaint": inpaint.run,
    "face_detect": face_detect.run,
    "face_enhance": face_enhance.run,
    "gfpgan": partial(run_gpu_adapter, "gfpgan"),
    "lama": partial(run_gpu_adapter, "lama"),
}

TASK_REGISTRY = {name: REGISTRY[name] for name in ("face_detect", "face_enhance")}


def get_task(name: str):
    if name not in TASK_REGISTRY:
        raise KeyError(f"Unknown face task: {name}")
    return TASK_REGISTRY[name]
