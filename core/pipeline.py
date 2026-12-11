import logging

from core.contracts import valid_rgb
from core.registry import REGISTRY

logger = logging.getLogger(__name__)


def run_pipeline(image, steps):
    if not valid_rgb(image):
        raise ValueError("输入图片必须是 RGB 三通道 uint8 数组")
    current = image.copy()
    logs = []
    if not steps:
        return {"success": False, "image": current, "message": "请先选择修复功能",
                "metadata": {"steps": logs}}

    for step in steps:
        name = step["name"]
        try:
            mask = step.get("mask")
            result = REGISTRY[name](current.copy(), params=step.get("params", {}),
                                    mask=None if mask is None else mask.copy())
            if not isinstance(result["message"], str) or not isinstance(result["metadata"], dict):
                raise ValueError("模块返回格式有误")
            ok = result["success"] is True
            message = result["message"]
            if ok and (not valid_rgb(result["image"]) or result["image"].shape != current.shape):
                raise ValueError("输出图片格式或尺寸有误")
        except Exception:
            logger.exception("修复步骤失败: %s", name)
            ok, message = False, "无法执行该修复步骤，请检查模块与参数。"
            result = {"metadata": {}}
        logs.append({"name": name, "success": ok, "message": message, "metadata": result["metadata"]})
        if not ok:
            return {"success": False, "image": current, "message": message, "metadata": {"steps": logs}}
        current = result["image"].copy()
    return {"success": True, "image": current, "message": "修复完成", "metadata": {"steps": logs}}
