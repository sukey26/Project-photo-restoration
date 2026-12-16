from io import BytesIO

import numpy as np
from PIL import Image


def check_mask(mask, shape):
    if (not isinstance(mask, np.ndarray) or mask.dtype != np.uint8
            or mask.ndim != 2 or mask.shape != tuple(shape)):
        raise ValueError("Mask 必须是与工作原图同尺寸的 uint8 单通道图")

    if not np.isin(mask, [0, 255]).all():
        raise ValueError("Mask 只能包含 0 和 255")

    count = np.count_nonzero(mask)
    if count == 0:
        raise ValueError("Mask 没有白色区域，请先标注需要修复的位置")
    if count == mask.size:
        raise ValueError("Mask 全白，没有可参考的周围区域")
    return mask.copy()


def load_mask(data, shape):
    if not data or len(data) > 5 * 1024 * 1024:
        raise ValueError("请上传不超过 5 MB 的 PNG Mask")
    h, w = shape

    with Image.open(BytesIO(data)) as im:
        if im.format != "PNG":
            raise ValueError("Mask 只支持 PNG")
        if im.size != (w, h):
            raise ValueError(f"Mask 应为 {w}×{h}，请按工作原图重新标注")

        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, "black")
        gray = np.array(Image.alpha_composite(bg, rgba).convert("L"))

    binary = np.where(gray >= 128, 255, 0).astype(np.uint8)
    return check_mask(binary, shape)


def overlay_mask(image, mask):
    preview = image.copy()
    select = mask == 255
    color = np.array([255, 0, 0], dtype=np.float32)
    preview[select] = np.rint(0.55 * image[select] + 0.45 * color)
    return preview
