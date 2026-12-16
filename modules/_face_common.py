from pathlib import Path
import cv2
import numpy as np
from core.contracts import number


def detect_boxes(image, params):
    if not hasattr(cv2, "CascadeClassifier"):
        raise RuntimeError("当前 OpenCV 缺少级联检测接口，请使用组内固定版本")

    default = (Path(__file__).resolve().parents[1] / "weights"
               / "haarcascade_frontalface_default.xml")
    bundled = (Path(getattr(getattr(cv2, "data", None), "haarcascades", ""))
               / "haarcascade_frontalface_default.xml")

    selected = params.get("cascade_path")
    if selected is not None and not isinstance(selected, str):
        raise ValueError("cascade_path 应为检测器文件路径字符串")

    path = Path(selected) if selected else (default if default.is_file() else bundled)

    # 先判断文件物理是否存在
    if not path.is_file():
        raise FileNotFoundError("请将人脸检测器 XML 放入项目 weights 文件夹")

    scale = number(params, "scale_factor", 1.1, 1.05, 1.5)
    neighbors = params.get("min_neighbors", 5)
    min_size = params.get("min_size", 24)

    if type(neighbors) is not int or not 1 <= neighbors <= 10:
        raise ValueError("min_neighbors 必须是 1 到 10 的整数")
    if type(min_size) is not int or not 24 <= min_size <= 200:
        raise ValueError("min_size 必须是 24 到 200 的整数")

    cascade = cv2.CascadeClassifier(str(path))
    # OpenCV坑：文件损坏/格式错误不会抛异常，cascade.empty()为True
    if cascade.empty():
        raise FileNotFoundError("人脸检测器加载失败，请检查 XML 是否完整")

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)  # 只用于检测，不改输出照片

    found = cascade.detectMultiScale(
        gray,
        scaleFactor=scale,
        minNeighbors=neighbors,
        minSize=(min_size, min_size)
    )

    h, w = image.shape[:2]
    boxes = []
    for x, y, bw, bh in found:
        x1, y1 = max(0, int(x)), max(0, int(y))
        x2, y2 = min(w, int(x + bw)), min(h, int(y + bh))
        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2 - x1, y2 - y1])

    boxes.sort(key=lambda b: (b[1], b[0]))
    used = {
        "scale_factor": scale,
        "min_neighbors": neighbors,
        "min_size": min_size
    }
    return boxes, used


def enhance_regions(image, boxes, strength, brightness):
    alpha = np.zeros(image.shape[:2], dtype=np.float32)
    for x, y, w, h in boxes:
        xx = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
        yy = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
        local = np.clip(1 - xx ** 2 - yy ** 2, 0, 1)
        region = alpha[y:y+h, x:x+w]
        # 多个人脸重叠时取最大权重，避免反复叠加增强
        alpha[y:y+h, x:x+w] = np.maximum(region, local)

    base = image.astype(np.float32)
    smooth = cv2.GaussianBlur(base, (3, 3), sigmaX=1.0)
    target = np.clip(base + strength * (base - smooth) + brightness, 0, 255)
    weight = alpha[:, :, None]
    out = np.rint(base * (1 - weight) + target * weight).astype(np.uint8)
    return out
