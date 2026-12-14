from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps

from modules.face_detect import run as face_detect
from modules.face_enhance import run as face_enhance


# 读取测试人脸图片 samples/portrait.jpg
with Image.open("samples/portrait.jpg") as im:
    image = np.array(ImageOps.exif_transpose(im).convert("RGB"))

Path("outputs").mkdir(exist_ok=True)

# 执行人脸检测
detected = face_detect(image)
print(detected["success"], detected["message"], detected["metadata"])
if not detected["success"]:
    raise SystemExit("请先解决检测器或输入错误")

# 仅在预览副本画绿色框，输出原图不带框
preview = detected["image"].copy()
for x, y, w, h in detected["metadata"]["boxes"]:
    cv2.rectangle(preview, (x, y), (x+w-1, y+h-1), (0, 255, 0), 2)

Image.fromarray(preview).save("outputs/d_detect_preview.png")

# 执行人脸局部增强
result = face_enhance(image, {"strength": 0.4, "brightness": 8})
print(result["success"], result["message"], result["metadata"])
if result["success"]:
    Image.fromarray(result["image"]).save("outputs/d_enhanced.png")

print("✅ demo执行完成，图片保存在 outputs/ 文件夹")
