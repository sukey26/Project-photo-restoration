from pathlib import Path
from PIL import Image

from modules import adjust, denoise, preprocess

image = preprocess.load("samples/old_photo.jpg")

steps = [
    ("denoise", denoise.run, {"method": "median", "kernel_size": 3}),
    ("adjust", adjust.run, {"brightness": 10, "contrast": 1.1,
                            "saturation": 1.0}),
]
Path("outputs").mkdir(exist_ok=True)
current = image.copy()
for name, func, params in steps:
    result = func(current, params=params)
    print(name, result["success"], result["message"])
    print(result["metadata"])
    if not result["success"]:
        break
    current = result["image"]
    Image.fromarray(current).save(f"outputs/b_{name}.png")
