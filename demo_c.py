from pathlib import Path

import numpy as np
from PIL import Image

from modules import inpaint
from core.mask_utils import overlay_mask


clean = np.full((64, 96, 3), [90, 130, 170], dtype=np.uint8)
damaged = clean.copy()
mask = np.zeros(clean.shape[:2], dtype=np.uint8)

damaged[12:52, 47:49] = 255
mask[12:52, 46:50] = 255

result = inpaint.run(damaged, {"method": "telea", "radius": 3}, mask)
print(result["success"], result["message"], result["metadata"])

if not result["success"]:
    raise SystemExit("请先解决错误，再保存结果")

out_dir = Path("outputs")
if not out_dir.exists():
    out_dir.mkdir()

images = {"c_clean": clean, "c_damaged": damaged,
          "c_mask": mask, "c_overlay": overlay_mask(damaged, mask),
          "c_repaired": result["image"]}

for name, image in images.items():
    Image.fromarray(image).save(f"outputs/{name}.png")

selected = mask == 255
before = damaged[selected].astype(float) - clean[selected].astype(float)
after = result["image"][selected].astype(float) - clean[selected].astype(float)
print("Mask 内 MSE", np.mean(before**2), "->", np.mean(after**2))
