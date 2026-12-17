import sys
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk, ImageDraw


root = tk.Tk()
root.withdraw()

if len(sys.argv) > 1:
    path = sys.argv[1]
else:
    path = filedialog.askopenfilename(title="打开工作原图", filetypes=[("PNG", "*.png")])
if not path:
    root.destroy()
    sys.exit()

with Image.open(path) as source:
    photo = source.convert("RGB")

w, h = photo.size
mask = Image.new("L", (w, h), 0)

scale = min(1.0, 1000 / w, 650 / h)
dw, dh = int(w * scale), int(h * scale)

root.deiconify()
root.title("Mask 标注工具")

toolbar = tk.Frame(root)
toolbar.pack()

tk.Label(toolbar, text="画笔直径（原图像素）").pack(side="left")
brush_size = tk.Scale(toolbar, from_=3, to=30, orient=tk.HORIZONTAL)
brush_size.set(7)
brush_size.pack(side="left")

eraser_mode = tk.BooleanVar(value=False)
tk.Checkbutton(toolbar, text="橡皮擦", variable=eraser_mode).pack(side="left")

canvas = tk.Canvas(root, width=dw, height=dh, highlightthickness=0)
canvas.pack()
img_tk = None
img_item = canvas.create_image(0, 0, anchor="nw")

prev_pos = None


def refresh():
    global img_tk
    red = Image.new("RGB", photo.size, (255, 0, 0))
    blend = Image.composite(Image.blend(photo, red, 0.45), photo, mask)
    img_tk = ImageTk.PhotoImage(blend.resize((dw, dh)))
    canvas.itemconfig(img_item, image=img_tk)


def to_original(x, y):
    return round(x / scale), round(y / scale)


def on_draw(event):
    global prev_pos
    x, y = to_original(event.x, event.y)
    draw = ImageDraw.Draw(mask)
    r = brush_size.get() / 2
    color = 0 if eraser_mode.get() else 255
    if prev_pos:
        draw.line([prev_pos, (x, y)], fill=color, width=int(brush_size.get()))
    draw.ellipse((x - r, y - r, x + r, y + r), fill=color)
    prev_pos = (x, y)
    refresh()


def on_release(event):
    global prev_pos
    prev_pos = None


def clear_mask():
    mask.paste(0, [0, 0, w, h])
    refresh()


def save_mask():
    out_path = filedialog.asksaveasfilename(
        title="保存 mask", defaultextension=".png",
        filetypes=[("PNG", "*.png")], initialfile="mask.png")
    if out_path:
        mask.save(out_path)
        messagebox.showinfo("完成", "Mask 保存成功，回到网页上传")


tk.Button(toolbar, text="清空", command=clear_mask).pack(side="left")
tk.Button(toolbar, text="保存 Mask", command=save_mask).pack(side="left")

canvas.bind("<B1-Motion>", on_draw)
canvas.bind("<Button-1>", on_draw)
canvas.bind("<ButtonRelease-1>", on_release)

refresh()
root.mainloop()
