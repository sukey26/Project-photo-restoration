import sys
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk, ImageDraw


root = tk.Tk()
root.withdraw()

# 新增：优先读取命令行参数
if len(sys.argv) > 1:
    path = sys.argv[1]
else:
    path = filedialog.askopenfilename(title="打开 A 页面下载的工作原图",
                                      filetypes=[("PNG", "*.png")])

if not path:
    root.destroy()
    raise SystemExit

with Image.open(path) as source:
    photo = source.convert("RGB")

w, h = photo.size
scale = min(1.0, 1000 / w, 650 / h)
dw, dh = max(1, round(w * scale)), max(1, round(h * scale))

mask = Image.new("L", (w, h), 0)

root.deiconify()
root.title("C 的本地 Mask 标注工具")

toolbar = tk.Frame(root)
toolbar.pack()

tk.Label(toolbar, text="画笔直径 按工作原图像素计算").pack(side="left")
brush = tk.Scale(toolbar, from_=3, to=30, orient="horizontal")
brush.set(7)
brush.pack(side="left")

eraser = tk.BooleanVar(value=False)
tk.Checkbutton(toolbar, text="橡皮擦", variable=eraser).pack(side="left")

canvas = tk.Canvas(root, width=dw, height=dh, highlightthickness=0)
canvas.pack()
item = canvas.create_image(0, 0, anchor="nw")

previous = None


def refresh():
    red = Image.new("RGB", photo.size, (255, 0, 0))
    tinted = Image.blend(photo, red, 0.45)
    view = Image.composite(tinted, photo, mask)
    canvas.preview = ImageTk.PhotoImage(view.resize((dw, dh)))
    canvas.itemconfigure(item, image=canvas.preview)


def point(event):
    return (min(w - 1, max(0, round(event.x * w / dw))),
            min(h - 1, max(0, round(event.y * h / dh))))


def paint(event):
    global previous
    current = point(event)
    draw = ImageDraw.Draw(mask)
    diameter = brush.get()
    color = 0 if eraser.get() else 255
    if previous is not None:
        draw.line([previous, current], fill=color, width=diameter)
    x, y = current
    r = diameter / 2
    draw.ellipse((x - r, y - r, x + r, y + r), fill=color)
    previous = current
    refresh()


def release(event):
    global previous
    previous = None


def clear():
    mask.paste(0, (0, 0, w, h))
    refresh()


def save():
    target = filedialog.asksaveasfilename(
        title="保存黑白 Mask", defaultextension=".png",
        initialfile="mask.png", filetypes=[("PNG", "*.png")])
    if target:
        mask.save(target)
        messagebox.showinfo("保存完成", "请回到页面上传这个黑白 Mask")


canvas.bind("<Button-1>", paint)
canvas.bind("<B1-Motion>", paint)
root.bind("<ButtonRelease-1>", release)

tk.Button(toolbar, text="全部清除", command=clear).pack(side="left")
tk.Button(toolbar, text="保存 Mask", command=save).pack(side="left")

refresh()
root.mainloop()
