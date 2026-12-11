import base64
import hashlib

import streamlit as st
from core.pipeline import run_pipeline
from modules import preprocess
import numpy as np
from PIL import Image
from io import BytesIO
from pathlib import Path


def show_photo(container, pixels, caption, preview_id):
    preview = Image.fromarray(pixels)
    preview.thumbnail((1600, 1600), Image.Resampling.LANCZOS)

    def png_url(picture):
        buffer = BytesIO()
        picture.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"

    full_url = png_url(preview)
    preview.thumbnail((320, 320), Image.Resampling.LANCZOS)
    thumb_url = png_url(preview)
    container.html(f"""
        <button class="photo-open" type="button" popovertarget="{preview_id}"
                aria-label="查看大图：{caption}">
            <img src="{thumb_url}" alt="" width="{preview.width}">
            <span>{caption} · 查看大图</span>
        </button>
        <section class="photo-preview" id="{preview_id}" popover="auto"
                 role="dialog" aria-labelledby="{preview_id}-title">
            <header>
                <strong id="{preview_id}-title">{caption}</strong>
                <button type="button" popovertarget="{preview_id}"
                        popovertargetaction="hide">关闭预览</button>
            </header>
            <img src="{full_url}" alt="{caption}">
        </section>
    """)


st.set_page_config(page_title="面向效率与质量协同优化的旧照片智能修复系统", layout="wide")
st.html("""
    <style>
    .photo-open { display: inline-grid; gap: .4rem; max-width: 100%; padding: 0;
        border: 0; background: transparent; color: inherit; cursor: zoom-in; }
    .photo-open img { max-width: 100%; height: auto; border-radius: .4rem; pointer-events: none; }
    .photo-open span { font-size: .875rem; }
    .photo-preview { box-sizing: border-box; margin: auto; padding: 1rem;
        width: min(92vw, 64rem); max-height: 92dvh; overflow: auto;
        border: 0; border-radius: .6rem; color: #202124; background: white; }
    .photo-preview::backdrop { background: rgba(0, 0, 0, .65); }
    .photo-preview header { display: flex; align-items: center; justify-content: space-between;
        gap: .5rem; margin-bottom: .6rem; }
    .photo-preview button { padding: .35rem .75rem; border: 1px solid #666;
        border-radius: .35rem; background: white; color: #222; cursor: pointer; }
    .photo-preview img { display: block; width: 100%; height: min(68dvh, 44rem);
        object-fit: contain; pointer-events: none; }
    </style>
""")
st.title("面向效率与质量协同优化的旧照片智能修复系统")

photo = st.file_uploader("上传一张旧照片", type=["jpg", "jpeg", "png"])

if photo is None:
    st.session_state.pop("photo_id", None)
    st.session_state.pop("adjust_result", None)
    st.info("请选择一张 JPG 或 PNG 照片")
    st.stop()

photo_id = hashlib.sha256(photo.getbuffer()).hexdigest()
if st.session_state.get("photo_id") != photo_id:
    st.session_state["photo_id"] = photo_id
    for key in ("adjust_result", "brightness_input", "contrast_input"):
        st.session_state.pop(key, None)

try:
    image = preprocess.load(photo)
except (OSError, ValueError):
    st.error("照片读取失败，请重新选择一张 JPG 或 PNG 照片")
    st.stop()

height, width = image.shape[:2]
show_photo(st, image, f"上传的原图 · {width} × {height} 像素", "uploaded-preview")
st.subheader("照片质量检测")

# 把彩色照片转成灰度图，每个像素的亮度范围是 0～255
gray = np.asarray(Image.fromarray(image).convert("L"))

# 统计亮度低于 60 的像素占整张图的比例
dark_ratio = np.mean(gray < 60)
st.metric("暗像素占比", f"{dark_ratio:.1%}")

if dark_ratio >= 0.5:
    st.info("这张照片的暗部较多，如果希望画面更亮，可以尝试调高亮度。")
else:
    st.write("按当前规则，暂未检测到整体偏暗。")

# 用第 5 和第 95 百分位代表较暗、较亮的灰度，减少少量极端像素的影响
p5, p95 = np.percentile(gray, [5, 95])
contrast_range = p95 - p5

st.metric("亮暗差（灰度级）", f"{contrast_range:.1f}")

if gray.min() == gray.max():
    st.write("整张图的亮度相同，没有可增强的明暗层次。")
elif contrast_range < 80:
    st.info("这张照片的亮暗差较小，可以尝试提高对比度。")
else:
    st.write("按当前规则，暂未检测到低对比度。")

st.subheader("亮度与对比度调整")
suggested_brightness = 30 if dark_ratio >= 0.5 else 0
suggested_contrast = 1.1 if gray.min() != gray.max() and contrast_range < 80 else 1.0
brightness = st.slider("亮度", -50, 50, suggested_brightness, key="brightness_input")
contrast = st.slider("对比度", 0.5, 1.5, suggested_contrast, 0.1, key="contrast_input")

if st.button("开始修复"):
    params = {"brightness": brightness, "contrast": contrast}
    with st.spinner("正在调整照片…"):
        st.session_state["adjust_result"] = run_pipeline(image, [{"name": "adjust", "params": params}])

result = st.session_state.get("adjust_result")
if result is not None:
    if result["success"]:
        left, right = st.columns(2)
        show_photo(left, image, "修复前", "before-preview")
        show_photo(right, result["image"], "修复后", "after-preview")
        used = result["metadata"]["steps"][-1]["metadata"]["params"]
        st.caption(f"上次运行使用的亮度为 {used['brightness']:g}，对比度为 {used['contrast']:.1f}。")
        buffer = BytesIO()
        Image.fromarray(result["image"]).save(buffer, format="PNG")

        st.download_button(
            "下载修复后的照片",
            data=buffer.getvalue(),
            file_name=f"{Path(photo.name).stem}_修复后.png",
            mime="image/png",
        )
    else:
        st.error(result["message"])
