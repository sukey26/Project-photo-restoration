import base64
import hashlib

import streamlit as st
from core.pipeline import run_pipeline
from core.registry import gpu_unavailable_reason
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from io import BytesIO
from pathlib import Path
from ui.mask_editor import render_mask_editor


def gray_statistics(gray_image):
    # 第 5 和第 95 百分位可以减小少量极端亮、暗像素对结果的影响。
    p5, p95 = np.percentile(gray_image, [5, 95])
    return gray_image.mean(), np.mean(gray_image < 60), p95 - p5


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

photo = st.file_uploader(
    "上传一张旧照片", type=["jpg", "jpeg", "png"], max_upload_size=10
)

if photo is None:
    for key in ("photo_id", "working_photo", "adjust_result", "c_mask_state"):
        st.session_state.pop(key, None)
    st.info("请选择一张 JPG 或 PNG 照片")
    st.stop()

photo_id = hashlib.sha256(photo.getbuffer()).hexdigest()
if st.session_state.get("photo_id") != photo_id or "working_photo" not in st.session_state:
    for key in ("working_photo", "adjust_result", "brightness_input", "contrast_input",
                "denoise_input", "inpaint_input", "c_mask_state", "face_task_input"):
        st.session_state.pop(key, None)

    try:
        with Image.open(BytesIO(photo.getvalue()), formats=["JPEG", "PNG"]) as source:
            if source.width * source.height > 12_000_000:
                st.error("照片超过 1200 万像素，请缩小后再上传。")
                st.stop()
            oriented = ImageOps.exif_transpose(source)
            original_size = oriented.size
            rgba = oriented.convert("RGBA")
            working = Image.new("RGB", original_size, "white")
            working.paste(rgba, mask=rgba.getchannel("A"))
            working.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
            st.session_state["working_photo"] = (np.array(working), original_size)
            st.session_state["photo_id"] = photo_id
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        st.error("照片无法读取，请检查文件是否完整，并选择 JPG 或 PNG 图片。")
        st.stop()

image, original_size = st.session_state["working_photo"]
height, width = image.shape[:2]
show_photo(st, image, f"工作原图 · {width} × {height} 像素", "uploaded-preview")
if original_size != (width, height):
    st.caption(f"上传尺寸为 {original_size[0]} × {original_size[1]}，"
               f"本次修复和下载使用 {width} × {height} 像素。")
st.subheader("照片质量检测")

# 把彩色照片转成灰度图，每个像素的亮度范围是 0～255
gray = np.asarray(Image.fromarray(image).convert("L"))

# 统计亮度低于 60 的像素占整张图的比例
mean_gray, dark_ratio, contrast_range = gray_statistics(gray)
st.metric("暗像素占比", f"{dark_ratio:.1%}")

if dark_ratio >= 0.5:
    st.info("这张照片的暗部较多，如果希望画面更亮，可以尝试调高亮度。")
else:
    st.write("按当前规则，暂未检测到整体偏暗。")

st.metric("亮暗差（灰度级）", f"{contrast_range:.1f}")

if gray.min() == gray.max():
    st.write("整张图的亮度相同，没有可增强的明暗层次。")
elif contrast_range < 80:
    st.info("这张照片的亮暗差较小，可以尝试提高对比度。")
else:
    st.write("按当前规则，暂未检测到低对比度。")

st.subheader("修复设置")
mode = st.radio("修复模式", ["快速修复（CPU）", "高级修复（GPU）"], horizontal=True)
advanced = mode == "高级修复（GPU）"
gpu_labels = {"gfpgan": "GFPGAN 人脸修复", "lama": "LaMa 缺损补全"}
gpu_task = None
gpu_blocked = None
gpu_params = {"device": "cuda", "variant": "finetuned"}
gpu_mask = None
if advanced:
    gpu_task = st.selectbox("高级修复功能", list(gpu_labels), format_func=gpu_labels.get)
    if min(height, width) < 8 or height * width > 1024 * 1024:
        gpu_blocked = "请使用最短边至少 8 像素、总像素不超过 1024×1024 的工作图。"
    else:
        gpu_blocked = gpu_unavailable_reason(gpu_task, gpu_params)
    if gpu_blocked:
        st.info(gpu_blocked)
    elif gpu_task == "lama":
        gpu_mask = render_mask_editor(image, photo_id)
use_inpaint = st.checkbox("局部修复划痕与污点", key="inpaint_input", disabled=advanced)
local_repair = use_inpaint and not advanced
mask = render_mask_editor(image, photo_id) if local_repair else None
face_labels = {"": "关闭", "face_detect": "人脸检测", "face_enhance": "人脸局部增强"}
face_task = st.selectbox(
    "人脸处理", list(face_labels), format_func=face_labels.get,
    key="face_task_input", disabled=advanced or local_repair,
)
if advanced or local_repair:
    face_task = ""
basic_disabled = advanced or local_repair or bool(face_task)
use_denoise = st.checkbox("启用自动去噪", key="denoise_input",
                          help="先检测噪声，再决定是否滤波，之后调整亮度和对比度。", disabled=basic_disabled)
suggested_brightness = 30 if dark_ratio >= 0.5 else 0
suggested_contrast = 1.1 if gray.min() != gray.max() and contrast_range < 80 else 1.0
brightness = st.slider("亮度", -50, 50, suggested_brightness, key="brightness_input", disabled=basic_disabled)
contrast = st.slider("对比度", 0.5, 1.5, suggested_contrast, 0.1, key="contrast_input", disabled=basic_disabled)

missing_mask = (local_repair and mask is None) or (gpu_task == "lama" and gpu_mask is None)
if st.button("开始修复", disabled=bool(gpu_blocked) or missing_mask):
    steps = []
    if advanced:
        steps.append({"name": gpu_task, "params": gpu_params, "mask": gpu_mask})
    elif local_repair:
        steps.append({"name": "inpaint", "params": {"method": "telea", "radius": 3}, "mask": mask})
    elif face_task:
        params = {"strength": 0.4, "brightness": 8} if face_task == "face_enhance" else {}
        steps.append({"name": face_task, "params": params})
    else:
        if use_denoise:
            steps.append({"name": "denoise", "params": {"method": "auto"}})
        params = {"brightness": brightness, "contrast": contrast}
        steps.append({"name": "adjust", "params": params})
    with st.spinner("正在修复照片…"):
        st.session_state["adjust_result"] = run_pipeline(image, steps)

result = st.session_state.get("adjust_result")
if result is not None:
    logs = result["metadata"]["steps"]
    device = "GPU" if any(step["name"] in gpu_labels for step in logs) else "CPU"
    st.subheader(f"上次 {device} 修复结果")
    st.button("恢复原图", on_click=st.session_state.pop, args=("adjust_result", None))
    completed = [step for step in logs if step["success"]]
    detection = next((step for step in completed if step["name"] == "face_detect"), None)
    label = "修复后"
    if not result["success"]:
        if completed:
            label = "部分修复结果"
            st.warning(f"修复未全部完成，已保留最后成功步骤的图像。{result['message']}")
        else:
            label = "原图（修复失败）"
            st.error(result["message"])

    preview = result["image"]
    if detection is not None:
        label = "人脸检测预览"
        preview = Image.fromarray(preview)
        draw = ImageDraw.Draw(preview)
        for x, y, width, height in detection["metadata"]["boxes"]:
            draw.rectangle((x, y, x + width - 1, y + height - 1), outline="lime", width=2)
        preview = np.asarray(preview)
    left, right = st.columns(2)
    show_photo(left, image, "修复前", "before-preview")
    show_photo(right, preview, label, "after-preview")
    for step in completed:
        used = step["metadata"].get("params", {})
        if step["name"] == "denoise":
            descriptions = {"median": "已使用中值滤波", "nlm": "已使用非局部均值去噪",
                            "none": "检测到的噪声较低，已跳过滤波"}
            st.caption(f"本次自动去噪：{descriptions.get(used.get('applied'), step['message'])}。")
        elif step["name"] == "adjust" and "brightness" in used and "contrast" in used:
            st.caption(f"上次运行使用的亮度为 {used['brightness']:g}，对比度为 {used['contrast']:.1f}。")
        elif step["name"] in ("face_detect", "face_enhance"):
            st.caption(step["message"])

    with st.expander("查看本次处理记录"):
        duration = result["metadata"].get("elapsed_ms")
        if duration is not None:
            st.caption(f"修复总耗时 {duration:.2f} 毫秒（从开始调度到返回图像）")
        rows = []
        names = {"denoise": "自动去噪", "adjust": "亮度与对比度调整", "inpaint": "划痕与污点修复",
                 "face_detect": "人脸检测", "face_enhance": "人脸局部增强", **gpu_labels}
        for index, step in enumerate(logs, start=1):
            elapsed = step.get("elapsed_ms", step["metadata"].get("elapsed_ms"))
            detail = step["message"]
            if step["metadata"].get("params", {}).get("applied") == "none":
                detail = "检测到的噪声较低，已跳过滤波"
            rows.append({"顺序": index, "处理步骤": names.get(step["name"], step["name"]),
                         "状态": "成功" if step["success"] else "失败",
                         "耗时（毫秒）": f"{elapsed:.2f}" if elapsed is not None else "—",
                         "说明": detail})
        if rows:
            st.table(rows)

    if completed and detection is None:
        after_gray = np.asarray(Image.fromarray(result["image"]).convert("L"))
        after_mean, after_dark, after_range = gray_statistics(after_gray)
        with st.expander("查看修复前后质量对比", expanded=True):
            st.table([
                {"指标": "平均亮度（0～255）", "修复前": f"{mean_gray:.1f}",
                 "当前结果": f"{after_mean:.1f}"},
                {"指标": "暗像素占比", "修复前": f"{dark_ratio:.1%}",
                 "当前结果": f"{after_dark:.1%}"},
                {"指标": "亮暗差（灰度级）", "修复前": f"{contrast_range:.1f}",
                 "当前结果": f"{after_range:.1f}"},
            ])

        suffix = "修复后" if result["success"] else "partial"
        buffer = BytesIO()
        Image.fromarray(result["image"]).save(buffer, format="PNG")

        st.download_button(
            "下载修复后的照片" if result["success"] else "下载部分修复结果",
            data=buffer.getvalue(),
            file_name=f"{Path(photo.name).stem}_{suffix}.png",
            mime="image/png",
        )
