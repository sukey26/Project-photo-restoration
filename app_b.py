import io

import numpy as np
import streamlit as st
from PIL import Image

from modules import adjust, denoise, preprocess

st.set_page_config(page_title="时光焕影 · 测试页", layout="wide")
st.title("时光焕影 · 图片修复测试")
st.caption("上传照片，调整参数即可实时查看去噪与亮度/对比度/饱和度效果。")

with st.sidebar:
    st.header("处理参数")
    mode = st.radio("处理方式", ["只去噪", "只调色", "去噪 + 调色"])

    use_denoise = mode in ("只去噪", "去噪 + 调色")
    use_adjust = mode in ("只调色", "去噪 + 调色")

    denoise_params = {}
    if use_denoise:
        st.subheader("图像去噪")
        method = st.selectbox(
            "去噪方法", ["auto", "median", "gaussian", "nlm"],
            format_func=lambda m: {
                "auto": "auto（自动估计噪点，推荐）",
                "median": "median（中值，去孤立黑白点）",
                "gaussian": "gaussian（高斯平滑）",
                "nlm": "nlm（非局部均值）",
            }[m])
        denoise_params["method"] = method
        denoise_params["kernel_size"] = st.selectbox("窗口大小", [3, 5, 7])
        if method == "gaussian":
            denoise_params["sigma"] = st.slider(
                "sigma（0 为自动）", 0.0, 3.0, 0.0, 0.1)
        if method == "nlm":
            with st.expander("NLM 高级参数"):
                denoise_params["h"] = st.slider("h", 0.0, 100.0, 20.0, 1.0)
                denoise_params["h_color"] = st.slider(
                    "h_color", 0.0, 100.0, 20.0, 1.0)
                denoise_params["search_window"] = st.selectbox(
                    "search_window", [11, 21, 31])
        st.caption("auto 会先判断噪声类型：黑白麻点用中值，彩色颗粒用 NLM；真实照片建议先用它。")

    adjust_params = {}
    if use_adjust:
        st.subheader("亮度 / 对比度 / 饱和度")
        adjust_params["brightness"] = st.slider("亮度", -50, 50, 0)
        adjust_params["contrast"] = st.slider(
            "对比度", 0.5, 1.5, 1.0, 0.1)
        adjust_params["saturation"] = st.slider(
            "饱和度", 0.0, 2.0, 1.0, 0.1)
        adjust_params["equalize_hist"] = st.checkbox(
            "直方图均衡（原 enhance_contrast）", value=False)

uploaded = st.file_uploader(
    "上传图片", type=["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"])

if uploaded is None:
    st.info("请先上传一张照片。")
    st.stop()

try:
    image = preprocess.load(uploaded)
except Exception as exc:
    st.error(f"图片读取失败，请换一张 JPG 或 PNG：{exc}")
    st.stop()

current = image.copy()
logs = []

if use_denoise:
    result = denoise.run(current, denoise_params)
    logs.append(result)
    if not result["success"]:
        st.error(f"去噪失败：{result['message']}")
        st.stop()
    current = result["image"]

if use_adjust:
    result = adjust.run(current, adjust_params)
    logs.append(result)
    if not result["success"]:
        st.error(f"调色失败：{result['message']}")
        st.stop()
    current = result["image"]

left, right = st.columns(2)
with left:
    st.subheader("原图")
    st.image(image, use_container_width=True)
    st.caption(f"{image.shape[1]} × {image.shape[0]}")
with right:
    st.subheader("处理结果")
    st.image(current, use_container_width=True)
    st.caption(f"{current.shape[1]} × {current.shape[0]}")

diff = np.abs(image.astype(np.int16) - current.astype(np.int16))
max_diff = int(diff.max())
if max_diff == 0:
    st.warning("处理结果与原图完全一致：请检查左侧处理方式是否选成了「只调色」且参数为默认值。")
elif max_diff < 8:
    st.info(f"处理后与原图最大像素差仅 {max_diff}，效果非常轻微。真实照片建议把去噪方法换成 nlm 或增大窗口。")

st.divider()
st.subheader("细节对比（100% 原始像素）")
h, w = image.shape[:2]
short_side = min(h, w)
if short_side > 80:
    crop_size = st.slider(
        "局部区域边长（像素）", 80, short_side, min(400, short_side), 10)
    max_y, max_x = h - crop_size, w - crop_size
    pos1, pos2 = st.columns(2)
    cy = pos1.slider("纵向起点", 0, max_y, max_y // 2) if max_y > 0 else 0
    cx = pos2.slider("横向起点", 0, max_x, max_x // 2) if max_x > 0 else 0
    crop_before = image[cy:cy + crop_size, cx:cx + crop_size]
    crop_after = current[cy:cy + crop_size, cx:cx + crop_size]
    crop_diff = diff[cy:cy + crop_size, cx:cx + crop_size]
    d1, d2, d3 = st.columns(3)
    d1.image(crop_before, caption="原图局部")
    d2.image(crop_after, caption="处理后局部")
    d3.image(np.clip(crop_diff * 4, 0, 255).astype(np.uint8),
             caption="差异 ×4（越亮变化越大）")

buffer = io.BytesIO()
Image.fromarray(current).save(buffer, format="PNG")
st.download_button(
    "下载处理结果", buffer.getvalue(),
    file_name="processed.png", mime="image/png")

with st.expander("处理记录（metadata）", expanded=True):
    for item in logs:
        st.json(item["metadata"])
        st.caption(item["message"])
