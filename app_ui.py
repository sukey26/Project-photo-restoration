"""时光焕影 · 一体化修复界面。

独立的界面文件：把去噪、调色、细节对比、下载和局部修复整合到同一页面，
只负责展示与流程编排；修复算法沿用 modules / core / ui.mask_editor 中的现有实现。
运行方式：streamlit run app_ui.py
"""

import io

import numpy as np
import streamlit as st
from PIL import Image

from modules import adjust, denoise, inpaint, preprocess
from ui.mask_editor import render_mask_editor

st.set_page_config(page_title="时光焕影 · 老照片修复", layout="wide")

_CSS = """
:root {
    --pr-ink: #241f1a;
    --pr-muted: #7c7165;
    --pr-paper: #f7f1e7;
    --pr-card: #fffdfa;
    --pr-brand: #1f5d56;
    --pr-brand-deep: #123b37;
    --pr-gold: #c2873c;
    --pr-line: rgba(36, 31, 26, 0.10);
}

html, body {
    background: var(--pr-paper);
}

[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(1100px 520px at 6% -8%, #fdf8ef 0%, rgba(253, 248, 239, 0) 62%),
        radial-gradient(900px 480px at 102% 2%, #eaf2ee 0%, rgba(234, 242, 238, 0) 58%),
        var(--pr-paper);
    color: var(--pr-ink);
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stToolbar"], [data-testid="stAppDeployButton"], #MainMenu {
    display: none !important;
}

[data-testid="stMainBlockContainer"], .block-container {
    max-width: 1180px;
    padding-top: 2.4rem;
    padding-bottom: 4rem;
}

.stApp h1, .stApp h2, .stApp h3, .stApp h4 {
    font-family: "Noto Serif SC", "Source Han Serif SC", "Songti SC", "SimSun", Georgia, serif !important;
    letter-spacing: 0.015em;
    color: var(--pr-ink);
}

h2 { font-size: 1.35rem; }
h3 { font-size: 1.06rem; }

[data-testid="stMarkdownContainer"] p {
    line-height: 1.75;
}

.pr-hero {
    position: relative;
    margin-bottom: 1.6rem;
    padding: 1.6rem 1.9rem 1.7rem 2.1rem;
    border: 1px solid var(--pr-line);
    border-radius: 20px;
    background: linear-gradient(120deg, #fffdf9 0%, #f6f0e4 55%, #eef4f1 100%);
    box-shadow: 0 22px 46px -38px rgba(36, 31, 26, 0.75);
    overflow: hidden;
}

.pr-hero::before {
    content: "";
    position: absolute;
    top: 0;
    bottom: 0;
    left: 0;
    width: 6px;
    background: linear-gradient(180deg, var(--pr-gold), var(--pr-brand));
}

.pr-hero::after {
    content: "";
    position: absolute;
    top: -80px;
    right: -60px;
    width: 220px;
    height: 220px;
    border-radius: 50%;
    background: radial-gradient(circle at 30% 30%, rgba(194, 135, 60, 0.20), rgba(194, 135, 60, 0) 70%);
}

.pr-hero .pr-badge {
    display: inline-block;
    margin-bottom: 0.7rem;
    padding: 0.28rem 0.75rem;
    border: 1px solid rgba(31, 93, 86, 0.18);
    border-radius: 999px;
    background: rgba(31, 93, 86, 0.07);
    color: var(--pr-brand);
    font-size: 0.68rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
}

.pr-hero h1 {
    margin: 0 0 0.5rem;
    font-size: 2.05rem;
    line-height: 1.25;
}

.pr-hero p {
    max-width: 68ch;
    margin: 0;
    color: var(--pr-muted);
    font-size: 0.94rem;
}

[data-testid="stSidebar"] {
    background: linear-gradient(185deg, #1a4a45 0%, #10332f 60%, #0d2a27 100%);
    box-shadow: inset -1px 0 0 rgba(255, 255, 255, 0.06);
    color: #f4ede1;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
    color: #f4ede1 !important;
}

[data-testid="stSidebar"] h2 { font-size: 1.1rem; }

[data-testid="stSidebar"] h3 {
    font-size: 0.92rem;
    color: #e9c893 !important;
    letter-spacing: 0.08em;
}

[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: rgba(244, 237, 225, 0.62) !important;
}

.pr-brand {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    margin-bottom: 1.2rem;
    padding-bottom: 1.1rem;
    border-bottom: 1px solid rgba(255, 255, 255, 0.10);
}

.pr-brand .pr-brand-mark {
    display: grid;
    place-items: center;
    width: 42px;
    height: 42px;
    border-radius: 13px;
    background: linear-gradient(140deg, #e9c893, #c2873c);
    color: #123b37;
    font-family: "Songti SC", "SimSun", Georgia, serif;
    font-size: 1.2rem;
    font-weight: 700;
}

.pr-brand b {
    display: block;
    color: #fdf8ee;
    font-family: "Noto Serif SC", "Songti SC", "SimSun", Georgia, serif;
    font-size: 1rem;
    letter-spacing: 0.06em;
}

.pr-brand small {
    color: rgba(244, 237, 225, 0.55);
    font-size: 0.66rem;
    letter-spacing: 0.16em;
}

[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 6px;
}

[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div {
    width: 100%;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    width: 100%;
    margin: 0;
    padding: 0.45rem 0.7rem;
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 11px;
    background: rgba(255, 255, 255, 0.05);
    transition: background 0.16s ease, border-color 0.16s ease;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    border-color: rgba(233, 200, 147, 0.45);
    background: rgba(255, 255, 255, 0.12);
}

[data-testid="stSidebar"] [data-testid="stSelectbox"] [role="group"],
[data-testid="stSidebar"] [data-baseweb="select"] > div {
    border-color: rgba(255, 255, 255, 0.16) !important;
    border-radius: 10px;
    background-color: rgba(255, 255, 255, 0.07) !important;
    color: #f4ede1 !important;
}

[data-testid="stSidebar"] [data-testid="stSelectbox"] input,
[data-testid="stSidebar"] [data-testid="stSelectbox"] [role="group"] svg,
[data-testid="stSidebar"] [data-baseweb="select"] * {
    color: #f4ede1 !important;
}

[data-testid="stSidebar"] [data-testid="stSelectbox"] [role="group"] svg,
[data-testid="stSidebar"] [data-baseweb="select"] svg {
    fill: #f4ede1;
}

[data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"] {
    background: #eab877;
    border-color: #eab877;
    box-shadow: 0 0 0 3px rgba(234, 184, 119, 0.18);
}

[data-testid="stSidebar"] [data-testid="stSlider"] div,
[data-testid="stSidebar"] [data-testid="stSlider"] span {
    color: rgba(244, 237, 225, 0.78);
}

[data-testid="stSidebar"] [data-testid="stExpander"] details {
    border-color: rgba(255, 255, 255, 0.12);
    background: rgba(255, 255, 255, 0.05);
}

[data-testid="stSidebar"] [data-testid="stExpander"] summary,
[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover {
    color: #f4ede1;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 18px;
}

[data-testid="stVerticalBlockBorderWrapper"] > div {
    border-color: var(--pr-line) !important;
    border-radius: 18px !important;
    background: rgba(255, 253, 250, 0.82) !important;
    box-shadow: 0 20px 44px -38px rgba(36, 31, 26, 0.6);
}

.stButton > button,
[data-testid="stDownloadButton"] > button,
[data-testid="stFormSubmitButton"] > button {
    border: 1px solid rgba(31, 93, 86, 0.28);
    border-radius: 999px;
    background: #fffdfa;
    color: var(--pr-brand-deep);
    font-weight: 600;
    letter-spacing: 0.01em;
    padding: 0.45rem 1.15rem;
    box-shadow: 0 10px 20px -18px rgba(18, 59, 55, 0.95);
    transition: transform 0.16s ease, box-shadow 0.16s ease,
        border-color 0.16s ease, background 0.16s ease;
}

.stButton > button:hover,
[data-testid="stDownloadButton"] > button:hover,
[data-testid="stFormSubmitButton"] > button:hover {
    border-color: var(--pr-brand);
    background: #ffffff;
    color: var(--pr-brand);
    transform: translateY(-1px);
    box-shadow: 0 16px 28px -20px rgba(18, 59, 55, 0.7);
}

.stButton > button:active,
[data-testid="stDownloadButton"] > button:active {
    transform: translateY(0);
}

[data-testid="stDownloadButton"] > button {
    border: none;
    background: linear-gradient(120deg, #236b62 0%, #123b37 100%);
    color: #fdf8ee;
    padding: 0.55rem 1.4rem;
}

[data-testid="stDownloadButton"] > button:hover {
    background: linear-gradient(120deg, #2a7a70 0%, #174742 100%);
    color: #ffffff;
}

[data-testid="stFileUploaderDropzone"] {
    padding: 1.1rem 1.25rem;
    border: 1.5px dashed rgba(31, 93, 86, 0.32);
    border-radius: 16px;
    background: rgba(255, 253, 249, 0.72);
    transition: border-color 0.18s ease, background 0.18s ease;
}

[data-testid="stFileUploaderDropzone"]:hover {
    border-color: var(--pr-gold);
    background: #fffdfa;
}

[data-testid="stFileUploaderDropzoneInstructions"] span {
    color: var(--pr-ink);
    font-weight: 600;
}

[data-testid="stFileUploaderDropzoneInstructions"] small {
    color: var(--pr-muted);
}

[data-testid="stFileUploaderDropzone"] button {
    border: 1px solid rgba(31, 93, 86, 0.30);
    border-radius: 999px;
    background: #ffffff;
    color: var(--pr-brand-deep);
}

[data-testid="stAlert"] {
    border: 1px solid var(--pr-line);
    border-radius: 14px;
}

[data-testid="stAlert"] [data-testid="stAlertContainer"] {
    border-radius: 14px;
}

[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) [data-testid="stAlertContainer"] {
    background: #f2f7f4 !important;
}

[data-testid="stAlertContentInfo"], [data-testid="stAlertContentInfo"] * {
    color: var(--pr-brand-deep) !important;
}

[data-testid="stExpander"] details {
    border: 1px solid var(--pr-line);
    border-radius: 16px;
    background: rgba(255, 253, 250, 0.8);
    overflow: hidden;
}

[data-testid="stExpander"] summary {
    font-weight: 600;
    color: var(--pr-brand-deep);
}

[data-testid="stImage"] img {
    border-radius: 14px;
    box-shadow: 0 20px 40px -32px rgba(36, 31, 26, 0.85);
}

[data-testid="stImage"] figcaption,
[data-testid="stCaptionContainer"] {
    color: var(--pr-muted);
    font-size: 0.82rem;
}

[data-testid="stJson"] {
    border: 1px solid var(--pr-line);
    border-radius: 12px;
    background: #fbf7ef;
}

hr {
    border-color: var(--pr-line);
}

@media (max-width: 900px) {
    [data-testid="stMainBlockContainer"], .block-container {
        padding-right: 1rem;
        padding-left: 1rem;
    }

    .pr-hero {
        padding: 1.25rem 1.25rem 1.3rem 1.5rem;
    }

    .pr-hero h1 {
        font-size: 1.65rem;
    }
}
"""

_BRAND_HTML = """
<div class="pr-brand">
    <div class="pr-brand-mark">光</div>
    <div>
        <b>时光焕影</b>
        <small>Photo Restoration</small>
    </div>
</div>
"""

_HERO_HTML = """
<div class="pr-hero">
    <span class="pr-badge">Photo Restoration Studio</span>
    <h1>时光焕影 · 老照片修复</h1>
    <p>上传照片，对比两种去噪效果，再调整亮度 / 对比度 / 饱和度，最后标出破损区域完成局部修复。</p>
</div>
"""

# 只保留两种差异明显的去噪方法，参数固定在演示效果较好的取值。
MEDIAN_PARAMS = {"method": "median", "kernel_size": 5}
NLM_PARAMS = {"method": "nlm", "h": 15.0, "h_color": 15.0,
              "search_window": 21, "kernel_size": 3}


@st.cache_data(show_spinner="正在生成两种去噪效果…")
def build_denoise_previews(raw_bytes):
    """缓存两种去噪结果，避免每次调参都重复计算。"""
    image = preprocess.load(io.BytesIO(raw_bytes))
    median = denoise.run(image, MEDIAN_PARAMS)
    nlm = denoise.run(image, NLM_PARAMS)
    return image, median, nlm


st.markdown("<style>%s</style>" % _CSS, unsafe_allow_html=True)
st.markdown(_HERO_HTML, unsafe_allow_html=True)

with st.sidebar:
    st.markdown(_BRAND_HTML, unsafe_allow_html=True)
    st.header("处理参数")
    mode = st.radio("处理方式", ["只去噪", "只调色", "去噪 + 调色"])

    use_denoise = mode in ("只去噪", "去噪 + 调色")
    use_adjust = mode in ("只调色", "去噪 + 调色")

    method_label = "中值去噪"
    if use_denoise:
        st.subheader("图像去噪")
        method_label = st.radio("去噪方法", ["中值去噪", "非局部均值"])
        st.caption("中值去噪擅长去除黑白麻点和小划痕；非局部均值会把彩色颗粒处理得更平滑。两种效果可在右侧直接对比。")

    adjust_params = {}
    if use_adjust:
        st.subheader("亮度 / 对比度 / 饱和度")
        adjust_params["brightness"] = st.slider("亮度", -50, 50, 0)
        adjust_params["contrast"] = st.slider("对比度", 0.5, 1.5, 1.0, 0.1)
        adjust_params["saturation"] = st.slider("饱和度", 0.0, 2.0, 1.0, 0.1)
        adjust_params["equalize_hist"] = st.checkbox(
            "直方图均衡（原 enhance_contrast）", value=False)

with st.container(border=True):
    uploaded = st.file_uploader(
        "上传图片", type=["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"])

if uploaded is None:
    st.info("请先上传一张照片。")
    st.stop()

try:
    image, median_preview, nlm_preview = build_denoise_previews(
        uploaded.getvalue())
except Exception as exc:
    st.error(f"图片读取失败，请换一张 JPG 或 PNG：{exc}")
    st.stop()

if not median_preview["success"] or not nlm_preview["success"]:
    st.error("去噪预览失败：请检查图片格式后重试。")
    st.stop()

if use_denoise:
    st.subheader("去噪效果对比")
    c1, c2, c3 = st.columns(3, gap="large")
    c1.image(image, caption="原图", width="stretch")
    c2.image(median_preview["image"], caption="中值去噪（去黑白麻点）",
             width="stretch")
    c3.image(nlm_preview["image"], caption="非局部均值（平滑彩色颗粒）",
             width="stretch")
    method_diff = np.abs(
        median_preview["image"].astype(np.int16)
        - nlm_preview["image"].astype(np.int16))
    st.caption(f"两种方法的最大像素差：{int(method_diff.max())}；"
               "差异越大，说明两种去噪风格区别越明显。")

current = image.copy()
logs = []

if use_denoise:
    chosen = median_preview if method_label == "中值去噪" else nlm_preview
    logs.append(chosen)
    current = chosen["image"].copy()

if use_adjust:
    result = adjust.run(current, adjust_params)
    logs.append(result)
    if not result["success"]:
        st.error(f"调色失败：{result['message']}")
        st.stop()
    current = result["image"]

st.subheader("处理结果")
left, right = st.columns(2, gap="large")
with left:
    st.image(image, caption=f"原图　{image.shape[1]} × {image.shape[0]}",
             width="stretch")
with right:
    st.image(current, caption=f"当前结果　{current.shape[1]} × {current.shape[0]}",
             width="stretch")

diff = np.abs(image.astype(np.int16) - current.astype(np.int16))
max_diff = int(diff.max())
if max_diff == 0:
    st.warning("处理结果与原图完全一致：请检查左侧处理方式是否选成了「只调色」且参数为默认值。")
elif max_diff < 8:
    st.info(f"处理后与原图最大像素差仅 {max_diff}，效果非常轻微。真实照片建议换用非局部均值去噪。")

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
    d1, d2, d3 = st.columns(3, gap="large")
    d1.image(crop_before, caption="原图局部")
    d2.image(crop_after, caption="处理后局部")
    d3.image(np.clip(crop_diff * 4, 0, 255).astype(np.uint8),
             caption="差异 ×4（越亮变化越大）")

buffer = io.BytesIO()
Image.fromarray(current).save(buffer, format="PNG")
st.download_button(
    "下载处理结果", buffer.getvalue(),
    file_name="processed.png", mime="image/png", width="stretch")

with st.expander("处理记录（metadata）", expanded=True):
    for item in logs:
        st.json(item["metadata"])
        st.caption(item["message"])

st.divider()
st.subheader("局部修复")
st.caption("在下面标出破损位置，生成局部修复结果。")
mask = render_mask_editor(current, "integrated_photo")

if mask is not None:
    st.success(f"✅成功获取Mask数组，shape={mask.shape}")
    st.subheader("模拟执行修复结果")
    res = inpaint.run(current, params={"method": "telea", "radius": 3},
                      mask=mask)
    st.write(res["message"])
    if res["success"]:
        st.image(res["image"], caption="修复输出")
