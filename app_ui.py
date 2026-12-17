"""时光焕影 · 一体化修复界面。

独立的界面文件：把去噪、调色、下载和局部修复整合到同一页面，
只负责展示与流程编排；修复算法沿用 modules / core / ui.mask_editor 中的现有实现。
运行方式：streamlit run app_ui.py
"""

import io

import numpy as np
import streamlit as st
from PIL import Image

from modules import adjust, denoise, inpaint, preprocess
from ui.mask_editor import render_mask_editor

st.set_page_config(page_title="面向效率与质量协同优化的旧照片智能修复系统", layout="wide")

_CSS = """
:root {
    --pr-ink: #221d17;
    --pr-muted: #7b7062;
    --pr-paper: #f6f0e5;
    --pr-card: #fffdf8;
    --pr-brand: #1f5d56;
    --pr-brand-deep: #103833;
    --pr-gold: #bd8438;
    --pr-line: rgba(34, 29, 23, 0.10);
    --pr-shadow: 0 34px 60px -52px rgba(34, 29, 23, 0.9);
}

html, body {
    background: var(--pr-paper);
}

[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(1200px 560px at 4% -10%, #fdf8ef 0%, rgba(253, 248, 239, 0) 62%),
        radial-gradient(980px 520px at 104% 0%, #e8f1ec 0%, rgba(232, 241, 236, 0) 58%),
        repeating-linear-gradient(45deg, rgba(120, 100, 70, 0.018) 0 2px,
            rgba(120, 100, 70, 0) 2px 7px),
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
    max-width: 1220px;
    padding-top: 2.6rem;
    padding-bottom: 4.5rem;
}

.stApp h1, .stApp h2, .stApp h3, .stApp h4 {
    font-family: "Noto Serif SC", "Source Han Serif SC", "Songti SC", "SimSun", Georgia, serif !important;
    letter-spacing: 0.015em;
    color: var(--pr-ink);
}

.stApp h2 { font-size: 1.42rem; }
.stApp h3 { font-size: 1.12rem; }

[data-testid="stMarkdownContainer"] p {
    line-height: 1.75;
}

/* ---------- 顶部主视觉 ---------- */

.pr-hero {
    position: relative;
    margin-bottom: 1.9rem;
    padding: 2rem 2.3rem 2.1rem 2.5rem;
    border: 1px solid var(--pr-line);
    border-radius: 24px;
    background:
        radial-gradient(720px 320px at 92% -30%, rgba(189, 132, 56, 0.16), transparent 70%),
        radial-gradient(560px 300px at 78% 120%, rgba(31, 93, 86, 0.10), transparent 70%),
        linear-gradient(118deg, #fffdf8 0%, #f8f1e4 58%, #edf4f0 100%);
    box-shadow: var(--pr-shadow);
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
    right: -70px;
    bottom: -110px;
    width: 280px;
    height: 280px;
    border: 1px solid rgba(189, 132, 56, 0.25);
    border-radius: 50%;
    box-shadow: 0 0 0 18px rgba(189, 132, 56, 0.05),
                0 0 0 36px rgba(31, 93, 86, 0.04);
}

.pr-hero .pr-badge {
    display: inline-block;
    margin-bottom: 0.8rem;
    padding: 0.3rem 0.8rem;
    border: 1px solid rgba(31, 93, 86, 0.18);
    border-radius: 999px;
    background: rgba(31, 93, 86, 0.07);
    color: var(--pr-brand);
    font-size: 0.68rem;
    letter-spacing: 0.22em;
    text-transform: uppercase;
}

.pr-hero h1 {
    margin: 0 0 0.6rem;
    font-size: clamp(1.45rem, 2.3vw, 1.95rem);
    line-height: 1.38;
}

.pr-hero p {
    max-width: 68ch;
    margin: 0;
    color: var(--pr-muted);
    font-size: 0.95rem;
}

.pr-hero-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.55rem;
    margin-top: 1.15rem;
}

.pr-hero-chips span {
    padding: 0.32rem 0.85rem;
    border: 1px solid rgba(31, 93, 86, 0.16);
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.62);
    color: var(--pr-brand-deep);
    font-size: 0.76rem;
    letter-spacing: 0.05em;
}

/* ---------- 侧边栏 ---------- */

[data-testid="stSidebar"] {
    background: linear-gradient(185deg, #194943 0%, #10332f 60%, #0c2926 100%);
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

[data-testid="stSidebar"] h2 { font-size: 1.08rem; }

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
    gap: 0.75rem;
    margin: 0.2rem 0 1.35rem;
    padding-bottom: 1.2rem;
    border-bottom: 1px solid rgba(255, 255, 255, 0.10);
}

.pr-brand .pr-brand-mark {
    display: grid;
    place-items: center;
    width: 44px;
    height: 44px;
    border-radius: 14px;
    background: linear-gradient(140deg, #e9c893, #c2873c);
    color: #123b37;
    font-family: "Songti SC", "SimSun", Georgia, serif;
    font-size: 1.22rem;
    font-weight: 700;
    box-shadow: 0 12px 20px -14px rgba(0, 0, 0, 0.85);
}

.pr-brand b {
    display: block;
    color: #fdf8ee;
    font-family: "Noto Serif SC", "Songti SC", "SimSun", Georgia, serif;
    font-size: 0.9rem;
    line-height: 1.55;
    letter-spacing: 0.02em;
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
    padding: 0.46rem 0.72rem;
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 11px;
    background: rgba(255, 255, 255, 0.05);
    transition: background 0.16s ease, border-color 0.16s ease;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    border-color: rgba(233, 200, 147, 0.45);
    background: rgba(255, 255, 255, 0.12);
}

[data-testid="stSidebar"] [data-baseweb="select"] > div {
    border-color: rgba(255, 255, 255, 0.16) !important;
    border-radius: 10px;
    background-color: rgba(255, 255, 255, 0.07) !important;
    color: #f4ede1 !important;
}

[data-testid="stSidebar"] [data-baseweb="select"] * {
    color: #f4ede1 !important;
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

[data-testid="stSidebar"] [data-testid="stExpander"] {
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 12px;
    background: rgba(255, 255, 255, 0.05);
    overflow: hidden;
}

[data-testid="stSidebar"] [data-testid="stExpander"] details {
    border: none !important;
    background: transparent !important;
}

[data-testid="stSidebar"] [data-testid="stExpander"] summary {
    background: transparent !important;
}

[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover {
    background: rgba(255, 255, 255, 0.06) !important;
}

[data-testid="stSidebar"] [data-testid="stExpander"] summary,
[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover {
    color: #f4ede1 !important;
}

[data-testid="stSidebar"] [data-testid="stExpander"] summary svg {
    fill: #e9c893;
    color: #e9c893;
}

/* ---------- 内容区卡片与分节标题 ---------- */

[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 22px;
}

[data-testid="stVerticalBlockBorderWrapper"] > div {
    border-color: var(--pr-line) !important;
    border-radius: 22px !important;
    background: linear-gradient(180deg, rgba(255, 253, 248, 0.96),
        rgba(255, 252, 245, 0.86)) !important;
    box-shadow: var(--pr-shadow);
}

.pr-section {
    margin: 2.3rem 0 1rem;
}

.pr-section .pr-eyebrow {
    display: inline-block;
    margin-bottom: 0.45rem;
    color: var(--pr-gold);
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.24em;
    text-transform: uppercase;
}

.pr-section h2 {
    margin: 0;
    font-size: 1.42rem;
}

.pr-section h2::after {
    content: "";
    display: block;
    width: 56px;
    height: 2px;
    margin-top: 0.55rem;
    border-radius: 2px;
    background: linear-gradient(90deg, var(--pr-gold), rgba(189, 132, 56, 0));
}

.pr-note {
    display: flex;
    align-items: flex-start;
    gap: 0.85rem;
    margin-top: 0.4rem;
    padding: 0.85rem 1.1rem;
    border: 1px solid rgba(189, 132, 56, 0.26);
    border-left: 4px solid var(--pr-gold);
    border-radius: 14px;
    background: rgba(255, 250, 240, 0.82);
}

.pr-note b {
    flex: none;
    color: var(--pr-brand-deep);
    font-size: 0.8rem;
    letter-spacing: 0.08em;
}

.pr-note p {
    margin: 0;
    color: #5f5548;
    font-size: 0.86rem;
    line-height: 1.7;
}

/* ---------- 图片、按钮与表单控件 ---------- */

[data-testid="stImage"] {
    padding: 0.5rem 0.5rem 0.15rem;
    border: 1px solid var(--pr-line);
    border-radius: 18px;
    background: var(--pr-card);
    box-shadow: 0 18px 32px -30px rgba(34, 29, 23, 0.8);
    transition: transform 0.18s ease, box-shadow 0.18s ease;
}

[data-testid="stImage"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 24px 40px -30px rgba(34, 29, 23, 0.75);
}

[data-testid="stImage"] img {
    border-radius: 12px;
}

[data-testid="stImage"] figcaption,
[data-testid="stCaptionContainer"] {
    color: var(--pr-muted);
    font-size: 0.82rem;
    letter-spacing: 0.02em;
}

[data-testid="stImage"] figcaption {
    padding: 0.45rem 0.25rem 0.35rem;
    text-align: center;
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
    padding: 0.5rem 1.25rem;
    box-shadow: 0 12px 22px -20px rgba(16, 56, 51, 0.9);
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
    box-shadow: 0 16px 28px -20px rgba(16, 56, 51, 0.7);
}

.stButton > button:active,
[data-testid="stDownloadButton"] > button:active {
    transform: translateY(0);
}

[data-testid="stDownloadButton"] > button {
    border: none;
    background: linear-gradient(120deg, #236b62 0%, #103833 100%);
    color: #fdf8ee;
    padding: 0.6rem 1.5rem;
    letter-spacing: 0.04em;
}

[data-testid="stDownloadButton"] > button:hover {
    background: linear-gradient(120deg, #2a7a70 0%, #174742 100%);
    color: #ffffff;
}

[data-testid="stFileUploaderDropzone"] {
    padding: 1.25rem 1.4rem;
    border: 1.5px dashed rgba(31, 93, 86, 0.32);
    border-radius: 18px;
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

[data-testid="stSlider"] [role="slider"] {
    background: var(--pr-brand);
    border-color: var(--pr-brand);
    box-shadow: 0 0 0 3px rgba(31, 93, 86, 0.14);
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
        padding: 1.4rem 1.4rem 1.5rem 1.6rem;
    }

    .pr-hero h1 {
        font-size: 1.3rem;
    }
}
"""

_BRAND_HTML = """
<div class="pr-brand">
    <div class="pr-brand-mark">光</div>
    <div>
        <b>面向效率与质量协同优化的旧照片智能修复系统</b>
        <small>Photo Restoration</small>
    </div>
</div>
"""

_HERO_HTML = """
<div class="pr-hero">
    <span class="pr-badge">Photo Restoration Studio</span>
    <h1>面向效率与质量协同优化的旧照片智能修复系统</h1>
    <p>上传照片，对比两种去噪效果，再调整亮度 / 对比度 / 饱和度，最后标出破损区域完成局部修复。</p>
    <div class="pr-hero-chips">
        <span>去噪效果对比</span>
        <span>亮度 / 对比度 / 饱和度</span>
        <span>局部破损修复</span>
    </div>
</div>
"""


def section(eyebrow, title):
    """统一的分节标题：小号英文眉标 + 衬线中文标题 + 金色短线。"""
    st.markdown(
        f'<div class="pr-section"><span class="pr-eyebrow">{eyebrow}</span>'
        f'<h2>{title}</h2></div>',
        unsafe_allow_html=True)


@st.cache_data(show_spinner="正在生成两种去噪效果…")
def build_denoise_previews(raw_bytes, median_params, nlm_params):
    """缓存两种去噪结果，避免每次调参都重复计算。"""
    image = preprocess.load(io.BytesIO(raw_bytes))
    median = denoise.run(image, median_params)
    nlm = denoise.run(image, nlm_params)
    return image, median, nlm


st.markdown("<style>%s</style>" % _CSS, unsafe_allow_html=True)
st.markdown(_HERO_HTML, unsafe_allow_html=True)

# 两种去噪方法的默认参数：中值窗口 5 去黑白麻点，非局部均值偏重色彩颗粒。
median_kernel = 5
nlm_h = 18.0
nlm_h_color = 22.0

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
        with st.expander("去噪参数", expanded=True):
            median_kernel = st.select_slider(
                "中值窗口（奇数）", options=[3, 5, 7], value=5)
            nlm_h = st.slider("亮度平滑强度 h", 5.0, 40.0, 18.0, 1.0)
            nlm_h_color = st.slider(
                "色彩平滑强度 h_color", 5.0, 50.0, 22.0, 1.0)
            st.caption("中值窗口越大，去麻点越彻底；h 控制亮度颗粒，h_color 控制彩色噪点。")

    adjust_params = {}
    if use_adjust:
        st.subheader("亮度 / 对比度 / 饱和度")
        adjust_params["brightness"] = st.slider("亮度", -50, 50, 0)
        adjust_params["contrast"] = st.slider("对比度", 0.5, 1.5, 1.0, 0.1)
        adjust_params["saturation"] = st.slider("饱和度", 0.0, 2.0, 1.0, 0.1)
        adjust_params["equalize_hist"] = st.checkbox(
            "直方图均衡（原 enhance_contrast）", value=False)

with st.container(border=True):
    section("Step 01 · 上传", "上传照片")
    uploaded = st.file_uploader(
        "上传图片", type=["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"])

if uploaded is None:
    st.info("请先上传一张照片。")
    st.stop()

median_params = {"method": "median", "kernel_size": median_kernel}
nlm_params = {"method": "nlm", "h": nlm_h, "h_color": nlm_h_color,
              "search_window": 21, "kernel_size": 3}

try:
    image, median_preview, nlm_preview = build_denoise_previews(
        uploaded.getvalue(), median_params, nlm_params)
except Exception as exc:
    st.error(f"图片读取失败，请换一张 JPG 或 PNG：{exc}")
    st.stop()

if not median_preview["success"] or not nlm_preview["success"]:
    st.error("去噪预览失败：请检查图片格式后重试。")
    st.stop()

if use_denoise:
    section("Step 02 · 去噪对比", "去噪效果对比")
    with st.container(border=True):
        c1, c2, c3 = st.columns(3, gap="large")
        c1.image(image, caption="原图", width="stretch")
        c2.image(median_preview["image"], caption="中值去噪（去黑白麻点）",
                 width="stretch")
        c3.image(nlm_preview["image"], caption="非局部均值（平滑彩色颗粒）",
                 width="stretch")
    method_diff = np.abs(
        median_preview["image"].astype(np.int16)
        - nlm_preview["image"].astype(np.int16))
    st.markdown(
        '<div class="pr-note"><b>对比结论</b><p>'
        f'两种方法的最大像素差：{int(method_diff.max())}；'
        '差异越大，说明两种去噪风格区别越明显。</p></div>',
        unsafe_allow_html=True)

current = image.copy()

if use_denoise:
    # 当前结果统一使用非局部均值输出，等价于自动去噪的效果。
    current = nlm_preview["image"].copy()

if use_adjust:
    result = adjust.run(current, adjust_params)
    if not result["success"]:
        st.error(f"调色失败：{result['message']}")
        st.stop()
    current = result["image"]

section("Step 03 · 处理结果", "处理结果")
with st.container(border=True):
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

buffer = io.BytesIO()
Image.fromarray(current).save(buffer, format="PNG")
st.download_button(
    "下载处理结果", buffer.getvalue(),
    file_name="processed.png", mime="image/png", width="stretch")

st.divider()
section("Step 04 · 局部修复", "局部修复")
st.caption("在下面标出破损位置，生成局部修复结果。")
with st.container(border=True):
    mask = render_mask_editor(current, "integrated_photo")

if mask is not None:
    st.success(f"✅成功获取Mask数组，shape={mask.shape}")
    st.subheader("模拟执行修复结果")
    res = inpaint.run(current, params={"method": "telea", "radius": 3},
                      mask=mask)
    st.write(res["message"])
    if res["success"]:
        st.image(res["image"], caption="修复输出")
