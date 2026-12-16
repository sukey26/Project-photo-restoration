from io import BytesIO
import streamlit as st
from PIL import Image
import subprocess
import sys
import tempfile
import os

from core.mask_utils import load_mask, overlay_mask


def render_mask_editor(work_image, photo_id):
    st.subheader("标注需要修复的位置")
    st.caption("黑色保留，白色修复。启动本地绘图工具后直接绘制，保存 mask.png 后上传。")

    img_pil = Image.fromarray(work_image)
    h, w = work_image.shape[:2]
    mask = None

    if st.button("🎨 启动本地 Mask 绘制工具", key=f"btn_tk_draw_{photo_id}"):
        tmp_fd, tmp_path = tempfile.mkstemp(suffix=".png", prefix="repair_")
        os.close(tmp_fd)
        img_pil.save(tmp_path)

        subprocess.Popen([sys.executable, "tools/draw_mask_local.py", tmp_path])
        st.info("✅ 绘图窗口已打开！图片已自动加载，画完保存 mask.png 后回到此处上传")

    state = st.session_state.get("c_mask_state")
    if state is None or state["photo_id"] != photo_id:
        state = {"photo_id": photo_id, "epoch": 0}
        st.session_state["c_mask_state"] = state

    if st.button("清除 Mask", key=f"c_clear_{photo_id}"):
        state["epoch"] += 1
        st.rerun()

    key = f"c_mask_{photo_id}_{state['epoch']}"
    file = st.file_uploader("上传黑白 Mask", type=["png"], key=key)

    if file is not None:
        try:
            mask = load_mask(file.getvalue(), work_image.shape[:2])
        except Exception as exc:
            st.error("Mask 无法使用，请检查格式、尺寸和白色标记")
            if isinstance(exc, ValueError):
                st.caption(str(exc))
            return None

        left, right = st.columns(2)
        with left:
            st.image(mask, caption="黑白 Mask")
        with right:
            st.image(overlay_mask(work_image, mask), caption="红色是待修复区域")

        ratio = (mask == 255).mean() * 100
        st.caption(f"标记面积占工作图像 {ratio:.2f}%，请确认只覆盖破损处。")
        st.caption("红色仅用于预览，不会写进算法输入或下载结果。")

    if mask is None:
        st.info("尚未提供 Mask，局部修复需要先标注")
        return None
    return mask
