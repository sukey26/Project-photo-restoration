# test_ui.py 新版：支持自己上传任意原图 + 在线画笔 + 上传mask测试
import streamlit as st
import numpy as np
from PIL import Image
from ui.mask_editor import render_mask_editor

st.title("C模块自测页面 — 自定义原图 + Mask编辑器")

# 第一步：用户自己上传工作原图（老照片）
uploaded_photo = st.file_uploader("第一步：上传你的老照片（JPG/PNG）", type=["png", "jpg", "jpeg"])
work_img_np = None
photo_id = "custom_photo_01"

if uploaded_photo is not None:
    img = Image.open(uploaded_photo).convert("RGB")
    work_img_np = np.array(img)
    st.image(img, caption="你上传的工作原图")
    st.info(f"原图尺寸：width={work_img_np.shape[1]}, height={work_img_np.shape[0]}")

    # 传入图片给mask编辑器（现在里面自带画笔+上传两个tab）
    mask_out = render_mask_editor(work_img_np, photo_id)

    if mask_out is not None:
        st.success(f"✅成功获取Mask数组，shape={mask_out.shape}")
        st.subheader("模拟执行修复结果")
        from modules import inpaint
        res = inpaint.run(work_img_np, params={"method":"telea","radius":3}, mask=mask_out)
        st.write(res["message"])
        if res["success"]:
            st.image(res["image"], caption="修复输出")
else:
    st.warning("请先上传一张老照片作为工作原图")
