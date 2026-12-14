# E：GPU高级修复接口

## 两个入口

- models.gfpgan_adapter.run(image, params=None, mask=None)
- models.lama_adapter.run(image, params=None, mask=None)

输入和输出均为RGB uint8 NumPy图片，形状H×W×3。
返回success、image、message、metadata。
不修改传入的图片和Mask，保持输出尺寸。
失败返回success=False，并在metadata.error_code说明原因。

## 部署

当前是本地Python接口，主程序与模型需要位于同一台GPU服务器。
运行主程序应使用E的inpaint环境，该环境包含两种模型的依赖。
如果界面部署在另一台电脑，需要另加远程API服务。

默认实验根目录为仓库旁的photo_restore_E，也可在启动程序前设置：

    export PHOTO_RESTORE_E_ROOT=/root/autodl-tmp/photo_restore_E

权重、第三方源码及环境需要另行部署，不包含在Git仓库中。

## 参数

- device：默认cuda，可选cpu、cuda、auto。
- variant：默认finetuned；original表示原始预训练权重。
- mask_dilate：仅LaMa，默认0，Mask向外扩张半径0～10像素。
- strength：仅GFPGAN，默认1，贴回原图的融合强度0～1。
- max_faces：仅GFPGAN，默认10，最多处理的人脸数。

LaMa的Mask必须是同尺寸单通道uint8图片：
0表示保留，255表示修复。空Mask、全白Mask或尺寸错误会返回失败。
已在外部扩张过的Mask应使用mask_dilate=0。

当前联调限制：最小边长8，总像素不超过1024×1024。
人脸恢复包含检测、五点对齐、恢复及椭圆羽化贴回。

## 调用示例（写在Python程序里，不直接粘贴到Bash）

    from models import gfpgan_adapter, lama_adapter

    result = lama_adapter.run(
        image,
        {"device": "cuda", "variant": "finetuned"},
        mask=mask,
    )

    if result["success"]:
        result = gfpgan_adapter.run(
            result["image"],
            {"device": "cuda", "variant": "finetuned"},
        )

A应在公共registry/pipeline登记这两个run入口。
可单独调用，也可先补全再恢复人脸；中途失败应保留已完成结果。

## 最终微调权重

相对PHOTO_RESTORE_E_ROOT：

- GFPGAN：experiments/face_l1/best.pth
- LaMa：result2/experiments/lama_l1/best.pth

选择original时使用weights目录中的原始预训练权重。
metadata.variant记录本次实际选择的版本。

## 验证状态

4项接口单元测试通过，包含模拟模型输出，不代表GPU推理已验收。
运行：

    python -m unittest tests.test_e_interfaces -v

真实GPU调用、人脸贴回效果和主页面接入仍需部署后验收。
check_available仅检查模型相关路径，不保证依赖、设备和内存可用。

## 来源

- GFPGAN：https://github.com/TencentARC/GFPGAN
- facexlib：https://github.com/xinntao/facexlib
- LaMa：https://github.com/advimman/lama

使用时保留上游许可及引用说明。
