"""E接口：按需加载模型，在E的inpaint环境运行。"""
from functools import lru_cache
from pathlib import Path
import logging
import os
import sys
import time

import numpy as np
from core.contracts import check_inputs, number, reply

ROOT = Path(os.environ.get(
    "PHOTO_RESTORE_E_ROOT",
    str(Path(__file__).resolve().parents[2] / "photo_restore_E")
)).expanduser()
LOG = logging.getLogger(__name__)


def weight_path(kind, variant):
    paths = {
        ("gfpgan", "original"): "weights/GFPGANv1.3.pth",
        ("gfpgan", "finetuned"): "experiments/face_l1/best.pth",
        ("lama", "original"): "weights/big-lama/models/best.ckpt",
        ("lama", "finetuned"): "result2/experiments/lama_l1/best.pth",
    }
    return ROOT / paths[kind, variant]


def check_available(kind, params=None):
    params = params or {}
    variant = params.get("variant", "finetuned")
    if variant not in ("original", "finetuned"):
        return {"available": False, "message": "variant不正确"}
    paths = [weight_path(kind, variant)]
    if kind == "lama":
        paths += [
            ROOT / "weights/big-lama/config.yaml",
            ROOT / "sources/lama-main/saicinpainting",
        ]
    else:
        paths += [
            ROOT / "weights/facexlib/detection_mobilenet0.25_Final.pth"
        ]
    missing = [str(p) for p in paths if not p.exists()]
    return {
        "available": not missing,
        "missing": missing,
        "message": "仅检查文件路径，尚未验证设备和推理依赖",
    }


@lru_cache(maxsize=2)
def load_model(kind, variant, device):
    import torch

    path = weight_path(kind, variant)
    if kind == "gfpgan":
        from gfpgan.archs.gfpganv1_clean_arch import GFPGANv1Clean
        model = GFPGANv1Clean(
            out_size=512, num_style_feat=512, channel_multiplier=2,
            decoder_load_path=None, fix_decoder=True, num_mlp=8,
            input_is_latent=True, different_w=True, narrow=1,
            sft_half=True,
        )
        data = torch.load(path, map_location="cpu")
        state = data["params_ema"] if "params_ema" in data else data["params"]
    else:
        from omegaconf import OmegaConf
        sys.path.insert(0, str(ROOT / "sources/lama-main"))
        from saicinpainting.training.modules.ffc import FFCResNetGenerator

        options = OmegaConf.to_container(
            OmegaConf.load(
                ROOT / "weights/big-lama/config.yaml"
            ).generator,
            resolve=True,
        )
        assert options.pop("kind") == "ffc_resnet"
        model = FFCResNetGenerator(**options)
        data = torch.load(path, map_location="cpu")
        state = data.get("params", data.get("state_dict", data))
        if any(k.startswith("generator.") for k in state):
            state = {
                k[len("generator."):]: v
                for k, v in state.items()
                if k.startswith("generator.")
            }

    model.load_state_dict(state, strict=True)
    model.requires_grad_(False)
    return model.to(device).eval()


@lru_cache(maxsize=1)
def load_detector(device):
    import torch
    from facexlib.detection import init_detection_model
    return init_detection_model(
        "retinaface_mobile0.25",
        half=False,
        device=torch.device(device),
        model_rootpath=str(ROOT / "weights/facexlib"),
    )


def execute(kind, image, params, mask):
    import cv2
    import torch
    import torch.nn.functional as F

    device = params.get("device", "cuda")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cuda" and not torch.cuda.is_available():
        return None, {
            "error_code": "GPU_UNAVAILABLE",
            "device": "cuda",
            "message": "GPU不可用；请在有卡模式运行真实修复",
        }

    variant = params.get("variant", "finetuned")
    h, w = image.shape[:2]

    def to_tensor(rgb):
        array = np.ascontiguousarray(rgb.transpose(2, 0, 1))
        return torch.from_numpy(array).float()[None].to(device) / 255

    model = load_model(kind, variant, device)

    with torch.inference_mode():
        if kind == "lama":
            selected = mask.copy()
            radius = int(params.get("mask_dilate", 0))
            if radius:
                kernel = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE,
                    (radius * 2 + 1, radius * 2 + 1),
                )
                selected = cv2.dilate(selected, kernel)

            missing = selected > 127
            if missing.all():
                raise ValueError("扩张后的Mask覆盖整张图片，请减小mask_dilate")

            x = to_tensor(image)
            m = torch.from_numpy(
                missing.astype(np.float32)
            )[None, None].to(device)

            pad = (0, (-w) % 8, 0, (-h) % 8)
            damaged, model_mask = x * (1 - m), m
            if any(pad):
                damaged = F.pad(damaged, pad, mode="reflect")
                model_mask = F.pad(m, pad, mode="reflect")

            prediction = model(
                torch.cat([damaged, model_mask], dim=1)
            )[..., :h, :w]
            if not torch.isfinite(prediction).all().item():
                raise RuntimeError("模型输出包含非有限数值")

            generated = (
                prediction[0].clamp(0, 1) * 255
            ).round().byte().permute(1, 2, 0).cpu().numpy()

            result = image.copy()
            result[missing] = generated[missing]
            extra = {
                "mask_fraction": float(missing.mean()),
                "mask_dilate": radius,
            }

        else:
            detector = load_detector(device)
            scale = min(
                max(1., 512 / min(h, w)), 1536 / max(h, w)
            )
            bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            detection_input = cv2.resize(
                bgr, None, fx=scale, fy=scale
            )
            faces = detector.detect_faces(detection_input, 0.85)

            template = np.array([
                [192.98138, 239.94708],
                [318.90277, 240.19360],
                [256.63416, 314.01935],
                [201.26117, 371.41043],
                [313.08905, 371.15118],
            ], np.float32)

            alpha = np.zeros((512, 512), np.float32)
            cv2.ellipse(
                alpha, (256, 280), (160, 190),
                0, 0, 360, 1., -1,
            )
            alpha = cv2.GaussianBlur(alpha, (41, 41), 0)

            result = image.astype(np.float32).copy()
            boxes = []

            for face in sorted(
                faces, key=lambda v: float(v[4]), reverse=True
            ):
                landmarks = (
                    face[5:15].reshape(5, 2).astype(np.float32) / scale
                )
                if np.linalg.norm(landmarks[0] - landmarks[1]) < 5:
                    continue

                matrix, _ = cv2.estimateAffinePartial2D(
                    landmarks, template, method=cv2.LMEDS
                )
                if matrix is None or not np.isfinite(matrix).all():
                    continue

                crop = cv2.warpAffine(
                    image, matrix, (512, 512),
                    borderMode=cv2.BORDER_REFLECT_101,
                )
                prediction = model(
                    to_tensor(crop) * 2 - 1,
                    return_rgb=False,
                    randomize_noise=False,
                )[0]

                if not torch.isfinite(prediction).all().item():
                    raise RuntimeError("模型输出包含非有限数值")

                generated = (
                    (prediction[0].clamp(-1, 1) + 1) * 127.5
                ).permute(1, 2, 0).cpu().numpy()

                inverse = cv2.invertAffineTransform(matrix)
                warped = cv2.warpAffine(
                    generated, inverse, (w, h)
                )
                blend = cv2.warpAffine(
                    alpha, inverse, (w, h)
                ).clip(0, 1)[..., None]
                blend *= params.get("strength", 1.)
                result = result * (1 - blend) + warped * blend

                box = face[:4] / scale
                box[[0, 2]] = box[[0, 2]].clip(0, w)
                box[[1, 3]] = box[[1, 3]].clip(0, h)
                boxes.append(box.tolist())

                if len(boxes) >= params.get("max_faces", 10):
                    break

            if not boxes:
                return None, {
                    "error_code": "NO_FACE",
                    "device": device,
                    "message": "未检测到可处理的人脸",
                }

            result = result.clip(0, 255).round().astype(np.uint8)
            extra = {
                "boxes": boxes,
                "face_count": len(boxes),
                "blend_method": "feathered ellipse",
            }

    extra.update(
        device=device,
        variant=variant,
        output_size=[w, h],
    )
    return result, extra


def run(kind, image, params=None, mask=None):
    start = time.perf_counter()

    def fail(message, code, **extra):
        return reply(
            image, kind, start, False, message,
            error_code=code, **extra
        )

    try:
        params = dict(check_inputs(image, params))

        if params.get("device", "cuda") not in ("cpu", "cuda", "auto"):
            raise ValueError("device只能是cpu、cuda或auto")
        if params.get("variant", "finetuned") not in (
            "original", "finetuned"
        ):
            raise ValueError("variant只能是original或finetuned")

        h, w = image.shape[:2]
        if min(h, w) < 8 or h * w > 1024 * 1024:
            raise ValueError(
                "联调图片最小边长8，总像素不得超过1024×1024"
            )

        if kind == "lama":
            if mask is None:
                return fail("请先涂抹或上传Mask", "MASK_REQUIRED")
            if (
                not isinstance(mask, np.ndarray)
                or mask.dtype != np.uint8
                or mask.shape != (h, w)
            ):
                return fail(
                    "Mask必须是同尺寸单通道uint8图片",
                    "INVALID_MASK",
                )
            if (
                not np.all((mask == 0) | (mask == 255))
                or np.all(mask == 255)
            ):
                return fail(
                    "Mask必须为0/255，且不能覆盖整图",
                    "INVALID_MASK",
                )
            if not np.any(mask):
                return fail("请先标注缺损位置", "EMPTY_MASK")

            value = number(params, "mask_dilate", 0, 0, 10)
            if not value.is_integer():
                raise ValueError("mask_dilate必须为整数")
            params["mask_dilate"] = int(value)

        else:
            params["strength"] = number(
                params, "strength", 1, 0, 1
            )
            value = number(params, "max_faces", 10, 1, 20)
            if not value.is_integer():
                raise ValueError("max_faces必须为整数")
            params["max_faces"] = int(value)

        health = check_available(kind, params)
        if not health["available"]:
            LOG.warning("E files missing: %s", health.get("missing"))
            return fail(
                "模型文件或源码缺失，请检查PHOTO_RESTORE_E_ROOT",
                "WEIGHTS_MISSING",
            )

        result, extra = execute(
            kind, image.copy(), params,
            None if mask is None else mask.copy(),
        )

        if result is None:
            extra = dict(extra)
            return fail(
                extra.pop("message"),
                extra.pop("error_code"),
                **extra,
            )

        if (
            not isinstance(result, np.ndarray)
            or result.dtype != np.uint8
            or result.shape != image.shape
        ):
            raise RuntimeError("模型输出不符合RGB uint8同尺寸约定")

        return reply(
            result, kind, start, True, "修复完成", **extra
        )

    except ValueError as exc:
        return fail(str(exc), "INVALID_INPUT_OR_PARAMS")
    except ModuleNotFoundError:
        LOG.exception("E dependency missing")
        return fail(
            "模型依赖缺失，请在E的inpaint环境运行",
            "DEPENDENCY_MISSING",
        )
    except Exception:
        LOG.exception("E restoration failed")
        return fail("修复失败，请查看服务日志", "PROCESS_ERROR")
