"""Multi-task CNN manipulation detection & pixel-level localization module (PyTorch CPU).

Supports:
- ForensicUNetResNet18 (6-ch RGB + SRM noise residuals + Native ELA -> image logit + 112x112 spatial mask)
- Backwards-compatible ForensicResNet18 / ForensicResidualCNN weights

Calibration & Domain Warning:
- Temperature calibration is fitted on held-out validation splits of general manipulation datasets
  (IMD2020 / CASIA2.0 / CocoGlide), NOT calibrated on agricultural crop field photography.
- Outputs are strictly supporting forensic indicators for officer review, never proof of fraud.
"""
import io
import json
import os
import threading
import numpy as np
from PIL import Image, ImageChops

DEFAULT_MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
DEFAULT_MODEL_PATH = os.path.join(DEFAULT_MODEL_DIR, "forensic_cnn.pt")
DEFAULT_META_PATH = os.path.join(DEFAULT_MODEL_DIR, "forensic_cnn_meta.json")

_CACHE_LOCK = threading.Lock()
_MODEL_CACHE = {}

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _compute_srm_maps_u8(gray_arr: np.ndarray) -> tuple:
    """Compute 3x3 and 5x5 high-pass SRM noise/edge residual maps in [0, 255] uint8."""
    g = gray_arr.astype(np.float32)
    p1 = np.pad(g, 1, mode="edge")
    # 3x3 high-pass kernel: [[-1, 2, -1], [2, -4, 2], [-1, 2, -1]] / 4
    s3 = (
        -p1[:-2, :-2] + 2.0 * p1[:-2, 1:-1] - p1[:-2, 2:]
        + 2.0 * p1[1:-1, :-2] - 4.0 * p1[1:-1, 1:-1] + 2.0 * p1[1:-1, 2:]
        - p1[2:, :-2] + 2.0 * p1[2:, 1:-1] - p1[2:, 2:]
    ) / 4.0
    s3_u8 = np.clip(np.abs(s3) * 8.0, 0.0, 255.0).astype(np.uint8)

    # 5x5 local variance / second-order Laplacian approximation (mean5 - center)
    p2 = np.pad(g, 2, mode="edge")
    k5_sum = np.zeros_like(g)
    for dy in range(5):
        for dx in range(5):
            k5_sum += p2[dy : dy + g.shape[0], dx : dx + g.shape[1]]
    s5 = g - (k5_sum / 25.0)
    s5_u8 = np.clip(np.abs(s5) * 6.0, 0.0, 255.0).astype(np.uint8)
    return s3_u8, s5_u8


def extract_forensic_channels_u8(img: Image.Image, size: int = 224, ela_quality: int = 90) -> np.ndarray:
    """Extract uint8 (6, size, size): RGB (3), SRM3 (1), SRM5 (1), Native ELA luminance (1)."""
    rgb_full = img.convert("RGB")
    # Cap extremely huge inputs at 1024px max side only for SRM memory bounds while keeping DCT grid clean
    w, h = rgb_full.size
    if max(w, h) > 1280:
        scale = 1280.0 / max(w, h)
        nw = max(16, (int(w * scale) // 8) * 8)
        nh = max(16, (int(h * scale) // 8) * 8)
        rgb_work = rgb_full.resize((nw, nh), Image.Resampling.BILINEAR)
    else:
        rgb_work = rgb_full

    buf = io.BytesIO()
    rgb_work.save(buf, "JPEG", quality=ela_quality)
    buf.seek(0)
    with Image.open(buf) as resaved:
        ela_gray = ImageChops.difference(rgb_work, resaved.convert("RGB")).convert("L")

    gray_arr = np.asarray(rgb_work.convert("L"), dtype=np.uint8)
    srm3_u8, srm5_u8 = _compute_srm_maps_u8(gray_arr)

    rgb_res = np.asarray(rgb_work.resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)
    srm3_res = np.asarray(Image.fromarray(srm3_u8).resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)
    srm5_res = np.asarray(Image.fromarray(srm5_u8).resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)
    ela_raw = np.clip((np.asarray(ela_gray.resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0) * 10.0, 0.0, 1.0)
    ela_res = np.clip(ela_raw * 255.0, 0.0, 255.0).astype(np.uint8)

    out = np.zeros((6, size, size), dtype=np.uint8)
    out[:3] = np.transpose(rgb_res, (2, 0, 1))
    out[3] = srm3_res
    out[4] = srm5_res
    out[5] = ela_res
    return out


def compute_rgb_ela_array(img: Image.Image, size: int = 224, ela_quality: int = 90, arch: str = "unet_resnet18_6ch") -> np.ndarray:
    """Normalize extracted 6-channel array into float32 (6, size, size) matching model architecture."""
    if arch == "unet_resnet18_6ch":
        u8 = extract_forensic_channels_u8(img, size=size, ela_quality=ela_quality)
        rgb = (u8[:3].astype(np.float32) / 255.0 - _IMAGENET_MEAN[:, None, None]) / _IMAGENET_STD[:, None, None]
        res = (u8[3:].astype(np.float32) / 255.0 - 0.5) / 0.5
        return np.concatenate([rgb, res], axis=0).astype(np.float32)

    # Legacy 6-ch RGB + RGB-ELA path
    rgb_full = img.convert("RGB")
    buf = io.BytesIO()
    rgb_full.save(buf, "JPEG", quality=ela_quality)
    buf.seek(0)
    with Image.open(buf) as resaved:
        diff_full = ImageChops.difference(rgb_full, resaved.convert("RGB"))
    rgb_arr = np.asarray(rgb_full.resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    rgb_norm = (rgb_arr - _IMAGENET_MEAN) / _IMAGENET_STD
    ela_arr = np.clip((np.asarray(diff_full.resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0) * 10.0, 0.0, 1.0)
    ela_norm = (ela_arr - 0.5) / 0.5
    return np.transpose(np.concatenate([rgb_norm, ela_norm], axis=-1), (2, 0, 1)).astype(np.float32)


def _build_unet_resnet18_6ch(pretrained: bool = False):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision.models as tv_models

    class UpBlock(nn.Module):
        def __init__(self, in_ch, skip_ch, out_ch):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(in_ch + skip_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.GELU(),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.GELU(),
            )

        def forward(self, x, skip):
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            return self.conv(torch.cat([x, skip], dim=1))

    class ForensicUNetResNet18(nn.Module):
        """Shared 6-ch ResNet18 encoder -> UNet pixel localization head + coupled image classifier."""

        def __init__(self, pretrained_enc=False):
            super().__init__()
            weights = tv_models.ResNet18_Weights.IMAGENET1K_V1 if pretrained_enc else None
            enc = tv_models.resnet18(weights=weights)
            old_conv = enc.conv1
            new_conv = nn.Conv2d(
                6, old_conv.out_channels,
                kernel_size=old_conv.kernel_size, stride=old_conv.stride,
                padding=old_conv.padding, bias=False,
            )
            if pretrained_enc:
                with torch.no_grad():
                    new_conv.weight[:, :3] = old_conv.weight
                    gray_w = old_conv.weight.mean(dim=1, keepdim=True) * 0.6
                    new_conv.weight[:, 3:] = gray_w.repeat(1, 3, 1, 1)
            self.conv1 = new_conv
            self.bn1 = enc.bn1
            self.relu = enc.relu
            self.maxpool = enc.maxpool
            self.layer1 = enc.layer1  # 64 @ 56
            self.layer2 = enc.layer2  # 128 @ 28
            self.layer3 = enc.layer3  # 256 @ 14
            self.layer4 = enc.layer4  # 512 @ 7

            self.up3 = UpBlock(512, 256, 192)
            self.up2 = UpBlock(192, 128, 96)
            self.up1 = UpBlock(96, 64, 48)
            self.up0 = UpBlock(48, 64, 32)
            self.mask_head = nn.Conv2d(32, 1, kernel_size=1)

            self.cls_head = nn.Sequential(
                nn.Dropout(0.35),
                nn.Linear(512 * 2 + 3, 128),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(128, 1),
            )

        def forward(self, x):
            e0 = self.relu(self.bn1(self.conv1(x)))  # (B, 64, 112, 112)
            e1 = self.layer1(self.maxpool(e0))        # (B, 64, 56, 56)
            e2 = self.layer2(e1)                      # (B, 128, 28, 28)
            e3 = self.layer3(e2)                      # (B, 256, 14, 14)
            e4 = self.layer4(e3)                      # (B, 512, 7, 7)

            d3 = self.up3(e4, e3)
            d2 = self.up2(d3, e2)
            d1 = self.up1(d2, e1)
            d0 = self.up0(d1, e0)
            mask_logits = self.mask_head(d0).squeeze(1)  # (B, 112, 112)

            m_prob = torch.sigmoid(mask_logits)
            m_flat = m_prob.flatten(1)
            k = max(1, m_flat.shape[1] // 20)  # top 5% suspicious area mean
            top5_mean = torch.topk(m_flat, k, dim=1).values.mean(dim=1, keepdim=True)
            m_stats = torch.cat([
                m_flat.max(dim=1, keepdim=True).values,
                m_flat.mean(dim=1, keepdim=True),
                top5_mean,
            ], dim=1)

            g_avg = e4.mean(dim=(2, 3))
            g_max = e4.amax(dim=(2, 3))
            cls_in = torch.cat([g_avg, g_max, m_stats], dim=1)
            cls_logit = self.cls_head(cls_in).squeeze(1)
            return cls_logit, mask_logits

    return ForensicUNetResNet18(pretrained_enc=pretrained)


def _build_resnet18_6ch(pretrained: bool = False):
    import torch
    import torch.nn as nn
    import torchvision.models as tv_models

    weights = tv_models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    net = tv_models.resnet18(weights=weights)
    old_conv = net.conv1
    new_conv = nn.Conv2d(6, old_conv.out_channels, kernel_size=old_conv.kernel_size, stride=old_conv.stride, padding=old_conv.padding, bias=False)
    net.conv1 = new_conv
    net.fc = nn.Sequential(nn.Dropout(0.40), nn.Linear(net.fc.in_features, 1))
    return net


def render_tamper_overlay(orig_img: Image.Image, prob_mask: np.ndarray, mask_thresh: float = 0.50) -> Image.Image:
    """Render translucent red-amber predicted tampering heatmap overlay onto original RGB photo."""
    base = orig_img.convert("RGB")
    w, h = base.size
    m_img = Image.fromarray(np.clip(prob_mask * 255.0, 0, 255).astype(np.uint8), mode="L").resize((w, h), Image.Resampling.BILINEAR)
    m_arr = np.asarray(m_img, dtype=np.float32) / 255.0

    # Highlight regions >= mask_thresh strongly; subtle amber hint down to 0.35
    alpha = np.where(m_arr >= mask_thresh, 0.35 + 0.45 * np.clip((m_arr - mask_thresh) / max(1e-6, 1.0 - mask_thresh), 0.0, 1.0), 0.0)
    hint = (m_arr >= 0.35) & (m_arr < mask_thresh)
    alpha = np.where(hint, 0.16, alpha)

    heat = np.zeros((h, w, 3), dtype=np.float32)
    heat[..., 0] = 239.0
    heat[..., 1] = np.where(m_arr >= mask_thresh, 40.0, 180.0)
    heat[..., 2] = 20.0

    base_arr = np.asarray(base, dtype=np.float32)
    blended = base_arr * (1.0 - alpha[..., None]) + heat * alpha[..., None]
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")


def clear_cache():
    with _CACHE_LOCK:
        _MODEL_CACHE.clear()


def _load_cached(model_path=None, meta_path=None):
    mpath = model_path or DEFAULT_MODEL_PATH
    jpath = meta_path or DEFAULT_META_PATH
    if not os.path.exists(mpath) or not os.path.exists(jpath):
        return None, None, "Trained CNN weights or metadata file not found."
    try:
        import torch
    except Exception as e:
        return None, None, f"PyTorch runtime unavailable ({type(e).__name__})."

    key = (os.path.abspath(mpath), os.path.getmtime(mpath))
    with _CACHE_LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
        try:
            with open(jpath, encoding="utf-8") as fh:
                meta = json.load(fh)
            arch = meta.get("arch", "resnet18_6ch")
            if arch == "unet_resnet18_6ch":
                model = _build_unet_resnet18_6ch(pretrained=False)
            elif arch == "resnet18_6ch":
                model = _build_resnet18_6ch(pretrained=False)
            else:
                return None, None, f"Unsupported CNN architecture '{arch}'."
            state = torch.load(mpath, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            model.eval()
            _MODEL_CACHE.clear()
            _MODEL_CACHE[key] = (model, meta, None)
            return model, meta, None
        except Exception as e:
            return None, None, f"Could not load CNN weights: {type(e).__name__}: {str(e)[:120]}"


def predict(img: Image.Image, model_path=None, meta_path=None, return_mask: bool = False) -> dict:
    """Run safe CNN classification + optional pixel-level tampering localization without raising."""
    base_disclaimer = (
        "Supporting CNN screening indicator trained on public manipulation datasets (not calibrated on "
        "field-surveyed crop damage photos). Cannot independently confirm tampering or insurance fraud."
    )
    model, meta, err = _load_cached(model_path=model_path, meta_path=meta_path)
    if model is None or meta is None:
        return {
            "status": "UNAVAILABLE",
            "prediction": None,
            "flagged": False,
            "raw_score": None,
            "calibrated_score": None,
            "is_calibrated": False,
            "decision_threshold": None,
            "confidence_band": None,
            "localization_available": False,
            "tampered_area_pct": None,
            "mask_peak_prob": None,
            "mask_array": None,
            "model_name": "ForensicUNetResNet18",
            "trained_dataset": None,
            "note": err or "CNN model unavailable.",
            "disclaimer": base_disclaimer,
        }

    try:
        import torch

        arch = meta.get("arch", "resnet18_6ch")
        size = int(meta.get("input_size", 224))
        ela_q = int(meta.get("ela_quality", 90))
        thresh = float(meta.get("decision_threshold", 0.5))
        cal = meta.get("calibration") or {}
        temp = float(cal.get("temperature") or 1.0)
        is_cal = bool(cal.get("method") == "temperature_scaling" and cal.get("temperature"))
        mask_thresh = float(meta.get("mask_threshold", 0.50))

        arr = compute_rgb_ela_array(img, size=size, ela_quality=ela_q, arch=arch)
        tensor = torch.from_numpy(arr).unsqueeze(0)
        mask_arr = None
        tampered_pct = None
        mask_peak = None
        with torch.no_grad():
            out = model(tensor)
            if isinstance(out, tuple):
                cls_logit, mask_logits = out
                logit = float(cls_logit.reshape(-1)[0].item())
                m_prob = torch.sigmoid(mask_logits[0]).cpu().numpy().astype(np.float32)
                mask_arr = m_prob
                tampered_pct = round(float((m_prob >= mask_thresh).mean()) * 100.0, 2)
                mask_peak = round(float(m_prob.max()), 3)
            else:
                logit = float(out.reshape(-1)[0].item())

        raw_score = 1.0 / (1.0 + float(np.exp(-np.clip(logit, -20.0, 20.0))))
        cal_score = 1.0 / (1.0 + float(np.exp(-np.clip(logit / max(0.05, temp), -20.0, 20.0)))) if is_cal else raw_score
        eff_score = cal_score if is_cal else raw_score
        score_r = round(eff_score, 3)
        raw_r = round(raw_score, 3)
        is_manip = eff_score >= thresh
        margin = abs(eff_score - thresh)
        band = "HIGH" if margin >= 0.25 else ("MODERATE" if margin >= 0.12 else "LOW")

        loc_avail = mask_arr is not None
        loc_note = f"; localized suspicious region ~{tampered_pct}% (peak {mask_peak})" if loc_avail else ""
        cal_lbl = "temperature-calibrated on public benchmark val split" if is_cal else "uncalibrated model score"

        res = {
            "status": "OK",
            "prediction": "manipulated" if is_manip else "authentic",
            "flagged": bool(is_manip),
            "raw_score": raw_r,
            "calibrated_score": round(cal_score, 3) if is_cal else None,
            "is_calibrated": is_cal,
            "calibration_domain": cal.get("calibrated_on_domain"),
            "decision_threshold": round(thresh, 3),
            "confidence_band": band,
            "localization_available": loc_avail,
            "mask_threshold": round(mask_thresh, 2) if loc_avail else None,
            "tampered_area_pct": tampered_pct,
            "mask_peak_prob": mask_peak,
            "model_name": meta.get("model_name", "ForensicUNetResNet18"),
            "trained_dataset": meta.get("dataset"),
            "test_metrics_summary": meta.get("test_metrics"),
            "note": (
                f"CNN screen predicted '{'manipulated' if is_manip else 'authentic'}' "
                f"({cal_lbl}: {score_r} vs threshold {round(thresh, 3)}; {band} separation{loc_note})."
            ),
            "disclaimer": base_disclaimer,
        }
        if return_mask and mask_arr is not None:
            res["mask_array"] = mask_arr
        return res
    except Exception as e:
        return {
            "status": "ERROR",
            "prediction": None,
            "flagged": False,
            "raw_score": None,
            "calibrated_score": None,
            "is_calibrated": False,
            "decision_threshold": None,
            "confidence_band": None,
            "localization_available": False,
            "tampered_area_pct": None,
            "mask_peak_prob": None,
            "mask_array": None,
            "model_name": meta.get("model_name", "ForensicUNetResNet18"),
            "trained_dataset": meta.get("dataset"),
            "note": f"CNN inference failed safely: {type(e).__name__}: {str(e)[:120]}",
            "disclaimer": base_disclaimer,
        }
