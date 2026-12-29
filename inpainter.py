from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from PIL import Image


_LAMA_INSTANCE = None


def is_lama_available() -> bool:
    try:
        import torch
        import simple_lama_inpainting  # noqa: F401
        return hasattr(torch.jit, "load")
    except ImportError:
        return False


def _get_lama():
    global _LAMA_INSTANCE
    if _LAMA_INSTANCE is None:
        from simple_lama_inpainting import SimpleLama
        _LAMA_INSTANCE = SimpleLama()
    return _LAMA_INSTANCE


@dataclass
class InpaintConfig:
    # Method: "LaMa AI (Best Quality)", "Temporal Background Plate (Static Camera)", "OpenCV TELEA (Fast)", "OpenCV NS"
    method: str = "OpenCV TELEA (Fast)"
    dilate_px: int = 7
    feather_px: int = 9           # Soft alpha transition width for edge mixing
    inpaint_radius: int = 5
    use_poisson_blend: bool = False
    match_color_and_grain: bool = True


def build_temporal_background_plate(video_path: str, sample_count: int = 35) -> Optional[np.ndarray]:
    """Build a clean median background image from evenly sampled frames across the video."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return None

    indices = np.linspace(0, max(0, total - 1), min(sample_count, total)).astype(int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()

    if not frames:
        return None
    return np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)


def _match_local_lighting_and_grain(
    frame_bgr: np.ndarray,
    reconstructed_bgr: np.ndarray,
    binary_mask: np.ndarray,
) -> np.ndarray:
    """
    Match the brightness, color cast, and fine texture noise of the reconstructed patch
    to the immediate ring of real background pixels surrounding each masked region.
    """
    out = reconstructed_bgr.copy()
    num_labels, labels = cv2.connectedComponents(binary_mask)

    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    frame_lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    rec_lab = cv2.cvtColor(reconstructed_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    for lbl in range(1, num_labels):
        comp = (labels == lbl).astype(np.uint8) * 255
        dilated = cv2.dilate(comp, ring_kernel)
        ring = cv2.subtract(dilated, comp)

        ring_bool = ring > 0
        comp_bool = comp > 0
        if np.count_nonzero(ring_bool) < 20 or np.count_nonzero(comp_bool) < 10:
            continue

        # 1. Local LAB color & exposure transfer (reduces lighting seams)
        for ch in range(3):
            target_mean = float(np.mean(frame_lab[:, :, ch][ring_bool]))
            src_mean = float(np.mean(rec_lab[:, :, ch][ring_bool]))
            shift = np.clip(target_mean - src_mean, -28.0, 28.0)
            rec_lab[:, :, ch][comp_bool] = np.clip(rec_lab[:, :, ch][comp_bool] + shift, 0, 255)

        # 2. Match subtle high-frequency video grain inside the filled area
        gray_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        high_freq = gray_frame - cv2.GaussianBlur(gray_frame, (5, 5), 0)
        grain_std = float(np.clip(np.std(high_freq[ring_bool]), 0.0, 6.0))
        if grain_std > 0.6:
            rng = np.random.default_rng(seed=lbl)
            noise = rng.normal(0.0, grain_std * 0.45, size=frame_bgr.shape[:2]).astype(np.float32)
            rec_lab[:, :, 0][comp_bool] = np.clip(rec_lab[:, :, 0][comp_bool] + noise[comp_bool], 0, 255)

    out = cv2.cvtColor(rec_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    return out


def _seamless_mix(
    frame_bgr: np.ndarray,
    filled_bgr: np.ndarray,
    core_mask: np.ndarray,
    cfg: InpaintConfig,
) -> np.ndarray:
    """Blend reconstructed background into the original frame without harsh edges."""
    if cfg.match_color_and_grain:
        filled_bgr = _match_local_lighting_and_grain(frame_bgr, filled_bgr, core_mask)

    # Optional Poisson seamless blending per connected object (auto-falls back near borders)
    if cfg.use_poisson_blend:
        fh, fw = frame_bgr.shape[:2]
        result = frame_bgr.copy()
        num_labels, labels = cv2.connectedComponents(core_mask)
        for lbl in range(1, num_labels):
            comp = (labels == lbl).astype(np.uint8) * 255
            ys, xs = np.where(comp > 0)
            if len(xs) < 16:
                continue
            x1, x2 = int(xs.min()), int(xs.max())
            y1, y2 = int(ys.min()), int(ys.max())
            # seamlessClone requires mask strictly inside frame boundaries
            if x1 > 4 and y1 > 4 and x2 < fw - 5 and y2 < fh - 5:
                center = ((x1 + x2) // 2, (y1 + y2) // 2)
                try:
                    result = cv2.seamlessClone(filled_bgr, result, comp, center, cv2.NORMAL_CLONE)
                    continue
                except cv2.error:
                    pass
            # Fallback to feathered blend for border-touching objects
            k = max(3, (cfg.feather_px // 2) * 2 + 1)
            alpha = cv2.GaussianBlur(comp.astype(np.float32) / 255.0, (k, k), 0)[:, :, None]
            result = np.clip(alpha * filled_bgr + (1.0 - alpha) * result, 0, 255).astype(np.uint8)
        return result

    # Feathered Alpha Blending (preserves core 100%, softly mixes the outer transition halo)
    if cfg.feather_px > 0:
        k = (cfg.feather_px // 2) * 2 + 1
        soft_mask = cv2.GaussianBlur(core_mask.astype(np.float32) / 255.0, (k, k), 0)
        # Keep the interior solid while feathering only the outer boundary
        alpha = np.maximum(core_mask.astype(np.float32) / 255.0, soft_mask)[:, :, None]
    else:
        alpha = (core_mask > 0).astype(np.float32)[:, :, None]

    blended = alpha * filled_bgr.astype(np.float32) + (1.0 - alpha) * frame_bgr.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def inpaint_and_blend(
    frame_bgr: np.ndarray,
    raw_mask: np.ndarray,
    cfg: InpaintConfig,
    bg_plate: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Dilate mask, reconstruct background via chosen engine, and mix smoothly into the frame."""
    if not np.any(raw_mask):
        return frame_bgr

    mask = (raw_mask > 0).astype(np.uint8) * 255
    if cfg.dilate_px > 0:
        k = cfg.dilate_px * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.dilate(mask, kernel)

    fh, fw = frame_bgr.shape[:2]

    if cfg.method.startswith("Temporal") and bg_plate is not None and bg_plate.shape == frame_bgr.shape:
        filled = bg_plate.copy()
    elif cfg.method.startswith("LaMa") and is_lama_available():
        lama = _get_lama()
        pil_rgb = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        pil_mask = Image.fromarray(mask).convert("L")
        lama_out = np.array(lama(pil_rgb, pil_mask))
        # LaMa may pad output to multiples of 8; crop cleanly back to original frame size
        filled = cv2.cvtColor(lama_out[:fh, :fw], cv2.COLOR_RGB2BGR)
    elif "NS" in cfg.method:
        filled = cv2.inpaint(frame_bgr, mask, cfg.inpaint_radius, cv2.INPAINT_NS)
    else:
        filled = cv2.inpaint(frame_bgr, mask, cfg.inpaint_radius, cv2.INPAINT_TELEA)

    return _seamless_mix(frame_bgr, filled, mask, cfg)
