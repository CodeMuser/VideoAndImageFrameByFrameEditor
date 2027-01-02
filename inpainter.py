from dataclasses import dataclass
from typing import List, Optional, Tuple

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
    method: str = "OpenCV TELEA (Fast)"
    dilate_px: int = 6
    feather_px: int = 9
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
    """Match brightness, color cast, and fine texture grain to the ring surrounding each mask."""
    num_labels, labels = cv2.connectedComponents(binary_mask)
    if num_labels <= 1:
        return reconstructed_bgr

    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    frame_lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    rec_lab = cv2.cvtColor(reconstructed_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    gray_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    high_freq = gray_frame - cv2.GaussianBlur(gray_frame, (5, 5), 0)

    for lbl in range(1, num_labels):
        comp = (labels == lbl).astype(np.uint8) * 255
        ring = cv2.subtract(cv2.dilate(comp, ring_kernel), comp)
        ring_bool = ring > 0
        comp_bool = comp > 0
        if np.count_nonzero(ring_bool) < 20 or np.count_nonzero(comp_bool) < 10:
            continue

        for ch in range(3):
            target_mean = float(np.mean(frame_lab[:, :, ch][ring_bool]))
            src_mean = float(np.mean(rec_lab[:, :, ch][ring_bool]))
            shift = np.clip(target_mean - src_mean, -28.0, 28.0)
            rec_lab[:, :, ch][comp_bool] = np.clip(rec_lab[:, :, ch][comp_bool] + shift, 0, 255)

        grain_std = float(np.clip(np.std(high_freq[ring_bool]), 0.0, 6.0))
        if grain_std > 0.6:
            rng = np.random.default_rng(seed=lbl)
            noise = rng.normal(0.0, grain_std * 0.45, size=frame_bgr.shape[:2]).astype(np.float32)
            rec_lab[:, :, 0][comp_bool] = np.clip(rec_lab[:, :, 0][comp_bool] + noise[comp_bool], 0, 255)

    return cv2.cvtColor(rec_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def _seamless_mix(
    frame_bgr: np.ndarray,
    filled_bgr: np.ndarray,
    core_mask: np.ndarray,
    cfg: InpaintConfig,
) -> np.ndarray:
    if cfg.match_color_and_grain:
        filled_bgr = _match_local_lighting_and_grain(frame_bgr, filled_bgr, core_mask)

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
            if x1 > 4 and y1 > 4 and x2 < fw - 5 and y2 < fh - 5:
                center = ((x1 + x2) // 2, (y1 + y2) // 2)
                try:
                    result = cv2.seamlessClone(filled_bgr, result, comp, center, cv2.NORMAL_CLONE)
                    continue
                except cv2.error:
                    pass
            k = max(3, (cfg.feather_px // 2) * 2 + 1)
            alpha = cv2.GaussianBlur(comp.astype(np.float32) / 255.0, (k, k), 0)[:, :, None]
            result = np.clip(alpha * filled_bgr + (1.0 - alpha) * result, 0, 255).astype(np.uint8)
        return result

    if cfg.feather_px > 0:
        k = (cfg.feather_px // 2) * 2 + 1
        soft_mask = cv2.GaussianBlur(core_mask.astype(np.float32) / 255.0, (k, k), 0)
        alpha = np.maximum(core_mask.astype(np.float32) / 255.0, soft_mask)[:, :, None]
    else:
        alpha = (core_mask > 0).astype(np.float32)[:, :, None]

    blended = alpha * filled_bgr.astype(np.float32) + (1.0 - alpha) * frame_bgr.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def _inpaint_single_roi(
    roi_bgr: np.ndarray,
    roi_raw_mask: np.ndarray,
    cfg: InpaintConfig,
    roi_bg_plate: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Run dilation, reconstruction, and seamless mixing strictly inside a cropped ROI."""
    if not np.any(roi_raw_mask):
        return roi_bgr

    mask = (roi_raw_mask > 0).astype(np.uint8) * 255
    if cfg.dilate_px > 0:
        k = cfg.dilate_px * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.dilate(mask, kernel)

    rh, rw = roi_bgr.shape[:2]

    if cfg.method.startswith("Temporal") and roi_bg_plate is not None and roi_bg_plate.shape == roi_bgr.shape:
        filled = roi_bg_plate.copy()
    elif cfg.method.startswith("LaMa") and is_lama_available():
        lama = _get_lama()
        pil_rgb = Image.fromarray(cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB))
        pil_mask = Image.fromarray(mask).convert("L")
        lama_out = np.array(lama(pil_rgb, pil_mask))
        filled = cv2.cvtColor(lama_out[:rh, :rw], cv2.COLOR_RGB2BGR)
    elif "NS" in cfg.method:
        filled = cv2.inpaint(roi_bgr, mask, cfg.inpaint_radius, cv2.INPAINT_NS)
    else:
        filled = cv2.inpaint(roi_bgr, mask, cfg.inpaint_radius, cv2.INPAINT_TELEA)

    return _seamless_mix(roi_bgr, filled, mask, cfg)


def _merge_overlapping_rois(rois: List[List[int]]) -> List[Tuple[int, int, int, int]]:
    """Merge overlapping padded ROI rectangles so nearby logos inpaint together cleanly."""
    rects = [list(r) for r in rois]
    changed = True
    while changed:
        changed = False
        merged = []
        while rects:
            cur = rects.pop(0)
            i = 0
            while i < len(rects):
                oth = rects[i]
                if not (cur[2] <= oth[0] or cur[0] >= oth[2] or cur[3] <= oth[1] or cur[1] >= oth[3]):
                    cur = [min(cur[0], oth[0]), min(cur[1], oth[1]), max(cur[2], oth[2]), max(cur[3], oth[3])]
                    rects.pop(i)
                    changed = True
                else:
                    i += 1
            merged.append(cur)
        rects = merged
    return [(int(r[0]), int(r[1]), int(r[2]), int(r[3])) for r in rects]


def _roi_pad_for_box(bw: int, bh: int, cfg: InpaintConfig) -> int:
    """Choose a tight context border around a logo box (enough context for LaMa/TELEA)."""
    base = max(48, cfg.dilate_px * 3 + cfg.feather_px * 2 + 12)
    if cfg.method.startswith("LaMa"):
        return max(64, int(max(bw, bh) * 0.65), base)
    return max(base, int(max(bw, bh) * 0.35))


def inpaint_removal_boxes(
    frame_bgr: np.ndarray,
    box_entries: List[Tuple[int, int, int, int, Optional[np.ndarray]]],
    cfg: InpaintConfig,
    bg_plate: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Fast table-driven removal: crops ONLY the small padded ROI(s) around the listed boxes
    instead of running inpainting over the entire video frame.

    box_entries: list of (x1, y1, x2, y2, optional_local_mask_u8)
    """
    if not box_entries:
        return frame_bgr

    fh, fw = frame_bgr.shape[:2]
    padded_rois: List[List[int]] = []
    clamped_boxes = []

    for x1, y1, x2, y2, local_mask in box_entries:
        cx1 = max(0, min(fw - 1, int(x1)))
        cy1 = max(0, min(fh - 1, int(y1)))
        cx2 = max(cx1 + 1, min(fw, int(x2)))
        cy2 = max(cy1 + 1, min(fh, int(y2)))
        bw, bh = cx2 - cx1, cy2 - cy1
        pad = _roi_pad_for_box(bw, bh, cfg)
        padded_rois.append([max(0, cx1 - pad), max(0, cy1 - pad), min(fw, cx2 + pad), min(fh, cy2 + pad)])
        clamped_boxes.append((cx1, cy1, cx2, cy2, local_mask))

    clusters = _merge_overlapping_rois(padded_rois)
    out = frame_bgr.copy()

    for rx1, ry1, rx2, ry2 in clusters:
        rw, rh = rx2 - rx1, ry2 - ry1
        roi_mask = np.zeros((rh, rw), dtype=np.uint8)

        for cx1, cy1, cx2, cy2, local_mask in clamped_boxes:
            if cx2 <= rx1 or cx1 >= rx2 or cy2 <= ry1 or cy1 >= ry2:
                continue
            lx1, ly1 = cx1 - rx1, cy1 - ry1
            lx2, ly2 = cx2 - rx1, cy2 - ry1
            bw, bh = cx2 - cx1, cy2 - cy1
            if local_mask is not None:
                m = local_mask
                if m.shape[:2] != (bh, bw):
                    m = cv2.resize(m, (bw, bh), interpolation=cv2.INTER_NEAREST)
                roi_mask[ly1:ly2, lx1:lx2] = cv2.bitwise_or(
                    roi_mask[ly1:ly2, lx1:lx2], ((m > 127).astype(np.uint8)) * 255
                )
            else:
                roi_mask[ly1:ly2, lx1:lx2] = 255

        if not np.any(roi_mask):
            continue

        roi_bgr = out[ry1:ry2, rx1:rx2]
        roi_bg = bg_plate[ry1:ry2, rx1:rx2] if (bg_plate is not None and bg_plate.shape == frame_bgr.shape) else None
        out[ry1:ry2, rx1:rx2] = _inpaint_single_roi(roi_bgr, roi_mask, cfg, roi_bg_plate=roi_bg)

    return out


def inpaint_and_blend(
    frame_bgr: np.ndarray,
    raw_mask: np.ndarray,
    cfg: InpaintConfig,
    bg_plate: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Full-mask entry point (used by Auto Rules & legacy masks), now automatically
    cropped to tight padded ROI clusters so small masks run 20x-80x faster.
    """
    if raw_mask is None or not np.any(raw_mask):
        return frame_bgr

    fh, fw = frame_bgr.shape[:2]
    bin_mask = (raw_mask > 0).astype(np.uint8) * 255
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
    if num_labels <= 1:
        return frame_bgr

    padded_rois: List[List[int]] = []
    for lbl in range(1, num_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        w = int(stats[lbl, cv2.CC_STAT_WIDTH])
        h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        pad = _roi_pad_for_box(w, h, cfg)
        padded_rois.append([max(0, x - pad), max(0, y - pad), min(fw, x + w + pad), min(fh, y + h + pad)])

    clusters = _merge_overlapping_rois(padded_rois)
    total_roi_area = sum((r[2] - r[0]) * (r[3] - r[1]) for r in clusters)
    if total_roi_area >= int(fh * fw * 0.70):
        return _inpaint_single_roi(frame_bgr, bin_mask, cfg, roi_bg_plate=bg_plate)

    out = frame_bgr.copy()
    for rx1, ry1, rx2, ry2 in clusters:
        roi_bgr = out[ry1:ry2, rx1:rx2]
        roi_mask = bin_mask[ry1:ry2, rx1:rx2]
        roi_bg = bg_plate[ry1:ry2, rx1:rx2] if (bg_plate is not None and bg_plate.shape == frame_bgr.shape) else None
        out[ry1:ry2, rx1:rx2] = _inpaint_single_roi(roi_bgr, roi_mask, cfg, roi_bg_plate=roi_bg)
    return out
