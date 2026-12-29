import math
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import cv2
import imageio
import numpy as np


# ---------------------------------------------------------------------------
# Helpers: Colors, Shapes & Geometry
# ---------------------------------------------------------------------------

def hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    """Convert '#RRGGBB' to OpenCV (B, G, R)."""
    hex_color = hex_color.lstrip("#")
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return (b, g, r)


def create_shape_bgra(shape: str, hex_color: str, size: int = 200) -> np.ndarray:
    """Create a transparent BGRA image containing a crisp anti-aliased shape."""
    canvas = np.zeros((size, size, 4), dtype=np.uint8)
    bgr = hex_to_bgr(hex_color)
    bgra = (bgr[0], bgr[1], bgr[2], 255)
    cx, cy = size // 2, size // 2
    radius = int(size * 0.45)

    if shape == "Star":
        pts = []
        inner_r = radius * 0.42
        for i in range(10):
            angle = -math.pi / 2 + i * (math.pi / 5)
            r = radius if i % 2 == 0 else inner_r
            pts.append([int(cx + r * math.cos(angle)), int(cy + r * math.sin(angle))])
        cv2.fillPoly(canvas, [np.array(pts, dtype=np.int32)], bgra, lineType=cv2.LINE_AA)

    elif shape == "Circle":
        cv2.circle(canvas, (cx, cy), radius, bgra, -1, lineType=cv2.LINE_AA)

    elif shape == "Square":
        pad = int(size * 0.1)
        cv2.rectangle(canvas, (pad, pad), (size - pad, size - pad), bgra, -1, lineType=cv2.LINE_AA)

    elif shape == "Triangle":
        pts = np.array([
            [cx, cy - radius],
            [int(cx - radius * 0.866), int(cy + radius * 0.6)],
            [int(cx + radius * 0.866), int(cy + radius * 0.6)],
        ], dtype=np.int32)
        cv2.fillPoly(canvas, [pts], bgra, lineType=cv2.LINE_AA)

    return canvas


def load_image_as_bgra(pil_image) -> np.ndarray:
    """Convert a PIL image (RGB or RGBA) into an OpenCV BGRA numpy array."""
    rgba = np.array(pil_image.convert("RGBA"))
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)


def interpolate(start: float, end: float, t: float, mode: str = "Linear") -> float:
    """Interpolate a value dynamically based on normalized frame progress t in [0, 1]."""
    t = max(0.0, min(1.0, t))
    if mode == "Ease In-Out":
        eased = 0.5 - 0.5 * math.cos(math.pi * t)
        return start + (end - start) * eased
    elif mode == "Pulse (Grow & Shrink)":
        pulse = math.sin(math.pi * t)
        return start + (end - start) * pulse
    return start + (end - start) * t


def transform_bgra(img_bgra: np.ndarray, scale: float, angle_deg: float) -> np.ndarray:
    """Resize and rotate a BGRA image without clipping corners."""
    h, w = img_bgra.shape[:2]
    new_w = max(2, int(w * scale))
    new_h = max(2, int(h * scale))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(img_bgra, (new_w, new_h), interpolation=interp)

    if abs(angle_deg) < 0.01:
        return resized

    cx, cy = new_w / 2.0, new_h / 2.0
    mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    cos_v = abs(mat[0, 0])
    sin_v = abs(mat[0, 1])

    bound_w = int((new_h * sin_v) + (new_w * cos_v))
    bound_h = int((new_h * cos_v) + (new_w * sin_v))
    mat[0, 2] += (bound_w / 2.0) - cx
    mat[1, 2] += (bound_h / 2.0) - cy

    return cv2.warpAffine(
        resized,
        mat,
        (bound_w, bound_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )


def overlay_bgra(
    frame_bgr: np.ndarray,
    overlay: np.ndarray,
    center_x: int,
    center_y: int,
    opacity: float = 1.0,
) -> np.ndarray:
    """Alpha-blend a BGRA overlay onto a BGR frame at (center_x, center_y)."""
    out = frame_bgr.copy()
    fh, fw = out.shape[:2]
    oh, ow = overlay.shape[:2]

    x1 = int(center_x - ow // 2)
    y1 = int(center_y - oh // 2)
    x2 = x1 + ow
    y2 = y1 + oh

    # Clip to frame boundaries
    fx1, fy1 = max(0, x1), max(0, y1)
    fx2, fy2 = min(fw, x2), min(fh, y2)
    if fx1 >= fx2 or fy1 >= fy2:
        return out

    ox1, oy1 = fx1 - x1, fy1 - y1
    ox2, oy2 = ox1 + (fx2 - fx1), oy1 + (fy2 - fy1)

    ov_crop = overlay[oy1:oy2, ox1:ox2]
    roi = out[fy1:fy2, fx1:fx2]

    alpha = (ov_crop[:, :, 3:4].astype(np.float32) / 255.0) * float(opacity)
    blended = alpha * ov_crop[:, :, :3].astype(np.float32) + (1.0 - alpha) * roi.astype(np.float32)
    out[fy1:fy2, fx1:fx2] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


# ---------------------------------------------------------------------------
# Configuration Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class AddConfig:
    overlay_bgra: np.ndarray
    start_frame: int
    end_frame: int
    start_x_pct: float = 0.5
    end_x_pct: float = 0.5
    start_y_pct: float = 0.5
    end_y_pct: float = 0.5
    start_scale: float = 0.2
    end_scale: float = 1.2
    start_angle: float = 0.0
    end_angle: float = 180.0
    opacity: float = 1.0
    easing: str = "Linear"


@dataclass
class RemoveTemplateConfig:
    template_bgra: np.ndarray
    start_frame: int
    end_frame: int
    min_scale: float = 0.2
    max_scale: float = 1.5
    scale_steps: int = 18
    threshold: float = 0.65
    dilate_px: int = 6
    inpaint_radius: int = 5
    inpaint_method: str = "TELEA"
    search_downscale: float = 0.75
    debug_overlay: bool = False


@dataclass
class RemoveColorConfig:
    hex_color: str
    start_frame: int
    end_frame: int
    hue_tol: int = 15
    sat_tol: int = 70
    val_tol: int = 70
    min_area: int = 100
    dilate_px: int = 6
    inpaint_radius: int = 5
    inpaint_method: str = "TELEA"
    debug_overlay: bool = False


# ---------------------------------------------------------------------------
# Frame-by-Frame Operations
# ---------------------------------------------------------------------------

def apply_add_to_frame(frame_bgr: np.ndarray, frame_idx: int, cfg: AddConfig) -> np.ndarray:
    """Dynamically transform and overlay an object/shape on a single frame."""
    if frame_idx < cfg.start_frame or frame_idx > cfg.end_frame:
        return frame_bgr

    span = max(1, cfg.end_frame - cfg.start_frame)
    t = (frame_idx - cfg.start_frame) / span
    fh, fw = frame_bgr.shape[:2]

    cx = int(interpolate(cfg.start_x_pct, cfg.end_x_pct, t, cfg.easing) * fw)
    cy = int(interpolate(cfg.start_y_pct, cfg.end_y_pct, t, cfg.easing) * fh)
    scale = interpolate(cfg.start_scale, cfg.end_scale, t, cfg.easing)
    angle = interpolate(cfg.start_angle, cfg.end_angle, t, cfg.easing)

    transformed = transform_bgra(cfg.overlay_bgra, scale=scale, angle_deg=angle)
    return overlay_bgra(frame_bgr, transformed, cx, cy, opacity=cfg.opacity)


def apply_remove_template_to_frame(
    frame_bgr: np.ndarray, frame_idx: int, cfg: RemoveTemplateConfig
) -> np.ndarray:
    """Detect a structure across multiple scales and inpaint it out."""
    if frame_idx < cfg.start_frame or frame_idx > cfg.end_frame:
        return frame_bgr

    fh, fw = frame_bgr.shape[:2]
    ds = max(0.25, min(1.0, cfg.search_downscale))
    search_frame = (
        cv2.resize(frame_bgr, (int(fw * ds), int(fh * ds)), interpolation=cv2.INTER_AREA)
        if ds < 1.0
        else frame_bgr
    )
    sfh, sfw = search_frame.shape[:2]

    tmpl_bgr = cfg.template_bgra[:, :, :3]
    tmpl_alpha = cfg.template_bgra[:, :, 3]
    has_transparency = int(np.min(tmpl_alpha)) < 250
    base_mask = (tmpl_alpha > 127).astype(np.uint8) * 255 if has_transparency else None
    th_orig, tw_orig = tmpl_bgr.shape[:2]

    best_score = -1.0
    best_match = None  # (x, y, w, h, resized_mask_or_None)

    scales = np.linspace(cfg.min_scale, cfg.max_scale, max(2, cfg.scale_steps))
    for s in scales:
        tw = int(tw_orig * s * ds)
        th = int(th_orig * s * ds)
        if tw < 8 or th < 8 or tw >= sfw or th >= sfh:
            continue

        t_resized = cv2.resize(tmpl_bgr, (tw, th), interpolation=cv2.INTER_AREA)

        if has_transparency and base_mask is not None:
            m_resized = cv2.resize(base_mask, (tw, th), interpolation=cv2.INTER_NEAREST)
            mask_3ch = cv2.merge([m_resized, m_resized, m_resized])
            # TM_SQDIFF_NORMED works reliably with masks even for solid-color shapes
            res = cv2.matchTemplate(search_frame, t_resized, cv2.TM_SQDIFF_NORMED, mask=mask_3ch)
            res = np.nan_to_num(res, nan=1.0, posinf=1.0, neginf=1.0)
            min_val, _, min_loc, _ = cv2.minMaxLoc(res)
            score = 1.0 - float(min_val)
            loc = min_loc
        else:
            res = cv2.matchTemplate(search_frame, t_resized, cv2.TM_CCOEFF_NORMED)
            res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            score = float(max_val)
            loc = max_loc

        if score > best_score:
            best_score = score
            best_match = (loc[0], loc[1], tw, th, s)

    if best_match is None or best_score < cfg.threshold:
        return frame_bgr

    # Map detected region back to full-resolution coordinates
    sx, sy, stw, sth, matched_scale = best_match
    x1 = max(0, int(sx / ds))
    y1 = max(0, int(sy / ds))
    full_w = max(4, int(tw_orig * matched_scale))
    full_h = max(4, int(th_orig * matched_scale))
    x2 = min(fw, x1 + full_w)
    y2 = min(fh, y1 + full_h)

    removal_mask = np.zeros((fh, fw), dtype=np.uint8)
    if has_transparency and base_mask is not None:
        m_full = cv2.resize(base_mask, (full_w, full_h), interpolation=cv2.INTER_NEAREST)
        removal_mask[y1:y2, x1:x2] = m_full[: (y2 - y1), : (x2 - x1)]
    else:
        removal_mask[y1:y2, x1:x2] = 255

    if cfg.dilate_px > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (cfg.dilate_px * 2 + 1, cfg.dilate_px * 2 + 1)
        )
        removal_mask = cv2.dilate(removal_mask, kernel)

    if cfg.debug_overlay:
        vis = frame_bgr.copy()
        vis[removal_mask > 0] = (0, 0, 255)  # Highlight detected area in red
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            vis,
            f"Match: {best_score:.2f} | Scale: {matched_scale:.2f}x",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )
        return vis

    flag = cv2.INPAINT_TELEA if cfg.inpaint_method == "TELEA" else cv2.INPAINT_NS
    return cv2.inpaint(frame_bgr, removal_mask, cfg.inpaint_radius, flag)


def apply_remove_color_to_frame(
    frame_bgr: np.ndarray, frame_idx: int, cfg: RemoveColorConfig
) -> np.ndarray:
    """Detect any structure matching a target color (any size/rotation) and inpaint it out."""
    if frame_idx < cfg.start_frame or frame_idx > cfg.end_frame:
        return frame_bgr

    target_bgr = np.uint8([[list(hex_to_bgr(cfg.hex_color))]])
    target_hsv = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2HSV)[0][0]
    h, s, v = int(target_hsv[0]), int(target_hsv[1]), int(target_hsv[2])

    hsv_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    s_low, s_high = max(0, s - cfg.sat_tol), min(255, s + cfg.sat_tol)
    v_low, v_high = max(0, v - cfg.val_tol), min(255, v + cfg.val_tol)

    # Handle OpenCV HSV hue wrap-around [0, 179] (important for red/magenta objects)
    h_low = h - cfg.hue_tol
    h_high = h + cfg.hue_tol
    if h_low < 0:
        m1 = cv2.inRange(hsv_frame, (0, s_low, v_low), (h_high, s_high, v_high))
        m2 = cv2.inRange(hsv_frame, (180 + h_low, s_low, v_low), (179, s_high, v_high))
        raw_mask = cv2.bitwise_or(m1, m2)
    elif h_high > 179:
        m1 = cv2.inRange(hsv_frame, (h_low, s_low, v_low), (179, s_high, v_high))
        m2 = cv2.inRange(hsv_frame, (0, s_low, v_low), (h_high - 180, s_high, v_high))
        raw_mask = cv2.bitwise_or(m1, m2)
    else:
        raw_mask = cv2.inRange(hsv_frame, (h_low, s_low, v_low), (h_high, s_high, v_high))

    # Filter out small noise contours
    contours, _ = cv2.findContours(raw_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean_mask = np.zeros_like(raw_mask)
    for cnt in contours:
        if cv2.contourArea(cnt) >= cfg.min_area:
            cv2.drawContours(clean_mask, [cnt], -1, 255, -1)

    if not np.any(clean_mask):
        return frame_bgr

    if cfg.dilate_px > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (cfg.dilate_px * 2 + 1, cfg.dilate_px * 2 + 1)
        )
        clean_mask = cv2.dilate(clean_mask, kernel)

    if cfg.debug_overlay:
        vis = frame_bgr.copy()
        vis[clean_mask > 0] = (0, 0, 255)
        return vis

    flag = cv2.INPAINT_TELEA if cfg.inpaint_method == "TELEA" else cv2.INPAINT_NS
    return cv2.inpaint(frame_bgr, clean_mask, cfg.inpaint_radius, flag)


# ---------------------------------------------------------------------------
# Video I/O & Pipeline Runner
# ---------------------------------------------------------------------------

def get_video_info(video_path: str) -> dict:
    cap = cv2.VideoCapture(video_path)
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS) or 30.0,
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    return info


def read_single_frame(video_path: str, frame_idx: int) -> Optional[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def process_video(
    input_path: str,
    output_path: str,
    frame_processor: Callable[[np.ndarray, int], np.ndarray],
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> str:
    """Iterate frame-by-frame through a video, apply frame_processor, and export H.264 MP4."""
    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    writer = imageio.get_writer(
        output_path,
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=None,
    )

    idx = 0
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            modified_bgr = frame_processor(frame_bgr, idx)
            modified_rgb = cv2.cvtColor(modified_bgr, cv2.COLOR_BGR2RGB)
            writer.append_data(modified_rgb)
            idx += 1
            if progress_callback and (idx % 3 == 0 or idx == total_frames):
                progress_callback(min(idx, total_frames), total_frames)
    finally:
        cap.release()
        writer.close()

    return output_path


def generate_sample_video(output_path: str, width: int = 640, height: int = 360, fps: int = 30, seconds: int = 4) -> str:
    """Generate a clean test video with a moving background gradient for instant testing."""
    total_frames = fps * seconds
    writer = imageio.get_writer(output_path, fps=fps, codec="libx264", quality=8, macro_block_size=None)
    x_grid = np.linspace(0, 1, width, dtype=np.float32)
    y_grid = np.linspace(0, 1, height, dtype=np.float32)
    xv, yv = np.meshgrid(x_grid, y_grid)

    for i in range(total_frames):
        phase = i / total_frames * 2 * math.pi
        r = np.clip((40 + 60 * xv + 30 * math.sin(phase)) , 0, 255).astype(np.uint8)
        g = np.clip((70 + 80 * yv + 25 * math.cos(phase)), 0, 255).astype(np.uint8)
        b = np.clip((120 + 60 * (1 - xv)), 0, 255).astype(np.uint8)
        frame_rgb = np.stack([r, g, b], axis=-1)

        # Draw a subtle moving grid so inpainting quality is easy to inspect
        shift = (i * 2) % 40
        frame_rgb[:, shift::40, :] = np.clip(frame_rgb[:, shift::40, :].astype(int) + 18, 0, 255).astype(np.uint8)
        frame_rgb[shift::40, :, :] = np.clip(frame_rgb[shift::40, :, :].astype(int) + 18, 0, 255).astype(np.uint8)
        writer.append_data(frame_rgb)

    writer.close()
    return output_path
