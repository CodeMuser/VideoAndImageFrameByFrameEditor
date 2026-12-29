import math
import os
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple, Union

import cv2
import imageio
import imageio_ffmpeg
import numpy as np

from detectors import (
    AIRemoveRule,
    ColorRemoveRule,
    TemplateRemoveRule,
    detect_ai_mask,
    detect_color_mask,
    detect_template_mask,
    hex_to_bgr,
    rotate_bgra,
)
from inpainter import InpaintConfig, inpaint_and_blend


# ---------------------------------------------------------------------------
# Shape & Overlay Helpers
# ---------------------------------------------------------------------------

def create_shape_bgra(shape: str, hex_color: str, size: int = 220) -> np.ndarray:
    canvas = np.zeros((size, size, 4), dtype=np.uint8)
    bgr = hex_to_bgr(hex_color)
    bgra = (bgr[0], bgr[1], bgr[2], 255)
    cx, cy = size // 2, size // 2
    radius = int(size * 0.44)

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
    rgba = np.array(pil_image.convert("RGBA"))
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)


def interpolate(start: float, end: float, t: float, mode: str = "Linear") -> float:
    t = max(0.0, min(1.0, t))
    if mode == "Ease In-Out":
        eased = 0.5 - 0.5 * math.cos(math.pi * t)
        return start + (end - start) * eased
    if mode == "Pulse (Grow & Shrink)":
        return start + (end - start) * math.sin(math.pi * t)
    return start + (end - start) * t


def transform_bgra(img_bgra: np.ndarray, scale: float, angle_deg: float) -> np.ndarray:
    h, w = img_bgra.shape[:2]
    nw, nh = max(2, int(w * scale)), max(2, int(h * scale))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(img_bgra, (nw, nh), interpolation=interp)
    return rotate_bgra(resized, angle_deg)


def overlay_bgra(
    frame_bgr: np.ndarray,
    overlay: np.ndarray,
    center_x: int,
    center_y: int,
    opacity: float = 1.0,
    edge_softness: int = 1,
) -> np.ndarray:
    out = frame_bgr.copy()
    fh, fw = out.shape[:2]
    oh, ow = overlay.shape[:2]

    x1, y1 = int(center_x - ow // 2), int(center_y - oh // 2)
    x2, y2 = x1 + ow, y1 + oh
    fx1, fy1 = max(0, x1), max(0, y1)
    fx2, fy2 = min(fw, x2), min(fh, y2)
    if fx1 >= fx2 or fy1 >= fy2:
        return out

    ox1, oy1 = fx1 - x1, fy1 - y1
    ox2, oy2 = ox1 + (fx2 - fx1), oy1 + (fy2 - fy1)
    ov_crop = overlay[oy1:oy2, ox1:ox2]
    roi = out[fy1:fy2, fx1:fx2]

    alpha_2d = (ov_crop[:, :, 3].astype(np.float32) / 255.0) * float(opacity)
    if edge_softness > 0 and min(alpha_2d.shape[:2]) > 5:
        k = edge_softness * 2 + 1
        alpha_2d = cv2.GaussianBlur(alpha_2d, (k, k), 0)

    alpha = alpha_2d[:, :, None]
    blended = alpha * ov_crop[:, :, :3].astype(np.float32) + (1.0 - alpha) * roi.astype(np.float32)
    out[fy1:fy2, fx1:fx2] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


# ---------------------------------------------------------------------------
# Multi-Layer Add Config & Unified Pipeline
# ---------------------------------------------------------------------------

@dataclass
class AddLayer:
    layer_id: str
    name: str
    overlay_bgra: np.ndarray
    start_frame: int
    end_frame: int
    start_x_pct: float = 0.5
    end_x_pct: float = 0.5
    start_y_pct: float = 0.5
    end_y_pct: float = 0.5
    start_scale: float = 0.20
    end_scale: float = 0.90
    start_angle: float = 0.0
    end_angle: float = 0.0
    opacity: float = 1.0
    easing: str = "Linear"
    edge_softness: int = 1
    enabled: bool = True


RemoveRule = Union[TemplateRemoveRule, ColorRemoveRule, AIRemoveRule]


def process_single_frame(
    frame_bgr: np.ndarray,
    frame_idx: int,
    remove_rules: List[RemoveRule],
    inpaint_cfg: InpaintConfig,
    add_layers: List[AddLayer],
    bg_plate: Optional[np.ndarray] = None,
    show_removal_debug: bool = False,
    show_add_guides: bool = False,
    selected_add_id: Optional[str] = None,
) -> np.ndarray:
    """
    Full frame-by-frame pipeline:
      1. Run all active removal rules -> combine all small/big instance masks.
      2. Reconstruct & seamlessly blend background.
      3. Composite all enabled dynamic Add layers in stack order.
    """
    out = frame_bgr.copy()
    fh, fw = out.shape[:2]

    # --- Stage 1: Multi-Object / Multi-Rule Removal ---
    combined_mask = np.zeros((fh, fw), dtype=np.uint8)
    all_detections = []

    for rule in remove_rules:
        if frame_idx < rule.start_frame or frame_idx > rule.end_frame:
            continue
        if isinstance(rule, TemplateRemoveRule):
            m, dets = detect_template_mask(out, rule)
        elif isinstance(rule, ColorRemoveRule):
            m, dets = detect_color_mask(out, rule)
        elif isinstance(rule, AIRemoveRule):
            m, dets = detect_ai_mask(out, rule)
        else:
            continue

        combined_mask = cv2.bitwise_or(combined_mask, m)
        all_detections.extend(dets)

    if np.any(combined_mask):
        if show_removal_debug:
            # Red translucent mask + green boxes showing every detected small/big instance
            red_layer = out.copy()
            red_layer[combined_mask > 0] = (0, 0, 255)
            out = cv2.addWeighted(out, 0.55, red_layer, 0.45, 0)
            for det in all_detections:
                x1, y1, x2, y2 = det["box"]
                cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    out,
                    det["label"],
                    (x1, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    1,
                    cv2.LINE_AA,
                )
        else:
            out = inpaint_and_blend(out, combined_mask, inpaint_cfg, bg_plate=bg_plate)

    # --- Stage 2: Multi-Layer Dynamic Add ---
    for idx, layer in enumerate(add_layers, start=1):
        if not layer.enabled:
            continue
        if frame_idx < layer.start_frame or frame_idx > layer.end_frame:
            continue

        span = max(1, layer.end_frame - layer.start_frame)
        t = (frame_idx - layer.start_frame) / span

        cx = int(interpolate(layer.start_x_pct, layer.end_x_pct, t, layer.easing) * fw)
        cy = int(interpolate(layer.start_y_pct, layer.end_y_pct, t, layer.easing) * fh)
        scale = interpolate(layer.start_scale, layer.end_scale, t, layer.easing)
        angle = interpolate(layer.start_angle, layer.end_angle, t, layer.easing)

        transformed = transform_bgra(layer.overlay_bgra, scale=scale, angle_deg=angle)
        out = overlay_bgra(
            out,
            transformed,
            cx,
            cy,
            opacity=layer.opacity,
            edge_softness=layer.edge_softness,
        )

        # Draw interactive placement markers & trajectory arrows in preview mode
        if show_add_guides:
            is_sel = layer.layer_id == selected_add_id
            color = (0, 255, 255) if is_sel else (255, 220, 120)
            sx, sy = int(layer.start_x_pct * fw), int(layer.start_y_pct * fh)
            ex, ey = int(layer.end_x_pct * fw), int(layer.end_y_pct * fh)
            cv2.arrowedLine(out, (sx, sy), (ex, ey), color, 2 if is_sel else 1, tipLength=0.12)
            cv2.circle(out, (cx, cy), 6, color, -1)
            cv2.putText(
                out,
                f"#{idx} {layer.name}",
                (cx + 8, max(18, cy - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2 if is_sel else 1,
                cv2.LINE_AA,
            )

    return out


# ---------------------------------------------------------------------------
# Video I/O + Automatic Audio Preservation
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


def _mux_audio_from_source(silent_video: str, source_video: str, final_output: str) -> str:
    """Copy audio stream from source_video into final_output using bundled FFmpeg."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i", silent_video,
        "-i", source_video,
        "-c:v", "copy",
        "-c:a", "aac",
        "-map", "0:v:0",
        "-map", "1:a:0?",
        "-shortest",
        final_output,
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if res.returncode == 0 and os.path.exists(final_output) and os.path.getsize(final_output) > 0:
        os.remove(silent_video)
        return final_output
    os.replace(silent_video, final_output)
    return final_output


def render_video(
    input_path: str,
    output_path: str,
    frame_fn: Callable[[np.ndarray, int], np.ndarray],
    preserve_audio: bool = True,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> str:
    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    tmp_silent = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
    writer = imageio.get_writer(tmp_silent, fps=fps, codec="libx264", quality=8, macro_block_size=None)

    idx = 0
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            edited_bgr = frame_fn(frame_bgr, idx)
            writer.append_data(cv2.cvtColor(edited_bgr, cv2.COLOR_BGR2RGB))
            idx += 1
            if progress_callback and (idx % 2 == 0 or idx == total_frames):
                progress_callback(min(idx, total_frames), total_frames)
    finally:
        cap.release()
        writer.close()

    if preserve_audio:
        return _mux_audio_from_source(tmp_silent, input_path, output_path)
    os.replace(tmp_silent, output_path)
    return output_path


def generate_multi_star_demo_video(output_path: str, width: int = 640, height: int = 360, fps: int = 30, seconds: int = 4) -> str:
    """Create a test video with 3 stars of different sizes moving/growing across a textured background."""
    total_frames = fps * seconds
    writer = imageio.get_writer(output_path, fps=fps, codec="libx264", quality=8, macro_block_size=None)
    xg = np.linspace(0, 1, width, dtype=np.float32)
    yg = np.linspace(0, 1, height, dtype=np.float32)
    xv, yv = np.meshgrid(xg, yg)

    star_gold = create_shape_bgra("Star", "#FFD700", size=180)
    star_red = create_shape_bgra("Star", "#FF4B4B", size=180)

    for i in range(total_frames):
        t = i / max(1, total_frames - 1)
        r = np.clip(45 + 65 * xv + 20 * math.sin(t * 2 * math.pi), 0, 255).astype(np.uint8)
        g = np.clip(80 + 70 * yv, 0, 255).astype(np.uint8)
        b = np.clip(115 + 55 * (1 - xv), 0, 255).astype(np.uint8)
        frame_bgr = np.stack([b, g, r], axis=-1)

        # Subtle textured grid background to test blending quality
        frame_bgr[:, ::32, :] = np.clip(frame_bgr[:, ::32, :].astype(int) + 15, 0, 255).astype(np.uint8)
        frame_bgr[::32, :, :] = np.clip(frame_bgr[::32, :, :].astype(int) + 15, 0, 255).astype(np.uint8)

        # 3 stars: small static, medium growing, large moving
        s1 = transform_bgra(star_gold, scale=0.22, angle_deg=0)
        s2 = transform_bgra(star_gold, scale=0.18 + 0.55 * t, angle_deg=0)
        s3 = transform_bgra(star_red, scale=0.55 - 0.25 * t, angle_deg=120 * t)
        frame_bgr = overlay_bgra(frame_bgr, s1, int(width * 0.18), int(height * 0.28))
        frame_bgr = overlay_bgra(frame_bgr, s2, int(width * (0.35 + 0.40 * t)), int(height * 0.55))
        frame_bgr = overlay_bgra(frame_bgr, s3, int(width * (0.80 - 0.50 * t)), int(height * 0.72))

        writer.append_data(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

    writer.close()
    return output_path
