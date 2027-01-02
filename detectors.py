from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np


def hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    hex_color = hex_color.lstrip("#")
    return (int(hex_color[4:6], 16), int(hex_color[2:4], 16), int(hex_color[0:2], 16))


def enable_opencl(flag: bool = True) -> bool:
    """Safely enable or disable OpenCV OpenCL (can offload template/filter ops on Intel GPUs)."""
    try:
        if cv2.ocl.haveOpenCL():
            cv2.ocl.setUseOpenCL(bool(flag))
            return cv2.ocl.useOpenCL()
    except Exception:
        pass
    return False


def get_device_report() -> Dict[str, bool]:
    """Detect available compute backends without crashing if optional libraries are missing."""
    report = {"cuda": False, "xpu": False, "opencl": False, "openvino": False}
    try:
        import torch
        report["cuda"] = bool(torch.cuda.is_available())
        report["xpu"] = bool(hasattr(torch, "xpu") and torch.xpu.is_available())
    except Exception:
        pass
    try:
        report["opencl"] = bool(cv2.ocl.haveOpenCL())
    except Exception:
        pass
    try:
        import openvino  # noqa: F401
        report["openvino"] = True
    except Exception:
        pass
    return report


def get_torch_device(pref: str = "auto") -> str:
    """Choose PyTorch device ('cuda', 'xpu', or 'cpu')."""
    if pref and pref != "auto":
        return pref
    rep = get_device_report()
    if rep["cuda"]:
        return "cuda"
    if rep["xpu"]:
        return "xpu"
    return "cpu"


def rotate_bgra(img_bgra: np.ndarray, angle_deg: float) -> np.ndarray:
    if abs(angle_deg % 360) < 0.01:
        return img_bgra
    h, w = img_bgra.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    cos_v, sin_v = abs(mat[0, 0]), abs(mat[0, 1])
    bw = int((h * sin_v) + (w * cos_v))
    bh = int((h * cos_v) + (w * sin_v))
    mat[0, 2] += (bw / 2.0) - cx
    mat[1, 2] += (bh / 2.0) - cy
    return cv2.warpAffine(
        img_bgra,
        mat,
        (bw, bh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )


def _nms_boxes(detections: List[dict], iou_thresh: float = 0.30) -> List[dict]:
    if not detections:
        return []
    detections = sorted(detections, key=lambda d: d["score"], reverse=True)
    kept = []
    for cand in detections:
        x1, y1, x2, y2 = cand["box"]
        area_c = max(1, (x2 - x1) * (y2 - y1))
        overlap = False
        for k in kept:
            kx1, ky1, kx2, ky2 = k["box"]
            ix1, iy1 = max(x1, kx1), max(y1, ky1)
            ix2, iy2 = min(x2, kx2), min(y2, ky2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            area_k = max(1, (kx2 - kx1) * (ky2 - ky1))
            if inter / float(area_c + area_k - inter + 1e-6) > iou_thresh:
                overlap = True
                break
        if not overlap:
            kept.append(cand)
    return kept


# ---------------------------------------------------------------------------
# Rule Configs
# ---------------------------------------------------------------------------

@dataclass
class TemplateRemoveRule:
    rule_id: str
    name: str
    template_bgra: np.ndarray
    start_frame: int
    end_frame: int
    min_scale: float = 0.15
    max_scale: float = 1.50
    scale_steps: int = 16
    rotation_steps: int = 1
    threshold: float = 0.68
    nms_iou: float = 0.30
    search_downscale: float = 0.70
    max_instances: int = 25


@dataclass
class ColorRemoveRule:
    rule_id: str
    name: str
    hex_color: str
    start_frame: int
    end_frame: int
    hue_tol: int = 14
    sat_tol: int = 75
    val_tol: int = 75
    min_area: int = 40
    max_area: int = 500000


@dataclass
class AIRemoveRule:
    rule_id: str
    name: str
    prompts: List[str]
    start_frame: int
    end_frame: int
    confidence: float = 0.25
    use_sam2: bool = False       # Off by default: SAM 2 on CPU/iGPU is usually the slowest step
    imgsz: int = 416             # 320 or 416 is much faster than 640 for medium/large objects
    detect_every_n: int = 1      # 2 or 3 reuses detections between frames during Step 1 scan
    device_pref: str = "auto"    # "auto", "cpu", "xpu", or "cuda"


# ---------------------------------------------------------------------------
# 1. Multi-Instance Template Detector
# ---------------------------------------------------------------------------

def detect_template_mask(frame_bgr: np.ndarray, rule: TemplateRemoveRule) -> Tuple[np.ndarray, List[dict]]:
    fh, fw = frame_bgr.shape[:2]
    mask = np.zeros((fh, fw), dtype=np.uint8)

    ds = max(0.25, min(1.0, rule.search_downscale))
    sframe = (
        cv2.resize(frame_bgr, (int(fw * ds), int(fh * ds)), interpolation=cv2.INTER_AREA)
        if ds < 1.0
        else frame_bgr
    )
    sfh, sfw = sframe.shape[:2]
    angles = (
        [0.0]
        if rule.rotation_steps <= 1
        else list(np.linspace(0.0, 360.0, rule.rotation_steps, endpoint=False))
    )
    scales = np.linspace(rule.min_scale, rule.max_scale, max(2, rule.scale_steps))

    candidates: List[dict] = []
    peak_kernel = np.ones((7, 7), np.uint8)

    for angle in angles:
        rot_bgra = rotate_bgra(rule.template_bgra, angle)
        tmpl_bgr = rot_bgra[:, :, :3]
        tmpl_alpha = rot_bgra[:, :, 3]
        has_alpha = int(np.min(tmpl_alpha)) < 250
        base_mask = (tmpl_alpha > 127).astype(np.uint8) * 255 if has_alpha else None
        th0, tw0 = tmpl_bgr.shape[:2]

        for s in scales:
            tw = int(tw0 * s * ds)
            th = int(th0 * s * ds)
            if tw < 8 or th < 8 or tw >= sfw or th >= sfh:
                continue

            t_res = cv2.resize(tmpl_bgr, (tw, th), interpolation=cv2.INTER_AREA)
            if has_alpha and base_mask is not None:
                m_res = cv2.resize(base_mask, (tw, th), interpolation=cv2.INTER_NEAREST)
                m_3ch = cv2.merge([m_res, m_res, m_res])
                raw = cv2.matchTemplate(sframe, t_res, cv2.TM_SQDIFF_NORMED, mask=m_3ch)
                score_map = 1.0 - np.nan_to_num(raw, nan=1.0, posinf=1.0, neginf=1.0)
            else:
                raw = cv2.matchTemplate(sframe, t_res, cv2.TM_CCOEFF_NORMED)
                score_map = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)

            dilated = cv2.dilate(score_map, peak_kernel)
            ys, xs = np.where((score_map == dilated) & (score_map >= rule.threshold))

            for y, x in zip(ys, xs):
                score = float(score_map[y, x])
                fx1 = max(0, int(x / ds))
                fy1 = max(0, int(y / ds))
                full_w = max(4, int(tw0 * s))
                full_h = max(4, int(th0 * s))
                fx2 = min(fw, fx1 + full_w)
                fy2 = min(fh, fy1 + full_h)
                candidates.append({
                    "box": (fx1, fy1, fx2, fy2),
                    "score": score,
                    "label": f"{rule.name} ({score:.2f})",
                    "base_mask": base_mask,
                    "full_size": (full_w, full_h),
                })

    kept = _nms_boxes(candidates, iou_thresh=rule.nms_iou)[: rule.max_instances]
    for det in kept:
        x1, y1, x2, y2 = det["box"]
        full_w, full_h = det["full_size"]
        if det["base_mask"] is not None:
            m_full = cv2.resize(det["base_mask"], (full_w, full_h), interpolation=cv2.INTER_NEAREST)
            patch = m_full[: (y2 - y1), : (x2 - x1)]
            mask[y1:y2, x1:x2] = cv2.bitwise_or(mask[y1:y2, x1:x2], patch)
        else:
            mask[y1:y2, x1:x2] = 255
    return mask, kept


# ---------------------------------------------------------------------------
# 2. Multi-Instance Color Detector
# ---------------------------------------------------------------------------

def detect_color_mask(frame_bgr: np.ndarray, rule: ColorRemoveRule) -> Tuple[np.ndarray, List[dict]]:
    target_bgr = np.uint8([[list(hex_to_bgr(rule.hex_color))]])
    h, s, v = [int(c) for c in cv2.cvtColor(target_bgr, cv2.COLOR_BGR2HSV)[0][0]]

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    s_lo, s_hi = max(0, s - rule.sat_tol), min(255, s + rule.sat_tol)
    v_lo, v_hi = max(0, v - rule.val_tol), min(255, v + rule.val_tol)
    h_lo, h_hi = h - rule.hue_tol, h + rule.hue_tol

    if h_lo < 0:
        raw = cv2.bitwise_or(
            cv2.inRange(hsv, (0, s_lo, v_lo), (h_hi, s_hi, v_hi)),
            cv2.inRange(hsv, (180 + h_lo, s_lo, v_lo), (179, s_hi, v_hi)),
        )
    elif h_hi > 179:
        raw = cv2.bitwise_or(
            cv2.inRange(hsv, (h_lo, s_lo, v_lo), (179, s_hi, v_hi)),
            cv2.inRange(hsv, (0, s_lo, v_lo), (h_hi - 180, s_hi, v_hi)),
        )
    else:
        raw = cv2.inRange(hsv, (h_lo, s_lo, v_lo), (h_hi, s_hi, v_hi))

    contours, _ = cv2.findContours(raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(raw)
    detections = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if rule.min_area <= area <= rule.max_area:
            cv2.drawContours(mask, [cnt], -1, 255, -1)
            x, y, w, h_box = cv2.boundingRect(cnt)
            detections.append({"box": (x, y, x + w, y + h_box), "score": 1.0, "label": rule.name})
    return mask, detections


# ---------------------------------------------------------------------------
# 3. AI Object Detector (YOLO-World + Optional SAM 2)
# ---------------------------------------------------------------------------

_AI_MODEL_CACHE = {}


def is_ultralytics_available() -> bool:
    try:
        import ultralytics  # noqa: F401
        return True
    except ImportError:
        return False


def _get_yolo_world():
    if "yolo_world" not in _AI_MODEL_CACHE:
        from ultralytics import YOLOWorld
        _AI_MODEL_CACHE["yolo_world"] = YOLOWorld("yolov8s-worldv2.pt")
    return _AI_MODEL_CACHE["yolo_world"]


def _get_sam2():
    if "sam2" not in _AI_MODEL_CACHE:
        from ultralytics import SAM
        _AI_MODEL_CACHE["sam2"] = SAM("sam2.1_t.pt")
    return _AI_MODEL_CACHE["sam2"]


def detect_ai_mask(frame_bgr: np.ndarray, rule: AIRemoveRule) -> Tuple[np.ndarray, List[dict]]:
    fh, fw = frame_bgr.shape[:2]
    mask = np.zeros((fh, fw), dtype=np.uint8)
    prompts = [p.strip() for p in rule.prompts if p.strip()]
    if not prompts or not is_ultralytics_available():
        return mask, []

    dev = get_torch_device(getattr(rule, "device_pref", "auto"))
    imgsz = int(getattr(rule, "imgsz", 416))

    detector = _get_yolo_world()
    detector.set_classes(prompts)
    try:
        res = detector.predict(frame_bgr, conf=rule.confidence, imgsz=imgsz, device=dev, verbose=False)[0]
    except Exception:
        # Safe fallback to CPU if an Intel XPU op or driver call fails
        dev = "cpu"
        res = detector.predict(frame_bgr, conf=rule.confidence, imgsz=imgsz, device="cpu", verbose=False)[0]

    if res.boxes is None or len(res.boxes) == 0:
        return mask, []

    boxes_xyxy = res.boxes.xyxy.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()
    clss = res.boxes.cls.cpu().numpy().astype(int)

    detections = []
    prompt_boxes = []
    for box, conf, cls_id in zip(boxes_xyxy, confs, clss):
        x1, y1, x2, y2 = [int(v) for v in box]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(fw, x2), min(fh, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        cls_name = prompts[cls_id] if cls_id < len(prompts) else "object"
        detections.append({"box": (x1, y1, x2, y2), "score": float(conf), "label": f"{cls_name} ({conf:.2f})"})
        prompt_boxes.append([x1, y1, x2, y2])

    if not prompt_boxes:
        return mask, []

    if rule.use_sam2:
        try:
            sam = _get_sam2()
            sam_res = sam.predict(frame_bgr, bboxes=prompt_boxes, device=dev, verbose=False)[0]
            if sam_res.masks is not None:
                for m_tensor in sam_res.masks.data:
                    m_np = (m_tensor.cpu().numpy() > 0.5).astype(np.uint8) * 255
                    if m_np.shape[:2] != (fh, fw):
                        m_np = cv2.resize(m_np, (fw, fh), interpolation=cv2.INTER_NEAREST)
                    mask = cv2.bitwise_or(mask, m_np)
                return mask, detections
        except Exception:
            pass

    for x1, y1, x2, y2 in prompt_boxes:
        mask[y1:y2, x1:x2] = 255
    return mask, detections
