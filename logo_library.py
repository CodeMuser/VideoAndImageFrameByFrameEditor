import json
import os
import uuid
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from mask_store import get_job_paths, load_corrections, save_corrections


def get_logo_paths(video_key: str) -> Dict[str, str]:
    job_dir = get_job_paths(video_key)["job_dir"]
    samples_dir = os.path.join(job_dir, "manual_samples")
    os.makedirs(samples_dir, exist_ok=True)
    return {
        "samples_dir": samples_dir,
        "samples_json": os.path.join(samples_dir, "samples.json"),
        "table_json": os.path.join(samples_dir, "removal_table.json"),
        "legacy_stats_json": os.path.join(samples_dir, "manual_scan_stats.json"),
    }


def load_manual_samples(video_key: str) -> List[dict]:
    p = get_logo_paths(video_key)["samples_json"]
    if not os.path.exists(p):
        return []
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def save_manual_samples(video_key: str, samples: List[dict]) -> None:
    p = get_logo_paths(video_key)["samples_json"]
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2)
    os.replace(tmp, p)


# ---------------------------------------------------------------------------
# Compact Removal Table (Built During Step 2 Scan, Read in Step 3 Generate)
# ---------------------------------------------------------------------------

def load_removal_table(video_key: str) -> dict:
    p = get_logo_paths(video_key)["table_json"]
    if not os.path.exists(p):
        return {"scan_mode": "nearby_9x", "total_frames": 0, "summary": {}, "frames": {}}
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        data.setdefault("scan_mode", "nearby_9x")
        data.setdefault("total_frames", 0)
        data.setdefault("summary", {})
        data.setdefault("frames", {})
        return data
    except (json.JSONDecodeError, OSError):
        return {"scan_mode": "nearby_9x", "total_frames": 0, "summary": {}, "frames": {}}


def save_removal_table(video_key: str, table: dict) -> None:
    p = get_logo_paths(video_key)["table_json"]
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(table, f)
    os.replace(tmp, p)


def clear_removal_table(video_key: str) -> None:
    lp = get_logo_paths(video_key)
    for k in ("table_json", "legacy_stats_json"):
        if os.path.exists(lp[k]):
            try:
                os.remove(lp[k])
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Logo Foreground Silhouette & Size Detection
# ---------------------------------------------------------------------------

def _extract_logo_silhouette(
    crop_bgr: np.ndarray,
    mask_mode: str = "auto_silhouette",
    edge_diff: int = 22,
) -> Tuple[np.ndarray, int, int, bool]:
    ch, cw = crop_bgr.shape[:2]
    full_box = np.full((ch, cw), 255, dtype=np.uint8)

    if mask_mode != "auto_silhouette" or ch < 8 or cw < 8:
        return full_box, cw, ch, False

    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    b = 2 if min(ch, cw) >= 12 else 1
    border_pixels = np.concatenate(
        [
            lab[:b, :, :].reshape(-1, 3),
            lab[-b:, :, :].reshape(-1, 3),
            lab[:, :b, :].reshape(-1, 3),
            lab[:, -b:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_median = np.median(border_pixels, axis=0)
    dist = np.linalg.norm(lab - bg_median, axis=2)

    fg_mask = (dist >= float(max(6, edge_diff))).astype(np.uint8) * 255
    if min(ch, cw) >= 16:
        k3 = np.ones((3, 3), np.uint8)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, k3)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, k3)

    coverage = float(np.count_nonzero(fg_mask)) / float(max(1, ch * cw))
    if coverage < 0.08 or coverage > 0.94:
        return full_box, cw, ch, True

    nz = cv2.findNonZero(fg_mask)
    if nz is None:
        return full_box, cw, ch, True
    _, _, tw, th = cv2.boundingRect(nz)
    return fg_mask, int(tw), int(th), False


def add_manual_sample(
    video_key: str,
    frame_bgr: np.ndarray,
    source_frame: int,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    name: str = "",
    mask_mode: str = "auto_silhouette",
    edge_diff: int = 22,
    remove_mode: str = "match_box",
    threshold: float = 0.70,
) -> Optional[dict]:
    fh, fw = frame_bgr.shape[:2]
    lx1, lx2 = max(0, min(int(x1), int(x2))), min(fw, max(int(x1), int(x2)))
    ly1, ly2 = max(0, min(int(y1), int(y2))), min(fh, max(int(y1), int(y2)))
    w, h = lx2 - lx1, ly2 - ly1
    if w < 6 or h < 6:
        return None

    crop_bgr = frame_bgr[ly1:ly2, lx1:lx2].copy()
    fg_mask, tw, th, fallback = _extract_logo_silhouette(crop_bgr, mask_mode=mask_mode, edge_diff=edge_diff)

    lp = get_logo_paths(video_key)
    samples = load_manual_samples(video_key)
    sid = str(uuid.uuid4())[:8]
    label = name.strip() or f"Logo {len(samples) + 1}"

    crop_file = f"{sid}_crop.png"
    mask_file = f"{sid}_mask.png"
    cv2.imwrite(os.path.join(lp["samples_dir"], crop_file), crop_bgr)
    cv2.imwrite(os.path.join(lp["samples_dir"], mask_file), fg_mask)

    entry = {
        "id": sid,
        "name": label,
        "source_frame": int(source_frame),
        "box": [lx1, ly1, lx2, ly2],
        "width": int(w),
        "height": int(h),
        "tight_width": int(tw),
        "tight_height": int(th),
        "crop_file": crop_file,
        "mask_file": mask_file,
        "mask_mode": mask_mode,
        "effective_mode": "box" if fallback else mask_mode,
        "edge_diff": int(edge_diff),
        "remove_mode": remove_mode,  # "match_box" or "always_box"
        "enabled": True,
        "threshold": float(threshold),
    }
    samples.append(entry)
    save_manual_samples(video_key, samples)
    return entry


def update_manual_sample(video_key: str, sample_id: str, **updates) -> Optional[dict]:
    lp = get_logo_paths(video_key)
    samples = load_manual_samples(video_key)
    target = next((s for s in samples if s["id"] == sample_id), None)
    if target is None:
        return None

    need_remask = any(k in updates for k in ("mask_mode", "edge_diff"))
    target.update(updates)

    if need_remask:
        crop_path = os.path.join(lp["samples_dir"], target["crop_file"])
        if os.path.exists(crop_path):
            crop_bgr = cv2.imread(crop_path)
            if crop_bgr is not None:
                fg_mask, tw, th, fallback = _extract_logo_silhouette(
                    crop_bgr,
                    mask_mode=target["mask_mode"],
                    edge_diff=int(target.get("edge_diff", 22)),
                )
                cv2.imwrite(os.path.join(lp["samples_dir"], target["mask_file"]), fg_mask)
                target["tight_width"] = int(tw)
                target["tight_height"] = int(th)
                target["effective_mode"] = "box" if fallback else target["mask_mode"]

    save_manual_samples(video_key, samples)
    return target


def delete_manual_sample(video_key: str, sample_id: str) -> None:
    lp = get_logo_paths(video_key)
    samples = load_manual_samples(video_key)
    kept = []
    for s in samples:
        if s["id"] == sample_id:
            for fn in (s.get("crop_file"), s.get("mask_file")):
                if fn:
                    fp = os.path.join(lp["samples_dir"], fn)
                    if os.path.exists(fp):
                        try:
                            os.remove(fp)
                        except OSError:
                            pass
        else:
            kept.append(s)
    save_manual_samples(video_key, kept)


def build_sample_thumbnails(video_key: str, sample: dict) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    lp = get_logo_paths(video_key)
    crop_p = os.path.join(lp["samples_dir"], sample["crop_file"])
    mask_p = os.path.join(lp["samples_dir"], sample["mask_file"])
    if not os.path.exists(crop_p):
        return None, None
    crop_bgr = cv2.imread(crop_p)
    if crop_bgr is None:
        return None, None
    mask_u8 = cv2.imread(mask_p, cv2.IMREAD_GRAYSCALE) if os.path.exists(mask_p) else None
    if mask_u8 is None or mask_u8.shape[:2] != crop_bgr.shape[:2]:
        mask_u8 = np.full(crop_bgr.shape[:2], 255, dtype=np.uint8)

    vis = (crop_bgr.astype(np.float32) * 0.45).astype(np.uint8)
    red_tint = crop_bgr.copy()
    fg = mask_u8 > 127
    red_tint[fg] = np.clip(
        crop_bgr[fg].astype(np.float32) * 0.45 + np.array([0, 0, 140], dtype=np.float32), 0, 255
    ).astype(np.uint8)
    vis[fg] = red_tint[fg]
    return cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB), cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------
# Preloading + 1x Fixed Box & 9x Area (3x3) Nearby Search
# ---------------------------------------------------------------------------

def preload_sample_assets(video_key: str, samples: List[dict]) -> Dict[str, dict]:
    """Load cropped logo templates and tiny local masks into RAM once."""
    lp = get_logo_paths(video_key)
    assets: Dict[str, dict] = {}
    for s in samples:
        if not s.get("enabled", True):
            continue
        crop_p = os.path.join(lp["samples_dir"], s["crop_file"])
        mask_p = os.path.join(lp["samples_dir"], s["mask_file"])
        if not os.path.exists(crop_p):
            continue
        crop_bgr = cv2.imread(crop_p)
        if crop_bgr is None:
            continue
        mask_u8 = cv2.imread(mask_p, cv2.IMREAD_GRAYSCALE) if os.path.exists(mask_p) else None
        if mask_u8 is None or mask_u8.shape[:2] != crop_bgr.shape[:2]:
            mask_u8 = np.full(crop_bgr.shape[:2], 255, dtype=np.uint8)

        use_mask = (
            s.get("effective_mode", s.get("mask_mode", "box")) == "auto_silhouette"
            and int(np.min(mask_u8)) < 250
            and int(np.count_nonzero(mask_u8 > 127)) >= 12
        )
        bin_mask = ((mask_u8 > 127).astype(np.uint8)) * 255 if use_mask else np.full(crop_bgr.shape[:2], 255, dtype=np.uint8)

        assets[s["id"]] = {
            "sample": s,
            "crop_bgr": crop_bgr,
            "mask_u8": bin_mask,
            "mask_3ch": cv2.merge([bin_mask, bin_mask, bin_mask]),
            "use_mask": use_mask,
            "crop_std": float(np.std(crop_bgr)),
        }
    return assets


def _compute_patch_similarity(
    ref_bgr: np.ndarray,
    cur_bgr: np.ndarray,
    mask_u8: np.ndarray,
    use_mask: bool,
) -> float:
    if use_mask and int(np.count_nonzero(mask_u8 > 127)) >= 8:
        m_bool = mask_u8 > 127
        ref_px = ref_bgr[m_bool].astype(np.float32)
        cur_px = cur_bgr[m_bool].astype(np.float32)
    else:
        ref_px = ref_bgr.reshape(-1, 3).astype(np.float32)
        cur_px = cur_bgr.reshape(-1, 3).astype(np.float32)

    mad = float(np.mean(np.abs(ref_px - cur_px)))
    color_sim = max(0.0, 1.0 - mad / 120.0)

    if float(np.std(ref_px)) < 4.0:
        return color_sim

    r0 = ref_px - float(np.mean(ref_px))
    c0 = cur_px - float(np.mean(cur_px))
    denom = float(np.sqrt(np.sum(r0 * r0) * np.sum(c0 * c0)))
    if denom <= 1e-3:
        return 0.40 * color_sim

    corr_sim = max(0.0, float(np.sum(r0 * c0) / denom))
    return float(max(0.0, min(1.0, 0.60 * corr_sim + 0.40 * color_sim)))


def get_nearby_9x_window(box: List[int], frame_w: int, frame_h: int) -> List[int]:
    """Expand [x1, y1, x2, y2] to a 3W x 3H window (up to 9x area) clamped to frame bounds."""
    x1, y1, x2, y2 = [int(v) for v in box]
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    return [
        max(0, x1 - bw),
        max(0, y1 - bh),
        min(frame_w, x2 + bw),
        min(frame_h, y2 + bh),
    ]


def check_manual_sample_fixed_box(frame_bgr: np.ndarray, asset: dict) -> dict:
    """Check ONLY the exact selected box [x1, y1, x2, y2] (1x area)."""
    s = asset["sample"]
    fh, fw = frame_bgr.shape[:2]
    x1 = max(0, min(fw - 1, int(s["box"][0])))
    y1 = max(0, min(fh - 1, int(s["box"][1])))
    x2 = max(x1 + 1, min(fw, int(s["box"][2])))
    y2 = max(y1 + 1, min(fh, int(s["box"][3])))
    bw, bh = x2 - x1, y2 - y1

    ref_bgr = asset["crop_bgr"]
    mask_u8 = asset["mask_u8"]
    if ref_bgr.shape[:2] != (bh, bw):
        ref_bgr = cv2.resize(ref_bgr, (bw, bh), interpolation=cv2.INTER_AREA)
        mask_u8 = cv2.resize(mask_u8, (bw, bh), interpolation=cv2.INTER_NEAREST)

    patch_bgr = frame_bgr[y1:y2, x1:x2]
    score = _compute_patch_similarity(ref_bgr, patch_bgr, mask_u8, bool(asset["use_mask"]))
    remove_mode = s.get("remove_mode", "match_box")
    matched = True if remove_mode == "always_box" else (score >= float(s.get("threshold", 0.70)))

    return {
        "sample_id": s["id"],
        "name": s["name"],
        "box": [x1, y1, x2, y2],
        "score": round(score, 3),
        "matched": bool(matched),
        "remove_mode": remove_mode,
    }


def check_manual_sample_nearby_9x(frame_bgr: np.ndarray, asset: dict) -> dict:
    """
    Search ONLY inside the local 3W x 3H window (up to 9x area) around the selected box.
    Returns at most ONE best-matched box inside that neighborhood.
    """
    s = asset["sample"]
    fh, fw = frame_bgr.shape[:2]
    x1 = max(0, min(fw - 1, int(s["box"][0])))
    y1 = max(0, min(fh - 1, int(s["box"][1])))
    x2 = max(x1 + 1, min(fw, int(s["box"][2])))
    y2 = max(y1 + 1, min(fh, int(s["box"][3])))
    bw, bh = x2 - x1, y2 - y1

    sx1, sy1, sx2, sy2 = get_nearby_9x_window([x1, y1, x2, y2], fw, fh)
    roi = frame_bgr[sy1:sy2, sx1:sx2]
    ref_bgr = asset["crop_bgr"]
    mask_u8 = asset["mask_u8"]
    mask_3ch = asset["mask_3ch"]
    use_mask = bool(asset["use_mask"])

    if ref_bgr.shape[:2] != (bh, bw):
        ref_bgr = cv2.resize(ref_bgr, (bw, bh), interpolation=cv2.INTER_AREA)
        mask_u8 = cv2.resize(mask_u8, (bw, bh), interpolation=cv2.INTER_NEAREST)
        mask_3ch = cv2.merge([mask_u8, mask_u8, mask_u8])

    if roi.shape[0] < bh or roi.shape[1] < bw:
        return check_manual_sample_fixed_box(frame_bgr, asset)

    try:
        if use_mask:
            raw = cv2.matchTemplate(roi, ref_bgr, cv2.TM_SQDIFF_NORMED, mask=mask_3ch)
            raw = np.nan_to_num(raw, nan=1.0, posinf=1.0, neginf=1.0)
            _, _, best_loc, _ = cv2.minMaxLoc(raw)
        elif asset["crop_std"] >= 2.0:
            raw = cv2.matchTemplate(roi, ref_bgr, cv2.TM_CCOEFF_NORMED)
            raw = np.nan_to_num(raw, nan=-1.0, posinf=-1.0, neginf=-1.0)
            _, _, _, best_loc = cv2.minMaxLoc(raw)
        else:
            raw = cv2.matchTemplate(roi, ref_bgr, cv2.TM_SQDIFF_NORMED)
            raw = np.nan_to_num(raw, nan=1.0, posinf=1.0, neginf=1.0)
            _, _, best_loc, _ = cv2.minMaxLoc(raw)
        mx1 = sx1 + int(best_loc[0])
        my1 = sy1 + int(best_loc[1])
    except cv2.error:
        mx1, my1 = x1, y1

    mx2, my2 = min(fw, mx1 + bw), min(fh, my1 + bh)
    patch_bgr = frame_bgr[my1:my2, mx1:mx2]
    if patch_bgr.shape[:2] != (bh, bw):
        mx1, my1, mx2, my2 = x1, y1, x2, y2
        patch_bgr = frame_bgr[my1:my2, mx1:mx2]

    score = _compute_patch_similarity(ref_bgr, patch_bgr, mask_u8, use_mask)
    remove_mode = s.get("remove_mode", "match_box")
    matched = True if remove_mode == "always_box" else (score >= float(s.get("threshold", 0.70)))

    return {
        "sample_id": s["id"],
        "name": s["name"],
        "box": [int(mx1), int(my1), int(mx2), int(my2)],
        "score": round(score, 3),
        "matched": bool(matched),
        "remove_mode": remove_mode,
    }


# ---------------------------------------------------------------------------
# Table Lookup, Per-Frame Overrides & Fast Preview Drawing
# ---------------------------------------------------------------------------

def get_frame_logo_items(
    video_key: str,
    frame_idx: int,
    samples: List[dict],
    removal_table: dict,
    corrections: Optional[dict] = None,
) -> List[dict]:
    """Return exactly ONE row per enabled manual logo for frame_idx."""
    corr = corrections if corrections is not None else load_corrections(get_job_paths(video_key)["corrections"])
    ovr_map = corr.get("frame_logo_overrides", {}).get(str(frame_idx), {})
    scanned_list = removal_table.get("frames", {}).get(str(frame_idx), [])
    scanned_by_id = {e["sample_id"]: e for e in scanned_list}

    items: List[dict] = []
    num = 1
    for s in samples:
        if not s.get("enabled", True):
            continue
        sid = s["id"]
        sc = scanned_by_id.get(sid)
        box = [int(v) for v in (sc["box"] if sc is not None else s["box"])]
        matched = bool(sc["matched"]) if sc is not None else False
        score = float(sc["score"]) if sc is not None else None
        overridden = sid in ovr_map
        selected = bool(ovr_map[sid]) if overridden else matched

        items.append({
            "num": num,
            "sample_id": sid,
            "name": s["name"],
            "box": box,
            "orig_box": [int(v) for v in s["box"]],
            "remove_mode": s.get("remove_mode", "match_box"),
            "score": score,
            "matched": matched,
            "overridden": overridden,
            "selected": selected,
            "scanned": sc is not None,
        })
        num += 1
    return items


def get_active_boxes_for_frame(
    video_key: str,
    frame_idx: int,
    samples: List[dict],
    removal_table: dict,
    assets: Dict[str, dict],
    corrections: Optional[dict] = None,
) -> List[Tuple[int, int, int, int, Optional[np.ndarray]]]:
    """Fast O(N_logos) lookup returning [(x1, y1, x2, y2, local_mask_u8), ...] to inpaint on frame_idx."""
    items = get_frame_logo_items(video_key, frame_idx, samples, removal_table, corrections=corrections)
    result = []
    for it in items:
        if not it["selected"]:
            continue
        asset = assets.get(it["sample_id"])
        local_mask = asset["mask_u8"] if (asset and asset["use_mask"]) else None
        x1, y1, x2, y2 = it["box"]
        result.append((x1, y1, x2, y2, local_mask))
    return result


def set_frame_logo_override(video_key: str, frame_idx: int, sample_id: str, selected: bool) -> None:
    paths = get_job_paths(video_key)
    corr = load_corrections(paths["corrections"])
    corr.setdefault("frame_logo_overrides", {}).setdefault(str(frame_idx), {})[sample_id] = bool(selected)
    save_corrections(paths["corrections"], corr)


def set_all_frame_logo_overrides(video_key: str, frame_idx: int, sample_ids: List[str], selected: bool) -> None:
    paths = get_job_paths(video_key)
    corr = load_corrections(paths["corrections"])
    d = corr.setdefault("frame_logo_overrides", {}).setdefault(str(frame_idx), {})
    for sid in sample_ids:
        d[sid] = bool(selected)
    save_corrections(paths["corrections"], corr)


def clear_frame_logo_overrides(video_key: str, frame_idx: int) -> None:
    paths = get_job_paths(video_key)
    corr = load_corrections(paths["corrections"])
    corr.get("frame_logo_overrides", {}).pop(str(frame_idx), None)
    save_corrections(paths["corrections"], corr)


def toggle_table_logo_at_click(
    video_key: str,
    frame_idx: int,
    px: int,
    py: int,
    samples: List[dict],
    removal_table: dict,
) -> Optional[dict]:
    items = get_frame_logo_items(video_key, frame_idx, samples, removal_table)
    hits = [it for it in items if it["box"][0] <= px <= it["box"][2] and it["box"][1] <= py <= it["box"][3]]
    if not hits:
        return None
    target = min(hits, key=lambda it: max(1, (it["box"][2] - it["box"][0]) * (it["box"][3] - it["box"][1])))
    set_frame_logo_override(video_key, frame_idx, target["sample_id"], not target["selected"])
    return target


def draw_table_logo_overlay(
    frame_bgr: np.ndarray,
    logo_items: List[dict],
    assets: Dict[str, dict],
    pending_corner: Optional[dict] = None,
    frame_idx: int = 0,
    show_boxes: bool = True,
    show_search_zone: bool = False,
) -> np.ndarray:
    """Instant preview directly from removal_table.json (zero PNG mask disk reads)."""
    vis = frame_bgr.copy()
    fh, fw = vis.shape[:2]

    # Tint active logo regions red
    for it in logo_items:
        if not it["selected"]:
            continue
        x1, y1, x2, y2 = [int(v) for v in it["box"]]
        x1, y1 = max(0, min(fw - 1, x1)), max(0, min(fh - 1, y1))
        x2, y2 = max(x1 + 1, min(fw, x2)), max(y1 + 1, min(fh, y2))
        bw, bh = x2 - x1, y2 - y1
        roi = vis[y1:y2, x1:x2]
        asset = assets.get(it["sample_id"])
        if asset and asset["use_mask"]:
            m = asset["mask_u8"]
            if m.shape[:2] != (bh, bw):
                m = cv2.resize(m, (bw, bh), interpolation=cv2.INTER_NEAREST)
            fg = m > 127
            tinted = roi.copy()
            tinted[fg] = np.clip(
                roi[fg].astype(np.float32) * 0.55 + np.array([0, 0, 115], dtype=np.float32), 0, 255
            ).astype(np.uint8)
            vis[y1:y2, x1:x2] = tinted
        else:
            red = np.full_like(roi, (0, 0, 255))
            vis[y1:y2, x1:x2] = cv2.addWeighted(roi, 0.58, red, 0.42, 0)

    if show_boxes:
        for it in logo_items:
            if show_search_zone:
                sx1, sy1, sx2, sy2 = get_nearby_9x_window(it["orig_box"], fw, fh)
                cv2.rectangle(vis, (sx1, sy1), (sx2, sy2), (200, 180, 60), 1)

            x1, y1, x2, y2 = [int(v) for v in it["box"]]
            pct_txt = f" {int(round(it['score'] * 100))}%" if it.get("score") is not None else ""
            if it["selected"]:
                color = (0, 235, 90)
                lbl = f"#{it['num']} {it['name']}{pct_txt}"
            else:
                color = (185, 185, 185)
                lbl = f"#{it['num']} OFF{pct_txt}"
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            ty = max(th + 6, y1 - 4)
            cv2.rectangle(vis, (x1, ty - th - 5), (x1 + tw + 8, ty + 2), (20, 20, 20), -1)
            cv2.putText(vis, lbl, (x1 + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)

    if pending_corner and int(pending_corner.get("frame", -1)) == int(frame_idx):
        px, py = int(pending_corner["x"]), int(pending_corner["y"])
        cv2.line(vis, (px - 18, py), (px + 18, py), (0, 255, 255), 2)
        cv2.line(vis, (px, py - 18), (px, py + 18), (0, 255, 255), 2)
        cv2.circle(vis, (px, py), 4, (0, 255, 255), -1)
        cv2.putText(vis, "Corner 1", (px + 8, max(18, py - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2, cv2.LINE_AA)

    return vis


def draw_pending_and_sample_guides(
    frame_bgr: np.ndarray,
    frame_idx: int,
    samples: List[dict],
    pending_corner: Optional[dict] = None,
    show_search_zone: bool = False,
) -> np.ndarray:
    vis = frame_bgr.copy()
    fh, fw = vis.shape[:2]
    for idx_s, s in enumerate(samples, start=1):
        if int(s.get("source_frame", -1)) == int(frame_idx):
            x1, y1, x2, y2 = [int(v) for v in s["box"]]
            if show_search_zone:
                sx1, sy1, sx2, sy2 = get_nearby_9x_window([x1, y1, x2, y2], fw, fh)
                cv2.rectangle(vis, (sx1, sy1), (sx2, sy2), (200, 180, 60), 1)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(vis, f"#{idx_s} {s['name']}", (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)

    if pending_corner and int(pending_corner.get("frame", -1)) == int(frame_idx):
        px, py = int(pending_corner["x"]), int(pending_corner["y"])
        cv2.line(vis, (px - 18, py), (px + 18, py), (0, 255, 255), 2)
        cv2.line(vis, (px, py - 18), (px, py + 18), (0, 255, 255), 2)
        cv2.circle(vis, (px, py), 4, (0, 255, 255), -1)
        cv2.putText(vis, "Corner 1", (px + 8, max(18, py - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2, cv2.LINE_AA)
    return vis
