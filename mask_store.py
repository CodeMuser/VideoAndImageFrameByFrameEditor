import hashlib
import json
import os
import shutil
import time
import uuid
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

CACHE_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_job_cache")


def make_video_key(video_name: str, video_path: str) -> str:
    try:
        size = os.path.getsize(video_path)
    except OSError:
        size = 0
    digest = hashlib.md5(f"{video_name}_{size}".encode("utf-8")).hexdigest()[:12]
    safe = "".join(c if c.isalnum() else "_" for c in os.path.splitext(video_name)[0])[:24]
    return f"{safe}_{digest}"


def get_job_paths(video_key: str) -> Dict[str, str]:
    job_dir = os.path.join(CACHE_ROOT, video_key)
    paths = {
        "job_dir": job_dir,
        "masks_base": os.path.join(job_dir, "masks_base"),
        "masks": os.path.join(job_dir, "masks"),
        "manual_masks": os.path.join(job_dir, "manual_masks"),
        "edited_frames": os.path.join(job_dir, "edited_frames"),
        "corrections": os.path.join(job_dir, "corrections.json"),
        "meta": os.path.join(job_dir, "job_meta.json"),
        "bg_plate": os.path.join(job_dir, "bg_plate.png"),
        "status": os.path.join(job_dir, "status.json"),
        "log": os.path.join(job_dir, "worker.log"),
        "stop_flag": os.path.join(job_dir, "stop.flag"),
        "config_pkl": os.path.join(job_dir, "job_cfg.pkl"),
        "output_mp4": os.path.join(job_dir, "edited_output.mp4"),
    }
    for k in ("job_dir", "masks_base", "masks", "manual_masks", "edited_frames"):
        os.makedirs(paths[k], exist_ok=True)
    return paths


def clear_folder_files(folder: str, exts: Optional[Tuple[str, ...]] = None) -> int:
    """Safely remove files in folder (optionally filtered by lowercase extensions)."""
    if not os.path.isdir(folder):
        return 0
    removed = 0
    for fn in os.listdir(folder):
        if exts and not fn.lower().endswith(exts):
            continue
        fp = os.path.join(folder, fn)
        if os.path.isfile(fp):
            try:
                os.remove(fp)
                removed += 1
            except OSError:
                pass
    return removed


def load_job_meta(video_key: str) -> dict:
    p = get_job_paths(video_key)["meta"]
    if not os.path.exists(p):
        return {"active_source": "none", "updated_at": 0.0}
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        data.setdefault("active_source", "none")
        data.setdefault("updated_at", 0.0)
        return data
    except (json.JSONDecodeError, OSError):
        return {"active_source": "none", "updated_at": 0.0}


def save_job_meta(video_key: str, meta: dict) -> None:
    p = get_job_paths(video_key)["meta"]
    meta = dict(meta)
    meta["updated_at"] = time.time()
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    os.replace(tmp, p)


def reset_all_frames(
    video_key: str,
    keep_picked_logos: bool = True,
    clear_rendered: bool = True,
    clear_status: bool = False,
) -> dict:
    """
    Reset ALL per-frame auto-selections, masks, click corrections, and scan stats for this video.
    Set keep_picked_logos=False to also remove your manually boxed logos.
    Set clear_status=False when called from inside an active worker process.
    """
    paths = get_job_paths(video_key)
    del_base = clear_folder_files(paths["masks_base"], (".png",))
    del_masks = clear_folder_files(paths["masks"], (".png",))
    clear_folder_files(paths["manual_masks"], (".png",))

    save_corrections(
        paths["corrections"],
        {
            "frame_points": {},
            "global_excludes": [],
            "disabled_auto": {},
            "enabled_auto_overrides": {},
        },
    )

    samples_dir = os.path.join(paths["job_dir"], "manual_samples")
    stats_file = os.path.join(samples_dir, "manual_scan_stats.json")
    if os.path.exists(stats_file):
        try:
            os.remove(stats_file)
        except OSError:
            pass

    del_rendered = clear_folder_files(paths["edited_frames"], (".jpg", ".png")) if clear_rendered else 0

    if not keep_picked_logos:
        clear_folder_files(samples_dir)
        if os.path.exists(paths["bg_plate"]):
            try:
                os.remove(paths["bg_plate"])
            except OSError:
                pass

    if clear_status:
        for k in ("status", "stop_flag"):
            if os.path.exists(paths[k]):
                try:
                    os.remove(paths[k])
                except OSError:
                    pass

    save_job_meta(video_key, {"active_source": "none"})
    return {"deleted_masks": max(del_base, del_masks), "deleted_rendered": del_rendered}


def clear_job_cache(video_key: str, keep_corrections: bool = False) -> None:
    paths = get_job_paths(video_key)
    saved_corr = load_corrections(paths["corrections"]) if keep_corrections else None
    if os.path.isdir(paths["job_dir"]):
        shutil.rmtree(paths["job_dir"], ignore_errors=True)
    paths = get_job_paths(video_key)
    if saved_corr is not None:
        save_corrections(paths["corrections"], saved_corr)


# ---------------------------------------------------------------------------
# Mask PNG Read / Write Helpers
# ---------------------------------------------------------------------------

def mask_filename(frame_idx: int) -> str:
    return f"frame_{frame_idx:06d}.png"


def frame_jpg_filename(frame_idx: int) -> str:
    return f"frame_{frame_idx:06d}.jpg"


def save_mask(folder: str, frame_idx: int, mask_u8: np.ndarray) -> str:
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, mask_filename(frame_idx))
    binary = ((mask_u8 > 127).astype(np.uint8)) * 255
    cv2.imwrite(path, binary)
    return path


def load_mask(folder: str, frame_idx: int) -> Optional[np.ndarray]:
    path = os.path.join(folder, mask_filename(frame_idx))
    if not os.path.exists(path):
        return None
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return ((img > 127).astype(np.uint8)) * 255


def _manual_mask_path(video_key: str, point_id: str) -> str:
    return os.path.join(get_job_paths(video_key)["manual_masks"], f"{point_id}.png")


def count_cached_files(folder: str, ext: str = ".png") -> int:
    if not os.path.isdir(folder):
        return 0
    return sum(1 for f in os.listdir(folder) if f.lower().endswith(ext))


# ---------------------------------------------------------------------------
# Corrections JSON Store
# ---------------------------------------------------------------------------

def load_corrections(path: str) -> dict:
    if not os.path.exists(path):
        return {
            "frame_points": {},
            "global_excludes": [],
            "disabled_auto": {},
            "enabled_auto_overrides": {},
        }
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        data.setdefault("frame_points", {})
        data.setdefault("global_excludes", [])
        data.setdefault("disabled_auto", {})
        data.setdefault("enabled_auto_overrides", {})
        return data
    except (json.JSONDecodeError, OSError):
        return {
            "frame_points": {},
            "global_excludes": [],
            "disabled_auto": {},
            "enabled_auto_overrides": {},
        }


def save_corrections(path: str, data: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def add_frame_point(
    corr_path: str,
    frame_idx: int,
    x: int,
    y: int,
    mode: str,
    scope: str,
    radius: int = 22,
    color_tol: int = 26,
) -> dict:
    data = load_corrections(corr_path)
    key = str(frame_idx)
    entry = {
        "id": str(uuid.uuid4())[:8],
        "frame": int(frame_idx),
        "x": int(x),
        "y": int(y),
        "mode": mode,
        "scope": scope,
        "radius": int(radius),
        "color_tol": int(color_tol),
        "enabled": True,
    }
    data["frame_points"].setdefault(key, []).append(entry)
    save_corrections(corr_path, data)
    return entry


def undo_frame_point(corr_path: str, frame_idx: int) -> bool:
    data = load_corrections(corr_path)
    key = str(frame_idx)
    pts = data["frame_points"].get(key, [])
    if not pts:
        return False
    removed = pts.pop()
    manual_png = os.path.join(os.path.dirname(corr_path), "manual_masks", f"{removed['id']}.png")
    if os.path.exists(manual_png):
        os.remove(manual_png)
    if not pts:
        data["frame_points"].pop(key, None)
    save_corrections(corr_path, data)
    return True


def clear_frame_points(corr_path: str, frame_idx: int) -> None:
    data = load_corrections(corr_path)
    key = str(frame_idx)
    for pt in data["frame_points"].get(key, []):
        manual_png = os.path.join(os.path.dirname(corr_path), "manual_masks", f"{pt['id']}.png")
        if os.path.exists(manual_png):
            os.remove(manual_png)
    data["frame_points"].pop(key, None)
    data["disabled_auto"].pop(key, None)
    data["enabled_auto_overrides"].pop(key, None)
    save_corrections(corr_path, data)


def get_frame_points(corr_path: str, frame_idx: int) -> List[dict]:
    return load_corrections(corr_path)["frame_points"].get(str(frame_idx), [])


def add_global_exclude_spot(
    corr_path: str,
    x: int,
    y: int,
    start_frame: int,
    end_frame: int,
    radius: int = 24,
    mode: str = "blob",
) -> dict:
    data = load_corrections(corr_path)
    entry = {
        "id": str(uuid.uuid4())[:8],
        "x": int(x),
        "y": int(y),
        "radius": int(radius),
        "start_frame": int(start_frame),
        "end_frame": int(end_frame),
        "mode": mode,
    }
    data["global_excludes"].append(entry)
    save_corrections(corr_path, data)
    return entry


# ---------------------------------------------------------------------------
# Smart Click Segmentation Helpers
# ---------------------------------------------------------------------------

def _segment_with_sam2(frame_bgr: np.ndarray, px: int, py: int) -> Optional[np.ndarray]:
    try:
        from detectors import _get_sam2, is_ultralytics_available
        if not is_ultralytics_available():
            return None
        sam = _get_sam2()
        res = sam.predict(frame_bgr, points=[[int(px), int(py)]], labels=[1], verbose=False)[0]
        if res.masks is None or len(res.masks.data) == 0:
            return None
        fh, fw = frame_bgr.shape[:2]
        m = (res.masks.data[0].cpu().numpy() > 0.5).astype(np.uint8) * 255
        if m.shape[:2] != (fh, fw):
            m = cv2.resize(m, (fw, fh), interpolation=cv2.INTER_NEAREST)
        return m
    except Exception:
        return None


def _segment_color_flood(
    frame_bgr: np.ndarray, px: int, py: int, tol: int = 26, fallback_radius: int = 22
) -> Tuple[np.ndarray, bool]:
    fh, fw = frame_bgr.shape[:2]
    px = max(0, min(fw - 1, int(px)))
    py = max(0, min(fh - 1, int(py)))

    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    ff_mask = np.zeros((fh + 2, fw + 2), dtype=np.uint8)
    t = max(4, min(80, int(tol)))
    flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
    cv2.floodFill(lab, ff_mask, (px, py), (0, 0, 0), loDiff=(t, t, t), upDiff=(t, t, t), flags=flags)

    obj_mask = ff_mask[1:-1, 1:-1]
    area_ratio = float(np.count_nonzero(obj_mask)) / float(max(1, fh * fw))
    if area_ratio > 0.35 or np.count_nonzero(obj_mask) < 8:
        spot = np.zeros((fh, fw), dtype=np.uint8)
        cv2.circle(spot, (px, py), max(6, int(fallback_radius)), 255, -1)
        return spot, True
    return obj_mask, False


def _remove_blob_at_point(mask_u8: np.ndarray, px: int, py: int, hit_radius: int = 6) -> Tuple[np.ndarray, bool]:
    out = mask_u8.copy()
    fh, fw = out.shape[:2]
    px = max(0, min(fw - 1, int(px)))
    py = max(0, min(fh - 1, int(py)))

    num_labels, labels = cv2.connectedComponents(out)
    if num_labels <= 1:
        return out, False

    target_lbls = set()
    lbl_center = int(labels[py, px])
    if lbl_center > 0:
        target_lbls.add(lbl_center)
    else:
        y1, y2 = max(0, py - hit_radius), min(fh, py + hit_radius + 1)
        x1, x2 = max(0, px - hit_radius), min(fw, px + hit_radius + 1)
        for v in np.unique(labels[y1:y2, x1:x2]):
            if int(v) > 0:
                target_lbls.add(int(v))

    if not target_lbls:
        return out, False
    for lbl in target_lbls:
        out[labels == lbl] = 0
    return out, True


def compute_object_mask_at_point(
    frame_bgr: np.ndarray,
    px: int,
    py: int,
    scope: str = "Color Flood",
    radius: int = 22,
    color_tol: int = 26,
    use_sam2: bool = False,
) -> np.ndarray:
    fh, fw = frame_bgr.shape[:2]
    px = max(0, min(fw - 1, int(px)))
    py = max(0, min(fh - 1, int(py)))

    if scope == "Local Spot Brush":
        m = np.zeros((fh, fw), dtype=np.uint8)
        cv2.circle(m, (px, py), max(4, int(radius)), 255, -1)
        return m

    if scope == "Color Flood":
        m, _ = _segment_color_flood(frame_bgr, px, py, tol=color_tol, fallback_radius=radius)
        return m

    if use_sam2:
        sam_m = _segment_with_sam2(frame_bgr, px, py)
        if sam_m is not None and np.any(sam_m):
            return sam_m
    m, _ = _segment_color_flood(frame_bgr, px, py, tol=color_tol, fallback_radius=radius)
    return m


# ---------------------------------------------------------------------------
# Individual Selectable Objects
# ---------------------------------------------------------------------------

def extract_auto_components(base_mask: Optional[np.ndarray], min_area: int = 12) -> Tuple[List[dict], Optional[np.ndarray]]:
    if base_mask is None or not np.any(base_mask):
        return [], None

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(base_mask, connectivity=8)
    comps = []
    for lbl in range(1, num_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        w = int(stats[lbl, cv2.CC_STAT_WIDTH])
        h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        cx, cy = int(round(centroids[lbl][0])), int(round(centroids[lbl][1]))
        comps.append({
            "uid": f"auto_{x}_{y}_{w}_{h}",
            "label_id": lbl,
            "box": (x, y, x + w, y + h),
            "center": (cx, cy),
            "area": area,
        })
    comps.sort(key=lambda c: (c["box"][1] // 32, c["box"][0]))
    return comps, labels


def _is_auto_globally_excluded(
    comp: dict,
    labels_map: Optional[np.ndarray],
    frame_idx: int,
    global_excludes: List[dict],
) -> bool:
    if labels_map is None:
        return False
    fh, fw = labels_map.shape[:2]
    lid = comp["label_id"]
    for g in global_excludes:
        if g.get("mode", "blob") != "blob":
            continue
        if not (g.get("start_frame", 0) <= frame_idx <= g.get("end_frame", 10**9)):
            continue
        gx, gy = int(g["x"]), int(g["y"])
        hr = max(6, int(g.get("radius", 24)) // 2)
        if 0 <= gx < fw and 0 <= gy < fh:
            y1, y2 = max(0, gy - hr), min(fh, gy + hr + 1)
            x1, x2 = max(0, gx - hr), min(fw, gx + hr + 1)
            if np.any(labels_map[y1:y2, x1:x2] == lid):
                return True
    return False


def extract_selectable_objects(video_key: str, frame_idx: int, min_area: int = 12) -> List[dict]:
    paths = get_job_paths(video_key)
    key = str(frame_idx)
    corr = load_corrections(paths["corrections"])
    disabled_auto = set(corr["disabled_auto"].get(key, []))
    enabled_overrides = set(corr["enabled_auto_overrides"].get(key, []))
    global_excludes = corr.get("global_excludes", [])

    objects: List[dict] = []
    base = load_mask(paths["masks_base"], frame_idx)
    comps, labels_map = extract_auto_components(base, min_area=min_area)
    for comp in comps:
        uid = comp["uid"]
        if uid in disabled_auto:
            selected = False
        elif uid in enabled_overrides:
            selected = True
        else:
            selected = not _is_auto_globally_excluded(comp, labels_map, frame_idx, global_excludes)
        x1, y1, x2, y2 = comp["box"]
        objects.append({
            "uid": uid,
            "kind": "auto",
            "selected": selected,
            "box": comp["box"],
            "center": comp["center"],
            "area": comp["area"],
            "size_txt": f"{x2 - x1}×{y2 - y1} px",
        })

    for pt in corr["frame_points"].get(key, []):
        if pt.get("mode") != "include":
            continue
        box = tuple(pt["box"]) if "box" in pt else (
            pt["x"] - pt.get("radius", 18),
            pt["y"] - pt.get("radius", 18),
            pt["x"] + pt.get("radius", 18),
            pt["y"] + pt.get("radius", 18),
        )
        w, h = max(1, box[2] - box[0]), max(1, box[3] - box[1])
        objects.append({
            "uid": pt["id"],
            "kind": "manual",
            "selected": bool(pt.get("enabled", True)),
            "box": box,
            "center": (int(pt["x"]), int(pt["y"])),
            "area": w * h,
            "size_txt": f"{w}×{h} px",
        })

    for i, obj in enumerate(objects, start=1):
        obj["num"] = i
        tag = "Detected" if obj["kind"] == "auto" else "Spot +"
        obj["label"] = f"#{i} {tag} ({obj['size_txt']} @ {obj['center'][0]},{obj['center'][1]})"

    return objects


def set_object_selected(video_key: str, frame_idx: int, uid: str, kind: str, selected: bool) -> None:
    paths = get_job_paths(video_key)
    key = str(frame_idx)
    corr = load_corrections(paths["corrections"])

    if kind == "auto":
        dis = set(corr["disabled_auto"].get(key, []))
        ovr = set(corr["enabled_auto_overrides"].get(key, []))
        if selected:
            dis.discard(uid)
            ovr.add(uid)
        else:
            dis.add(uid)
            ovr.discard(uid)
        if dis:
            corr["disabled_auto"][key] = sorted(dis)
        else:
            corr["disabled_auto"].pop(key, None)
        if ovr:
            corr["enabled_auto_overrides"][key] = sorted(ovr)
        else:
            corr["enabled_auto_overrides"].pop(key, None)
    else:
        for pt in corr["frame_points"].get(key, []):
            if pt.get("id") == uid:
                pt["enabled"] = bool(selected)
                break

    save_corrections(paths["corrections"], corr)


def set_all_objects_selected(video_key: str, frame_idx: int, objects: List[dict], selected: bool) -> None:
    paths = get_job_paths(video_key)
    key = str(frame_idx)
    corr = load_corrections(paths["corrections"])

    dis = set(corr["disabled_auto"].get(key, []))
    ovr = set(corr["enabled_auto_overrides"].get(key, []))
    for obj in objects:
        if obj["kind"] == "auto":
            if selected:
                dis.discard(obj["uid"])
                ovr.add(obj["uid"])
            else:
                dis.add(obj["uid"])
                ovr.discard(obj["uid"])
        else:
            for pt in corr["frame_points"].get(key, []):
                if pt.get("id") == obj["uid"]:
                    pt["enabled"] = bool(selected)
    if dis:
        corr["disabled_auto"][key] = sorted(dis)
    else:
        corr["disabled_auto"].pop(key, None)
    if ovr:
        corr["enabled_auto_overrides"][key] = sorted(ovr)
    else:
        corr["enabled_auto_overrides"].pop(key, None)
    save_corrections(paths["corrections"], corr)


def toggle_object_at_click(
    video_key: str,
    frame_idx: int,
    frame_bgr: np.ndarray,
    px: int,
    py: int,
    hit_pad: int = 8,
    use_sam2: bool = False,
) -> Optional[dict]:
    fh, fw = frame_bgr.shape[:2]
    px = max(0, min(fw - 1, int(px)))
    py = max(0, min(fh - 1, int(py)))
    y1, y2 = max(0, py - hit_pad), min(fh, py + hit_pad + 1)
    x1, x2 = max(0, px - hit_pad), min(fw, px + hit_pad + 1)

    objects = extract_selectable_objects(video_key, frame_idx)
    if not objects:
        return None

    for obj in reversed(objects):
        if obj["kind"] != "manual":
            continue
        mp = _manual_mask_path(video_key, obj["uid"])
        if os.path.exists(mp):
            m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
            if m is not None and m.shape[:2] == (fh, fw) and np.any(m[y1:y2, x1:x2] > 127):
                set_object_selected(video_key, frame_idx, obj["uid"], "manual", not obj["selected"])
                rebuild_frame_mask_from_base(video_key, frame_idx, frame_bgr, use_sam2=use_sam2)
                return obj

    paths = get_job_paths(video_key)
    base = load_mask(paths["masks_base"], frame_idx)
    comps, labels_map = extract_auto_components(base)
    if labels_map is not None:
        hit_lid = int(labels_map[py, px])
        if hit_lid == 0:
            vals = [int(v) for v in np.unique(labels_map[y1:y2, x1:x2]) if int(v) > 0]
            if vals:
                hit_lid = vals[0]
        if hit_lid > 0:
            for comp in comps:
                if comp["label_id"] == hit_lid:
                    match_obj = next((o for o in objects if o["uid"] == comp["uid"]), None)
                    cur_sel = match_obj["selected"] if match_obj else True
                    set_object_selected(video_key, frame_idx, comp["uid"], "auto", not cur_sel)
                    rebuild_frame_mask_from_base(video_key, frame_idx, frame_bgr, use_sam2=use_sam2)
                    return match_obj

    return None


def rebuild_frame_mask_from_base(
    video_key: str,
    frame_idx: int,
    frame_bgr: np.ndarray,
    use_sam2: bool = False,
) -> np.ndarray:
    paths = get_job_paths(video_key)
    key = str(frame_idx)
    fh, fw = frame_bgr.shape[:2]
    corr = load_corrections(paths["corrections"])
    corr_dirty = False

    disabled_auto = set(corr["disabled_auto"].get(key, []))
    enabled_overrides = set(corr["enabled_auto_overrides"].get(key, []))
    global_excludes = corr.get("global_excludes", [])

    final_mask = np.zeros((fh, fw), dtype=np.uint8)

    base = load_mask(paths["masks_base"], frame_idx)
    comps, labels_map = extract_auto_components(base)
    if labels_map is not None:
        for comp in comps:
            uid = comp["uid"]
            if uid in disabled_auto:
                continue
            if uid not in enabled_overrides and _is_auto_globally_excluded(comp, labels_map, frame_idx, global_excludes):
                continue
            final_mask[labels_map == comp["label_id"]] = 255

    for g in global_excludes:
        if g.get("mode") == "spot" and g.get("start_frame", 0) <= frame_idx <= g.get("end_frame", 10**9):
            cv2.circle(final_mask, (int(g["x"]), int(g["y"])), max(4, int(g.get("radius", 24))), 0, -1)

    for pt in corr["frame_points"].get(key, []):
        if pt.get("mode") == "include":
            mp = _manual_mask_path(video_key, pt["id"])
            obj_m = None
            if os.path.exists(mp):
                cached = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
                if cached is not None and cached.shape[:2] == (fh, fw):
                    obj_m = ((cached > 127).astype(np.uint8)) * 255
            if obj_m is None:
                obj_m = compute_object_mask_at_point(
                    frame_bgr, int(pt["x"]), int(pt["y"]),
                    scope=pt.get("scope", "Color Flood"),
                    radius=int(pt.get("radius", 22)),
                    color_tol=int(pt.get("color_tol", 26)),
                    use_sam2=use_sam2,
                )
                cv2.imwrite(mp, obj_m)
                ys, xs = np.where(obj_m > 0)
                if len(xs) > 0:
                    pt["box"] = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                    corr_dirty = True
            if pt.get("enabled", True):
                final_mask = cv2.bitwise_or(final_mask, obj_m)
        else:
            r = max(4, int(pt.get("radius", 20)))
            cv2.circle(final_mask, (int(pt["x"]), int(pt["y"])), r, 0, -1)

    if corr_dirty:
        save_corrections(paths["corrections"], corr)

    save_mask(paths["masks"], frame_idx, final_mask)
    return final_mask


def draw_selectable_overlay(
    frame_bgr: np.ndarray,
    objects: List[dict],
    active_mask: Optional[np.ndarray],
    show_labels: bool = True,
) -> np.ndarray:
    vis = frame_bgr.copy()
    if active_mask is not None and np.any(active_mask):
        red = vis.copy()
        red[active_mask > 0] = (0, 0, 255)
        vis = cv2.addWeighted(vis, 0.58, red, 0.42, 0)

    if show_labels:
        for obj in objects:
            x1, y1, x2, y2 = [int(v) for v in obj["box"]]
            if obj["selected"]:
                color = (0, 255, 110) if obj["kind"] == "auto" else (0, 220, 255)
                tag = f"#{obj['num']}"
            else:
                color = (190, 190, 190)
                tag = f"#{obj['num']} OFF"
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            ty = max(th + 6, y1 - 4)
            cv2.rectangle(vis, (x1, ty - th - 5), (x1 + tw + 8, ty + 2), (20, 20, 20), -1)
            cv2.putText(vis, tag, (x1 + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return vis


def draw_correction_markers(frame_bgr: np.ndarray, points: List[dict]) -> np.ndarray:
    vis = frame_bgr.copy()
    for pt in points:
        px, py = int(pt["x"]), int(pt["y"])
        if pt.get("mode") == "include" and pt.get("enabled", True):
            cv2.circle(vis, (px, py), 8, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(vis, (px, py), 6, (0, 220, 60), -1, cv2.LINE_AA)
        elif pt.get("mode") == "exclude":
            cv2.circle(vis, (px, py), 8, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(vis, (px, py), 6, (0, 0, 235), -1, cv2.LINE_AA)
    return vis
