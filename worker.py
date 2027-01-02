import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import ctypes
import gc
import json
import pickle
import subprocess
import sys
import time
import traceback
from ctypes import wintypes
from typing import Optional

import cv2
import imageio_ffmpeg
import numpy as np

cv2.setNumThreads(1)

from audio_engine import mix_audio_and_mux
from detectors import (
    AIRemoveRule,
    ColorRemoveRule,
    TemplateRemoveRule,
    detect_ai_mask,
    detect_color_mask,
    detect_template_mask,
)
from engine import process_single_frame
from inpainter import build_temporal_background_plate, inpaint_and_blend, inpaint_removal_boxes
from logo_library import (
    check_manual_sample_fixed_box,
    check_manual_sample_nearby_9x,
    clear_removal_table,
    get_active_boxes_for_frame,
    load_manual_samples,
    load_removal_table,
    preload_sample_assets,
    save_removal_table,
)
from mask_store import (
    frame_jpg_filename,
    get_job_paths,
    load_corrections,
    load_mask,
    mask_filename,
    rebuild_frame_mask_from_base,
    reset_all_frames,
    save_job_meta,
    save_mask,
)


def get_ram_mb() -> Optional[float]:
    try:
        import psutil
        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)
    except Exception:
        pass
    if os.name == "nt":
        try:
            class PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return round(pmc.WorkingSetSize / (1024 * 1024), 1)
        except Exception:
            pass
    return None


def get_vram_info() -> Optional[str]:
    try:
        import torch
        if torch.cuda.is_available():
            return f"{torch.cuda.memory_allocated() / 1048576:.0f} / {torch.cuda.memory_reserved() / 1048576:.0f} MB"
    except Exception:
        pass
    return None


def cleanup_memory(frame_idx: int) -> None:
    if frame_idx % 20 != 0:
        return
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def write_log(log_path: str, msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"[{ts}] {msg}\n")
        f.flush()


def write_status(status_path: str, payload: dict) -> None:
    payload["last_heartbeat"] = time.time()
    payload["pid"] = os.getpid()
    payload["ram_mb"] = get_ram_mb()
    payload["vram"] = get_vram_info()
    tmp = status_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    for _ in range(4):
        try:
            os.replace(tmp, status_path)
            return
        except PermissionError:
            time.sleep(0.03)


def check_stop(stop_flag: str) -> bool:
    return os.path.exists(stop_flag)


def _enter_inference_mode():
    try:
        import torch
        return torch.inference_mode()
    except Exception:
        import contextlib
        return contextlib.nullcontext()


def _detect_with_rules(frame_bgr: np.ndarray, idx: int, remove_rules: list, last_ai_masks: dict) -> np.ndarray:
    fh, fw = frame_bgr.shape[:2]
    combined = np.zeros((fh, fw), dtype=np.uint8)
    for rule in remove_rules:
        if idx < rule.start_frame or idx > rule.end_frame:
            continue
        if isinstance(rule, TemplateRemoveRule):
            m, _ = detect_template_mask(frame_bgr, rule)
        elif isinstance(rule, ColorRemoveRule):
            m, _ = detect_color_mask(frame_bgr, rule)
        elif isinstance(rule, AIRemoveRule):
            stride = max(1, int(getattr(rule, "detect_every_n", 1)))
            if stride > 1 and (idx % stride != 0) and rule.rule_id in last_ai_masks:
                m = last_ai_masks[rule.rule_id]
            else:
                m, _ = detect_ai_mask(frame_bgr, rule)
                last_ai_masks[rule.rule_id] = m
        else:
            continue
        combined = cv2.bitwise_or(combined, m)
    return combined


# ---------------------------------------------------------------------------
# Task 1: Build Compact Removal Table (9x Nearby Search or 1x Fixed Box)
# ---------------------------------------------------------------------------

def run_scan_manual_samples(cfg: dict, status_path: str) -> None:
    video_key = cfg["video_key"]
    video_path = cfg["video_path"]
    scan_mode = cfg.get("scan_mode", "nearby_9x")  # "nearby_9x" or "fixed_position"
    activate_auto = bool(cfg.get("activate_auto", False))
    remove_rules = cfg.get("remove_rules", []) if activate_auto else []

    paths = get_job_paths(video_key)
    samples = load_manual_samples(video_key)
    assets = preload_sample_assets(video_key, samples)
    if not assets and not (activate_auto and remove_rules):
        raise RuntimeError("No enabled logo boxes found. Draw at least one box in Step 1 first.")

    # Start clean so stale masks/tables never leak in
    reset_all_frames(video_key, keep_picked_logos=True, clear_rendered=True, clear_status=False)
    clear_removal_table(video_key)

    use_auto = bool(activate_auto and remove_rules)
    if use_auto:
        meta_source = "manual_plus_auto"
    elif scan_mode == "nearby_9x":
        meta_source = "table_nearby_9x"
    else:
        meta_source = "table_fixed"

    cap = cv2.VideoCapture(video_path)
    total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    t_start = time.time()
    errors = 0
    last_ai_masks = {}

    table = {
        "scan_mode": scan_mode,
        "total_frames": total,
        "summary": {
            sid: {"name": a["sample"]["name"], "frames_matched": 0, "sample_frames": []}
            for sid, a in assets.items()
        },
        "frames": {},
    }
    save_job_meta(video_key, {"active_source": meta_source})

    mode_lbl = "NEARBY 9x AREA" if scan_mode == "nearby_9x" else "FIXED 1x BOX"
    status = {
        "job_type": "scan_manual_samples",
        "state": "running",
        "phase": f"[{mode_lbl}] Building removal table for {len(assets)} logo(s)...",
        "current_frame": 0,
        "total_frames": total,
        "fps_proc": 0.0,
        "eta_sec": None,
        "errors": 0,
        "started_at": t_start,
        "output_path": None,
        "message": "",
    }
    write_status(status_path, status)
    write_log(paths["log"], f"Started table scan: mode={meta_source}, logos={len(assets)}, auto_rules={len(remove_rules)}, frames={total}")

    idx = 0
    with _enter_inference_mode():
        while idx < total:
            if check_stop(paths["stop_flag"]):
                table["total_frames"] = max(1, idx)
                save_removal_table(video_key, table)
                status.update({"state": "cancelled", "current_frame": idx, "phase": f"Stopped safely at frame {idx}/{total}"})
                write_status(status_path, status)
                cap.release()
                return

            ok, frame_bgr = cap.read()
            if not ok:
                total = max(1, idx)
                break

            frame_entries = []
            try:
                for sid, asset in assets.items():
                    if scan_mode == "nearby_9x":
                        info = check_manual_sample_nearby_9x(frame_bgr, asset)
                    else:
                        info = check_manual_sample_fixed_box(frame_bgr, asset)
                    frame_entries.append(info)
                    if info["matched"]:
                        st_s = table["summary"][sid]
                        st_s["frames_matched"] += 1
                        if len(st_s["sample_frames"]) < 12:
                            st_s["sample_frames"].append(int(idx))

                # Only write full-frame PNGs if the user explicitly activated Auto Rules too
                if use_auto:
                    fh, fw = frame_bgr.shape[:2]
                    combined = _detect_with_rules(frame_bgr, idx, remove_rules, last_ai_masks)
                    for info in frame_entries:
                        if not info["matched"]:
                            continue
                        x1, y1, x2, y2 = info["box"]
                        asset = assets[info["sample_id"]]
                        if asset["use_mask"]:
                            m = asset["mask_u8"]
                            if m.shape[:2] != (y2 - y1, x2 - x1):
                                m = cv2.resize(m, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
                            combined[y1:y2, x1:x2] = cv2.bitwise_or(combined[y1:y2, x1:x2], m)
                        else:
                            combined[y1:y2, x1:x2] = 255
                    save_mask(paths["masks_base"], idx, combined)
                    save_mask(paths["masks"], idx, combined)
            except Exception as exc:
                errors += 1
                write_log(paths["log"], f"Frame {idx} scan warning: {exc}")

            table["frames"][str(idx)] = frame_entries
            idx += 1

            if idx % 30 == 0:
                save_removal_table(video_key, table)

            elapsed = max(0.001, time.time() - t_start)
            rate = idx / elapsed
            status.update({
                "current_frame": idx,
                "total_frames": total,
                "fps_proc": round(rate, 2),
                "eta_sec": round(max(0, total - idx) / rate, 1) if rate > 0.01 else None,
                "errors": errors,
                "phase": f"[{mode_lbl}] Indexing frame {idx}/{total}",
            })
            if idx % 5 == 0 or idx == total:
                write_status(status_path, status)

    cap.release()
    table["total_frames"] = idx
    save_removal_table(video_key, table)
    save_job_meta(video_key, {"active_source": meta_source})
    msg = f"Table ready ({mode_lbl}): indexed {idx} frames for {len(assets)} logo(s) in {time.time() - t_start:.1f}s."
    status.update({"state": "completed", "current_frame": idx, "total_frames": idx, "eta_sec": 0.0, "errors": errors, "phase": msg, "message": msg})
    write_status(status_path, status)
    write_log(paths["log"], msg)


# ---------------------------------------------------------------------------
# Task 2: Optional Auto-Rule Scan (Runs ONLY When Explicitly Triggered)
# ---------------------------------------------------------------------------

def run_scan_masks(cfg: dict, status_path: str) -> None:
    video_key = cfg["video_key"]
    video_path = cfg["video_path"]
    remove_rules = cfg["remove_rules"]
    resume = bool(cfg.get("resume", False))

    paths = get_job_paths(video_key)
    if not resume:
        reset_all_frames(video_key, keep_picked_logos=True, clear_rendered=True, clear_status=False)
        clear_removal_table(video_key)
    save_job_meta(video_key, {"active_source": "auto"})

    cap = cv2.VideoCapture(video_path)
    total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    t_start = time.time()
    processed_this_run = 0
    errors = 0
    last_ai_masks = {}

    status = {
        "job_type": "scan_masks",
        "state": "running",
        "phase": "Scanning frames with auto rules...",
        "current_frame": 0,
        "total_frames": total,
        "fps_proc": 0.0,
        "eta_sec": None,
        "errors": 0,
        "started_at": t_start,
        "output_path": None,
        "message": "",
    }
    write_status(status_path, status)

    idx = 0
    with _enter_inference_mode():
        while idx < total:
            if check_stop(paths["stop_flag"]):
                status.update({"state": "cancelled", "phase": f"Stopped safely at frame {idx}/{total}", "current_frame": idx})
                write_status(status_path, status)
                cap.release()
                return

            ok, frame_bgr = cap.read()
            if not ok:
                total = max(1, idx)
                break

            base_path = os.path.join(paths["masks_base"], mask_filename(idx))
            if not (resume and os.path.exists(base_path)):
                try:
                    combined = _detect_with_rules(frame_bgr, idx, remove_rules, last_ai_masks)
                except Exception as exc:
                    errors += 1
                    write_log(paths["log"], f"Frame {idx} auto warning: {exc}")
                    combined = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
                save_mask(paths["masks_base"], idx, combined)
                if resume:
                    rebuild_frame_mask_from_base(video_key, idx, frame_bgr, use_sam2=False)
                else:
                    save_mask(paths["masks"], idx, combined)
                processed_this_run += 1

            idx += 1
            elapsed = max(0.001, time.time() - t_start)
            rate = processed_this_run / elapsed if processed_this_run > 0 else 0.0
            status.update({
                "current_frame": idx,
                "total_frames": total,
                "fps_proc": round(rate, 2),
                "eta_sec": round(max(0, total - idx) / rate, 1) if rate > 0.01 else None,
                "errors": errors,
                "phase": f"Auto scan frame {idx}/{total}",
            })
            write_status(status_path, status)
            cleanup_memory(idx)

    cap.release()
    msg = f"Cached {total} auto masks in {time.time() - t_start:.1f}s."
    status.update({"state": "completed", "current_frame": total, "total_frames": total, "eta_sec": 0.0, "errors": errors, "phase": msg, "message": msg})
    write_status(status_path, status)
    write_log(paths["log"], msg)


# ---------------------------------------------------------------------------
# Task 3: Fast Table-Driven ROI Render
# ---------------------------------------------------------------------------

def run_render(cfg: dict, status_path: str) -> None:
    video_key = cfg["video_key"]
    video_path = cfg["video_path"]
    inpaint_cfg = cfg["inpaint_cfg"]
    add_layers = cfg["add_layers"]
    audio_cfg = cfg["audio_cfg"]
    sfx_events = cfg["sfx_events"]
    apply_removals = bool(cfg.get("apply_removals", True))
    use_removal_table = bool(cfg.get("use_removal_table", True))
    resume = bool(cfg.get("resume", True))

    paths = get_job_paths(video_key)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    t_start = time.time()
    processed_this_run = 0
    inpainted_frames = 0
    skipped_clean_frames = 0
    errors = 0

    # Preload removal table & tiny logo crops once into RAM
    samples = load_manual_samples(video_key) if (apply_removals and use_removal_table) else []
    assets = preload_sample_assets(video_key, samples) if samples else {}
    removal_table = load_removal_table(video_key) if (apply_removals and use_removal_table) else {}
    corrections = load_corrections(paths["corrections"]) if (apply_removals and use_removal_table) else None

    status = {
        "job_type": "render",
        "state": "running",
        "phase": "Preparing fast ROI renderer...",
        "current_frame": 0,
        "total_frames": total,
        "fps_proc": 0.0,
        "eta_sec": None,
        "errors": 0,
        "started_at": t_start,
        "output_path": None,
        "message": "",
    }
    write_status(status_path, status)
    write_log(
        paths["log"],
        f"Started ROI render ({total} frames, engine={inpaint_cfg.method}, table_mode={use_removal_table}, resume={resume})",
    )

    bg_plate = None
    if apply_removals and inpaint_cfg.method.startswith("Temporal"):
        if os.path.exists(paths["bg_plate"]):
            bg_plate = cv2.imread(paths["bg_plate"])
        if bg_plate is None:
            status["phase"] = "Building temporal background plate..."
            write_status(status_path, status)
            bg_plate = build_temporal_background_plate(video_path)
            if bg_plate is not None:
                cv2.imwrite(paths["bg_plate"], bg_plate)

    def _is_valid_jpg(p: str) -> bool:
        return os.path.exists(p) and os.path.getsize(p) > 256

    start_idx = 0
    if resume:
        for i in range(total):
            if not _is_valid_jpg(os.path.join(paths["edited_frames"], frame_jpg_filename(i))):
                start_idx = i
                break
        else:
            start_idx = total
        if 0 < start_idx < total:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
            write_log(paths["log"], f"Resuming render from frame {start_idx}")

    actual_frames = start_idx
    with _enter_inference_mode():
        idx = start_idx
        while idx < total:
            if check_stop(paths["stop_flag"]):
                status.update({"state": "cancelled", "current_frame": idx, "phase": f"Stopped safely at frame {idx}/{total}"})
                write_status(status_path, status)
                cap.release()
                return

            ok, frame_bgr = cap.read()
            if not ok:
                total = max(1, idx)
                break

            out_jpg = os.path.join(paths["edited_frames"], frame_jpg_filename(idx))
            if not (resume and _is_valid_jpg(out_jpg)):
                try:
                    edited = frame_bgr
                    if apply_removals:
                        if use_removal_table:
                            box_entries = get_active_boxes_for_frame(
                                video_key, idx, samples, removal_table, assets, corrections=corrections
                            )
                            if box_entries:
                                edited = inpaint_removal_boxes(edited, box_entries, inpaint_cfg, bg_plate=bg_plate)
                                inpainted_frames += 1
                            else:
                                skipped_clean_frames += 1
                        else:
                            cached_mask = load_mask(paths["masks"], idx)
                            if cached_mask is not None and np.any(cached_mask):
                                edited = inpaint_and_blend(edited, cached_mask, inpaint_cfg, bg_plate=bg_plate)
                                inpainted_frames += 1
                            else:
                                skipped_clean_frames += 1

                    if add_layers:
                        edited = process_single_frame(
                            edited, idx, remove_rules=[], inpaint_cfg=inpaint_cfg,
                            add_layers=add_layers, show_removal_debug=False, show_add_guides=False,
                        )
                except Exception as exc:
                    errors += 1
                    write_log(paths["log"], f"Frame {idx} render error: {exc}")
                    edited = frame_bgr

                cv2.imwrite(out_jpg, edited, [int(cv2.IMWRITE_JPEG_QUALITY), 97])
                processed_this_run += 1

            idx += 1
            actual_frames = idx
            elapsed = max(0.001, time.time() - t_start)
            rate = processed_this_run / elapsed if processed_this_run > 0 else 0.0
            remaining = max(0, total - idx)
            status.update({
                "current_frame": idx,
                "total_frames": total,
                "fps_proc": round(rate, 2),
                "eta_sec": round(remaining / rate, 1) if rate > 0.01 else None,
                "errors": errors,
                "phase": f"ROI Render frame {idx}/{total} (cleaned {inpainted_frames}, untouched {skipped_clean_frames})",
            })
            write_status(status_path, status)
            cleanup_memory(idx)

    cap.release()

    status.update({"phase": "muxing", "current_frame": actual_frames, "total_frames": max(1, actual_frames)})
    write_status(status_path, status)

    silent_mp4 = os.path.join(paths["job_dir"], "silent_stitched.mp4")
    final_mp4 = paths["output_mp4"]
    pattern = os.path.join(paths["edited_frames"], "frame_%06d.jpg")
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    stitch_cmd = [
        ffmpeg_exe, "-y",
        "-framerate", f"{fps:.3f}",
        "-start_number", "0",
        "-i", pattern,
        "-frames:v", str(actual_frames),
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        silent_mp4,
    ]
    res = subprocess.run(stitch_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0 or not os.path.exists(silent_mp4):
        raise RuntimeError(f"FFmpeg stitch failed:\n{(res.stderr or '')[-800:]}")

    mix_audio_and_mux(
        silent_video=silent_mp4,
        source_video=video_path,
        final_output=final_mp4,
        audio_cfg=audio_cfg,
        sfx_events=sfx_events,
    )

    msg = f"Completed {actual_frames} frames in {time.time() - t_start:.1f}s (inpainted {inpainted_frames}, skipped {skipped_clean_frames})."
    status.update({
        "state": "completed",
        "current_frame": actual_frames,
        "total_frames": actual_frames,
        "eta_sec": 0.0,
        "errors": errors,
        "output_path": final_mp4,
        "phase": "Done! Video ready below.",
        "message": msg,
    })
    write_status(status_path, status)
    write_log(paths["log"], msg)


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(2)
    cfg_path, status_path = sys.argv[1], sys.argv[2]
    log_path = os.path.join(os.path.dirname(status_path), "worker.log")
    try:
        with open(cfg_path, "rb") as f:
            cfg = pickle.load(f)
        task = cfg.get("task")
        if task == "scan_manual_samples":
            run_scan_manual_samples(cfg, status_path)
        elif task == "scan_masks":
            run_scan_masks(cfg, status_path)
        elif task == "render":
            run_render(cfg, status_path)
        else:
            raise ValueError(f"Unknown task: {task}")
    except Exception as exc:
        tb = traceback.format_exc()
        write_log(log_path, f"FATAL ERROR: {exc}\n{tb}")
        prev = {}
        if os.path.exists(status_path):
            try:
                with open(status_path, "r", encoding="utf-8") as f:
                    prev = json.load(f)
            except Exception:
                pass
        prev.update({"state": "failed", "phase": f"Stopped with error: {exc}", "error": tb[-1200:]})
        write_status(status_path, prev)
        sys.exit(1)


if __name__ == "__main__":
    main()
