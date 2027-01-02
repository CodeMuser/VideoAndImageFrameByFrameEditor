import os
import tempfile
import uuid

import cv2
import streamlit as st
from PIL import Image

from audio_engine import (
    AudioConfig,
    generate_builtin_sfx,
    has_audio_stream,
    normalize_video_cfr,
)
from detectors import (
    AIRemoveRule,
    ColorRemoveRule,
    TemplateRemoveRule,
    enable_opencl,
    get_device_report,
    is_ultralytics_available,
)
from engine import (
    AddLayer,
    collect_sfx_from_layers,
    create_shape_bgra,
    generate_multi_star_demo_video,
    get_video_info,
    load_image_as_bgra,
    process_single_frame,
    read_single_frame,
)
from inpainter import InpaintConfig, inpaint_and_blend, inpaint_removal_boxes, is_lama_available
from job_client import force_kill, launch_job, read_job_status, request_stop
from logo_library import (
    add_manual_sample,
    build_sample_thumbnails,
    clear_frame_logo_overrides,
    clear_removal_table,
    delete_manual_sample,
    draw_pending_and_sample_guides,
    draw_table_logo_overlay,
    get_active_boxes_for_frame,
    get_frame_logo_items,
    load_manual_samples,
    load_removal_table,
    preload_sample_assets,
    set_all_frame_logo_overrides,
    set_frame_logo_override,
    toggle_table_logo_at_click,
    update_manual_sample,
)
from mask_store import (
    clear_frame_points,
    count_cached_files,
    draw_selectable_overlay,
    extract_selectable_objects,
    get_frame_points,
    get_job_paths,
    load_job_meta,
    load_mask,
    make_video_key,
    rebuild_frame_mask_from_base,
    reset_all_frames,
    set_all_objects_selected,
    set_object_selected,
    toggle_object_at_click,
    undo_frame_point,
)

try:
    from streamlit_image_coordinates import streamlit_image_coordinates
    HAS_CLICK_PICKER = True
except ImportError:
    HAS_CLICK_PICKER = False

st.set_page_config(page_title="Fast ROI Logo & Dynamic Video Editor", layout="wide")
st.title("Dynamic Video Editor")

st.session_state.setdefault("add_layers", [])
st.session_state.setdefault("remove_rules", [])
st.session_state.setdefault("builtin_sfx_cache", {})
st.session_state.setdefault("click_nonce", 0)
st.session_state.setdefault("pending_corner", None)
st.session_state.setdefault("last_seen_job_state", "idle")
st.session_state.setdefault("show_saved_data", False)


def get_builtin_sfx_path(kind: str) -> str:
    cache = st.session_state["builtin_sfx_cache"]
    if kind not in cache or not os.path.exists(cache[kind]):
        cache[kind] = generate_builtin_sfx(kind)
    return cache[kind]


def _reset_session_for_new_video() -> None:
    st.session_state["pending_corner"] = None
    st.session_state["show_saved_data"] = False
    st.session_state["last_seen_job_state"] = "idle"
    st.session_state.pop("preview_idx", None)
    st.session_state.pop("cached_frame_key", None)
    st.session_state.pop("cached_frame_bgr", None)
    st.session_state.pop("cached_video_meta_key", None)


st.info(
    "**Step 1:** Click **2 corners** around each logo  →  "
    "**Step 2:** Build **Removal Table** (checks only nearby **9× area** or exact **1× box**, Auto stays OFF)  →  "
    "**Step 3:** **Generate MP4** (fast ROI-only removal)."
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
dev_rep = get_device_report()

with st.sidebar:
    st.header("Input Video")
    auto_cfr = st.checkbox("Auto-Sync CFR (Fix Phone Audio Drift)", value=True)
    uploaded_video = st.file_uploader("Upload MP4 / MOV / AVI", type=["mp4", "mov", "avi", "mkv"])

    if uploaded_video is not None and st.session_state.get("video_name") != uploaded_video.name:
        ext = os.path.splitext(uploaded_video.name)[1] or ".mp4"
        raw_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
        raw_tmp.write(uploaded_video.read())
        raw_tmp.close()

        st.session_state["raw_video_path"] = raw_tmp.name
        st.session_state["video_name"] = uploaded_video.name
        _reset_session_for_new_video()

        if auto_cfr:
            with st.spinner("Normalizing to Constant Frame Rate (CFR)..."):
                cfr_path, locked_fps, ok = normalize_video_cfr(raw_tmp.name)
            st.session_state["video_path"] = cfr_path
            st.session_state["cfr_status"] = f"CFR @ {locked_fps:.2f} FPS" if ok else "Original FPS"
        else:
            st.session_state["video_path"] = raw_tmp.name
            st.session_state["cfr_status"] = "Original timing"

    if st.button("Generate Multi-Star Demo Video", use_container_width=True, key="gen_demo_btn"):
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp.close()
        generate_multi_star_demo_video(tmp.name)
        st.session_state["video_path"] = tmp.name
        st.session_state["raw_video_path"] = tmp.name
        st.session_state["video_name"] = "multi_star_demo.mp4"
        st.session_state["cfr_status"] = "CFR @ 30.00 FPS"
        _reset_session_for_new_video()

    st.divider()
    st.header("Background Blending (ROI-Fast)")
    inpaint_options = ["OpenCV TELEA (Fast)", "OpenCV NS", "Temporal Background Plate (Static Camera)"]
    if is_lama_available():
        inpaint_options.insert(0, "LaMa AI (Best Quality, ROI-Fast)")
    inpaint_method = st.selectbox("Reconstruction Engine", inpaint_options)
    dilate_px = st.slider("Mask Expansion (px)", 0, 25, 6)
    feather_px = st.slider("Edge Feather Blending (px)", 0, 25, 9)
    match_grain = st.checkbox("Match Local Lighting & Grain", value=True)
    use_poisson = st.checkbox("Poisson Seamless Cloning", value=False)
    use_opencl = st.checkbox("Enable OpenCV OpenCL (Intel GPU assist)", value=False, disabled=not dev_rep["opencl"])
    if st.session_state.get("last_opencl") != use_opencl:
        enable_opencl(use_opencl)
        st.session_state["last_opencl"] = use_opencl

    inpaint_cfg = InpaintConfig(
        method=inpaint_method,
        dilate_px=dilate_px,
        feather_px=feather_px,
        use_poisson_blend=use_poisson,
        match_color_and_grain=match_grain,
    )

    st.divider()
    st.header("Audio & Music")
    audio_mode = st.selectbox(
        "Background Audio Mode",
        ["Keep Original", "Mix Original + Custom Audio", "Replace with Custom Audio", "Mute Background (SFX Only)"],
    )
    orig_vol = st.slider("Original Audio Volume", 0.0, 2.0, 1.0, 0.05) if audio_mode in ("Keep Original", "Mix Original + Custom Audio") else 0.0
    bg_audio_path = st.session_state.get("bg_audio_path")
    bg_vol, bg_loop = 0.7, True
    if audio_mode in ("Replace with Custom Audio", "Mix Original + Custom Audio"):
        up_music = st.file_uploader("Upload Custom Audio / Music", type=["mp3", "wav", "m4a", "aac", "ogg"])
        if up_music is not None and st.session_state.get("bg_audio_name") != up_music.name:
            ext = os.path.splitext(up_music.name)[1] or ".mp3"
            mtmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
            mtmp.write(up_music.read())
            mtmp.close()
            st.session_state["bg_audio_path"] = mtmp.name
            st.session_state["bg_audio_name"] = up_music.name
            bg_audio_path = mtmp.name
        if bg_audio_path and os.path.exists(bg_audio_path):
            st.audio(bg_audio_path)
        bg_vol = st.slider("Custom Audio Volume", 0.0, 2.0, 0.70, 0.05)
        bg_loop = st.checkbox("Loop Custom Audio if Shorter", value=True)

    audio_cfg = AudioConfig(
        mode=audio_mode,
        original_volume=orig_vol,
        bg_audio_path=bg_audio_path,
        bg_volume=bg_vol,
        bg_loop=bg_loop,
    )

video_path = st.session_state.get("video_path")
if not video_path or not os.path.exists(video_path):
    st.info("Upload a video or click **Generate Multi-Star Demo Video** in the left sidebar to begin.")
    st.stop()

video_name = st.session_state.get("video_name", "video.mp4")
video_key = make_video_key(video_name, st.session_state.get("raw_video_path", video_path))
paths = get_job_paths(video_key)

if st.session_state.get("cached_video_meta_key") != video_path:
    st.session_state["cached_video_info"] = get_video_info(video_path)
    st.session_state["cached_has_audio"] = has_audio_stream(video_path)
    st.session_state["cached_video_meta_key"] = video_path

info = st.session_state["cached_video_info"]
has_orig_audio = st.session_state["cached_has_audio"]
total_frames = max(1, info["frame_count"])

if "pending_jump_frame" in st.session_state:
    jf = int(st.session_state.pop("pending_jump_frame"))
    st.session_state["preview_idx"] = max(0, min(total_frames - 1, jf))
st.session_state.setdefault("preview_idx", min(total_frames // 2, total_frames - 1))
if st.session_state["preview_idx"] >= total_frames:
    st.session_state["preview_idx"] = max(0, total_frames // 2)

st.sidebar.success(
    f"{info['width']}x{info['height']} | {total_frames} frames\n\n"
    f"{st.session_state.get('cfr_status', '')} | {'Audio' if has_orig_audio else 'Silent'}"
)

# ---------------------------------------------------------------------------
# Live Worker Health Monitor
# ---------------------------------------------------------------------------

@st.fragment(run_every=1.5)
def render_job_monitor(v_key: str):
    jst = read_job_status(v_key)
    dstate = jst.get("display_state", "idle")
    if dstate == "idle":
        return

    cur = int(jst.get("current_frame", 0))
    tot = max(1, int(jst.get("total_frames", 1)))
    frac = max(0.0, min(1.0, cur / tot))
    age = jst.get("age_sec", 0.0)
    fps_proc = jst.get("fps_proc", 0.0)
    eta = jst.get("eta_sec")
    ram = jst.get("ram_mb")
    job_type = jst.get("job_type", "job")

    badge_map = {
        "running": ("🟢 RUNNING", "info"),
        "slow": (f"🟡 SLOW FRAME ({age:.0f}s ago — still alive)", "warning"),
        "stalled": (f"🔴 STALLED ({age:.0f}s — Stop & Resume)", "error"),
        "crashed": (f"🔴 STOPPED / CRASHED at frame {cur}/{tot}", "error"),
        "failed": (f"🔴 FAILED at frame {cur}/{tot}", "error"),
        "cancelled": (f"⏹ STOPPED SAFELY at frame {cur}/{tot}", "warning"),
        "completed": (f"✅ COMPLETED ({job_type})", "success"),
    }
    title_text, kind = badge_map.get(dstate, (dstate.upper(), "info"))

    with st.container(border=True):
        c_title, c_a1, c_a2 = st.columns([3.2, 1.0, 1.0])
        getattr(c_title, kind)(f"**{title_text}** — {jst.get('phase', '')}")
        if dstate in ("running", "slow", "stalled"):
            if c_a1.button("Stop Safely", key=f"stop_{v_key}", use_container_width=True):
                request_stop(v_key)
            if c_a2.button("Force Kill", key=f"kill_{v_key}", use_container_width=True):
                force_kill(v_key)
        elif dstate in ("completed", "cancelled", "failed", "crashed"):
            if c_a1.button("Refresh View", key=f"ref_{v_key}", use_container_width=True):
                st.rerun()
        st.progress(frac, text=f"Frame {cur} / {tot} ({frac * 100:.1f}%)")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Speed", f"{fps_proc:.2f} fps")
        m2.metric("ETA", f"{eta:.0f}s" if isinstance(eta, (int, float)) else "—")
        m3.metric("Heartbeat", f"{age:.1f}s ago")
        m4.metric("Memory", f"{ram:.0f} MB" if ram else "—")
        if jst.get("error"):
            st.code(jst["error"], language="text")
        with st.expander("Live Worker Log", expanded=(dstate in ("stalled", "crashed", "failed"))):
            st.code(jst.get("log_tail") or "Waiting...", language="text")

    prev = st.session_state.get("last_seen_job_state", "idle")
    st.session_state["last_seen_job_state"] = dstate
    if prev in ("running", "slow", "stalled") and dstate == "completed":
        if job_type in ("scan_manual_samples", "scan_masks"):
            st.session_state["show_saved_data"] = True
        st.rerun()


render_job_monitor(video_key)

job_status = read_job_status(video_key)
job_active = job_status.get("display_state") in ("running", "slow", "stalled")
job_meta = load_job_meta(video_key)
active_source = job_meta.get("active_source", "none")

manual_samples = load_manual_samples(video_key)
sample_assets = preload_sample_assets(video_key, manual_samples)
removal_table = load_removal_table(video_key)
table_frames_count = len(removal_table.get("frames", {}))
disk_mask_count = count_cached_files(paths["masks"], ".png")
disk_rendered_count = count_cached_files(paths["edited_frames"], ".jpg")

is_table_mode = active_source in ("table_nearby_9x", "table_fixed") and table_frames_count > 0
has_saved_scan = table_frames_count > 0 or disk_mask_count > 0
show_saved = bool(st.session_state.get("show_saved_data", False))

# Notify about existing scan on disk without loading it automatically
if has_saved_scan and not show_saved:
    desc = f"Removal Table ({table_frames_count} frames)" if is_table_mode else f"{disk_mask_count} saved frame masks"
    with st.container(border=True):
        bc1, bc2, bc3 = st.columns([2.6, 1.2, 1.0])
        bc1.warning(f"Saved scan found on disk: **{desc}** (`{active_source}`). It is **NOT loaded** yet.")
        if bc2.button("Reset All Frames (Keep Logos)", use_container_width=True, disabled=job_active, key="reset_frames_banner"):
            reset_all_frames(video_key, keep_picked_logos=True, clear_rendered=True, clear_status=True)
            clear_removal_table(video_key)
            st.session_state["show_saved_data"] = False
            st.session_state["pending_corner"] = None
            st.rerun()
        if bc3.button("Load Saved Scan", use_container_width=True, key="load_saved_banner"):
            st.session_state["show_saved_data"] = True
            st.rerun()

# ---------------------------------------------------------------------------
# Main Workspace
# ---------------------------------------------------------------------------
col_ctrl, col_view = st.columns([1.0, 1.4], gap="medium")

with col_ctrl:
    tab_manual, tab_add, tab_auto = st.tabs([
        f"Manual Logos ({len(manual_samples)})",
        f"Add Objects ({len(st.session_state['add_layers'])})",
        f"Auto Rules ({len(st.session_state['remove_rules'])})",
    ])

    # ======================= TAB 1: BOX LOGOS -> BUILD TABLE =======================
    with tab_manual:
        st.markdown("#### Step 1 — Box Your Logos")
        st.caption(
            "Click **2 opposite corners** on the preview for each logo. "
            "If a logo jumps outside its nearby 9× area, just box it at the new position too."
        )

        with st.expander("Defaults for Next Boxed Logo", expanded=False):
            dc1, dc2 = st.columns(2)
            new_logo_name = dc1.text_input("Next Label", value="", placeholder="e.g. Corner Logo")
            new_remove_mode = dc2.selectbox(
                "When to Remove",
                ["match_box", "always_box"],
                format_func=lambda m: "Only when matched" if m == "match_box" else "Always remove box",
            )
            dc3, dc4 = st.columns(2)
            new_mask_mode = dc3.selectbox(
                "Mask Shape",
                ["auto_silhouette", "box"],
                format_func=lambda m: "Auto Logo Edges" if m == "auto_silhouette" else "Full Box",
            )
            new_thresh = dc4.slider("Match %", 0.35, 0.95, 0.70, 0.02, key="nm_thr")
            new_edge_diff = st.slider("Edge Sensitivity", 8, 60, 22, key="nm_ed")

        pending = st.session_state.get("pending_corner")
        if pending is not None:
            p_c1, p_c2 = st.columns([2.2, 1.0])
            p_c1.warning(f"Corner 1 set on **frame {pending['frame']}** at `({pending['x']}, {pending['y']})`. Click opposite corner.")
            if p_c2.button("Cancel Box", use_container_width=True, key="cancel_box_btn"):
                st.session_state["pending_corner"] = None
                st.rerun()

        if not manual_samples:
            st.caption("No logos boxed yet.")
        else:
            summary_map = removal_table.get("summary", {})
            for idx_s, s in enumerate(manual_samples, start=1):
                sid = s["id"]
                crop_rgb, mask_rgb = build_sample_thumbnails(video_key, s)
                s_stat = summary_map.get(sid)
                bx1, by1, bx2, by2 = [int(v) for v in s["box"]]
                rm_mode = s.get("remove_mode", "match_box")
                with st.container(border=True):
                    top1, top2, top3 = st.columns([2.2, 1.0, 0.7])
                    new_en = top1.checkbox(
                        f"**#{idx_s} {s['name']}**",
                        value=bool(s.get("enabled", True)),
                        key=f"ms_en_{sid}",
                    )
                    if new_en != bool(s.get("enabled", True)):
                        update_manual_sample(video_key, sid, enabled=new_en)
                        st.rerun()
                    if top2.button(f"Go f{s['source_frame']}", key=f"ms_go_{sid}", use_container_width=True):
                        st.session_state["pending_jump_frame"] = s["source_frame"]
                        st.rerun()
                    if top3.button("Del", key=f"ms_del_{sid}", use_container_width=True):
                        delete_manual_sample(video_key, sid)
                        st.rerun()

                    tc1, tc2, tc3 = st.columns([0.95, 0.95, 2.1])
                    if crop_rgb is not None:
                        tc1.image(crop_rgb, caption="Crop", width=80)
                    if mask_rgb is not None:
                        tc2.image(mask_rgb, caption="Mask", width=80)
                    mode_lbl = "Always Box" if rm_mode == "always_box" else f"Match ≥{int(round(float(s.get('threshold', 0.70))*100))}%"
                    info_md = (
                        f"**Box:** `({bx1},{by1})–({bx2},{by2})` (`{s['width']}×{s['height']} px`)  \n"
                        f"**Mode:** `{mode_lbl}` | **Frame:** `{s['source_frame']}`"
                    )
                    if s_stat:
                        info_md += f"  \n**In Table:** `{s_stat.get('frames_matched', 0)}/{total_frames}` frames"
                    tc3.markdown(info_md)
                    if s_stat and s_stat.get("sample_frames"):
                        if tc3.button("Jump to Match", key=f"ms_jm_{sid}"):
                            st.session_state["pending_jump_frame"] = s_stat["sample_frames"][0]
                            st.rerun()

                    with st.expander("Edit Logo Mode / Match %", expanded=False):
                        m1, m2 = st.columns(2)
                        edit_rm = m1.selectbox(
                            "When to Remove",
                            ["match_box", "always_box"],
                            index=0 if rm_mode == "match_box" else 1,
                            format_func=lambda m: "Only when matched" if m == "match_box" else "Always remove box",
                            key=f"ms_rm_{sid}",
                        )
                        edit_mode = m2.selectbox(
                            "Mask Shape",
                            ["auto_silhouette", "box"],
                            index=0 if s.get("mask_mode") == "auto_silhouette" else 1,
                            format_func=lambda m: "Auto Logo Edges" if m == "auto_silhouette" else "Full Box",
                            key=f"ms_mm_{sid}",
                        )
                        e1, e2 = st.columns(2)
                        edit_thr = e1.slider("Match %", 0.30, 0.95, float(s.get("threshold", 0.70)), 0.02, key=f"ms_th_{sid}")
                        edit_ed = e2.slider("Edge Sens.", 8, 60, int(s.get("edge_diff", 22)), key=f"ms_ed_{sid}")
                        if st.button("Save Settings", key=f"ms_sv_{sid}", use_container_width=True):
                            update_manual_sample(
                                video_key, sid,
                                remove_mode=edit_rm,
                                mask_mode=edit_mode,
                                threshold=float(edit_thr),
                                edge_diff=int(edit_ed),
                            )
                            st.rerun()

        st.divider()
        st.markdown("#### Step 2 — Build Removal Table")
        enabled_logos = sum(1 for s in manual_samples if s.get("enabled", True))
        scan_mode_choice = st.radio(
            "Search Area Around Each Box",
            ["nearby_9x", "fixed_position"],
            index=0,
            format_func=lambda m: (
                "Nearby Search (9× area / 3×3 box — recommended)"
                if m == "nearby_9x"
                else "Fixed Position Only (exact 1× box)"
            ),
        )
        has_auto_rules = len(st.session_state["remove_rules"]) > 0
        activate_auto = st.checkbox(
            "Activate Auto Rules during scan" + ("" if has_auto_rules else " (OFF)"),
            value=False,
            disabled=not has_auto_rules,
        )

        btn_lbl = (
            f"Step 2: Build Removal Table ({enabled_logos} logo{'s' if enabled_logos != 1 else ''}"
            + (" + Auto)" if (activate_auto and has_auto_rules) else " only)")
        )
        if st.button(
            btn_lbl,
            type="primary",
            use_container_width=True,
            key="build_table_btn",
            disabled=(job_active or (enabled_logos == 0 and not (activate_auto and has_auto_rules))),
        ):
            st.session_state["show_saved_data"] = True
            launch_job(video_key, {
                "task": "scan_manual_samples",
                "video_key": video_key,
                "video_path": video_path,
                "scan_mode": scan_mode_choice,
                "activate_auto": activate_auto,
                "remove_rules": st.session_state["remove_rules"],
            })
            st.rerun()

        rc1, rc2 = st.columns(2)
        if rc1.button("Reset All Frames (Keep Logos)", use_container_width=True, disabled=job_active, key="reset_frames_tab"):
            reset_all_frames(video_key, keep_picked_logos=True, clear_rendered=True, clear_status=True)
            clear_removal_table(video_key)
            st.session_state["show_saved_data"] = False
            st.session_state["pending_corner"] = None
            st.toast("Cleared Removal Table & all frame masks. Kept your boxed logos.")
            st.rerun()
        if rc2.button("Reset Everything", use_container_width=True, disabled=job_active, key="reset_all_tab"):
            reset_all_frames(video_key, keep_picked_logos=False, clear_rendered=True, clear_status=True)
            clear_removal_table(video_key)
            st.session_state["show_saved_data"] = False
            st.session_state["pending_corner"] = None
            st.toast("Cleared Removal Table, boxed logos, and rendered frames.")
            st.rerun()

        st.caption(
            f"Table: **{table_frames_count}/{total_frames}** frames (`{active_source}`) | "
            f"Rendered JPEGs: **{disk_rendered_count}/{total_frames}**"
        )

    # ======================= TAB 2: ADD OBJECTS & SFX =======================
    with tab_add:
        st.markdown("#### Add Dynamic Object Layers")
        with st.container(border=True):
            a_name = st.text_input("Layer Name", value=f"Object {len(st.session_state['add_layers']) + 1}")
            a_src = st.radio("Source", ["Built-in Shape", "Upload Image"], horizontal=True, key="a_src")
            ov_bgra = None
            if a_src == "Built-in Shape":
                c1, c2 = st.columns(2)
                sh = c1.selectbox("Shape", ["Star", "Circle", "Square", "Triangle"], key="a_sh")
                col = c2.color_picker("Color", "#00E5FF", key="a_col")
                ov_bgra = create_shape_bgra(sh, col, size=220)
            else:
                up = st.file_uploader("Upload PNG/JPG overlay", type=["png", "jpg", "jpeg", "webp"], key="a_up")
                if up:
                    ov_bgra = load_image_as_bgra(Image.open(up))
            if st.button("+ Add Layer", use_container_width=True, disabled=(ov_bgra is None), key="add_layer_btn"):
                idx = len(st.session_state["add_layers"])
                dx = round(min(0.85, 0.20 + 0.18 * (idx % 4)), 2)
                dy = round(min(0.85, 0.25 + 0.20 * (idx // 4)), 2)
                new_layer = AddLayer(
                    layer_id=str(uuid.uuid4())[:8], name=a_name, overlay_bgra=ov_bgra,
                    start_frame=0, end_frame=total_frames - 1,
                    start_x_pct=dx, end_x_pct=min(0.92, dx + 0.15),
                    start_y_pct=dy, end_y_pct=dy,
                )
                st.session_state["add_layers"].append(new_layer)
                st.session_state["selected_add_id"] = new_layer.layer_id
                st.rerun()

        if st.session_state["add_layers"]:
            for i, layer in enumerate(st.session_state["add_layers"]):
                is_open = layer.layer_id == st.session_state.get("selected_add_id")
                with st.expander(f"#{i + 1} {layer.name}", expanded=is_open):
                    t1, t2, t3 = st.columns([2, 1, 1])
                    layer.enabled = t1.checkbox("Visible", value=layer.enabled, key=f"en_{layer.layer_id}")
                    if t2.button("Select", key=f"sel_{layer.layer_id}"):
                        st.session_state["selected_add_id"] = layer.layer_id
                        st.rerun()
                    if t3.button("Del", key=f"del_a_{layer.layer_id}"):
                        st.session_state["add_layers"].pop(i)
                        st.rerun()
                    layer.start_frame, layer.end_frame = st.slider("Active Frames", 0, total_frames - 1, (layer.start_frame, layer.end_frame), key=f"fr_{layer.layer_id}")
                    c1, c2 = st.columns(2)
                    layer.start_x_pct = c1.slider("Start X", 0.0, 1.0, float(layer.start_x_pct), 0.01, key=f"sx_{layer.layer_id}")
                    layer.start_y_pct = c2.slider("Start Y", 0.0, 1.0, float(layer.start_y_pct), 0.01, key=f"sy_{layer.layer_id}")
                    c3, c4 = st.columns(2)
                    layer.end_x_pct = c3.slider("End X", 0.0, 1.0, float(layer.end_x_pct), 0.01, key=f"ex_{layer.layer_id}")
                    layer.end_y_pct = c4.slider("End Y", 0.0, 1.0, float(layer.end_y_pct), 0.01, key=f"ey_{layer.layer_id}")
                    c5, c6 = st.columns(2)
                    layer.start_scale = c5.slider("Start Scale", 0.05, 3.0, float(layer.start_scale), 0.05, key=f"ss_{layer.layer_id}")
                    layer.end_scale = c6.slider("End Scale", 0.05, 3.0, float(layer.end_scale), 0.05, key=f"es_{layer.layer_id}")
                    c7, c8 = st.columns(2)
                    layer.start_angle = float(c7.slider("Start Angle", -360, 360, int(layer.start_angle), key=f"sa_{layer.layer_id}"))
                    layer.end_angle = float(c8.slider("End Angle", -360, 360, int(layer.end_angle), key=f"ea_{layer.layer_id}"))
                    sfx_choices = ["None", "Sparkle Chime", "Whoosh", "Pop", "Upload Custom SFX"]
                    layer.sfx_mode = st.selectbox("SFX", sfx_choices, index=sfx_choices.index(layer.sfx_mode) if layer.sfx_mode in sfx_choices else 0, key=f"sfx_m_{layer.layer_id}")
                    if layer.sfx_mode in ("Sparkle Chime", "Whoosh", "Pop"):
                        layer.sfx_path = get_builtin_sfx_path(layer.sfx_mode)
                    elif layer.sfx_mode == "Upload Custom SFX":
                        up_sfx = st.file_uploader("Upload SFX", type=["wav", "mp3", "m4a", "ogg"], key=f"sfx_up_{layer.layer_id}")
                        if up_sfx is not None and st.session_state.get(f"sfx_fn_{layer.layer_id}") != up_sfx.name:
                            ext = os.path.splitext(up_sfx.name)[1] or ".wav"
                            stmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
                            stmp.write(up_sfx.read())
                            stmp.close()
                            layer.sfx_path = stmp.name
                            st.session_state[f"sfx_fn_{layer.layer_id}"] = up_sfx.name
                    else:
                        layer.sfx_path = None
                    if layer.sfx_mode != "None" and layer.sfx_path and os.path.exists(layer.sfx_path):
                        s1, s2 = st.columns(2)
                        layer.sfx_volume = s1.slider("SFX Vol", 0.1, 2.0, float(layer.sfx_volume), 0.05, key=f"sfx_v_{layer.layer_id}")
                        layer.sfx_offset_sec = s2.slider("Offset (s)", -1.0, 2.0, float(layer.sfx_offset_sec), 0.05, key=f"sfx_o_{layer.layer_id}")

    # ======================= TAB 3: OPTIONAL AUTO RULES (OFF BY DEFAULT) =======================
    with tab_auto:
        st.caption("Inactive unless you check **Activate Auto Rules during scan** in Step 2 or click the button below.")
        rule_type = st.selectbox(
            "Detection Type",
            [
                "Graphic / Shape / Logo (Multi-Scale)",
                "Color Structure (Any Size/Angle)",
                "Real-World AI Object (YOLO-World)",
            ],
        )
        with st.container(border=True):
            r_name = st.text_input("Rule Label", value="Target Object", key="new_r_name")
            r_frames = st.slider("Active Frames", 0, total_frames - 1, (0, total_frames - 1), key="new_r_frames")

            if rule_type.startswith("Graphic"):
                src = st.radio("Template Source", ["Built-in Shape", "Upload Image"], horizontal=True, key="r_src")
                tmpl_bgra = None
                if src == "Built-in Shape":
                    c1, c2 = st.columns(2)
                    sh = c1.selectbox("Shape", ["Star", "Circle", "Square", "Triangle"], key="r_sh")
                    col = c2.color_picker("Color", "#FFD700", key="r_col")
                    tmpl_bgra = create_shape_bgra(sh, col, size=180)
                else:
                    up = st.file_uploader("Upload template (PNG/JPG)", type=["png", "jpg", "jpeg"], key="r_up")
                    if up:
                        tmpl_bgra = load_image_as_bgra(Image.open(up))
                c1, c2, c3 = st.columns(3)
                min_s = c1.number_input("Min Scale", 0.05, 2.0, 0.15, 0.05)
                max_s = c2.number_input("Max Scale", 0.10, 3.0, 1.20, 0.05)
                rot_steps = c3.selectbox("Rotations", [1, 4, 8, 12], index=0)
                c4, c5 = st.columns(2)
                thresh = c4.slider("Match Threshold", 0.35, 0.95, 0.68, 0.02)
                max_inst = c5.slider("Max / Frame", 1, 50, 20)
                if st.button("+ Add Template Rule", use_container_width=True, disabled=(tmpl_bgra is None), key="add_tmpl_rule"):
                    st.session_state["remove_rules"].append(
                        TemplateRemoveRule(
                            rule_id=str(uuid.uuid4())[:8], name=r_name, template_bgra=tmpl_bgra,
                            start_frame=r_frames[0], end_frame=r_frames[1],
                            min_scale=float(min_s), max_scale=max(float(min_s) + 0.05, float(max_s)),
                            rotation_steps=int(rot_steps), threshold=float(thresh), max_instances=int(max_inst),
                        )
                    )
                    st.rerun()

            elif rule_type.startswith("Color"):
                c1, c2 = st.columns(2)
                target_hex = c1.color_picker("Target Color", "#FFD700", key="c_hex")
                min_a = c2.number_input("Min Area (px²)", 10, 10000, 50, 10)
                c3, c4, c5 = st.columns(3)
                h_tol = c3.slider("Hue Tol", 1, 45, 14)
                s_tol = c4.slider("Sat Tol", 10, 150, 75)
                v_tol = c5.slider("Val Tol", 10, 150, 75)
                if st.button("+ Add Color Rule", use_container_width=True, key="add_col_rule"):
                    st.session_state["remove_rules"].append(
                        ColorRemoveRule(
                            rule_id=str(uuid.uuid4())[:8], name=r_name, hex_color=target_hex,
                            start_frame=r_frames[0], end_frame=r_frames[1],
                            hue_tol=h_tol, sat_tol=s_tol, val_tol=v_tol, min_area=int(min_a),
                        )
                    )
                    st.rerun()

            else:
                if not is_ultralytics_available():
                    st.warning("Install `ultralytics` in your venv to enable AI detection.")
                prompts_text = st.text_input("Objects to detect (comma-separated)", value="person, car, logo, cup")
                c1, c2 = st.columns(2)
                conf = c1.slider("AI Confidence", 0.10, 0.90, 0.30, 0.05)
                imgsz = c2.selectbox("YOLO Size", [320, 416, 640], index=1)
                c3, c4 = st.columns(2)
                stride = c3.selectbox("Detect Every N Frames", [1, 2, 3, 5], index=1)
                use_sam2 = c4.checkbox("Use SAM 2 During Scan (slow)", value=False)
                dev_choices = ["auto", "cpu"] + (["xpu"] if dev_rep["xpu"] else []) + (["cuda"] if dev_rep["cuda"] else [])
                dev_pref = st.selectbox("Compute Device", dev_choices, index=0)
                if st.button("+ Add AI Rule", use_container_width=True, disabled=not is_ultralytics_available(), key="add_ai_rule"):
                    prompts = [p.strip() for p in prompts_text.split(",") if p.strip()]
                    st.session_state["remove_rules"].append(
                        AIRemoveRule(
                            rule_id=str(uuid.uuid4())[:8], name=r_name, prompts=prompts,
                            start_frame=r_frames[0], end_frame=r_frames[1],
                            confidence=conf, use_sam2=use_sam2, imgsz=int(imgsz),
                            detect_every_n=int(stride), device_pref=dev_pref,
                        )
                    )
                    st.rerun()

        if st.session_state["remove_rules"]:
            for i, rule in enumerate(st.session_state["remove_rules"]):
                rc1, rc2 = st.columns([4, 1])
                rc1.write(f"{i + 1}. **{rule.name}** (`{type(rule).__name__.replace('RemoveRule', '')}`, {rule.start_frame}-{rule.end_frame})")
                if rc2.button("Del", key=f"del_r_{rule.rule_id}"):
                    st.session_state["remove_rules"].pop(i)
                    st.rerun()

        if st.button("Run Auto Rules Only (Fresh)", use_container_width=True, disabled=(not has_auto_rules or job_active), key="run_auto_only_btn"):
            st.session_state["show_saved_data"] = True
            launch_job(video_key, {
                "task": "scan_masks",
                "video_key": video_key,
                "video_path": video_path,
                "remove_rules": st.session_state["remove_rules"],
                "resume": False,
            })
            st.rerun()


# ---------------------------------------------------------------------------
# Right Column: Preview Canvas, Exact Box Checklist & Fast ROI Step 3
# ---------------------------------------------------------------------------
with col_view:
    st.subheader("Preview & Step 3 Export")

    v1, v2, v3 = st.columns([1.15, 1.5, 0.85])
    preview_style = v1.selectbox("Preview Mode", ["Mask Overlay (Instant)", "Inpainted Result (ROI-Live)"])
    click_options = [
        "Step 1: Box Logo (2 Clicks)",
        "Toggle Logo Box On/Off",
        "Set Add Start X/Y",
        "Set Add End X/Y",
        "Off",
    ]
    click_mode = v2.selectbox("Click Action", click_options, index=4 if not HAS_CLICK_PICKER else 0)
    preview_width = v3.slider("Width (px)", 320, 1000, 520, 20)

    b1, b2 = st.columns(2)
    show_boxes = b1.checkbox("Show Boxes & Labels", value=True)
    show_9x_zone = b2.checkbox("Show 9× Nearby Search Area", value=(scan_mode_choice == "nearby_9x"))

    preview_idx = st.slider("Scrub Frame", 0, total_frames - 1, key="preview_idx")

    frame_cache_key = (video_path, int(preview_idx))
    if st.session_state.get("cached_frame_key") != frame_cache_key:
        st.session_state["cached_frame_bgr"] = read_single_frame(video_path, int(preview_idx))
        st.session_state["cached_frame_key"] = frame_cache_key
    raw_frame = st.session_state.get("cached_frame_bgr")

    if raw_frame is not None:
        raw_h, raw_w = raw_frame.shape[:2]
        logo_items = get_frame_logo_items(video_key, preview_idx, manual_samples, removal_table) if (is_table_mode and show_saved) else []

        if preview_style.startswith("Mask"):
            if is_table_mode and show_saved:
                disp_bgr = draw_table_logo_overlay(
                    raw_frame,
                    logo_items=logo_items,
                    assets=sample_assets,
                    pending_corner=st.session_state.get("pending_corner"),
                    frame_idx=preview_idx,
                    show_boxes=show_boxes,
                    show_search_zone=show_9x_zone,
                )
            elif show_saved and disk_mask_count > 0:
                active_mask = load_mask(paths["masks"], preview_idx)
                objects = extract_selectable_objects(video_key, preview_idx)
                disp_bgr = draw_selectable_overlay(raw_frame, objects, active_mask, show_labels=show_boxes)
                disp_bgr = draw_pending_and_sample_guides(
                    disp_bgr, preview_idx, samples=manual_samples,
                    pending_corner=st.session_state.get("pending_corner"),
                    show_search_zone=show_9x_zone,
                )
            else:
                disp_bgr = draw_pending_and_sample_guides(
                    raw_frame, preview_idx, samples=manual_samples,
                    pending_corner=st.session_state.get("pending_corner"),
                    show_search_zone=show_9x_zone,
                )
            if st.session_state["add_layers"]:
                disp_bgr = process_single_frame(
                    disp_bgr, preview_idx, remove_rules=[], inpaint_cfg=inpaint_cfg,
                    add_layers=st.session_state["add_layers"], show_removal_debug=False,
                    show_add_guides=True, selected_add_id=st.session_state.get("selected_add_id"),
                )
        else:
            bg_plate = cv2.imread(paths["bg_plate"]) if (inpaint_method.startswith("Temporal") and os.path.exists(paths["bg_plate"])) else None
            if is_table_mode and show_saved:
                box_entries = get_active_boxes_for_frame(video_key, preview_idx, manual_samples, removal_table, sample_assets)
                base_out = inpaint_removal_boxes(raw_frame, box_entries, inpaint_cfg, bg_plate=bg_plate) if box_entries else raw_frame.copy()
            elif show_saved and disk_mask_count > 0:
                active_mask = load_mask(paths["masks"], preview_idx)
                base_out = inpaint_and_blend(raw_frame, active_mask, inpaint_cfg, bg_plate=bg_plate) if active_mask is not None else raw_frame.copy()
            else:
                base_out = raw_frame.copy()

            disp_bgr = process_single_frame(
                base_out, preview_idx, remove_rules=[], inpaint_cfg=inpaint_cfg,
                add_layers=st.session_state["add_layers"], show_removal_debug=False, show_add_guides=False,
            )
            disp_bgr = draw_pending_and_sample_guides(
                disp_bgr, preview_idx, samples=[], pending_corner=st.session_state.get("pending_corner"),
            )

        if is_table_mode and show_saved:
            on_cnt = sum(1 for it in logo_items if it["selected"])
            st.caption(f"Frame **{preview_idx}** | Table Mode (`{active_source}`): **{on_cnt} of {len(logo_items)}** logos set to REMOVE")
        elif show_saved and disk_mask_count > 0:
            st.caption(f"Frame **{preview_idx}** | Showing `{active_source}` masks")
        else:
            st.caption(f"Frame **{preview_idx}** | Clean preview (no scan loaded)")

        pil_preview = Image.fromarray(cv2.cvtColor(disp_bgr, cv2.COLOR_BGR2RGB))
        if click_mode != "Off" and HAS_CLICK_PICKER:
            display_w = int(preview_width)
            display_h = max(1, int(round(pil_preview.height * (display_w / pil_preview.width))))
            canvas_key = f"click_{video_key}_{preview_idx}_{st.session_state['click_nonce']}"
            coords = streamlit_image_coordinates(pil_preview.resize((display_w, display_h)), key=canvas_key)
            if coords is not None:
                px = max(0, min(raw_w - 1, int(round((coords["x"] / display_w) * raw_w))))
                py = max(0, min(raw_h - 1, int(round((coords["y"] / display_h) * raw_h))))
                st.session_state["click_nonce"] += 1

                if click_mode.startswith("Step 1: Box Logo"):
                    pending = st.session_state.get("pending_corner")
                    if pending is None or int(pending["frame"]) != int(preview_idx):
                        st.session_state["pending_corner"] = {"frame": int(preview_idx), "x": px, "y": py}
                        st.rerun()
                    else:
                        if abs(px - pending["x"]) >= 6 and abs(py - pending["y"]) >= 6:
                            add_manual_sample(
                                video_key=video_key,
                                frame_bgr=raw_frame,
                                source_frame=int(preview_idx),
                                x1=int(pending["x"]),
                                y1=int(pending["y"]),
                                x2=px,
                                y2=py,
                                name=new_logo_name,
                                mask_mode=new_mask_mode,
                                edge_diff=int(new_edge_diff),
                                remove_mode=new_remove_mode,
                                threshold=float(new_thresh),
                            )
                        st.session_state["pending_corner"] = None
                        st.rerun()
                elif click_mode.startswith("Toggle Logo Box") and show_saved:
                    if is_table_mode:
                        toggle_table_logo_at_click(video_key, preview_idx, px, py, manual_samples, removal_table)
                    else:
                        toggle_object_at_click(video_key, preview_idx, raw_frame, px, py, use_sam2=False)
                    st.rerun()
                elif click_mode.startswith("Set Add") and st.session_state["add_layers"]:
                    nx, ny = round(px / raw_w, 3), round(py / raw_h, 3)
                    sel_id = st.session_state.get("selected_add_id") or st.session_state["add_layers"][0].layer_id
                    for lyr in st.session_state["add_layers"]:
                        if lyr.layer_id == sel_id:
                            if "Start" in click_mode:
                                lyr.start_x_pct, lyr.start_y_pct = nx, ny
                            else:
                                lyr.end_x_pct, lyr.end_y_pct = nx, ny
                    st.rerun()
        else:
            st.image(pil_preview, width=int(preview_width))

        # --- EXACT N-LOGO CHECKLIST FROM REMOVAL TABLE ---
        if is_table_mode and show_saved and logo_items:
            with st.container(border=True):
                h1, h2, h3, h4 = st.columns([2.2, 1.0, 1.0, 1.1])
                h1.markdown(f"**Removal Table on Frame {preview_idx}** *(checked = REMOVE)*")
                all_ids = [it["sample_id"] for it in logo_items]
                if h2.button("Remove All", use_container_width=True, key=f"ra_{video_key}_{preview_idx}"):
                    set_all_frame_logo_overrides(video_key, preview_idx, all_ids, True)
                    st.rerun()
                if h3.button("Skip All", use_container_width=True, key=f"sk_{video_key}_{preview_idx}"):
                    set_all_frame_logo_overrides(video_key, preview_idx, all_ids, False)
                    st.rerun()
                if h4.button("Reset Frame", use_container_width=True, key=f"rf_{video_key}_{preview_idx}"):
                    clear_frame_logo_overrides(video_key, preview_idx)
                    st.rerun()

                for it in logo_items:
                    x1, y1, x2, y2 = it["box"]
                    if not it["scanned"]:
                        sc_txt = "not in table — re-run Step 2"
                    elif it["remove_mode"] == "always_box":
                        sc_txt = f"Always Box (sim {int(round((it['score'] or 0)*100))}%)"
                    else:
                        sc_txt = f"Match {int(round((it['score'] or 0)*100))}%"
                    ovr_txt = " · *edited*" if it["overridden"] else ""
                    lbl = f"**#{it['num']} {it['name']}** — `({x1},{y1})–({x2},{y2})` · {sc_txt}{ovr_txt}"
                    ck = f"fl_{video_key}_{preview_idx}_{it['sample_id']}_{int(it['selected'])}"
                    nv = st.checkbox(lbl, value=it["selected"], key=ck)
                    if nv != it["selected"]:
                        set_frame_logo_override(video_key, preview_idx, it["sample_id"], nv)
                        st.rerun()

        elif show_saved and disk_mask_count > 0 and not is_table_mode:
            objects = extract_selectable_objects(video_key, preview_idx)
            with st.expander(f"Fine-Tune Auto Detections on Frame {preview_idx} ({len(objects)})", expanded=False):
                if objects:
                    h1, h2 = st.columns(2)
                    if h1.button("Select All", use_container_width=True, key=f"sa_{video_key}_{preview_idx}"):
                        set_all_objects_selected(video_key, preview_idx, objects, True)
                        rebuild_frame_mask_from_base(video_key, preview_idx, raw_frame, use_sam2=False)
                        st.rerun()
                    if h2.button("Unselect All", use_container_width=True, key=f"ua_{video_key}_{preview_idx}"):
                        set_all_objects_selected(video_key, preview_idx, objects, False)
                        rebuild_frame_mask_from_base(video_key, preview_idx, raw_frame, use_sam2=False)
                        st.rerun()
                    cols = st.columns(2)
                    for i, obj in enumerate(objects[:40]):
                        col = cols[i % 2]
                        ck = f"chk_{video_key}_{preview_idx}_{obj['uid']}_{int(obj['selected'])}"
                        nv = col.checkbox(obj["label"], value=obj["selected"], key=ck)
                        if nv != obj["selected"]:
                            set_object_selected(video_key, preview_idx, obj["uid"], obj["kind"], nv)
                            rebuild_frame_mask_from_base(video_key, preview_idx, raw_frame, use_sam2=False)
                            st.rerun()
                frame_pts = get_frame_points(paths["corrections"], preview_idx)
                fc1, fc2 = st.columns(2)
                if fc1.button("Undo Last Click", use_container_width=True, disabled=(len(frame_pts) == 0), key=f"ulc_{preview_idx}"):
                    undo_frame_point(paths["corrections"], preview_idx)
                    rebuild_frame_mask_from_base(video_key, preview_idx, raw_frame, use_sam2=False)
                    st.rerun()
                if fc2.button("Reset Frame Fixes", use_container_width=True, key=f"rff_{preview_idx}"):
                    clear_frame_points(paths["corrections"], preview_idx)
                    rebuild_frame_mask_from_base(video_key, preview_idx, raw_frame, use_sam2=False)
                    st.rerun()

        # ======================= STEP 3: FAST ROI GENERATE =======================
        st.divider()
        st.subheader("Step 3 — Generate Final MP4 (Fast ROI Removal)")
        active_sfx = collect_sfx_from_layers(st.session_state["add_layers"], info["fps"])
        has_removals_ready = is_table_mode or (disk_mask_count > 0)
        rem_label = (
            f"Apply Removal Table ({table_frames_count} frames indexed, ROI-only)"
            if is_table_mode
            else f"Apply saved frame masks ({disk_mask_count}/{total_frames} frames)"
        )
        apply_removals = st.checkbox(
            rem_label,
            value=(show_saved and has_removals_ready),
            disabled=not has_removals_ready,
        )
        g1, g2 = st.columns(2)
        if g1.button(
            "Step 3: Generate / Resume MP4",
            type="primary",
            use_container_width=True,
            key="gen_resume_mp4",
            disabled=(job_active or (not apply_removals and not st.session_state["add_layers"])),
        ):
            launch_job(video_key, {
                "task": "render",
                "video_key": video_key,
                "video_path": video_path,
                "inpaint_cfg": inpaint_cfg,
                "add_layers": st.session_state["add_layers"],
                "audio_cfg": audio_cfg,
                "sfx_events": active_sfx,
                "apply_removals": apply_removals,
                "use_removal_table": is_table_mode,
                "resume": True,
            })
            st.rerun()
        if g2.button(
            "Fresh Render From Frame 0",
            use_container_width=True,
            key="gen_fresh_mp4",
            disabled=(job_active or (not apply_removals and not st.session_state["add_layers"])),
        ):
            for fname in os.listdir(paths["edited_frames"]):
                try:
                    os.remove(os.path.join(paths["edited_frames"], fname))
                except OSError:
                    pass
            launch_job(video_key, {
                "task": "render",
                "video_key": video_key,
                "video_path": video_path,
                "inpaint_cfg": inpaint_cfg,
                "add_layers": st.session_state["add_layers"],
                "audio_cfg": audio_cfg,
                "sfx_events": active_sfx,
                "apply_removals": apply_removals,
                "use_removal_table": is_table_mode,
                "resume": False,
            })
            st.rerun()

    out_path = paths["output_mp4"]
    if os.path.exists(out_path) and os.path.getsize(out_path) > 1000:
        st.subheader("Final Rendered Video")
        st.video(out_path)
        with open(out_path, "rb") as f:
            st.download_button("Download Edited MP4", f, file_name="edited_video.mp4", mime="video/mp4", use_container_width=True, key="dl_mp4_btn")
