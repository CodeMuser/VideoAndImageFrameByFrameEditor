import os
import tempfile
import uuid

import cv2
import streamlit as st
from PIL import Image

from detectors import (
    AIRemoveRule,
    ColorRemoveRule,
    TemplateRemoveRule,
    is_ultralytics_available,
)
from engine import (
    AddLayer,
    create_shape_bgra,
    generate_multi_star_demo_video,
    get_video_info,
    load_image_as_bgra,
    process_single_frame,
    read_single_frame,
    render_video,
)
from inpainter import (
    InpaintConfig,
    build_temporal_background_plate,
    is_lama_available,
)

try:
    from streamlit_image_coordinates import streamlit_image_coordinates
    HAS_CLICK_PICKER = True
except ImportError:
    HAS_CLICK_PICKER = False

st.set_page_config(page_title="Multi-Object Dynamic Video Editor", layout="wide")
st.title("Multi-Object Dynamic Video Editor")

# Initialize persistent layer stacks
st.session_state.setdefault("add_layers", [])
st.session_state.setdefault("remove_rules", [])
st.session_state.setdefault("bg_plate", None)

# ---------------------------------------------------------------------------
# Sidebar: Video Input & Background Blending Settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("1. Input Video")
    uploaded_video = st.file_uploader("Upload MP4 / MOV / AVI", type=["mp4", "mov", "avi", "mkv"])

    if uploaded_video is not None and st.session_state.get("video_name") != uploaded_video.name:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp.write(uploaded_video.read())
        tmp.close()
        st.session_state["video_path"] = tmp.name
        st.session_state["video_name"] = uploaded_video.name
        st.session_state["bg_plate"] = None
        st.session_state.pop("output_path", None)

    if st.button("Generate Multi-Star Demo Video", use_container_width=True):
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp.close()
        generate_multi_star_demo_video(tmp.name)
        st.session_state["video_path"] = tmp.name
        st.session_state["video_name"] = "multi_star_demo.mp4"
        st.session_state["bg_plate"] = None
        st.session_state.pop("output_path", None)

    st.divider()
    st.header("2. Background Mixing Engine")
    inpaint_options = ["OpenCV TELEA (Fast)", "OpenCV NS", "Temporal Background Plate (Static Camera)"]
    if is_lama_available():
        inpaint_options.insert(0, "LaMa AI (Best Quality)")
    else:
        st.caption("Tip: Install `simple-lama-inpainting` for neural LaMa background synthesis.")

    inpaint_method = st.selectbox("Reconstruction Engine", inpaint_options)
    dilate_px = st.slider("Mask Expansion (px)", 0, 25, 7)
    feather_px = st.slider("Edge Feather Blending (px)", 0, 25, 9)
    match_grain = st.checkbox("Match Local Lighting & Grain", value=True)
    use_poisson = st.checkbox("Poisson Seamless Cloning", value=False)
    preserve_audio = st.checkbox("Preserve Original Audio", value=True)

    inpaint_cfg = InpaintConfig(
        method=inpaint_method,
        dilate_px=dilate_px,
        feather_px=feather_px,
        use_poisson_blend=use_poisson,
        match_color_and_grain=match_grain,
    )

video_path = st.session_state.get("video_path")
if not video_path or not os.path.exists(video_path):
    st.info("Upload a video or click **Generate Multi-Star Demo Video** in the sidebar to start.")
    st.stop()

info = get_video_info(video_path)
total_frames = max(1, info["frame_count"])
st.sidebar.success(f"{info['width']}x{info['height']} | {info['fps']:.1f} FPS | {total_frames} frames")

# Build temporal background plate on demand
if inpaint_method.startswith("Temporal") and st.session_state["bg_plate"] is None:
    with st.spinner("Computing clean background plate from video frames..."):
        st.session_state["bg_plate"] = build_temporal_background_plate(video_path)

# ---------------------------------------------------------------------------
# Main 2-Column Workspace: Left = Multi-Layer Controls, Right = Preview/Render
# ---------------------------------------------------------------------------
col_ctrl, col_view = st.columns([1.05, 1.25], gap="large")

with col_ctrl:
    tab_rem, tab_add = st.tabs([
        f"Remove Objects ({len(st.session_state['remove_rules'])})",
        f"Add Objects ({len(st.session_state['add_layers'])})",
    ])

    # ======================= REMOVE STACK TAB =======================
    with tab_rem:
        st.markdown("#### Add a Removal Rule (Detects Multiple Small & Big Instances)")
        rule_type = st.selectbox(
            "Detection Type",
            [
                "Graphic / Shape / Logo (Multi-Scale + NMS)",
                "Color Structure (Any Size / Rotation)",
                "Real-World AI Object (YOLO-World + SAM 2)",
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
                    up = st.file_uploader("Upload object template (PNG/JPG)", type=["png", "jpg", "jpeg"], key="r_up")
                    if up:
                        tmpl_bgra = load_image_as_bgra(Image.open(up))

                c1, c2, c3 = st.columns(3)
                min_s = c1.number_input("Min Scale", 0.05, 2.0, 0.15, 0.05)
                max_s = c2.number_input("Max Scale", 0.10, 3.0, 1.20, 0.05)
                rot_steps = c3.selectbox("Rotation Search", [1, 4, 8, 12], index=0, help="1 = upright only, 8 = every 45 deg")

                c4, c5 = st.columns(2)
                thresh = c4.slider("Match Threshold", 0.35, 0.95, 0.68, 0.02)
                max_inst = c5.slider("Max Objects / Frame", 1, 50, 20)

                if st.button("+ Add Template Removal Rule", use_container_width=True, disabled=(tmpl_bgra is None)):
                    st.session_state["remove_rules"].append(
                        TemplateRemoveRule(
                            rule_id=str(uuid.uuid4())[:8],
                            name=r_name,
                            template_bgra=tmpl_bgra,
                            start_frame=r_frames[0],
                            end_frame=r_frames[1],
                            min_scale=float(min_s),
                            max_scale=max(float(min_s) + 0.05, float(max_s)),
                            rotation_steps=int(rot_steps),
                            threshold=float(thresh),
                            max_instances=int(max_inst),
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

                if st.button("+ Add Color Removal Rule", use_container_width=True):
                    st.session_state["remove_rules"].append(
                        ColorRemoveRule(
                            rule_id=str(uuid.uuid4())[:8],
                            name=r_name,
                            hex_color=target_hex,
                            start_frame=r_frames[0],
                            end_frame=r_frames[1],
                            hue_tol=h_tol,
                            sat_tol=s_tol,
                            val_tol=v_tol,
                            min_area=int(min_a),
                        )
                    )
                    st.rerun()

            else:  # Real-World AI Object
                if not is_ultralytics_available():
                    st.warning("Run `pip install ultralytics` in your VS Code terminal to enable AI object detection.")
                prompts_text = st.text_input(
                    "Objects to detect & remove (comma-separated)",
                    value="person, car, logo, cup",
                )
                c1, c2 = st.columns(2)
                conf = c1.slider("AI Confidence", 0.10, 0.90, 0.25, 0.05)
                use_sam2 = c2.checkbox("Refine with SAM 2 pixel masks", value=True)

                if st.button(
                    "+ Add AI Removal Rule",
                    use_container_width=True,
                    disabled=not is_ultralytics_available(),
                ):
                    prompts = [p.strip() for p in prompts_text.split(",") if p.strip()]
                    st.session_state["remove_rules"].append(
                        AIRemoveRule(
                            rule_id=str(uuid.uuid4())[:8],
                            name=r_name,
                            prompts=prompts,
                            start_frame=r_frames[0],
                            end_frame=r_frames[1],
                            confidence=conf,
                            use_sam2=use_sam2,
                        )
                    )
                    st.rerun()

        # List Active Removal Rules
        if st.session_state["remove_rules"]:
            st.markdown("#### Active Removal Stack")
            for i, rule in enumerate(st.session_state["remove_rules"]):
                rc1, rc2 = st.columns([4, 1])
                kind = type(rule).__name__.replace("RemoveRule", "")
                rc1.write(f"**{i + 1}. {rule.name}** (`{kind}`, frames {rule.start_frame}-{rule.end_frame})")
                if rc2.button("Delete", key=f"del_r_{rule.rule_id}"):
                    st.session_state["remove_rules"].pop(i)
                    st.rerun()

    # ======================= ADD STACK TAB =======================
    with tab_add:
        st.markdown("#### Add a New Dynamic Object Layer")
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

            if st.button("+ Add Layer to Stack", use_container_width=True, disabled=(ov_bgra is None)):
                idx = len(st.session_state["add_layers"])
                # Stagger default locations so multiple layers don't stack on top of each other
                default_x = round(min(0.85, 0.20 + 0.18 * (idx % 4)), 2)
                default_y = round(min(0.85, 0.25 + 0.20 * (idx // 4)), 2)
                new_layer = AddLayer(
                    layer_id=str(uuid.uuid4())[:8],
                    name=a_name,
                    overlay_bgra=ov_bgra,
                    start_frame=0,
                    end_frame=total_frames - 1,
                    start_x_pct=default_x,
                    end_x_pct=min(0.92, default_x + 0.15),
                    start_y_pct=default_y,
                    end_y_pct=default_y,
                    start_scale=0.20,
                    end_scale=0.75,
                    start_angle=0.0,
                    end_angle=90.0,
                )
                st.session_state["add_layers"].append(new_layer)
                st.session_state["selected_add_id"] = new_layer.layer_id
                st.rerun()

        # Per-Layer Editable Location, Scale, Rotation & Frame Controls
        if st.session_state["add_layers"]:
            st.markdown("#### Edit Added Objects (Location, Size & Motion)")
            for i, layer in enumerate(st.session_state["add_layers"]):
                is_open = layer.layer_id == st.session_state.get("selected_add_id")
                with st.expander(f"#{i + 1} {layer.name}  (X:{layer.start_x_pct:.2f}→{layer.end_x_pct:.2f}, Y:{layer.start_y_pct:.2f}→{layer.end_y_pct:.2f})", expanded=is_open):
                    top1, top2, top3 = st.columns([2, 1, 1])
                    layer.enabled = top1.checkbox("Visible", value=layer.enabled, key=f"en_{layer.layer_id}")
                    if top2.button("Select on Preview", key=f"sel_{layer.layer_id}"):
                        st.session_state["selected_add_id"] = layer.layer_id
                        st.rerun()
                    if top3.button("Delete", key=f"del_a_{layer.layer_id}"):
                        st.session_state["add_layers"].pop(i)
                        st.rerun()

                    fr = st.slider(
                        "Active Frames",
                        0,
                        total_frames - 1,
                        (layer.start_frame, layer.end_frame),
                        key=f"fr_{layer.layer_id}",
                    )
                    layer.start_frame, layer.end_frame = fr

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

                    c9, c10 = st.columns(2)
                    layer.easing = c9.selectbox(
                        "Motion Curve",
                        ["Linear", "Ease In-Out", "Pulse (Grow & Shrink)"],
                        index=["Linear", "Ease In-Out", "Pulse (Grow & Shrink)"].index(layer.easing),
                        key=f"ea_m_{layer.layer_id}",
                    )
                    layer.opacity = c10.slider("Opacity", 0.1, 1.0, float(layer.opacity), 0.05, key=f"op_{layer.layer_id}")

# ---------------------------------------------------------------------------
# Right Column: Live Frame Scrubber, Click-to-Place & Full Render
# ---------------------------------------------------------------------------
with col_view:
    st.subheader("Live Preview & Interactive Placement")

    v1, v2, v3 = st.columns(3)
    show_debug = v1.checkbox("Show Removal Mask (Red)", value=False)
    show_guides = v2.checkbox("Show Add Locations (#)", value=True)
    click_mode = v3.selectbox(
        "Click Frame Sets:",
        ["Off", "Selected Start X/Y", "Selected End X/Y"],
        disabled=not (HAS_CLICK_PICKER and st.session_state["add_layers"]),
    )

    preview_idx = st.slider("Scrub Frame", 0, total_frames - 1, total_frames // 2)
    raw_frame = read_single_frame(video_path, preview_idx)

    if raw_frame is not None:
        edited_bgr = process_single_frame(
            raw_frame,
            preview_idx,
            remove_rules=st.session_state["remove_rules"],
            inpaint_cfg=inpaint_cfg,
            add_layers=st.session_state["add_layers"],
            bg_plate=st.session_state["bg_plate"],
            show_removal_debug=show_debug,
            show_add_guides=show_guides,
            selected_add_id=st.session_state.get("selected_add_id"),
        )
        edited_rgb = cv2.cvtColor(edited_bgr, cv2.COLOR_BGR2RGB)
        pil_preview = Image.fromarray(edited_rgb)

        if click_mode != "Off" and HAS_CLICK_PICKER:
            st.caption("Click anywhere on the frame below to move the selected Add object:")
            display_w = 680
            scale_ratio = display_w / pil_preview.width
            display_h = int(pil_preview.height * scale_ratio)
            coords = streamlit_image_coordinates(pil_preview.resize((display_w, display_h)), key="click_canvas")
            if coords is not None:
                last_click = st.session_state.get("last_click")
                if coords != last_click:
                    st.session_state["last_click"] = coords
                    nx = round(max(0.0, min(1.0, coords["x"] / display_w)), 3)
                    ny = round(max(0.0, min(1.0, coords["y"] / display_h)), 3)
                    sel_id = st.session_state.get("selected_add_id") or st.session_state["add_layers"][0].layer_id
                    for lyr in st.session_state["add_layers"]:
                        if lyr.layer_id == sel_id:
                            if "Start" in click_mode:
                                lyr.start_x_pct, lyr.start_y_pct = nx, ny
                            else:
                                lyr.end_x_pct, lyr.end_y_pct = nx, ny
                            st.rerun()
        else:
            t_ed, t_orig = st.tabs(["Edited Frame", "Original Frame"])
            t_ed.image(edited_rgb, use_container_width=True)
            t_orig.image(cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB), use_container_width=True)

        st.divider()
        if st.button("Render Full Video (All Removals + All Additions)", type="primary", use_container_width=True):
            out_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            out_tmp.close()

            pbar = st.progress(0.0, text="Rendering frames...")

            def on_progress(done, total):
                pbar.progress(done / total, text=f"Frame {done}/{total}...")

            def pipeline_fn(frame, idx):
                return process_single_frame(
                    frame,
                    idx,
                    remove_rules=st.session_state["remove_rules"],
                    inpaint_cfg=inpaint_cfg,
                    add_layers=st.session_state["add_layers"],
                    bg_plate=st.session_state["bg_plate"],
                    show_removal_debug=False,
                    show_add_guides=False,
                )

            render_video(
                video_path,
                out_tmp.name,
                pipeline_fn,
                preserve_audio=preserve_audio,
                progress_callback=on_progress,
            )
            pbar.empty()
            st.session_state["output_path"] = out_tmp.name
            st.success("Render complete!")

    out_path = st.session_state.get("output_path")
    if out_path and os.path.exists(out_path):
        st.subheader("Final Rendered Video")
        st.video(out_path)
        with open(out_path, "rb") as f:
            st.download_button("Download Edited MP4", f, file_name="edited_video.mp4", mime="video/mp4", use_container_width=True)
