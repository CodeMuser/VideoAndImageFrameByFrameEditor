import os
import tempfile

import cv2
import streamlit as st
from PIL import Image

from engine import (
    AddConfig,
    RemoveColorConfig,
    RemoveTemplateConfig,
    apply_add_to_frame,
    apply_remove_color_to_frame,
    apply_remove_template_to_frame,
    create_shape_bgra,
    generate_sample_video,
    get_video_info,
    load_image_as_bgra,
    process_video,
    read_single_frame,
)

st.set_page_config(page_title="Dynamic Frame-by-Frame Video Editor", layout="wide")
st.title("Dynamic Frame-by-Frame Video Editor")

# ---------------------------------------------------------------------------
# Sidebar: Video Input
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("1. Input Video")
    uploaded_video = st.file_uploader("Upload MP4 / MOV / AVI", type=["mp4", "mov", "avi", "mkv"])

    if uploaded_video is not None:
        if st.session_state.get("uploaded_name") != uploaded_video.name:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tmp.write(uploaded_video.read())
            tmp.close()
            st.session_state["video_path"] = tmp.name
            st.session_state["uploaded_name"] = uploaded_video.name
            st.session_state.pop("output_path", None)

    st.caption("Or test immediately without uploading:")
    if st.button("Generate 4s Sample Video", use_container_width=True):
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp.close()
        generate_sample_video(tmp.name)
        st.session_state["video_path"] = tmp.name
        st.session_state["uploaded_name"] = "sample_video.mp4"
        st.session_state.pop("output_path", None)

    st.divider()
    st.header("2. Operation Mode")
    mode = st.radio(
        "What do you want to do?",
        ["Add Dynamic Object / Shape", "Remove Object (Multi-Scale Match)", "Remove Object (Color Mask)"],
    )

video_path = st.session_state.get("video_path")
if not video_path or not os.path.exists(video_path):
    st.info("Upload a video or click **Generate 4s Sample Video** in the left sidebar to begin.")
    st.stop()

info = get_video_info(video_path)
total_frames = max(1, info["frame_count"])
st.sidebar.success(
    f"**Loaded:** {info['width']}x{info['height']} | {info['fps']:.1f} FPS | {total_frames} frames"
)

# ---------------------------------------------------------------------------
# Helper UI: Shape or Image Selector
# ---------------------------------------------------------------------------
def build_object_selector(key_prefix: str):
    source_type = st.radio(
        "Structure Source",
        ["Built-in Shape", "Upload Image (PNG/JPG)"],
        horizontal=True,
        key=f"{key_prefix}_src",
    )
    if source_type == "Built-in Shape":
        c1, c2 = st.columns(2)
        shape = c1.selectbox("Shape", ["Star", "Circle", "Square", "Triangle"], key=f"{key_prefix}_shape")
        color = c2.color_picker("Color", "#FFD700", key=f"{key_prefix}_color")
        obj_bgra = create_shape_bgra(shape, color, size=200)
    else:
        up_img = st.file_uploader(
            "Upload structure image (transparent PNG works best)",
            type=["png", "jpg", "jpeg", "webp"],
            key=f"{key_prefix}_img",
        )
        if up_img is None:
            st.warning("Upload an image above to continue.")
            return None
        obj_bgra = load_image_as_bgra(Image.open(up_img))

    # Show small thumbnail
    preview_rgba = cv2.cvtColor(obj_bgra, cv2.COLOR_BGRA2RGBA)
    st.image(preview_rgba, caption="Selected Structure", width=110)
    return obj_bgra


# ---------------------------------------------------------------------------
# Main Layout: Left = Controls, Right = Live Frame Preview & Export
# ---------------------------------------------------------------------------
col_ctrl, col_view = st.columns([1, 1.3], gap="large")
frame_processor = None

with col_ctrl:
    st.subheader(mode)
    frame_range = st.slider(
        "Active Frame Range",
        min_value=0,
        max_value=total_frames - 1,
        value=(0, total_frames - 1),
    )

    if mode == "Add Dynamic Object / Shape":
        obj_bgra = build_object_selector("add")
        if obj_bgra is not None:
            st.markdown("**Dynamic Size & Rotation (Start → End)**")
            c1, c2 = st.columns(2)
            start_scale = c1.slider("Start Scale", 0.05, 3.0, 0.15, 0.05)
            end_scale = c2.slider("End Scale", 0.05, 3.0, 1.40, 0.05)

            c3, c4 = st.columns(2)
            start_angle = c3.slider("Start Rotation (°)", -360, 360, 0)
            end_angle = c4.slider("End Rotation (°)", -360, 360, 180)

            st.markdown("**Dynamic Position (0.0 = Top/Left, 1.0 = Bottom/Right)**")
            p1, p2 = st.columns(2)
            start_x = p1.slider("Start X", 0.0, 1.0, 0.25, 0.01)
            end_x = p2.slider("End X", 0.0, 1.0, 0.75, 0.01)
            p3, p4 = st.columns(2)
            start_y = p3.slider("Start Y", 0.0, 1.0, 0.50, 0.01)
            end_y = p4.slider("End Y", 0.0, 1.0, 0.50, 0.01)

            c5, c6 = st.columns(2)
            easing = c5.selectbox("Animation Curve", ["Linear", "Ease In-Out", "Pulse (Grow & Shrink)"])
            opacity = c6.slider("Opacity", 0.1, 1.0, 1.0, 0.05)

            cfg = AddConfig(
                overlay_bgra=obj_bgra,
                start_frame=frame_range[0],
                end_frame=frame_range[1],
                start_x_pct=start_x,
                end_x_pct=end_x,
                start_y_pct=start_y,
                end_y_pct=end_y,
                start_scale=start_scale,
                end_scale=end_scale,
                start_angle=float(start_angle),
                end_angle=float(end_angle),
                opacity=opacity,
                easing=easing,
            )
            frame_processor = lambda frame, idx, c=cfg: apply_add_to_frame(frame, idx, c)

    elif mode == "Remove Object (Multi-Scale Match)":
        st.caption(
            "Provide the shape or an image of the object to remove. The engine scans each frame "
            "across multiple sizes and inpaints the background."
        )
        tmpl_bgra = build_object_selector("rem")
        if tmpl_bgra is not None:
            c1, c2 = st.columns(2)
            min_s = c1.slider("Min Size Scale", 0.1, 2.0, 0.15, 0.05)
            max_s = c2.slider("Max Size Scale", 0.2, 3.0, 1.50, 0.05)

            c3, c4 = st.columns(2)
            scale_steps = c3.slider("Scale Search Steps", 5, 40, 20)
            threshold = c4.slider("Match Sensitivity (Threshold)", 0.30, 0.95, 0.65, 0.02)

            c5, c6 = st.columns(2)
            dilate_px = c5.slider("Mask Edge Padding (px)", 0, 25, 6)
            inpaint_radius = c6.slider("Inpaint Radius", 1, 15, 5)

            c7, c8 = st.columns(2)
            method = c7.selectbox("Inpainting Algorithm", ["TELEA", "NS"])
            search_ds = c8.slider("Search Speed Factor", 0.3, 1.0, 0.75, 0.05)

            debug_overlay = st.checkbox("Preview Detection Mask (Red) Before Removing", value=False)

            cfg = RemoveTemplateConfig(
                template_bgra=tmpl_bgra,
                start_frame=frame_range[0],
                end_frame=frame_range[1],
                min_scale=min_s,
                max_scale=max(min_s + 0.05, max_s),
                scale_steps=scale_steps,
                threshold=threshold,
                dilate_px=dilate_px,
                inpaint_radius=inpaint_radius,
                inpaint_method=method,
                search_downscale=search_ds,
                debug_overlay=debug_overlay,
            )
            frame_processor = lambda frame, idx, c=cfg: apply_remove_template_to_frame(frame, idx, c)

    else:  # Remove Object (Color Mask)
        st.caption(
            "Best for colored structures (e.g., a growing & rotating yellow star). "
            "Handles any size or rotation instantly."
        )
        target_hex = st.color_picker("Target Object Color", "#FFD700")
        c1, c2, c3 = st.columns(3)
        h_tol = c1.slider("Hue Tolerance", 1, 45, 15)
        s_tol = c2.slider("Sat Tolerance", 10, 150, 80)
        v_tol = c3.slider("Val Tolerance", 10, 150, 80)

        c4, c5 = st.columns(2)
        min_area = c4.slider("Min Object Area (px²)", 10, 2000, 100, 10)
        dilate_px = c5.slider("Mask Edge Padding (px)", 0, 25, 6)

        c6, c7 = st.columns(2)
        inpaint_radius = c6.slider("Inpaint Radius", 1, 15, 5)
        method = c7.selectbox("Inpainting Algorithm", ["TELEA", "NS"])
        debug_overlay = st.checkbox("Preview Detection Mask (Red) Before Removing", value=False)

        cfg = RemoveColorConfig(
            hex_color=target_hex,
            start_frame=frame_range[0],
            end_frame=frame_range[1],
            hue_tol=h_tol,
            sat_tol=s_tol,
            val_tol=v_tol,
            min_area=min_area,
            dilate_px=dilate_px,
            inpaint_radius=inpaint_radius,
            inpaint_method=method,
            debug_overlay=debug_overlay,
        )
        frame_processor = lambda frame, idx, c=cfg: apply_remove_color_to_frame(frame, idx, c)


with col_view:
    st.subheader("Live Frame Preview")
    preview_idx = st.slider("Scrub Frame", 0, total_frames - 1, total_frames // 2)
    raw_frame = read_single_frame(video_path, preview_idx)

    if raw_frame is not None and frame_processor is not None:
        edited_frame = frame_processor(raw_frame, preview_idx)
        tab_edit, tab_orig = st.tabs(["Modified Frame", "Original Frame"])
        tab_edit.image(cv2.cvtColor(edited_frame, cv2.COLOR_BGR2RGB), use_container_width=True)
        tab_orig.image(cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB), use_container_width=True)

        st.divider()
        if st.button("Render Full Video", type="primary", use_container_width=True):
            out_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            out_tmp.close()

            progress_bar = st.progress(0.0, text="Processing frames...")
            def update_progress(done, total):
                progress_bar.progress(done / total, text=f"Processing frame {done}/{total}...")

            process_video(video_path, out_tmp.name, frame_processor, progress_callback=update_progress)
            progress_bar.empty()
            st.session_state["output_path"] = out_tmp.name
            st.success("Video rendering complete!")

    out_path = st.session_state.get("output_path")
    if out_path and os.path.exists(out_path):
        st.subheader("Rendered Output Video")
        st.video(out_path)
        with open(out_path, "rb") as f:
            st.download_button(
                "Download Edited MP4",
                data=f,
                file_name="edited_video.mp4",
                mime="video/mp4",
                use_container_width=True,
            )
