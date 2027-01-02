# Dynamic Video Editor

Dynamic Video Editor is a Windows-friendly Streamlit application for removing logos and unwanted objects from videos, adding animated image or shape overlays, and mixing or replacing audio. It combines manual frame-by-frame ROI selection with OpenCV, optional YOLO-World/SAM 2 detection, LaMa, and background rendering in a separate worker process.

## Features

- **Manual logo removal**
  - Box a logo on any preview frame with two clicks.
  - Search nearby with a 9x-area scan or use the logo's exact fixed position.
  - Match logos across frames with configurable similarity, edge sensitivity, mask shape, and removal mode.
  - Correct individual frames from an exact per-frame removal checklist.

- **Optional automatic detection**
  - Template matching for built-in or uploaded shapes.
  - Targeted color/structure detection.
  - YOLO-World object detection with optional SAM 2 masks.
  - Selectable detections and fine-tuning corrections for individual frames.

- **Dynamic overlays**
  - Built-in stars, circles, squares, and triangles.
  - Uploaded PNG, JPG, JPEG, or WebP images.
  - Configurable start/end frame, position, scale, and rotation.
  - Built-in or custom sound effects.

- **Video reconstruction**
  - OpenCV TELEA or NS inpainting.
  - Optional LaMa AI inpainting when available.
  - Temporal background plate for static-camera footage.
  - Local lighting/grain matching and optional Poisson seamless blending.

- **Audio and export**
  - Keep, mix, replace, or mute original audio.
  - Upload MP3, WAV, M4A, AAC, or OGG background audio.
  - Add object sound effects.
  - Export a final MP4 and download it from the interface.

- **Reliable background jobs**
  - Scanning and rendering run outside the Streamlit process.
  - Live frame, FPS, ETA, memory, heartbeat, log, stop, resume, and force-kill controls.
  - Edited frames and job data are cached per video.

## Workflow

1. Start the application and upload an MP4, MOV, AVI, or MKV file.
   - Constant-frame-rate normalization is enabled by default to help keep phone video timing and audio synchronized.
   - An animated multi-star demo video is also available from the sidebar.

2. **Box logos**
   - Open **Step 1: Box Logo (2 Clicks)** in the preview.
   - Click two opposite corners around the logo.
   - Repeat for each logo. You can adjust the label, removal mode, mask shape, match threshold, and edge sensitivity.

3. **Build the removal table**
   - Choose a nearby 9x search area or fixed-position search.
   - Optionally enable configured auto rules.
   - Build the table to scan logo matches across the full video.
   - Use the per-frame checklist to remove or skip detections exactly where needed.

4. **Configure additions and output**
   - Add object layers and SFX from the **Add Objects** tab.
   - Select an inpainting engine and masking options from the sidebar.
   - Choose the background audio mode.
   - Generate, resume, or freshly render the final MP4.

## Requirements

- Windows
- Python 3.10 or newer
- FFmpeg access is supplied through `imageio-ffmpeg`
- An NVIDIA GPU is optional; CPU and available OpenCL/OpenCV acceleration are supported

Install the dependencies:

```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
```

If PowerShell blocks script activation, activate the environment from Command Prompt with:

```bat
venv\Scripts\activate.bat
```

## Running the Application

From the project directory:

```powershell
streamlit run app.py
```

Streamlit normally opens the application at `http://localhost:8501`.

## Optional AI Features

The core requirements already include PyTorch and Ultralytics, but some optional models or packages may need additional setup:

- **YOLO-World:** available when `ultralytics` and the required model dependencies are installed.
- **SAM 2:** can be enabled for detection or manual mask refinement when the SAM 2 package and checkpoints are available.
- **LaMa:** appears as an inpainting option when the LaMa implementation and model dependencies are available.

The application detects optional components and disables or omits unavailable features where appropriate.

## Project Structure

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit interface, workflow controls, preview, and export actions |
| `engine.py` | Video metadata, frame processing, overlays, and demo-video generation |
| `detectors.py` | Template, color, YOLO-World, SAM 2, and hardware detection |
| `logo_library.py` | Manual logo samples, thumbnails, removal-table matching, and per-frame overrides |
| `inpainter.py` | OpenCV, temporal-plate, LaMa, grain, and seamless-blending operations |
| `audio_engine.py` | CFR normalization, audio detection, built-in SFX, and FFmpeg muxing |
| `mask_store.py` | Frame masks, correction points, per-video cache paths, and object fine-tuning |
| `job_client.py` | Worker launch, PID/status tracking, stop, resume, and force-kill controls |
| `worker.py` | Background scanning, detection, frame rendering, and final video assembly |
| `requirements.txt` | Python package dependencies |

## Cache and Output Files

Per-video state is stored in `_job_cache/<video key>/`, including:

- Manual logo samples and thumbnails
- Removal-table data
- Frame masks and corrections
- Rendered JPEG frames
- Temporal background plates
- Worker status, logs, and the final output MP4

Use the application's reset controls to clear frame results or all per-video data. The cache may be large for long or high-resolution videos.

## Troubleshooting

- **The app reports a stalled or crashed worker:** open the live worker log, stop or force-kill the job, then retry with resume or a fresh render.
- **Uploaded phone video has audio drift:** leave **Auto-Sync CFR** enabled.
- **The AI rule option is unavailable:** verify that `ultralytics` and the other optional AI dependencies are installed in the active environment.
- **LaMa is not listed:** install and configure LaMa in the environment; OpenCV and temporal inpainting remain available as fallbacks.
- **CUDA or OpenCL is not used:** the application automatically reports available devices and remains usable on CPU.
- **Rendering is slow:** reduce the source resolution, use ROI-focused nearby/fixed removal, enable OpenCL if supported, or use a CPU/CUDA-compatible machine.
