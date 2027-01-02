import os
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import imageio_ffmpeg
import numpy as np


@dataclass
class AudioConfig:
    # Mode: "Keep Original", "Mix Original + Custom Audio", "Replace with Custom Audio", "Mute Background (SFX Only)"
    mode: str = "Keep Original"
    original_volume: float = 1.0
    bg_audio_path: Optional[str] = None
    bg_volume: float = 0.7
    bg_loop: bool = True


@dataclass
class SFXEvent:
    audio_path: str
    start_time_sec: float
    volume: float = 1.0
    label: str = "SFX"


def has_audio_stream(video_path: str) -> bool:
    """Return True if the media file contains at least one audio stream."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    res = subprocess.run(
        [ffmpeg_exe, "-i", video_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return "Audio:" in (res.stderr or "")


def _snap_standard_fps(raw_fps: float) -> float:
    """Snap noisy VFR average frame rates to standard CFR values when close."""
    if raw_fps <= 1.0 or raw_fps > 120.0:
        return 30.0
    standards = [23.976, 24.0, 25.0, 29.97, 30.0, 50.0, 59.94, 60.0]
    for std in standards:
        if abs(raw_fps - std) <= 0.35:
            return std
    return round(raw_fps, 2)


def normalize_video_cfr(
    input_path: str,
    output_path: Optional[str] = None,
    target_fps: Optional[float] = None,
) -> Tuple[str, float, bool]:
    """
    Convert a potentially Variable Frame Rate (VFR) video (common on iOS/Android)
    into a Constant Frame Rate (CFR) MP4 so OpenCV frame indices stay locked to audio.

    Returns: (normalized_path, locked_fps, succeeded)
    """
    cap = cv2.VideoCapture(input_path)
    raw_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    fps = float(target_fps) if target_fps else _snap_standard_fps(raw_fps)
    if output_path is None:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix="_cfr.mp4")
        tmp.close()
        output_path = tmp.name

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i", input_path,
        "-r", f"{fps:.3f}",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        output_path,
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if res.returncode == 0 and os.path.exists(output_path) and os.path.getsize(output_path) > 0:
        return output_path, fps, True
    return input_path, raw_fps, False


def generate_builtin_sfx(kind: str, output_path: Optional[str] = None) -> str:
    """Synthesize a clean 44.1 kHz stereo WAV sound effect without external files."""
    sr = 44100
    if output_path is None:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        tmp.close()
        output_path = tmp.name

    if kind == "Sparkle Chime":
        dur = 0.65
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
        sig = np.zeros_like(t)
        notes = [880.0, 1108.73, 1318.51, 1760.0]  # A major shimmer
        for i, freq in enumerate(notes):
            onset = i * 0.055
            local_t = np.maximum(0.0, t - onset)
            active = (t >= onset).astype(np.float32)
            env = np.exp(-6.5 * local_t) * active
            sig += 0.25 * env * (np.sin(2 * np.pi * freq * local_t) + 0.35 * np.sin(4 * np.pi * freq * local_t))

    elif kind == "Whoosh":
        dur = 0.55
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False)
        rng = np.random.default_rng(42)
        noise = rng.normal(0.0, 1.0, size=n)
        # Smooth white noise with a moving average to create a soft air sweep
        kernel = np.ones(25) / 25.0
        soft_noise = np.convolve(noise, kernel, mode="same")
        env = np.sin(np.pi * (t / dur)) ** 2
        sweep = np.sin(2 * np.pi * (120.0 + 380.0 * (t / dur)) * t)
        sig = (0.75 * soft_noise + 0.15 * sweep) * env

    else:  # "Pop"
        dur = 0.18
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
        freq = 540.0 * np.exp(-16.0 * t) + 95.0
        phase = 2 * np.pi * np.cumsum(freq) / sr
        env = np.exp(-20.0 * t) * (1.0 - np.exp(-250.0 * t))
        sig = 0.85 * env * np.sin(phase)

    peak = float(np.max(np.abs(sig))) + 1e-6
    pcm = np.clip((sig / peak) * 0.85 * 32767.0, -32767, 32767).astype(np.int16)
    stereo = np.column_stack([pcm, pcm]).ravel()

    with wave.open(output_path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())

    return output_path


def _get_video_duration_sec(video_path: str) -> float:
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return max(0.1, float(frames) / float(fps))


def mix_audio_and_mux(
    silent_video: str,
    source_video: str,
    final_output: str,
    audio_cfg: Optional[AudioConfig] = None,
    sfx_events: Optional[List[SFXEvent]] = None,
) -> str:
    """
    Mix original audio, optional custom background track, and time-aligned SFX tracks,
    then mux onto silent_video without re-encoding video frames.
    """
    cfg = audio_cfg or AudioConfig()
    sfx_list = sfx_events or []
    video_dur = _get_video_duration_sec(silent_video)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    inputs: List[str] = ["-i", silent_video]
    filter_parts: List[str] = [
        f"anullsrc=r=44100:cl=stereo,atrim=0:{video_dur:.4f},asetpts=PTS-STARTPTS[a_base]"
    ]
    mix_labels: List[str] = []
    next_idx = 1

    # 1. Original video audio stream
    want_orig = cfg.mode in ("Keep Original", "Mix Original + Custom Audio")
    if want_orig and cfg.original_volume > 0.0 and has_audio_stream(source_video):
        inputs.extend(["-i", source_video])
        filter_parts.append(
            f"[{next_idx}:a]aresample=44100,aformat=channel_layouts=stereo,"
            f"atrim=0:{video_dur:.4f},asetpts=PTS-STARTPTS,volume={cfg.original_volume:.3f}[a_orig]"
        )
        mix_labels.append("[a_orig]")
        next_idx += 1

    # 2. Custom replacement / background music track
    want_bg = cfg.mode in ("Replace with Custom Audio", "Mix Original + Custom Audio")
    if want_bg and cfg.bg_audio_path and os.path.exists(cfg.bg_audio_path) and cfg.bg_volume > 0.0:
        if cfg.bg_loop:
            inputs.extend(["-stream_loop", "-1", "-i", cfg.bg_audio_path])
        else:
            inputs.extend(["-i", cfg.bg_audio_path])
        filter_parts.append(
            f"[{next_idx}:a]aresample=44100,aformat=channel_layouts=stereo,"
            f"atrim=0:{video_dur:.4f},asetpts=PTS-STARTPTS,volume={cfg.bg_volume:.3f}[a_bg]"
        )
        mix_labels.append("[a_bg]")
        next_idx += 1

    # 3. Time-aligned sound effects attached to added objects
    for i, sfx in enumerate(sfx_list):
        if not sfx.audio_path or not os.path.exists(sfx.audio_path) or sfx.volume <= 0.0:
            continue
        if sfx.start_time_sec >= video_dur:
            continue
        inputs.extend(["-i", sfx.audio_path])
        delay_ms = max(0, int(round(sfx.start_time_sec * 1000.0)))
        filter_parts.append(
            f"[{next_idx}:a]aresample=44100,aformat=channel_layouts=stereo,"
            f"adelay={delay_ms}|{delay_ms},volume={sfx.volume:.3f}[a_sfx_{i}]"
        )
        mix_labels.append(f"[a_sfx_{i}]")
        next_idx += 1

    # If no audio tracks are active at all, export the silent video directly
    if not mix_labels:
        os.replace(silent_video, final_output)
        return final_output

    all_inputs_str = "[a_base]" + "".join(mix_labels)
    total_tracks = 1 + len(mix_labels)

    def _run_mux(use_normalize_flag: bool) -> subprocess.CompletedProcess:
        if use_normalize_flag:
            mix_expr = (
                f"{all_inputs_str}amix=inputs={total_tracks}:duration=first:"
                f"dropout_transition=0:normalize=0,alimiter=limit=0.95[a_out]"
            )
        else:
            mix_expr = (
                f"{all_inputs_str}amix=inputs={total_tracks}:duration=first:"
                f"dropout_transition=0,volume={total_tracks:.2f},alimiter=limit=0.95[a_out]"
            )
        fc = ";".join(filter_parts + [mix_expr])
        cmd = [
            ffmpeg_exe,
            "-y",
            *inputs,
            "-filter_complex", fc,
            "-map", "0:v:0",
            "-map", "[a_out]",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            final_output,
        ]
        return subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    res = _run_mux(use_normalize_flag=True)
    if res.returncode != 0:
        # Fallback for older FFmpeg builds without amix normalize=0
        res = _run_mux(use_normalize_flag=False)

    if res.returncode == 0 and os.path.exists(final_output) and os.path.getsize(final_output) > 0:
        if os.path.exists(silent_video):
            os.remove(silent_video)
        return final_output

    os.replace(silent_video, final_output)
    return final_output
