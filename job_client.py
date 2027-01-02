import ctypes
import json
import os
import pickle
import signal
import subprocess
import sys
import time
from ctypes import wintypes

from mask_store import get_job_paths

WORKER_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")


def is_pid_alive(pid: int) -> bool:
    """Check if an OS process ID is still running (Windows + macOS/Linux)."""
    if not pid or pid <= 0:
        return False
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        k32.GetExitCodeProcess.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        code = wintypes.DWORD()
        ok = k32.GetExitCodeProcess(handle, ctypes.byref(code))
        k32.CloseHandle(handle)
        return bool(ok and code.value == STILL_ACTIVE)
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def launch_job(video_key: str, cfg: dict) -> int:
    paths = get_job_paths(video_key)
    if os.path.exists(paths["stop_flag"]):
        os.remove(paths["stop_flag"])

    with open(paths["config_pkl"], "wb") as f:
        pickle.dump(cfg, f)

    init_status = {
        "job_type": cfg.get("task", "job"),
        "state": "starting",
        "phase": "Launching background worker...",
        "current_frame": 0,
        "total_frames": 1,
        "fps_proc": 0.0,
        "eta_sec": None,
        "errors": 0,
        "started_at": time.time(),
        "last_heartbeat": time.time(),
        "pid": 0,
        "output_path": None,
        "message": "",
    }
    with open(paths["status"], "w", encoding="utf-8") as f:
        json.dump(init_status, f)

    log_fp = open(paths["log"], "a", encoding="utf-8")
    kwargs = {
        "cwd": os.path.dirname(os.path.abspath(__file__)),
        "stdout": log_fp,
        "stderr": log_fp,
    }
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

    proc = subprocess.Popen(
        [sys.executable, WORKER_SCRIPT, paths["config_pkl"], paths["status"]],
        **kwargs,
    )
    init_status["pid"] = proc.pid
    with open(paths["status"], "w", encoding="utf-8") as f:
        json.dump(init_status, f)
    return proc.pid


def request_stop(video_key: str) -> None:
    paths = get_job_paths(video_key)
    with open(paths["stop_flag"], "w", encoding="utf-8") as f:
        f.write("stop")


def force_kill(video_key: str) -> None:
    st = read_job_status(video_key)
    pid = int(st.get("pid") or 0)
    if pid > 0 and is_pid_alive(pid):
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass


def read_log_tail(video_key: str, max_lines: int = 25) -> str:
    paths = get_job_paths(video_key)
    if not os.path.exists(paths["log"]):
        return ""
    try:
        with open(paths["log"], "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        return "".join(lines[-max_lines:])
    except OSError:
        return ""


def read_job_status(video_key: str) -> dict:
    paths = get_job_paths(video_key)
    if not os.path.exists(paths["status"]):
        return {"display_state": "idle", "state": "idle", "age_sec": 0.0, "pid_alive": False}

    try:
        with open(paths["status"], "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return {"display_state": "running", "state": "running", "age_sec": 0.0, "pid_alive": True}

    raw_state = data.get("state", "idle")
    pid = int(data.get("pid") or 0)
    alive = is_pid_alive(pid) if pid else False
    age = max(0.0, time.time() - float(data.get("last_heartbeat") or time.time()))
    phase = str(data.get("phase", ""))

    if raw_state in ("starting", "running"):
        if not alive and age > 3.0:
            display = "crashed"
        else:
            slow_t = 20.0 if phase == "muxing" else 12.0
            stall_t = 120.0 if phase == "muxing" else 45.0
            if age >= stall_t:
                display = "stalled"
            elif age >= slow_t:
                display = "slow"
            else:
                display = "running"
    elif raw_state in ("completed", "cancelled", "failed"):
        display = raw_state
    else:
        display = "idle"

    data["display_state"] = display
    data["age_sec"] = round(age, 1)
    data["pid_alive"] = alive
    data["log_tail"] = read_log_tail(video_key)
    return data
