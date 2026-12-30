"""
One-click health check of the LPSCam runtime (no Qt): driver, firmware, USB link, services, ONNX Runtime and the live
stream. Read-only: it reports and points to LPSCam SDK Setup, it never installs, repairs or restarts anything.

  facts = collect_facts()                  # quick probes, the camera stays off
  checks = quick_checks(facts)             # pure
  stream = run_stream_test(factory, ...)   # turns the camera on for some seconds
  checks += stream_checks(stream)          # pure
  text = build_report(facts, checks)       # no user name, personal path or serial number
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import datetime
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import threading
import time
from typing import Callable, Iterable, Optional, Sequence

import numpy as np

from .driver_installer import PS4DriverInstaller
from .platform_utils import hidden_subprocess_kwargs
from .service_client import client_api_version, query_service_status
from .usb_device import PS4UsbDevice
from .usb_speed import query_camera_usb_speed

OK, WARN, FAIL, INFO, SKIP = "ok", "warn", "fail", "info", "skip"

EXPECTED_API_VERSION = 3
MONITOR_SERVICE_NAME = "LPSCamMonitor"
SERVICE_EXE_NAME = "LPSCamService.exe"
RUN_SETUP_HINT = "Run LPSCam SDK Setup again to repair it."

STREAM_TARGET_FPS = 60
STREAM_WARMUP_S = 1.5
STREAM_MEASURE_S = 8.0
BODY_RATE_HZ = 30.0        # LPSCamService publishes bodies at 30 Hz, like a Kinect v2
SEQ_PER_FRAME = 2          # seqlock counters: LPSCamService adds 2 per published frame (odd = being written)
MIN_LUMA_OK = 48.0         # same limit as the Skalitz Tuner (play_space_calibrator.MIN_LUMA_OK)


@dataclass(frozen=True)
class Check:
    key: str
    title: str
    status: str
    detail: str
    hint: str = ""


# =============================================================================
# QUICK PROBES (camera stays off)
# =============================================================================
def query_windows_service_state(name: str = MONITOR_SERVICE_NAME) -> str:
    """"running", "stopped", "pending", "missing" or "unknown" (no administrator rights needed)."""
    if os.name != "nt":
        return "unknown"
    adv = ctypes.WinDLL("advapi32", use_last_error=True)
    adv.OpenSCManagerW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD]
    adv.OpenSCManagerW.restype = ctypes.c_void_p
    adv.OpenServiceW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR, wintypes.DWORD]
    adv.OpenServiceW.restype = ctypes.c_void_p
    adv.QueryServiceStatus.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    adv.CloseServiceHandle.argtypes = [ctypes.c_void_p]
    scm = adv.OpenSCManagerW(None, None, 0x0001)  # SC_MANAGER_CONNECT
    if not scm:
        return "unknown"
    try:
        svc = adv.OpenServiceW(scm, name, 0x0004)  # SERVICE_QUERY_STATUS
        if not svc:
            return "missing" if ctypes.get_last_error() == 1060 else "unknown"
        try:
            status = (wintypes.DWORD * 7)()
            if not adv.QueryServiceStatus(svc, status):
                return "unknown"
            return {1: "stopped", 4: "running"}.get(int(status[1]), "pending")
        finally:
            adv.CloseServiceHandle(svc)
    finally:
        adv.CloseServiceHandle(scm)


def _registered_runtime_dir() -> Optional[Path]:
    """Folder of the installed LPSCamMonitor.exe, from its Windows service entry."""
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, rf"SYSTEM\CurrentControlSet\Services\{MONITOR_SERVICE_NAME}") as key:
            image = os.path.expandvars(str(winreg.QueryValueEx(key, "ImagePath")[0]))
    except (ImportError, OSError):
        return None
    m = re.match(r'\s*(?:"([^"]+)"|(.+?\.exe))', image, re.IGNORECASE)
    return Path(m.group(1) or m.group(2)).parent if m else None


def find_service_exe() -> Optional[Path]:
    """`LPSCamService.exe` of the installed runtime, or of the repository build."""
    dirs: list[Path] = []
    registered = _registered_runtime_dir()
    if registered is not None:
        dirs.append(registered)
    sdk_dir = os.environ.get("LPSCAM_SDK_DIR", "").strip()
    if sdk_dir:
        dirs.append(Path(sdk_dir) / "Runtime")
    if getattr(sys, "frozen", False):
        dirs.append(Path(sys.executable).resolve().parent.parent / "Runtime")
    dirs.append(Path(__file__).resolve().parent.parent / "build" / "native")
    for d in dirs:
        if (d / SERVICE_EXE_NAME).is_file():
            return d / SERVICE_EXE_NAME
    return None


def _run_service_query(exe: Path, flag: str, timeout_s: float = 15.0) -> tuple[Optional[int], str]:
    """Runs `LPSCamService.exe <flag>` (both flags used here print one line and exit) without a window."""
    try:
        proc = subprocess.run(
            [str(exe), flag], cwd=str(exe.parent), capture_output=True, text=True, encoding="utf-8", errors="replace",
            stdin=subprocess.DEVNULL, timeout=timeout_s, **hidden_subprocess_kwargs(),
        )
    except subprocess.TimeoutExpired:
        return None, f"no answer in {timeout_s:.0f} s"
    except OSError as exc:
        return None, f"could not start ({exc.strerror or 'error'})"
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    return proc.returncode, (lines[-1] if lines else "")


def _safe(fn: Callable[[], object], default: object) -> object:
    try:
        return fn()
    except Exception:
        return default


def system_dll_state() -> str:
    """The System32 copy of PSCamera10.dll, the one games load: "same" as the installed runtime, "different", "missing"
    or "unknown" (no installed runtime to compare with)."""
    runtime = _registered_runtime_dir()
    if runtime is None or not (runtime / "PSCamera10.dll").is_file():
        return "unknown"
    system = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "PSCamera10.dll"
    if not system.is_file():
        return "missing"
    return "same" if system.read_bytes() == (runtime / "PSCamera10.dll").read_bytes() else "different"


def collect_facts() -> dict:
    """Runs every quick probe. Slow (up to some seconds): call it off the UI thread."""
    exe = _safe(find_service_exe, None)
    facts = {
        "hardware": _safe(PS4UsbDevice.probe_hardware_status, {}),
        "driver": _safe(lambda: PS4DriverInstaller.get_driver_install_info(use_cache=False), {}),
        "usb": query_camera_usb_speed(),
        "monitor": _safe(query_windows_service_state, "unknown"),
        "service": _safe(query_service_status, None),
        "api_version": _safe(client_api_version, None),
        "system_dll": _safe(system_dll_state, "unknown"),
        "service_exe": exe is not None,
        "service_version": "",
        "runtime_rc": None,
        "runtime_text": "",
    }
    if exe is not None:
        rc, text = _run_service_query(exe, "--version")  # type: ignore[arg-type]
        facts["service_version"] = text if rc == 0 else ""
        facts["runtime_rc"], facts["runtime_text"] = _run_service_query(exe, "--check-runtime")  # type: ignore[arg-type]
    return facts


def quick_checks(facts: dict) -> list[Check]:
    """Maps the probe results to checks (pure)."""
    hw = dict(facts.get("hardware") or {})
    drv = dict(facts.get("driver") or {})
    state = str(hw.get("state") or "DISCONNECTED")
    plugged = state != "DISCONNECTED"
    out: list[Check] = []

    if state == "READY":
        out.append(Check("camera", "PlayStation 4 Camera", OK, "Connected, firmware running."))
    elif state == "BOOTLOADER_UPLOADING":
        out.append(Check("camera", "PlayStation 4 Camera", WARN, "Connected, but its firmware is not loaded yet.",
                         "Wait some seconds and check again. If it stays like this, unplug the camera and plug it back in."))
    elif state == "DRIVER_MISSING":
        out.append(Check("camera", "PlayStation 4 Camera", FAIL, "Plugged in, but Windows has no driver for it.", RUN_SETUP_HINT))
    else:
        out.append(Check("camera", "PlayStation 4 Camera", FAIL, "Not found on any USB port.",
                         "Plug it into a USB 3.0 port with the AUX-to-USB adapter."))

    if drv.get("installed"):
        out.append(Check("driver", "WinUSB driver", OK, str(drv.get("status_label") or "Installed") + "."))
    else:
        out.append(Check("driver", "WinUSB driver", FAIL, "Not installed.", RUN_SETUP_HINT))

    if drv.get("firmware_present", hw.get("firmware_cached")):
        out.append(Check("firmware", "Camera firmware file", OK, "Found."))
    elif state == "READY":
        out.append(Check("firmware", "Camera firmware file", WARN, "No local copy. The camera works until it is unplugged.",
                         RUN_SETUP_HINT))
    else:
        out.append(Check("firmware", "Camera firmware file", FAIL, "Not found, so the camera cannot start.", RUN_SETUP_HINT))

    usb = facts.get("usb")
    if not plugged:
        out.append(Check("usb", "USB port", SKIP, "Checked when the camera is plugged in."))
    elif not usb:
        out.append(Check("usb", "USB port", INFO, "Windows did not report the port speed."))
    elif usb.get("superspeed"):
        out.append(Check("usb", "USB port", OK, "USB 3.0 (SuperSpeed)."))
    elif state in ("BOOTLOADER_UPLOADING", "DRIVER_MISSING"):  # before its firmware runs the camera is a USB 2.0 device
        out.append(Check("usb", "USB port", INFO, "USB 2.0 link for now. It is checked again once the firmware is running."))
    else:
        out.append(Check("usb", "USB port", FAIL, "Running at USB 2.0 speed, too slow for both lenses.",
                         "Use a USB 3.0 port (often blue) directly on the PC, without a hub or an extension cable."))

    monitor = str(facts.get("monitor") or "unknown")
    if monitor == "running":
        out.append(Check("monitor", "LPSCamMonitor (Windows service)", OK, "Running."))
    elif monitor == "missing":
        out.append(Check("monitor", "LPSCamMonitor (Windows service)", FAIL, "Not installed. Games and Body Tracking need it.",
                         RUN_SETUP_HINT))
    elif monitor == "stopped":
        out.append(Check("monitor", "LPSCamMonitor (Windows service)", FAIL, "Installed, but stopped.",
                         "Restart Windows. If it stays stopped, run LPSCam SDK Setup again."))
    elif monitor == "pending":
        out.append(Check("monitor", "LPSCamMonitor (Windows service)", WARN, "Starting or stopping.", "Check again in some seconds."))
    else:
        out.append(Check("monitor", "LPSCamMonitor (Windows service)", INFO, "Windows did not report its state."))

    svc = facts.get("service") or {}
    m = re.search(r"v\d[\w.]*", str(facts.get("service_version") or ""))
    version = m.group(0) if m else ""
    if svc.get("service_running"):
        clients = int(svc.get("active_clients") or 0)
        used = "no app is using the camera" if clients == 0 else f"{clients} app{'s' if clients > 1 else ''} using the camera"
        out.append(Check("service", "LPSCamService (camera and tracking)", OK, f"Answering{f' ({version})' if version else ''}; {used}."))
    elif not plugged:
        out.append(Check("service", "LPSCamService (camera and tracking)", INFO, "Not running. It starts when the camera is plugged in."))
    elif state != "READY" or monitor in ("missing", "stopped", "pending"):  # already reported above: not a second problem
        out.append(Check("service", "LPSCamService (camera and tracking)", INFO,
                         "Not running yet. LPSCamMonitor starts it once the camera is ready."))
    else:
        out.append(Check("service", "LPSCamService (camera and tracking)", FAIL, "The camera is plugged in, but the service does not answer.",
                         "Unplug the camera, wait 10 seconds and plug it back in. If it still fails, restart Windows."))

    api = facts.get("api_version")
    if api is None:
        out.append(Check("dll", "PSCamera10.dll", FAIL, "Not found.", RUN_SETUP_HINT))
    elif facts.get("system_dll") == "missing":
        out.append(Check("dll", "PSCamera10.dll", FAIL, "Not in System32, so games cannot find the sensor.", RUN_SETUP_HINT))
    elif facts.get("system_dll") == "different":
        out.append(Check("dll", "PSCamera10.dll", WARN, "Games still load the previous version.",
                         "Restart Windows to finish the update. If this stays, run LPSCam SDK Setup again."))
    elif int(api) >= EXPECTED_API_VERSION:
        out.append(Check("dll", "PSCamera10.dll", OK, f"API v{int(api)}."))
    else:
        out.append(Check("dll", "PSCamera10.dll", WARN, f"API v{int(api)}, older than this app (v{EXPECTED_API_VERSION}).",
                         "Run LPSCam SDK Setup again to update it."))

    rc = facts.get("runtime_rc")
    text = str(facts.get("runtime_text") or "")
    if not facts.get("service_exe"):
        out.append(Check("onnx", "ONNX Runtime and Visual C++", FAIL, "LPSCamService.exe was not found.", RUN_SETUP_HINT))
    elif rc == 0:
        out.append(Check("onnx", "ONNX Runtime and Visual C++", OK, re.sub(r"^OK:\s*", "", text) or "Ready."))
    else:
        detail = re.sub(r"^ERROR:\s*", "", text) or "The check failed."
        out.append(Check("onnx", "ONNX Runtime and Visual C++", FAIL, detail, "" if "Setup" in detail else RUN_SETUP_HINT))
    return out


# =============================================================================
# STREAM TEST (turns the camera on)
# =============================================================================
@dataclass
class StreamResult:
    started: bool = False
    cancelled: bool = False
    error: str = ""
    via_service: bool = False
    video: Optional[dict] = None
    body: Optional[dict] = None
    body_error: str = ""
    provider: str = ""  # CPU is the normal one for a Windows service; DirectML = GPU
    luma: Optional[float] = None
    mode_fps: float = float(STREAM_TARGET_FPS)  # another app may already hold the camera in a slower mode


def frame_luma(frame_bgr: np.ndarray) -> float:
    """Average brightness (0..255) of a BGR frame, on every 8th pixel."""
    return float(np.dot(frame_bgr[::8, ::8].reshape(-1, 3).mean(axis=0), (0.114, 0.587, 0.299)))


def summarize_video(samples: Sequence[tuple[int, int, float]], target_fps: float = STREAM_TARGET_FPS) -> Optional[dict]:
    """
    Stream quality from (seq, uvc_pts, arrival_s) samples (pure).

    `lost`: frames the camera captured that the service never published, from gaps in the camera's own clock (uvc_pts).
    `missed`: published frames this app did not pick up in time (gaps in seq). `lost` is None without a camera clock.
    `restarts`: times the camera stream was reopened. Its clock starts again, so there `lost` comes from the PC's clock.
    """
    if len(samples) < 10:
        return None
    seq = np.array([s[0] for s in samples], np.int64) // SEQ_PER_FRAME
    pts = np.array([s[1] for s in samples], np.int64)
    arrival = np.array([s[2] for s in samples], np.float64)
    span = float(arrival[-1] - arrival[0])
    if span <= 0.0:
        return None
    step = np.diff(seq)
    dt_ms = np.diff(arrival) * 1000.0
    published = int(seq[-1] - seq[0])
    pts_step = np.diff(pts) & 0xFFFFFFFF  # 32-bit camera clock, wraps
    single = pts_step[step == 1]
    period = float(np.median(single)) if single.size else 0.0
    lost: Optional[int] = None
    restarts = 0
    if period > 0.0:
        by_camera = pts_step / period
        by_pc = dt_ms / max(1e-3, float(np.median(dt_ms[step == 1])))
        restarted = np.abs(by_camera - by_pc) > 0.25 * by_pc + 15.0  # the two clocks tell different stories
        restarts = int(restarted.sum())
        elapsed = np.rint(np.where(restarted, by_pc, by_camera)).astype(np.int64)
        lost = int(np.maximum(elapsed - step, 0).sum())
    return {
        "fps": published / span,
        "target_fps": float(target_fps),
        "frames": published,
        "missed": int(np.maximum(step - 1, 0).sum()),
        "lost": lost,
        "restarts": restarts,
        "interval_ms": float(np.median(dt_ms)),
        "interval_p95_ms": float(np.percentile(dt_ms, 95)),
        "seconds": span,
    }


def summarize_bodies(samples: Sequence[tuple[int, int, float, int]]) -> Optional[dict]:
    """Body rate and inference time from (seq, timestamp_us, inference_ms, bodies) samples (pure)."""
    if len(samples) < 5:
        return None
    span = (samples[-1][1] - samples[0][1]) / 1e6
    ran = np.array([s[2] for s in samples if s[2] > 0.0], np.float64)
    seen = [s for s in samples if s[3] > 0]
    with_body = np.array([s[2] for s in seen if s[2] > 0.0], np.float64)
    use = with_body if with_body.size >= 5 else ran
    return {
        "rate_hz": (samples[-1][0] - samples[0][0]) / SEQ_PER_FRAME / span if span > 0.0 else 0.0,
        "inference_ms": float(np.median(use)) if use.size else None,
        "inference_p95_ms": float(np.percentile(use, 95)) if use.size else None,
        "with_body": bool(with_body.size >= 5),
        "max_bodies": max((s[3] for s in samples), default=0),
    }


def run_stream_test(
    backend_factory: Callable[..., object],
    *,
    cancel: Optional[threading.Event] = None,
    progress: Optional[Callable[[float, str], None]] = None,
    warmup_s: float = STREAM_WARMUP_S,
    measure_s: float = STREAM_MEASURE_S,
) -> StreamResult:
    """Opens the camera, reads video and bodies for a while and always closes it again. No image is kept."""
    cancel = cancel or threading.Event()
    report = progress or (lambda _f, _t: None)
    res = StreamResult()
    if cancel.is_set():
        res.cancelled = True
        return res
    backend = None
    try:
        report(0.0, "Starting the camera...")
        backend = backend_factory(target_w=1280, target_h=800, target_fps=STREAM_TARGET_FPS, eye="right")
        if not backend.start():  # type: ignore[attr-defined]
            res.error = "The camera did not start. Another program may be using it."
            return res
        res.started = True
        res.via_service = bool(getattr(backend, "via_service", False))
        if res.via_service and not cancel.is_set():
            report(0.05, "Starting body tracking...")
            if not backend.enable_body_tracking(True):  # type: ignore[attr-defined]
                res.body_error = "Body tracking did not start."
        video, bodies, lumas = _read_stream(res, backend, cancel, report, warmup_s, measure_s)
        res.cancelled = cancel.is_set()
        res.video = summarize_video(video, res.mode_fps)
        res.body = summarize_bodies(bodies)
        res.luma = float(np.median(lumas)) if lumas else None
    except Exception as exc:
        res.error = f"The test stopped: {type(exc).__name__}: {exc}"
    finally:
        if backend is not None:
            try:
                backend.stop()  # type: ignore[attr-defined]
            except Exception:
                pass
    return res


def _read_stream(res: StreamResult, backend, cancel, report, warmup_s: float, measure_s: float):
    video: list[tuple[int, int, float]] = []
    bodies: list[tuple[int, int, float, int]] = []
    lumas: list[float] = []
    t0 = time.perf_counter()
    first: Optional[float] = None
    last_seq = -1
    count = 0
    next_luma = next_report = 0.0
    while not cancel.is_set():
        frame = backend.read_frame(only_new=True)
        now = time.perf_counter()
        if frame is None:
            if first is None and now - t0 > 6.0:
                break  # opened, but no picture ever came
            if first is not None and now - first > warmup_s + measure_s:
                break
            time.sleep(0.001)
        else:
            first = now if first is None else first
            meta = getattr(backend, "last_frame_meta", None) or {}
            count += 1
            seq = int(meta.get("seq", count * SEQ_PER_FRAME))
            res.mode_fps = float(meta.get("fps") or res.mode_fps)
            elapsed = now - first
            if elapsed > warmup_s + measure_s:
                break
            if elapsed >= warmup_s and seq != last_seq:
                video.append((seq, int(meta.get("uvc_pts", 0)), now))
                if now >= next_luma:
                    lumas.append(frame_luma(frame))
                    next_luma = now + 1.0
            last_seq = seq
            if now >= next_report:
                report(min(1.0, 0.1 + 0.9 * elapsed / max(0.1, warmup_s + measure_s)), "Measuring video and tracking...")
                next_report = now + 0.2
        body = backend.read_body_frame(only_new=True) if hasattr(backend, "read_body_frame") else None
        if body is not None and first is not None and now - first >= warmup_s:
            bodies.append((int(body["seq"]), int(body["timestamp_us"]), float(body["inference_ms"]), len(body["bodies"])))
            res.provider = str(body.get("provider") or "")
    return video, bodies, lumas


def stream_checks(res: StreamResult) -> list[Check]:
    """Maps a stream test to checks (pure)."""
    v_title, b_title = "Live video", "Body tracking speed"
    if res.cancelled:
        return [Check("video", v_title, SKIP, "The test was cancelled.")]
    if not res.started or res.error:
        return [Check("video", v_title, FAIL, res.error or "The camera did not start.",
                      "Close other camera apps, unplug the camera, wait 10 seconds and plug it back in.")]
    v = res.video
    if v is None:
        return [Check("video", v_title, FAIL, "The camera opened, but no picture arrived.",
                      "Unplug the camera, wait 10 seconds and plug it back in. Try another USB 3.0 port.")]

    out: list[Check] = []
    ratio = v["fps"] / max(1.0, v["target_fps"])
    lost_pct = 100.0 * (v["lost"] or 0) / max(1, v["frames"] + (v["lost"] or 0))
    status = OK if ratio >= 0.95 and lost_pct <= 0.5 else (WARN if ratio >= 0.80 and lost_pct <= 5.0 else FAIL)
    if v.get("restarts") and status == OK:
        status = WARN
    lost_txt = "camera clock not available" if v["lost"] is None else f"{v['lost']} lost ({lost_pct:.1f}%)"
    extra = f" The camera restarted {v['restarts']}x during the test." if v.get("restarts") else ""
    if v["target_fps"] < STREAM_TARGET_FPS:
        extra += f" Another app is using the camera at {v['target_fps']:.0f} FPS; close it to test {STREAM_TARGET_FPS:.0f} FPS."
    out.append(Check("video", v_title, status, f"{v['fps']:.1f} of {v['target_fps']:.0f} FPS, {lost_txt}.{extra}",
                     "" if status == OK else "Try another USB 3.0 port, directly on the PC, and close heavy programs."))
    steady = v["interval_p95_ms"] <= 1.6 * v["interval_ms"]
    out.append(Check("jitter", "Frame timing", OK if steady else WARN,
                     f"{v['interval_ms']:.1f} ms between frames, 95% within {v['interval_p95_ms']:.1f} ms; "
                     f"{v['missed']} arrived too late for this app.",
                     "" if steady else "The PC is busy. Close heavy programs and check again."))
    if res.luma is not None:
        bright = res.luma >= MIN_LUMA_OK
        out.append(Check("light", "Room light", OK if bright else WARN, f"Average brightness {res.luma:.0f} of 255.",
                         "" if bright else "Turn on a light: tracking gets worse in the dark."))

    b = res.body
    if not res.via_service:
        out.append(Check("body", b_title, SKIP, "Needs LPSCamService; the video came straight from the USB port."))
    elif b is None:
        out.append(Check("body", b_title, FAIL, res.body_error or "Body tracking sent no data.", RUN_SETUP_HINT))
    else:
        target = min(BODY_RATE_HZ, v["target_fps"])
        rate_ok, rate_low = b["rate_hz"] >= 0.9 * target, b["rate_hz"] < 0.66 * target
        # The median: single frames also carry the person search, and the 30 Hz output absorbs them
        slow = b["with_body"] and (b["inference_ms"] or 0.0) > 1000.0 / BODY_RATE_HZ
        status = FAIL if rate_low else (OK if rate_ok and not slow else WARN)
        ms = "" if b["inference_ms"] is None else (
            f"; AI on {res.provider or '?'} takes {b['inference_ms']:.1f} ms, 95% within {b['inference_p95_ms']:.1f} ms")
        note = "" if b["with_body"] else ". Nobody was in view, so only the person search was measured"
        out.append(Check("body", b_title, status, f"{b['rate_hz']:.1f} of {target:.0f} bodies per second{ms}{note}.",
                         "" if status == OK else "The processor is busy. Close heavy programs and check again."))
    return out


def problems_first(checks: Iterable[Check]) -> list[Check]:
    """Problems, then warnings, then the rest, each group in its own order."""
    return sorted(checks, key=lambda c: {FAIL: 0, WARN: 1}.get(c.status, 2))


def overall_status(checks: Iterable[Check]) -> str:
    found = {c.status for c in checks}
    return FAIL if FAIL in found else (WARN if WARN in found else OK)


# =============================================================================
# REPORT
# =============================================================================
def sanitize(text: str) -> str:
    """Removes the user name, the PC name, profile paths and USB serial numbers."""
    home = os.path.expanduser("~")
    if len(home) > 3:   # the real folder first: its name may hold any character, such as an apostrophe
        parts = [re.escape(p) for p in re.split(r"[\\/]+", home) if p]
        text = re.sub("(?i)" + r"[\\/]+".join(parts) + r"(?!\w)", "%USERPROFILE%", text)
    text = re.sub(r"(?i)\b[a-z]:[\\/]+users[\\/]+[^\\/\r\n\"']+", "%USERPROFILE%", text)
    text = re.sub(r"(?i)(usb[#\\]+vid_[0-9a-f]{4}&pid_[0-9a-f]{4}(?:&mi_[0-9a-f]{2})?)[#\\]+[^#\\\s\"']+", r"\1#<id>", text)
    for name, repl in ((os.environ.get("USERNAME", ""), "<user>"), (os.environ.get("COMPUTERNAME", ""), "<pc>")):
        if len(name) >= 3:
            text = re.sub(rf"(?i)(?<!\w){re.escape(name)}(?!\w)", repl, text)
    return text


def _cpu_name() -> str:
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    except (ImportError, OSError):
        return platform.processor() or "unknown"


def service_log_tail(max_lines: int = 25) -> list[str]:
    """Last lines of %ProgramData%\\LegacySensor\\Logs\\lpscam_service.log."""
    path = Path(os.environ.get("ProgramData", r"C:\ProgramData")) / "LegacySensor" / "Logs" / "lpscam_service.log"
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - 16384))
            data = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    return data.splitlines()[-max_lines:]


def build_report(facts: dict, checks: Sequence[Check], *, app_version: str = "", log_lines: Optional[Sequence[str]] = None) -> str:
    """Plain text to paste into an issue."""
    lines = [
        "LPSCam diagnostics report",
        f"Date: {datetime.datetime.now():%Y-%m-%d %H:%M}",
        f"App: {app_version or 'unknown'}",
        f"Service: {facts.get('service_version') or 'unknown'}",
        f"Windows: {platform.release()} ({platform.version()})",
        f"Processor: {_cpu_name()} ({os.cpu_count()} threads)",
        "",
    ]
    tags = {OK: "[ OK ]", WARN: "[WARN]", FAIL: "[FAIL]", INFO: "[INFO]", SKIP: "[SKIP]"}
    for c in checks:
        lines.append(f"{tags.get(c.status, '[ ?? ]')} {c.title}: {c.detail}")
        if c.hint:
            lines.append(f"       {c.hint}")
    tail = service_log_tail() if log_lines is None else list(log_lines)
    if tail:
        lines += ["", "Last service log lines:", *tail]
    return sanitize("\n".join(lines)) + "\n"


__all__ = [
    "Check",
    "FAIL",
    "INFO",
    "MIN_LUMA_OK",
    "OK",
    "SKIP",
    "StreamResult",
    "WARN",
    "build_report",
    "collect_facts",
    "find_service_exe",
    "frame_luma",
    "overall_status",
    "problems_first",
    "query_windows_service_state",
    "quick_checks",
    "run_stream_test",
    "sanitize",
    "service_log_tail",
    "stream_checks",
    "summarize_bodies",
    "summarize_video",
]
