"""
Minimal OS and path utilities for LPSCam SDK (zero external package dependencies).
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from typing import Union

APP_DIR_NAME = "LPSCam_SDK"
DATA_DIR_ENV = "LPSCAM_SDK_DATA_DIR"


def hidden_subprocess_kwargs() -> dict:
    """Returns subprocess kwargs that suppress console windows on Windows."""
    if os.name == "nt":
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = 0
        return {
            "creationflags": subprocess.CREATE_NO_WINDOW,
            "startupinfo": si,
        }
    return {}


def get_app_data_dir() -> Path:
    """Returns the writable per-user data directory for LPSCam SDK tools, settings and logs."""
    override = os.environ.get(DATA_DIR_ENV, "").strip()
    if override:
        base = Path(override).expanduser()
    elif os.name == "nt":
        appdata = os.environ.get("APPDATA", "").strip()
        base = (Path(appdata) / APP_DIR_NAME) if appdata else (Path.home() / f".{APP_DIR_NAME.lower()}")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / APP_DIR_NAME
    else:
        base = Path.home() / ".config" / APP_DIR_NAME
    base.mkdir(parents=True, exist_ok=True)
    return base


def get_logs_dir() -> Path:
    logs_dir = get_app_data_dir() / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    return logs_dir


def open_in_shell(target: Union[str, Path]) -> bool:
    """Opens a folder or file with Explorer / Finder / xdg-open. Returns False on failure."""
    path = str(target)
    try:
        if os.name == "nt":
            os.startfile(path)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            subprocess.Popen(["xdg-open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except Exception:
        return False


__all__ = [
    "APP_DIR_NAME",
    "DATA_DIR_ENV",
    "get_app_data_dir",
    "get_logs_dir",
    "hidden_subprocess_kwargs",
    "open_in_shell",
]
