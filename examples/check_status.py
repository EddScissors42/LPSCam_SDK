"""
LPSCam SDK Example — Check PlayStation 4 Camera hardware, WinUSB driver, and OV580 firmware status.

Run directly from `%LPSCAM_SDK_DIR%\\SDK\\examples\\` or the repository root:
    py check_status.py
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

# Allow running directly without `pip install` when launched from the SDK folder or repo
_HERE = Path(__file__).resolve().parent
for _candidate in (_HERE.parent / "python", _HERE.parent):
    if (_candidate / "lpscam_sdk").is_dir() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from lpscam_sdk import PS4DriverInstaller, PS4UsbDevice  # noqa: E402


def main() -> int:
    report = {
        "hardware": PS4UsbDevice.probe_hardware_status(),
        "driver": PS4DriverInstaller.get_driver_install_info(use_cache=False),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
