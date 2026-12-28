"""
LPSCam SDK — Entry Point & CLI Utility.
Launches the PlayStation 4 Camera Driver Manager & Instant Live Preview Qt 6 UI
(automatically opening the First-Start Installer Wizard if the driver is not installed yet).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from version import WINDOW_TITLE  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="lpscam-sdk",
        description="LPSCam SDK — PlayStation 4 Camera Driver Installer & Live Preview",
    )
    p.add_argument("--version", action="store_true", help="Print version and exit")
    p.add_argument("--setup", action="store_true", help="Open directly in the First-Start Setup Wizard")
    p.add_argument("--status", action="store_true", help="Print hardware, WinUSB driver, and firmware status as JSON")
    p.add_argument("--install-driver", action="store_true", help="Install or repair the WinUSB driver (UAC prompt)")
    p.add_argument("--ensure-firmware", action="store_true", help="Download and SHA-256 verify OV580 firmware.bin")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.version:
        print(WINDOW_TITLE)
        return 0

    if args.status:
        from lpscam_sdk import PS4DriverInstaller, PS4UsbDevice

        payload = {
            "version": WINDOW_TITLE,
            "hardware": PS4UsbDevice.probe_hardware_status(),
            "driver": PS4DriverInstaller.get_driver_install_info(use_cache=False),
        }
        print(json.dumps(payload, indent=2))
        return 0

    if args.ensure_firmware:
        from lpscam_sdk import PS4FirmwareManager

        fw = PS4FirmwareManager.ensure_firmware(allow_download=True)
        if fw is None:
            print("[ERROR] Could not locate or download verified OV580 firmware.bin.", file=sys.stderr)
            return 1
        print(f"[OK] Verified OV580 firmware ready at: {PS4FirmwareManager.get_primary_firmware_path()}")
        return 0

    if args.install_driver:
        from lpscam_sdk import PS4DriverInstaller

        res = PS4DriverInstaller.install_or_repair_driver_detailed(force_reinstall=False)
        print(res.get("message", ""))
        return 0 if res.get("ok") else 1

    from ui import launch_app

    return launch_app(force_setup=bool(args.setup))


if __name__ == "__main__":
    sys.exit(main())
