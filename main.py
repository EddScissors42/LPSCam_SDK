"""
LPSCam SDK — Entry Point & CLI Utility.
Launches LPSCam Camera Viewer directly on the instant Camera Preview tab by default.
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
        prog="lpscam-viewer",
        description="LPSCam SDK — PlayStation 4 Camera Viewer & Driver Utility",
    )
    p.add_argument("--version", action="store_true", help="Print version and exit")
    p.add_argument("--preview", action="store_true", help="Open directly on Camera Preview (default)")
    p.add_argument("--body", action="store_true", help="Open directly on ONNX Body Tracking")
    p.add_argument("--driver", action="store_true", help="Open directly on Camera Driver status & repair")
    p.add_argument("--status", action="store_true", help="Print hardware, WinUSB driver, and firmware status as JSON")
    p.add_argument("--install-driver", action="store_true", help="Install or repair the WinUSB driver (UAC prompt)")
    p.add_argument("--uninstall-driver", action="store_true", help="Uninstall LPSCam's WinUSB driver package")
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

    if args.uninstall_driver:
        from lpscam_sdk import PS4DriverInstaller

        ok, msg = PS4DriverInstaller.uninstall_own_driver()
        print(msg)
        return 0 if ok else 1

    from ui import launch_app

    if args.body and not args.preview:
        initial_page = "body"
    elif args.driver and not args.preview:
        initial_page = "driver"
    else:
        initial_page = "preview"
    return launch_app(initial_page=initial_page)


if __name__ == "__main__":
    sys.exit(main())
