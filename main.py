"""
LPSCam SDK — Entry Point & CLI Utility.
Launches LPSCam Preview directly on the instant Camera Preview tab by default.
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
        description="LPSCam SDK — LPSCam Preview & Driver Utility",
    )
    p.add_argument("--version", action="store_true", help="Print version and exit")
    p.add_argument("--preview", action="store_true", help="Open directly on Camera Preview (default)")
    p.add_argument("--body", action="store_true", help="Open directly on ONNX Body Tracking")
    p.add_argument("--room", action="store_true", help="Open directly on Room Setup")
    p.add_argument("--diagnostics", action="store_true", help="Open directly on Diagnostics")
    p.add_argument("--diagnose", action="store_true",
                   help="Run the full check without a window, print the report and save it to the logs folder")
    p.add_argument("--status", action="store_true", help="Print hardware, WinUSB driver, and firmware status as JSON")
    p.add_argument("--install-driver", action="store_true", help="Install or repair the WinUSB driver (UAC prompt)")
    p.add_argument("--uninstall-driver", action="store_true", help="Uninstall LPSCam's WinUSB driver package")
    p.add_argument("--ensure-firmware", action="store_true", help="Download and SHA-256 verify OV580 firmware.bin")
    return p


# Only these: a window tied to a terminal would close with it
_PRINTING_OPTIONS = ("-h", "--help", "--version", "--status", "--diagnose", "--ensure-firmware")


def _use_parent_console() -> None:
    """The installed LPSCamViewer.exe is a window program without a console: print to the terminal that started it."""
    if sys.stdout is not None or sys.platform != "win32":
        return
    import ctypes

    if ctypes.windll.kernel32.AttachConsole(-1):  # ATTACH_PARENT_PROCESS
        sys.stdout = sys.stderr = open("CONOUT$", "w", encoding="utf-8", buffering=1)  # noqa: SIM115 - lives as long as the program


def _run_diagnose() -> int:
    """Full check for when the window does not open. Exit code 0 unless a check failed."""
    from lpscam_sdk import create_camera_backend, get_logs_dir, open_in_shell
    from lpscam_sdk import diagnostics as diag

    facts = diag.collect_facts()
    checks = diag.quick_checks(facts)
    if (facts.get("hardware") or {}).get("state") == "READY":
        checks += diag.stream_checks(diag.run_stream_test(create_camera_backend))
    report = diag.build_report(facts, checks, app_version=WINDOW_TITLE)
    path = get_logs_dir() / "lpscam_diagnostics.txt"
    path.write_text(report, encoding="utf-8")
    if sys.stdout is not None:
        print(report)
        print(f"Saved to: {path}")
    else:
        open_in_shell(path)  # LPSCamViewer.exe has no console of its own
    return 1 if diag.overall_status(checks) == diag.FAIL else 0


def main(argv: list[str] | None = None) -> int:
    given = sys.argv[1:] if argv is None else argv
    if any(a.split("=")[0] in _PRINTING_OPTIONS for a in given):
        _use_parent_console()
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

    if args.diagnose:
        return _run_diagnose()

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
    elif args.room and not args.preview:
        initial_page = "room"
    elif args.diagnostics and not args.preview:
        initial_page = "diagnostics"
    else:
        initial_page = "preview"
    return launch_app(initial_page=initial_page)


if __name__ == "__main__":
    sys.exit(main())
