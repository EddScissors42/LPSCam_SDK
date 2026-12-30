"""
Read-only PlayStation 4 Camera driver status texts for LPSCam Preview.
Pure helper (no Qt): maps the hardware probe and driver info dicts to the titles, pills and
row texts shown in Settings > General. Driver install, repair and removal are handled only by
LPSCam SDK Setup (the installer), never from the app.
"""
from __future__ import annotations


def describe_driver_status(hw_status: dict, drv_info: dict) -> dict:
    """Pure mapping from hardware/driver probe results to the texts shown in Settings > General."""
    hw = dict(hw_status or {})
    drv = dict(drv_info or {})
    state = str(hw.get("state") or "DISCONNECTED")
    installed = bool(drv.get("installed", False))
    fw_present = bool(drv.get("firmware_present", hw.get("firmware_cached", False)))

    if state == "READY":
        icon = "ok"
        title = "PlayStation 4 Camera Ready"
        subtitle = "Connected and ready! Go back to Camera Preview to view your camera live."
        hw_pill = ("ok", "Camera: Connected")
    elif state == "BOOTLOADER_UPLOADING":
        icon = "ok" if installed else "warn"
        title = "PlayStation 4 Camera Connected"
        subtitle = "Driver is ready! Open Camera Preview or launch your game to activate the camera automatically."
        hw_pill = ("ok", "Camera: Connected")
    elif state == "DRIVER_MISSING":
        icon = "warn"
        title = "Driver Needed"
        subtitle = (
            "Your PlayStation 4 Camera is plugged in, but the Windows driver isn't installed. "
            "Run LPSCam SDK Setup again to install it."
        )
        hw_pill = ("warn", "Camera: Needs Driver")
    else:
        icon = "err"
        title = "PlayStation 4 Camera Not Connected"
        subtitle = "Plug your PlayStation 4 Camera into a USB 3.0 port using an AUX-to-USB adapter."
        hw_pill = ("err", "Camera: Disconnected")

    if installed and fw_present:
        drv_pill = ("ok", "Driver: Ready")
        firmware = "Cached — camera firmware is ready."
    elif installed:
        drv_pill = ("warn", "Driver: Ready (Firmware Pending)")
        firmware = "Missing. Open Camera Preview once with internet, or run LPSCam SDK Setup again."
    else:
        drv_pill = ("err", "Driver: Not Installed")
        firmware = "Not available until the driver is installed."

    detail = str(drv.get("status_label") or "").strip()
    if not detail:
        detail = "Installed." if installed else "Not installed. Run LPSCam SDK Setup again to install it."

    return {
        "state": state,
        "icon": icon,
        "title": title,
        "subtitle": subtitle,
        "hw_pill": hw_pill,
        "drv_pill": drv_pill,
        "detail": detail,
        "firmware": firmware,
    }


__all__ = ["describe_driver_status"]
