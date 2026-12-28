"""
LPSCam SDK — Assets and Driver Package Path Resolvers.
"""
import sys
from pathlib import Path

if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
    ROOT_DIR = Path(sys._MEIPASS)
    ASSETS_DIR = ROOT_DIR / "assets"
else:
    ASSETS_DIR = Path(__file__).resolve().parent

ICONS_DIR = ASSETS_DIR / "icons"
FONTS_DIR = ASSETS_DIR / "fonts"
DRIVER_DIR = ASSETS_DIR / "driver"

DRIVER_INF_PATH = DRIVER_DIR / "legacy_pscam_device.inf"

ICON_APP_ICO_PATH = ICONS_DIR / "app_icon.ico" if (ICONS_DIR / "app_icon.ico").exists() else None
ICON_PSCAMERA_PATH = ICONS_DIR / "device_pscamera.png"
ICON_SETTINGS_PATH = ICONS_DIR / "tab_settings.svg"
ICON_ARROW_DOWN_PATH = (
    ICONS_DIR / "ui_arrow_down.png" if (ICONS_DIR / "ui_arrow_down.png").exists() else ICONS_DIR / "ui_arrow_down.svg"
)
ICON_RELOAD_PATH = ICONS_DIR / "ui_reload.svg"
ICON_INFO_PATH = ICONS_DIR / "ui_information.png"
ICON_USB_PATH = ICONS_DIR / "usb.png"

__all__ = [
    "ASSETS_DIR",
    "ICONS_DIR",
    "FONTS_DIR",
    "DRIVER_DIR",
    "DRIVER_INF_PATH",
    "ICON_APP_ICO_PATH",
    "ICON_PSCAMERA_PATH",
    "ICON_SETTINGS_PATH",
    "ICON_ARROW_DOWN_PATH",
    "ICON_RELOAD_PATH",
    "ICON_INFO_PATH",
    "ICON_USB_PATH",
]
