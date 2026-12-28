"""
Theme Palette and Custom Typography for LPSCam SDK Qt 6 UI.
Matches the Crisp White & PlayStation Blue (#0052B4) Light Mode and
Obsidian Slate & Luminous Blue Dark Mode of Legacy PSCam Sensor.
"""
from __future__ import annotations

import os

from assets import FONTS_DIR

FONT_TITLE = "Kanit"
FONT_HEADING = "National Park"
FONT_BODY = "Inter Tight"

PALETTE_LIGHT = {
    "ps_blue": "#0052B4",
    "ps_blue_hover": "#004296",
    "ps_blue_active": "#003377",
    "ps_blue_tint": "#EDF4FF",
    "ps_blue_tint_hover": "#DCEBFF",
    "ps_blue_tint_pressed": "#C7E0FF",
    "ps_blue_border": "#BFDBFE",
    "spec_badge_border": "#D7E7FF",
    "blue_pastel": "#EAF2FA",
    "blue_pastel_hover": "#DCEAF8",
    "blue_dark": "#1D3557",
    "bg_window": "#F5F5F7",
    "bg_sidebar": "#FBFBFD",
    "bg_card": "#FFFFFF",
    "bg_card_subtle": "#FAFAFC",
    "bg_card_hover": "#FFFFFF",
    "bg_input_focus": "#FFFFFF",
    "bg_popup": "#FFFFFF",
    "bg_sidebar_btn": "rgba(255, 255, 255, 0.80)",
    "bg_sidebar_btn_hover": "rgba(240, 244, 252, 0.92)",
    "border_subtle": "#E6E6EB",
    "border_active": "#0052B4",
    "input_bg": "#F5F5F7",
    "input_border": "#D2D2D7",
    "btn_sec_hover": "#EAEAF0",
    "btn_sec_pressed": "#DFDFE6",
    "btn_cta_disabled_bg": "#D2D2D7",
    "btn_cta_disabled_fg": "#8E8E93",
    "tab_gray_act": "#FFFFFF",
    "tab_gray_border": "#D2D2D7",
    "tab_gray_hover": "#EFEFF4",
    "slider_groove": "#E5E5EA",
    "slider_handle": "#FFFFFF",
    "scrollbar_handle": "#D1D1D6",
    "scrollbar_hover": "#AEAEB2",
    "tooltip_bg": "#1D1D1F",
    "tooltip_fg": "#FFFFFF",
    "tooltip_border": "#3A3A3C",
    "text_main": "#1D1D1F",
    "text_muted": "#6E6E73",
    "text_dim": "#8E8E93",
    "text_white": "#FFFFFF",
    "text_nav_sub_active": "#D8E8FF",
    "status_ok": "#16A34A",
    "status_ok_bg": "#DCFCE7",
    "status_ok_border": "#BBF7D0",
    "status_warn": "#D97706",
    "status_warn_bg": "#FFFBEB",
    "status_warn_border": "#FDE68A",
    "status_err": "#DC2626",
    "status_err_bg": "#FEE2E2",
    "status_err_border": "#FECACA",
}

PALETTE_DARK = {
    "ps_blue": "#1A73E8",
    "ps_blue_hover": "#3384EC",
    "ps_blue_active": "#145EC0",
    "ps_blue_tint": "#1A2B47",
    "ps_blue_tint_hover": "#213659",
    "ps_blue_tint_pressed": "#28426C",
    "ps_blue_border": "#2E4F82",
    "spec_badge_border": "#2B4670",
    "blue_pastel": "#1D2A3F",
    "blue_pastel_hover": "#253550",
    "blue_dark": "#8AB8FF",
    "bg_window": "#12151C",
    "bg_sidebar": "#171B24",
    "bg_card": "#1C212C",
    "bg_card_subtle": "#181D27",
    "bg_card_hover": "#232A38",
    "bg_input_focus": "#222836",
    "bg_popup": "#1C212C",
    "bg_sidebar_btn": "rgba(34, 41, 56, 0.85)",
    "bg_sidebar_btn_hover": "rgba(46, 56, 76, 0.95)",
    "border_subtle": "#262E3E",
    "border_active": "#3B82F6",
    "input_bg": "#151922",
    "input_border": "#343E52",
    "btn_sec_hover": "#262E3E",
    "btn_sec_pressed": "#2E384B",
    "btn_cta_disabled_bg": "#252C3A",
    "btn_cta_disabled_fg": "#656F84",
    "tab_gray_act": "#232A38",
    "tab_gray_border": "#343E52",
    "tab_gray_hover": "#202634",
    "slider_groove": "#2B3345",
    "slider_handle": "#F2F4F8",
    "scrollbar_handle": "#374155",
    "scrollbar_hover": "#4B5872",
    "tooltip_bg": "#232A38",
    "tooltip_fg": "#F2F4F8",
    "tooltip_border": "#3A455C",
    "text_main": "#F2F4F8",
    "text_muted": "#9BA3B4",
    "text_dim": "#727B8E",
    "text_white": "#FFFFFF",
    "text_nav_sub_active": "#DCEBFF",
    "status_ok": "#4ADE80",
    "status_ok_bg": "#132E21",
    "status_ok_border": "#1F5238",
    "status_warn": "#FBBF24",
    "status_warn_bg": "#332611",
    "status_warn_border": "#59411A",
    "status_err": "#F87171",
    "status_err_bg": "#35171C",
    "status_err_border": "#5C262E",
}

PALETTE = dict(PALETTE_LIGHT)
_CURRENT_DARK_MODE = False


def is_dark_mode() -> bool:
    return bool(_CURRENT_DARK_MODE)


def apply_theme_palette(dark_mode: bool = False) -> bool:
    global _CURRENT_DARK_MODE
    _CURRENT_DARK_MODE = bool(dark_mode)
    PALETTE.clear()
    PALETTE.update(PALETTE_DARK if _CURRENT_DARK_MODE else PALETTE_LIGHT)
    return _CURRENT_DARK_MODE


def load_custom_fonts_win32() -> None:
    if os.name != "nt" or not FONTS_DIR.exists():
        return
    try:
        import ctypes
        for ttf_path in sorted(FONTS_DIR.glob("*.ttf")):
            ctypes.windll.gdi32.AddFontResourceExW(str(ttf_path.resolve()), 0x10, 0)
    except Exception:
        pass


def load_custom_fonts_qt() -> dict:
    load_custom_fonts_win32()
    families = {"title": FONT_TITLE, "heading": FONT_HEADING, "body": FONT_BODY}
    if not FONTS_DIR.exists():
        return families
    try:
        from PySide6.QtGui import QFontDatabase
        loaded = []
        for ttf_path in sorted(FONTS_DIR.glob("*.ttf")):
            fid = QFontDatabase.addApplicationFont(str(ttf_path.resolve()))
            if fid >= 0:
                loaded.extend(QFontDatabase.applicationFontFamilies(fid))
        for fam in loaded:
            low = fam.lower()
            if "kanit" in low:
                families["title"] = fam
            elif "national park" in low:
                families["heading"] = fam
            elif "inter tight" in low:
                families["body"] = fam
    except Exception:
        pass
    return families


def build_app_palette(dark_mode: bool | None = None):
    from PySide6 import QtGui
    if dark_mode is not None:
        apply_theme_palette(bool(dark_mode))
    pal = QtGui.QPalette()
    pal.setColor(QtGui.QPalette.ColorRole.Window, QtGui.QColor(PALETTE["bg_window"]))
    pal.setColor(QtGui.QPalette.ColorRole.WindowText, QtGui.QColor(PALETTE["text_main"]))
    pal.setColor(QtGui.QPalette.ColorRole.Base, QtGui.QColor(PALETTE["bg_card"]))
    pal.setColor(QtGui.QPalette.ColorRole.AlternateBase, QtGui.QColor(PALETTE["input_bg"]))
    pal.setColor(QtGui.QPalette.ColorRole.ToolTipBase, QtGui.QColor(PALETTE["tooltip_bg"]))
    pal.setColor(QtGui.QPalette.ColorRole.ToolTipText, QtGui.QColor(PALETTE["tooltip_fg"]))
    pal.setColor(QtGui.QPalette.ColorRole.Text, QtGui.QColor(PALETTE["text_main"]))
    pal.setColor(QtGui.QPalette.ColorRole.Button, QtGui.QColor(PALETTE["bg_card"]))
    pal.setColor(QtGui.QPalette.ColorRole.ButtonText, QtGui.QColor(PALETTE["text_main"]))
    pal.setColor(QtGui.QPalette.ColorRole.BrightText, QtGui.QColor(PALETTE["ps_blue"]))
    pal.setColor(QtGui.QPalette.ColorRole.Highlight, QtGui.QColor(PALETTE["ps_blue"]))
    pal.setColor(QtGui.QPalette.ColorRole.HighlightedText, QtGui.QColor("#FFFFFF"))
    pal.setColor(QtGui.QPalette.ColorGroup.Disabled, QtGui.QPalette.ColorRole.Text, QtGui.QColor(PALETTE["text_dim"]))
    pal.setColor(
        QtGui.QPalette.ColorGroup.Disabled, QtGui.QPalette.ColorRole.ButtonText, QtGui.QColor(PALETTE["text_dim"])
    )
    pal.setColor(
        QtGui.QPalette.ColorGroup.Disabled, QtGui.QPalette.ColorRole.WindowText, QtGui.QColor(PALETTE["text_dim"])
    )
    return pal


def apply_windows_titlebar_theme(hwnd: int, dark_mode: bool) -> bool:
    if os.name != "nt" or not hwnd:
        return False
    try:
        import ctypes
        val = ctypes.c_int(1 if dark_mode else 0)
        dwmapi = ctypes.windll.dwmapi
        hr = dwmapi.DwmSetWindowAttribute(ctypes.c_void_p(int(hwnd)), 20, ctypes.byref(val), ctypes.sizeof(val))
        if hr != 0:
            hr = dwmapi.DwmSetWindowAttribute(ctypes.c_void_p(int(hwnd)), 19, ctypes.byref(val), ctypes.sizeof(val))
        return hr == 0
    except Exception:
        return False


__all__ = [
    "FONT_TITLE",
    "FONT_HEADING",
    "FONT_BODY",
    "PALETTE_LIGHT",
    "PALETTE_DARK",
    "PALETTE",
    "is_dark_mode",
    "apply_theme_palette",
    "load_custom_fonts_qt",
    "build_app_palette",
    "apply_windows_titlebar_theme",
]
