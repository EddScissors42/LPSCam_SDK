"""
Qt 6 Stylesheet (QSS) Builder for LPSCam SDK.
Replicates Legacy PSCam Sensor's Light & Dark Mode visual system via PALETTE tokens.
"""
from __future__ import annotations

from ui.theme import PALETTE, PALETTE_DARK, PALETTE_LIGHT


def build_main_stylesheet(
    font_body: str,
    font_heading: str,
    arrow_url: str,
    dark_mode: bool | None = None,
) -> str:
    p = PALETTE if dark_mode is None else (PALETTE_DARK if dark_mode else PALETTE_LIGHT)
    return f"""
        QMainWindow, QWidget#centralWidget {{
            background-color: {p["bg_window"]};
            color: {p["text_main"]};
            font-family: '{font_body}', 'Segoe UI', sans-serif;
        }}
        QToolTip {{
            background-color: {p["tooltip_bg"]};
            color: {p["tooltip_fg"]};
            border: 1px solid {p["tooltip_border"]};
            border-radius: 8px;
            padding: 6px 10px;
            font-family: '{font_body}', sans-serif;
            font-size: 11px;
            font-weight: 500;
        }}
        QFrame#sidebar {{
            background-color: {p["bg_sidebar"]};
            border-right: 1px solid {p["border_subtle"]};
        }}
        QFrame[class="card"] {{
            background-color: {p["bg_card"]};
            border: 1px solid {p["border_subtle"]};
            border-radius: 14px;
        }}
        QFrame[class="status_balloon"] {{
            background-color: {p["bg_card"]};
            border: 1px solid {p["border_subtle"]};
            border-radius: 14px;
        }}
        QPushButton[class="btn_cta"] {{
            background-color: {p["ps_blue"]};
            color: #FFFFFF;
            font-family: '{font_heading}', sans-serif;
            font-weight: 600;
            font-size: 14px;
            letter-spacing: 0.4px;
            border-radius: 12px;
            padding: 12px 18px;
            border: none;
        }}
        QPushButton[class="btn_cta"]:hover {{
            background-color: {p["ps_blue_hover"]};
        }}
        QPushButton[class="btn_cta"]:pressed {{
            background-color: {p["ps_blue_active"]};
        }}
        QPushButton[class="btn_cta"]:disabled {{
            background-color: {p["btn_cta_disabled_bg"]};
            color: {p["btn_cta_disabled_fg"]};
        }}
        QPushButton[class="btn_danger"] {{
            background-color: #DC2626;
            color: #FFFFFF;
            font-family: '{font_heading}', sans-serif;
            font-weight: 600;
            font-size: 14px;
            letter-spacing: 0.4px;
            border-radius: 12px;
            padding: 12px 18px;
            border: none;
        }}
        QPushButton[class="btn_danger"]:hover {{
            background-color: #B91C1C;
        }}
        QPushButton[class="btn_danger"]:pressed {{
            background-color: #991B1B;
        }}
        QPushButton[class="btn_secondary"] {{
            background-color: {p["input_bg"]};
            color: {p["text_main"]};
            font-family: '{font_heading}', sans-serif;
            font-weight: 600;
            font-size: 11px;
            border-radius: 10px;
            padding: 7px 14px;
            border: 1px solid {p["border_subtle"]};
        }}
        QPushButton[class="btn_secondary"]:hover {{
            background-color: {p["btn_sec_hover"]};
            border-color: {p["input_border"]};
        }}
        QPushButton[class="btn_secondary"]:pressed {{
            background-color: {p["btn_sec_pressed"]};
        }}
        QPushButton[class="btn_secondary"]:focus {{
            border-color: {p["ps_blue"]};
        }}
        QPushButton[class="btn_secondary"]:disabled {{
            background-color: {p["input_bg"]};
            color: {p["text_muted"]};
        }}
        QPushButton[class="btn_balloon_action"] {{
            background-color: {p["bg_card"]};
            color: {p["ps_blue"]};
            font-family: '{font_heading}', sans-serif;
            font-weight: 600;
            font-size: 12px;
            border: 1px solid {p["border_subtle"]};
            border-radius: 12px;
            padding: 10px 18px;
            text-align: center;
        }}
        QPushButton[class="btn_balloon_action"]:hover {{
            background-color: {p["ps_blue_tint"]};
            border-color: {p["ps_blue_border"]};
        }}
        QPushButton[class="btn_balloon_action"]:pressed {{
            background-color: {p["ps_blue_tint_hover"]};
        }}
        QPushButton[class="btn_balloon_action"]:disabled {{
            background-color: {p["input_bg"]};
            color: {p["text_muted"]};
            border-color: {p["border_subtle"]};
        }}
        QComboBox {{
            background-color: {p["input_bg"]};
            color: {p["text_main"]};
            font-family: '{font_body}', sans-serif;
            border: 1px solid {p["input_border"]};
            border-radius: 9px;
            padding: 5px 12px;
            font-size: 12px;
        }}
        QComboBox:hover, QComboBox:on {{
            background-color: {p["bg_input_focus"]};
            border-color: {p["ps_blue"]};
        }}
        QComboBox:disabled {{
            border-color: {p["border_subtle"]};
            color: {p["text_muted"]};
        }}
        QComboBox::drop-down {{
            subcontrol-origin: padding;
            subcontrol-position: top right;
            width: 26px;
            border: none;
            background: transparent;
            border-top-right-radius: 8px;
            border-bottom-right-radius: 8px;
        }}
        QComboBox::down-arrow {{
            image: url("{arrow_url}");
            width: 9px;
            height: 6px;
        }}
        QComboBox QAbstractItemView {{
            background-color: {p["bg_popup"]};
            color: {p["text_main"]};
            selection-background-color: {p["ps_blue"]};
            selection-color: #FFFFFF;
            border: 1px solid {p["input_border"]};
            border-radius: 10px;
            padding: 4px;
            outline: none;
        }}
        QScrollArea {{
            background: transparent;
            border: none;
        }}
        QScrollBar:vertical {{
            border: none;
            background: transparent;
            width: 6px;
            margin: 2px 0px;
        }}
        QScrollBar::handle:vertical {{
            background: {p["scrollbar_handle"]};
            min-height: 28px;
            border-radius: 3px;
        }}
        QScrollBar::handle:vertical:hover {{
            background: {p["scrollbar_hover"]};
        }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
            height: 0px;
            background: none;
        }}
        QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
            background: none;
        }}
    """


__all__ = ["build_main_stylesheet"]
