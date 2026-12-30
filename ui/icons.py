"""
Supersampled High-DPI Icon Renderers for LPSCam SDK Qt 6 UI.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import tempfile

import numpy as np
from PIL import Image, ImageDraw

from assets import ICON_INFO_PATH, ICON_PSCAMERA_PATH, ICON_RELOAD_PATH, ICON_SETTINGS_PATH


def render_svg_icon_pil(svg_path: Path, size=(18, 18), color_hex: str = "#0052B4", scale: int = 4):
    """Renders an SVG asset tinted to `color_hex` using Qt QSvgRenderer into an RGBA PIL.Image."""
    if not svg_path or not Path(svg_path).is_file():
        return None
    try:
        from PySide6.QtCore import QByteArray, Qt
        from PySide6.QtGui import QImage, QPainter
        from PySide6.QtSvg import QSvgRenderer
        from PySide6.QtWidgets import QApplication

        if QApplication.instance() is None:
            return None

        svg_text = Path(svg_path).read_text(encoding="utf-8", errors="replace")
        svg_text = re.sub(r'fill="(?!none)[^"]*"', f'fill="{color_hex}"', svg_text)
        svg_text = re.sub(r'stroke="(?!none)[^"]*"', f'stroke="{color_hex}"', svg_text)
        if "fill=" not in svg_text and "stroke=" not in svg_text:
            svg_text = svg_text.replace("<svg", f'<svg fill="{color_hex}"', 1)

        pw, ph = size[0] * scale, size[1] * scale
        renderer = QSvgRenderer(QByteArray(svg_text.encode("utf-8")))
        if not renderer.isValid():
            return None
        qimg = QImage(pw, ph, QImage.Format.Format_RGBA8888)
        qimg.fill(Qt.GlobalColor.transparent)
        painter = QPainter(qimg)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        renderer.render(painter)
        painter.end()
        raw = qimg.constBits().tobytes()
        return Image.frombytes("RGBA", (pw, ph), raw, "raw", "RGBA")
    except Exception:
        return None


def _recolor_icon_png(
    png_path: Path,
    target_box=(38, 26),
    color=(255, 255, 255),
    scale: int = 4,
    fit_ratio: float = 1.0,
):
    if not png_path or not Path(png_path).is_file():
        return None
    try:
        im = Image.open(png_path).convert("RGBA")
        arr = np.array(im)
        has_alpha = bool(arr[:, :, 3].min() < 250)
        if has_alpha:
            alpha = arr[:, :, 3]
        else:
            lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
            alpha = np.clip((lum - 15) / (180 - 15) * 255, 0, 255).astype(np.uint8)

        out = np.zeros_like(arr)
        out[:, :, 0] = color[0]
        out[:, :, 1] = color[1]
        out[:, :, 2] = color[2]
        out[:, :, 3] = alpha

        colored = Image.fromarray(out, "RGBA")
        bbox = colored.getbbox()
        if not bbox:
            return None
        cropped = colored.crop(bbox)

        bw, bh = target_box[0] * scale, target_box[1] * scale
        fit_scale = min(bw / cropped.width, bh / cropped.height) * fit_ratio
        new_w = max(1, int(cropped.width * fit_scale))
        new_h = max(1, int(cropped.height * fit_scale))
        resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

        canvas = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
        canvas.paste(resized, ((bw - new_w) // 2, (bh - new_h) // 2))
        return canvas
    except Exception:
        return None


def generate_pscam_icons_pil(target_box=(38, 26), scale: int = 4, dark_mode: bool = False):
    """Returns `(pil_active, pil_inactive)` for the PlayStation 4 Camera preview nav card."""
    inact_rgb = (124, 179, 255) if dark_mode else (0, 67, 156)
    cutout_rgba = (23, 27, 36, 255) if dark_mode else (221, 240, 247, 255)

    act = _recolor_icon_png(ICON_PSCAMERA_PATH, target_box=target_box, color=(255, 255, 255), scale=scale)
    inact = _recolor_icon_png(ICON_PSCAMERA_PATH, target_box=target_box, color=inact_rgb, scale=scale)
    if act is not None and inact is not None:
        return act, inact

    w, h = target_box[0] * scale, target_box[1] * scale

    def _fallback(fg, cutout):
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([int(w * 0.08), int(h * 0.28), int(w * 0.92), int(h * 0.54)], radius=5 * scale, fill=fg)
        lr = int(3.8 * scale)
        cy = int(h * 0.41)
        d.ellipse([int(w * 0.30) - lr, cy - lr, int(w * 0.30) + lr, cy + lr], fill=cutout)
        d.ellipse([int(w * 0.70) - lr, cy - lr, int(w * 0.70) + lr, cy + lr], fill=cutout)
        d.rectangle([int(w * 0.44), int(h * 0.54), int(w * 0.56), int(h * 0.76)], fill=fg)
        d.rounded_rectangle([int(w * 0.25), int(h * 0.76), int(w * 0.75), int(h * 0.86)], radius=2 * scale, fill=fg)
        return img

    return _fallback((255, 255, 255, 255), (0, 67, 156, 255)), _fallback((*inact_rgb, 255), cutout_rgba)


def generate_body_icons_pil(target_box=(38, 26), scale: int = 4, dark_mode: bool = False):
    """Returns `(pil_active, pil_inactive)` supersampled skeleton/body tracking nav icon."""
    inact_rgb = (124, 179, 255) if dark_mode else (0, 67, 156)
    w, h = target_box[0] * scale, target_box[1] * scale

    def _draw(fg):
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        cx = w // 2
        lw = max(2, int(2.2 * scale))
        jr = int(2.0 * scale)

        # Head circle
        hr = int(3.0 * scale)
        hy = int(h * 0.20)
        d.ellipse([cx - hr, hy - hr, cx + hr, hy + hr], fill=fg)

        # Shoulders, torso, arms raised slightly, legs
        sh_y = int(h * 0.42)
        hp_y = int(h * 0.66)
        ft_y = int(h * 0.89)
        sh_dx = int(w * 0.14)
        hand_dx = int(w * 0.28)
        hand_y = int(h * 0.33)
        hp_dx = int(w * 0.09)
        ft_dx = int(w * 0.14)

        pts = [
            ((cx - sh_dx, sh_y), (cx + sh_dx, sh_y)),
            ((cx, sh_y), (cx, hp_y)),
            ((cx - sh_dx, sh_y), (cx - hand_dx, hand_y)),
            ((cx + sh_dx, sh_y), (cx + hand_dx, hand_y)),
            ((cx - hp_dx, hp_y), (cx - ft_dx, ft_y)),
            ((cx + hp_dx, hp_y), (cx + ft_dx, ft_y)),
        ]
        for p1, p2 in pts:
            d.line([p1, p2], fill=fg, width=lw)

        for jx, jy in (
            (cx - hand_dx, hand_y),
            (cx + hand_dx, hand_y),
            (cx - sh_dx, sh_y),
            (cx + sh_dx, sh_y),
            (cx - ft_dx, ft_y),
            (cx + ft_dx, ft_y),
        ):
            d.ellipse([jx - jr, jy - jr, jx + jr, jy + jr], fill=fg)
        return img

    return _draw((255, 255, 255, 255)), _draw((*inact_rgb, 255))


def _nav_icon_pair(draw, target_box, scale: int, dark_mode: bool):
    """`(pil_active, pil_inactive)` of a nav card icon painted by `draw(ImageDraw, w, h, color)`."""
    inact_rgb = (124, 179, 255) if dark_mode else (0, 67, 156)
    out = []
    for color in ((255, 255, 255, 255), (*inact_rgb, 255)):
        img = Image.new("RGBA", (target_box[0] * scale, target_box[1] * scale), (0, 0, 0, 0))
        draw(ImageDraw.Draw(img), img.width, img.height, color)
        out.append(img)
    return tuple(out)


def generate_diagnostics_icons_pil(target_box=(38, 26), scale: int = 4, dark_mode: bool = False):
    """Returns `(pil_active, pil_inactive)`: a heartbeat line."""

    def _draw(d, w, h, fg):
        lw = max(2, int(2.4 * scale))
        pts = [(0.10, 0.55), (0.30, 0.55), (0.40, 0.28), (0.53, 0.86), (0.65, 0.42), (0.71, 0.55), (0.90, 0.55)]
        px = [(w * x, h * y) for x, y in pts]
        d.line(px, fill=fg, width=lw, joint="curve")
        for x, y in (px[0], px[-1]):
            d.ellipse([x - lw / 2, y - lw / 2, x + lw / 2, y + lw / 2], fill=fg)

    return _nav_icon_pair(_draw, target_box, scale, dark_mode)


def generate_room_icons_pil(target_box=(38, 26), scale: int = 4, dark_mode: bool = False):
    """Returns `(pil_active, pil_inactive)`: the camera's view cone from above with a player in it."""

    def _draw(d, w, h, fg):
        lw = max(2, int(1.9 * scale))
        d.rounded_rectangle([w * 0.40, h * 0.06, w * 0.60, h * 0.20], radius=scale, fill=fg)
        d.line([(w * 0.42, h * 0.27), (w * 0.17, h * 0.92)], fill=fg, width=lw)
        d.line([(w * 0.58, h * 0.27), (w * 0.83, h * 0.92)], fill=fg, width=lw)
        r = 3.6 * scale
        d.ellipse([w / 2 - r, h * 0.68 - r, w / 2 + r, h * 0.68 + r], fill=fg)

    return _nav_icon_pair(_draw, target_box, scale, dark_mode)


def generate_more_icon_pil(size=(18, 18), scale: int = 4, dark_mode: bool = False):
    """Returns `(pil_normal, pil_hover)` horizontal three-dots ("more") icons for the settings button."""
    w, h = size[0] * scale, size[1] * scale
    normal_rgb = (176, 186, 206) if dark_mode else (110, 110, 115)
    hover_rgb = (26, 115, 232) if dark_mode else (0, 82, 180)
    r = 1.6 * scale
    cy = h / 2.0

    def _draw(rgb):
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        for fx in (0.22, 0.50, 0.78):
            cx = w * fx
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(*rgb, 255))
        return img

    return _draw(normal_rgb), _draw(hover_rgb)


def generate_settings_tab_icons_pil(size=(18, 18), scale: int = 4, dark_mode: bool = False):
    """Returns `(gear_act, gear_inact, info_act, info_inact)` icons for the Settings page tabs."""
    act_hex = "#1A73E8" if dark_mode else "#0052B4"
    inact_hex = "#B0BACE" if dark_mode else "#6E6E73"
    act_rgb = tuple(int(act_hex[i:i + 2], 16) for i in (1, 3, 5))
    inact_rgb = tuple(int(inact_hex[i:i + 2], 16) for i in (1, 3, 5))
    w, h = size[0] * scale, size[1] * scale

    def _blank():
        return Image.new("RGBA", (w, h), (0, 0, 0, 0))

    gear_act = render_svg_icon_pil(ICON_SETTINGS_PATH, size=size, color_hex=act_hex, scale=scale) or _blank()
    gear_inact = render_svg_icon_pil(ICON_SETTINGS_PATH, size=size, color_hex=inact_hex, scale=scale) or _blank()
    info_act = _recolor_icon_png(ICON_INFO_PATH, target_box=size, color=act_rgb, scale=scale) or _blank()
    info_inact = _recolor_icon_png(ICON_INFO_PATH, target_box=size, color=inact_rgb, scale=scale) or _blank()
    return gear_act, gear_inact, info_act, info_inact


def generate_status_icons_pil(size=(38, 38), scale: int = 4, dark_mode: bool = False):
    """Returns `(pil_err, pil_ok, pil_warn)` supersampled circular status badges."""
    w, h = size[0] * scale, size[1] * scale
    pad = int(1.5 * scale)
    cx, cy = w / 2, h / 2

    if dark_mode:
        err_fill, err_out, err_fg = (58, 23, 29, 255), (127, 45, 56, 255), (248, 113, 113, 255)
        ok_fill, ok_out, ok_fg = (19, 46, 33, 255), (36, 94, 65, 255), (74, 222, 128, 255)
        warn_fill, warn_out, warn_fg = (56, 40, 16, 255), (112, 80, 28, 255), (251, 191, 36, 255)
    else:
        err_fill, err_out, err_fg = (254, 226, 226, 255), (252, 165, 165, 255), (220, 38, 38, 255)
        ok_fill, ok_out, ok_fg = (209, 250, 229, 255), (134, 239, 172, 255), (5, 150, 105, 255)
        warn_fill, warn_out, warn_fg = (254, 243, 199, 255), (252, 211, 77, 255), (217, 119, 6, 255)

    img_err = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d_err = ImageDraw.Draw(img_err)
    d_err.ellipse([pad, pad, w - pad, h - pad], fill=err_fill, outline=err_out, width=int(1.2 * scale))
    r = int(7.5 * scale)
    lw = int(3.2 * scale)
    d_err.line([(cx - r, cy - r), (cx + r, cy + r)], fill=err_fg, width=lw)
    d_err.line([(cx - r, cy + r), (cx + r, cy - r)], fill=err_fg, width=lw)
    cr = lw / 2.0
    for px, py in ((cx - r, cy - r), (cx + r, cy + r), (cx - r, cy + r), (cx + r, cy - r)):
        d_err.ellipse([px - cr, py - cr, px + cr, py + cr], fill=err_fg)

    img_ok = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d_ok = ImageDraw.Draw(img_ok)
    d_ok.ellipse([pad, pad, w - pad, h - pad], fill=ok_fill, outline=ok_out, width=int(1.2 * scale))
    pts = [
        (cx - int(7 * scale), cy + int(0.5 * scale)),
        (cx - int(2 * scale), cy + int(5.5 * scale)),
        (cx + int(7.5 * scale), cy - int(4.5 * scale)),
    ]
    d_ok.line(pts, fill=ok_fg, width=lw, joint="curve")
    d_ok.ellipse([pts[0][0] - cr, pts[0][1] - cr, pts[0][0] + cr, pts[0][1] + cr], fill=ok_fg)
    d_ok.ellipse([pts[2][0] - cr, pts[2][1] - cr, pts[2][0] + cr, pts[2][1] + cr], fill=ok_fg)

    img_warn = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d_warn = ImageDraw.Draw(img_warn)
    d_warn.ellipse([pad, pad, w - pad, h - pad], fill=warn_fill, outline=warn_out, width=int(1.2 * scale))
    d_warn.line([(cx, cy - int(7 * scale)), (cx, cy + int(1.5 * scale))], fill=warn_fg, width=lw)
    d_warn.ellipse([cx - cr, cy - int(7 * scale) - cr, cx + cr, cy - int(7 * scale) + cr], fill=warn_fg)
    d_warn.ellipse([cx - cr, cy + int(1.5 * scale) - cr, cx + cr, cy + int(1.5 * scale) + cr], fill=warn_fg)
    d_warn.ellipse([cx - cr, cy + int(4.5 * scale) - cr, cx + cr, cy + int(4.5 * scale) + cr], fill=warn_fg)

    return img_err, img_ok, img_warn


def generate_reload_icon_pil(size=(15, 15), scale: int = 4, dark_mode: bool = False):
    act_hex = "#7CB3FF" if dark_mode else "#00439C"
    dis_hex = "#565F72" if dark_mode else "#94A3B8"
    act = render_svg_icon_pil(ICON_RELOAD_PATH, size=size, color_hex=act_hex, scale=scale)
    dis = render_svg_icon_pil(ICON_RELOAD_PATH, size=size, color_hex=dis_hex, scale=scale)
    if act is not None and dis is not None:
        return act, dis

    w, h = size[0] * scale, size[1] * scale

    def _fallback(col):
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        pad = int(w * 0.16)
        d.arc([pad, pad, w - pad, h - pad], start=35, end=330, fill=col, width=max(2, int(2.0 * scale)))
        return img

    return (
        act or _fallback((124, 179, 255, 255) if dark_mode else (0, 67, 156, 255)),
        dis or _fallback((86, 95, 114, 255) if dark_mode else (148, 163, 184, 255)),
    )


def tint_rgba_image_pil(img_path: Path, color_rgb=(242, 244, 248)):
    if not img_path or not Path(img_path).is_file():
        return None
    try:
        im = Image.open(img_path).convert("RGBA")
        arr = np.array(im)
        out = np.zeros_like(arr)
        out[:, :, 0] = color_rgb[0]
        out[:, :, 1] = color_rgb[1]
        out[:, :, 2] = color_rgb[2]
        out[:, :, 3] = arr[:, :, 3]
        return Image.fromarray(out, "RGBA")
    except Exception:
        return None


def get_dropdown_arrow_url(arrow_path: Path, dark_mode: bool = False) -> str:
    if not dark_mode or not arrow_path or not Path(arrow_path).is_file():
        return str(arrow_path).replace("\\", "/")
    try:
        src_path = Path(arrow_path)
        digest = hashlib.sha256(src_path.read_bytes()).hexdigest()[:8]
        out_path = Path(tempfile.gettempdir()) / f"lpscam_sdk_arrow_dark_{digest}.png"
        if not out_path.exists():
            tinted = tint_rgba_image_pil(src_path, color_rgb=(176, 186, 206))
            if tinted is not None:
                tinted.save(out_path, format="PNG")
        if out_path.exists():
            return str(out_path).replace("\\", "/")
    except Exception:
        pass
    return str(arrow_path).replace("\\", "/")


__all__ = [
    "generate_body_icons_pil",
    "generate_diagnostics_icons_pil",
    "generate_more_icon_pil",
    "generate_pscam_icons_pil",
    "generate_reload_icon_pil",
    "generate_room_icons_pil",
    "generate_settings_tab_icons_pil",
    "generate_status_icons_pil",
    "get_dropdown_arrow_url",
    "render_svg_icon_pil",
    "tint_rgba_image_pil",
]
