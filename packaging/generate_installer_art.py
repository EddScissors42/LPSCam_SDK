"""
Generates PlayStation-Blue multi-DPI BMP artwork for the Inno Setup 6 installer
(WizardImageFile sidebar + WizardSmallImageFile top-right header badge).
Writes outputs to `build/installer_art/` so tracked repository assets stay clean.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from version import __version__  # noqa: E402

SIDEBAR_SIZES: dict[int, tuple[int, int]] = {
    100: (164, 314),
    150: (246, 459),
    200: (328, 604),
}

SMALL_SIZES: dict[int, tuple[int, int]] = {
    100: (55, 58),
    150: (83, 80),
    200: (110, 106),
}


def _load_font(filename: str, size_px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_path = ROOT_DIR / "assets" / "fonts" / filename
    if font_path.is_file():
        try:
            return ImageFont.truetype(str(font_path), size=max(8, int(size_px)))
        except Exception:
            pass
    return ImageFont.load_default()


def _load_white_camera_icon(target_w: int, target_h: int) -> Image.Image:
    icon_path = ROOT_DIR / "assets" / "icons" / "device_pscamera.png"
    src = Image.open(icon_path).convert("RGBA")
    # The PNG is a white glyph on an opaque near-black background: use its luminance as the mask,
    # otherwise the whole canvas turns into a solid white block.
    if src.getchannel("A").getextrema()[0] == 255:
        lum = src.convert("L").point(lambda v: 0 if v < 60 else min(255, (v - 60) * 255 // 140))
        src = Image.new("RGBA", src.size, (255, 255, 255, 0))
        src.putalpha(lum)
    bbox = src.getchannel("A").getbbox()
    if bbox:
        src = src.crop(bbox)
    ratio = min(target_w / max(1, src.width), target_h / max(1, src.height))
    nw = max(1, int(round(src.width * ratio)))
    nh = max(1, int(round(src.height * ratio)))
    resized = src.resize((nw, nh), Image.Resampling.LANCZOS)
    alpha = resized.getchannel("A")
    white = Image.new("RGBA", (nw, nh), (255, 255, 255, 255))
    white.putalpha(alpha)
    return white


def _make_vertical_gradient(w: int, h: int, top_rgb: tuple[int, int, int], bot_rgb: tuple[int, int, int]) -> Image.Image:
    img = Image.new("RGBA", (w, h))
    draw = ImageDraw.Draw(img)
    denom = max(1, h - 1)
    for y in range(h):
        t = y / denom
        r = int(round(top_rgb[0] + (bot_rgb[0] - top_rgb[0]) * t))
        g = int(round(top_rgb[1] + (bot_rgb[1] - top_rgb[1]) * t))
        b = int(round(top_rgb[2] + (bot_rgb[2] - top_rgb[2]) * t))
        draw.line([(0, y), (w, y)], fill=(r, g, b, 255))
    return img


def render_sidebar_bmp(width: int, height: int) -> Image.Image:
    """Renders the vertical PlayStation Blue welcome/finish sidebar artwork."""
    scale = width / 164.0
    bg = _make_vertical_gradient(width, height, (0, 82, 180), (0, 42, 108))

    # Subtle decorative soft-blue arcs for PlayStation SDK visual depth
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    r1 = int(125 * scale)
    od.ellipse(
        [-int(40 * scale), height - int(115 * scale), -int(40 * scale) + r1 * 2, height - int(115 * scale) + r1 * 2],
        fill=(255, 255, 255, 18),
    )
    r2 = int(90 * scale)
    od.ellipse(
        [width - int(80 * scale), -int(55 * scale), width - int(80 * scale) + r2 * 2, -int(55 * scale) + r2 * 2],
        fill=(120, 190, 255, 22),
    )
    bg = Image.alpha_composite(bg, overlay)

    # PlayStation 4 Camera white silhouette badge
    cam = _load_white_camera_icon(int(98 * scale), int(64 * scale))
    cam_x = (width - cam.width) // 2
    cam_y = int(48 * scale)
    bg.alpha_composite(cam, (cam_x, cam_y))

    draw = ImageDraw.Draw(bg)
    f_title = _load_font("Kanit-SemiBold.ttf", int(20 * scale))
    f_sub = _load_font("Kanit-Regular.ttf", int(11 * scale))
    f_foot = _load_font("Kanit-Regular.ttf", int(9.5 * scale))

    title = "LPSCam SDK"
    tb = draw.textbbox((0, 0), title, font=f_title)
    tw = tb[2] - tb[0]
    ty = cam_y + cam.height + int(18 * scale)
    draw.text(((width - tw) // 2, ty), title, font=f_title, fill=(255, 255, 255, 255))

    sub = "for PlayStation©Camera"
    sb = draw.textbbox((0, 0), sub, font=f_sub)
    sw = sb[2] - sb[0]
    sy = ty + (tb[3] - tb[1]) + int(8 * scale)
    draw.text(((width - sw) // 2, sy), sub, font=f_sub, fill=(210, 230, 255, 240))

    # Thin divider accent
    div_y = sy + (sb[3] - sb[1]) + int(16 * scale)
    pad_x = int(28 * scale)
    draw.line([(pad_x, div_y), (width - pad_x, div_y)], fill=(255, 255, 255, 65), width=max(1, int(round(scale))))

    # Bottom metadata footer
    foot1 = "WinUSB Driver & SDK"
    foot2 = f"v{__version__}"
    f1b = draw.textbbox((0, 0), foot1, font=f_foot)
    f2b = draw.textbbox((0, 0), foot2, font=f_foot)
    draw.text(
        ((width - (f1b[2] - f1b[0])) // 2, height - int(40 * scale)),
        foot1,
        font=f_foot,
        fill=(195, 220, 255, 220),
    )
    draw.text(
        ((width - (f2b[2] - f2b[0])) // 2, height - int(24 * scale)),
        foot2,
        font=f_foot,
        fill=(170, 205, 255, 200),
    )

    return bg.convert("RGB")


def render_small_bmp(width: int, height: int) -> Image.Image:
    """Renders the inner-page header badge from the real LPSCam app icon on the white header."""
    canvas = Image.new("RGBA", (width, height), (255, 255, 255, 255))
    with Image.open(ROOT_DIR / "assets" / "icons" / "app_icon.ico") as icon:
        icon.size = max(icon.info.get("sizes", {(256, 256)}))
        src = icon.convert("RGBA")
    bbox = src.getchannel("A").getbbox()
    if bbox:
        src = src.crop(bbox)
    side = max(1, int(min(width, height) * 0.86))
    src = src.resize((side, side), Image.Resampling.LANCZOS)
    canvas.alpha_composite(src, ((width - side) // 2, (height - side) // 2))
    return canvas.convert("RGB")


def generate_all(output_dir: Path) -> list[Path]:
    """Generates all 100%/150%/200% DPI sidebar and small header BMP files into `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for dpi, (w, h) in SIDEBAR_SIZES.items():
        p = output_dir / f"wizard_sidebar_{dpi}.bmp"
        render_sidebar_bmp(w, h).save(p, format="BMP")
        written.append(p)

    for dpi, (w, h) in SMALL_SIZES.items():
        p = output_dir / f"wizard_small_{dpi}.bmp"
        render_small_bmp(w, h).save(p, format="BMP")
        written.append(p)

    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate PlayStation Blue BMP artwork for Inno Setup.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT_DIR / "build" / "installer_art",
        help="Destination directory for generated BMPs.",
    )
    args = parser.parse_args(argv)
    files = generate_all(args.output_dir)
    for f in files:
        print(f"[OK] Generated {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
