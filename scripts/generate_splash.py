"""Generate the dark-studio PyInstaller native splash screen (assets/splash.png).

Automatically draws the application icon, product name ("AutoFancam Studio"),
current version synced with `core.paths.APP_VERSION`, and reserves a clean
footer band for dynamic `pyi_splash` loading status text.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.paths import APP_NAME, APP_VERSION

SPLASH_WIDTH = 560
SPLASH_HEIGHT = 300
SPLASH_TEXT_POS = (26, 279)


def _load_font(size: int, bold: bool = False):
    from PIL import ImageFont

    candidates = (
        [
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\seguisb.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
        ]
    )
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def generate_splash_image(
    output_path: str | Path | None = None,
    app_name: str = APP_NAME,
    version: str = APP_VERSION,
    icon_path: str | Path | None = None,
) -> Path:
    """Render and save the native PyInstaller splash PNG synced to `version`."""
    import numpy as np
    from PIL import Image, ImageDraw

    out = Path(output_path) if output_path is not None else (ROOT / "assets" / "splash.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    ico = Path(icon_path) if icon_path is not None else (ROOT / "assets" / "app_icon.ico")

    w, h = SPLASH_WIDTH, SPLASH_HEIGHT

    # Deep dark studio gradient + subtle stage-light radial accents (avoid #FF00FF magenta)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yn = yy / float(max(1, h - 1))
    xn = xx / float(max(1, w - 1))

    # Base vertical dark gradient (#0D1017 -> #141A27)
    r = 13.0 + 7.0 * yn
    g = 16.0 + 10.0 * yn
    b = 23.0 + 16.0 * yn

    # Subtle blue glow top-left behind icon
    d1 = ((xn - 0.18) ** 2) / 0.11 + ((yn - 0.36) ** 2) / 0.18
    glow1 = np.exp(-d1 * 1.8)
    r += 18.0 * glow1
    g += 46.0 * glow1
    b += 92.0 * glow1

    # Subtle rose-violet concert accent top-right
    d2 = ((xn - 0.86) ** 2) / 0.16 + ((yn - 0.24) ** 2) / 0.20
    glow2 = np.exp(-d2 * 2.0)
    r += 58.0 * glow2
    g += 20.0 * glow2
    b += 66.0 * glow2

    rgb = np.stack([r, g, b], axis=-1)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    # Guard against Windows PyInstaller splash transparent key #FF00FF
    mag_mask = (rgb[:, :, 0] == 255) & (rgb[:, :, 1] == 0) & (rgb[:, :, 2] == 255)
    if np.any(mag_mask):
        rgb[mag_mask, 2] = 254

    img = Image.fromarray(rgb, mode="RGB").convert("RGBA")
    draw = ImageDraw.Draw(img)

    # Top accent gradient stripe (3px: blue -> indigo -> rose)
    for x in range(w):
        t = x / float(max(1, w - 1))
        if t < 0.5:
            u = t * 2.0
            cr = int(37 + (99 - 37) * u)
            cg = int(99 + (102 - 99) * u)
            cb = int(235 + (241 - 235) * u)
        else:
            u = (t - 0.5) * 2.0
            cr = int(99 + (236 - 99) * u)
            cg = int(102 + (72 - 102) * u)
            cb = int(241 + (153 - 241) * u)
        draw.line([(x, 0), (x, 2)], fill=(cr, cg, cb, 255))

    # Reserved dark status footer band for dynamic `pyi_splash` loading text
    footer_y = 248
    draw.rectangle([(0, footer_y), (w, h)], fill=(10, 12, 18, 255))
    draw.line([(0, footer_y), (w, footer_y)], fill=(34, 42, 60, 255), width=1)

    # Outer crisp frame border
    draw.rectangle([(0, 0), (w - 1, h - 1)], outline=(45, 56, 78, 255), width=1)

    # App icon card on left
    icon_box_x, icon_box_y, icon_box_sz = 38, 72, 102
    draw.rounded_rectangle(
        (icon_box_x, icon_box_y, icon_box_x + icon_box_sz, icon_box_y + icon_box_sz),
        radius=22,
        fill=(18, 22, 33, 235),
        outline=(59, 76, 112, 220),
        width=2,
    )
    if ico.is_file():
        try:
            with Image.open(ico) as ico_img:
                icon_rgba = ico_img.convert("RGBA").resize(
                    (86, 86), Image.Resampling.LANCZOS
                )
            img.alpha_composite(icon_rgba, (icon_box_x + 8, icon_box_y + 8))
        except Exception:
            pass
    else:
        # Fallback geometric viewfinder glyph when icon file is absent
        cx = icon_box_x + icon_box_sz // 2
        cy = icon_box_y + icon_box_sz // 2
        draw.rounded_rectangle(
            (cx - 20, cy - 32, cx + 20, cy + 32),
            radius=6,
            outline=(96, 165, 250, 255),
            width=3,
        )
        draw.ellipse((cx - 10, cy - 10, cx + 10, cy + 10), fill=(236, 72, 153, 255))

    # Text block on right
    tx = 166
    font_title = _load_font(28, bold=True)
    font_ver = _load_font(13, bold=True)
    font_sub = _load_font(13, bold=False)
    font_tag = _load_font(11, bold=False)

    draw.text((tx, 76), str(app_name), font=font_title, fill=(248, 250, 252, 255))

    # Version pill synced to APP_VERSION (exact optical vertical centering via textbbox)
    ver_label = f"v{str(version).strip().lstrip('vV')}"
    vb = draw.textbbox((0, 0), ver_label, font=font_ver)
    tw_v = vb[2] - vb[0]
    th_v = vb[3] - vb[1]
    pad_x, pad_y = 12, 5
    vw = tw_v + pad_x * 2
    vh = th_v + pad_y * 2
    vx0, vy0 = tx, 118
    draw.rounded_rectangle(
        (vx0, vy0, vx0 + vw, vy0 + vh),
        radius=vh // 2,
        fill=(24, 42, 78, 240),
        outline=(59, 130, 246, 220),
        width=1,
    )
    draw.text(
        (vx0 + pad_x - vb[0], vy0 + pad_y - vb[1]),
        ver_label,
        font=font_ver,
        fill=(147, 197, 253, 255),
    )

    # Subtitle & feature line
    draw.text(
        (tx, 154),
        "AI Concert & Stage Fancam Workstation",
        font=font_sub,
        fill=(186, 198, 218, 255),
    )
    draw.text(
        (tx, 180),
        "Dual-Lock AI Tracking  ·  HDR→SDR  ·  33³ LUT  ·  GPU Export",
        font=font_tag,
        fill=(115, 132, 160, 255),
    )

    # Save opaque RGB PNG (PyInstaller Splash requires PNG without transparency conflicts)
    final_rgb = img.convert("RGB")
    final_rgb.save(str(out), format="PNG", optimize=True)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate AutoFancam Studio splash PNG.")
    parser.add_argument("--output", type=str, default=str(ROOT / "assets" / "splash.png"))
    parser.add_argument("--version", type=str, default=APP_VERSION)
    args = parser.parse_args(argv)
    out = generate_splash_image(output_path=args.output, version=args.version)
    print(f"Generated splash image: {out} (v{args.version})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
