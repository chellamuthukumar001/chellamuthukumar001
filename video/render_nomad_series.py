"""Unified NOMAD-format Cinetic v3 film renderer for all 6 profile projects.

Every single project shares the exact stunning NOMAD cinematic architecture:
  1. Full-bleed moody dark-studio widescreen hero visual with smooth Ken Burns push
     and volumetric colored orbital glow arc (fx.spill).
  2. Three punchy kinetic phrases paced over a smooth lower gradient scrim
     with a crisp top-left pill badge.
  3. Dramatic diagonal fx.Front advancing matte wipe with glowing colored light edge.
  4. Translucent dark glass end-card over the zoomed/darkened hero frame showing:
       - Project mark / icon on top
       - Bold wide-tracked wordmark
       - Two glowing metric/capability scoreboard cards side-by-side.

Projects (2 x 3 widescreen bento grid):
  1. zorvex-cli      - Z O R V E X     (procedural 3D obsidian-cyan metallic gimbal cube + Z mark)
  2. omnillm         - O M N I L L M   (real glowing prism logo + violet/emerald orbital arcs)
  3. forestlink      - FORESTLINK      (real canopy.jpg moody emerald grade + LoRa signal arc)
  4. nomad-agent     - N O M A D       (bespoke titanium gimbal prism photo + real N logo)
  5. rforce          - R F O R C E     (real aerial flood rescue photo + amber/teal radar arc)
  6. pesticide-rover - TOMAITRIX       (real glowing cyber-tomato + crimson/lime optical arc)

Built with Cinetic v3 fx.py (https://github.com/Leonxlnx/cinetic, MIT License).
"""
import math
import subprocess
import sys
import wave
from pathlib import Path

import cv2 as cv
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR = Path(__file__).resolve().parent
REAL = VIDEO_DIR / "real_assets"
OUT_DIR = ROOT / "assets" / "profile"
MP4_DIR = OUT_DIR / "videos"
PROOF_DIR = VIDEO_DIR / "proof_nomad"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MP4_DIR.mkdir(parents=True, exist_ok=True)
PROOF_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(VIDEO_DIR))
import fx  # noqa: E402

# Video & bento card specs
W, H = 960, 540
FPS = 30
DUR = 5.2
N_FRAMES = int(round(FPS * DUR))  # 156 frames

CARD_W, CARD_H = 630, 326
GUT_X, GUT_B = 7, 10
INNER_W = CARD_W - GUT_X * 2   # 616
INNER_H = CARD_H - GUT_B       # 316
ART_H = 232
GIF_FPS = 10
GIF_STEP = 4                   # 39 crisp frames per card

FONT_DIR = Path(r"C:\Windows\Fonts")


def fnt(name: str, size: int) -> ImageFont.FreeTypeFont:
    for cand in (name, "segoeuib.ttf", "segoeui.ttf", "arial.ttf"):
        p = FONT_DIR / cand
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


F_WORD = fnt("segoeuib.ttf", 46)
F_BEAT = fnt("segoeuib.ttf", 46)
F_NUM = fnt("segoeuib.ttf", 38)
F_EYE = fnt("consolab.ttf", 14)
F_SUB_CARD = fnt("consolab.ttf", 15)
F_CARD_T = fnt("segoeuib.ttf", 22)
F_CARD_S = fnt("segoeui.ttf", 15)
F_CARD_B = fnt("consolab.ttf", 14)

CREAM = (255, 250, 243)
STONE = (188, 186, 194)
MUTED = (142, 142, 154)
CARD_BG = (18, 18, 22)
CARD_LINE = (44, 44, 54)
GOLD_STAR = (255, 210, 140)


def smooth(t: float) -> float:
    x = max(0.0, min(1.0, t))
    return x * x * (3.0 - 2.0 * x)


def ease_in_out(t: float) -> float:
    x = max(0.0, min(1.0, t))
    return 4 * x**3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def draw_star(d: ImageDraw.ImageDraw, cx: float, cy: float, r_out: float, fill):
    pts = []
    r_in = r_out * 0.42
    for i in range(10):
        a = -math.pi / 2 + i * (math.pi / 5)
        r = r_out if i % 2 == 0 else r_in
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    d.polygon(pts, fill=fill)


def draw_center(d: ImageDraw.ImageDraw, text: str, font, cy: float, fill, cx: float = W / 2, shadow=True):
    bb = d.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    x = cx - tw / 2 - bb[0]
    y = cy - th / 2 - bb[1]
    if shadow:
        d.text((x + 2, y + 3), text, font=font, fill=(0, 0, 0, 190))
    d.text((x, y), text, font=font, fill=fill)


def draw_pill(d: ImageDraw.ImageDraw, text: str, x: int, y: int, accent):
    bb = d.textbbox((0, 0), text, font=F_EYE)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    d.rounded_rectangle((x, y, x + tw + 26, y + th + 16), radius=8, fill=(8, 12, 20, 205), outline=(*accent, 210), width=1)
    d.text((x + 13, y + 7 - bb[1]), text, font=F_EYE, fill=(*accent, 255))


def load_cover(path: Path, zoom=1.0, pan_x=0.0, pan_y=0.0) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    sw, sh = im.size
    sc = max(W / sw, H / sh) * zoom
    nw, nh = int(round(sw * sc)), int(round(sh * sc))
    rz = im.resize((nw, nh), Image.Resampling.LANCZOS)
    x0 = int(round(max(0, nw - W) * max(0.0, min(1.0, 0.5 + pan_x))))
    y0 = int(round(max(0, nh - H) * max(0.0, min(1.0, 0.5 + pan_y))))
    return np.asarray(rz.crop((x0, y0, x0 + W, y0 + H)), np.uint8)


def grade_photo(arr: np.ndarray, tint, tint_amt=0.18, vig=0.40, contrast=1.12, dark=0.92) -> np.ndarray:
    f = arr.astype(np.float32)
    f = f * (1 - tint_amt) + np.array(tint, np.float32)[None, None, :] * tint_amt
    f = (f - 128.0) * contrast + 128.0
    f *= dark
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r2 = ((xx - W / 2) / (W * 0.58)) ** 2 + ((yy - H / 2) / (H * 0.6)) ** 2
    v = np.clip(1.0 - vig * r2, 0.30, 1.0)[..., None]
    return np.clip(f * v, 0, 255).astype(np.uint8)


def scrim_bottom(arr: np.ndarray, strength=0.72, start_frac=0.44) -> np.ndarray:
    yy = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]
    a = np.clip((yy - start_frac) / (1.0 - start_frac), 0.0, 1.0) ** 1.3 * strength
    return np.clip(arr.astype(np.float32) * (1.0 - a), 0, 255).astype(np.uint8)


def draw_orbital_arc(base_rgb: np.ndarray, color, phase: float, tilt_deg: float = -22, rx=225, ry=92, gain=0.82) -> np.ndarray:
    """NOMAD-style glowing neon orbital calibration arc with fx.spill bloom."""
    arc = np.zeros((H, W), np.float32)
    pts = []
    rad_t = math.radians(tilt_deg)
    ct, st = math.cos(rad_t), math.sin(rad_t)
    start = phase * 2 * math.pi
    span = math.pi * 1.42
    for i in range(90):
        a = start + (i / 89.0) * span
        x0 = rx * math.cos(a)
        y0 = ry * math.sin(a)
        px = int(round(W / 2 + x0 * ct - y0 * st))
        py = int(round(H / 2 + x0 * st + y0 * ct))
        pts.append((px, py))
    for i in range(len(pts) - 1):
        w = 3 if 0.15 < i / len(pts) < 0.85 else 2
        cv.line(arc, pts[i], pts[i + 1], 1.0, w, cv.LINE_AA)
    out = fx.spill(base_rgb, arc, color, radius=24, gain=gain)
    # Crisp bright white-hot core line
    core = np.clip(arc * 0.78, 0.0, 1.0)[..., None]
    hot = np.array([min(255, int(color[c] * 0.55 + 255 * 0.45)) for c in range(3)], np.float32)
    return np.clip(out.astype(np.float32) * (1 - core) + hot * core, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Hero Plate Builders (each project's rich studio visual base)
# ---------------------------------------------------------------------------

def make_zorvex_studio_bg() -> np.ndarray:
    """Procedural 3D-lit dark brushed-titanium gimbal + faceted obsidian core for Zorvex CLI."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx - W / 2) / (H * 0.5)
    ny = (yy - H / 2) / (H * 0.5)
    r = np.hypot(nx, ny)
    # Deep obsidian-navy studio background with directional cyan/indigo key light
    g1 = np.exp(-((nx + 0.5) ** 2 + (ny + 0.35) ** 2) * 0.65)
    g2 = np.exp(-((nx - 0.65) ** 2 + (ny - 0.3) ** 2) * 0.75)
    bg = np.zeros((H, W, 3), np.float32)
    bg[..., 0] = 6 + g1 * 14 + g2 * 22
    bg[..., 1] = 10 + g1 * 48 + g2 * 24
    bg[..., 2] = 18 + g1 * 68 + g2 * 62
    img = np.clip(bg, 0, 255).astype(np.uint8)

    # Outer concentric brushed-steel gimbal rings with metallic specular shading
    for rad, thick, ang_off, shade in ((222, 16, 0.25, 1.0), (176, 12, -0.45, 0.85)):
        ring_mask = np.zeros((H, W), np.float32)
        cv.ellipse(ring_mask, (W // 2, H // 2), (int(rad * 1.12), int(rad * 0.86)), ang_off * 40, 0, 360, 1.0, thick, cv.LINE_AA)
        # Metallic anisotropic highlight along top-left & bottom-right
        spec = np.clip(0.28 + 0.72 * np.abs(np.cos(np.arctan2(ny, nx) - 0.6)), 0, 1) * shade
        metal = np.stack([
            (38 + 125 * spec) * ring_mask,
            (48 + 145 * spec) * ring_mask,
            (66 + 170 * spec) * ring_mask,
        ], axis=-1)
        m = (ring_mask > 0.05)[..., None]
        img = np.where(m, np.clip(metal, 0, 255).astype(np.uint8), img)

    # Smooth smoked-obsidian glass sphere with crisp dual studio rim reflections
    sph_r = 0.56
    inside = r < sph_r
    nz = np.sqrt(np.clip(sph_r * sph_r - nx * nx - ny * ny, 0.0, 1.0)) / sph_r
    snx, sny = nx / sph_r, ny / sph_r
    # Smooth Phong + Fresnel reflections (no blocky quantization!)
    l1 = np.clip(snx * -0.58 + sny * -0.52 + nz * 0.62, 0.0, 1.0)
    l2 = np.clip(snx * 0.70 + sny * 0.30 + nz * 0.64, 0.0, 1.0)
    spec1 = (np.clip(snx * -0.45 + sny * -0.48 + nz * 0.75, 0.0, 1.0)) ** 26
    spec2 = (np.clip(snx * 0.62 + sny * 0.36 + nz * 0.70, 0.0, 1.0)) ** 18
    fres = (1.0 - np.clip(nz, 0.0, 1.0)) ** 2.6
    facet_rgb = np.stack([
        8 + l1 * 18 + l2 * 26 + fres * 28 + spec1 * 145 + spec2 * 95,
        14 + l1 * 56 + l2 * 30 + fres * 105 + spec1 * 210 + spec2 * 90,
        24 + l1 * 76 + l2 * 82 + fres * 135 + spec1 * 230 + spec2 * 185,
    ], axis=-1)
    img[inside] = np.clip(facet_rgb[inside], 0, 255).astype(np.uint8)
    # Soft crisp glass edge + center subtle cyan Z reflection
    cv.circle(img, (W // 2, H // 2), int(sph_r * H * 0.5), (90, 195, 228), 2, cv.LINE_AA)
    return img


def make_logo_mark_zorvex(size=84) -> Image.Image:
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((3, 3, size - 4, size - 4), radius=18, fill=(12, 19, 34, 240), outline=(56, 189, 248, 220), width=3)
    p = int(size * 0.27)
    xL, xR, yT, yB = p, size - p, p, size - p
    w = max(8, size // 9)
    d.line((xL, yT, xR, yT, xL, yB, xR, yB), fill=(34, 211, 238, 255), width=w, joint="curve")
    d.line((xL + 4, yB, xR, yB), fill=(129, 140, 248, 255), width=w)
    for ex, ey, col in ((xL, yT, (34, 211, 238, 255)), (xR, yT, (34, 211, 238, 255)), (xL, yB, (129, 140, 248, 255)), (xR, yB, (129, 140, 248, 255))):
        r = w // 2
        d.ellipse((ex - r, ey - r, ex + r, ey + r), fill=col)
    return im


def extract_dark_logo(path: Path, target_h=88) -> Image.Image:
    """Turn a logo on dark/black background into crisp screen-blended RGBA."""
    arr = np.asarray(Image.open(path).convert("RGB"), np.uint8)
    lum = np.max(arr, axis=2).astype(np.float32)
    alpha = np.clip((lum - 18.0) / 80.0, 0.0, 1.0)
    ys, xs = np.nonzero(alpha > 0.15)
    rgba = np.dstack([arr, (alpha * 255).astype(np.uint8)])[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    im = Image.fromarray(rgba, "RGBA")
    tw = int(round(im.width * (target_h / im.height)))
    return im.resize((tw, target_h), Image.Resampling.LANCZOS)


def extract_light_logo(path: Path, target_h=84) -> Image.Image:
    """Turn a logo on white background into crisp transparent RGBA."""
    arr = np.asarray(Image.open(path).convert("RGB"), np.uint8)
    lum = np.mean(arr, axis=2)
    alpha = np.clip((242.0 - lum) / 48.0, 0.0, 1.0)
    ys, xs = np.nonzero(alpha > 0.2)
    rgba = np.dstack([arr, (alpha * 255).astype(np.uint8)])[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    im = Image.fromarray(rgba, "RGBA")
    tw = int(round(im.width * (target_h / im.height)))
    return im.resize((tw, target_h), Image.Resampling.LANCZOS)


def make_centered_studio_photo(logo_path: Path, base_rgb, glow_rgb, target_size=390) -> np.ndarray:
    """Composite a glowing real logo onto a deep studio obsidian plate for Ken Burns push."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    g = np.exp(-(((xx - W / 2) / 280) ** 2 + ((yy - H / 2) / 210) ** 2))
    bg = np.zeros((H, W, 3), np.float32)
    for c in range(3):
        bg[..., c] = base_rgb[c] + (glow_rgb[c] - base_rgb[c]) * g * 0.34
    plate = np.clip(bg, 0, 255).astype(np.uint8)

    # Subtle dark brushed-steel concentric rings behind logo (matching NOMAD's titanium vibe!)
    ring = np.zeros((H, W), np.float32)
    cv.ellipse(ring, (W // 2, H // 2), (265, 200), -14, 0, 360, 1.0, 12, cv.LINE_AA)
    cv.ellipse(ring, (W // 2, H // 2), (220, 168), 18, 0, 360, 1.0, 8, cv.LINE_AA)
    nx = (xx - W / 2) / (W * 0.5)
    ny = (yy - H / 2) / (H * 0.5)
    spec = np.clip(0.25 + 0.75 * np.abs(np.cos(np.arctan2(ny, nx) - 0.55)), 0, 1)
    m = (ring > 0.08)[..., None]
    metal = np.stack([26 + 74 * spec, 30 + 78 * spec, 40 + 88 * spec], axis=-1)
    plate = np.where(m, np.clip(metal, 0, 255).astype(np.uint8), plate)

    im = Image.open(logo_path).convert("RGB")
    sc = target_size / max(im.size)
    nw, nh = int(round(im.width * sc)), int(round(im.height * sc))
    lg = np.asarray(im.resize((nw, nh), Image.Resampling.LANCZOS), np.float32)
    px, py = (W - nw) // 2, (H - nh) // 2
    patch = plate[py:py + nh, px:px + nw].astype(np.float32)
    # Screen blend keeps dark studio rings visible behind glowing art!
    screened = 255.0 - (255.0 - patch) * (255.0 - lg) / 255.0
    plate[py:py + nh, px:px + nw] = np.clip(screened, 0, 255).astype(np.uint8)
    return plate


def make_badge_glyph(color, label: str, size=82) -> Image.Image:
    """Clean minimal geometric mark for repos without a standalone logo image."""
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((4, 4, size - 5, size - 5), radius=20, fill=(10, 18, 28, 235), outline=(*color, 225), width=3)
    if label == "FL":
        cx, cy = size // 2, size // 2
        for rad in (24, 15):
            d.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), outline=(*color, 210), width=3)
        d.ellipse((cx - 6, cy - 6, cx + 6, cy + 6), fill=(*color, 255))
    elif label == "RF":
        cx, cy = size // 2, size // 2
        d.polygon([(cx, cy - 22), (cx + 22, cy), (cx, cy + 22), (cx - 22, cy)], outline=(*color, 230), width=3)
        d.ellipse((cx - 7, cy - 7, cx + 7, cy + 7), fill=(*color, 255))
    return im


# ---------------------------------------------------------------------------
# Unified NOMAD-Format Film Engine
# ---------------------------------------------------------------------------

def make_nomad_style_builder(cfg):
    base_plate = cfg["base_fn"]()
    logo_img = cfg["logo_fn"]()
    lw, lh = logo_img.size
    accent = cfg["accent"]
    accent2 = cfg["accent2"]
    tint = cfg["tint"]
    wordmark = cfg["wordmark"]
    beats = cfg["beats"]        # [(badge, headline), x3]
    stats = cfg["stats"]        # [(big, label, color), x2]
    arc_tilt = cfg["arc_tilt"]

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    diag = (xx / W) * 0.7 + (yy / H) * 0.3
    sweep = fx.Front(diag, cell=10, jitter=0.04, seed=cfg["seed"])

    def zoom_plate(p: float, extra_zoom=0.0) -> np.ndarray:
        sc = 1.03 + p * 0.14 + extra_zoom
        M = cv.getRotationMatrix2D((W / 2, H / 2), 0.0, sc)
        M[0, 2] += (p - 0.5) * 26.0
        return cv.warpAffine(base_plate, M, (W, H), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)

    def beat_frame(p: float, badge: str, caption: str) -> np.ndarray:
        raw = zoom_plate(p)
        graded = grade_photo(raw, tint=tint, tint_amt=cfg["tint_amt"], vig=0.36, contrast=1.10, dark=cfg["dark"])
        if cfg.get("arc_gain", 0.80) > 0:
            graded = draw_orbital_arc(graded, accent, phase=p * 0.45 + cfg["arc_off"], tilt_deg=arc_tilt, rx=222, ry=90, gain=cfg.get("arc_gain", 0.80))
        graded = scrim_bottom(graded, strength=0.72, start_frac=0.46)
        im = Image.fromarray(graded)
        d = ImageDraw.Draw(im, "RGBA")
        draw_pill(d, badge, 34, 28, accent)
        draw_center(d, caption, F_BEAT, cy=366, fill=CREAM)
        return np.asarray(im.convert("RGB"), np.uint8)

    def end_card() -> np.ndarray:
        raw = zoom_plate(1.0, extra_zoom=0.08)
        graded = grade_photo(raw, tint=cfg["end_tint"], tint_amt=0.44, vig=0.44, contrast=1.08, dark=0.42)
        if cfg.get("arc_gain", 0.80) > 0:
            graded = draw_orbital_arc(graded, accent, phase=cfg["arc_off"] + 0.55, tilt_deg=arc_tilt, rx=236, ry=96, gain=0.55)
        im = Image.fromarray(graded).convert("RGBA")
        im.alpha_composite(logo_img, (W // 2 - lw // 2, 118))
        d = ImageDraw.Draw(im, "RGBA")
        draw_center(d, wordmark, F_WORD, cy=234, fill=CREAM)
        for i, (big, lbl, col) in enumerate(stats):
            cx0 = 152 + i * 356
            d.rounded_rectangle((cx0, 282, cx0 + 300, 412), radius=18, fill=(*cfg["box_bg"], 228), outline=(*col, 215), width=2)
            draw_center(d, big, F_NUM, cy=334, fill=col, cx=cx0 + 150)
            draw_center(d, lbl, F_SUB_CARD, cy=382, fill=CREAM, cx=cx0 + 150)
        return np.asarray(im.convert("RGB"), np.uint8)

    end_cached = end_card()

    def frame(f: int) -> np.ndarray:
        if f < 30:
            return beat_frame(f / 90.0, beats[0][0], beats[0][1])
        if f < 60:
            return beat_frame(f / 90.0, beats[1][0], beats[1][1])
        if f < 90:
            return beat_frame(f / 90.0, beats[2][0], beats[2][1])
        if f < 112:
            u = ease_in_out((f - 90) / 21.0)
            cov, rim = sweep.at(u, softness=0.025, width=0.05)
            pl = fx.matte(beat_frame(1.0, beats[2][0], beats[2][1]), end_cached, cov)
            return fx.spill(pl, rim, accent2, radius=36, gain=0.82)
        return end_cached

    return frame


# ---------------------------------------------------------------------------
# Card Frame Wrapper & Audio Synthesis
# ---------------------------------------------------------------------------

def make_card_shell(title: str, subtitle: str, badge: str, is_star: bool, accent):
    mask_im = Image.new("L", (CARD_W, CARD_H), 0)
    ImageDraw.Draw(mask_im).rounded_rectangle((GUT_X, 0, GUT_X + INNER_W - 1, INNER_H - 1), radius=16, fill=255)
    mask = np.asarray(mask_im, np.uint8)

    footer = Image.new("RGBA", (CARD_W, CARD_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(footer)
    d.rectangle((GUT_X, ART_H, GUT_X + INNER_W - 1, INNER_H - 1), fill=(*CARD_BG, 255))
    d.line((GUT_X, ART_H, GUT_X + INNER_W - 1, ART_H), fill=(*CARD_LINE, 255), width=1)
    d.rounded_rectangle((GUT_X, 0, GUT_X + INNER_W - 1, INNER_H - 1), radius=16, outline=(52, 52, 64, 255), width=2)

    tx = GUT_X + 20
    d.ellipse((tx, ART_H + 26, tx + 9, ART_H + 35), fill=(*accent, 255))
    d.text((tx + 17, ART_H + 17), title, font=F_CARD_T, fill=(*CREAM, 255))
    d.text((tx, ART_H + 49), subtitle, font=F_CARD_S, fill=(*STONE, 255))

    rx = GUT_X + INNER_W - 20
    if is_star:
        draw_star(d, rx - 28, ART_H + 28, 7.2, (*GOLD_STAR, 255))
        d.text((rx - 14, ART_H + 20), badge, font=F_CARD_B, fill=(*CREAM, 255))
    else:
        bb = d.textbbox((0, 0), badge, font=F_CARD_B)
        d.text((rx - (bb[2] - bb[0]), ART_H + 21), badge, font=F_CARD_B, fill=(*MUTED, 255))
    return mask, np.asarray(footer, np.uint8)


def compose_card(art_rgb: np.ndarray, mask: np.ndarray, footer_rgba: np.ndarray) -> Image.Image:
    sc = max(INNER_W / W, ART_H / H)
    nw, nh = int(round(W * sc)), int(round(H * sc))
    rz = cv.resize(art_rgb, (nw, nh), interpolation=cv.INTER_AREA)
    x0, y0 = (nw - INNER_W) // 2, max(0, (nh - ART_H) // 2)
    crop = rz[y0:y0 + ART_H, x0:x0 + INNER_W]

    canvas = np.zeros((CARD_H, CARD_W, 4), np.uint8)
    canvas[0:ART_H, GUT_X:GUT_X + INNER_W, :3] = crop
    canvas[0:ART_H, GUT_X:GUT_X + INNER_W, 3] = 255

    fa = footer_rgba[..., 3:4].astype(np.float32) / 255.0
    canvas[..., :3] = np.rint(canvas[..., :3] * (1 - fa) + footer_rgba[..., :3] * fa).astype(np.uint8)
    canvas[..., 3] = np.maximum(canvas[..., 3], footer_rgba[..., 3])
    canvas[..., 3] = np.minimum(canvas[..., 3], mask)
    return Image.fromarray(canvas, "RGBA")


def synth_audio(wav_path: Path, root: float, accent: float, seed: int):
    sr = 48000
    n = int(sr * DUR)
    t = np.arange(n, dtype=np.float32) / sr
    L = np.zeros(n, dtype=np.float32)
    R = np.zeros(n, dtype=np.float32)
    # Cinematic NOMAD-style deep brass/glass chord + wipe whoosh + lock impact
    env = np.minimum(1.0, t / 0.35) * np.minimum(1.0, (DUR - t) / 0.85)
    for i, mult in enumerate((0.5, 1.0, 1.5, 2.0)):
        f = root * mult
        det = 0.0038 * (1 if i % 2 == 0 else -1)
        L += np.sin(2 * math.pi * f * (1 + det) * t) * env * (0.16 / (1 + i * 0.35))
        R += np.sin(2 * math.pi * f * (1 - det) * t) * env * (0.16 / (1 + i * 0.35))

    rng = np.random.default_rng(seed)

    def hit(at, f0, f1, dec, amp):
        i0 = int(at * sr)
        ln = min(int(dec * 5 * sr), n - i0)
        lt = np.arange(ln, dtype=np.float32) / sr
        fr = f0 * (f1 / f0) ** (lt / max(0.01, dec))
        s = np.sin(2 * math.pi * np.cumsum(fr) / sr) * np.exp(-lt / dec) * amp
        L[i0:i0 + ln] += s * 0.72
        R[i0:i0 + ln] += s * 0.72

    def whoosh(at, dur, amp):
        i0 = int(at * sr)
        ln = min(int(dur * sr), n - i0)
        lt = np.arange(ln, dtype=np.float32) / sr
        soft = np.convolve(rng.standard_normal(ln).astype(np.float32), np.ones(24, np.float32) / 24.0, mode="same")
        e = np.sin(math.pi * lt / dur) ** 1.6 * amp
        pan = np.linspace(0.2, 0.8, ln, dtype=np.float32)
        L[i0:i0 + ln] += soft * e * np.sqrt(1 - pan)
        R[i0:i0 + ln] += soft * e * np.sqrt(pan)

    hit(0.04, root * 1.1, root * 0.48, 0.24, 0.26)
    hit(1.00, accent * 0.65, root * 0.8, 0.14, 0.14)
    hit(2.00, accent * 0.75, root * 0.8, 0.14, 0.14)
    whoosh(2.92, 0.68, 0.34)
    hit(3.25, accent * 1.05, root * 0.5, 0.42, 0.28)

    peak = max(1e-6, float(max(np.max(np.abs(L)), np.max(np.abs(R)))))
    sc = min(1.0, 0.82 / peak)
    inter = np.empty(n * 2, dtype=np.int16)
    inter[0::2] = np.rint(np.clip(L * sc, -1, 1) * 32767).astype(np.int16)
    inter[1::2] = np.rint(np.clip(R * sc, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(inter.tobytes())


# ---------------------------------------------------------------------------
# All 6 Projects in the Exact NOMAD Cinematic Format
# ---------------------------------------------------------------------------

SERIES = [
    dict(
        slug="zorvex-cli",
        title="Zorvex CLI",
        subtitle="Terminal AI coding agent · live diffs, /undo & MCP.",
        badge="TypeScript", is_star=False,
        wordmark="Z O R V E X",
        accent=(34, 211, 238), accent2=(129, 140, 248),
        tint=(8, 18, 42), end_tint=(4, 10, 28), box_bg=(8, 18, 42),
        tint_amt=0.16, dark=0.98, arc_tilt=-22, arc_off=0.1, seed=11,
        root=110.0, ahz=329.63,
        beats=[
            ("TERMINAL AI CODING AGENT", "BUILD & PLAN"),
            ("REACT + INK · UNIFIED DIFFS", "LIVE DIFFS"),
            ("SNAPSHOTS · MCP READY", "MEMORY & MCP"),
        ],
        stats=[
            ("5+", "AI PROVIDERS", (34, 211, 238)),
            ("/UNDO", "SAFE SNAPSHOTS", (129, 140, 248)),
        ],
        base_fn=make_zorvex_studio_bg,
        logo_fn=lambda: make_logo_mark_zorvex(84),
    ),
    dict(
        slug="omnillm",
        title="omniLLM",
        subtitle="Zero-cost $0.00 OpenRouter gateway & smart routing.",
        badge="Python", is_star=False,
        wordmark="O M N I L L M",
        accent=(139, 92, 246), accent2=(34, 211, 238),
        tint=(14, 10, 34), end_tint=(8, 6, 24), box_bg=(16, 12, 40),
        tint_amt=0.14, dark=0.98, arc_tilt=18, arc_off=0.35, seed=22,
        root=130.81, ahz=392.00,
        beats=[
            ("OPENROUTER AI GATEWAY", "ZERO COST"),
            ("DYNAMIC FREE-MODEL POOL", "SMART ROUTING"),
            ("FASTAPI · SQLITE ANALYTICS", "AUTO FALLBACK"),
        ],
        stats=[
            ("$0.00", "STRICT FREE-ONLY", (52, 211, 153)),
            ("19 / 19", "PYTEST PASSING", (139, 92, 246)),
        ],
        base_fn=lambda: make_centered_studio_photo(REAL / "omnillm-logo.jpg", (7, 6, 18), (118, 84, 246), target_size=395),
        logo_fn=lambda: extract_dark_logo(REAL / "omnillm-logo.jpg", target_h=88),
    ),
    dict(
        slug="forestlink",
        title="ForestLink AI",
        subtitle="Off-grid LoRa mesh & edge-AI connecting Android + ESP32.",
        badge="1", is_star=True,
        wordmark="FORESTLINK",
        accent=(74, 222, 128), accent2=(255, 196, 84),
        tint=(8, 28, 20), end_tint=(6, 20, 14), box_bg=(10, 30, 22),
        tint_amt=0.28, dark=0.88, arc_tilt=-16, arc_off=0.55, seed=33,
        root=98.0, ahz=293.66,
        beats=[
            ("LORA SX1278 · 433 MHz", "OFF-GRID MESH"),
            ("ANDROID + ESP32-S3 NODES", "SOS PREEMPTION"),
            ("ROUTE RELIABILITY ML", "EDGE TELEMETRY"),
        ],
        stats=[
            ("433 MHz", "LORA MESH RF", (74, 222, 128)),
            ("ESP32-S3", "KOTLIN + EDGE AI", (255, 196, 84)),
        ],
        base_fn=lambda: load_cover(REAL / "forestlink-canopy.jpg", zoom=1.14, pan_y=-0.06),
        logo_fn=lambda: make_badge_glyph((74, 222, 128), "FL", size=82),
    ),
    dict(
        slug="nomad-agent",
        title="NOMAD Agent",
        subtitle="Autonomous AI · Trust, Verified Learning & Observability.",
        badge="Python", is_star=False,
        wordmark="N O M A D",
        accent=(255, 106, 0), accent2=(255, 106, 0),
        tint=(10, 26, 62), end_tint=(2, 14, 38), box_bg=(8, 20, 46),
        tint_amt=0.14, dark=0.96, arc_tilt=-20, arc_off=0.0, arc_gain=0.0, seed=44,
        root=98.0, ahz=293.66,
        beats=[
            ("AUTONOMOUS AI AGENT", "TRUST"),
            ("OPENROUTER · PYTHON 3.11+", "VERIFIED LEARNING"),
            ("ZERO TRUST GUARDRAILS", "OBSERVABILITY"),
        ],
        stats=[
            ("24 / 24", "RED-TEAM BLOCKED", (255, 106, 0)),
            ("32 / 32", "EVALS PASSED", (255, 210, 140)),
        ],
        base_fn=lambda: load_cover(REAL / "nomad-hero.jpg", zoom=1.04),
        logo_fn=lambda: extract_light_logo(REAL / "nomad-logo.png", target_h=84),
    ),
    dict(
        slug="rforce",
        title="RForce",
        subtitle="Disaster volunteer coordination & live Leaflet ops map.",
        badge="JavaScript", is_star=False,
        wordmark="R F O R C E",
        accent=(45, 212, 191), accent2=(255, 179, 71),
        tint=(8, 24, 34), end_tint=(6, 18, 28), box_bg=(8, 26, 36),
        tint_amt=0.28, dark=0.84, arc_tilt=16, arc_off=0.72, seed=55,
        root=87.31, ahz=311.13,
        beats=[
            ("DISASTER RELIEF OPS", "COORDINATE"),
            ("SMART VOLUNTEER RANKING", "LIVE OPS MAP"),
            ("SUPABASE · FORESTLINK", "REAL-TIME TELEMETRY"),
        ],
        stats=[
            ("AI RANK", "SMART DISPATCH", (45, 212, 191)),
            ("LEAFLET", "LIVE OPS MAP", (255, 179, 71)),
        ],
        base_fn=lambda: load_cover(REAL / "rforce-rescue-2.png", zoom=1.10, pan_y=0.04),
        logo_fn=lambda: make_badge_glyph((45, 212, 191), "RF", size=82),
    ),
    dict(
        slug="pesticide-rover",
        title="Pesticide Rover",
        subtitle="TomAItrix · ESP32-CAM + FastAPI + ONNX disease sprayer.",
        badge="HTML", is_star=False,
        wordmark="TOMAITRIX",
        accent=(255, 78, 66), accent2=(74, 222, 128),
        tint=(28, 10, 12), end_tint=(18, 6, 8), box_bg=(28, 12, 14),
        tint_amt=0.14, dark=0.98, arc_tilt=-19, arc_off=0.28, seed=66,
        root=123.47, ahz=369.99,
        beats=[
            ("ESP32-CAM · OV2640", "VISION"),
            ("FASTAPI + ONNX INFER", "DETECTION"),
            ("L298N + UDP RELAY PUMP", "PRECISION SPRAY"),
        ],
        stats=[
            ("MJPEG 81", "ESP32-CAM STREAM", (74, 222, 128)),
            ("ONNX+UDP", "REAL-TIME SPRAY", (255, 78, 66)),
        ],
        base_fn=lambda: make_centered_studio_photo(REAL / "tomaito-logo.png", (10, 6, 8), (245, 64, 52), target_size=395),
        logo_fn=lambda: extract_dark_logo(REAL / "tomaito-logo.png", target_h=88),
    ),
]


def render_one(cfg, ffmpeg: str):
    slug = cfg["slug"]
    frame_fn = make_nomad_style_builder(cfg)
    mask, footer = make_card_shell(cfg["title"], cfg["subtitle"], cfg["badge"], cfg["is_star"], cfg["accent"])

    wav_path = VIDEO_DIR / f"_{slug}.wav"
    mp4_path = MP4_DIR / f"{slug}.mp4"
    gif_path = OUT_DIR / f"tile-{slug}.gif"
    synth_audio(wav_path, cfg["root"], cfg["ahz"], cfg["seed"])

    cmd = [
        ffmpeg, "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "medium", "-crf", "22",
        "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-c:a", "aac", "-b:a", "128k", "-ar", "48000",
        "-shortest", "-movflags", "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    gif_frames = []
    for f in range(N_FRAMES):
        fr = frame_fn(f)
        proc.stdin.write(fr.tobytes())
        if f % GIF_STEP == 0:
            gif_frames.append(compose_card(fr, mask, footer))
        if f == 14:
            compose_card(fr, mask, footer).save(PROOF_DIR / f"{slug}_open.png")
        if f == 134:
            compose_card(fr, mask, footer).save(PROOF_DIR / f"{slug}_end.png")

    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore")
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"{slug} failed: {err[-800:]}")

    pal_frames = []
    for im in gif_frames:
        alpha = im.getchannel("A")
        rgb = im.convert("RGB").quantize(colors=96, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.FLOYDSTEINBERG)
        p_im = rgb.convert("P")
        mask_t = Image.eval(alpha, lambda a: 255 if a <= 128 else 0)
        p_im.paste(97, mask_t)
        p_im.info["transparency"] = 97
        pal_frames.append(p_im)

    pal_frames[0].save(
        gif_path,
        save_all=True,
        append_images=pal_frames[1:],
        duration=int(round(1000 / GIF_FPS)),
        loop=0,
        disposal=2,
        optimize=True,
        transparency=97,
    )
    wav_path.unlink(missing_ok=True)
    print(f"  {slug:16s}  mp4={mp4_path.stat().st_size/1024:6.0f} KB   gif={gif_path.stat().st_size/1024:6.0f} KB")


def main():
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    print(f"Rendering {len(SERIES)} unified NOMAD-format Cinetic v3 films...")
    for cfg in SERIES:
        render_one(cfg, ffmpeg)
    print("All 6 NOMAD-format films complete!")


if __name__ == "__main__":
    main()
