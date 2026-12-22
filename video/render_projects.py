"""Render 8 individual cinematic Cinetic Studio project films & bento GIFs.

Each project gets:
  1. assets/profile/videos/<slug>.mp4  (960x540, 30 fps, 4.8s, H.264 + custom stereo audio)
  2. assets/profile/tile-<slug>.gif    (bento card matching Leonxlnx's 2+3+3 layout, looping seamlessly)

Built using the Cinetic v3 fx.py compositor (https://github.com/Leonxlnx/cinetic, MIT License).
"""
import math
import os
import random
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
OUT_DIR = ROOT / "assets" / "profile"
MP4_DIR = OUT_DIR / "videos"
PROOF_DIR = VIDEO_DIR / "proof_tiles"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MP4_DIR.mkdir(parents=True, exist_ok=True)
PROOF_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(VIDEO_DIR))
import fx  # noqa: E402

# Cinematic MP4 specs
MW, MH = 960, 540
FPS = 30
DUR = 4.8
N_FRAMES = int(round(FPS * DUR))  # 144 frames per project

# Bento GIF specs (matching Leonxlnx 2+3+3 proportions)
WIDE_SIZE = (630, 306)   # inner card 616x298, art 616x208, footer 90
SMALL_SIZE = (420, 256)  # inner card 406x248, art 406x164, footer 84
GIF_FPS = 12
GIF_STEP = max(1, round(FPS / GIF_FPS))

# Colors
CARD_BG = (18, 18, 22)
CARD_BORDER = (40, 40, 48)
CREAM = (255, 250, 243)
STONE = (185, 185, 193)
MUTED = (142, 142, 154)
AMBER = (255, 219, 157)
STAR_GOLD = (255, 210, 140)
CORAL = (255, 116, 78)
MINT = (133, 235, 188)
SKY = (124, 184, 255)
VIOLET = (176, 156, 255)
TEAL = (94, 194, 230)
RED_SOFT = (255, 122, 122)

FONT_DIR = Path(r"C:\Windows\Fonts")


def fnt(name: str, size: int) -> ImageFont.FreeTypeFont:
    for cand in (name, "segoeuib.ttf", "segoeui.ttf", "arial.ttf"):
        p = FONT_DIR / cand
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


# Cached fonts
F_TITLE_LG = fnt("segoeuib.ttf", 52)
F_TITLE_MD = fnt("segoeuib.ttf", 40)
F_EYE = fnt("consolab.ttf", 16)
F_MONO_LG = fnt("consolab.ttf", 21)
F_MONO = fnt("consola.ttf", 17)
F_MONO_SM = fnt("consola.ttf", 14)
F_BODY = fnt("segoeui.ttf", 20)
F_CARD_T_W = fnt("segoeuib.ttf", 22)
F_CARD_S_W = fnt("segoeui.ttf", 16)
F_CARD_B_W = fnt("consolab.ttf", 15)
F_CARD_T_S = fnt("segoeuib.ttf", 20)
F_CARD_S_S = fnt("segoeui.ttf", 14)
F_CARD_B_S = fnt("consolab.ttf", 14)


def smooth(t: float) -> float:
    x = max(0.0, min(1.0, t))
    return x * x * (3.0 - 2.0 * x)


def ease_out(t: float) -> float:
    x = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - x) ** 3


def ease_in_out(t: float) -> float:
    x = max(0.0, min(1.0, t))
    return 4 * x**3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def draw_star(d: ImageDraw.ImageDraw, cx: float, cy: float, r_out: float, fill):
    pts = []
    r_in = r_out * 0.42
    for i in range(10):
        ang = -math.pi / 2 + i * (math.pi / 5)
        r = r_out if i % 2 == 0 else r_in
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    d.polygon(pts, fill=fill)


def draw_centered(d: ImageDraw.ImageDraw, text: str, font, cy: float, fill, cx: float = MW / 2):
    bb = d.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    d.text((cx - tw / 2 - bb[0], cy - th / 2 - bb[1]), text, font=font, fill=fill)


def make_cinema_bg(base_rgb, glow_rgb, glow_xy=(0.5, 0.48), strength=0.22, seed=1) -> np.ndarray:
    """Deep cinematic gradient plate with subtle filmic vignette and floating dust."""
    yy, xx = np.mgrid[0:MH, 0:MW].astype(np.float32)
    dx = (xx - MW * glow_xy[0]) / (MW * 0.46)
    dy = (yy - MH * glow_xy[1]) / (MH * 0.54)
    g = np.exp(-(dx * dx + dy * dy) * 1.35)
    # Vignette
    vx = (xx - MW / 2) / (MW * 0.62)
    vy = (yy - MH / 2) / (MH * 0.62)
    vig = np.clip(1.0 - 0.34 * (vx * vx + vy * vy), 0.55, 1.0)
    out = np.zeros((MH, MW, 3), np.float32)
    for c in range(3):
        out[..., c] = (base_rgb[c] + (glow_rgb[c] - base_rgb[c]) * g * strength) * vig
    img = np.clip(out, 0, 255).astype(np.uint8)
    rng = random.Random(seed)
    for _ in range(42):
        sx = rng.randint(10, MW - 10)
        sy = rng.randint(10, MH - 10)
        a = rng.uniform(0.06, 0.24)
        col = tuple(int(img[sy, sx, c] * (1 - a) + glow_rgb[c] * a) for c in range(3))
        cv.circle(img, (sx, sy), rng.choice((1, 1, 2)), col, -1, cv.LINE_AA)
    return img


def make_dust_layer(seed=1, count=18):
    rng = random.Random(seed)
    return [(rng.uniform(0, MW), rng.uniform(0, MH), rng.uniform(10, 32), rng.uniform(1.5, 4.5), rng.uniform(0.06, 0.22)) for _ in range(count)]


def draw_dust(img: np.ndarray, dust, t: float, color) -> np.ndarray:
    out = img.copy()
    for x0, y0, speed, rad, alpha in dust:
        x = int((x0 + speed * t) % MW)
        y = int((y0 - speed * 0.35 * t) % MH)
        r = max(1, int(rad))
        ov = out.copy()
        cv.circle(ov, (x, y), r, color, -1, cv.LINE_AA)
        cv.addWeighted(ov, alpha, out, 1 - alpha, 0, out)
    return out


def make_title_plate(title: str, tag: str, base_rgb, accent, seed=1) -> np.ndarray:
    """Dramatic opening/closing slate with accent hairline."""
    bg = make_cinema_bg(base_rgb, accent, glow_xy=(0.5, 0.5), strength=0.22, seed=seed)
    im = Image.fromarray(bg)
    d = ImageDraw.Draw(im)
    draw_centered(d, tag.upper(), F_EYE, cy=MH * 0.36, fill=accent)
    draw_centered(d, title, F_TITLE_LG, cy=MH * 0.50, fill=CREAM)
    d.rounded_rectangle((MW // 2 - 44, int(MH * 0.61), MW // 2 + 44, int(MH * 0.61) + 4), radius=2, fill=accent)
    return np.asarray(im, np.uint8)


def make_card_overlay(size, art_h, title, subtitle, badge_text, badge_is_star):
    """Precompute RGBA card frame + crisp bottom bar + rounded corner mask."""
    cw, ch = size
    gx = 7
    gb = 8
    iw, ih = cw - gx * 2, ch - gb
    # Rounded card alpha mask (for clean transparent outer corners in GIF)
    mask_im = Image.new("L", (cw, ch), 0)
    ImageDraw.Draw(mask_im).rounded_rectangle((gx, 0, gx + iw - 1, ih - 1), radius=16, fill=255)
    mask = np.asarray(mask_im, np.uint8)

    # Art window mask
    art_mask_im = Image.new("L", (cw, ch), 0)
    ImageDraw.Draw(art_mask_im).rounded_rectangle((gx, 0, gx + iw - 1, ih - 1), radius=16, fill=255)
    # Footer overlay image
    footer = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    d = ImageDraw.Draw(footer)
    # Solid dark bottom bar
    d.rectangle((gx, art_h, gx + iw - 1, ih - 1), fill=(*CARD_BG, 255))
    # Subtle hairline separator
    d.line((gx, art_h, gx + iw - 1, art_h), fill=(*CARD_BORDER, 255), width=1)
    # Card subtle outer border
    d.rounded_rectangle((gx, 0, gx + iw - 1, ih - 1), radius=16, outline=(46, 46, 56, 255), width=2)

    is_wide = cw >= 500
    tf = F_CARD_T_W if is_wide else F_CARD_T_S
    sf = F_CARD_S_W if is_wide else F_CARD_S_S
    bf = F_CARD_B_W if is_wide else F_CARD_B_S

    tx = gx + 20
    ty = art_h + (20 if is_wide else 17)
    sy = art_h + (50 if is_wide else 45)
    d.text((tx, ty), title, font=tf, fill=(*CREAM, 255))
    d.text((tx, sy), subtitle, font=sf, fill=(*STONE, 255))

    rx = gx + iw - 20
    if badge_is_star:
        draw_star(d, rx - 28, ty + 11, 7.5 if is_wide else 6.8, (*STAR_GOLD, 255))
        d.text((rx - 14, ty + 2), badge_text, font=bf, fill=(*CREAM, 255))
    else:
        bb = d.textbbox((0, 0), badge_text, font=bf)
        tw = bb[2] - bb[0]
        d.text((rx - tw, ty + 3), badge_text, font=bf, fill=(*MUTED, 255))

    return mask, (gx, 0, iw, art_h), np.asarray(footer, np.uint8)


def compose_card_frame(art_rgb: np.ndarray, size, mask, art_rect, footer_rgba: np.ndarray) -> Image.Image:
    """Crop/fit a 16:9 cinematic frame into the bento card's art window with crisp rounded mask."""
    cw, ch = size
    gx, gy, iw, art_h = art_rect
    # Scale art cleanly to cover (iw, art_h) keeping center action prominent
    src_h, src_w = art_rgb.shape[:2]
    scale = max(iw / src_w, art_h / src_h)
    nw, nh = int(round(src_w * scale)), int(round(src_h * scale))
    resized = cv.resize(art_rgb, (nw, nh), interpolation=cv.INTER_AREA)
    x0 = (nw - iw) // 2
    y0 = max(0, (nh - art_h) // 2)
    cropped = resized[y0:y0 + art_h, x0:x0 + iw]

    canvas = np.zeros((ch, cw, 4), np.uint8)
    canvas[gy:gy + art_h, gx:gx + iw, :3] = cropped
    canvas[gy:gy + art_h, gx:gx + iw, 3] = 255

    # Composite footer + border over canvas
    fa = footer_rgba[..., 3:4].astype(np.float32) / 255.0
    canvas[..., :3] = np.rint(canvas[..., :3] * (1 - fa) + footer_rgba[..., :3] * fa).astype(np.uint8)
    canvas[..., 3] = np.maximum(canvas[..., 3], footer_rgba[..., 3])
    # Apply rounded card silhouette mask
    canvas[..., 3] = np.minimum(canvas[..., 3], mask)
    return Image.fromarray(canvas, mode="RGBA")


def synth_project_audio(wav_path: Path, root_hz: float, accent_hz: float, foley_kind: str):
    """Synthesize a bespoke cinematic 4.8s stereo cue per project."""
    sr = 48000
    n = int(sr * DUR)
    t = np.arange(n, dtype=np.float32) / sr
    L = np.zeros(n, dtype=np.float32)
    R = np.zeros(n, dtype=np.float32)

    # Warm pad fifth + minor/major color
    freqs = [root_hz, root_hz * 1.5, root_hz * 2.0, accent_hz]
    for i, f in enumerate(freqs):
        det = 0.0035 * (1 if i % 2 == 0 else -1)
        env = np.minimum(1.0, t / 0.4) * np.minimum(1.0, (DUR - t) / 0.85)
        w1 = np.sin(2 * math.pi * f * (1 + det) * t)
        w2 = np.sin(2 * math.pi * f * (1 - det) * t)
        L += (w1 * 0.7 + w2 * 0.3) * env * (0.14 / (1 + i * 0.35))
        R += (w1 * 0.3 + w2 * 0.7) * env * (0.14 / (1 + i * 0.35))

    rng = np.random.default_rng(abs(hash(foley_kind)) % 10000)

    def hit(at, f0, f1, dec, amp, pan=0.5):
        i0 = int(at * sr)
        ln = min(int(dec * 5 * sr), n - i0)
        if ln <= 0:
            return
        lt = np.arange(ln, dtype=np.float32) / sr
        fr = f0 * (f1 / f0) ** (lt / max(0.01, dec))
        sig = np.sin(2 * math.pi * np.cumsum(fr) / sr) * np.exp(-lt / dec) * amp
        L[i0:i0 + ln] += sig * math.sqrt(1 - pan)
        R[i0:i0 + ln] += sig * math.sqrt(pan)

    def whoosh(at, dur, amp):
        i0 = int(at * sr)
        ln = min(int(dur * sr), n - i0)
        if ln <= 0:
            return
        lt = np.arange(ln, dtype=np.float32) / sr
        noise = rng.standard_normal(ln).astype(np.float32)
        ker = np.ones(24, dtype=np.float32) / 24.0
        soft = np.convolve(noise, ker, mode="same")
        env = np.sin(math.pi * lt / dur) ** 1.7 * amp
        pan = np.linspace(0.25, 0.75, ln, dtype=np.float32)
        L[i0:i0 + ln] += soft * env * np.sqrt(1 - pan)
        R[i0:i0 + ln] += soft * env * np.sqrt(pan)

    # Opening impact + hero transition + resolve
    hit(0.06, root_hz * 0.95, root_hz * 0.48, 0.24, 0.26, 0.5)
    whoosh(0.88, 0.52, 0.28)
    hit(1.05, accent_hz * 1.15, accent_hz * 0.42, 0.14, 0.22, 0.55)
    if foley_kind == "pulse":
        for k in range(4):
            hit(1.6 + k * 0.55, accent_hz * (1 + k * 0.08), root_hz, 0.09, 0.14, 0.35 + k * 0.1)
    elif foley_kind == "scan":
        whoosh(1.7, 1.3, 0.16)
        hit(2.55, 880, 260, 0.08, 0.18, 0.5)
    else:
        hit(2.3, accent_hz, root_hz * 0.75, 0.18, 0.16, 0.48)
    hit(3.75, root_hz * 1.25, root_hz * 0.5, 0.38, 0.24, 0.5)

    peak = max(1e-6, float(max(np.max(np.abs(L)), np.max(np.abs(R)))))
    sc = min(1.0, 0.80 / peak)
    L = np.clip(L * sc, -1.0, 1.0)
    R = np.clip(R * sc, -1.0, 1.0)
    inter = np.empty(n * 2, dtype=np.int16)
    inter[0::2] = np.rint(L * 32767.0).astype(np.int16)
    inter[1::2] = np.rint(R * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(inter.tobytes())


# ---------------------------------------------------------------------------
# 8 Project Hero Scene Builders
# ---------------------------------------------------------------------------

def scene_zorvex(p: float, dust) -> np.ndarray:
    bg = make_cinema_bg((12, 16, 26), SKY, (0.55, 0.42), 0.20, 11)
    im = Image.fromarray(draw_dust(bg, dust, p * 4.8, SKY))
    d = ImageDraw.Draw(im)
    x0, y0, x1, y1 = 104, 72, 856, 468
    d.rounded_rectangle((x0, y0, x1, y1), radius=18, fill=(16, 22, 34), outline=(48, 66, 98), width=2)
    d.rounded_rectangle((x0 + 2, y0 + 2, x1 - 2, y0 + 48), radius=16, fill=(24, 32, 49))
    for i, c in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
        d.ellipse((x0 + 22 + i * 20, y0 + 18, x0 + 34 + i * 20, y0 + 30), fill=c)
    d.rounded_rectangle((x1 - 134, y0 + 11, x1 - 72, y0 + 36), radius=6, fill=(35, 58, 92), outline=SKY, width=1)
    d.text((x1 - 122, y0 + 15), "BUILD", font=F_MONO_SM, fill=SKY)
    d.text((x1 - 60, y0 + 15), "PLAN", font=F_MONO_SM, fill=(110, 124, 150))
    d.text((x0 + 34, y0 + 72), "> refactor auth + verify MCP tools", font=F_MONO_LG, fill=CREAM)
    lines = [
        ("del", "-  if (!auth) return next(err)"),
        ("add", "+  const sid = auth ?? req.cookies.sid"),
        ("add", "+  if (!sid) return handleAuthError(res)"),
        ("ctx", "   snapshot #12 saved · /undo ready"),
    ]
    for i, (kind, txt) in enumerate(lines):
        if p < i * 0.14:
            continue
        ly = y0 + 136 + i * 56
        if kind == "del":
            d.rounded_rectangle((x0 + 32, ly - 8, x1 - 32, ly + 32), radius=7, fill=(56, 22, 28))
            d.text((x0 + 44, ly), txt, font=F_MONO_LG, fill=(255, 146, 158))
        elif kind == "add":
            d.rounded_rectangle((x0 + 32, ly - 8, x1 - 32, ly + 32), radius=7, fill=(16, 48, 36))
            d.text((x0 + 44, ly), txt, font=F_MONO_LG, fill=MINT)
        else:
            d.line((x0 + 36, ly + 15, x0 + 43, ly + 22, x0 + 55, ly + 7), fill=MINT, width=3, joint="curve")
            d.text((x0 + 44, ly + 2), txt, font=F_MONO_LG, fill=AMBER)
    return np.asarray(im, np.uint8)


def scene_hms(p: float, dust) -> np.ndarray:
    bg = make_cinema_bg((10, 20, 19), MINT, (0.5, 0.45), 0.22, 12)
    im = Image.fromarray(draw_dust(bg, dust, p * 4.8, MINT))
    d = ImageDraw.Draw(im)
    x0, y0, x1, y1 = 104, 68, 856, 472
    d.rounded_rectangle((x0, y0, x1, y1), radius=18, fill=(14, 26, 24), outline=(42, 86, 76), width=2)
    d.text((x0 + 34, y0 + 26), "BLOCK A  ·  LIVE BED MAP", font=F_EYE, fill=MINT)
    d.text((x1 - 156, y0 + 26), "9 RBAC ROLES", font=F_EYE, fill=(154, 209, 189))
    rng = random.Random(27)
    for r in range(5):
        for c in range(9):
            bx = x0 + 42 + c * 74
            by = y0 + 78 + r * 54
            occ = rng.random() > 0.24
            pulse = 0.5 + 0.5 * math.sin(p * 12.0 + r * 0.7 + c * 0.5)
            if occ:
                fill = (int(28 + pulse * 30), int(78 + pulse * 58), int(64 + pulse * 38))
                edge = (86, 178, 148)
            else:
                fill = (18, 32, 30)
                edge = (42, 70, 64)
            d.rounded_rectangle((bx, by, bx + 58, by + 36), radius=7, fill=fill, outline=edge, width=1)
    # Animated summary bar at bottom
    bar_w = int(668 * smooth(p * 1.4))
    d.rounded_rectangle((x0 + 42, y1 - 44, x1 - 42, y1 - 30), radius=7, fill=(20, 38, 35))
    if bar_w > 12:
        d.rounded_rectangle((x0 + 42, y1 - 44, x0 + 42 + bar_w, y1 - 30), radius=7, fill=MINT)
    return np.asarray(im, np.uint8)


def scene_omnillm(p: float, dust) -> np.ndarray:
    bg = make_cinema_bg((18, 14, 28), VIOLET, (0.52, 0.48), 0.26, 13)
    im = Image.fromarray(draw_dust(bg, dust, p * 4.8, VIOLET))
    d = ImageDraw.Draw(im)
    # Curved routing graph
    src = (176, 270)
    mids = [(470, 145), (470, 270), (470, 395)]
    dst = (760, 270)
    for i, (mx, my) in enumerate(mids):
        col = VIOLET if i == 1 else (72, 60, 112)
        d.line((src[0], src[1], mx, my, dst[0], dst[1]), fill=col, width=4 if i == 1 else 2)
        d.ellipse((mx - 22, my - 22, mx + 22, my + 22), fill=(36, 28, 62), outline=VIOLET if i == 1 else (106, 92, 160), width=3)
    # Source hub
    d.ellipse((src[0] - 32, src[1] - 32, src[0] + 32, src[1] + 32), fill=(44, 34, 78), outline=VIOLET, width=3)
    draw_centered(d, "API", F_EYE, cy=src[1], fill=CREAM, cx=src[0])
    # Destination $0.00 pill
    d.rounded_rectangle((dst[0] - 74, dst[1] - 36, dst[0] + 74, dst[1] + 36), radius=14, fill=(24, 38, 34), outline=MINT, width=3)
    draw_centered(d, "$0.00", F_TITLE_MD, cy=dst[1], fill=MINT, cx=dst[0])
    # Moving glowing packets
    for k in range(3):
        u = (p * 1.65 + k * 0.33) % 1.0
        px = src[0] + (dst[0] - src[0]) * u
        py = src[1] + (math.sin(u * math.pi) * (-125 if k == 0 else (125 if k == 2 else 0)))
        d.ellipse((px - 9, py - 9, px + 9, py + 9), fill=CREAM)
    return np.asarray(im, np.uint8)


def scene_forestlink(p: float, dust) -> np.ndarray:
    bg = make_cinema_bg((10, 24, 20), MINT, (0.5, 0.5), 0.25, 14)
    im = Image.fromarray(draw_dust(bg, dust, p * 4.8, MINT))
    d = ImageDraw.Draw(im)
    cx, cy = MW // 2, MH // 2
    for k in range(3):
        rp = (p * 1.7 + k / 3.0) % 1.0
        rad = 26 + rp * 255
        fade = 1.0 - rp
        col = (int(10 + 123 * fade), int(24 + 211 * fade), int(20 + 168 * fade))
        d.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), outline=col, width=3)
    nodes = [(210, 355), (275, 155), (705, 165), (750, 365), (485, 118)]
    for nx, ny in nodes:
        d.line((cx, cy, nx, ny), fill=(62, 138, 114), width=2)
        d.ellipse((nx - 14, ny - 14, nx + 14, ny + 14), fill=(22, 56, 46), outline=MINT, width=3)
    d.ellipse((cx - 24, cy - 24, cx + 24, cy + 24), fill=MINT)
    d.ellipse((cx - 9, cy - 9, cx + 9, cy + 9), fill=(10, 24, 20))
    return np.asarray(im, np.uint8)


def scene_campusiq(p: float, dust) -> np.ndarray:
    bg = make_cinema_bg((26, 20, 13), AMBER, (0.5, 0.45), 0.24, 15)
    im = Image.fromarray(draw_dust(bg, dust, p * 4.8, AMBER))
    d = ImageDraw.Draw(im)
    # Floating doc cards
    for i, label in enumerate(("OS Unit 3", "DBMS SQL", "CN Layers")):
        ox = 152 + i * 228
        bob = int(math.sin(p * 6.283 + i * 1.2) * 8)
        d.rounded_rectangle((ox, 108 + bob, ox + 200, 232 + bob), radius=14, fill=(40, 31, 20), outline=(126, 98, 56), width=2)
        d.text((ox + 22, 132 + bob), label, font=F_EYE, fill=AMBER)
        d.rounded_rectangle((ox + 22, 170 + bob, ox + 162, 180 + bob), radius=5, fill=(140, 110, 66))
        d.rounded_rectangle((ox + 22, 194 + bob, ox + 132, 204 + bob), radius=5, fill=(96, 76, 48))
    # Glowing query bar
    qx0, qy0, qx1, qy1 = 152, 286, 808, 358
    d.rounded_rectangle((qx0, qy0, qx1, qy1), radius=14, fill=(22, 17, 11), outline=AMBER, width=3)
    msg = "Explain Banker's Algorithm"
    shown = msg[: max(3, int(len(msg) * min(1.0, p * 1.8)))]
    d.text((qx0 + 26, qy0 + 22), shown, font=F_MONO_LG, fill=CREAM)
    # Synthesis meter
    fw = int((qx1 - qx0 - 20) * ease_out(p * 1.25))
    d.rounded_rectangle((qx0, 390, qx1, 434), radius=12, fill=(36, 28, 18), outline=(92, 72, 44), width=2)
    if fw > 16:
        d.rounded_rectangle((qx0 + 10, 401, qx0 + 10 + fw, 423), radius=8, fill=AMBER)
    return np.asarray(im, np.uint8)


def scene_rover(p: float, dust) -> np.ndarray:
    bg = make_cinema_bg((26, 14, 16), CORAL, (0.5, 0.5), 0.24, 16)
    im = Image.fromarray(draw_dust(bg, dust, p * 4.8, CORAL))
    d = ImageDraw.Draw(im)
    gx0, gy0, gx1, gy1 = 110, 74, 850, 466
    d.rounded_rectangle((gx0, gy0, gx1, gy1), radius=16, fill=(20, 11, 13), outline=(74, 38, 42), width=2)
    for x in range(gx0 + 62, gx1, 74):
        d.line((x, gy0, x, gy1), fill=(48, 26, 30), width=1)
    for y in range(gy0 + 56, gy1, 62):
        d.line((gx0, y, gx1, y), fill=(48, 26, 30), width=1)
    targets = [(285, 290, 48, False), (490, 255, 62, True), (690, 330, 40, False)]
    for tx, ty, tr, hit in targets:
        d.ellipse((tx - tr, ty - tr, tx + tr, ty + tr), fill=(40, 72, 46) if not hit else (86, 32, 32), outline=MINT if not hit else CORAL, width=3)
        if hit:
            pad = tr + 20 + int(math.sin(p * 12) * 3)
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                px, py = tx + sx * pad, ty + sy * pad
                d.line((px, py, px - sx * 24, py), fill=AMBER, width=4)
                d.line((px, py, px, py - sy * 24), fill=AMBER, width=4)
            draw_centered(d, "BLIGHT · 94%", F_EYE, cy=ty + pad + 20, fill=AMBER, cx=tx)
    sy = int(gy0 + 18 + (gy1 - gy0 - 36) * (0.5 - 0.5 * math.cos(p * 6.283)))
    d.line((gx0 + 10, sy, gx1 - 10, sy), fill=CORAL, width=4)
    return np.asarray(im, np.uint8)


def scene_research(p: float, dust) -> np.ndarray:
    bg = make_cinema_bg((12, 18, 30), SKY, (0.5, 0.48), 0.22, 17)
    im = Image.fromarray(draw_dust(bg, dust, p * 4.8, SKY))
    d = ImageDraw.Draw(im)
    x0, y0, x1, y1 = 128, 86, 832, 454
    d.rounded_rectangle((x0, y0, x1, y1), radius=18, fill=(16, 24, 38), outline=(44, 68, 102), width=2)
    rows = [(520, "Verified SaaS leads"), (460, "Deduplicated domains"), (550, "SSE summary streamed"), (410, "Export CSV / JSON")]
    for i, (bw, label) in enumerate(rows):
        ry = y0 + 52 + i * 78
        prog = smooth((p - i * 0.14) / 0.28)
        d.rounded_rectangle((x0 + 36, ry, x0 + 36 + bw, ry + 36), radius=9, fill=(24, 38, 60))
        if prog > 0.02:
            d.rounded_rectangle((x0 + 36, ry, x0 + 36 + int(bw * prog), ry + 36), radius=9, fill=(58, 106, 178))
        d.text((x0 + 54, ry + 8), label, font=F_MONO, fill=CREAM)
        cx, cy = x1 - 62, ry + 18
        d.ellipse((cx - 17, cy - 17, cx + 17, cy + 17), fill=(20, 52, 44) if prog > 0.7 else (26, 38, 56), outline=MINT if prog > 0.7 else (64, 92, 130), width=2)
        if prog > 0.7:
            d.line((cx - 7, cy + 1, cx - 2, cy + 7, cx + 8, cy - 6), fill=MINT, width=3, joint="curve")
    return np.asarray(im, np.uint8)


def scene_rforce(p: float, dust) -> np.ndarray:
    bg = make_cinema_bg((12, 22, 28), TEAL, (0.5, 0.5), 0.24, 18)
    im = Image.fromarray(draw_dust(bg, dust, p * 4.8, TEAL))
    d = ImageDraw.Draw(im)
    # Dark Leaflet road geometry
    for y in (120, 220, 320, 420):
        d.line((0, y, MW, y + int(math.sin(y) * 44)), fill=(28, 52, 64), width=3)
    for x in (140, 320, 520, 720, 860):
        d.line((x, 0, x - 48, MH), fill=(26, 48, 60), width=2)
    pts = [(220, 340), (475, 220), (725, 345), (610, 145)]
    d.line((pts[0], pts[1], pts[2]), fill=TEAL, width=4)
    d.line((pts[1], pts[3]), fill=AMBER, width=3)
    cols = [TEAL, CORAL, MINT, AMBER]
    for i, ((px, py), col) in enumerate(zip(pts, cols)):
        rp = (p * 1.9 + i * 0.24) % 1.0
        rad = 14 + rp * 54
        fade = 1.0 - rp
        ring = tuple(int(12 + col[c] * fade * 0.75) for c in range(3))
        d.ellipse((px - rad, py - rad, px + rad, py + rad), outline=ring, width=3)
        d.ellipse((px - 11, py - 11, px + 11, py + 11), fill=col)
    return np.asarray(im, np.uint8)


PROJECTS = [
    dict(slug="zorvex-cli",     wide=True,  title="Zorvex CLI",     subtitle="Terminal AI coding agent with live diffs, /undo & MCP.",   badge="TypeScript", is_star=False, base=(12, 16, 26), accent=SKY,    fx="split",   root=110.0, ahz=329.63, foley="snap",  scene=scene_zorvex,     tag="AI CODING AGENT"),
    dict(slug="nscet-hms",      wide=True,  title="NSCET HMS",      subtitle="Hostel OS with 9 RBAC roles, bed maps, fees & mess.",     badge="JavaScript", is_star=False, base=(10, 20, 19), accent=MINT,   fx="bands",   root=98.0,  ahz=293.66, foley="pulse", scene=scene_hms,        tag="FULL-STACK SYSTEM"),
    dict(slug="omnillm",        wide=False, title="omniLLM",        subtitle="Zero-cost OpenRouter gateway.",                            badge="Python",     is_star=False, base=(18, 14, 28), accent=VIOLET, fx="front",   root=130.8, ahz=392.00, foley="pulse", scene=scene_omnillm,    tag="AI GATEWAY"),
    dict(slug="forestlink",     wide=False, title="ForestLink AI",  subtitle="Off-grid LoRa mesh & edge AI.",                            badge="1",          is_star=True,  base=(10, 24, 20), accent=MINT,   fx="front",   root=146.8, ahz=440.00, foley="scan",  scene=scene_forestlink, tag="LORA + EDGE AI"),
    dict(slug="nscet-fist",     wide=False, title="CampusIQ",       subtitle="Academic OS with Groq RAG.",                               badge="1",          is_star=True,  base=(26, 20, 13), accent=AMBER,  fx="split",   root=123.5, ahz=369.99, foley="snap",  scene=scene_campusiq,   tag="RAG COPILOT"),
    dict(slug="rush24hour",     wide=False, title="Auto Rover",     subtitle="ESP32 crop disease detector.",                             badge="1",          is_star=True,  base=(26, 14, 16), accent=CORAL,  fx="coarse",  root=87.3,  ahz=261.63, foley="scan",  scene=scene_rover,      tag="ROBOTICS + CV"),
    dict(slug="research-agent", wide=False, title="Research Agent", subtitle="AI research + SSE streaming.",                             badge="Python",     is_star=False, base=(12, 18, 30), accent=SKY,    fx="bands",   root=116.5, ahz=349.23, foley="pulse", scene=scene_research,   tag="AGENTIC WORKFLOW"),
    dict(slug="rforce",         wide=False, title="RForce",         subtitle="Disaster volunteer live map.",                             badge="JavaScript", is_star=False, base=(12, 22, 28), accent=TEAL,   fx="coarse",  root=103.8, ahz=311.13, foley="scan",  scene=scene_rforce,     tag="LIVE OPERATIONS"),
]


def render_project(cfg, ffmpeg: str):
    slug = cfg["slug"]
    dust = make_dust_layer(seed=abs(hash(slug)) % 9999)
    open_slate = make_title_plate(cfg["title"], cfg["tag"], cfg["base"], cfg["accent"], seed=abs(hash(slug)) % 500)
    close_slate = open_slate.copy()

    # Prebuild advancing matte for fx="front"
    yy, xx = np.mgrid[0:MH, 0:MW].astype(np.float32)
    dist = np.hypot((xx - MW / 2) / (MW / 2), (yy - MH / 2) / (MH / 2))
    front = fx.Front(dist, cell=14, jitter=0.05, seed=7)
    accent_plate = np.full((MH, MW, 3), cfg["accent"], np.uint8)

    # Prebuild card overlay for bento GIF
    size = WIDE_SIZE if cfg["wide"] else SMALL_SIZE
    art_h = 208 if cfg["wide"] else 164
    mask, art_rect, footer_rgba = make_card_overlay(
        size, art_h, cfg["title"], cfg["subtitle"], cfg["badge"], cfg["is_star"]
    )

    wav_path = VIDEO_DIR / f"_{slug}.wav"
    mp4_path = MP4_DIR / f"{slug}.mp4"
    gif_path = OUT_DIR / f"tile-{slug}.gif"
    synth_project_audio(wav_path, cfg["root"], cfg["ahz"], cfg["foley"])

    # 3-act cinematic timeline (144 frames @ 30fps = 4.8s):
    #   f 0..25  : dramatic title slate
    #   f 26..45 : Cinetic fx.py transition into hero scene
    #   f 46..109: dynamic hero action
    #   f 110..126: transition back to clean lockup
    #   f 127..143: stationary signature hold
    def frame_at(f: int) -> np.ndarray:
        if f < 26:
            return open_slate
        if f < 46:
            u = ease_in_out((f - 26) / 19.0)
            hero = cfg["scene"]((f - 26) / 84.0, dust)
            kind = cfg["fx"]
            if kind == "split":
                pl = fx.split(open_slate, hero, u, axis="x", pivot=0.5, bend=0.28, roll=0.45)
                if 0.05 < u < 0.9:
                    lip = np.zeros((MH, MW), np.float32)
                    lx, rx = int(MW * 0.5 * (1 - u)), int(MW * (0.5 + 0.5 * u))
                    lip[:, max(0, lx - 3):min(MW, lx + 4)] = 1.0
                    lip[:, max(0, rx - 3):min(MW, rx + 4)] = 1.0
                    pl = fx.spill(pl, lip, cfg["accent"], radius=22, gain=0.65 * math.sin(u * math.pi))
                return pl
            if kind == "bands":
                return fx.bands(open_slate, hero, u, cuts=[108, 216, 324, 432], order=[0.35, 0.0, 0.25, 0.5, 0.15], lag=0.4, direction=-1, axis="x", blur=30)
            if kind == "coarse":
                return fx.coarse_cut(open_slate, hero, u, cell=40, origin=(MW // 2, MH // 2), peak=0.44)
            cov, rim = front.at(u, softness=0.03, width=0.055)
            pl = fx.matte(open_slate, hero, cov)
            pl = fx.matte(pl, accent_plate, rim * 0.4)
            return fx.spill(pl, rim, cfg["accent"], radius=26, gain=0.5)
        if f < 110:
            return cfg["scene"]((f - 26) / 84.0, dust)
        if f < 127:
            u = smooth((f - 110) / 16.0)
            hero = cfg["scene"](1.0, dust)
            cov, rim = front.at(u, softness=0.04, width=0.05)
            pl = fx.matte(hero, close_slate, cov)
            return fx.spill(pl, rim, cfg["accent"], radius=20, gain=0.45)
        return close_slate

    cmd = [
        ffmpeg, "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{MW}x{MH}", "-r", str(FPS), "-i", "-",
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
    # Keep GIF loop snappy & action-focused: sample hero + transition + quick title flash
    for f in range(N_FRAMES):
        fr = frame_at(f)
        proc.stdin.write(fr.tobytes())
        if f % GIF_STEP == 0:
            card_im = compose_card_frame(fr, size, mask, art_rect, footer_rgba)
            gif_frames.append(card_im)
        if f == 78:
            # Save proof still of bento card mid-action
            compose_card_frame(fr, size, mask, art_rect, footer_rgba).save(PROOF_DIR / f"{slug}.png")

    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore")
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"{slug} MP4 failed: {err[-800:]}")

    # Save crisp looping transparent-corner GIF via Pillow adaptive palette with alpha preservation
    pal_frames = []
    for im in gif_frames:
        # Quantize with 1-bit transparency preserved cleanly
        alpha = im.getchannel("A")
        rgb = im.convert("RGB").quantize(colors=126, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.FLOYDSTEINBERG)
        p_im = rgb.convert("P")
        mask_t = Image.eval(alpha, lambda a: 255 if a <= 128 else 0)
        p_im.paste(127, mask_t)
        p_im.info["transparency"] = 127
        pal_frames.append(p_im)

    pal_frames[0].save(
        gif_path,
        save_all=True,
        append_images=pal_frames[1:],
        duration=int(round(1000 / GIF_FPS)),
        loop=0,
        disposal=2,
        optimize=True,
        transparency=127,
    )

    wav_path.unlink(missing_ok=True)
    print(f"  {slug:15s}  mp4={mp4_path.stat().st_size/1024:6.0f} KB   gif={gif_path.stat().st_size/1024:6.0f} KB")


def main():
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    print(f"Rendering {len(PROJECTS)} cinematic Cinetic Studio project films...")
    for cfg in PROJECTS:
        render_project(cfg, ffmpeg)
    print("All 8 project MP4s and bento GIFs rendered!")


if __name__ == "__main__":
    main()
