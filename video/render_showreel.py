"""Cinetic Studio showreel renderer for chellamuthukumar001's GitHub profile.

Built following the Cinetic v3 directing, typography, effects, and sound guides
(https://github.com/Leonxlnx/cinetic, MIT License) using the bundled fx.py
compositor (NumPy + OpenCV) and Pillow.

Outputs:
  assets/profile/showreel.mp4  (1280x720, 30 fps, H.264 Rec.709, stereo AAC)
  assets/profile/showreel.gif  (752x423, 18 fps, palette-optimized loop)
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
OUT_DIR.mkdir(parents=True, exist_ok=True)
PROOF_DIR = VIDEO_DIR / "proof"

sys.path.insert(0, str(VIDEO_DIR))
import fx  # noqa: E402

# Canvas & timing
W, H = 1280, 720
FPS = 30
DURATION = 12.0
N_FRAMES = int(round(FPS * DURATION))  # 360 frames

# Palette (matching the obsidian + warm amber/coral + mint visual system)
BG = (16, 16, 19)          # #101013
CARD = (20, 20, 26)        # #14141a
CARD_EDGE = (42, 42, 52)   # #2a2a34
CREAM = (255, 250, 243)    # #fffaf3
STONE = (188, 184, 181)    # #bcb8b5
MUTED = (130, 128, 138)    # #82808a
CORAL = (255, 116, 78)     # #ff744e
AMBER = (255, 219, 157)    # #ffdb9d
ROSE = (147, 67, 81)       # #934351
MINT = (133, 235, 188)     # #85ebbc
SKY = (124, 184, 255)      # #7cb8ff
VIOLET = (176, 156, 255)   # #b09cff

FONT_DIR = Path(r"C:\Windows\Fonts")


def load_font(name: str, size: int) -> ImageFont.FreeTypeFont:
    for candidate in (name, "segoeuib.ttf", "segoeui.ttf", "arial.ttf"):
        p = FONT_DIR / candidate
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


F_HERO = load_font("segoeuib.ttf", 64)
F_TAG = load_font("segoeuib.ttf", 54)
F_SUB = load_font("segoeui.ttf", 26)
F_CARD_T = load_font("segoeuib.ttf", 28)
F_CARD_S = load_font("segoeui.ttf", 19)
F_MONO_LG = load_font("consolab.ttf", 22)
F_MONO = load_font("consola.ttf", 18)
F_MONO_SM = load_font("consola.ttf", 15)
F_LABEL = load_font("segoeuib.ttf", 15)
F_SMALL = load_font("segoeui.ttf", 17)
F_END_NAME = load_font("segoeuib.ttf", 66)
F_END_META = load_font("segoeui.ttf", 23)


def smooth(t: float) -> float:
    x = max(0.0, min(1.0, t))
    return x * x * (3.0 - 2.0 * x)


def ease_out_cubic(t: float) -> float:
    x = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - x) ** 3


def ease_in_out_quint(t: float) -> float:
    x = max(0.0, min(1.0, t))
    return 16 * x**5 if x < 0.5 else 1 - (-2 * x + 2) ** 5 / 2


def draw_centered_text(draw: ImageDraw.ImageDraw, text: str, font, cy: float, fill, cx: float = W / 2):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = cx - tw / 2 - bbox[0]
    y = cy - th / 2 - bbox[1]
    draw.text((x, y), text, font=font, fill=fill)
    return (x, y, x + tw, y + th)


def make_bg_plate(glow_xy=(0.76, 0.48), glow_rgb=CORAL, glow_strength=0.14) -> np.ndarray:
    """Obsidian background with subtle radial ambient light and delicate warm stars."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx = (xx - W * glow_xy[0]) / (W * 0.42)
    dy = (yy - H * glow_xy[1]) / (H * 0.55)
    falloff = np.exp(-(dx * dx + dy * dy) * 1.45)
    base = np.zeros((H, W, 3), np.float32)
    base[..., 0] = BG[0] + falloff * (glow_rgb[0] - BG[0]) * glow_strength
    base[..., 1] = BG[1] + falloff * (glow_rgb[1] - BG[1]) * glow_strength
    base[..., 2] = BG[2] + falloff * (glow_rgb[2] - BG[2]) * glow_strength
    img = np.clip(base, 0, 255).astype(np.uint8)

    # Subtle starfield
    rng = random.Random(101)
    for _ in range(130):
        sx = rng.randint(12, W - 12)
        sy = rng.randint(12, H - 12)
        r = rng.choice((1, 1, 1, 2))
        alpha = rng.uniform(0.08, 0.42)
        col = tuple(int(BG[c] * (1 - alpha) + AMBER[c] * alpha) for c in range(3))
        cv.circle(img, (sx, sy), r, col, -1, cv.LINE_AA)
    return img


def render_ascii_sphere(base: np.ndarray, t_sec: float, cx: int = 975, cy: int = 360, radius: float = 165.0) -> np.ndarray:
    """Warm amber/coral rotating ASCII-inspired wireframe dots on the right."""
    out = base.copy()
    ang = t_sec * 0.92
    tilt = 0.38
    ca, sa = math.cos(ang), math.sin(ang)
    ct, st = math.cos(tilt), math.sin(tilt)
    lx, ly, lz = -0.42, -0.52, 0.74

    # Sample clean latitude / longitude lattice
    pts = []
    for lat_i in range(-7, 8):
        lat = lat_i * 0.195
        clat, slat = math.cos(lat), math.sin(lat)
        for lon_i in range(0, 32):
            lon = lon_i * (2 * math.pi / 32)
            x0, y0, z0 = clat * math.cos(lon), slat, clat * math.sin(lon)
            x1 = x0 * ca + z0 * sa
            z1 = -x0 * sa + z0 * ca
            y2 = y0 * ct - z1 * st
            z2 = y0 * st + z1 * ct
            if z2 < -0.22:
                continue
            px = int(round(cx + x1 * radius))
            py = int(round(cy + y2 * radius))
            lum = max(0.0, min(1.0, x1 * lx + y2 * ly + z2 * lz))
            pts.append((z2, px, py, lum))

    pts.sort(key=lambda p: p[0])
    for z2, px, py, lum in pts:
        depth = max(0.18, min(1.0, (z2 + 0.25) / 1.25))
        if lum > 0.62:
            col = AMBER
            r = 2 if depth < 0.75 else 3
        elif lum > 0.32:
            col = CORAL
            r = 2
        else:
            col = ROSE
            r = 1
        blended = tuple(int(out[py, px, c] * (1 - depth * 0.92) + col[c] * depth * 0.92) for c in range(3)) if (0 <= px < W and 0 <= py < H) else col
        cv.circle(out, (px, py), r, blended, -1, cv.LINE_AA)
    return out


def draw_star(draw: ImageDraw.ImageDraw, cx: float, cy: float, r_out: float, fill):
    pts = []
    r_in = r_out * 0.42
    for i in range(10):
        ang = -math.pi / 2 + i * (math.pi / 5)
        r = r_out if i % 2 == 0 else r_in
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    draw.polygon(pts, fill=fill)


def make_text_mask(text: str, font, cy: float, cx: float = W / 2, x_left: float = None) -> np.ndarray:
    """Float32 [0,1] antialiased mask for fx.Transfer."""
    im = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(im)
    if x_left is not None:
        bbox = d.textbbox((0, 0), text, font=font)
        th = bbox[3] - bbox[1]
        d.text((x_left - bbox[0], cy - th / 2 - bbox[1]), text, font=font, fill=255)
    else:
        draw_centered_text(d, text, font, cy=cy, fill=255, cx=cx)
    return np.asarray(im, np.float32) / 255.0


def make_text_rgba_patch(text: str, font, color, pad: int = 36):
    """Tight padded premultiplied RGBA patch for fx.rack."""
    tmp = ImageDraw.Draw(Image.new("L", (16, 16)))
    bbox = tmp.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pw, ph = tw + pad * 2, th + pad * 2
    im = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.text((pad - bbox[0], pad - bbox[1]), text, font=font, fill=(*color, 255))
    arr = np.asarray(im, np.uint8).copy()
    # Premultiply RGB by A
    a = arr[..., 3:4].astype(np.float32) / 255.0
    arr[..., :3] = np.rint(arr[..., :3].astype(np.float32) * a).astype(np.uint8)
    return arr


def draw_zorvex_scene(progress: float) -> np.ndarray:
    """Beat 2: Live Zorvex CLI terminal UI."""
    plate = make_bg_plate(glow_xy=(0.5, 0.5), glow_rgb=SKY, glow_strength=0.10)
    im = Image.fromarray(plate)
    d = ImageDraw.Draw(im)

    # Top centered eyebrow read (Cinetic single place to read)
    draw_centered_text(d, "Zorvex CLI  ·  Terminal AI Coding Agent", F_LABEL, cy=66, fill=SKY)

    # Terminal window
    x0, y0, x1, y1 = 150, 108, 1130, 598
    d.rounded_rectangle((x0, y0, x1, y1), radius=20, fill=(18, 22, 32), outline=(44, 56, 79), width=2)
    d.rounded_rectangle((x0 + 2, y0 + 2, x1 - 2, y0 + 54), radius=18, fill=(24, 30, 44))
    d.line((x0, y0 + 54, x1, y0 + 54), fill=(38, 49, 71), width=2)

    # Traffic dots
    for idx, col in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
        cx = x0 + 30 + idx * 24
        d.ellipse((cx - 6, y0 + 21, cx + 6, y0 + 33), fill=col)

    draw_centered_text(d, "zorvex --mode build --mcp-active", F_MONO_SM, cy=y0 + 27, fill=(132, 148, 178))

    # Build/Plan pills on right
    d.rounded_rectangle((x1 - 150, y0 + 14, x1 - 82, y0 + 40), radius=6, fill=(36, 56, 86), outline=SKY, width=1)
    d.text((x1 - 135, y0 + 18), "BUILD", font=F_MONO_SM, fill=SKY)
    d.text((x1 - 68, y0 + 18), "PLAN", font=F_MONO_SM, fill=(102, 114, 138))

    # Streaming prompt & live diff lines
    d.text((x0 + 44, y0 + 86), "> refactor auth middleware, preserve session cookie & verify", font=F_MONO_LG, fill=CREAM)
    d.text((x0 + 44, y0 + 128), "  scanning 14 files · loading MCP context · snapshot #12 saved", font=F_MONO, fill=(120, 136, 166))

    diff_lines = [
        ("ctx", "  src/middleware/auth.ts  (lines 42-51)"),
        ("del", "-   if (!req.headers.authorization) return next(err)"),
        ("add", "+   const token = req.headers.authorization ?? req.cookies.sid"),
        ("add", "+   if (!token) return handleAuthError(res, 'MISSING_TOKEN')"),
        ("ctx", "    const session = await verifySession(token)"),
        ("ok",  "     14/14 integration checks passed  ·  /undo ready"),
    ]
    base_y = y0 + 186
    for i, (kind, txt) in enumerate(diff_lines):
        reveal = smooth((progress - i * 0.11) / 0.14)
        if reveal <= 0.01:
            continue
        ly = base_y + i * 48
        if kind == "del":
            d.rounded_rectangle((x0 + 40, ly - 8, x1 - 40, ly + 30), radius=6, fill=(48, 22, 28))
            d.text((x0 + 54, ly), txt, font=F_MONO_LG, fill=(255, 143, 155))
        elif kind == "add":
            d.rounded_rectangle((x0 + 40, ly - 8, x1 - 40, ly + 30), radius=6, fill=(18, 43, 33))
            d.text((x0 + 54, ly), txt, font=F_MONO_LG, fill=MINT)
        elif kind == "ok":
            d.line((x0 + 44, ly - 10, x1 - 44, ly - 10), fill=(38, 49, 71), width=1)
            # Crisp vector checkmark (avoids missing glyph in Consolas)
            d.line((x0 + 46, ly + 19, x0 + 53, ly + 26, x0 + 66, ly + 11), fill=MINT, width=3, joint="curve")
            d.text((x0 + 44, ly + 8), txt, font=F_MONO_LG, fill=AMBER)
        else:
            d.text((x0 + 44, ly), txt, font=F_MONO, fill=(154, 169, 196))

    # Footer metadata
    draw_centered_text(d, "OpenRouter · Anthropic · OpenAI · Gemini  ·  Live Diffs  ·  Project Memory", F_SMALL, cy=650, fill=STONE)
    return np.asarray(im, np.uint8)


def draw_campus_scene(progress: float) -> np.ndarray:
    """Beat 3: NSCET HMS (live bed map) + CampusIQ (Groq RAG)."""
    plate = make_bg_plate(glow_xy=(0.28, 0.52), glow_rgb=MINT, glow_strength=0.09)
    im = Image.fromarray(plate)
    d = ImageDraw.Draw(im)

    draw_centered_text(d, "Campus Systems  ·  Full-Stack in Production", F_LABEL, cy=66, fill=MINT)

    # Left card: NSCET HMS
    lx0, ly0, lx1, ly1 = 92, 114, 622, 594
    d.rounded_rectangle((lx0, ly0, lx1, ly1), radius=20, fill=(16, 26, 25), outline=(38, 72, 65), width=2)
    d.text((lx0 + 34, ly0 + 28), "NSCET HMS", font=F_CARD_T, fill=CREAM)
    d.text((lx1 - 166, ly0 + 35), "9 RBAC ROLES", font=F_MONO_SM, fill=MINT)
    d.text((lx0 + 34, ly0 + 68), "Live bed mapping, 2-session attendance, fees & mess", font=F_CARD_S, fill=STONE)

    rng = random.Random(21)
    gx0, gy0 = lx0 + 38, ly0 + 132
    for r in range(6):
        for c in range(8):
            bx = gx0 + c * 57
            by = gy0 + r * 44
            occ = rng.random() > 0.25
            wave = 0.5 + 0.5 * math.sin(progress * 6.283 + r * 0.55 + c * 0.4)
            if occ:
                fill = (int(28 + wave * 24), int(76 + wave * 42), int(64 + wave * 30))
                edge = (76, 158, 132)
            else:
                fill = (20, 34, 32)
                edge = (40, 66, 61)
            d.rounded_rectangle((bx, by, bx + 44, by + 30), radius=6, fill=fill, outline=edge, width=1)

    d.text((lx0 + 38, ly1 - 54), "●  48 beds tracked  ·  SLA complaints  ·  Gate logs", font=F_MONO_SM, fill=(154, 209, 189))

    # Right card: CampusIQ (NSCET_FIST)
    rx0, ry0, rx1, ry1 = 658, 114, 1188, 594
    d.rounded_rectangle((rx0, ry0, rx1, ry1), radius=20, fill=(26, 22, 16), outline=(79, 64, 42), width=2)
    d.text((rx0 + 34, ry0 + 28), "CampusIQ", font=F_CARD_T, fill=CREAM)
    d.text((rx1 - 138, ry0 + 35), "GROQ RAG", font=F_MONO_SM, fill=AMBER)
    d.text((rx0 + 34, ry0 + 68), "Academic OS for Anna University Reg 2021", font=F_CARD_S, fill=STONE)

    # Doc chunks
    for i, label in enumerate(("OS Unit 3", "DBMS SQL", "CN Layers")):
        cx0 = rx0 + 34 + i * 158
        d.rounded_rectangle((cx0, ry0 + 132, cx0 + 142, ry0 + 228), radius=12, fill=(38, 31, 22), outline=(98, 79, 50), width=1)
        d.text((cx0 + 18, ry0 + 150), label, font=F_MONO_SM, fill=AMBER)
        d.rounded_rectangle((cx0 + 18, ry0 + 182, cx0 + 114, ry0 + 190), radius=4, fill=(120, 96, 62))
        d.rounded_rectangle((cx0 + 18, ry0 + 198, cx0 + 88, ry0 + 206), radius=4, fill=(84, 68, 45))

    # RAG query bar with animated fill
    qx0, qy0, qx1, qy1 = rx0 + 34, ry0 + 266, rx1 - 34, ry0 + 324
    d.rounded_rectangle((qx0, qy0, qx1, qy1), radius=12, fill=(20, 17, 13), outline=AMBER, width=2)
    qtext = "Explain Banker's Algorithm"
    shown = qtext[: max(4, int(len(qtext) * min(1.0, progress * 1.95)))]
    d.text((qx0 + 20, qy0 + 16), shown, font=F_MONO, fill=CREAM)

    # Quiz result bar
    d.rounded_rectangle((qx0, ry0 + 356, qx1, ry0 + 408), radius=10, fill=(36, 30, 22), outline=(86, 70, 48), width=1)
    fill_w = int((qx1 - qx0 - 24) * ease_out_cubic(progress))
    d.rounded_rectangle((qx0 + 12, ry0 + 372, qx0 + 12 + max(18, fill_w), ry0 + 392), radius=6, fill=AMBER)

    d.text((rx0 + 34, ry1 - 54), "●  Transcript search  ·  AI quiz generator", font=F_MONO_SM, fill=(224, 198, 152))
    draw_star(d, rx1 - 60, ry1 - 47, 7, AMBER)
    d.text((rx1 - 47, ry1 - 54), "1", font=F_MONO_SM, fill=AMBER)

    draw_centered_text(d, "TypeScript · JavaScript · React · Node.js · PostgreSQL", F_SMALL, cy=650, fill=STONE)
    return np.asarray(im, np.uint8)


def draw_hardware_scene(progress: float) -> np.ndarray:
    """Beat 4: ForestLink AI (LoRa mesh) + Auto Rover (ESP32 disease detection)."""
    plate = make_bg_plate(glow_xy=(0.5, 0.45), glow_rgb=CORAL, glow_strength=0.10)
    im = Image.fromarray(plate)
    d = ImageDraw.Draw(im)

    draw_centered_text(d, "Edge AI & Hardware  ·  Off-Grid Systems", F_LABEL, cy=66, fill=CORAL)

    # Left: ForestLink AI LoRa mesh
    lx0, ly0, lx1, ly1 = 92, 114, 622, 594
    d.rounded_rectangle((lx0, ly0, lx1, ly1), radius=20, fill=(13, 25, 22), outline=(42, 82, 69), width=2)
    d.text((lx0 + 34, ly0 + 28), "ForestLink AI", font=F_CARD_T, fill=CREAM)
    d.text((lx1 - 126, ly0 + 35), "LORA MESH", font=F_MONO_SM, fill=MINT)
    d.text((lx0 + 34, ly0 + 68), "Android + ESP32-S3 nodes with SOS preemption", font=F_CARD_S, fill=STONE)

    cx, cy = (lx0 + lx1) // 2, ly0 + 292
    for k in range(3):
        rp = (progress * 1.35 + k / 3.0) % 1.0
        rad = 22 + rp * 138
        alpha = int((1.0 - rp) * 180)
        col = (int(13 + 120 * (alpha / 255)), int(25 + 210 * (alpha / 255)), int(22 + 166 * (alpha / 255)))
        d.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), outline=col, width=2)

    nodes = [(cx - 148, cy + 56), (cx + 150, cy - 48), (cx + 110, cy + 88), (cx - 115, cy - 72)]
    for nx, ny in nodes:
        d.line((cx, cy, nx, ny), fill=(62, 128, 106), width=2)
        d.ellipse((nx - 10, ny - 10, nx + 10, ny + 10), fill=(26, 61, 51), outline=MINT, width=2)
    d.ellipse((cx - 16, cy - 16, cx + 16, cy + 16), fill=MINT)
    d.ellipse((cx - 6, cy - 6, cx + 6, cy + 6), fill=(13, 25, 22))
    d.text((lx0 + 34, ly1 - 54), "●  Route reliability ML  ·  Telemetry", font=F_MONO_SM, fill=(154, 209, 189))
    draw_star(d, lx1 - 60, ly1 - 47, 7, AMBER)
    d.text((lx1 - 47, ly1 - 54), "1", font=F_MONO_SM, fill=AMBER)

    # Right: Autonomous Rover scan
    rx0, ry0, rx1, ry1 = 658, 114, 1188, 594
    d.rounded_rectangle((rx0, ry0, rx1, ry1), radius=20, fill=(27, 17, 19), outline=(79, 44, 49), width=2)
    d.text((rx0 + 34, ry0 + 28), "Auto Rover", font=F_CARD_T, fill=CREAM)
    d.text((rx1 - 146, ry0 + 35), "ESP32 + CV", font=F_MONO_SM, fill=CORAL)
    d.text((rx0 + 34, ry0 + 68), "MobileNetV2 crop disease detection & sprayer", font=F_CARD_S, fill=STONE)

    gx0, gy0, gx1, gy1 = rx0 + 34, ry0 + 132, rx1 - 34, ry1 - 90
    d.rounded_rectangle((gx0, gy0, gx1, gy1), radius=12, fill=(20, 13, 15), outline=(59, 36, 40), width=1)
    for x in range(gx0 + 50, gx1, 54):
        d.line((x, gy0, x, gy1), fill=(46, 28, 32), width=1)
    for y in range(gy0 + 48, gy1, 48):
        d.line((gx0, y, gx1, y), fill=(46, 28, 32), width=1)

    targets = [(gx0 + 115, gy0 + 135, 34, False), (gx0 + 255, gy0 + 128, 42, True), (gx0 + 370, gy0 + 178, 28, False)]
    for tx, ty, tr, hit in targets:
        d.ellipse((tx - tr, ty - tr, tx + tr, ty + tr), fill=(42, 68, 46) if not hit else (74, 34, 34), outline=MINT if not hit else CORAL, width=2)
        if hit:
            pad = tr + 14
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                px, py = tx + sx * pad, ty + sy * pad
                d.line((px, py, px - sx * 18, py), fill=AMBER, width=3)
                d.line((px, py, px, py - sy * 18), fill=AMBER, width=3)
            d.text((tx - 54, ty + pad + 10), "BLIGHT · 94%", font=F_MONO_SM, fill=AMBER)

    # Scan bar sweeping vertically
    sy = int(gy0 + 18 + (gy1 - gy0 - 36) * (0.5 - 0.5 * math.cos(progress * 6.283)))
    d.line((gx0 + 8, sy, gx1 - 8, sy), fill=CORAL, width=3)

    d.text((rx0 + 34, ry1 - 54), "●  Pan-tilt nozzle  ·  Obstacle avoidance", font=F_MONO_SM, fill=(240, 175, 158))
    draw_star(d, rx1 - 60, ry1 - 47, 7, AMBER)
    d.text((rx1 - 47, ry1 - 54), "1", font=F_MONO_SM, fill=AMBER)

    draw_centered_text(d, "Kotlin · Python · ONNX · FastAPI · ESP32-CAM · UDP", F_SMALL, cy=650, fill=STONE)
    return np.asarray(im, np.uint8)


def make_mini_card(title: str, subtitle: str, tag: str, accent) -> np.ndarray:
    """Premultiplied RGBA floating tile for fx.stamp passing images beat."""
    cw, ch = 360, 158
    im = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((2, 2, cw - 2, ch - 2), radius=18, fill=(20, 21, 28, 245), outline=(*accent, 190), width=2)
    d.ellipse((24, 24, 36, 36), fill=(*accent, 255))
    d.text((cw - 24, 20), tag, font=F_MONO_SM, fill=(*accent, 235), anchor="ra")
    d.text((24, 56), title, font=F_CARD_T, fill=(*CREAM, 255))
    d.text((24, 98), subtitle, font=F_CARD_S, fill=(*STONE, 235))
    arr = np.asarray(im, np.uint8).copy()
    a = arr[..., 3:4].astype(np.float32) / 255.0
    arr[..., :3] = np.rint(arr[..., :3].astype(np.float32) * a).astype(np.uint8)
    return arr


def make_end_plate() -> np.ndarray:
    """Clean stationary closing signature on obsidian ground."""
    plate = make_bg_plate(glow_xy=(0.5, 0.48), glow_rgb=CORAL, glow_strength=0.09)
    im = Image.fromarray(plate)
    d = ImageDraw.Draw(im)
    draw_centered_text(d, "Chella Muthu Kumar", F_END_NAME, cy=324, fill=CREAM)
    # Minimal amber hairline divider
    d.rounded_rectangle((W // 2 - 42, 384, W // 2 + 42, 388), radius=2, fill=CORAL)
    draw_centered_text(d, "Theni, India  ·  github.com/chellamuthukumar001", F_END_META, cy=424, fill=STONE)
    draw_centered_text(d, "Full-Stack  ·  AI Agents  ·  Hardware", F_MONO_SM, cy=468, fill=AMBER)
    return np.asarray(im, np.uint8)


def synthesize_audio(wav_path: Path):
    """Synthesize a crisp, warm, copyright-free stereo score timed to every cut."""
    sr = 48000
    n = int(sr * DURATION)
    t = np.arange(n, dtype=np.float32) / sr
    L = np.zeros(n, dtype=np.float32)
    R = np.zeros(n, dtype=np.float32)

    # Warm ambient chord progression: Am9 -> Fmaj7 -> Cmaj7 -> G6
    chords = [
        (0.0, 3.0, [220.00, 261.63, 329.63, 493.88]),
        (3.0, 6.0, [174.61, 220.00, 261.63, 329.63]),
        (6.0, 9.0, [196.00, 246.94, 293.66, 392.00]),
        (9.0, 12.0, [220.00, 261.63, 329.63, 440.00]),
    ]
    for s0, s1, freqs in chords:
        mask = (t >= s0) & (t < s1)
        lt = t[mask] - s0
        dur = s1 - s0
        env = np.minimum(1.0, lt / 0.35) * np.minimum(1.0, (dur - lt) / 0.55)
        sig_l = np.zeros_like(lt)
        sig_r = np.zeros_like(lt)
        for i, f in enumerate(freqs):
            detune = 0.003 * (1 if i % 2 == 0 else -1)
            tone_l = np.sin(2 * math.pi * f * (1 + detune) * lt)
            tone_r = np.sin(2 * math.pi * f * (1 - detune) * lt)
            pan = 0.35 + 0.3 * (i / max(1, len(freqs) - 1))
            sig_l += tone_l * (1.0 - pan * 0.4) * 0.25
            sig_r += tone_r * (0.6 + pan * 0.4) * 0.25
        # Soft sub octave
        sub = np.sin(2 * math.pi * (freqs[0] * 0.5) * lt) * 0.22
        L[mask] += (sig_l + sub) * env * 0.28
        R[mask] += (sig_r + sub) * env * 0.28

    rng = np.random.default_rng(7)

    def add_hit(at_sec: float, f0: float, f1: float, decay: float, amp: float, pan: float = 0.5):
        i0 = int(at_sec * sr)
        ln = min(int(decay * 5 * sr), n - i0)
        if ln <= 0:
            return
        lt = np.arange(ln, dtype=np.float32) / sr
        freq = f0 * (f1 / f0) ** (lt / max(0.01, decay))
        phase = 2 * math.pi * np.cumsum(freq) / sr
        sig = np.sin(phase) * np.exp(-lt / decay) * amp
        L[i0:i0 + ln] += sig * math.sqrt(1 - pan)
        R[i0:i0 + ln] += sig * math.sqrt(pan)

    def add_whoosh(at_sec: float, dur: float, amp: float, pan_start: float = 0.2, pan_end: float = 0.8):
        i0 = int(at_sec * sr)
        ln = min(int(dur * sr), n - i0)
        if ln <= 0:
            return
        lt = np.arange(ln, dtype=np.float32) / sr
        noise = rng.standard_normal(ln).astype(np.float32)
        # Moving-average smoothing for silky air texture
        kernel = np.ones(28, dtype=np.float32) / 28.0
        soft = np.convolve(noise, kernel, mode="same")
        env = np.sin(math.pi * lt / dur) ** 1.6 * amp
        pan = np.linspace(pan_start, pan_end, ln, dtype=np.float32)
        L[i0:i0 + ln] += soft * env * np.sqrt(1 - pan)
        R[i0:i0 + ln] += soft * env * np.sqrt(pan)

    # Synchronized Cinetic transition foley
    add_hit(0.05, 130, 58, 0.22, 0.34, 0.5)            # Opening settle
    add_whoosh(1.48, 0.72, 0.38, 0.25, 0.75)           # fx.Transfer ink flight
    add_hit(2.40, 620, 140, 0.14, 0.28, 0.5)           # fx.split seam snap
    add_whoosh(2.38, 0.38, 0.30, 0.5, 0.5)
    add_whoosh(4.42, 0.44, 0.34, 0.82, 0.18)           # fx.bands horizontal slice
    add_hit(4.52, 420, 110, 0.16, 0.25, 0.45)
    add_hit(6.98, 980, 180, 0.08, 0.22, 0.55)          # fx.coarse_cut peak click
    for k, at in enumerate((8.65, 8.95, 9.25, 9.55, 9.85)):
        add_hit(at, 520 + k * 45, 220, 0.06, 0.09, 0.25 + 0.12 * k)
    add_hit(10.22, 196, 65, 0.42, 0.36, 0.5)           # Final advancing matte resolve

    # Master fade & safe peak limiting (-1.5 dBFS headroom)
    fade_out = np.minimum(1.0, (DURATION - t) / 0.85)
    fade_in = np.minimum(1.0, t / 0.15)
    L *= fade_in * fade_out
    R *= fade_in * fade_out
    peak = max(1e-6, float(max(np.max(np.abs(L)), np.max(np.abs(R)))))
    scale = min(1.0, 0.84 / peak)
    L = np.clip(L * scale, -1.0, 1.0)
    R = np.clip(R * scale, -1.0, 1.0)

    inter = np.empty(n * 2, dtype=np.int16)
    inter[0::2] = np.rint(L * 32767.0).astype(np.int16)
    inter[1::2] = np.rint(R * 32767.0).astype(np.int16)

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(inter.tobytes())
    print(f"audio synthesized: {wav_path.name} ({wav_path.stat().st_size:,} bytes)")


def main():
    print("Preparing Cinetic plates and effect objects...")
    hero_bg = make_bg_plate(glow_xy=(0.76, 0.50), glow_rgb=CORAL, glow_strength=0.14)
    hero_patch = make_text_rgba_patch("Chella Muthu Kumar", F_HERO, CREAM)
    sub_patch = make_text_rgba_patch("Theni, India", F_SUB, STONE)

    mask_name = make_text_mask("Chella Muthu Kumar", F_HERO, cy=336, x_left=92)
    mask_roles = make_text_mask("Full-Stack  ·  AI  ·  Hardware", F_TAG, cy=352)
    ink_transfer = fx.Transfer(mask_name, mask_roles, count=6500, bend=(0, -34), spread=7, stagger=0.22, seed=42)
    cream_plate = np.full((H, W, 3), CREAM, np.uint8)
    amber_plate = np.full((H, W, 3), AMBER, np.uint8)
    coral_plate = np.full((H, W, 3), CORAL, np.uint8)

    # Pre-baked plates for clean transition joins
    roles_bg = make_bg_plate(glow_xy=(0.50, 0.50), glow_rgb=AMBER, glow_strength=0.11)
    roles_plate = fx.matte(roles_bg, cream_plate, mask_roles)
    # Subtle rule accent under tagline
    roles_im = Image.fromarray(roles_plate)
    ImageDraw.Draw(roles_im).rounded_rectangle((W // 2 - 48, 404, W // 2 + 48, 408), radius=2, fill=CORAL)
    roles_plate = np.asarray(roles_im, np.uint8)

    zorvex_static = draw_zorvex_scene(1.0)
    campus_static = draw_campus_scene(0.8)
    hw_static = draw_hardware_scene(0.5)
    end_plate = make_end_plate()

    # Passing images beat tiles (Beat 5)
    sweep_cards = [
        ("omniLLM", "Zero-cost OpenRouter gateway", "Python", VIOLET, -6, 0.0),
        ("research-agent", "AI business research + SSE", "Python", SKY, 5, 0.14),
        ("RForce", "Disaster volunteer map", "JavaScript", MINT, -4, 0.28),
        ("Zorvex CLI", "Terminal AI coding agent", "TypeScript", SKY, 6, 0.42),
        ("NSCET HMS", "Hostel OS · 9 RBAC roles", "JavaScript", MINT, -5, 0.56),
        ("ForestLink AI", "Off-grid LoRa mesh + edge AI", "Kotlin", CORAL, 4, 0.70),
    ]
    card_sprites = [make_mini_card(t, s, tag, col) for (t, s, tag, col, _, _) in sweep_cards]

    # Advancing matte for clean final lockup (Beat 6)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dist = np.hypot((xx - W / 2) / (W / 2), (yy - H / 2) / (H / 2))
    closing_front = fx.Front(dist, cell=14, jitter=0.045, seed=11)

    # Center text patch for Beat 5
    sweep_bg = make_bg_plate(glow_xy=(0.50, 0.50), glow_rgb=AMBER, glow_strength=0.10)
    sweep_label_mask = make_text_mask("8+ shipped systems", load_font("segoeuib.ttf", 64), cy=360)

    def render_frame(f: int) -> np.ndarray:
        t_sec = f / FPS

        # Beat 1 (0..71): Opening in action + rack focus arrival + ink transfer
        if f < 44:
            plate = render_ascii_sphere(hero_bg, t_sec, cx=1025, cy=358, radius=150)
            u_name = smooth(f / 14.0)
            p_name = fx.rack(hero_patch, u_name, shift=(0, 22), sigma=6.0)
            nx = 92 - 36
            ny = 336 - hero_patch.shape[0] // 2
            plate = fx.over(plate, p_name, (nx, ny))
            if f >= 8:
                u_sub = smooth((f - 8) / 14.0)
                p_sub = fx.rack(sub_patch, u_sub, shift=(0, 14), sigma=4.0)
                sx = 94 - 36
                sy = 398 - sub_patch.shape[0] // 2
                plate = fx.over(plate, p_sub, (sx, sy))
            return plate

        if f < 72:
            # fx.Transfer: morph actual ink from name -> "Full-Stack · AI · Hardware"
            u = smooth((f - 44) / 22.0)
            bg_mix = fx.matte(
                render_ascii_sphere(hero_bg, t_sec, cx=1025, cy=358, radius=150),
                roles_bg,
                np.full((H, W), min(1.0, u * 1.1), np.float32),
            )
            cov = ink_transfer.at(u, sigma=1.15, gain=1.35)
            ink_col = fx.matte(cream_plate, amber_plate, np.full((H, W), math.sin(u * math.pi) * 0.45, np.float32))
            plate = fx.matte(bg_mix, ink_col, cov)
            if f >= 66:
                plate = fx.matte(plate, roles_plate, np.full((H, W), smooth((f - 66) / 6.0), np.float32))
            return plate

        # Beat 2 (72..134): fx.split opens seam onto Zorvex CLI
        if f < 94:
            u = ease_in_out_quint((f - 72) / 21.0)
            z_plate = draw_zorvex_scene((f - 72) / 55.0)
            plate = fx.split(roles_plate, z_plate, u, axis="x", pivot=0.5, bend=0.28, roll=0.45)
            if 0.04 < u < 0.92:
                lip = np.zeros((H, W), np.float32)
                lx = int(W * 0.5 * (1 - u))
                rx = int(W * (0.5 + 0.5 * u))
                if 0 <= lx < W:
                    lip[:, max(0, lx - 3):min(W, lx + 4)] = 1.0
                if 0 <= rx < W:
                    lip[:, max(0, rx - 3):min(W, rx + 4)] = 1.0
                plate = fx.spill(plate, lip, CORAL, radius=26, gain=0.65 * math.sin(u * math.pi))
            return plate

        if f < 135:
            return draw_zorvex_scene(min(1.0, (f - 72) / 48.0))

        # Beat 3 (135..197): fx.bands horizontal slice -> NSCET HMS + CampusIQ
        if f < 157:
            u = (f - 135) / 21.0
            c_plate = draw_campus_scene((f - 135) / 60.0)
            return fx.bands(
                zorvex_static, c_plate, u,
                cuts=[130, 260, 390, 520, 625],
                order=[0.35, 0.0, 0.25, 0.55, 0.15, 0.45],
                lag=0.40, direction=-1, axis="x", blur=34
            )

        if f < 198:
            return draw_campus_scene((f - 135) / 62.0)

        # Beat 4 (198..254): fx.coarse_cut resolution cut -> ForestLink AI + Auto Rover
        if f < 220:
            u = (f - 198) / 21.0
            h_plate = draw_hardware_scene((f - 198) / 56.0)
            return fx.coarse_cut(campus_static, h_plate, u, cell=48, origin=(W // 2, H // 2), peak=0.44)

        if f < 255:
            return draw_hardware_scene((f - 198) / 56.0)

        # Beat 5 (255..305): fx.stamp passing images around sharp centered headline
        if f < 306:
            p = (f - 255) / 50.0
            plate = sweep_bg.copy()
            # Draw far-to-near cards sweeping left/right around centered label
            for i, (sprite, meta) in enumerate(zip(card_sprites, sweep_cards)):
                _, _, _, _, angle, offset = meta
                lane = i % 2  # 0 = top lane (right->left), 1 = bottom lane (left->right)
                local = (p * 1.45 - offset * 0.85)
                if not (-0.25 <= local <= 1.25):
                    continue
                if lane == 0:
                    cx = W + 240 - local * (W + 480)
                    cy = 164 + math.sin(local * math.pi) * -18
                    dx = -(W + 480) * (1.45 / 50.0)
                else:
                    cx = -240 + local * (W + 480)
                    cy = 556 + math.sin(local * math.pi) * 18
                    dx = (W + 480) * (1.45 / 50.0)
                sc = 0.86 + 0.14 * math.sin(max(0.0, min(1.0, local)) * math.pi)
                plate = fx.stamp(plate, sprite, (cx, cy), scale=sc, angle=angle, travel=(dx, 0), shutter=0.42, sigma=0.7)

            # Razor-sharp protected center read on top
            enter = smooth((f - 255) / 9.0)
            plate = fx.matte(plate, cream_plate, sweep_label_mask * enter)
            return plate

        # Beat 6 (306..359): fx.Front advancing matte -> clean stationary signature (1.1s hold)
        if f < 328:
            u = smooth((f - 306) / 21.0)
            last_sweep = sweep_bg.copy()
            last_sweep = fx.matte(last_sweep, cream_plate, sweep_label_mask)
            cov, rim = closing_front.at(u, softness=0.03, width=0.055)
            plate = fx.matte(last_sweep, end_plate, cov)
            plate = fx.matte(plate, coral_plate, rim * 0.45)
            plate = fx.spill(plate, rim, AMBER, radius=32, gain=0.55)
            return plate

        return end_plate

    # Render WAV audio
    wav_path = VIDEO_DIR / "_score.wav"
    synthesize_audio(wav_path)

    # Save keyframe proof stills for visual inspection
    PROOF_DIR.mkdir(parents=True, exist_ok=True)
    proof_frames = {0: "01_open", 28: "02_hero", 56: "03_transfer", 108: "04_zorvex", 172: "05_campus", 232: "06_hardware", 278: "07_sweep", 342: "08_end"}

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    mp4_path = OUT_DIR / "showreel.mp4"
    gif_path = OUT_DIR / "showreel.gif"

    cmd_mp4 = [
        ffmpeg, "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "medium", "-crf", "19",
        "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-shortest", "-movflags", "+faststart",
        str(mp4_path),
    ]
    print(f"Encoding {mp4_path.name} ({N_FRAMES} frames @ {FPS} fps)...")
    proc = subprocess.Popen(cmd_mp4, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    for f in range(N_FRAMES):
        frame = render_frame(f)
        if f in proof_frames:
            Image.fromarray(frame).save(PROOF_DIR / f"{proof_frames[f]}.png")
        proc.stdin.write(frame.tobytes())
        if (f + 1) % 60 == 0:
            print(f"  rendered {f + 1}/{N_FRAMES} frames")
    proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", errors="ignore")
    proc.wait()
    if proc.returncode != 0:
        print(stderr[-1500:])
        raise RuntimeError(f"ffmpeg MP4 encode failed ({proc.returncode})")

    # Build optimized looping GIF (752px wide @ 16fps for sharp quality & lean size)
    palette = VIDEO_DIR / "_palette.png"
    print(f"Building optimized {gif_path.name} (752px @ 16 fps)...")
    subprocess.run([
        ffmpeg, "-y", "-i", str(mp4_path),
        "-vf", "fps=16,scale=752:-1:flags=lanczos,palettegen=max_colors=192:stats_mode=diff",
        str(palette),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([
        ffmpeg, "-y", "-i", str(mp4_path), "-i", str(palette),
        "-lavfi", "fps=16,scale=752:-1:flags=lanczos [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
        "-loop", "0",
        str(gif_path),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Cleanup temp intermediates
    wav_path.unlink(missing_ok=True)
    palette.unlink(missing_ok=True)

    print(f"DONE: {mp4_path.name} = {mp4_path.stat().st_size / 1_048_576:.2f} MB | {gif_path.name} = {gif_path.stat().st_size / 1_048_576:.2f} MB")


if __name__ == "__main__":
    main()
