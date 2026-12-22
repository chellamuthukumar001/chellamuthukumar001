"""Cinetic v3 per-project cinematic film renderer for chellamuthukumar001's profile.

Only the 6 selected projects, each with its OWN visual world, real repository
assets, bespoke photography, distinct Cinetic v3 fx.py choreography, typography
rhythm, and unique stereo sound design:

  1. zorvex-cli      - Zorvex CLI (TypeScript · real logo.svg mark + live TUI diff)
  2. omnillm         - omniLLM (Python · real omnillm-logo.jpg prism + $0.00 routing)
  3. forestlink      - ForestLink AI (Kotlin · real canopy.jpg & app.jpg + LoRa mesh)
  4. nomad-agent     - NOMAD Agent (Python · bespoke titanium core photo + nomad-logo.png)
  5. rforce          - RForce (JavaScript · 3 real rescue photos montage + live HUD)
  6. pesticide-rover - TomAItrix Rover (ESP32 + ONNX · real tomaito-logo.png + pipeline)

Outputs:
  assets/profile/videos/<slug>.mp4  (960x540, 30 fps, 5.2s, H.264 Rec.709 + AAC stereo)
  assets/profile/tile-<slug>.gif    (630x326, 13 fps, rounded transparent-corner bento card)

Built with Cinetic v3 fx.py (https://github.com/Leonxlnx/cinetic, MIT License).
"""
import math
import random
import subprocess
import sys
import wave
from pathlib import Path

import cv2 as cv
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR = Path(__file__).resolve().parent
REAL = VIDEO_DIR / "real_assets"
OUT_DIR = ROOT / "assets" / "profile"
MP4_DIR = OUT_DIR / "videos"
PROOF_DIR = VIDEO_DIR / "proof_v3"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MP4_DIR.mkdir(parents=True, exist_ok=True)
PROOF_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(VIDEO_DIR))
import fx  # noqa: E402

# Video specs
W, H = 960, 540
FPS = 30
DUR = 5.2
N_FRAMES = int(round(FPS * DUR))  # 156 frames

# Bento card specs (all 6 are large 50% wide cards in a crisp 2x3 grid!)
CARD_W, CARD_H = 630, 326
GUT_X, GUT_B = 7, 10
INNER_W = CARD_W - GUT_X * 2   # 616
INNER_H = CARD_H - GUT_B       # 316
ART_H = 232                    # rich widescreen cinema viewport!
GIF_FPS = 10
GIF_FRAMES_STEP = 4            # 39 frames -> snappy instant GitHub load!

FONT_DIR = Path(r"C:\Windows\Fonts")


def fnt(name: str, size: int) -> ImageFont.FreeTypeFont:
    for cand in (name, "segoeuib.ttf", "segoeui.ttf", "arial.ttf"):
        p = FONT_DIR / cand
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


F_XL = fnt("segoeuib.ttf", 64)
F_LG = fnt("segoeuib.ttf", 46)
F_MD = fnt("segoeuib.ttf", 30)
F_SM = fnt("segoeui.ttf", 20)
F_EYE = fnt("consolab.ttf", 15)
F_MONO = fnt("consola.ttf", 17)
F_MONO_B = fnt("consolab.ttf", 19)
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
        d.text((x + 2, y + 3), text, font=font, fill=(0, 0, 0, 180))
    d.text((x, y), text, font=font, fill=fill)


def load_cover(path: Path, target_w=W, target_h=H, zoom=1.0, pan_x=0.0, pan_y=0.0) -> np.ndarray:
    """Load real image with smooth Ken Burns cover crop + optional pan."""
    im = Image.open(path).convert("RGB")
    sw, sh = im.size
    scale = max(target_w / sw, target_h / sh) * zoom
    nw, nh = int(round(sw * scale)), int(round(sh * scale))
    resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
    max_x = max(0, nw - target_w)
    max_y = max(0, nh - target_h)
    x0 = int(round(max_x * max(0.0, min(1.0, 0.5 + pan_x))))
    y0 = int(round(max_y * max(0.0, min(1.0, 0.5 + pan_y))))
    return np.asarray(resized.crop((x0, y0, x0 + target_w, y0 + target_h)), np.uint8)


def load_contain_glow(path: Path, bg_rgb, target_size=340, glow_rgb=(120, 120, 255), glow_alpha=0.35) -> np.ndarray:
    """Center a square logo on a cinematic dark studio plate with soft radial halo."""
    im = Image.open(path).convert("RGB")
    sw, sh = im.size
    sc = target_size / max(sw, sh)
    nw, nh = int(round(sw * sc)), int(round(sh * sc))
    logo = im.resize((nw, nh), Image.Resampling.LANCZOS)

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    g = np.exp(-(((xx - W / 2) / 260) ** 2 + ((yy - H / 2) / 200) ** 2))
    base = np.zeros((H, W, 3), np.float32)
    for c in range(3):
        base[..., c] = bg_rgb[c] + (glow_rgb[c] - bg_rgb[c]) * g * glow_alpha
    plate = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))

    px, py = (W - nw) // 2, (H - nh) // 2
    # Feather black edges smoothly using luminance-based alpha when logo sits on black
    arr = np.asarray(logo, np.float32)
    edge_bg = np.median(np.concatenate([arr[0, :, :], arr[-1, :, :]], axis=0), axis=0)
    if np.mean(edge_bg) < 25:
        # Screen blend onto glowing obsidian backdrop so logo floats seamlessly!
        patch = np.asarray(plate, np.float32)[py:py + nh, px:px + nw]
        screened = 255.0 - (255.0 - patch) * (255.0 - arr) / 255.0
        out = np.asarray(plate, np.uint8).copy()
        out[py:py + nh, px:px + nw] = np.clip(screened, 0, 255).astype(np.uint8)
        return out
    plate.paste(logo, (px, py))
    return np.asarray(plate, np.uint8)


def grade_vignette(arr: np.ndarray, tint=(0, 0, 0), tint_amt=0.0, vig=0.38, contrast=1.06, dark=1.0) -> np.ndarray:
    """Filmic color grade + vignette."""
    f = arr.astype(np.float32)
    if tint_amt > 0:
        f = f * (1 - tint_amt) + np.array(tint, np.float32)[None, None, :] * tint_amt
    if contrast != 1.0:
        f = (f - 128.0) * contrast + 128.0
    if dark != 1.0:
        f = f * dark
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r2 = ((xx - W / 2) / (W * 0.6)) ** 2 + ((yy - H / 2) / (H * 0.62)) ** 2
    v = np.clip(1.0 - vig * r2, 0.35, 1.0)[..., None]
    return np.clip(f * v, 0, 255).astype(np.uint8)


def apply_scrim_bottom(arr: np.ndarray, strength=0.68, start_frac=0.45) -> np.ndarray:
    """Smooth cinematic gradient scrim so typography over photography always pops."""
    yy = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]
    alpha = np.clip((yy - start_frac) / (1.0 - start_frac), 0.0, 1.0) ** 1.3 * strength
    return np.clip(arr.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)


def make_letterbox_pill(d: ImageDraw.ImageDraw, text: str, x: int, y: int, accent, bg=(10, 12, 16, 210)):
    bb = d.textbbox((0, 0), text, font=F_EYE)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    d.rounded_rectangle((x, y, x + tw + 26, y + th + 16), radius=8, fill=bg, outline=(*accent, 210), width=1)
    d.text((x + 13, y + 7 - bb[1]), text, font=F_EYE, fill=(*accent, 255))


# ---------------------------------------------------------------------------
# 6 COMPLETELY DISTINCT CINETIC V3 FILM BUILDERS
# ---------------------------------------------------------------------------

def build_zorvex():
    """ZORVEX CLI: Electric cyan-to-indigo terminal noir with giant vector Z mark -> live diff."""
    CYAN = (34, 211, 238)
    INDIGO = (129, 140, 248)
    MINT = (52, 211, 153)

    # Prebuild crisp hero plate replicating docs/logo.svg Z mark
    def make_logo_plate(p: float) -> np.ndarray:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        g = np.exp(-(((xx - W / 2) / 300) ** 2 + ((yy - H / 2) / 220) ** 2))
        base = np.zeros((H, W, 3), np.float32)
        base[..., 0] = 8 + g * 18
        base[..., 1] = 12 + g * 34
        base[..., 2] = 24 + g * 58
        img = np.clip(base, 0, 255).astype(np.uint8)
        # Subtle dot grid
        for gx in range(40, W, 48):
            for gy in range(30, H, 48):
                cv.circle(img, (gx, gy), 1, (30, 44, 72), -1)
        im = Image.fromarray(img)
        d = ImageDraw.Draw(im)
        # Rounded icon housing matching docs/logo.svg
        s = int(196 + math.sin(p * math.pi) * 14)
        bx0, by0 = W // 2 - s // 2, H // 2 - s // 2 - 22
        d.rounded_rectangle((bx0, by0, bx0 + s, by0 + s), radius=42, fill=(10, 15, 28), outline=(38, 62, 100), width=4)
        # Draw gradient-inspired Z stroke (crisp rounded caps matching docs/logo.svg)
        pad = int(s * 0.27)
        xL, xR = bx0 + pad, bx0 + s - pad
        yT, yB = by0 + pad, by0 + s - pad
        d.line((xL, yT, xR, yT, xL, yB, xR, yB), fill=CYAN, width=22, joint="curve")
        d.line((xL + 10, yB, xR, yB), fill=INDIGO, width=22)
        for ex, ey, ec in ((xL, yT, CYAN), (xR, yT, CYAN), (xL, yB, INDIGO), (xR, yB, INDIGO)):
            d.ellipse((ex - 11, ey - 11, ex + 11, ey + 11), fill=ec)
        draw_center(d, "ZORVEX", F_LG, cy=by0 + s + 34, fill=CREAM)
        draw_center(d, "TERMINAL-NATIVE AI CODING AGENT", F_EYE, cy=by0 + s + 70, fill=CYAN)
        return np.asarray(im, np.uint8)

    def make_diff_plate(p: float) -> np.ndarray:
        im = Image.new("RGB", (W, H), (7, 10, 19))
        d = ImageDraw.Draw(im)
        # Full-bleed split-pane terminal UI (NO floating small box!)
        d.rectangle((0, 0, W, 52), fill=(13, 19, 34))
        d.line((0, 52, W, 52), fill=(32, 48, 76), width=2)
        for i, c in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
            d.ellipse((24 + i * 24, 19, 36 + i * 24, 31), fill=c)
        d.text((112, 16), "zorvex  ·  side-by-side diff  ·  MCP connected", font=F_EYE, fill=CYAN)
        d.rounded_rectangle((W - 188, 12, W - 26, 40), radius=6, fill=(22, 48, 62), outline=CYAN, width=1)
        d.text((W - 172, 18), "BUILD MODE", font=F_EYE, fill=CYAN)

        # Left pane: Before | Right pane: After
        d.line((W // 2, 52, W // 2, H - 56), fill=(32, 48, 76), width=2)
        d.text((34, 72), "BEFORE  ·  src/auth/verify.ts", font=F_EYE, fill=(255, 134, 146))
        d.text((W // 2 + 34, 72), "AFTER   ·  snapshot #14  (/undo ready)", font=F_EYE, fill=MINT)

        left_lines = [
            "export async function auth(req) {",
            "  const hdr = req.headers.auth;",
            "  if (!hdr) throw new Error();",
            "  return jwt.decode(hdr);",
            "}",
        ]
        right_lines = [
            "export async function auth(req) {",
            "  const tok = getToken(req);",
            "  if (!tok) return deny(401, 'MISSING');",
            "  return await verifyStrict(tok, keys);",
            "}",
        ]
        for i, (ll, rr) in enumerate(zip(left_lines, right_lines)):
            if p < i * 0.08:
                continue
            ly = 122 + i * 56
            if i in (1, 2, 3):
                d.rectangle((22, ly - 8, W // 2 - 14, ly + 32), fill=(54, 20, 28))
                d.rectangle((W // 2 + 14, ly - 8, W - 22, ly + 32), fill=(14, 48, 38))
            d.text((36, ly), ll, font=F_MONO, fill=(255, 178, 186) if i in (1, 2, 3) else (142, 158, 186))
            d.text((W // 2 + 28, ly), rr, font=F_MONO, fill=MINT if i in (1, 2, 3) else (200, 214, 232))

        # Bottom provider bar
        d.rectangle((0, H - 56, W, H), fill=(11, 16, 28))
        d.line((0, H - 56, W, H - 56), fill=(32, 48, 76), width=2)
        d.text((34, H - 36), "OpenRouter  ·  Anthropic  ·  OpenAI  ·  Gemini  ·  Ollama", font=F_EYE, fill=INDIGO)
        d.line((W - 220, H - 28, W - 212, H - 20, W - 200, H - 35), fill=MINT, width=3, joint="curve")
        d.text((W - 190, H - 36), "PATH SANDBOXED", font=F_EYE, fill=MINT)
        return np.asarray(im, np.uint8)

    def frame(f: int) -> np.ndarray:
        t = f / (N_FRAMES - 1)
        if f < 36:
            return make_logo_plate(f / 36.0)
        if f < 62:
            u = ease_in_out((f - 36) / 25.0)
            pl = fx.split(make_logo_plate(1.0), make_diff_plate((f - 36) / 100.0), u, axis="x", pivot=0.5, bend=0.34, roll=0.45)
            lip = np.zeros((H, W), np.float32)
            lx, rx = int(W * 0.5 * (1 - u)), int(W * (0.5 + 0.5 * u))
            lip[:, max(0, lx - 4):min(W, lx + 4)] = 1.0
            lip[:, max(0, rx - 4):min(W, rx + 4)] = 1.0
            return fx.spill(pl, lip, CYAN, radius=28, gain=0.72 * math.sin(u * math.pi))
        if f < 130:
            return make_diff_plate(min(1.0, (f - 36) / 68.0))
        u = ease_in_out((f - 130) / 25.0)
        return fx.bands(make_diff_plate(1.0), make_logo_plate(0.5), u, cuts=[120, 270, 410], order=[0.2, 0.0, 0.45, 0.15], lag=0.38, direction=-1, blur=26)

    return frame, dict(root=130.81, accent=392.00, mode="keys")


def build_omnillm():
    """OMNILLM: Real glowing hexagonal prism logo + orbital light beams + $0.00 guardrail."""
    VIOLET = (139, 92, 246)
    CYAN = (34, 211, 238)
    EMERALD = (16, 185, 129)
    logo_src = REAL / "omnillm-logo.jpg"
    logo_base = load_contain_glow(logo_src, (5, 6, 14), target_size=370, glow_rgb=(99, 102, 241), glow_alpha=0.36)

    def make_prism_frame(p: float) -> np.ndarray:
        # Subtle breathing zoom on the real glowing prism
        sc = 1.0 + 0.09 * math.sin(p * math.pi)
        M = cv.getRotationMatrix2D((W / 2, H / 2), math.sin(p * 6.283) * 1.6, sc)
        out = cv.warpAffine(logo_base, M, (W, H), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        # Orbital energy dot sweeping around the prism ring
        ang = p * 2 * math.pi - 0.4
        ox = int(W / 2 + math.cos(ang) * 208)
        oy = int(H / 2 + math.sin(ang) * 66)
        glow = np.zeros((H, W), np.float32)
        cv.circle(glow, (ox, oy), 12, 1.0, -1)
        out = fx.spill(out, glow, CYAN, radius=38, gain=0.85)
        cv.circle(out, (ox, oy), 5, CREAM, -1, cv.LINE_AA)
        im = Image.fromarray(out)
        d = ImageDraw.Draw(im, "RGBA")
        # Clean top-left + bottom-right editorial tags
        make_letterbox_pill(d, "$0.00 STRICT FREE-ONLY", 34, 28, EMERALD)
        make_letterbox_pill(d, "19 / 19 PYTEST PASS", W - 224, H - 64, CYAN)
        return np.asarray(im.convert("RGB"), np.uint8)

    def make_policy_plate(p: float) -> np.ndarray:
        bg = load_contain_glow(logo_src, (5, 6, 14), target_size=520, glow_rgb=(139, 92, 246), glow_alpha=0.22)
        bg = grade_vignette(bg, dark=0.38, vig=0.45)
        im = Image.fromarray(bg)
        d = ImageDraw.Draw(im, "RGBA")
        draw_center(d, "$0.00", F_XL, cy=166, fill=EMERALD)
        draw_center(d, "Zero-cost OpenRouter gateway with fallback chains", F_SM, cy=230, fill=CREAM)
        # 3 live routing pill lanes (safely inside bento card crop!)
        lanes = [("Llama 3.3 70B :free", VIOLET, 0.92), ("DeepSeek R1 :free", CYAN, 0.84), ("Gemini Flash :free", EMERALD, 0.96)]
        for i, (lbl, col, pct) in enumerate(lanes):
            y = 278 + i * 48
            d.rounded_rectangle((210, y, 750, y + 36), radius=10, fill=(14, 18, 30, 225), outline=(*col, 160), width=1)
            fw = int(280 * smooth(p * 1.4 - i * 0.14) * pct)
            if fw > 12:
                d.rounded_rectangle((454, y + 9, 454 + fw, y + 27), radius=6, fill=(*col, 230))
            d.text((230, y + 8), lbl, font=F_EYE, fill=CREAM)
        return np.asarray(im.convert("RGB"), np.uint8)

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    radial = np.hypot((xx - W / 2) / (W / 2), (yy - H / 2) / (H / 2))
    front = fx.Front(radial, cell=12, jitter=0.05, seed=3)

    def frame(f: int) -> np.ndarray:
        if f < 56:
            return make_prism_frame(f / 56.0)
        if f < 78:
            u = ease_in_out((f - 56) / 21.0)
            return fx.coarse_cut(make_prism_frame(1.0), make_policy_plate(0.1), u, cell=36, origin=(W // 2, H // 2), peak=0.45)
        if f < 132:
            return make_policy_plate((f - 78) / 54.0)
        u = ease_in_out((f - 132) / 23.0)
        cov, rim = front.at(u, softness=0.03, width=0.055)
        pl = fx.matte(make_policy_plate(1.0), make_prism_frame(0.05), cov)
        return fx.spill(pl, rim, VIOLET, radius=32, gain=0.7)

    return frame, dict(root=146.83, accent=440.00, mode="shimmer")


def build_forestlink():
    """FORESTLINK AI: REAL misty forest canopy + REAL mountain artwork + 433 MHz LoRa mesh waves."""
    MINT = (74, 222, 128)
    AMBER = (255, 196, 84)
    canopy = REAL / "forestlink-canopy.jpg"
    mtn = REAL / "forestlink-app.jpg"

    def canopy_frame(p: float) -> np.ndarray:
        raw = load_cover(canopy, zoom=1.18, pan_y=-0.12 + p * 0.24)
        graded = grade_vignette(raw, tint=(8, 30, 22), tint_amt=0.22, vig=0.42, contrast=1.12, dark=0.92)
        graded = apply_scrim_bottom(graded, strength=0.62, start_frac=0.42)
        im = Image.fromarray(graded)
        d = ImageDraw.Draw(im, "RGBA")
        # Live LoRa signal telemetry ring emerging through canopy sunlight
        cx, cy = 480, 224
        for k in range(3):
            rp = (p * 1.4 + k / 3.0) % 1.0
            rad = int(28 + rp * 190)
            a = int((1 - rp) * 200)
            d.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), outline=(*MINT, a), width=3)
        d.ellipse((cx - 10, cy - 10, cx + 10, cy + 10), fill=(*MINT, 255))
        make_letterbox_pill(d, "LORA SX1278 · 433 MHz", 34, 28, MINT)
        draw_center(d, "OFF-GRID MESH", F_LG, cy=356, fill=CREAM)
        draw_center(d, "Android 8+  ·  ESP32-S3 Xtensa LX7  ·  Edge-AI", F_EYE, cy=404, fill=(212, 248, 224))
        return np.asarray(im.convert("RGB"), np.uint8)

    def mtn_frame(p: float) -> np.ndarray:
        raw = load_cover(mtn, zoom=1.12 + p * 0.06, pan_x=-0.06 + p * 0.12)
        graded = grade_vignette(raw, tint=(12, 34, 26), tint_amt=0.26, vig=0.36, dark=0.86)
        im = Image.fromarray(graded)
        d = ImageDraw.Draw(im, "RGBA")
        # Mesh hops across mountain ridges
        nodes = [(168, 360, "NODE-01"), (368, 285, "RELAY-02"), (596, 330, "GATEWAY"), (792, 250, "SOS")]
        for i in range(len(nodes) - 1):
            x0, y0, _ = nodes[i]
            x1, y1, _ = nodes[i + 1]
            col = AMBER if i == 2 else MINT
            d.line((x0, y0, x1, y1), fill=(*col, 220), width=4)
            # Moving radio packet
            u = (p * 1.9 + i * 0.25) % 1.0
            px, py = x0 + (x1 - x0) * u, y0 + (y1 - y0) * u
            d.ellipse((px - 8, py - 8, px + 8, py + 8), fill=(*CREAM, 255))
        for nx, ny, lbl in nodes:
            col = AMBER if lbl == "SOS" else MINT
            rp = (p * 2.0) % 1.0 if lbl == "SOS" else 0.0
            if lbl == "SOS":
                rad = int(16 + rp * 54)
                d.ellipse((nx - rad, ny - rad, nx + rad, ny + rad), outline=(*AMBER, int((1 - rp) * 230)), width=3)
            d.ellipse((nx - 14, ny - 14, nx + 14, ny + 14), fill=(12, 28, 22, 240), outline=(*col, 255), width=3)
            d.text((nx - 32, ny + 22), lbl, font=F_EYE, fill=(*CREAM, 255))
        make_letterbox_pill(d, "SOS PREEMPTION ACTIVE", 34, 28, AMBER)
        return np.asarray(im.convert("RGB"), np.uint8)

    def frame(f: int) -> np.ndarray:
        if f < 58:
            return canopy_frame(f / 58.0)
        if f < 82:
            u = ease_in_out((f - 58) / 23.0)
            return fx.bands(canopy_frame(1.0), mtn_frame((f - 58) / 70.0), u, cuts=[140, 270, 395], order=[0.0, 0.35, 0.15, 0.5], lag=0.42, direction=1, axis="y", blur=28)
        if f < 134:
            return mtn_frame((f - 58) / 76.0)
        u = ease_in_out((f - 134) / 21.0)
        return fx.coarse_cut(mtn_frame(1.0), canopy_frame(0.05), u, cell=32, origin=(480, 270), peak=0.45)

    return frame, dict(root=110.0, accent=329.63, mode="sonar")


def build_nomad():
    """NOMAD AGENT: Bespoke titanium gimbal prism photo + TRUST / VERIFIED LEARNING / OBSERVABILITY."""
    ORANGE = (255, 106, 0)
    NAVY = (10, 26, 62)
    hero_path = REAL / "nomad-hero.jpg"
    logo_path = REAL / "nomad-logo.png"

    # Extract crisp transparent nomad mark from white background logo
    raw_logo = np.asarray(Image.open(logo_path).convert("RGB"), np.uint8)
    lum = np.mean(raw_logo, axis=2)
    alpha_l = np.clip((242.0 - lum) / 48.0, 0.0, 1.0)
    logo_rgba = np.dstack([raw_logo, (alpha_l * 255).astype(np.uint8)])
    ys, xs = np.nonzero(alpha_l > 0.2)
    logo_crop = logo_rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    logo_pil = Image.fromarray(logo_crop, "RGBA")
    lh = 84
    lw = int(round(logo_pil.width * (lh / logo_pil.height)))
    logo_small = logo_pil.resize((lw, lh), Image.Resampling.LANCZOS)

    def gimbal_frame(p: float, caption: str = "", badge: str = "") -> np.ndarray:
        raw = load_cover(hero_path, zoom=1.04 + p * 0.14, pan_x=-0.04 + p * 0.08)
        graded = grade_vignette(raw, tint=NAVY, tint_amt=0.14, vig=0.35, contrast=1.10, dark=0.96)
        graded = apply_scrim_bottom(graded, strength=0.72, start_frac=0.46)
        im = Image.fromarray(graded)
        d = ImageDraw.Draw(im, "RGBA")
        if badge:
            make_letterbox_pill(d, badge, 34, 28, ORANGE)
        if caption:
            draw_center(d, caption, F_LG, cy=366, fill=CREAM)
        return np.asarray(im.convert("RGB"), np.uint8)

    def scoreboard_frame(p: float) -> np.ndarray:
        raw = load_cover(hero_path, zoom=1.22, pan_y=0.04)
        graded = grade_vignette(raw, tint=(2, 14, 38), tint_amt=0.45, vig=0.42, dark=0.44)
        im = Image.fromarray(graded).convert("RGBA")
        # Paste real NOMAD logo cleanly at top center (safely inside card crop!)
        im.alpha_composite(logo_small, (W // 2 - lw // 2, 118))
        d = ImageDraw.Draw(im, "RGBA")
        draw_center(d, "N O M A D", F_LG, cy=234, fill=CREAM)
        # Verified Scoreboard cards
        cards = [("24 / 24", "RED-TEAM BLOCKED", ORANGE), ("32 / 32", "EVALS PASSED", (255, 210, 140))]
        for i, (num, sub, col) in enumerate(cards):
            cx0 = 152 + i * 356
            d.rounded_rectangle((cx0, 282, cx0 + 300, 412), radius=18, fill=(8, 20, 46, 225), outline=(*col, 210), width=2)
            draw_center(d, num, F_LG, cy=334, fill=col, cx=cx0 + 150)
            draw_center(d, sub, F_EYE, cy=382, fill=CREAM, cx=cx0 + 150)
        return np.asarray(im.convert("RGB"), np.uint8)

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    diag = (xx / W) * 0.7 + (yy / H) * 0.3
    sweep = fx.Front(diag, cell=10, jitter=0.04, seed=19)

    def frame(f: int) -> np.ndarray:
        if f < 30:
            return gimbal_frame(f / 90.0, "TRUST", "AUTONOMOUS AI AGENT")
        if f < 60:
            return gimbal_frame(f / 90.0, "VERIFIED LEARNING", "OPENROUTER · PYTHON 3.11+")
        if f < 90:
            return gimbal_frame(f / 90.0, "OBSERVABILITY", "ZERO TRUST GUARDRAILS")
        if f < 112:
            u = ease_in_out((f - 90) / 21.0)
            cov, rim = sweep.at(u, softness=0.025, width=0.05)
            pl = fx.matte(gimbal_frame(1.0, "OBSERVABILITY"), scoreboard_frame(0.5), cov)
            return fx.spill(pl, rim, ORANGE, radius=36, gain=0.8)
        return scoreboard_frame(1.0)

    return frame, dict(root=98.0, accent=293.66, mode="brass")


def build_rforce():
    """RFORCE: Brisk documentary montage of ALL 3 real disaster-rescue photos + live map HUD."""
    AMBER = (255, 179, 71)
    TEAL = (45, 212, 191)
    p1 = REAL / "rforce-hero.png"
    p2 = REAL / "rforce-rescue-1.png"
    p3 = REAL / "rforce-rescue-2.png"

    def doc_frame(path: Path, p: float, badge: str, headline: str, accent, zoom=1.08, pan_x=0.0) -> np.ndarray:
        raw = load_cover(path, zoom=zoom + p * 0.08, pan_x=pan_x + (p - 0.5) * 0.06)
        graded = grade_vignette(raw, tint=(8, 22, 30), tint_amt=0.14, vig=0.38, contrast=1.12, dark=0.95)
        graded = apply_scrim_bottom(graded, strength=0.72, start_frac=0.48)
        im = Image.fromarray(graded)
        d = ImageDraw.Draw(im, "RGBA")
        make_letterbox_pill(d, badge, 34, 28, accent)
        draw_center(d, headline, F_LG, cy=358, fill=CREAM)
        return np.asarray(im.convert("RGB"), np.uint8)

    def hud_frame(p: float) -> np.ndarray:
        raw = load_cover(p3, zoom=1.16, pan_y=0.08)
        graded = grade_vignette(raw, tint=(6, 26, 34), tint_amt=0.36, vig=0.42, contrast=1.10, dark=0.68)
        im = Image.fromarray(graded)
        d = ImageDraw.Draw(im, "RGBA")
        # Tactical live volunteer nodes & route vectors projected over the flood aerial!
        pts = [(220, 360, "BOAT-A"), (470, 225, "COMMAND"), (715, 310, "AIR-02"), (620, 140, "MEDIC")]
        d.line((pts[0][0], pts[0][1], pts[1][0], pts[1][1], pts[2][0], pts[2][1]), fill=(*TEAL, 230), width=4)
        d.line((pts[1][0], pts[1][1], pts[3][0], pts[3][1]), fill=(*AMBER, 220), width=3)
        for i, (px, py, lbl) in enumerate(pts):
            col = AMBER if i == 1 else TEAL
            rp = (p * 2.2 + i * 0.25) % 1.0
            rad = int(14 + rp * 48)
            d.ellipse((px - rad, py - rad, px + rad, py + rad), outline=(*col, int((1 - rp) * 230)), width=3)
            d.ellipse((px - 10, py - 10, px + 10, py + 10), fill=(*col, 255))
            d.text((px - 32, py + 18), lbl, font=F_EYE, fill=CREAM)
        make_letterbox_pill(d, "LIVE LEAFLET OPS MAP", 34, 28, TEAL)
        draw_center(d, "SMART VOLUNTEER DISPATCH", F_MD, cy=468, fill=AMBER)
        return np.asarray(im.convert("RGB"), np.uint8)

    def frame(f: int) -> np.ndarray:
        if f < 40:
            return doc_frame(p1, f / 40.0, "NGO COMMAND", "Coordinate Every Responder", AMBER, zoom=1.06)
        if f < 56:
            u = ease_in_out((f - 40) / 15.0)
            return fx.bands(doc_frame(p1, 1.0, "NGO COMMAND", "Coordinate Every Responder", AMBER),
                            doc_frame(p2, 0.1, "LIVE RESCUE", "AI-Ranked Deployment", TEAL),
                            u, cuts=[180, 360], order=[0.0, 0.35, 0.15], lag=0.4, direction=-1, blur=30)
        if f < 94:
            return doc_frame(p2, (f - 40) / 54.0, "LIVE RESCUE", "AI-Ranked Deployment", TEAL, zoom=1.05, pan_x=-0.04)
        if f < 108:
            u = ease_in_out((f - 94) / 13.0)
            return fx.coarse_cut(doc_frame(p2, 1.0, "LIVE RESCUE", "AI-Ranked Deployment", TEAL), hud_frame(0.05), u, cell=32, origin=(480, 270), peak=0.45)
        return hud_frame((f - 94) / 62.0)

    return frame, dict(root=87.31, accent=311.13, mode="pulse")


def build_rover():
    """PESTICIDE ROVER (TomAItrix): Neon cyber-tomato logo + optical scan + 3-stage ESP32->ONNX->UDP pipeline."""
    CRIMSON = (255, 78, 66)
    CYAN = (34, 211, 238)
    LIME = (74, 222, 128)
    logo_src = REAL / "tomaito-logo.png"
    logo_base = load_contain_glow(logo_src, (5, 7, 10), target_size=395, glow_rgb=(255, 62, 52), glow_alpha=0.28)

    def cyber_tomato_frame(p: float) -> np.ndarray:
        sc = 1.02 + 0.08 * p
        M = cv.getRotationMatrix2D((W / 2, H / 2), 0, sc)
        out = cv.warpAffine(logo_base, M, (W, H), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        # Optical laser scan bar sweeping over the glowing tomato circuits
        sy = int(95 + (H - 190) * (0.5 - 0.5 * math.cos(p * 2 * math.pi)))
        scan_mask = np.zeros((H, W), np.float32)
        scan_mask[max(0, sy - 2):min(H, sy + 2), 160:W - 160] = 1.0
        out = fx.spill(out, scan_mask, CYAN, radius=20, gain=0.85)
        im = Image.fromarray(out)
        d = ImageDraw.Draw(im, "RGBA")
        # Corner target reticle
        cx, cy, pad = W // 2, H // 2, 178
        for sx, syc in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            px, py = cx + sx * pad, cy + syc * pad
            d.line((px, py, px - sx * 30, py), fill=(*LIME, 230), width=3)
            d.line((px, py, px, py - syc * 30), fill=(*LIME, 230), width=3)
        make_letterbox_pill(d, "TOMAITRIX · ONNX VISION", 34, 28, LIME)
        make_letterbox_pill(d, "ESP32-CAM · OV2640", W - 230, H - 64, CRIMSON)
        return np.asarray(im.convert("RGB"), np.uint8)

    def pipeline_frame(p: float) -> np.ndarray:
        bg = load_contain_glow(logo_src, (5, 7, 10), target_size=500, glow_rgb=(34, 211, 238), glow_alpha=0.14)
        bg = grade_vignette(bg, dark=0.30, vig=0.45)
        im = Image.fromarray(bg)
        d = ImageDraw.Draw(im, "RGBA")
        draw_center(d, "REAL-TIME HARDWARE PIPELINE", F_EYE, cy=100, fill=CYAN)
        steps = [
            ("ESP32-CAM", "MJPEG @ 81", LIME, 78),
            ("FASTAPI", "ONNX Infer", CYAN, 366),
            ("DEVKIT", "UDP Sprayer", CRIMSON, 654),
        ]
        for i, (ttl, sub, col, x0) in enumerate(steps):
            d.rounded_rectangle((x0, 178, x0 + 228, 344), radius=20, fill=(10, 14, 20, 232), outline=(*col, 230), width=3)
            draw_center(d, ttl, F_MD, cy=238, fill=col, cx=x0 + 114)
            draw_center(d, sub, F_EYE, cy=292, fill=CREAM, cx=x0 + 114)
            if i < 2:
                ax0, ax1 = x0 + 228, x0 + 288
                d.line((ax0, 261, ax1, 261), fill=(*CREAM, 160), width=3)
                u = (p * 2.1 + i * 0.4) % 1.0
                px = int(ax0 + (ax1 - ax0) * u)
                d.ellipse((px - 7, 254, px + 7, 268), fill=(*col, 255))
        draw_center(d, "L298N Dual Motors  ·  Relay Pump  ·  Live Dashboard", F_SM, cy=426, fill=STONE)
        return np.asarray(im.convert("RGB"), np.uint8)

    def frame(f: int) -> np.ndarray:
        if f < 62:
            return cyber_tomato_frame(f / 62.0)
        if f < 86:
            u = ease_in_out((f - 62) / 23.0)
            pl = fx.split(cyber_tomato_frame(1.0), pipeline_frame(0.1), u, axis="y", pivot=0.5, bend=0.28, roll=0.45)
            lip = np.zeros((H, W), np.float32)
            ly, ry = int(H * 0.5 * (1 - u)), int(H * (0.5 + 0.5 * u))
            lip[max(0, ly - 4):min(H, ly + 4), :] = 1.0
            lip[max(0, ry - 4):min(H, ry + 4), :] = 1.0
            return fx.spill(pl, lip, LIME, radius=26, gain=0.68 * math.sin(u * math.pi))
        if f < 134:
            return pipeline_frame((f - 62) / 72.0)
        u = ease_in_out((f - 134) / 21.0)
        return fx.coarse_cut(pipeline_frame(1.0), cyber_tomato_frame(0.05), u, cell=36, origin=(W // 2, H // 2), peak=0.45)

    return frame, dict(root=123.47, accent=369.99, mode="scan")


# ---------------------------------------------------------------------------
# Card frame wrapper + bespoke audio synthesis
# ---------------------------------------------------------------------------

def make_card_shell(title: str, subtitle: str, badge: str, is_star: bool, accent):
    mask_im = Image.new("L", (CARD_W, CARD_H), 0)
    ImageDraw.Draw(mask_im).rounded_rectangle((GUT_X, 0, GUT_X + INNER_W - 1, INNER_H - 1), radius=16, fill=255)
    mask = np.asarray(mask_im, np.uint8)

    footer = Image.new("RGBA", (CARD_W, CARD_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(footer)
    d.rectangle((GUT_X, ART_H, GUT_X + INNER_W - 1, INNER_H - 1), fill=(*CARD_BG, 255))
    d.line((GUT_X, ART_H, GUT_X + INNER_W - 1, ART_H), fill=(*CARD_LINE, 255), width=1)
    # Crisp subtle accent dot next to card title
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
    resized = cv.resize(art_rgb, (nw, nh), interpolation=cv.INTER_AREA)
    x0, y0 = (nw - INNER_W) // 2, max(0, (nh - ART_H) // 2)
    crop = resized[y0:y0 + ART_H, x0:x0 + INNER_W]

    canvas = np.zeros((CARD_H, CARD_W, 4), np.uint8)
    canvas[0:ART_H, GUT_X:GUT_X + INNER_W, :3] = crop
    canvas[0:ART_H, GUT_X:GUT_X + INNER_W, 3] = 255

    fa = footer_rgba[..., 3:4].astype(np.float32) / 255.0
    canvas[..., :3] = np.rint(canvas[..., :3] * (1 - fa) + footer_rgba[..., :3] * fa).astype(np.uint8)
    canvas[..., 3] = np.maximum(canvas[..., 3], footer_rgba[..., 3])
    canvas[..., 3] = np.minimum(canvas[..., 3], mask)
    return Image.fromarray(canvas, "RGBA")


def synth_audio(wav_path: Path, root: float, accent: float, mode: str):
    sr = 48000
    n = int(sr * DUR)
    t = np.arange(n, dtype=np.float32) / sr
    L = np.zeros(n, dtype=np.float32)
    R = np.zeros(n, dtype=np.float32)

    # Distinct harmonic voicing per film mood
    ratios = {
        "keys":    (1.0, 1.5, 2.0, 2.5),
        "shimmer": (1.0, 1.25, 1.5, 1.875),
        "sonar":   (1.0, 1.498, 2.0),
        "brass":   (0.5, 1.0, 1.5, 2.0),
        "pulse":   (0.5, 1.0, 1.19, 1.5),
        "scan":    (1.0, 1.33, 2.0),
    }[mode]
    env = np.minimum(1.0, t / 0.35) * np.minimum(1.0, (DUR - t) / 0.9)
    for i, r in enumerate(ratios):
        f = root * r
        det = 0.004 * (1 if i % 2 == 0 else -1)
        w1 = np.sin(2 * math.pi * f * (1 + det) * t)
        w2 = np.sin(2 * math.pi * f * (1 - det) * t)
        L += (w1 * 0.72 + w2 * 0.28) * env * (0.14 / (1 + i * 0.35))
        R += (w1 * 0.28 + w2 * 0.72) * env * (0.14 / (1 + i * 0.35))

    rng = np.random.default_rng(abs(hash(mode)) % 9999)

    def hit(at, f0, f1, dec, amp, pan=0.5):
        i0 = int(at * sr)
        ln = min(int(dec * 5 * sr), n - i0)
        if ln <= 0:
            return
        lt = np.arange(ln, dtype=np.float32) / sr
        fr = f0 * (f1 / f0) ** (lt / max(0.01, dec))
        s = np.sin(2 * math.pi * np.cumsum(fr) / sr) * np.exp(-lt / dec) * amp
        L[i0:i0 + ln] += s * math.sqrt(1 - pan)
        R[i0:i0 + ln] += s * math.sqrt(pan)

    def whoosh(at, dur, amp):
        i0 = int(at * sr)
        ln = min(int(dur * sr), n - i0)
        if ln <= 0:
            return
        lt = np.arange(ln, dtype=np.float32) / sr
        soft = np.convolve(rng.standard_normal(ln).astype(np.float32), np.ones(24, np.float32) / 24.0, mode="same")
        e = np.sin(math.pi * lt / dur) ** 1.6 * amp
        pan = np.linspace(0.2, 0.8, ln, dtype=np.float32)
        L[i0:i0 + ln] += soft * e * np.sqrt(1 - pan)
        R[i0:i0 + ln] += soft * e * np.sqrt(pan)

    hit(0.04, root * 1.1, root * 0.5, 0.22, 0.26)
    whoosh(1.2, 0.55, 0.26)
    hit(1.3, accent * 1.15, accent * 0.45, 0.16, 0.20, 0.55)
    if mode in ("pulse", "keys"):
        for k in range(4):
            hit(2.0 + k * 0.42, accent * (0.95 + k * 0.08), root, 0.08, 0.12, 0.35 + k * 0.1)
    elif mode in ("sonar", "scan"):
        hit(2.6, 880, 320, 0.14, 0.18, 0.5)
    hit(4.3, accent, root * 0.5, 0.35, 0.22)

    peak = max(1e-6, float(max(np.max(np.abs(L)), np.max(np.abs(R)))))
    sc = min(1.0, 0.80 / peak)
    inter = np.empty(n * 2, dtype=np.int16)
    inter[0::2] = np.rint(np.clip(L * sc, -1, 1) * 32767).astype(np.int16)
    inter[1::2] = np.rint(np.clip(R * sc, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(inter.tobytes())


SPECS = [
    dict(slug="zorvex-cli",      title="Zorvex CLI",      subtitle="Terminal AI coding agent · live diffs, /undo & MCP.",    badge="TypeScript", is_star=False, accent=(34, 211, 238),  builder=build_zorvex,     proof_f=(20, 96)),
    dict(slug="omnillm",         title="omniLLM",         subtitle="Zero-cost $0.00 OpenRouter gateway & smart routing.",    badge="Python",     is_star=False, accent=(139, 92, 246),  builder=build_omnillm,    proof_f=(28, 108)),
    dict(slug="forestlink",      title="ForestLink AI",   subtitle="Off-grid LoRa mesh & edge-AI connecting Android + ESP32.", badge="1",       is_star=True,  accent=(74, 222, 128),  builder=build_forestlink, proof_f=(22, 108)),
    dict(slug="nomad-agent",     title="NOMAD Agent",     subtitle="Autonomous AI · Trust, Verified Learning & Observability.", badge="Python", is_star=False, accent=(255, 106, 0),   builder=build_nomad,      proof_f=(14, 134)),
    dict(slug="rforce",          title="RForce",          subtitle="Disaster volunteer coordination & live Leaflet ops map.", badge="JavaScript", is_star=False, accent=(45, 212, 191),  builder=build_rforce,     proof_f=(16, 130)),
    dict(slug="pesticide-rover", title="Pesticide Rover", subtitle="TomAItrix · ESP32-CAM + FastAPI + ONNX disease sprayer.", badge="HTML",     is_star=False, accent=(255, 78, 66),   builder=build_rover,      proof_f=(24, 112)),
]


def render_one(spec, ffmpeg: str):
    slug = spec["slug"]
    frame_fn, acfg = spec["builder"]()
    mask, footer = make_card_shell(spec["title"], spec["subtitle"], spec["badge"], spec["is_star"], spec["accent"])

    wav_path = VIDEO_DIR / f"_{slug}.wav"
    mp4_path = MP4_DIR / f"{slug}.mp4"
    gif_path = OUT_DIR / f"tile-{slug}.gif"
    synth_audio(wav_path, acfg["root"], acfg["accent"], acfg["mode"])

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
    pf_a, pf_b = spec["proof_f"]
    for f in range(N_FRAMES):
        fr = frame_fn(f)
        proc.stdin.write(fr.tobytes())
        if f % GIF_FRAMES_STEP == 0:
            gif_frames.append(compose_card(fr, mask, footer))
        if f == pf_a:
            compose_card(fr, mask, footer).save(PROOF_DIR / f"{slug}_a.png")
        if f == pf_b:
            compose_card(fr, mask, footer).save(PROOF_DIR / f"{slug}_b.png")
            Image.fromarray(fr).save(PROOF_DIR / f"{slug}_full.png")

    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore")
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"{slug} failed: {err[-800:]}")

    # Quantize rounded-corner RGBA GIF cleanly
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
    print(f"Rendering {len(SPECS)} distinct Cinetic v3 films with real repo assets...")
    for s in SPECS:
        render_one(s, ffmpeg)
    print("All 6 unique Cinetic v3 films complete!")


if __name__ == "__main__":
    main()
