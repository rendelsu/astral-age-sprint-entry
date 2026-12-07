#!/usr/bin/env python3
"""Astral Age Sprint: One Minute of Star Magic — video generator.

Renders a 60-second vertical (1080x1920) pilot for an 80s New Age space
magic fantasy series, entirely procedurally: every pixel and every sound
is generated here from one fixed seed. No footage, no samples, no stock,
no borrowed art — original characters and original sound only.

Pipeline: this script renders frames at 540x960 / 24 fps, pipes them to
ffmpeg for the 1080x1920 H.264 encode, and synthesises an original
synth-pad soundtrack (numpy -> WAV -> AAC). keyframes.jpg is made
afterwards with the exact commands from the bounty RULES.txt.

Story (8 shots x 7.5 s, one hooded traveller throughout):
  1. Cliff under a ringed planet, chrome sun on the horizon.
  2. Chrome bridge over a crystal valley.
  3. The traveller raises the staff; a sigil ignites in the sky.
  4. Crystal cavern, light refracting through giant facets.
  5. A swirling nebula portal; chrome tetrahedra drift by.
  6. Floating islands under aurora ribbons.
  7. The great sigil completes; a beam of light answers.
  8. Bookend: the cliff again, the traveller holding the lit orb.
"""

import math
import random
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

W, H = 540, 960
FPS = 24
DURATION = 60
SHOTS = 8
SHOT_LEN = DURATION / SHOTS
SEED = 20261208

RNG = random.Random(SEED)
NP_RNG = np.random.default_rng(SEED)


# ---------------------------------------------------------------- helpers
def clamp(v, lo=0.0, hi=1.0):
    return lo if v < lo else hi if v > hi else v


def lerp(a, b, t):
    return a + (b - a) * t


def mix(c1, c2, t):
    return tuple(int(round(lerp(a, b, t))) for a, b in zip(c1, c2))


def ramp_lut(stops):
    """stops: list of (pos 0..1, (r,g,b)). Returns a 256x3 uint8 LUT."""
    xs = [s[0] for s in stops]
    lut = np.zeros((256, 3), dtype=np.uint8)
    for ch in range(3):
        ys = [s[1][ch] for s in stops]
        lut[:, ch] = np.interp(np.linspace(0, 1, 256), xs, ys)
    return lut


def fbm_gray(w, h, octaves=4, base=6):
    """Smooth value-noise field in 0..1, built from upscaled random grids."""
    acc = np.zeros((h, w), dtype=np.float64)
    amp = 1.0
    total = 0.0
    for o in range(octaves):
        gw = max(2, base * (2 ** o))
        gh = max(2, int(base * (2 ** o) * h / w))
        grid = NP_RNG.random((gh, gw))
        img = Image.fromarray((grid * 255).astype(np.uint8)).resize(
            (w, h), Image.BILINEAR)
        acc += np.asarray(img, dtype=np.float64) / 255.0 * amp
        total += amp
        amp *= 0.5
    return acc / total


def colorize(gray, lut):
    idx = (np.clip(gray, 0, 1) * 255).astype(np.uint8)
    rgb = lut[idx]
    return Image.fromarray(rgb, "RGB")


def vignette(img, strength=0.45):
    y, x = np.mgrid[0:H, 0:W].astype(np.float64)
    cx, cy = W / 2, H / 2
    d = np.sqrt(((x - cx) / (W * 0.62)) ** 2 + ((y - cy) / (H * 0.62)) ** 2)
    mask = np.clip(1.0 - strength * np.clip(d - 0.55, 0, 1) ** 1.5, 0, 1)
    arr = np.asarray(img).astype(np.float64) * mask[..., None]
    return Image.fromarray(arr.astype(np.uint8), "RGB")


_GLOW_CACHE = {}


def glow_sprite(radius, color):
    """Radial glow sprite (RGBA), cached by radius+color."""
    key = (radius, color)
    if key in _GLOW_CACHE:
        return _GLOW_CACHE[key]
    size = radius * 2 + 2
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    d = np.sqrt((x - radius) ** 2 + (y - radius) ** 2) / radius
    a = np.clip(1.0 - d, 0, 1) ** 2.2
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[..., 0] = color[0]
    arr[..., 1] = color[1]
    arr[..., 2] = color[2]
    arr[..., 3] = (a * 255).astype(np.uint8)
    spr = Image.fromarray(arr, "RGBA")
    _GLOW_CACHE[key] = spr
    return spr


def add_glow(img, cx, cy, radius, color, strength=1.0):
    """Screen-blend a glow onto an RGBA image, in place."""
    spr = glow_sprite(radius, color)
    if strength < 1.0:
        spr = spr.copy()
        alpha = spr.split()[3].point(lambda v: int(v * strength))
        spr.putalpha(alpha)
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    layer.paste(spr, (int(cx - radius), int(cy - radius)), spr)
    img.paste(ImageChops.screen(img.convert("RGB"), layer.convert("RGB")),
              (0, 0))
    return img


def starfield(draw, rng, count, box, bright=255, big=0.06):
    x0, y0, x1, y1 = box
    stars = []
    for _ in range(count):
        x = rng.uniform(x0, x1)
        y = rng.uniform(y0, y1)
        r = rng.random()
        if r < big:
            s = rng.uniform(1.6, 2.8)
            b = int(rng.uniform(200, bright))
        else:
            s = rng.uniform(0.6, 1.4)
            b = int(rng.uniform(110, 220))
        tint = rng.choice([(255, 255, 255), (200, 220, 255),
                           (255, 230, 200), (255, 200, 230)])
        col = tuple(int(c * b / 255) for c in tint)
        draw.ellipse([x - s, y - s, x + s, y + s], fill=col)
        stars.append((x, y, s, b))
    return stars


def chrome_sun(draw, cx, cy, r, top=(255, 214, 120), mid=(255, 110, 150),
               bot=(150, 60, 220)):
    """80s striped chrome sun: gradient disc, lower half cut by gaps."""
    steps = 48
    for i in range(steps):
        t = i / (steps - 1)
        col = mix(top, mid, clamp(t * 1.6)) if t < 0.625 else mix(
            mid, bot, clamp((t - 0.625) / 0.375))
        y0 = cy - r + 2 * r * t
        y1 = cy - r + 2 * r * (i + 1) / steps
        half = math.sqrt(max(0.0, r * r - (y0 + (y1 - y0) / 2 - cy) ** 2))
        draw.rectangle([cx - half, y0, cx + half, y1], fill=col)
    # horizontal stripe cuts, widening toward the bottom
    for k in range(6):
        gy = cy + r * (0.08 + 0.15 * k)
        gh = 1.5 + 1.6 * k
        half = math.sqrt(max(0.0, r * r - (gy - cy) ** 2))
        draw.rectangle([cx - half, gy, cx + half, gy + gh], fill=(10, 6, 30))
    # soft halo
    return (cx, cy, r)


def draw_crystal(draw, x, base_y, w, h, face, edge, dark):
    """One faceted crystal: tall polygon with light / mid / dark faces."""
    tip = (x, base_y - h)
    left = (x - w * 0.5, base_y)
    right = (x + w * 0.5, base_y)
    mid = (x + w * 0.12, base_y - h * 0.62)
    draw.polygon([tip, mid, right, left], fill=face)
    draw.polygon([tip, (x - w * 0.10, base_y - h * 0.55), left],
                 fill=edge)
    draw.polygon([tip, mid, (x + w * 0.05, base_y - h * 0.30), left],
                 fill=dark)
    draw.line([tip, left], fill=(255, 255, 255), width=1)
    draw.line([tip, right], fill=(255, 255, 255), width=1)


def draw_sigil(draw, cx, cy, r, rot, lit, col=(140, 240, 255),
               gold=(255, 210, 130)):
    """Concentric rune rings. lit in 0..1 controls how many runes glow."""
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col, width=3)
    draw.ellipse([cx - r * 0.82, cy - r * 0.82, cx + r * 0.82,
                  cy + r * 0.82], outline=gold, width=2)
    n = 16
    for k in range(n):
        a = rot + 2 * math.pi * k / n
        x0 = cx + math.cos(a) * r * 0.82
        y0 = cy + math.sin(a) * r * 0.82
        x1 = cx + math.cos(a) * r * 0.97
        y1 = cy + math.sin(a) * r * 0.97
        on = (k / n) < lit
        c = gold if on else (90, 90, 120)
        draw.line([x0, y0, x1, y1], fill=c, width=3 if on else 2)
        # small rune glyph just inside the ring
        gx = cx + math.cos(a) * r * 0.62
        gy = cy + math.sin(a) * r * 0.62
        if on:
            draw.ellipse([gx - 3, gy - 3, gx + 3, gy + 3], fill=gold)
        else:
            draw.ellipse([gx - 2, gy - 2, gx + 2, gy + 2],
                         outline=(110, 110, 140))
    # inner triangle
    pts = []
    for k in range(3):
        a = rot * 0.5 + 2 * math.pi * k / 3 - math.pi / 2
        pts.append((cx + math.cos(a) * r * 0.55,
                    cy + math.sin(a) * r * 0.55))
    draw.polygon(pts, outline=col, width=2)
    draw.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=gold)


def draw_traveller(draw, x, y, s, t, cloak=(38, 22, 66),
                   rim=(255, 170, 220), eye=(150, 250, 255),
                   staff=True, raise_arm=0.0):
    """Hooded traveller silhouette, s = height in px. y = feet position.
    raise_arm 0..1 lifts the staff arm toward the sky."""
    bob = math.sin(t * 2.0) * s * 0.012
    y += bob
    hw = s * 0.30  # half-width at hem
    # cloak body: tapered, slightly swaying hem
    sway = math.sin(t * 1.3) * s * 0.02
    hem_y = y
    shoulder_y = y - s * 0.62
    hood_y = y - s * 0.92
    draw.polygon([
        (x - hw * 0.28, shoulder_y),
        (x + hw * 0.28, shoulder_y),
        (x + hw + sway, hem_y),
        (x - hw + sway * 0.5, hem_y),
    ], fill=cloak)
    # rim light on the cloak edge facing the light
    draw.line([(x + hw * 0.28, shoulder_y), (x + hw + sway, hem_y)],
              fill=rim, width=2)
    # hood: pointed arc over the head
    draw.polygon([
        (x - s * 0.13, hood_y + s * 0.16),
        (x - s * 0.10, hood_y - s * 0.02),
        (x, hood_y - s * 0.10),
        (x + s * 0.11, hood_y - s * 0.01),
        (x + s * 0.13, hood_y + s * 0.16),
    ], fill=cloak)
    # face shadow with two glowing eyes
    draw.ellipse([x - s * 0.075, hood_y + s * 0.02,
                  x + s * 0.075, hood_y + s * 0.13], fill=(8, 4, 18))
    draw.ellipse([x - s * 0.045, hood_y + s * 0.065,
                  x - s * 0.015, hood_y + s * 0.085], fill=eye)
    draw.ellipse([x + s * 0.015, hood_y + s * 0.065,
                  x + s * 0.045, hood_y + s * 0.085], fill=eye)
    if staff:
        # staff in the right hand, arm rising with raise_arm
        hand_x = x + hw * 0.55
        hand_y = shoulder_y + s * 0.22 - raise_arm * s * 0.30
        top_x = hand_x + s * 0.10 + raise_arm * s * 0.06
        top_y = y - s * 1.12 - raise_arm * s * 0.10
        draw.line([hand_x, y - s * 0.05, top_x, top_y],
                  fill=(120, 90, 60), width=3)
        draw.ellipse([top_x - s * 0.035, top_y - s * 0.035,
                      top_x + s * 0.035, top_y + s * 0.035], fill=eye)
        return (top_x, top_y)
    return None


# ------------------------------------------------------- shot backgrounds
# Each builder returns (base_rgb_image, anim_state_dict).
# Palettes are 80s New Age: deep violet skies, magenta nebulae, chrome
# suns, teal/cyan glow, airbrushed gradients.

def _sky_base(rng, stops, stars=220):
    gray = fbm_gray(W, H, octaves=4, base=5)
    gray = np.clip(gray * 1.15 - 0.05, 0, 1)
    img = colorize(gray, ramp_lut(stops))
    d = ImageDraw.Draw(img)
    starfield(d, rng, stars, (0, 0, W, H * 0.75))
    return img


def _ground(img, y0, col_top, col_bot):
    d = ImageDraw.Draw(img)
    for yy in range(y0, H):
        t = (yy - y0) / max(1, H - y0)
        d.line([(0, yy), (W, yy)], fill=mix(col_top, col_bot, t))
    return d


def bg_shot1(rng):
    """Cliff under a ringed planet, chrome sun on the horizon."""
    stops = [(0.0, (8, 4, 28)), (0.45, (48, 16, 88)),
             (0.75, (140, 40, 110)), (1.0, (255, 120, 90))]
    img = _sky_base(rng, stops)
    d = ImageDraw.Draw(img)
    # ringed planet, upper right
    px, py, pr = 400, 210, 95
    for i in range(40):
        t = i / 39
        col = mix((200, 90, 160), (90, 40, 130), t)
        yy = py - pr + 2 * pr * t
        half = math.sqrt(max(0.0, pr * pr - (yy - py) ** 2))
        d.rectangle([px - half, yy, px + half, yy + 5], fill=col)
    # planet ring
    d.ellipse([px - pr * 1.7, py - pr * 0.28, px + pr * 1.7, py + pr * 0.28],
              outline=(255, 200, 160), width=4)
    d.ellipse([px - pr * 1.7, py - pr * 0.28, px + pr * 1.7, py + pr * 0.28],
              outline=(255, 120, 180), width=2)
    # chrome sun low on the horizon
    chrome_sun(d, 150, 700, 78)
    # cliff silhouette
    _ground(img, 780, (24, 10, 44), (6, 3, 16))
    d = ImageDraw.Draw(img)
    d.polygon([(0, 960), (0, 830), (120, 790), (300, 800), (430, 770),
               (540, 800), (540, 960)], fill=(16, 8, 34))
    d.polygon([(0, 960), (0, 860), (200, 830), (380, 845), (540, 820),
               (540, 960)], fill=(10, 5, 24))
    return img, {"traveller": (250, 800, 215), "orb_glow": (255, 150, 90)}


def bg_shot2(rng):
    """Chrome bridge over a crystal valley, neon grid horizon."""
    stops = [(0.0, (6, 10, 40)), (0.5, (30, 60, 130)),
             (0.8, (150, 60, 150)), (1.0, (255, 140, 110))]
    img = _sky_base(rng, stops, stars=180)
    d = ImageDraw.Draw(img)
    chrome_sun(d, 270, 640, 90)
    # neon grid floor
    for gx in range(-4, 12):
        x = 270 + gx * 60
        d.line([(270, 640), (x * 2 - 270, 960)], fill=(90, 220, 255),
               width=1)
    for gy in range(6):
        yy = 640 + int((960 - 640) * (gy / 5) ** 2)
        d.line([(0, yy), (W, yy)], fill=(90, 200, 255), width=1)
    # crystal valley below the bridge line
    for (cx, cw, ch, face, edge, dark) in [
            (60, 70, 150, (120, 60, 200), (200, 140, 255), (60, 30, 110)),
            (150, 90, 210, (90, 180, 230), (170, 240, 255), (40, 90, 130)),
            (430, 80, 180, (200, 80, 180), (255, 160, 220), (90, 30, 110)),
            (500, 60, 120, (120, 220, 200), (200, 255, 230), (50, 110, 100))]:
        draw_crystal(d, cx, 960, cw, ch, face, edge, dark)
    # chrome bridge: two converging rails + posts
    d.polygon([(0, 700), (540, 700), (430, 960), (110, 960)],
              fill=(70, 70, 110))
    d.line([(0, 700), (540, 700)], fill=(220, 240, 255), width=4)
    for k in range(7):
        t = k / 6
        x = lerp(60, 480, t)
        yb = lerp(700, 960, t)
        d.line([(x, yb), (x, yb - 26 - 40 * t)], fill=(200, 220, 255),
               width=3)
    return img, {"traveller": (270, 800, 150), "walk": True}


def bg_shot3(rng):
    """Sigil ignition: dark sky, traveller raising the staff."""
    stops = [(0.0, (4, 4, 20)), (0.5, (24, 12, 60)),
             (0.8, (90, 30, 100)), (1.0, (180, 70, 120))]
    img = _sky_base(rng, stops, stars=260)
    d = ImageDraw.Draw(img)
    # distant mountains
    d.polygon([(0, 960), (0, 820), (140, 760), (300, 815), (420, 770),
               (540, 820), (540, 960)], fill=(14, 8, 32))
    _ground(img, 860, (20, 10, 40), (5, 3, 14))
    return img, {"traveller": (270, 880, 170), "sigil": (270, 300, 150),
                 "raise": True}


def bg_shot4(rng):
    """Crystal cavern: giant facets framing the traveller."""
    stops = [(0.0, (10, 4, 30)), (0.5, (60, 20, 100)),
             (1.0, (190, 60, 140))]
    img = _sky_base(rng, stops, stars=120)
    d = ImageDraw.Draw(img)
    # cave walls left/right as dark masses
    d.polygon([(0, 0), (150, 0), (110, 960), (0, 960)], fill=(12, 6, 28))
    d.polygon([(540, 0), (410, 0), (460, 960), (540, 960)],
              fill=(12, 6, 28))
    # giant crystals
    draw_crystal(d, 90, 960, 150, 520, (150, 80, 230), (230, 170, 255),
                 (70, 30, 120))
    draw_crystal(d, 470, 960, 170, 600, (90, 200, 230), (180, 250, 255),
                 (40, 90, 140))
    draw_crystal(d, 180, 960, 90, 300, (220, 90, 180), (255, 170, 220),
                 (100, 35, 110))
    draw_crystal(d, 380, 960, 80, 260, (120, 230, 200), (210, 255, 235),
                 (50, 110, 100))
    # light beams from the top (soft, translucent so the crystals read)
    beam_layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    bd = ImageDraw.Draw(beam_layer)
    for bx, bc in [(250, (255, 220, 160, 70)), (300, (160, 230, 255, 60))]:
        bd.polygon([(bx - 14, 0), (bx + 14, 0), (bx + 52, 960),
                    (bx - 24, 960)], fill=bc)
    img = Image.alpha_composite(img.convert("RGBA"), beam_layer).convert("RGB")
    return img, {"traveller": (270, 900, 150)}


def bg_shot5(rng):
    """Nebula portal: swirling spiral, chrome tetrahedra drifting."""
    stops = [(0.0, (6, 4, 26)), (0.45, (70, 20, 110)),
             (0.75, (190, 60, 120)), (1.0, (255, 150, 100))]
    img = _sky_base(rng, stops, stars=200)
    d = ImageDraw.Draw(img)
    # spiral arms of the portal, drawn as fading arcs
    cx, cy = 270, 420
    for arm in range(3):
        for k in range(40):
            t = k / 39
            a = arm * 2.1 + t * 5.2
            r = 30 + t * 190
            x = cx + math.cos(a) * r
            y = cy + math.sin(a) * r * 0.82
            col = mix((255, 200, 120), (150, 80, 220), t)
            s = 7 - 5 * t
            d.ellipse([x - s, y - s, x + s, y + s], fill=col)
    d.ellipse([cx - 34, cy - 34, cx + 34, cy + 34], fill=(20, 8, 50))
    d.ellipse([cx - 34, cy - 34, cx + 34, cy + 34],
              outline=(255, 220, 160), width=3)
    _ground(img, 880, (18, 8, 38), (5, 3, 14))
    return img, {"traveller": (270, 900, 150), "portal": (270, 420),
                 "tetra": True}


def bg_shot6(rng):
    """Floating islands under aurora ribbons."""
    stops = [(0.0, (4, 14, 34)), (0.5, (20, 70, 110)),
             (0.8, (90, 130, 160)), (1.0, (200, 120, 150))]
    img = _sky_base(rng, stops, stars=200)
    d = ImageDraw.Draw(img)
    # aurora ribbons (static base; animated overlay adds the wave)
    for k, col in enumerate([(90, 255, 190), (120, 220, 255),
                             (200, 140, 255)]):
        pts = []
        for x in range(0, W + 20, 20):
            y = 180 + k * 55 + 26 * math.sin(x / 90.0 + k * 1.7)
            pts.append((x, y))
        d.line(pts, fill=col, width=16)
    # floating islands
    for (ix, iy, iw) in [(110, 700, 190), (400, 780, 210), (270, 560, 150)]:
        d.polygon([(ix - iw / 2, iy), (ix + iw / 2, iy),
                   (ix + iw * 0.28, iy + 90), (ix - iw * 0.2, iy + 110)],
                  fill=(30, 40, 70))
        d.ellipse([ix - iw / 2, iy - 18, ix + iw / 2, iy + 18],
                  fill=(60, 120, 90))
    return img, {"traveller": (270, 545, 130), "aurora": True}


def bg_shot7(rng):
    """The great sigil completes; a beam of light answers."""
    stops = [(0.0, (6, 4, 30)), (0.5, (50, 20, 110)),
             (0.8, (160, 60, 150)), (1.0, (255, 160, 110))]
    img = _sky_base(rng, stops, stars=260)
    d = ImageDraw.Draw(img)
    d.polygon([(0, 960), (0, 850), (180, 810), (360, 845), (540, 815),
               (540, 960)], fill=(14, 8, 34))
    _ground(img, 880, (22, 10, 44), (5, 3, 14))
    return img, {"traveller": (270, 890, 160), "sigil": (270, 330, 190),
                 "beam": True}


def bg_shot8(rng):
    """Bookend: the cliff again at dawn, the traveller holding the orb."""
    stops = [(0.0, (10, 6, 34)), (0.45, (70, 24, 100)),
             (0.75, (200, 70, 120)), (1.0, (255, 170, 100))]
    img = _sky_base(rng, stops, stars=200)
    d = ImageDraw.Draw(img)
    px, py, pr = 400, 210, 95
    for i in range(40):
        t = i / 39
        col = mix((255, 170, 130), (140, 60, 150), t)
        yy = py - pr + 2 * pr * t
        half = math.sqrt(max(0.0, pr * pr - (yy - py) ** 2))
        d.rectangle([px - half, yy, px + half, yy + 5], fill=col)
    d.ellipse([px - pr * 1.7, py - pr * 0.28, px + pr * 1.7, py + pr * 0.28],
              outline=(255, 220, 170), width=4)
    chrome_sun(d, 150, 700, 78)
    _ground(img, 780, (30, 12, 50), (8, 4, 18))
    d = ImageDraw.Draw(img)
    d.polygon([(0, 960), (0, 830), (120, 790), (300, 800), (430, 770),
               (540, 800), (540, 960)], fill=(20, 10, 40))
    d.polygon([(0, 960), (0, 860), (200, 830), (380, 845), (540, 820),
               (540, 960)], fill=(12, 6, 28))
    return img, {"traveller": (250, 800, 190), "orb_glow": (150, 240, 255),
                 "sigil": (270, 300, 90)}


BG_BUILDERS = [bg_shot1, bg_shot2, bg_shot3, bg_shot4,
               bg_shot5, bg_shot6, bg_shot7, bg_shot8]


# ------------------------------------------------------- frame animation
def build_shot_states():
    """Precompute per-shot drifting particles (deterministic)."""
    states = []
    for i in range(SHOTS):
        rng = random.Random(SEED + 1000 + i)
        parts = []
        for _ in range(46):
            parts.append((rng.uniform(0, W), rng.uniform(0, H),
                          rng.uniform(0.5, 2.2), rng.uniform(0.2, 0.9),
                          rng.choice([(255, 220, 160), (170, 230, 255),
                                      (255, 170, 220)])))
        states.append(parts)
    return states


PARTICLES = build_shot_states()


def render_frame(shot, base, anim, t_local, t_global):
    """One frame of a shot. t_local in 0..SHOT_LEN, t_global in 0..60."""
    img = base.convert("RGBA")
    d = ImageDraw.Draw(img)
    x, y, s = anim["traveller"]
    raise_arm = 0.0
    if anim.get("raise"):
        raise_arm = clamp(t_local / 2.5, 0, 1)
    walk_x = 0.0
    if anim.get("walk"):
        walk_x = math.sin(t_local * 1.1) * 8

    # sigil (shots 3, 7, 8): grows / lights up over the shot
    if "sigil" in anim:
        sx, sy, sr = anim["sigil"]
        lit = clamp(t_local / (SHOT_LEN * 0.7), 0, 1) if shot in (2, 6) else 1.0
        r_now = sr * (0.55 + 0.45 * clamp(t_local / 2.0, 0, 1)) \
            if shot in (2, 6) else sr
        draw_sigil(d, sx, sy, r_now, t_global * 0.25, lit)
        add_glow(img, sx, sy, int(r_now * 1.1), (140, 230, 255),
                 0.35 + 0.35 * lit)
        d = ImageDraw.Draw(img)

    # beam of light (shot 7): narrow, translucent, so the traveller stays visible
    if anim.get("beam"):
        strength = clamp((t_local - 3.0) / 2.0, 0, 1)
        if strength > 0:
            bx = 270
            beam = Image.new("RGBA", img.size, (0, 0, 0, 0))
            bd = ImageDraw.Draw(beam)
            bd.polygon([(bx - 14, 340), (bx + 14, 340), (bx + 34, 960),
                        (bx - 34, 960)],
                       fill=(255, 240, 200, int(70 * strength)))
            img = Image.alpha_composite(img, beam)
            d = ImageDraw.Draw(img)

    # portal swirl shimmer (shot 5): drifting chrome tetrahedra
    if anim.get("tetra"):
        for k in range(5):
            tx = 90 + k * 95 + 14 * math.sin(t_global * 0.7 + k * 2.0)
            ty = 180 + k * 90 + 10 * math.cos(t_global * 0.5 + k)
            ts = 16 + 6 * math.sin(t_global + k)
            d.polygon([(tx, ty - ts), (tx + ts * 0.8, ty + ts * 0.6),
                       (tx - ts * 0.8, ty + ts * 0.6)],
                      outline=(220, 240, 255), width=2)
            d.polygon([(tx, ty - ts), (tx + ts * 0.8, ty + ts * 0.6),
                       (tx, ty + ts * 0.2)], fill=(150, 170, 220))

    # aurora wave overlay (shot 6)
    if anim.get("aurora"):
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        for k, col in enumerate([(90, 255, 190, 70), (120, 220, 255, 60),
                                 (200, 140, 255, 55)]):
            pts = []
            for xx in range(0, W + 20, 20):
                yy = 180 + k * 55 + 26 * math.sin(
                    xx / 90.0 + k * 1.7 + t_global * 0.45)
                pts.append((xx, yy))
            od.line(pts, fill=col, width=14)
        img = Image.alpha_composite(img, overlay)
        d = ImageDraw.Draw(img)

    # traveller + staff orb glow
    orb = draw_traveller(d, x + walk_x, y, s, t_global,
                         raise_arm=raise_arm)
    if orb is not None:
        pulse = 0.75 + 0.25 * math.sin(t_global * 2.4)
        add_glow(img, orb[0], orb[1], int(s * 0.30),
                 (150, 240, 255), 0.55 * pulse)
        d = ImageDraw.Draw(img)
    if "orb_glow" in anim:
        add_glow(img, x + walk_x, y - s * 1.05, int(s * 0.45),
                 anim["orb_glow"], 0.30 + 0.15 * math.sin(t_global * 1.8))
        d = ImageDraw.Draw(img)

    # drifting sparkle particles
    for (px, py, pr, ph, col) in PARTICLES[shot]:
        yy = (py - t_global * 6 * ph) % H
        tw = 0.5 + 0.5 * math.sin(t_global * 2.0 + ph * 9.0)
        a = int(200 * tw)
        d.ellipse([px - pr, yy - pr, px + pr, yy + pr],
                  fill=col + (a,) if img.mode == "RGBA" else col)

    # gentle Ken Burns zoom across the shot
    z = 1.0 + 0.05 * (t_local / SHOT_LEN)
    cw, ch = int(W / z), int(H / z)
    ox, oy = (W - cw) // 2, (H - ch) // 2
    img = img.crop((ox, oy, ox + cw, oy + ch)).resize((W, H), Image.BICUBIC)
    return img.convert("RGB")


# ------------------------------------------------------- original soundtrack
NOTE_FREQ = {}
for _n, _name in enumerate(
        ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]):
    pass


def note_freq(semitone_from_a4):
    return 440.0 * (2.0 ** (semitone_from_a4 / 12.0))


def make_audio(path):
    """Original synth-pad soundtrack: chord pads, pentatonic plucks,
    sub bass and soft wind. 44.1 kHz stereo, 60 s."""
    sr = 44100
    n = sr * DURATION
    t = np.arange(n, dtype=np.float64) / sr
    out = np.zeros(n, dtype=np.float64)
    # one chord per shot: Am9, Fmaj7, Cmaj7, Gadd9, Am9, Fmaj7, Dm7, Am
    chords = [
        [-12, -5, 0, 4, 7],      # Am9 (A2 C3 E3 G3 B3)
        [-16, -12, -5, 0, 4],    # Fmaj7 (F2 A2 C3 E3)
        [-24, -17, -12, -5, -1],  # Cmaj7 (C2 G2 C3 E3 B3) approx
        [-14, -7, -2, 2, 7],     # Gadd9
        [-12, -5, 0, 4, 7],
        [-16, -12, -5, 0, 4],
        [-10, -3, 2, 5, 9],      # Dm7
        [-12, -5, 0, 4, 7],
    ]
    for ci, chord in enumerate(chords):
        t0 = ci * SHOT_LEN
        t1 = min(DURATION, t0 + SHOT_LEN + 1.5)
        seg = (t >= t0) & (t < t1)
        lt = t[seg] - t0
        env = np.minimum(1.0, lt / 1.8) * np.clip(
            (t1 - t[seg]) / 1.5, 0, 1) ** 0.5
        pad = np.zeros(seg.sum())
        for semi in chord:
            f = note_freq(semi)
            pad += np.sin(2 * np.pi * f * t[seg])
            pad += 0.6 * np.sin(2 * np.pi * f * 1.005 * t[seg] + 0.4)
            pad += 0.35 * np.sin(2 * np.pi * f * 2.0 * t[seg])
        out[seg] += pad * env * 0.05
        # sub bass on the root
        out[seg] += np.sin(2 * np.pi * note_freq(chord[0] - 12) *
                           t[seg]) * env * 0.06
    # pentatonic plucks, one every 0.5 s, notes from the current chord
    penta = [0, 3, 5, 7, 10, 12, 15]
    for k in range(int(DURATION * 2)):
        pt = k * 0.5 + 0.25
        ci = min(SHOTS - 1, int(pt // SHOT_LEN))
        semi = chords[ci][0] + 24 + penta[(k * 5 + ci) % len(penta)]
        f = note_freq(semi)
        idx = (t >= pt) & (t < pt + 0.9)
        lt = t[idx] - pt
        pluck = np.sin(2 * np.pi * f * t[idx]) * np.exp(-lt * 5.0)
        pluck += 0.4 * np.sin(2 * np.pi * f * 2.0 * t[idx]) * np.exp(-lt * 7.0)
        out[idx] += pluck * 0.10
    # soft wind: filtered noise swell
    wind = NP_RNG.standard_normal(n)
    kernel = np.ones(2048) / 2048
    wind = np.convolve(wind, kernel, mode="same")
    swell = 0.5 + 0.5 * np.sin(2 * np.pi * t / DURATION * 2 - 0.6)
    out += wind * swell * 0.012
    # gentle fade in/out and normalize
    fade = np.minimum(1.0, t / 2.0) * np.minimum(1.0, (DURATION - t) / 3.0)
    out *= fade
    peak = np.max(np.abs(out))
    out = out / peak * 0.85
    stereo = np.stack([out, out * 0.94], axis=1)
    pcm = (stereo * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


# ------------------------------------------------------- main
def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    video_path = out_dir.rstrip("/") + "/video.mp4"
    audio_path = out_dir.rstrip("/") + "/audio.wav"
    print("building shot backgrounds ...", flush=True)
    bases = []
    anims = []
    for i, builder in enumerate(BG_BUILDERS):
        rng = random.Random(SEED + i)
        base, anim = builder(rng)
        bases.append(base)
        anims.append(anim)
    print("synthesising soundtrack ...", flush=True)
    make_audio(audio_path)
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
        "-r", str(FPS), "-i", "-",
        "-i", audio_path,
        "-vf", "scale=1080:1920:flags=lanczos",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(FPS),
        "-preset", "medium", "-crf", "21",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
        "-shortest", video_path,
    ]
    print("encoding video ...", flush=True)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    total = FPS * DURATION
    for f in range(total):
        t_global = f / FPS
        shot = min(SHOTS - 1, int(t_global // SHOT_LEN))
        t_local = t_global - shot * SHOT_LEN
        frame = render_frame(shot, bases[shot], anims[shot],
                             t_local, t_global)
        try:
            proc.stdin.write(frame.tobytes())
        except BrokenPipeError:
            break
        if f % 240 == 0:
            print(f"  frame {f}/{total}", flush=True)
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise SystemExit(f"ffmpeg failed with code {proc.returncode}")
    print("wrote", video_path)
    print("wrote", audio_path)


if __name__ == "__main__":
    main()
