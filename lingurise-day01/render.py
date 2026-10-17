"""LinguRise - Grade 6 English, Day 01: "Introduce Yourself".

Renders a 15-second vertical (1080x1920, 30 fps) lesson clip with motion
graphics, a lip-synced cut-out presenter, the LinguRise logo, a music bed
and sound effects.

    python3 voice.py                      # narration -> build/*.wav
    python3 render.py                     # -> out/LinguRise_Day01_Introduce_Yourself.mp4
    python3 render.py --photo me.jpg      # use a real photo (background removed with rembg)
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
from functools import lru_cache
from multiprocessing import Pool

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.signal import resample_poly

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build")
OUT = os.path.join(HERE, "out")
FONTS = os.path.join(HERE, "assets", "fonts")

W, H, FPS, DUR = 1080, 1920, 30, 15.0
N = int(FPS * DUR)
M = 24  # margin for camera shake
CW, CH = W + 2 * M, H + 2 * M
SR = 48000

# ---------------------------------------------------------------- palette
NAVY = (11, 26, 79)
BLUE = (29, 78, 216)
INK = (15, 23, 42)
SLATE = (71, 85, 105)
YELLOW = (255, 212, 59)
ORANGE = (255, 122, 26)
GOLD = (255, 176, 32)
WHITE = (255, 255, 255)

# ---------------------------------------------------------------- timeline (seconds)
VO = {"intro": 0.55, "l1": 2.75, "l2": 5.45, "l3": 8.15, "outro": 10.65}
INTRO_END = 2.45
CARDS = [
    # (start, end, voice key, chip, lines of (word, highlighted), arabic)
    (2.45, 5.30, "l1", "PHRASE 1 / 3",
     [[("Hello!", 0)], [("My", 1), ("name", 1), ("is", 1), ("Sara.", 0)]],
     "مرحبًا! اسمي سارة."),
    (5.30, 8.00, "l2", "PHRASE 2 / 3",
     [[("I", 1), ("am", 1), ("11", 0)], [("years", 1), ("old.", 1)]],
     "عمري 11 سنة."),
    (8.00, 10.45, "l3", "PHRASE 3 / 3",
     [[("Nice", 1), ("to", 1), ("meet", 1)], [("you!", 1)]],
     "سعدتُ بلقائك!"),
    (10.45, 13.45, "outro", "YOUR TURN!",
     [[("My", 0), ("name", 0), ("is", 0), ("_____", 2)], [("I", 0), ("am", 0), ("___", 2), ("years", 0), ("old.", 0)]],
     "دورك! عرّف عن نفسك بصوتٍ عالٍ"),
]
END_START = 13.45
WAVES = [(2.70, 4.10), (13.55, 15.0)]
IMPACTS = [0.55, 2.45, 5.30, 8.00, 10.45, 13.45]
CONFETTI = [9.15, 10.6, 13.55]


# ---------------------------------------------------------------- helpers
def font(name, size):
    return ImageFont.truetype(os.path.join(FONTS, name), size)


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def prog(t, t0, t1):
    return clamp((t - t0) / (t1 - t0)) if t1 > t0 else float(t >= t0)


def ease_out_cubic(x):
    return 1 - (1 - x) ** 3


def ease_in_out(x):
    return x * x * (3 - 2 * x)


def ease_out_back(x, s=1.70158):
    x -= 1
    return 1 + (s + 1) * x ** 3 + s * x ** 2


def ease_in_back(x, s=1.70158):
    return (s + 1) * x ** 3 - s * x ** 2


def lerp(a, b, x):
    return a + (b - a) * x


def with_alpha(img, a):
    if a >= 0.999:
        return img
    img = img.copy()
    img.putalpha(img.getchannel("A").point(lambda v: int(v * a)))
    return img


def paste(canvas, sprite, x, y):
    """alpha-composite sprite at (x, y) (top-left, may be off-canvas)."""
    x, y = int(round(x)), int(round(y))
    sx, sy = max(0, -x), max(0, -y)
    ex, ey = min(sprite.width, canvas.width - x), min(sprite.height, canvas.height - y)
    if ex <= sx or ey <= sy:
        return
    canvas.alpha_composite(sprite, (x + sx, y + sy), (sx, sy, ex, ey))


def paste_c(canvas, sprite, cx, cy, scale=1.0, rot=0.0, alpha=1.0):
    """composite sprite centred at (cx, cy) in canvas (W/H) coordinates."""
    if alpha <= 0.003 or scale <= 0.01:
        return
    if abs(scale - 1) > 1e-3:
        sprite = sprite.resize((max(1, int(sprite.width * scale)), max(1, int(sprite.height * scale))), Image.LANCZOS)
    if abs(rot) > 0.05:
        sprite = sprite.rotate(rot, Image.BICUBIC, expand=True)
    sprite = with_alpha(sprite, alpha)
    paste(canvas, sprite, cx + M - sprite.width / 2, cy + M - sprite.height / 2)


def text_sprite(text, fnt, fill, rtl=False, stroke=0, stroke_fill=None, shadow=0, baseline=False):
    kw = {"direction": "rtl", "language": "ar"} if rtl else {}
    l, t, r, b = fnt.getbbox(text, stroke_width=stroke, **kw)
    if baseline:  # keep a common baseline so words of a line align
        t, b = 0, sum(fnt.getmetrics())
    pad = 8 + shadow * 2
    im = Image.new("RGBA", (r - l + 2 * pad, b - t + 2 * pad), (0, 0, 0, 0))
    if shadow:
        sh = Image.new("RGBA", im.size, (0, 0, 0, 0))
        ImageDraw.Draw(sh).text((pad - l, pad - t + shadow), text, font=fnt, fill=(0, 0, 40, 140), **kw)
        im = Image.alpha_composite(im, sh.filter(ImageFilter.GaussianBlur(shadow)))
    ImageDraw.Draw(im).text((pad - l, pad - t), text, font=fnt, fill=fill, stroke_width=stroke,
                            stroke_fill=stroke_fill, **kw)
    return im


def supersample(draw_fn, size, ss=2):
    big = Image.new("RGBA", (size[0] * ss, size[1] * ss), (0, 0, 0, 0))
    draw_fn(ImageDraw.Draw(big), ss)
    return big.resize(size, Image.LANCZOS)


def sticker(img, outline=12, shadow_alpha=110):
    """cut-out look: white outline + soft drop shadow (like a removed background)."""
    pad = outline * 2 + 40
    base = Image.new("RGBA", (img.width + 2 * pad, img.height + 2 * pad), (0, 0, 0, 0))
    base.paste(img, (pad, pad))
    a = base.getchannel("A").point(lambda v: 255 if v > 40 else 0)
    ring = a.filter(ImageFilter.MaxFilter(outline * 2 + 1)).filter(ImageFilter.GaussianBlur(1.2))
    sh = ring.filter(ImageFilter.GaussianBlur(16)).point(lambda v: v * shadow_alpha // 255)
    out = Image.new("RGBA", base.size, (0, 0, 0, 0))
    shadow = Image.new("RGBA", base.size, (5, 15, 60, 0))
    shadow.putalpha(sh)
    paste(out, shadow, 0, 18)
    white = Image.new("RGBA", base.size, WHITE + (0,))
    white.putalpha(ring)
    out.alpha_composite(white)
    out.alpha_composite(base)
    return out


# ---------------------------------------------------------------- logo
def make_logo_icon(size=220):
    def d(dr, s):
        S = size * s
        # gradient speech bubble (orange -> yellow)
        grad = Image.new("RGBA", (S, S))
        g = ImageDraw.Draw(grad)
        for i in range(S):
            k = i / S
            g.line([(0, i), (S, i)], fill=(255, int(lerp(110, 205, k)), int(lerp(20, 60, k)), 255))
        mask = Image.new("L", (S, S), 0)
        md = ImageDraw.Draw(mask)
        md.rounded_rectangle([0.06 * S, 0.04 * S, 0.94 * S, 0.80 * S], radius=0.24 * S, fill=255)
        md.polygon([(0.20 * S, 0.70 * S), (0.16 * S, 0.97 * S), (0.44 * S, 0.76 * S)], fill=255)
        dr._image.paste(grad, (0, 0), mask)
        # rising bars + arrow
        bw = 0.12 * S
        for i, hgt in enumerate((0.16, 0.27, 0.40)):
            x0 = 0.22 * S + i * 0.17 * S
            dr.rounded_rectangle([x0, 0.66 * S - hgt * S, x0 + bw, 0.66 * S], radius=0.03 * S, fill=WHITE)
        w = int(0.045 * S)
        dr.line([(0.20 * S, 0.47 * S), (0.42 * S, 0.30 * S), (0.54 * S, 0.37 * S), (0.76 * S, 0.17 * S)],
                fill=NAVY, width=w, joint="curve")
        dr.polygon([(0.82 * S, 0.11 * S), (0.67 * S, 0.15 * S), (0.79 * S, 0.27 * S)], fill=NAVY)
    return supersample(d, (size, size), 3)


def make_logo(h=220):
    icon = make_logo_icon(h)
    f = font("Poppins-800.ttf", int(h * 0.50))
    a = text_sprite("Lingu", f, WHITE)
    b = text_sprite("Rise", f, GOLD)
    gap = int(h * 0.08)
    wid = icon.width + gap + a.width + b.width - 16
    im = Image.new("RGBA", (wid, h), (0, 0, 0, 0))
    im.alpha_composite(icon, (0, 0))
    ty = (h - a.height) // 2 - int(h * 0.04)
    im.alpha_composite(a, (icon.width + gap, ty))
    im.alpha_composite(b, (icon.width + gap + a.width - 16, ty))
    return im, icon.width


# ---------------------------------------------------------------- presenter (illustrated student "Sara")
SKIN, SKIN_D, HAIR, SHIRT, SHIRT_D = (241, 192, 154), (222, 160, 120), (43, 26, 18), (255, 128, 52), (226, 98, 30)


def draw_avatar(mouth=0, blink=False):
    def d(dr, s):
        def e(box, **kw):
            dr.ellipse([v * s for v in box], **kw)

        def rr(box, r, **kw):
            dr.rounded_rectangle([v * s for v in box], radius=r * s, **kw)
        rr((150, 250, 450, 560), 110, fill=HAIR)            # long hair behind
        rr((95, 500, 505, 900), 150, fill=SHIRT)             # torso
        rr((95, 640, 505, 900), 40, fill=SHIRT)
        rr((255, 390, 345, 510), 30, fill=SKIN_D)            # neck
        dr.polygon([(v * s) for v in (300, 545, 228, 492, 262, 470)], fill=WHITE)  # collar
        dr.polygon([(v * s) for v in (300, 545, 372, 492, 338, 470)], fill=WHITE)
        rr((292, 548, 308, 640), 6, fill=SHIRT_D)
        e((128, 270, 172, 340), fill=SKIN_D)                 # ears
        e((428, 270, 472, 340), fill=SKIN_D)
        e((145, 120, 455, 460), fill=SKIN)                   # face
        dr.chord([v * s for v in (135, 95, 465, 420)], 180, 360, fill=HAIR)  # hair cap
        e((420, 110, 540, 300), fill=HAIR)                   # ponytail
        e((418, 150, 452, 184), fill=(255, 92, 140))         # hair tie
        e((190, 200, 330, 300), fill=SKIN)                   # fringe scallops
        e((300, 215, 432, 305), fill=SKIN)
        dr.chord([v * s for v in (150, 150, 300, 330)], 180, 270, fill=HAIR)
        for cx in (235, 365):                                # eyes
            if blink:
                dr.arc([v * s for v in (cx - 30, 300, cx + 30, 336)], 15, 165, fill=INK, width=7 * s)
            else:
                e((cx - 29, 282, cx + 29, 344), fill=WHITE)
                e((cx - 20, 294, cx + 20, 342), fill=(70, 40, 25))
                e((cx - 11, 304, cx + 11, 332), fill=INK)
                e((cx - 2, 300, cx + 12, 314), fill=WHITE)
            dr.arc([v * s for v in (cx - 34, 250, cx + 34, 290)], 200, 340, fill=HAIR, width=8 * s)  # brows
        e((180, 350, 240, 384), fill=(255, 140, 140, 90))    # cheeks
        e((360, 350, 420, 384), fill=(255, 140, 140, 90))
        dr.arc([v * s for v in (288, 340, 312, 366)], 20, 160, fill=SKIN_D, width=5 * s)  # nose
        if mouth == 0:
            dr.arc([v * s for v in (262, 362, 338, 412)], 20, 160, fill=(138, 44, 44), width=7 * s)
        else:
            h = 14 + mouth * 9
            dr.chord([v * s for v in (262, 380 - h, 338, 386 + h)], 0, 180, fill=(122, 31, 43))
            dr.rectangle([v * s for v in (272, 386, 328, 392)], fill=WHITE)
            if mouth >= 2:
                e((280, 386 + h * 0.45, 320, 386 + h * 1.05), fill=(240, 110, 120))
    return supersample(d, (600, 760), 2)


def draw_arm():
    def d(dr, s):
        dr.rounded_rectangle([60 * s, 30 * s, 130 * s, 300 * s], radius=35 * s, fill=SKIN)
        dr.ellipse([42 * s, 0, 148 * s, 110 * s], fill=SKIN)                 # palm
        for i in range(4):                                                    # fingers
            dr.rounded_rectangle([(48 + i * 25) * s, -0 * s, (68 + i * 25) * s, 60 * s], radius=10 * s, fill=SKIN)
        dr.rounded_rectangle([20 * s, 50 * s, 60 * s, 80 * s], radius=14 * s, fill=SKIN)  # thumb
        dr.rounded_rectangle([40 * s, 220 * s, 150 * s, 330 * s], radius=40 * s, fill=SHIRT)  # sleeve
    return supersample(d, (180, 330), 2)


# ---------------------------------------------------------------- card (speech bubble)
CARD_W, CARD_H, CARD_PAD = 960, 660, 50


def make_card_base(accent):
    sw, sh = CARD_W + 2 * CARD_PAD, CARD_H + 2 * CARD_PAD + 80
    shape = Image.new("L", (sw * 2, sh * 2), 0)
    d = ImageDraw.Draw(shape)
    P = CARD_PAD * 2
    d.rounded_rectangle([P, P, P + CARD_W * 2, P + CARD_H * 2], radius=110, fill=255)
    d.polygon([(sw - 70, P + CARD_H * 2 - 10), (sw + 30, P + CARD_H * 2 + 150), (sw + 90, P + CARD_H * 2 - 10)], fill=255)
    shape = shape.resize((sw, sh), Image.LANCZOS)
    out = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    shadow = Image.new("RGBA", (sw, sh), (4, 12, 50, 0))
    shadow.putalpha(shape.filter(ImageFilter.GaussianBlur(22)).point(lambda v: v * 120 // 255))
    paste(out, shadow, 0, 22)
    body = Image.new("RGBA", (sw, sh), WHITE + (255,))
    out.paste(body, (0, 0), shape)
    d = ImageDraw.Draw(out)
    d.rounded_rectangle([CARD_PAD, CARD_PAD, CARD_PAD + CARD_W, CARD_PAD + 14], radius=7, fill=accent)
    d.line([(CARD_PAD + 120, CARD_PAD + 500), (CARD_PAD + CARD_W - 120, CARD_PAD + 500)], fill=(226, 232, 240), width=4)
    return out


class Card:
    def __init__(self, spec):
        self.t0, self.t1, self.vo, chip, lines, ar = spec
        self.your_turn = chip.startswith("YOUR")
        accent = ORANGE if self.your_turn else BLUE
        self.base = make_card_base(accent)
        chip_bg = (255, 237, 213) if self.your_turn else (232, 240, 255)
        cs = text_sprite(chip, font("Poppins-700.ttf", 34), accent)
        chip_im = Image.new("RGBA", (cs.width + 36, cs.height + 8), (0, 0, 0, 0))
        ImageDraw.Draw(chip_im).rounded_rectangle([0, 0, chip_im.width - 1, chip_im.height - 1],
                                                  radius=chip_im.height // 2, fill=chip_bg)
        chip_im.alpha_composite(cs, (18, 4))
        self.base.alpha_composite(chip_im, (CARD_PAD + 50, CARD_PAD + 50))
        ar_size = 60
        while font("Cairo-800.ttf", ar_size).getlength(ar, direction="rtl") > CARD_W - 200:
            ar_size -= 2
        self.ar = text_sprite(ar, font("Cairo-800.ttf", ar_size), SLATE, rtl=True)
        # fit english
        size = 124
        while True:
            fnt = font("Poppins-800.ttf", size)
            space = fnt.getlength(" ")
            widths = [sum(fnt.getlength(w) for w, _ in ln) + space * (len(ln) - 1) for ln in lines]
            if max(widths) <= CARD_W - 90 or size < 60:
                break
            size -= 4
        asc, desc = fnt.getmetrics()
        lh = int((asc + desc) * 1.12)
        top = CARD_PAD + 130 + (370 - lh * len(lines)) // 2
        self.words = []  # dict(sprite, x, y, w, h, hl, t)
        n_chars = sum(len(w) for ln in lines for w, _ in ln)
        dur = json.load(open(os.path.join(BUILD, "durations.json")))[self.vo]
        t_start, t_span = VO[self.vo] + 0.05, dur * 0.82
        if self.your_turn:
            t_start, t_span = VO[self.vo] + 0.9, 1.3
        acc = 0
        for li, ln in enumerate(lines):
            x = CARD_PAD + (CARD_W - widths[li]) / 2
            y = top + li * lh
            for w, hl in ln:
                col = ORANGE if hl == 2 else (BLUE if hl else INK)
                spr = text_sprite(w, fnt, col, baseline=True)
                ww = fnt.getlength(w)
                self.words.append(dict(sprite=spr, x=x, y=y, w=ww, h=asc + desc, hl=hl, li=li,
                                       t=t_start + t_span * acc / n_chars))
                acc += len(w)
                x += ww + space
        self.line_done = {}
        for wd in self.words:
            self.line_done[wd["li"]] = max(self.line_done.get(wd["li"], 0), wd["t"] + 0.15)

    def sprite(self, t):
        im = self.base.copy()
        d = ImageDraw.Draw(im)
        # highlighter marks (under the words)
        for li, td in self.line_done.items():
            hw = [w for w in self.words if w["li"] == li and w["hl"] == 1]
            if not hw:
                continue
            p = ease_out_cubic(prog(t, td, td + 0.35))
            if p <= 0:
                continue
            x0, x1 = hw[0]["x"] - 14, hw[-1]["x"] + hw[-1]["w"] + 14
            y0 = hw[0]["y"] + hw[0]["h"] * 0.42
            d.rounded_rectangle([x0, y0, lerp(x0, x1, p), y0 + hw[0]["h"] * 0.5], radius=16, fill=YELLOW + (230,))
        for wd in self.words:
            p = prog(t, wd["t"], wd["t"] + 0.22)
            if p <= 0:
                continue
            spr = wd["sprite"]
            if wd["hl"] == 2:  # blanks pulse on "your turn"
                p2 = 1 + 0.08 * math.sin((t - wd["t"]) * 9) * prog(t, wd["t"] + 0.3, wd["t"] + 0.5)
                s = ease_out_back(p) * p2
            else:
                s = lerp(0.55, 1.0, ease_out_back(p))
            if abs(s - 1) > 0.01:
                spr = spr.resize((max(1, int(spr.width * s)), max(1, int(spr.height * s))), Image.LANCZOS)
            spr = with_alpha(spr, clamp(p * 2.5))
            cx = wd["x"] + wd["sprite"].width / 2 - 8
            cy = wd["y"] + wd["sprite"].height / 2 - 8 + (1 - ease_out_cubic(p)) * 30
            paste(im, spr, cx - spr.width / 2, cy - spr.height / 2)
        pa = prog(t, self.line_done[max(self.line_done)] - 0.1, self.line_done[max(self.line_done)] + 0.35)
        if pa > 0:
            paste(im, with_alpha(self.ar, pa), CARD_PAD + (CARD_W - self.ar.width) / 2,
                  CARD_PAD + 535 - self.ar.height / 2 + (1 - ease_out_cubic(pa)) * 24)
        return im

    def transform(self, t):
        """returns (alpha, scale, rot, dy) or None when hidden."""
        if t < self.t0 or t > self.t1 + 0.3:
            return None
        pin = prog(t, self.t0, self.t0 + 0.42)
        pout = prog(t, self.t1 - 0.05, self.t1 + 0.25)
        if pout > 0:
            k = ease_in_back(pout)
            return 1 - pout, 1 - 0.15 * pout, 6 * pout, -260 * k
        k = ease_out_back(pin)
        return clamp(pin * 3), lerp(0.7, 1.0, k), lerp(-8, 0, k), lerp(300, 0, ease_out_cubic(pin))


# ---------------------------------------------------------------- background
def make_bg():
    y = np.linspace(0, 1, CH)[:, None]
    x = np.linspace(0, 1, CW)[None, :]
    top, mid, bot = np.array(NAVY), np.array((18, 60, 156)), np.array((34, 120, 230))
    k = np.clip(y * 1.6, 0, 1)[..., None]
    k2 = np.clip((y - 0.55) / 0.45, 0, 1)[..., None]
    img = top * (1 - k) + mid * k
    img = img * (1 - k2) + bot * k2
    glow = np.exp(-(((x - 0.8) / 0.45) ** 2 + ((y - 0.15) / 0.25) ** 2))[..., None]
    img = img + glow * np.array((40, 60, 120)) * 0.6
    img = np.clip(img, 0, 255).astype(np.uint8)
    bg = Image.fromarray(img).convert("RGBA")
    d = ImageDraw.Draw(bg)
    for gy in range(40, CH, 64):  # dotted notebook grid
        for gx in range(40, CW, 64):
            d.ellipse([gx - 2, gy - 2, gx + 2, gy + 2], fill=(255, 255, 255, 28))
    return bg


def make_bokeh(seed=3):
    rnd = random.Random(seed)
    lay = Image.new("RGBA", (CW, CH + 600), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    for _ in range(18):
        r = rnd.randint(40, 150)
        x, y = rnd.randint(0, CW), rnd.randint(0, CH + 600)
        c = rnd.choice([(110, 200, 255), (255, 210, 90), (255, 130, 200), (140, 255, 220)])
        d.ellipse([x - r, y - r, x + r, y + r], fill=c + (rnd.randint(18, 40),))
    return lay.filter(ImageFilter.GaussianBlur(14))


def make_floaters(seed=7):
    rnd = random.Random(seed)
    items = []
    glyphs = list("AaBbCcDdEeHhKkQqRrXxYyZz") + ["Hi", "ABC", "?", "!", "Hello"]
    for i in range(22):
        g = rnd.choice(glyphs)
        size = rnd.randint(70, 190) if len(g) == 1 else rnd.randint(60, 110)
        col = rnd.choice([(255, 255, 255), (255, 212, 59), (125, 211, 252), (255, 160, 200), (167, 243, 208)])
        spr = text_sprite(g, font("Poppins-800.ttf", size), col + (255,))
        items.append(dict(spr=with_alpha(spr, rnd.uniform(0.10, 0.22)), x=rnd.uniform(0, W), y=rnd.uniform(0, H),
                          v=rnd.uniform(18, 55), sway=rnd.uniform(10, 40), ph=rnd.uniform(0, 6.28),
                          rot=rnd.uniform(-25, 25), vr=rnd.uniform(-12, 12)))
    return items


def make_rays(r=620, n=14):
    def d(dr, s):
        c = r * s
        for i in range(n):
            a0 = i * 2 * math.pi / n
            a1 = a0 + math.pi / n * 0.55
            dr.polygon([(c, c), (c + c * math.cos(a0), c + c * math.sin(a0)),
                        (c + c * math.cos(a1), c + c * math.sin(a1))], fill=(255, 255, 255, 30))
    im = supersample(d, (2 * r, 2 * r), 1)
    mask = Image.new("L", im.size, 0)
    ImageDraw.Draw(mask).ellipse([0, 0, 2 * r, 2 * r], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(120))
    a = np.array(im.getchannel("A"), dtype=np.float32) * np.array(mask, dtype=np.float32) / 255
    im.putalpha(Image.fromarray(a.astype(np.uint8)))
    glow = Image.new("RGBA", im.size, (0, 0, 0, 0))
    ImageDraw.Draw(glow).ellipse([r - 330, r - 330, r + 330, r + 330], fill=(140, 220, 255, 90))
    glow = glow.filter(ImageFilter.GaussianBlur(70))
    return im, glow


def make_vignette():
    y = np.linspace(-1, 1, H)[:, None]
    x = np.linspace(-1, 1, W)[None, :]
    v = 1 - 0.38 * np.clip((x ** 2 * 0.8 + y ** 2) - 0.35, 0, 1.5)
    return v[..., None].astype(np.float32)


def make_sweep():
    band = Image.new("RGBA", (500, CH + 800), (0, 0, 0, 0))
    d = ImageDraw.Draw(band)
    for i in range(500):
        a = int(70 * math.exp(-((i - 250) / 90) ** 2))
        d.line([(i, 0), (i, CH + 800)], fill=(255, 255, 255, a))
    return band.rotate(-20, Image.BICUBIC, expand=True)


# ---------------------------------------------------------------- confetti
def confetti_particles(t0, seed):
    rnd = random.Random(seed)
    cols = [YELLOW, ORANGE, (59, 130, 246), (236, 72, 153), (34, 197, 94), WHITE]
    ps = []
    for _ in range(90):
        a = rnd.uniform(-math.pi * 0.95, -math.pi * 0.05)
        sp = rnd.uniform(700, 1700)
        ps.append(dict(t0=t0, x=W / 2 + rnd.uniform(-60, 60), y=rnd.choice([1050, 1200]), vx=math.cos(a) * sp * 0.8,
                       vy=math.sin(a) * sp, c=rnd.choice(cols), w=rnd.randint(12, 22), h=rnd.randint(6, 12),
                       r0=rnd.uniform(0, 6.28), vr=rnd.uniform(-12, 12), life=rnd.uniform(1.4, 2.2)))
    return ps


def draw_confetti(canvas, t, parts):
    d = ImageDraw.Draw(canvas)
    for p in parts:
        dt = t - p["t0"]
        if dt < 0 or dt > p["life"]:
            continue
        drag = 1 - math.exp(-2.2 * dt)
        x = p["x"] + p["vx"] * drag / 2.2
        y = p["y"] + p["vy"] * drag / 2.2 + 900 * dt * dt / 2
        r = p["r0"] + p["vr"] * dt
        a = int(255 * clamp((p["life"] - dt) / 0.4))
        cw = p["w"] * abs(math.cos(r * 1.3)) + 2
        pts = [(-cw, -p["h"]), (cw, -p["h"]), (cw, p["h"]), (-cw, p["h"])]
        pts = [(x + M + px * math.cos(r) - py * math.sin(r), y + M + px * math.sin(r) + py * math.cos(r)) for px, py in pts]
        d.polygon(pts, fill=p["c"] + (a,))


# ---------------------------------------------------------------- audio
def make_audio(voice_start):
    n = int(SR * DUR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(1)
    mix_m = np.zeros(n)
    mix_fx = np.zeros(n)
    mix_v = np.zeros(n)

    def add(buf, sig, at, gain=1.0):
        i = int(at * SR)
        j = min(n, i + len(sig))
        if i < n:
            buf[i:j] += sig[: j - i] * gain

    def env(length, a, dcy):
        tt = np.arange(int(length * SR)) / SR
        return np.minimum(tt / max(a, 1e-4), 1) * np.exp(-tt / dcy)

    def onepole(x, cut):
        cut = np.broadcast_to(np.asarray(cut, dtype=float), x.shape)
        alpha = 1 - np.exp(-2 * np.pi * cut / SR)
        y = np.empty_like(x)
        acc = 0.0
        for i in range(len(x)):
            acc += alpha[i] * (x[i] - acc)
            y[i] = acc
        return y

    # --- music bed: 112 bpm, C - G - Am - F
    bpm = 112
    beat = 60 / bpm
    chords = [[60, 64, 67], [55, 59, 62], [57, 60, 64], [53, 57, 60]]
    hz = lambda m: 440 * 2 ** ((m - 69) / 12)
    music_start = 0.55
    nb = int((DUR - music_start) / beat) + 1
    for b in range(nb):
        tb = music_start + b * beat
        ch = chords[(b // 4) % 4]
        for e8 in range(2):  # pluck arpeggio in 8ths
            note = ch[(b * 2 + e8) % 3] + 12
            L = 0.45
            tt = np.arange(int(L * SR)) / SR
            f = hz(note)
            sig = (np.sin(2 * np.pi * f * tt) + 0.35 * np.sin(4 * np.pi * f * tt) + 0.12 * np.sin(6 * np.pi * f * tt))
            add(mix_m, sig * env(L, 0.004, 0.14), tb + e8 * beat / 2, 0.10)
        if b % 4 == 0:  # pad + bass per bar
            L = beat * 4
            tt = np.arange(int(L * SR)) / SR
            pad = sum(np.sin(2 * np.pi * hz(m) * tt + np.sin(2 * np.pi * 0.3 * tt)) for m in ch)
            pe = np.minimum(tt / 0.3, 1) * np.minimum((L - tt) / 0.3, 1)
            add(mix_m, pad * pe, tb, 0.035)
        if tb >= INTRO_END - 0.05:
            bt = np.arange(int(0.3 * SR)) / SR
            add(mix_m, np.sin(2 * np.pi * hz(ch[0] - 24) * bt) * env(0.3, 0.005, 0.12), tb, 0.22)
            if b % 2 == 0:  # kick
                kt = np.arange(int(0.25 * SR)) / SR
                kick = np.sin(2 * np.pi * (50 * kt + 90 * (1 - np.exp(-kt * 30)) / 30)) * np.exp(-kt * 14)
                add(mix_m, kick, tb, 0.55)
            else:  # clap
                cl = rng.normal(0, 1, int(0.15 * SR))
                cl = cl - onepole(cl, 1500.0)
                add(mix_m, cl * env(0.15, 0.002, 0.04), tb, 0.12)
            hat = rng.normal(0, 1, int(0.05 * SR))
            hat = hat - onepole(hat, 7000.0)
            add(mix_m, hat * env(0.05, 0.001, 0.012), tb + beat / 2, 0.08)
    fade = np.clip((DUR - t) / 0.9, 0, 1)
    mix_m *= fade

    # --- sfx
    def whoosh(L=0.45, f0=300, f1=4000, g=0.35):
        x = rng.normal(0, 1, int(L * SR))
        tt = np.arange(len(x)) / SR
        cut = f0 * (f1 / f0) ** (tt / L)
        y = onepole(x, cut) - onepole(x, cut * 0.25)
        return y * np.sin(np.pi * tt / L) ** 2 * g * 3

    def pop(f=600):
        L = 0.09
        tt = np.arange(int(L * SR)) / SR
        ph = 2 * np.pi * (f * tt + f * 1.5 * tt * tt / L)
        return np.sin(ph) * np.exp(-tt * 45)

    def ding(f=1320, L=1.2):
        tt = np.arange(int(L * SR)) / SR
        return sum(a * np.sin(2 * np.pi * f * r * tt) * np.exp(-tt * dk)
                   for r, a, dk in ((1, 1, 3.5), (2.76, 0.4, 6), (5.4, 0.2, 10))) * np.minimum(tt / 0.002, 1)

    def boom():
        L = 1.2
        tt = np.arange(int(L * SR)) / SR
        sub = np.sin(2 * np.pi * (40 * tt + 50 * (1 - np.exp(-tt * 8)) / 8)) * np.exp(-tt * 3)
        nz = onepole(rng.normal(0, 1, len(tt)), 900.0) * np.exp(-tt * 9)
        return sub + nz * 0.8

    riser = whoosh(0.6, 200, 6000, 0.25) * np.linspace(0.2, 1, int(0.6 * SR))
    add(mix_fx, riser, 0.0, 0.8)
    add(mix_fx, boom(), 0.55, 0.65)
    add(mix_fx, ding(1568, 1.5), 0.6, 0.12)
    for ti in IMPACTS[1:]:
        add(mix_fx, whoosh(), ti - 0.12, 0.45)
    for k, tc in enumerate(CONFETTI):
        for j, f in enumerate((1568, 1976, 2349, 3136)):
            add(mix_fx, ding(f, 0.6), tc + j * 0.05, 0.05)
        add(mix_fx, whoosh(0.3, 2000, 9000, 0.2), tc, 0.3)
    add(mix_fx, ding(1046, 2.0), END_START + 0.05, 0.12)
    add(mix_fx, ding(1568, 2.0), END_START + 0.12, 0.08)
    for key, at in voice_start.items():
        v, vsr = sf.read(os.path.join(BUILD, f"{key}.wav"))
        v = resample_poly(v, SR, vsr)
        v = v / (np.max(np.abs(v)) + 1e-9) * 0.9
        add(mix_v, v, at)
    return mix_m, mix_fx, mix_v


def finish_audio(mix_m, mix_fx, mix_v, word_times, mark_times):
    n = len(mix_m)
    rng = np.random.default_rng(5)

    def add(sig, at, gain):
        i = int(at * SR)
        j = min(n, i + len(sig))
        if 0 <= i < n:
            mix_fx[i:j] += sig[: j - i] * gain
    for wt in word_times:
        L = 0.08
        tt = np.arange(int(L * SR)) / SR
        f = rng.uniform(700, 1000)
        add(np.sin(2 * np.pi * (f * tt + f * 2 * tt * tt / L)) * np.exp(-tt * 55), wt, 0.06)
    for mt in mark_times:
        L = 0.25
        x = rng.normal(0, 1, int(L * SR))
        tt = np.arange(len(x)) / SR
        add(x * np.sin(np.pi * tt / L) * 0.15, mt, 0.25)  # marker swipe
    # ducking
    ev = np.abs(mix_v)
    k = int(0.08 * SR)
    ev = np.convolve(ev, np.ones(k) / k, mode="same")
    duck = 1 - 0.55 * np.clip(ev / 0.08, 0, 1)
    mix = mix_m * duck + mix_fx + mix_v
    mix = np.tanh(mix * 1.1) / np.tanh(1.1)
    mix = mix / (np.max(np.abs(mix)) + 1e-9) * 0.89
    st = np.stack([mix, mix], axis=1)
    return st


def voice_levels(mix_v):
    lv = np.zeros(N)
    hop = SR // FPS
    for i in range(N):
        seg = mix_v[i * hop:(i + 1) * hop]
        lv[i] = np.sqrt(np.mean(seg ** 2)) if len(seg) else 0
    lv = lv / (np.percentile(lv[lv > 0.01], 90) + 1e-9) if np.any(lv > 0.01) else lv
    return lv


# ---------------------------------------------------------------- scene assets (built once, shared by forked workers)
A = {}


def build_assets(photo=None):
    A["bg"] = make_bg()
    A["bokeh"] = make_bokeh()
    A["floaters"] = make_floaters()
    A["rays"], A["rays_glow"] = make_rays()
    A["vignette"] = make_vignette()
    A["sweep"] = make_sweep()
    A["logo"], A["logo_icon_w"] = make_logo(220)
    A["cards"] = [Card(c) for c in CARDS]
    A["photo"] = None
    if photo:
        A["photo"] = load_photo(photo)
    else:
        A["avatar"] = {(m, b): draw_avatar(m, b) for m in range(5) for b in (False, True)}
        A["arm"] = draw_arm()
    big = font("Poppins-800.ttf", 150)
    A["t_day"] = text_sprite("DAY 1", big, YELLOW, shadow=6)
    A["t_title"] = text_sprite("Introduce Yourself", font("Poppins-800.ttf", 84), WHITE, shadow=6)
    A["t_title_ar"] = text_sprite("كيف أعرّف عن نفسي؟", font("Cairo-800.ttf", 62), (191, 219, 254), rtl=True, shadow=4)
    A["t_tomorrow"] = text_sprite("TOMORROW  ·  DAY 2", font("Poppins-700.ttf", 54), YELLOW, shadow=4)
    A["t_next"] = text_sprite("Numbers 1 - 20", font("Poppins-800.ttf", 104), WHITE, shadow=6)
    A["t_next_ar"] = text_sprite("غدًا: الأرقام من 1 إلى 20", font("Cairo-800.ttf", 58), (191, 219, 254), rtl=True, shadow=4)
    pill_t = text_sprite("GRADE 6  ·  DAY 1", font("Poppins-800.ttf", 34), NAVY)
    pill = Image.new("RGBA", (pill_t.width + 40, pill_t.height + 12), (0, 0, 0, 0))
    ImageDraw.Draw(pill).rounded_rectangle([0, 0, pill.width - 1, pill.height - 1], radius=pill.height // 2, fill=YELLOW)
    pill.alpha_composite(pill_t, (20, 6))
    A["pill"] = pill
    A["confetti"] = [p for k, tc in enumerate(CONFETTI) for p in confetti_particles(tc, 10 + k)]
    rng = np.random.default_rng(9)
    A["grain"] = [rng.normal(0, 3.5, (H // 2, W // 2, 1)).astype(np.float32) for _ in range(6)]


def load_photo(path):
    from rembg import remove
    src = Image.open(path).convert("RGBA")
    cut = remove(src)
    bbox = cut.getchannel("A").point(lambda v: 255 if v > 30 else 0).getbbox()
    cut = cut.crop(bbox)
    s = 820 / cut.height
    cut = cut.resize((int(cut.width * s), 820), Image.LANCZOS)
    if cut.width > 760:
        s = 760 / cut.width
        cut = cut.resize((760, int(cut.height * s)), Image.LANCZOS)
    return sticker(cut, 12)


@lru_cache(maxsize=64)
def avatar_sprite(mouth, blink, arm_angle):
    base = A["avatar"][(mouth, blink)]
    im = Image.new("RGBA", (base.width + 260, base.height + 140), (0, 0, 0, 0))
    if arm_angle is not None:
        arm = A["arm"]
        R = arm.height  # square canvas centred on the elbow/shoulder pivot (bottom-centre of the arm)
        sq = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
        sq.alpha_composite(arm, (R - 95, R - 290))
        sq = sq.rotate(arm_angle, Image.BICUBIC)
        paste(im, sq, 130 + 455 - R, 140 + 600 - R)
    im.alpha_composite(base, (130, 140))
    return sticker(im, 11)


# ---------------------------------------------------------------- frame renderer
def render_frame(i):
    t = i / FPS
    cv = A["bg"].copy()

    # parallax bokeh + floating letters
    paste(cv, A["bokeh"], 0, -((t * 25) % 600))
    for f in A["floaters"]:
        y = (f["y"] - f["v"] * t) % (H + 300) - 150
        x = f["x"] + f["sway"] * math.sin(t * 0.9 + f["ph"])
        paste_c(cv, f["spr"], x, y, rot=f["rot"] + f["vr"] * t)

    # light sweeps
    for ts in (0.9, 13.6):
        p = prog(t, ts, ts + 0.9)
        if 0 < p < 1:
            paste(cv, A["sweep"], lerp(-900, W + 300, ease_in_out(p)), -400)

    # presenter spotlight
    ch_in = ease_out_back(prog(t, 0.35, 0.9), 1.3)
    sx, sy = W / 2, 1600
    paste_c(cv, A["rays_glow"], sx, sy, scale=0.9, alpha=ch_in)
    paste_c(cv, A["rays"], sx, sy, rot=t * 12, alpha=ch_in * 0.9)

    # presenter
    lvl = LEVELS[i] if i < len(LEVELS) else 0
    talking = lvl > 0.15
    bob = 6 * math.sin(t * math.pi * 1.1)
    if A["photo"] is not None:
        spr = A["photo"]
        s = 1 + 0.025 * clamp(lvl) + 0.008 * math.sin(t * 2.2)
        rot = 1.6 * math.sin(t * 2.8) * clamp(lvl * 2)
        cy = H - spr.height * s / 2 + 60 + bob + (1 - ch_in) * 900
        paste_c(cv, spr, sx, cy, scale=s, rot=rot)
    else:
        mouth = 0 if lvl < 0.15 else min(4, 1 + int(lvl * 3))
        blink = (t % 3.1) < 0.12 or abs(t - 7.05) < 0.06
        arm = None
        for w0, w1 in WAVES:
            if w0 <= t <= w1:
                arm = round(-20 + 13 * math.sin((t - w0) * 11) * min(1, (t - w0) * 4)) // 2 * 2
        spr = avatar_sprite(mouth, blink, arm)
        s = 1.08 * (1 + 0.012 * math.sin(t * 2.4))
        rot = (2.2 * math.sin(t * 3.1) if talking else 0.8 * math.sin(t * 1.3))
        cy = H - spr.height * s / 2 + 150 + bob + (1 - ch_in) * 1000
        paste_c(cv, spr, sx - 20, cy, scale=s, rot=rot)

    # intro title
    if t < INTRO_END + 0.4:
        out = ease_in_back(prog(t, INTRO_END - 0.45, INTRO_END - 0.1))
        for k, (key, y) in enumerate((("t_day", 830), ("t_title", 975), ("t_title_ar", 1075))):
            p = ease_out_back(prog(t, 0.85 + k * 0.12, 1.25 + k * 0.12))
            paste_c(cv, A[key], W / 2, y + (1 - p) * 80 - out * 120, scale=lerp(0.6, 1, p),
                    alpha=clamp(p * 2) * (1 - out))

    # cards
    for c in A["cards"]:
        tr = c.transform(t)
        if tr is None:
            continue
        a, s, rot, dy = tr
        spr = c.sprite(t)
        if dy > 40:  # motion trail on entrance
            paste_c(cv, spr, W / 2, 330 + spr.height / 2 - 60 + dy * 1.25, s, rot, a * 0.25)
        paste_c(cv, spr, W / 2, 330 + spr.height / 2 - 60 + dy, s, rot, a)

    # end card
    if t >= END_START:
        for k, (key, y) in enumerate((("t_tomorrow", 870), ("t_next", 985), ("t_next_ar", 1100))):
            p = ease_out_back(prog(t, END_START + 0.25 + k * 0.12, END_START + 0.65 + k * 0.12))
            paste_c(cv, A[key], W / 2, y + (1 - p) * 90, scale=lerp(0.5, 1, p), alpha=clamp(p * 2))

    draw_confetti(cv, t, A["confetti"])

    # logo: intro reveal -> corner -> end card
    logo, iw = A["logo"], A["logo_icon_w"]
    lp_in = prog(t, 0.15, 0.62)
    to_corner = ease_in_out(prog(t, 1.95, 2.5))
    to_end = ease_in_out(prog(t, END_START, END_START + 0.5))
    corner = (36 + logo.width * 0.42 / 2, 92)
    centre = (W / 2, 560)
    endpos = (W / 2, 600)
    lx = lerp(lerp(centre[0], corner[0], to_corner), endpos[0], to_end)
    ly = lerp(lerp(centre[1], corner[1], to_corner), endpos[1], to_end)
    ls = lerp(lerp(1.0, 0.42, to_corner), 0.95, to_end)
    ls *= 1 + 0.06 * max(0, 1 - abs(t - 0.62) / 0.15) * (t > 0.5)
    # icon pops, word wipes in
    l2 = logo.copy()
    wipe = ease_out_cubic(prog(t, 0.5, 1.0))
    if wipe < 1:
        mask = Image.new("L", logo.size, 0)
        ImageDraw.Draw(mask).rectangle([0, 0, iw + (logo.width - iw) * wipe, logo.height], fill=255)
        a = Image.fromarray((np.array(logo.getchannel("A"), dtype=np.uint16) * np.array(mask) // 255).astype(np.uint8))
        l2.putalpha(a)
        icon_s = ease_out_back(lp_in, 2.2)
        icon = logo.crop((0, 0, iw, logo.height))
        l2.paste((0, 0, 0, 0), (0, 0, iw, logo.height))
        paste_c(cv, icon, lx - logo.width * ls / 2 + iw * ls / 2, ly, ls * max(icon_s, 0.01),
                rot=lerp(-35, 0, ease_out_cubic(lp_in)), alpha=clamp(lp_in * 3))
    # shine sweep across the logo
    sp = prog(t, 1.15, 1.6)
    if 0 < sp < 1:
        sh = Image.new("RGBA", logo.size, (0, 0, 0, 0))
        sx0 = lerp(-120, logo.width + 120, sp)
        ImageDraw.Draw(sh).polygon([(sx0, 0), (sx0 + 60, 0), (sx0 - 20, logo.height), (sx0 - 80, logo.height)],
                                   fill=(255, 255, 255, 170))
        sh = sh.filter(ImageFilter.GaussianBlur(6))
        sh.putalpha(Image.fromarray((np.array(sh.getchannel("A"), dtype=np.uint16)
                                     * np.array(logo.getchannel("A")) // 255).astype(np.uint8)))
        l2.alpha_composite(sh)
    paste_c(cv, l2, lx, ly, ls)

    # top-right pill + progress bar
    pp = ease_out_back(prog(t, 2.35, 2.75)) * (1 - prog(t, END_START, END_START + 0.3))
    paste_c(cv, A["pill"], W - 36 - A["pill"].width / 2, 92, scale=max(pp, 0.01), alpha=clamp(pp * 2))
    d = ImageDraw.Draw(cv)
    d.rectangle([M, M, M + W, M + 10], fill=(255, 255, 255, 40))
    d.rectangle([M, M, M + W * t / DUR, M + 10], fill=YELLOW + (255,))

    # camera: shake + zoom punch on impacts
    dx = dy = 0.0
    zoom = 1.0
    for ti in IMPACTS:
        k = t - ti
        if 0 <= k < 0.35:
            amp = (1 - k / 0.35) ** 2
            dx += 14 * amp * math.sin(k * 90)
            dy += 10 * amp * math.cos(k * 77)
            zoom += 0.025 * amp
    fr = cv.crop((M + dx, M + dy, M + dx + W, M + dy + H)).convert("RGB")
    if zoom > 1.001:
        zw, zh = W / zoom, H / zoom
        fr = fr.crop(((W - zw) / 2, (H - zh) / 2, (W + zw) / 2, (H + zh) / 2)).resize((W, H), Image.BICUBIC)
    arr = np.asarray(fr, dtype=np.float32) * A["vignette"]
    g = A["grain"][i % len(A["grain"])]
    arr += np.repeat(np.repeat(g, 2, 0), 2, 1)
    fl = max(0.0, 1 - abs(t - 0.58) / 0.12) * 0.55  # white flash on the logo hit
    if fl > 0:
        arr = arr * (1 - fl) + 255 * fl
    return np.clip(arr, 0, 255).astype(np.uint8).tobytes()


LEVELS = np.zeros(N)


def main():
    global LEVELS
    ap = argparse.ArgumentParser()
    ap.add_argument("--photo", help="photo of the presenter; background is removed automatically")
    ap.add_argument("--out", default=os.path.join(OUT, "LinguRise_Day01_Introduce_Yourself.mp4"))
    ap.add_argument("--frames", help="render only these frames as PNG previews, e.g. 30,120,300")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    build_assets(args.photo)
    mix_m, mix_fx, mix_v = make_audio(VO)
    LEVELS = voice_levels(mix_v)
    word_times = [w["t"] for c in A["cards"] for w in c.words]
    mark_times = [td for c in A["cards"] for li, td in c.line_done.items()
                  if any(w["hl"] == 1 and w["li"] == li for w in c.words)]
    audio = finish_audio(mix_m, mix_fx, mix_v, word_times, mark_times)
    wav = os.path.join(BUILD, "mix.wav")
    sf.write(wav, audio, SR)

    if args.frames:
        for fi in map(int, args.frames.split(",")):
            Image.frombytes("RGB", (W, H), render_frame(fi)).save(os.path.join(OUT, f"preview_{fi:03d}.png"))
        return

    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-i", wav, "-c:v", "libx264", "-preset", "slow", "-crf", "20",
           "-pix_fmt", "yuv420p", "-profile:v", "high", "-movflags", "+faststart",
           "-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
           "-t", str(DUR), args.out]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with Pool(os.cpu_count()) as pool:
        for k, buf in enumerate(pool.imap(render_frame, range(N), chunksize=4)):
            ff.stdin.write(buf)
            if k % 30 == 0:
                print(f"frame {k}/{N}", file=sys.stderr)
    ff.stdin.close()
    ff.wait()
    print(args.out)


if __name__ == "__main__":
    main()
