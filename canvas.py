"""canvas.py - the character grid every scene draws on.

A scene subclasses `Canvas`, implements `cells(t)` -> (glyph index grid, colour grid) and sets
`self.dither`, `self.cam`, `self.scale_r/scale_c` and `self.cx/cy` (see the scenes for examples).
`render_image(t)` then stamps glyph bitmaps into pixels and adds a soft bloom.

Pipeline for one frame at time t:
  1. the scene projects its 3D points onto a grid of character cells (z-buffer: nearest wins)
  2. each surviving point is shaded and turned into a glyph (RAMP, sparse -> dense) + a colour
  3. 2D extras (stars, rain, text, ...) are written into the same grid
  4. glyph bitmaps are stamped into pixels and a blurred copy is added as bloom

Everything is a pure function of t and repeats every `loop` seconds, so GIF / MP4 exports loop
seamlessly.
"""
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from geometry import TAU

# sparse -> dense (the classic ASCII-art brightness ramp)
RAMP = ".'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"
BG = np.array([4, 6, 12], np.int16)

HERE = os.path.dirname(os.path.abspath(__file__))
FONT_CANDIDATES = [
    os.path.join(HERE, "fonts", "DejaVuSansMono-Bold.ttf"),   # bundled: same look everywhere
    "C:/Windows/Fonts/consolab.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
]


def load_font(path, size):
    for p in ([path] if path else []) + FONT_CANDIDATES:
        if p and os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                pass
    return ImageFont.load_default()


def blur(a, sigma):
    """Separable gaussian blur of an (rows, cols, 3) float array."""
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    for axis in (0, 1):
        pad = [(0, 0)] * a.ndim
        pad[axis] = (r, r)
        p = np.pad(a, pad)
        out = np.zeros_like(a)
        for i, w in enumerate(k):
            sl = [slice(None)] * a.ndim
            sl[axis] = slice(i, i + a.shape[axis])
            out += w * p[tuple(sl)]
        a = out
    return a


class Sky:
    """Twinkling stars + falling snow, all analytic in t (so they loop)."""

    def __init__(self, rows, cols, loop, rng):
        self.rows, self.cols, self.loop = rows, cols, loop
        n = int(rows * cols * 0.012)
        self.s_r = rng.integers(0, rows, n)
        self.s_c = rng.integers(0, cols, n)
        self.s_m = rng.integers(2, 8, n)
        self.s_ph = rng.uniform(0, TAU, n)
        self.s_kind = rng.choice(3, n, p=[0.6, 0.25, 0.15])        # '.', '+', '*'

        # a few big sparkles (cross-shaped), kept away from the middle of the screen
        sp = []
        while len(sp) < 7:
            r, c = rng.integers(2, rows - 2), rng.integers(4, cols - 4)
            in_hud = r < 10 and (c < 62 or c > cols - 24)                # keep the text corners clear
            if not in_hud and (abs(c - cols / 2) > cols * 0.24 or r < rows * 0.12):
                sp.append((r, c, int(rng.integers(2, 6)), rng.uniform(0, TAU)))
        self.sparkles = sp

        self.n_snow = int(rows * cols * 0.014)
        n = self.n_snow
        self.layer = rng.choice(3, n, p=[0.45, 0.35, 0.20])         # far / mid / near
        self.f_y0 = rng.uniform(0, rows, n)
        self.f_x0 = rng.uniform(0, cols, n)
        self.f_k = np.array([2, 3, 5])[self.layer]                  # screens fallen per loop
        self.f_j = rng.integers(2, 6, n)                            # sway cycles per loop
        self.f_amp = rng.uniform(1.0, 4.0, n)
        self.f_ph = rng.uniform(0, TAU, n)

    def stars(self, t, put):
        glyphs = ".+*"
        b = 0.25 + 0.75 * (0.5 + 0.5 * np.sin(TAU * self.s_m * t / self.loop + self.s_ph))
        for kind in range(3):
            m = self.s_kind == kind
            base = np.array([(120, 135, 175), (150, 165, 210), (215, 215, 235)][kind], np.float32)
            put(self.s_r[m], self.s_c[m], glyphs[kind], base * b[m, None])
        for r, c, m, ph in self.sparkles:                         # '-' '|' '/' '\' crosses
            b = 0.5 + 0.5 * np.sin(TAU * m * t / self.loop + ph)
            L = 1 + int(round(2 * b))
            col = np.array([200, 215, 255], np.float32)
            put([r], [c], "+", col * (0.4 + 0.6 * b))
            for k in range(1, L + 1):
                f = (1 - (k - 1) / (L + 1)) * (0.3 + 0.7 * b)
                put([r - k, r + k], [c, c], "|", col * f)
                put([r, r], [c - 2 * k, c + 2 * k], "-", col * f)

    def snow(self, t, layer, put):
        m = self.layer == layer
        y = (self.f_y0[m] + self.f_k[m] * self.rows * t / self.loop) % self.rows
        x = self.f_x0[m] + self.f_amp[m] * np.sin(TAU * self.f_j[m] * t / self.loop + self.f_ph[m])
        col = np.array([(105, 120, 160), (170, 185, 220), (235, 240, 255)][layer], np.float32)
        put(y.astype(int), np.round(x).astype(int) % self.cols, ".+*"[layer], col)


class Canvas:
    """Font + glyph atlas + character grid, projection helpers, text and pixel output."""

    def _setup_canvas(self, width, height, font_size, font_path, loop, caption, hud, tilt):
        """Font, glyph atlas and character grid (shared by every scene)."""
        self.W, self.H, self.loop, self.tilt = int(width), int(height), float(loop), tilt
        self.caption, self.hud_on = caption, hud

        # ---- font + glyph atlas
        fs = font_size or max(9, round(self.H / 72))
        font = load_font(font_path, fs)
        self.cw = max(4, int(round(font.getlength("M"))))
        asc, desc = font.getmetrics()
        self.ch = asc + desc
        self.cols, self.rows = self.W // self.cw, self.H // self.ch
        self.ox = (self.W - self.cols * self.cw) // 2
        self.oy = (self.H - self.rows * self.ch) // 2

        chars = [chr(i) for i in range(32, 127)]
        self.cmap = {c: i for i, c in enumerate(chars)}               # 0 = blank
        self.atlas = np.zeros((len(chars), self.ch, self.cw), np.float32)
        for i, c in enumerate(chars[1:], 1):
            img = Image.new("L", (self.cw, self.ch), 0)
            ImageDraw.Draw(img).text((0, 0), c, font=font, fill=255)
            self.atlas[i] = np.asarray(img) / 255.0
        self.ink = np.clip(self.atlas.mean(axis=(1, 2)) * 3.0, 0, 1)
        self.ramp = np.array([self.cmap[c] for c in RAMP])
        self.ramp_people = np.array([self.cmap[c] for c in ":;+=ox*#%&8B@"])   # solid, clean glyphs for people

    # ------------------------------------------------------------ helpers
    def _matrix(self, t):
        a, b = TAU * t / self.loop, self.tilt
        ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]], np.float32)
        rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]], np.float32)
        return rx @ ry

    def _project(self, p):
        f = self.cam / (self.cam - p[:, 2])
        col = np.round(self.cx + p[:, 0] * f * self.scale_c).astype(int)
        row = np.round(self.cy - p[:, 1] * f * self.scale_r).astype(int)
        return row, col

    def _put_factory(self, ci, cc):
        def put(rr, c_, glyph, color):
            rr, c_ = np.asarray(rr, int), np.asarray(c_, int)
            ok = (rr >= 0) & (rr < self.rows) & (c_ >= 0) & (c_ < self.cols)
            ci[rr[ok], c_[ok]] = self.cmap[glyph]
            col = np.asarray(color, np.float32)
            cc[rr[ok], c_[ok]] = col[ok] if col.ndim == 2 else col
        return put

    def _text(self, ci, cc, r, c, text, color):
        for k, ch in enumerate(text):
            if ch != " " and 0 <= r < self.rows and 0 <= c + k < self.cols:
                ci[r, c + k] = self.cmap.get(ch, self.cmap["?"])
                cc[r, c + k] = color

    # -------------------------------------------------------------- pixels
    def render_image(self, t):
        """Full frame as a PIL RGB image."""
        ci, cc = self.cells(t)
        rows, cols, ch, cw = self.rows, self.cols, self.ch, self.cw
        size = (cols * cw, rows * ch)

        # 1) soft bloom + background: blurred at cell resolution (+ a fixed dither so the
        #    8-bit steps don't show), then smoothly upscaled to full size
        src = cc * self.ink[ci][..., None]
        small = blur(src, 1.1) * 0.30 + blur(src, 5.0) * 0.80 + BG + self.dither
        glow = Image.fromarray(np.clip(small, 0, 255).astype(np.uint8)).resize(size, Image.BILINEAR)
        frame = np.array(glow)                                       # writable copy
        view = frame.reshape(rows, ch, cols, cw, 3)                  # same memory, cell-addressable

        # 2) stamp the glyphs, only into the cells that have one
        ys, xs = np.nonzero(ci)
        tiles = self.atlas[ci[ys, xs]][..., None] * np.clip(cc[ys, xs], 0, 255)[:, None, None, :]
        view[ys, :, xs] = np.minimum(view[ys, :, xs] + tiles, 255).astype(np.uint8)

        out = Image.fromarray(frame)
        if size != (self.W, self.H):
            canvas = Image.new("RGB", (self.W, self.H), tuple(int(v) for v in BG))
            canvas.paste(out, (self.ox, self.oy))
            out = canvas
        return out

    def render(self, t):
        """Same frame as an (H, W, 3) uint8 numpy array."""
        return np.asarray(self.render_image(t))
