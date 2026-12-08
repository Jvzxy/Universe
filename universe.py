"""universe.py - a bright, spinning universe drawn in ASCII.

A big spiral galaxy turns in the middle of the screen, surrounded by smaller galaxies spinning at
their own speeds, glowing gas clouds, shooting stars and the odd supernova.

Unlike the other scenes this one has no z-buffer. Every star is a tiny light, and the lights ADD UP
inside each character cell (HDR style): crowded places such as the core blaze white-hot, thin places
glow softly. Dust lanes absorb the light behind them, and that is where the little bit of dark comes
from. Everything is a pure function of t and repeats every `loop` seconds.
"""
import math

import numpy as np

from canvas import Canvas
from geometry import TAU, rot_y, rot_z

GLYPHS = ".,:;-~=+*#%@"                                    # faint -> blazing
WARM, COOL = np.array([1.00, 0.80, 0.48]), np.array([0.62, 0.78, 1.00])
STAR_GAIN = 0.33                                           # overall brightness of the stars


def smoothstep(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], np.float32)


# ------------------------------------------------------------------- a galaxy
def arm_angle(r, k, arms, pitch, r0=0.14):
    """Angle of arm number k at radius r (logarithmic spiral)."""
    return np.log(np.maximum(r, r0) / r0) / pitch + TAU * k / max(arms, 1)


def make_galaxy(rng, n=90000, arms=4, pitch=0.26, tint=(1, 1, 1), n_bulge=14000, bulge=0.062,
                n_halo=5000, n_dust=12000, n_hii=60, n_glob=20, n_bright=4500, elliptical=False, dust_weight=0.55):
    """Points (and dust) of one galaxy in its own frame: disc in the xy plane, radius 1."""
    tint = np.asarray(tint, np.float32)
    P, W, C, CYC, PH = [], [], [], [], []

    def add(p, w, c, cyc=None, ph=None):
        m = len(p)
        P.append(np.asarray(p, np.float32))
        W.append(np.broadcast_to(np.asarray(w, np.float32), (m,)).copy())
        C.append(np.broadcast_to(np.asarray(c, np.float32), (m, 3)).copy())
        CYC.append(np.zeros(m, np.float32) if cyc is None else cyc)
        PH.append(np.zeros(m, np.float32) if ph is None else ph)

    arm_w = np.array([1.0, 0.30, 1.0, 0.30])
    # -- the disc
    if not elliptical:
        u = rng.random(n)
        r = np.clip(-np.log(1 - u * (1 - np.exp(-1.9))) / 1.9, 0.04, 1.0)
        arm = rng.integers(0, arms, n)
        in_arm = rng.random(n) < 0.88 * arm_w[arm % 4]
        th = np.where(in_arm, arm_angle(r, arm, arms, pitch) + rng.normal(0, 1, n) * (0.045 + 0.085 * r),
                      rng.uniform(0, TAU, n))
        z = rng.normal(0, 1, n) * 0.025 * (0.3 + r)
        s = smoothstep(r, 0.05, 0.85)[:, None]
        col = (WARM * (1 - s) + COOL * s) * np.where(in_arm[:, None], 1.0, 0.8)
        col = np.where(in_arm[:, None], 0.5 * col + 0.5 * np.array([0.70, 0.85, 1.0]), col) * tint
        add(np.stack([r * np.cos(th), r * np.sin(th), z], -1),
            (np.where(in_arm, 0.30 * (0.8 + 0.7 * r), 0.016) + 0.10 * np.exp(-(r / 0.24) ** 2)) * (0.7 + 0.6 * rng.random(n)), col)
    # -- the bulge (a big glowing ball in the middle; for an elliptical it IS the galaxy)
    sig = np.array([bulge, bulge, bulge * 0.7]) if not elliptical else np.array([0.30, 0.30, 0.20])
    add(rng.normal(0, 1, (n_bulge, 3)) * sig, 0.10 if not elliptical else 0.10,
        np.array([1.0, 0.82, 0.5]) * tint)
    # -- a faint halo
    add(rng.normal(0, 0.45, (n_halo, 3)), 0.025, np.array([1.0, 0.85, 0.6]) * tint)
    dust_pos, dust_w = np.zeros((0, 3), np.float32), np.zeros(0, np.float32)
    if not elliptical:
        # -- glowing gas clouds (pink, orange, cyan) strung along the arms
        for _ in range(n_hii):
            rj = rng.uniform(0.3, 0.95)
            thj = arm_angle(rj, int(rng.integers(0, arms)), arms, pitch) + rng.normal(0, 0.07)
            m = int(rng.integers(70, 150))
            ctr = np.array([rj * math.cos(thj), rj * math.sin(thj), 0.0])
            pts = ctr + rng.normal(0, 1, (m, 3)) * np.array([1, 1, 0.3]) * (0.02 + 0.02 * rng.random())
            col = [(1.0, 0.32, 0.68), (1.0, 0.45, 0.30), (0.35, 0.90, 1.0)][rng.choice(3, p=[0.6, 0.2, 0.2])]
            add(pts, 0.55, np.array(col) * (0.5 + 0.5 * tint))
        # -- twinkling bright stars
        r = np.clip(-np.log(1 - rng.random(n_bright) * (1 - np.exp(-1.9))) / 1.9, 0.08, 1.0)
        th = arm_angle(r, rng.integers(0, arms, n_bright), arms, pitch) + rng.normal(0, 1, n_bright) * (0.05 + 0.08 * r)
        add(np.stack([r * np.cos(th), r * np.sin(th), rng.normal(0, 0.02, n_bright)], -1), 0.55,
            np.array([0.80, 0.90, 1.0]) * tint, rng.integers(3, 11, n_bright).astype(np.float32),
            rng.uniform(0, TAU, n_bright).astype(np.float32))
        # -- dust on the inner edge of the arms
        r = 0.30 + 0.65 * np.sqrt(rng.random(n_dust))
        th = arm_angle(r, rng.integers(0, arms, n_dust), arms, pitch) - 0.075 * np.sign(pitch) + rng.normal(0, 0.025, n_dust)
        dust_pos = np.stack([r * np.cos(th), r * np.sin(th), rng.normal(0, 0.008, n_dust)], -1).astype(np.float32)
        dust_w = np.full(n_dust, dust_weight, np.float32)
    # -- globular clusters
    for _ in range(n_glob):
        ctr = rng.normal(0, 0.45, 3) * np.array([1, 1, 0.6])
        add(ctr + rng.normal(0, 0.012, (90, 3)), 0.5, np.array([1.0, 0.92, 0.68]) * tint)
    return dict(pos=np.concatenate(P), w=np.concatenate(W), col=np.concatenate(C), cyc=np.concatenate(CYC),
                ph=np.concatenate(PH), dpos=dust_pos, dw=dust_w)


class Galaxy:
    """A galaxy placed in the scene: its own tilt, roll, size and spin speed."""

    def __init__(self, data, center, size, tilt, roll, k, wobble=0.0, wph=0.0, bright=1.0):
        self.d, self.size, self.tilt, self.roll = data, size, tilt, roll
        self.k, self.wobble, self.wph, self.bright = k, wobble, wph, bright
        self.center = np.asarray(center, np.float32)

    def project(self, t, loop, Ry):
        """World -> view points of the stars and the dust at time t."""
        phi = TAU * self.k * t / loop
        c, s = math.cos(phi), math.sin(phi)
        tilt = self.tilt + self.wobble * math.sin(TAU * t / loop + self.wph)
        A = (Ry @ rot_z(self.roll) @ rot_x(tilt)) * self.size
        out = []
        for pts in (self.d["pos"], self.d["dpos"]):
            loc = np.stack([pts[:, 0] * c - pts[:, 1] * s, pts[:, 0] * s + pts[:, 1] * c, pts[:, 2]], -1)
            out.append(loc @ A.T + Ry @ self.center)
        return out

    def weights(self, t, loop):
        w = self.d["w"] * self.bright
        tw = self.d["cyc"] > 0
        if tw.any():
            w = w.copy()
            w[tw] *= 0.55 + 0.45 * np.sin(TAU * self.d["cyc"][tw] * t / loop + self.d["ph"][tw])
        return w


# ---------------------------------------------------------------- the show
FAR = [  # centre (x, y, depth), size, tilt, roll, spin (revs per loop; the sign follows the spiral), kind
    dict(c=(-1.04, 0.60, -2.4), size=0.30, tilt=1.05, roll=0.6, k=2, arms=2, pitch=0.30, tint=(1.0, 0.72, 0.92)),
    dict(c=(1.10, 0.56, -2.6), size=0.27, tilt=0.80, roll=-0.4, k=3, arms=3, pitch=-0.28, tint=(0.72, 0.95, 1.0)),
    dict(c=(-1.08, -0.56, -2.3), size=0.25, tilt=1.25, roll=-0.9, k=1, arms=2, pitch=0.34, tint=(1.0, 0.92, 0.62)),
    dict(c=(1.14, -0.60, -2.5), size=0.30, tilt=0.9, roll=0.3, k=2, arms=0, pitch=0.3, tint=(1.0, 0.65, 0.5), ell=True),
    dict(c=(0.34, 0.76, -3.3), size=0.19, tilt=0.6, roll=1.1, k=2, arms=2, pitch=-0.3, tint=(0.85, 0.75, 1.0)),
    dict(c=(-0.38, -0.80, -3.0), size=0.20, tilt=1.0, roll=-0.2, k=3, arms=3, pitch=0.27, tint=(0.8, 1.0, 0.85)),
]
# supernovae: (when, spiral arm, radius)
SUPERNOVAE = [(0.28, 1, 0.62), (0.71, 3, 0.80)]
SN_LIFE = 2.6                                                # seconds
# meteors: (when, start row, start col, drow per dcol), fractions of the grid
METEORS = [(0.10, 0.06, 0.02, 0.22), (0.37, 0.14, 0.55, 0.30), (0.55, 0.02, 0.30, 0.18),
           (0.80, 0.20, 0.08, 0.26), (0.92, 0.05, 0.62, 0.20)]
METEOR_LIFE = 0.9


class UniverseRenderer(Canvas):
    def __init__(self, width, height, font_size=None, font_path=None, seed=7,
                 caption="@yourname.ascii", loop=24.0, shift=0.0, hud=True, tilt=0.0, **_):
        self._setup_canvas(width, height, font_size, font_path, loop, caption, hud, tilt)
        rng = np.random.default_rng(seed)
        self.cam = 8.0
        self.scale_c = 0.47 * self.cols / 0.95                    # the big galaxy spans ~94% of the width
        self.scale_r = self.scale_c * self.cw / self.ch
        self.cx, self.cy = self.cols * (0.5 + shift), self.rows * 0.5
        self.ramp_g = np.array([self.cmap[c] for c in GLYPHS])
        self.dither = np.random.default_rng(seed + 2).random((self.rows, self.cols, 3)).astype(np.float32)
        self.N = self.rows * self.cols

        scale = max(0.4, min(1.6, (self.rows * self.cols) / (213 * 60)))      # keep density on any screen
        big = make_galaxy(rng, n=int(150000 * scale), arms=4, pitch=0.34, n_bulge=int(24000 * scale),
                          n_halo=int(9000 * scale), n_dust=int(21000 * scale), n_bright=int(7000 * scale), dust_weight=0.37)
        self.main = Galaxy(big, (0, 0, 0), 0.90, tilt=0.98, roll=-0.38, k=-1, wobble=0.10, bright=0.667)
        self.far = []
        for g in FAR:
            ell = g.get("ell", False)
            data = make_galaxy(rng, n=int(7000 * scale), arms=max(g["arms"], 1), pitch=g["pitch"], tint=g["tint"],
                               n_bulge=int(2200 * scale), bulge=0.13, n_halo=int(500 * scale), n_dust=int(1100 * scale),
                               n_hii=8, n_glob=0, n_bright=int(400 * scale), elliptical=ell)
            sign = 1 if g["pitch"] < 0 else -1                      # arms trail behind the spin
            self.far.append(Galaxy(data, g["c"], g["size"] * 1.35, g["tilt"], g["roll"], sign * g["k"],
                                   bright=1.6, wph=rng.uniform(0, TAU)))
        # supernova: a fixed spot on an arm of the big galaxy + the sparks of its blast
        self.sn_dirs = rng.normal(0, 1, (170, 3)).astype(np.float32)
        self.sn_dirs /= np.linalg.norm(self.sn_dirs, axis=1, keepdims=True)
        # background stars
        n = int(self.N * 0.045)
        self.bs_r, self.bs_c = rng.integers(0, self.rows, n), rng.integers(0, self.cols, n)
        self.bs_m, self.bs_ph = rng.integers(2, 9, n), rng.uniform(0, TAU, n)
        self.bs_kind = rng.choice(3, n, p=[0.55, 0.3, 0.15])
        self.bs_col = np.array([(190, 205, 255), (255, 240, 200), (255, 190, 215)])[rng.integers(0, 3, n)]
        sp = []
        while len(sp) < 16:                                         # big sparkles, away from the text corners
            r, c = int(rng.integers(2, self.rows - 2)), int(rng.integers(4, self.cols - 4))
            if not (r < 10 and (c < 62 or c > self.cols - 24)):
                sp.append((r, c, int(rng.integers(2, 6)), rng.uniform(0, TAU)))
        self.sparkles = sp
        # nebula field (coordinates used by the gas clouds in the background)
        cc_, rr_ = np.meshgrid(np.arange(self.cols), np.arange(self.rows))
        self.nx, self.ny = cc_ / self.cols * 6.4, rr_ / self.rows * 3.6

    # ---------------------------------------------------------------- pieces
    def _splat(self, view, w, col, acc):
        f = self.cam / (self.cam - view[:, 2])
        c = np.round(self.cx + view[:, 0] * f * self.scale_c).astype(np.int64)
        r = np.round(self.cy - view[:, 1] * f * self.scale_r).astype(np.int64)
        ok = (r >= 0) & (r < self.rows) & (c >= 0) & (c < self.cols)
        idx, ww = r[ok] * self.cols + c[ok], w[ok] * f[ok] ** 2 * STAR_GAIN
        acc[0] += np.bincount(idx, weights=ww, minlength=self.N)
        if col is not None:
            for k in range(3):
                acc[1 + k] += np.bincount(idx, weights=ww * col[ok, k], minlength=self.N)

    def _nebula(self, t):
        """Slow swirling clouds of coloured gas: (intensity, colour) for every cell."""
        ph = TAU * t / self.loop
        u = self.nx + 0.7 * np.sin(1.7 * self.ny + ph)
        v = self.ny + 0.7 * np.sin(1.3 * self.nx - ph + 1.0)
        f = 0.5 + 0.5 * np.sin(1.9 * u + 1.1 * v) * np.sin(1.3 * v - 0.8 * u + 0.5)
        g = 0.5 + 0.5 * np.sin(2.7 * u - 1.9 * v + 2 * ph + 1.0)
        inten = 0.008 + 0.17 * smoothstep(f, 0.48, 0.98) ** 1.6
        a, b, c = np.array([0.62, 0.22, 0.95]), np.array([0.20, 0.32, 1.0]), np.array([0.10, 0.80, 0.90])
        col = (a * (1 - g)[..., None] + b * g[..., None]) * (1 - smoothstep(f, 0.8, 1.0)[..., None]) \
            + c * smoothstep(f, 0.8, 1.0)[..., None]
        return inten, col

    def _supernovae(self, t, Ry, acc):
        """Returns [(world->cell row, col, brightness)] for the flares that are alive."""
        flares = []
        for when, arm, rad in SUPERNOVAE:
            age = ((t / self.loop - when) % 1.0) * self.loop
            if age > SN_LIFE:
                continue
            th = arm_angle(np.float32(rad), arm, 4, 0.34)
            phi = TAU * self.main.k * t / self.loop
            x, y = rad * math.cos(th), rad * math.sin(th)
            loc = np.array([x * math.cos(phi) - y * math.sin(phi), x * math.sin(phi) + y * math.cos(phi), 0.0], np.float32)
            tilt = self.main.tilt + self.main.wobble * math.sin(TAU * t / self.loop + self.main.wph)
            A = (Ry @ rot_z(self.main.roll) @ rot_x(tilt)) * self.main.size
            ctr = A @ loc
            rho = 0.20 * (1 - math.exp(-age * 1.5)) + 0.008
            decay = math.exp(-age / 0.95)
            pts = ctr + self.sn_dirs * rho * self.main.size
            cols = np.where(np.arange(len(pts))[:, None] % 2 == 0, [1.0, 0.95, 0.85], [0.55, 0.8, 1.0])
            self._splat(np.vstack([pts, ctr[None, :]]), np.concatenate([np.full(len(pts), 1.8 * decay), [160.0 * decay]]),
                        np.vstack([cols, [[1.0, 1.0, 1.0]]]), acc)
            r, c = self._project(ctr[None, :])
            flares.append((int(r[0]), int(c[0]), decay))
        return flares

    def _spike(self, ci, put, r0, c0, f, color):
        put([r0], [c0], "*", color)
        L = 3 + int(round(11 * f))
        for k in range(1, L + 1):
            b = f * (1 - (k - 1) / (L + 1))
            for (rr, cc_, g) in ((r0 - k, c0, "|"), (r0 + k, c0, "|"), (r0, c0 - 2 * k, "-"), (r0, c0 + 2 * k, "-")):
                if 0 <= rr < self.rows and 0 <= cc_ < self.cols:
                    put([rr], [cc_], g, color * b)

    def _meteors(self, t, put):
        u = (t / self.loop)
        for when, r0, c0, slope in METEORS:
            age = ((u - when) % 1.0) * self.loop
            if age > METEOR_LIFE:
                continue
            head_c = c0 * self.cols + age / METEOR_LIFE * self.cols * 0.55
            head_r = r0 * self.rows + (head_c - c0 * self.cols) * slope
            glyph = "-" if slope < 0.22 else "\\"
            fade = min(1.0, 2.5 * (1 - age / METEOR_LIFE))
            for j in range(28):
                col = np.array([255, 250, 235], np.float32) * (1 - j / 28) ** 0.9 * fade
                rr, c_ = int(round(head_r - j * slope)), int(round(head_c - j))
                put([rr], [c_], glyph if j else "*", col)
                if j < 8:
                    put([rr + 1], [c_], glyph, col * 0.55)

    def _hud_u(self, ci, cc, t):
        dim = (135, 150, 190)
        left, r0 = 4, 3
        self._text(ci, cc, r0, left, self.caption, (190, 205, 240))
        self._text(ci, cc, r0 + 2, left, f"galaxies {1 + len(self.far)}", dim)
        self._text(ci, cc, r0 + 3, left, "stars ~100,000,000,000", dim)
        self._text(ci, cc, r0 + 4, left, f"spin 1 rev / {self.loop:g}s", dim)
        self._text(ci, cc, r0 + 5, left, "dark matter 85% (not shown)", dim)
        timer = f"t {t % self.loop:05.2f}s"
        c = self.cols - len(timer) - 4
        self._text(ci, cc, 3, c, timer, (190, 205, 240))
        self._text(ci, cc, 3, c - 2, "*", (255, 90, 90) if int(t * 2) % 2 == 0 else (140, 60, 60))

    # ----------------------------------------------------------------- frame
    def cells(self, t):
        rows, cols, N = self.rows, self.cols, self.N
        ci = np.zeros((rows, cols), np.int32)
        cc = np.zeros((rows, cols, 3), np.float32)
        put = self._put_factory(ci, cc)
        Ry = rot_y(0.07 * math.sin(TAU * t / self.loop))             # a little camera sway -> parallax

        acc = [np.zeros(N) for _ in range(4)]                        # light, and its R G B
        dust = np.zeros(N)
        inten, ncol = self._nebula(t)                                # background gas
        acc[0] += inten.ravel()
        for k in range(3):
            acc[1 + k] += (inten * ncol[..., k]).ravel()
        for gal in [self.main] + self.far:
            stars, dpts = gal.project(t, self.loop, Ry)
            self._splat(stars, gal.weights(t, self.loop), gal.d["col"], acc)
            if len(dpts):
                f = self.cam / (self.cam - dpts[:, 2])
                c = np.round(self.cx + dpts[:, 0] * f * self.scale_c).astype(np.int64)
                r = np.round(self.cy - dpts[:, 1] * f * self.scale_r).astype(np.int64)
                ok = (r >= 0) & (r < rows) & (c >= 0) & (c < cols)
                dust += np.bincount(r[ok] * cols + c[ok], weights=gal.d["dw"][ok], minlength=N)
        flares = self._supernovae(t, Ry, acc)

        # -- tone map: light adds up, dust takes some away, hot spots go white
        I = acc[0] * np.exp(-0.55 * dust)
        rgb = np.stack([acc[1], acc[2], acc[3]], -1) / np.maximum(acc[0], 1e-6)[:, None]
        lum = (1 - np.exp(-1.55 * I)).reshape(rows, cols)
        rgb = rgb.reshape(rows, cols, 3)
        rgb = rgb + np.clip((lum[..., None] - 0.72) * 2.2, 0, 1) * (1 - rgb) * 0.75           # white-hot
        shade = np.clip(lum + (self.dither[..., 0] - 0.5) * 0.10, 0, 0.999)
        idx = (shade * len(GLYPHS)).astype(int)
        lit = lum > 0.012
        ci[lit] = self.ramp_g[idx[lit]]
        cc[lit] = (np.clip(rgb * (0.42 + 0.95 * lum[..., None]), 0, 1) * 255)[lit]

        # -- background stars and sparkles (only where the sky is still dim)
        dim = lum < 0.40
        for kind, glyph in enumerate(".+*"):
            m = self.bs_kind == kind
            tw = 0.35 + 0.65 * (0.5 + 0.5 * np.sin(TAU * self.bs_m[m] * t / self.loop + self.bs_ph[m]))
            r_, c_ = self.bs_r[m], self.bs_c[m]
            ok = dim[r_, c_]
            put(r_[ok], c_[ok], glyph, (self.bs_col[m] * tw[:, None])[ok])
        for r, c, m, ph in self.sparkles:
            if not dim[r, c]:
                continue
            b = 0.5 + 0.5 * math.sin(TAU * m * t / self.loop + ph)
            L = 1 + int(round(3 * b))
            col = np.array([225, 235, 255], np.float32)
            put([r], [c], "+", col * (0.5 + 0.5 * b))
            for k in range(1, L + 1):
                f = (1 - (k - 1) / (L + 1)) * (0.3 + 0.7 * b)
                put([r - k, r + k], [c, c], "|", col * f)
                put([r, r], [c - 2 * k, c + 2 * k], "-", col * f)
        for r, c, f in flares:
            if f > 0.15:
                self._spike(ci, put, r, c, min(1.0, f), np.array([255, 245, 225], np.float32))
        self._meteors(t, put)
        if self.hud_on:
            self._hud_u(ci, cc, t)
        return ci, cc
