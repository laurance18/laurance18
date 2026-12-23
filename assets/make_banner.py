"""Draws the README banner: potential flow past a Joukowski airfoil, as animated SVG.

Circle -> airfoil by z = s + 1/s, circulation set by the Kutta condition. Tracers are
integrated with RK4, so every dot moves at the speed of the solution.

    pip install numpy matplotlib fonttools brotli
    npm pack @fontsource/barlow-semi-condensed      (OFL font, unpacked next to this file)
    python make_banner.py path/to/package/files
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

FONTS = Path(sys.argv[1])
OUT = Path(__file__).parent

# ---- flow (freestream speed 1, along +x; the airfoil is pitched instead) ----
ALPHA = np.radians(9)
MU = -0.10 + 0.10j                      # circle centre: thickness and camber
R = abs(1 - MU)
BETA = np.arcsin(MU.imag / R)
GAMMA = 4 * np.pi * R * np.sin(ALPHA + BETA)   # Kutta condition, clockwise
ROT = np.exp(-1j * ALPHA)


def dw(s):
    d = s - MU
    return np.exp(-1j * ALPHA) - R**2 * np.exp(1j * ALPHA) / d**2 + 1j * GAMMA / (2 * np.pi * d)


def dz(s):
    return 1 - 1 / s**2


def to_plane(s):
    return (s + 1 / s) * ROT


def to_circle(p):
    z = p / ROT
    q = np.sqrt(z - 2 + 0j) * np.sqrt(z + 2 + 0j)
    a, b = (z + q) / 2, (z - q) / 2
    return np.where(abs(a - MU) >= abs(b - MU), a, b)


def rate(s):                            # ds/dt of a fluid particle
    return np.conj(dw(s) / dz(s)) / dz(s)


# ---- page mapping ----
W, H = 1000, 340                        # flow area; the tagline sits below it
FULL = 404
CX, CY, SCALE = 690, 176, 64            # px of the airfoil middle, px per unit length
RAKE = 412
px = lambda p: (CX + SCALE * p.real, CY - SCALE * p.imag)

# ---- tracers ----
LINES = 25
PERIOD = 0.60                           # flow time between two releases
SUB, STEPS = 4, 60                      # samples kept per release interval, RK4 steps per sample
SECONDS = 1.0                           # screen time for one release interval

y0 = np.linspace(8, H - 8, LINES)
s = to_circle((RAKE - CX) / SCALE + 1j * (CY - y0) / SCALE)
h = PERIOD / SUB / STEPS
track = [to_plane(s)]
for _ in range(26 * SUB):
    for _ in range(STEPS):
        k1 = rate(s); k2 = rate(s + h / 2 * k1); k3 = rate(s + h / 2 * k2); k4 = rate(s + h * k3)
        s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    track.append(to_plane(s))
track = np.array(track)                 # [sample, line]
X, Y = px(track)

lines, moving, still = [], [], []
f = lambda v: f"{v:.1f}".rstrip("0").rstrip(".").replace("-0.", "-.") or "0"
for j in range(LINES):
    n = np.searchsorted(X[:, j], W + 20) + 1
    lines.append("M" + "L".join(f"{f(a)} {f(b)}" for a, b in zip(X[:n, j], Y[:n, j])))
    # A dot moves from its release-k position to its release-(k+1) position and repeats,
    # which joins up seamlessly with the dot ahead of it.
    for k in range(0, n - 1, SUB):
        if k + SUB >= len(X) or X[k, j] > W + 5:
            break
        xs, ys = X[k:k + SUB + 1, j], Y[k:k + SUB + 1, j]
        vals = ";".join(f"{f(a - xs[0])},{f(b - ys[0])}" for a, b in zip(xs, ys))
        moving.append(f'<circle cx="{f(xs[0])}" cy="{f(ys[0])}" r="2.3"><animateMotion '
                      f'dur="{SECONDS}s" repeatCount="indefinite" calcMode="linear" values="{vals}"/></circle>')
        still.append(f"M{f(xs[0])} {f(ys[0])}h0")

# ---- airfoil and pressure bands ----
th = np.linspace(0, 2 * np.pi, 181)
ax_, ay_ = px(to_plane(MU + R * np.exp(1j * (th - BETA))))
foil = "M" + "L".join(f"{f(a)} {f(b)}" for a, b in zip(ax_[:-1], ay_[:-1])) + "Z"

gx, gy = np.meshgrid(np.linspace(RAKE - 10, W, 420), np.linspace(0, H, 260))
sg = to_circle((gx - CX) / SCALE + 1j * (CY - gy) / SCALE)
with np.errstate(all="ignore"):
    cp = 1 - abs(dw(sg) / dz(sg))**2
cp = np.nan_to_num(cp, nan=0, posinf=1, neginf=-4).clip(-4, 1)
low, high = [-4.1, -1.6, -1.1, -0.75, -0.5, -0.3], [0.18, 0.32, 0.6, 1.01]


def region(a, b):
    cs = plt.contourf(gx, gy, cp, levels=[a, b])
    d = ""
    for path in cs.get_paths():
        for poly in path.to_polygons(closed_only=True):
            if len(poly) > 8:
                poly = poly[::3]
                d += "M" + "L".join(f"{f(a)} {f(b)}" for a, b in poly) + "Z"
    plt.close("all")
    return d


suction = [region(-4.1, v) for v in low[1:]]     # nested, so tint builds up toward the peak
stagn = [region(v, 1.01) for v in high[:-1]]

# ---- text as outlines (an SVG in a README cannot load fonts) ----


def text(string, weight, size, x, y):
    faces = [TTFont(FONTS / f"barlow-semi-condensed-{sub}-{weight}-normal.woff2") for sub in ("latin", "latin-ext")]
    out = ""
    for ch in string:
        face = next(t for t in faces if ord(ch) in t.getBestCmap())
        gs, k = face.getGlyphSet(), size / face["head"].unitsPerEm
        name = face.getBestCmap()[ord(ch)]
        pen = SVGPathPen(gs, ntos=lambda v: f(v))
        gs[name].draw(TransformPen(pen, (k, 0, 0, -k, x, y)))
        out += pen.getCommands()
        x += gs[name].width * k
    print(f"{string!r} ends at x={x:.0f}")
    return out


name = text("Deniz Işık", 600, 96, 2, 203)
tagline = text("Mechanical Engineering Student | Computational Mechanics & CFD", 500, 35, 5, 388)

THEMES = {
    "dark": dict(ink="#f0f6fc", soft="#9198a1", line="#6e7f94", dot="#f0f6fc", foil="#f0f6fc",
                 low="#2f81f7", high="#f0524f", tint=.17),
    "light": dict(ink="#1f2328", soft="#59636e", line="#8c98a5", dot="#1f2328", foil="#1f2328",
                  low="#0969da", high="#d1242f", tint=.13),
}
for theme, c in THEMES.items():
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {FULL}" role="img" aria-labelledby="t">
<title id="t">Deniz Işık. Mechanical Engineering Student | Computational Mechanics &amp; CFD. Animated flow past an airfoil.</title>
<style>.s{{display:none}}@media (prefers-reduced-motion:reduce){{.m{{display:none}}.s{{display:inline}}}}</style>
<defs><linearGradient id="g"><stop offset="0" stop-color="#000"/><stop offset=".22" stop-color="#fff"/><stop offset=".8" stop-color="#fff"/><stop offset="1" stop-color="#000"/></linearGradient>
<mask id="f" maskUnits="userSpaceOnUse" x="{RAKE}" y="0" width="{W - RAKE}" height="{H}"><rect x="{RAKE}" width="{W - RAKE}" height="{H}" fill="url(#g)"/></mask><clipPath id="c"><rect x="{RAKE - 4}" width="{W - RAKE + 4}" height="{H}"/></clipPath></defs>
<g mask="url(#f)" fill-opacity="{c['tint']}" fill-rule="evenodd"><g fill="{c['low']}">{"".join(f'<path d="{d}"/>' for d in suction)}</g><g fill="{c['high']}">{"".join(f'<path d="{d}"/>' for d in stagn)}</g></g>
<g clip-path="url(#c)"><path d="{"".join(lines)}" fill="none" stroke="{c['line']}" stroke-width="1" stroke-opacity=".45"/>
<g class="m" fill="{c['dot']}">{"".join(moving)}</g>
<path class="s" d="{"".join(still)}" stroke="{c['dot']}" stroke-width="4.6" stroke-linecap="round"/></g>
<path d="{foil}" fill="{c['foil']}"/>
<path d="{name}" fill="{c['ink']}"/><path d="{tagline}" fill="{c['soft']}"/>
</svg>
'''
    (OUT / f"banner-{theme}.svg").write_text(svg, encoding="utf-8")
    print(theme, len(svg) // 1024, "KB,", len(moving), "tracers")

cl = 2 * GAMMA / (ax_.max() - ax_.min()) * SCALE
print("c_l about", round(cl, 2), " min Cp", round(float(cp.min()), 2))
