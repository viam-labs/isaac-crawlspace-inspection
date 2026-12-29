"""Pictures of the surfaces: block walls with dirt and joints where the records have them, sheets of lumber, OSB, the ground, and grime for plastic and metal.
Everything is drawn from the house's own random streams, so two houses never share a mark. Rows run downwards: v = 1 - row / height."""
from pathlib import Path

import cv2
import numpy as np

from scene import house
from scene.real import stream

IN = house.IN
WALL_PX, WALL_Z = .0015, (-.21, .86)  # metres per pixel, height range of a wall picture
SHEET, LANES, LANE_W = 4.8, 16, .27  # lumber sheet: length in metres, boards on it, width of one


def load(tex, name):
    im = cv2.imread(str(Path(tex) / f"{name}_diff.jpg")); assert im is not None, f"no texture {name} in {tex}"; return im.astype(np.float32) / 255


def save(f, im, q=92):
    assert cv2.imwrite(str(f), (im.clip(0, 1) * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q]), f"cannot write {f}: {im.shape}"  # wider than 65500 pixels fails without a word


def noise(rng, h, w, ch, cw=None, octaves=3):
    """Smooth noise 0..1 with ch x cw cells in the first octave."""
    out, amp, tot = np.zeros((h, w), np.float32), 1., 0.; cw = cw or max(2, int(round(ch * w / h)))
    for _ in range(octaves):
        g = rng.random((min(int(ch) + 1, h), min(int(cw) + 1, w))).astype(np.float32); out += amp * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC); tot += amp; amp *= .5; ch *= 2; cw *= 2
    return (out / tot).clip(0, 1)


def tile(im, X, Y, metres, angle=0., at=(0, 0)):
    """The picture repeated over the plane, sampled at X, Y (metres)."""
    k = im.shape[0] / metres; c, s = np.cos(angle), np.sin(angle); u, v = ((c * X - s * Y + at[0]) * k) % im.shape[1], ((s * X + c * Y + at[1]) * k) % im.shape[0]
    return cv2.remap(im, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def bumps(f, h, px, q=90):
    """Normal map (OpenGL) of a height picture in metres."""
    gx, gy = cv2.Sobel(h, cv2.CV_32F, 1, 0, scale=1 / (8 * px)), cv2.Sobel(h, cv2.CV_32F, 0, 1, scale=1 / (8 * px)); n = np.dstack([np.ones_like(h), gy, -gx]); n /= np.linalg.norm(n, axis=2, keepdims=True); save(f, n * .5 + .5, q)  # BGR


mix = lambda a, b, w: a + (np.asarray(b, np.float32) - a) * w[..., None]
BGR = lambda r, g, b: np.array([b, g, r], np.float32)


def ink(h, w, marks, size, thick):
    """Mask 0..1 with printed text at marks = [(text, x, y)]."""
    m = np.zeros((h, w), np.uint8)
    for t, x, y in marks:
        cv2.putText(m, t, (int(x), int(y)), cv2.FONT_HERSHEY_DUPLEX, size, 255, thick, cv2.LINE_AA)
    return m.astype(np.float32) / 255


def blocks(f, rng, faces, width, soil, features=None, tone=1.):
    """A block wall seen from the front. faces: (s, z, length, height) of each block, s from 0 to width; soil(s) -> height of the ground. Everything else is mortar."""
    h, w = int((WALL_Z[1] - WALL_Z[0]) / WALL_PX), int(width / WALL_PX); S, Z = np.meshgrid((np.arange(w) + .5) * WALL_PX, WALL_Z[1] - (np.arange(h) + .5) * WALL_PX); S, Z = S.astype(np.float32), Z.astype(np.float32)
    fine, mid, big = rng.normal(0, 1, (h, w)).astype(np.float32), noise(rng, h, w, 90), noise(rng, h, w, 5); im = np.empty((h, w, 3), np.float32); im[:] = BGR(.55, .535, .50); im *= (.86 + .16 * mid + .05 * cv2.GaussianBlur(fine, (0, 0), .8))[..., None]; hgt = -.0012 + .0008 * mid
    pore = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 1.3); pore = ((pore / pore.std() - 1.25) * 1.6).clip(0, 1)
    for s, z, l, t in faces:
        a, b, c, d = (int(round(v)) for v in ((s - l / 2) / WALL_PX, (s + l / 2) / WALL_PX, (WALL_Z[1] - z - t / 2) / WALL_PX, (WALL_Z[1] - z + t / 2) / WALL_PX)); q = np.s_[max(c, 0):max(d, 0), max(a, 0):max(b, 0)]
        if im[q].size:
            shade = tone * rng.normal(1, .045); im[q] = (BGR(.46, .45, .435) * np.array([1 - rng.uniform(-.02, .03), 1, 1 + rng.uniform(-.02, .02)], np.float32) * shade) * (.90 + .18 * mid[q] + .045 * fine[q] - .30 * pore[q])[..., None]; hgt[q] = -.0011 * pore[q] + .0004 * mid[q]
    smear = ((noise(rng, h, w, 26) - .66) * 7).clip(0, 1) * ((noise(rng, h, w, 7) - .5) * 4).clip(0, 1); im = mix(im, BGR(.60, .585, .555), .5 * smear); hgt += .0012 * smear  # mortar left on the face
    G = np.interp(S[0], np.linspace(0, width, 400), soil(np.linspace(0, width, 400))).astype(np.float32)[None]; up = (Z - G).clip(0); ragged = .5 + noise(rng, h, w, 11) + .5 * noise(rng, h, w, 60)
    splash = np.exp(-up / (.095 * ragged)); film = .24 + .36 * np.exp(-up / .30) * ragged + .30 * (big - .5); im = mix(im, BGR(.36, .27, .19), film.clip(0, .62)); im = mix(im, BGR(.30, .215, .145) * (.8 + .4 * mid[..., None]), (.92 * splash).clip(0, .92))
    for _ in range(int(3 * width)):  # splashes and hand prints of dirt higher up
        s0, z0, r = rng.uniform(0, width), rng.uniform(.08, .75), rng.uniform(.02, .11); q = np.s_[:, max(0, int((s0 - 2 * r) / WALL_PX)):int((s0 + 2 * r) / WALL_PX) + 1]; im[q] = mix(im[q], BGR(.33, .245, .17), (.55 * np.exp(-(((S[q] - s0) / r) ** 2 + ((Z[q] - z0) / (.7 * r)) ** 2) ** 1.5) * (2.6 * mid[q] - .75).clip(0, 1)).clip(0, 1))
    dots = (cv2.GaussianBlur((rng.random((h, w)) > 1 - .0009).astype(np.float32), (0, 0), 1.6) * 22).clip(0, 1) * np.exp(-up / .16); im = mix(im, BGR(.27, .19, .13), .8 * dots)
    for kind, n in (("wall_water_run", max(1, int(width / 3.5))), ("wall_salt", max(1, int(width / 3)))):  # marks an inspector must not report as damp
        for _ in range(n):
            s = rng.uniform(.3, width - .3); sway = np.interp(Z[:, 0], np.linspace(*WALL_Z, 9), np.cumsum(rng.normal(0, .006, 9))).astype(np.float32)[:, None]
            if kind == "wall_water_run":
                z0, z1, r = rng.uniform(.6, .84), rng.uniform(.1, .45), rng.uniform(.006, .02); a = np.exp(-((S - s - sway) / r) ** 2) * ((Z - z1) / .1).clip(0, 1) * (Z < z0); im = mix(im, im * .80, (a * (.5 + mid)).clip(0, 1))
            else:
                z0, z1, r = rng.uniform(.02, .5), None, rng.uniform(.05, .13); a = np.exp(-((S - s) / r) ** 2 - ((Z - z0) / (.35 * r)) ** 2) * (noise(rng, h, w, 60) - .35).clip(0, 1) * 1.4; im = mix(im, BGR(.72, .71, .69), a.clip(0, .5))
            if features is not None:
                features.append(dict(kind=kind, s=float(s), z=[float(v) for v in (z0, z1) if v is not None], r=float(r)))
    save(f"{f}.jpg", im); bumps(f"{f}_n.jpg", hgt + .00012 * cv2.GaussianBlur(fine, (0, 0), 1), WALL_PX)


def lumber(f, rng, pine):
    """16 boards, 4.8 m long: 12 of pine, 4 pressure treated."""
    n = 4096; out, hg = np.empty((n, n, 3), np.float32), np.empty((n, n), np.float32); lh = n // LANES
    for k in range(LANES):
        X, Y = np.meshgrid(np.arange(n, dtype=np.float32) * SHEET / n, np.arange(lh, dtype=np.float32) * LANE_W / lh); Y = Y + .012 * (noise(rng, lh, n, 2, 7, 2) - .5); y0 = rng.random() * 2; a = tile(pine, X * rng.uniform(.75, 1.15), Y, 1.5, 0, (rng.random() * 2, y0)); b = tile(pine, -X, Y, 1.5, 0, (rng.random() * 2, y0 + .37))
        w = ((noise(rng, lh, n, 2, 6, 1) - .5) * 6 + .5).clip(0, 1); im = mix(a, b, w); g = im.mean(2); g -= cv2.GaussianBlur(g, (0, 0), 25); im = mix(im, np.dstack([im.mean(2)] * 3) * BGR(1.16, 1.0, .80), np.full(g.shape, .35, np.float32)); im *= rng.uniform(.86, 1.12) * np.array([rng.uniform(.88, 1.03), 1, rng.uniform(.98, 1.05)], np.float32)
        streak = noise(rng, lh, n, 90, 6, 2); im *= (.90 + .2 * streak)[..., None]; saw = np.sin(2 * np.pi * (X / rng.uniform(.004, .009) + 2 * noise(rng, lh, n, 2, 3, 1))) * noise(rng, lh, n, 2, 14, 2); im *= (1 + .025 * saw)[..., None]
        if k >= 12:
            im = im * BGR(.74, .76, .60); q = ((X / .019 + .5 * np.floor(Y / .009)) % 1 < .45) & ((Y / .009) % 1 < .14); im *= np.where(q, .72, 1)[..., None]; im = mix(im, BGR(.42, .44, .33), np.full(g.shape, .25, np.float32))
        for _ in range(rng.integers(0, 2)):  # water marks from the building site: brown edges, no spots
            cx, cy, r = rng.uniform(0, SHEET), rng.uniform(0, LANE_W), rng.uniform(.06, .3); d = np.hypot((X - cx) / 2.2, Y - cy) / r + .5 * (noise(rng, lh, n, 3, 40, 2) - .5); im *= (1 - .06 * (1 - ((d - .9) * 5).clip(0, 1)) - .10 * np.exp(-((d - 1) / .10) ** 2))[..., None]
        text = ("LOT 247  DRY", "LOT 113  DRY", "LOT 86")[k % 3] if k < 12 else "TREATED"
        mark = ink(lh, n, [(text, x, rng.uniform(.35, .7) * lh) for x in range(int(rng.uniform(100, 900)), n - 500, int(rng.uniform(1500, 2100)))], .85, 2)
        im = mix(im, BGR(.12, .10, .16), .55 * mark * (noise(rng, lh, n, 30, None, 2) + .1).clip(0, 1)); im = mix(im, BGR(.44, .37, .30), (.10 + .28 * (noise(rng, lh, n, 3, 50) - .35)).clip(0, .4))
        out[k * lh:(k + 1) * lh], hg[k * lh:(k + 1) * lh] = im, .0006 * g + .00012 * saw
    save(f"{f}.jpg", out); bumps(f"{f}_n.jpg", hg, SHEET / n)


def osb(f, rng):
    n = 3072; m = 2.44; px = m / n; im, h = np.full((n, n, 3), BGR(.60, .45, .28), np.float32), np.zeros((n, n), np.float32); N = 26000; C = rng.uniform(0, n, (N, 2)); L, B, A = rng.uniform(.05, .14, N) / px, rng.uniform(.006, .026, N) / px, rng.normal(0, .55, N); t = rng.random(N)
    for i in range(N):
        c, s = np.cos(A[i]), np.sin(A[i]); q = np.array([(-1, -.8), (-.4, -1), (.9, -.9), (1, .7), (.2, 1), (-.8, .9)]) * (L[i] / 2, B[i] / 2); q = (q @ [[c, s], [-s, c]] + C[i]).astype(np.int32); v = .82 + .26 * t[i]; cv2.fillPoly(im, [q], tuple(map(float, BGR(.66, .50 + .02 * np.sin(9 * t[i]), .33) * v))); cv2.fillPoly(h, [q], float(.0008 * rng.random()))
    im *= (.92 + .16 * noise(rng, n, n, 300, None, 2))[..., None]
    im = mix(im, BGR(.2, .12, .12), .8 * ink(n, n, [("SUBFLOOR  23/32  THIS SIDE DOWN", 300, y) for y in range(400, n, 1000)], 1.6, 3))
    im = mix(im, BGR(.45, .38, .30), (.12 + .3 * (noise(rng, n, n, 6) - .4)).clip(0, .4)); save(f"{f}.jpg", im); bumps(f"{f}_n.jpg", h, px)


def grime(f, rng, rgb, text="", foil=False):
    """Plain material with dirt. Lower half: tubes (u along, 1.2 m; v around, dusty on top at both edges). Upper half: boxes, left sides, right tops with dust."""
    n = 1024; h = n // 2; base = BGR(*rgb); im = np.empty((n, n, 3), np.float32); im[:] = base; im *= (.90 + .16 * noise(rng, n, n, 12) + .06 * (noise(rng, n, n, 200, None, 1) - .5))[..., None]; dust = np.zeros((n, n), np.float32); v = np.arange(h) / h; up = np.maximum(np.exp(-(v / .20) ** 2), np.exp(-((1 - v) / .20) ** 2)); dust[h:] = up[:, None]; dust[:h, h:] = 1.
    if text:
        im = mix(im, BGR(.15, .15, .15), ink(n, n, [(text, 60, h + h // 4 + 10)], .9, 2))
    r = noise(rng, n, n, 9); im = mix(im, BGR(.42, .35, .28), (.10 + .16 * (r - .3) + dust * (.42 + .5 * (r - .4))).clip(0, .85)); s = noise(rng, n, n, 3, 60, 2); im = mix(im, im * .8, ((s - .62) * 4).clip(0, .6)); save(f"{f}.jpg", im)
    c = noise(rng, n, n, 14, None, 4) if foil else noise(rng, n, n, 80, None, 2); bumps(f"{f}_n.jpg", (.010 * np.abs(c - .5) if foil else .0004 * c).astype(np.float32), 1.2 / n)


def stones(f, rng, rgb):
    """Fieldstone: speckled, blotchy, with dirt in the pits. No direction in it: streaks made it look like turned wood."""
    n = 1024; base = BGR(*rgb); a, b, g, fine = noise(rng, n, n, 10), noise(rng, n, n, 28), noise(rng, n, n, 90, None, 2), noise(rng, n, n, 300, None, 1); im = np.empty((n, n, 3), np.float32); im[:] = base; im *= (.62 + .50 * a + .30 * (b - .4) + .22 * (fine - .5))[..., None]
    im = mix(im, BGR(.16, .14, .12), ((fine - .72) * 5).clip(0, .7)); im = mix(im, BGR(.62, .58, .52), ((noise(rng, n, n, 240, None, 1) - .80) * 6).clip(0, .6)); im = mix(im, BGR(.42, .33, .24), ((b - .52) * 3).clip(0, .55)); save(f"{f}.jpg", im); bumps(f"{f}_n.jpg", (.0035 * b + .0016 * g + .0004 * fine).astype(np.float32), .30 / n)


def ground(folder, c, tex, box, px=.0012, tiles=(2, 2), only=None):
    """Dirt over box = (x0, y0, x1, y1), as tiles; returns [(name, x0, y0, x1, y1)]. Blends four photographed soils by where people walked, how damp it is and where stones lie."""
    x0, y0, x1, y1 = box; src = {n: load(tex, n) for n in ("brown_mud_dry", "dirt", "gravelly_sand", "dirt_floor")}; ref = src["brown_mud_dry"].mean((0, 1))
    for n, k in (("dirt", .75), ("gravelly_sand", .8), ("dirt_floor", .85)):
        src[n] = src[n] * (1 - k + k * ref / src[n].mean((0, 1)) * {"dirt": .92, "gravelly_sand": 1.12, "dirt_floor": 1.22}[n])
    W, H = (x1 - x0) / tiles[0], (y1 - y0) / tiles[1]; out = []; big = {k: noise(stream(c, "soil" + k), 620, 1024, a, None, 4) for k, a in (("a", 6), ("b", 5), ("c", 9), ("d", 4), ("e", 26))}
    for i in range(tiles[0]):
        for j in range(tiles[1]):
            if only is not None and (i, j) != only:  # one tile per process
                continue
            w, h = int(W / px), int(H / px); a, b = x0 + i * W, y0 + j * H; X, Y = np.meshgrid(a + (np.arange(w, dtype=np.float32) + .5) * W / w, b + H - (np.arange(h, dtype=np.float32) + .5) * H / h); mu, mv = (X - x0) / (x1 - x0) * 1023, (Y - y0) / (y1 - y0) * 619; N = {k: cv2.remap(v, mu, mv, cv2.INTER_LINEAR) for k, v in big.items()}; del mu, mv
            soft = lambda v, t, s: ((v - t) * s + .5).clip(0, 1)
            im = mix(tile(src["brown_mud_dry"], X, Y, 1.6), tile(src["brown_mud_dry"], X, Y, 1.9, 2.1, (.3, .7)), soft(N["a"], .5, 9)); im = mix(im, tile(src["dirt"], X, Y, 1.7, .8), .75 * soft(N["b"], .60, 9)); im = mix(im, tile(src["gravelly_sand"], X, Y, 1.5, 1.4), .7 * soft(N["c"], .64, 10)); im = mix(im, tile(src["dirt_floor"], X, Y, 2.0, 2.6), .6 * soft(N["d"], .66, 7))
            g = im.mean(2); im *= (.80 + .42 * N["e"])[..., None]; edge = np.minimum(np.minimum(X - x0, x1 - X), np.minimum(Y - y0, y1 - Y)); im *= (1 - .22 * np.exp(-(edge / .55) ** 2) * (.4 + N["d"]))[..., None]; im = mix(im, BGR(.50, .42, .33), .22 * soft(N["c"][::-1], .5, 3))
            f = Path(folder) / f"ground_{i}{j}"; save(f"{f}.jpg", im, 90); g -= cv2.GaussianBlur(g, (0, 0), 12); bumps(f"{f}_n.jpg", .006 * g, px, 85); out.append((f"ground_{i}{j}", a, b, a + W, b + H))
    return out
