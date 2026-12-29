"""Framing that is not perfect, rough ground with stones, holes and hollows, and complete plumbing, ducts and wiring, as records like in scene/house.py.
Every family has its own random stream, so switching one off leaves the others as they are. Sizes in metres."""
from functools import lru_cache
import json
import zlib

import numpy as np
from scipy import ndimage

from scene import house
from scene.house import IN, Part

G = .01  # m, master grid of the ground
STONE = .020  # tallest stone bedded in the dirt


def stream(c, name):
    return np.random.default_rng([c["ground"]["seed"], zlib.crc32(name.encode())])


# ---------------------------------------------------------------- ground
def _fixed(c):
    """Things that stand on or in the ground whatever the seed: (lo, hi) in plan."""
    L, B = c["length"] * IN, c["block"]; bt = B["t"] * IN; n = int(round((L - 2 * bt) / (c["piers"]["spacing"] * IN)))
    P = [((x, 0), .305) for x in np.linspace(-L / 2 + bt, L / 2 - bt, n + 1)[1:-1]]; return P, [((L / 2 - 1.2, 1.25), .06), ((-6.95, 3.3), .05), ((3.1, -.75), .15), ((3.9, -.65), .15), ((4.7, -.55), .15)]


def sites(c):
    """Where the seed puts holes and hollows: [{kind, at, yaw, r}]. Same answer whether they are switched on or not."""
    rng = stream(c, "sites"); hx, hy, bt = c["length"] * IN / 2, c["width"] * IN / 2, c["block"]["t"] * IN; piers, low = _fixed(c); D = [np.array(p) for p in _doors(c)]; out = []
    ok = lambda q, d: all(np.linalg.norm(q - np.array(p)) > r + .35 for p, r in low) and all(np.linalg.norm(q - p) > 1.7 for p in D) and all(np.linalg.norm(q - np.array(o["at"])) > d for o in out)
    for kind, r in (("rat_burrow", rng.uniform(.030, .045)), ("snake_hole", rng.uniform(.020, .030)), ("puddle", rng.uniform(.30, .42)), ("drip_pool", .16)):
        for _ in range(4000):
            if kind == "drip_pool":  # under the drain main
                q, yaw = np.array([rng.uniform(-4.5, 5.0), 1.25]), 0.
                if min(abs(q[0] - x) for x in _risers(c)) < .3:
                    continue
            elif kind == "puddle":
                q, yaw = np.array([rng.uniform(-hx + 1.0, hx - 1.0), rng.uniform(-hy + 1.0, hy - 1.0)]), rng.uniform(0, 6.28)
                if min(np.linalg.norm(q - np.array(p)) for p, _ in piers) < .95:
                    continue
            elif rng.random() < .7:  # against the wall; yaw points out of the hole, into the room
                w = rng.integers(4); s = rng.uniform(-.85, .85); e = bt + .153 + r + .02
                q, yaw = [(np.array([s * hx, -hy + e]), np.pi / 2), (np.array([s * hx, hy - e]), -np.pi / 2), (np.array([-hx + e, s * hy]), 0.), (np.array([hx - e, s * hy]), np.pi)][w]
            else:  # beside a pier pad
                (px, py), h = piers[rng.integers(len(piers))]; yaw = rng.integers(4) * np.pi / 2; q = np.array([px, py]) + (h + r + .02) * np.array([np.cos(yaw), np.sin(yaw)])
            if ok(q, 1.2):
                out.append(dict(kind=kind, at=[float(v) for v in q], yaw=float(yaw), r=float(r))); break
        else:
            raise RuntimeError("no room for " + kind)
    b = out[0]; a = b["yaw"] + np.pi / 2; q = np.array(b["at"]) + rng.choice([-1, 1]) * rng.uniform(.55, .9) * np.array([np.cos(a), np.sin(a)]); b["exit"] = [float(v) for v in q] if ok(q, .3) else None
    return out


def _doors(c):
    W = house.walls(c); return [((d["pos"] * IN, W[d["wall"]][1]) if W[d["wall"]][0] == 0 else (W[d["wall"]][1], d["pos"] * IN)) for d in c["doors"].values()]


def _risers(c):
    bay = lambda k: -c["length"] * IN / 2 + (k + .5) * c["joist"]["spacing"] * IN; return [bay(4), bay(13), bay(22)]


def _smooth(rng, X, Y, cell):
    """Smooth random surface with bumps of about this size, standard deviation 1."""
    n, m = int(np.ptp(X[:, 0]) / cell) + 5, int(np.ptp(Y[0]) / cell) + 5; g = rng.standard_normal((n, m)); z = ndimage.map_coordinates(g, [(X - X[0, 0]) / cell + 1, (Y - Y[0, 0]) / cell + 1], order=3, prefilter=True, output=np.float32); return z / z.std()


@lru_cache(12)
def _master(key):
    c = json.loads(key); hx, hy = c["length"] * IN / 2 + c["ground"]["margin_m"] + .1, c["width"] * IN / 2 + c["ground"]["margin_m"] + .1; x, y = np.arange(-hx, hx, G), np.arange(-hy, hy, G); X, Y = np.meshgrid(x, y, indexing="ij"); rng = stream(c, "ground")
    z = _smooth(rng, X, Y, 1.7); z = z * .034 / np.abs(z).max(); ix, iy, bt = c["length"] * IN / 2, c["width"] * IN / 2, c["block"]["t"] * IN
    wall = np.minimum(np.abs(ix - bt - np.abs(X)), np.abs(iy - bt - np.abs(Y))); inside = (np.abs(X) < ix) & (np.abs(Y) < iy); along = _smooth(rng, X, Y, .9)
    z += np.where(inside, .035 * np.clip(.7 + .5 * along, 0, 1.5) * np.exp(-(wall / .30) ** 2), 0)  # backfill ridge along the footing
    for _ in range(5):  # spoil piles
        a, b, s = rng.uniform(-ix + 1, ix - 1), rng.uniform(-iy + 1, iy - 1), rng.uniform(.33, .5); z += rng.uniform(.04, .07) * np.exp(-((X - a) ** 2 + ((Y - b) * rng.uniform(.7, 1.2)) ** 2) / (2 * s * s))
    z -= .030 * np.exp(-((Y - 1.25 - .05 * np.sin(1.3 * X)) / .22) ** 2) * (np.abs(X) < ix - .8)  # settled pipe trench
    for _ in range(3):  # where people crawled
        a, b, f, ph = rng.uniform(-iy + 1.2, iy - 1.2), rng.uniform(.2, .7), rng.uniform(.3, .7), rng.uniform(0, 6.3); d = np.abs(Y - a - b * np.sin(f * X + ph)); z -= .012 * np.exp(-((d - .14) / .08) ** 2) * inside
    for cell, amp in ((.32, .0040), (.15, .0024), (.07, .0015), (.034, .0009)):
        z += amp * _smooth(rng, X, Y, cell).clip(-2.5, 2.5)
    r2 = stream(c, "stones")
    for _ in range(1500):  # stones that sit in the dirt
        a, b, r = r2.uniform(-ix - 1, ix + 1), r2.uniform(-iy - 1, iy + 1), .015 + .06 * r2.random() ** 2.2; h = STONE * r2.uniform(.35, 1) * min(1, r / .03); e, t = r2.uniform(.6, 1), r2.uniform(0, 3.14)
        i, j = (slice(max(0, int((v - 1.2 * r - o) / G)), int((v + 1.2 * r - o) / G) + 2) for v, o in ((a, x[0]), (b, y[0]))); u, v = (X[i, j] - a) * np.cos(t) + (Y[i, j] - b) * np.sin(t), (Y[i, j] - b) * np.cos(t) - (X[i, j] - a) * np.sin(t)
        if u.size:
            z[i, j] += h * np.sqrt((1 - (u / r) ** 2 - (v / (e * r)) ** 2).clip(0))
    if c.get("rough"):
        from scene import rough

        z = rough.shape(c, X, Y, z)
    if c["sites"]:
        for q in sites(c):
            (a, b), r, yaw = q["at"], q["r"], q["yaw"]; d = np.hypot(X - a, Y - b); w = np.exp(-(d / (2.2 * r)) ** 4) if q["kind"] in ("rat_burrow", "snake_hole") else np.exp(-(d / (1.6 * r)) ** 6)
            if q["kind"] in ("puddle", "drip_pool"):  # a hollow with a smooth bed; its shore is where the water meets the dirt
                bed = float(np.median(z[(d > .8 * r) & (d < 1.6 * r)])); z = z * (1 - w) + (bed - (.034 if q["kind"] == "puddle" else .022) * np.exp(-(d / r) ** 4) + .25 * (z - bed)) * w
            else:
                for (hx_, hy_), k in [(q["at"], 1.)] + [(q.get("exit"), .7)] * bool(q.get("exit")):
                    d = np.hypot(X - hx_, Y - hy_); m = ndimage.gaussian_filter(z, 6); w = np.exp(-(d / (2.2 * r)) ** 4); z = z * (1 - .8 * w) + m * .8 * w
                    if q["kind"] == "rat_burrow":  # fan of fresh soil in front
                        f, g = (X - hx_) * np.cos(yaw) + (Y - hy_) * np.sin(yaw), (Y - hy_) * np.cos(yaw) - (X - hx_) * np.sin(yaw); z += k * .030 * np.exp(-((f - .17) / .11) ** 2 - (g / (.09 + .25 * f.clip(0, .4))) ** 2) * np.clip((d - r) / .04, 0, 1)
                    z -= .026 * np.exp(-(d / (1.5 * r)) ** 4)
    for px, py in _doors(c):
        z *= np.clip((np.hypot(X - px, Y - py) - .75) / .8, 0, 1)
    return x[0], y[0], z.astype(np.float32)


def ground_height(c, x, y):
    x0, y0, z = _master(json.dumps(c, sort_keys=True)); x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    return ndimage.map_coordinates(z, [np.atleast_1d((x - x0) / G), np.atleast_1d((y - y0) / G)], order=1, mode="nearest", output=float).reshape(x.shape)


def keep_out(c, x, y):
    """Holes, plus 5 cm: nothing is placed there."""
    m = np.zeros(np.broadcast(x, y).shape, bool)
    for q in sites(c) if c["sites"] else []:
        for p in [q["at"], q.get("exit")] if "hole" in q["kind"] or "burrow" in q["kind"] else []:
            if p:
                m |= np.hypot(x - p[0], y - p[1]) < q["r"] + .05
    return m


# ---------------------------------------------------------------- framing
def _frame(c, parts):
    rng = stream(c, "framing"); u = lambda a: float(rng.uniform(-a, a)); L, Wd = c["length"] * IN, c["width"] * IN; ax, ay = u(.003) / (L / 2), u(.003) / (Wd / 2); lift = lambda x, y: .003 + ax * x + ay * y; tilt = (np.degrees(ay), -np.degrees(ax)); out = []; k = 0
    P = c["piers"]; n = int(round((L - 2 * c["block"]["t"] * IN) / (P["spacing"] * IN))); px = np.linspace(-L / 2 + c["block"]["t"] * IN, L / 2 - c["block"]["t"] * IN, n + 1)[1:-1]; jt = c["joist"]["t"] * IN; dx = {}
    for p in parts:
        x, y, z = p.center; a, b, h = p.size; rpy = p.rpy
        if p.kind == "joist":
            low = float(rng.uniform(0, .005)); x += u(.006); a += u(.0008); z -= low / 2; h -= low; rpy = (tilt[0], u(1.5), u(np.degrees(.004 / b))); dx[round(p.center[0], 3), np.sign(y)] = x
        elif p.kind == "blocking":
            k += 1; y += (.028 if (k // 2) % 2 else -.028) + u(.012); a -= .010; h -= float(rng.uniform(.002, .012)); z += u(.003); rpy = (u(1.5), tilt[1], u(.8))
        elif p.kind == "sill_plate":
            (x, y) = (x, y + u(.004)) if a > b else (x + u(.004), y)
        elif p.kind == "rim_joist":
            rpy = (0, tilt[1], 0) if a > b else (tilt[0], 0, 0)
        elif p.kind == "subfloor":
            a -= float(rng.uniform(0, .003)); b -= float(rng.uniform(0, .003)); x += u(.001); y += u(.001); rpy = (tilt[0], tilt[1], 0)
        elif p.kind == "girder":  # each ply is made of lengths that meet over piers
            j = sorted(rng.choice(px, 2, replace=False)); e = [x - a / 2, *j, x + a / 2]; b += u(.0006)
            for s, t in zip(e[:-1], e[1:]):
                d = float(rng.uniform(0, .003)); m = (s + t) / 2; out.append(Part("girder", "box", (float(m), y, z + d / 2 + lift(m, 0)), (float(t - s - .003), b, h - d), p.material, True, (0, tilt[1], 0)))
            continue
        elif p.kind == "shim":
            up = lift(x, 0); h += up; z += up / 2; a *= rng.uniform(.7, 1.1); x += u(.02); out.append(Part(p.kind, p.shape, (x, y, z), (float(a), b, h), p.material, p.collide, (0, 0, u(4)))); continue
        elif p.kind == "cmu" and h < .25 and not p.collide:
            x, y = (x, y + u(.0012)) if a > b else (x + u(.0012), y)
        if p.kind in ("joist", "blocking", "sill_plate", "rim_joist", "subfloor", "anchor_washer", "anchor_bolt"):
            z += lift(x, y)
        out.append(Part(p.kind, p.shape, (float(x), float(y), float(z)), (float(a), float(b), float(h)), "osb" if p.kind == "subfloor" else p.material, p.collide, tuple(map(float, rpy))))
    return out, lift


# ---------------------------------------------------------------- services
class Runs:
    def __init__(self, parts):
        self.parts = parts

    def box(self, kind, center, size, mat, collide=True, rpy=(0, 0, 0)):
        self.parts.append(Part(kind, "box", tuple(map(float, center)), tuple(map(float, size)), mat, collide, tuple(map(float, rpy))))

    def cyl(self, kind, a, b, dia, mat, collide=True):
        a, b = np.array(a, float), np.array(b, float); d = b - a; n = np.linalg.norm(d); self.parts.append(Part(kind, "cyl", tuple((a + b) / 2), (dia, dia, float(n)), mat, collide, (0, float(np.degrees(np.arccos(d[2] / n))), float(np.degrees(np.arctan2(d[1], d[0]))))))

    def pipe(self, kind, pts, dia, mat, bend=.06, collide=True, hub=None):
        """Pipe along points with rounded corners; hub = kind of the sockets at the corners."""
        P = [np.array(p, float) for p in pts]; path = [P[0]]
        for a, b, d in zip(P[:-2], P[1:-1], P[2:]):
            u, v = (a - b) / np.linalg.norm(a - b), (d - b) / np.linalg.norm(d - b); r = min(bend, .45 * np.linalg.norm(a - b), .45 * np.linalg.norm(d - b)); s, e = b + r * u, b + r * v
            path += [(1 - t) ** 2 * s + 2 * t * (1 - t) * b + t * t * e for t in np.linspace(0, 1, 5)]
            if hub:
                self.cyl(hub, s, s + .035 * u, dia + .014, mat, False); self.cyl(hub, e, e + .035 * v, dia + .014, mat, False)
        path.append(P[-1])
        for a, b in zip(path[:-1], path[1:]):
            if np.linalg.norm(b - a) > 1e-4:
                self.cyl(kind, a, b, dia, mat, collide)


def _services(c, parts, lift):
    R = Runs(parts); rng = stream(c, "services"); L, Wd = c["length"] * IN, c["width"] * IN; top = c["courses"] * c["block"]["h"] * IN; jb = top + c["sill"]["h"] * IN; jh = c["joist"]["h"] * IN; sub = jb + jh; sp = c["joist"]["spacing"] * IN; bay = lambda k: -L / 2 + (k + .5) * sp; near = lambda x: bay(int(np.clip(round((x + L / 2) / sp - .5), 1, 34)))
    js = [p for p in parts if p.kind == "joist"]; face = lambda x, s: min((p for p in js if np.sign(p.center[1]) == s), key=lambda p: abs(p.center[0] - x))
    # drain: main at 1/4 in per ft, wyes, risers, branches that end in the floor, a trap, a cleanout
    y, slope, xa, xb = 1.25, .0208, bay(4) - .28, L / 2 - 1.2; dz = lambda x: .770 - (x - bay(4)) * slope
    R.cyl("drain", (xa, y, dz(xa)), (xb - .10, y, dz(xb - .10)), .089, "pvc"); R.cyl("drain_hub", (xa - .05, y, dz(xa)), (xa + .03, y, dz(xa)), .105, "pvc"); R.cyl("drain_hub", (xa - .065, y, dz(xa)), (xa - .045, y, dz(xa)), .040, "pvc", False)
    R.pipe("drain", [(xb - .10, y, dz(xb - .10)), (xb, y, dz(xb)), (xb, y, -.2)], .089, "pvc", .09, hub="drain_hub")
    for x in np.arange(xa + 1.5, xb - .5, 3.0):
        R.cyl("drain_hub", (x - .04, y, dz(x)), (x + .04, y, dz(x)), .103, "pvc")
    for x in np.arange(xa + .5, xb - .3, 1.22):  # strap hangers
        for s in (-1, 1):
            R.box("hanger", (x, y + s * .0465, (dz(x) + jb) / 2 + .02), (.019, .002, jb - dz(x) + .07), "metal", False)
        R.box("hanger", (x, y, dz(x) - .046), (.019, .093, .002), "metal", False)
    for i, x in enumerate(_risers(c)):
        z = dz(x); R.cyl("drain_hub", (x - .075, y, z), (x + .075, y, z), .104, "pvc"); R.cyl("drain", (x, y, z), (x, y, sub), (.089, .060, .060)[i], "pvc"); R.cyl("drain_hub", (x, y, z + .045), (x, y, z + .10), (.103, .074, .074)[i], "pvc")
        xe, ye = near(x + .8), y + 1.35; e = np.array([xe, ye, z + .045]); s = np.array([x + .11, y, z]); R.cyl("drain_hub", s, s + (e - s) * .055, .074, "pvc")
        if i == 1:  # tub: trap in the joist bay
            R.pipe("drain", [s, e, (xe, ye + .10, z + .05), (xe, ye + .10, z - .06), (xe, ye + .24, z - .06), (xe, ye + .24, sub)], .048, "pvc", .055, hub="drain_hub")
        else:
            R.pipe("drain", [s, e, (xe, ye, sub)], .060, "pvc", .06, hub="drain_hub")
        m = (s + e) / 2; R.box("hanger", (m[0], m[1], (m[2] + jb) / 2), (.019, .002, jb - m[2] + .03), "metal", False)
    # water: riser out of the ground, shutoff, pressure regulator, then PEX under the joists with branches up into the floor
    wx, wy = -6.95, 3.3; R.cyl("water_pipe", (wx, wy, -.2), (wx, wy, .60), .022, "copper"); R.box("valve", (wx, wy, .30), (.045, .034, .06), "brass"); R.box("valve", (wx + .035, wy, .30), (.05, .012, .012), "red", False); R.cyl("valve", (wx, wy, .42), (wx, wy, .52), .055, "brass"); R.cyl("valve", (wx + .02, wy, .47), (wx + .075, wy, .47), .035, "brass", False)
    pz = jb - .013; R.pipe("pex", [(wx, wy, .60), (wx, wy, pz), (wx + .25, wy, pz), (-6.35, 2.56, pz), (6.4, 2.56, pz), (6.55, 2.56, sub)], .022, "pex_blue", .09, False); R.pipe("pex", [(-5.95, 2.50, sub), (-5.95, 2.50, pz), (6.3, 2.50, pz), (6.45, 2.50, sub)], .022, "pex_red", .09, False)
    for x in (_risers(c)[0] + .1, _risers(c)[1] + .55, _risers(c)[2] + .1):
        q = near(x)
        for d, o, m in ((-.05, 2.50, "red"), (.05, 2.56, "blue")):
            R.pipe("pex", [(q + d, o, pz - .012), (q + d, 1.9, pz - .012), (q + d, 1.9, sub)], .016, "pex_" + m, .08, False); R.box("valve", (q + d, o, pz - .004), (.05, .022, .024), "brass", False)
    for x in np.arange(-5.6, 6.2, 2 * sp):
        j = face(x, 1); R.box("hanger", (j.center[0], 2.53, pz + .001), (.012, .115, .026), "white", False)
    R.cyl("pipe_foam", (-4.7, 2.50, pz - .002), (-1.9, 2.50, pz - .002), .040, "foam", False)
    # air: wrapped trunk, plenum up to the unit, take-offs, sagging flex to boots in the floor, a return, a condensate line
    ty, tz = -1.45, .70; R.box("duct", (.3, ty, tz), (9.0, .36, .20), "duct_wrap"); R.box("duct", (near(5.05), ty, (tz - .10 + sub) / 2), (.34, .36, sub - tz + .10), "duct"); R.box("duct", ((4.8 + near(5.05) - .17) / 2, ty, tz), (max(.02, near(5.05) - .17 - 4.8), .34, .19), "duct")
    for x in np.arange(-3.9, 4.6, 1.2):
        for s in (-1, 1):
            R.box("duct_strap", (x, ty + s * .183, (tz + jb) / 2 + .02), (.03, .002, jb - tz + .16), "metal", False)
        R.box("duct_strap", (x, ty, tz - .102), (.03, .368, .002), "metal", False)
    for x in (-3.2, -.8, 1.7, 3.9):
        b, ye = near(x + .3), -(Wd / 2 - rng.uniform(.75, 1.05)); s0 = np.array([x, ty - .18, tz]); R.cyl("duct_collar", s0, s0 + [0, -.07, 0], .195, "metal"); m1, m2 = s0 + [.05, -.55, -.03 - rng.uniform(0, .04)], np.array([b, ye + .55, .715]); R.pipe("flex_duct", [s0 + [0, -.05, 0], m1, m2, (b, ye, .75), (b, ye, sub - .10)], .20, "flex", .22)
        R.box("duct_boot", (b, ye, sub - .055), (.25, .12, .11), "metal"); q = (m1 + m2) / 2
        for s in (-1, 1):
            R.box("duct_strap", (q[0] + s * .103, q[1], (q[2] + jb) / 2), (.002, .03, jb - q[2] + .02), "metal", False)
        R.box("duct_strap", (q[0], q[1], q[2] - .102), (.208, .03, .002), "metal", False)
    R.pipe("flex_duct", [(2.9, ty + .18, tz), (2.98, -1.05, .52), (3.1, -.75, .13), (3.9, -.66, .125), (4.7, -.55, .13)], .20, "flex", .2)  # one run has come down: an obstacle
    rx = near(5.05); R.box("duct", (rx, ty - .18 - .55, .715), (.34, 1.1, .20), "duct_wrap"); R.box("duct", (rx, ty - 1.13, (.62 + sub) / 2), (.34, .20, sub - .62), "duct")
    R.pipe("condensate", [(rx + .16, ty, .74), (rx + .30, ty, .74), (rx + .30, ty, .56), (rx + .30, -Wd / 2 + .15, .52)], .027, "pvc", .03, hub=None)
    for y in (-2.3, -3.5):
        R.box("hanger", (rx + .30, y, (.54 + jb) / 2 + .02), (.002, .019, jb - .54 + .07), "metal", False)
    # wiring: cables along joist sides and through bored holes, boxes on the joists, a lamp and an outlet at door A, a loose low-voltage cable
    for x, s in ((-5.6, 1), (-4.4, -1), (-1.2, 1), (.4, -1), (2.6, 1), (4.1, -1)):
        j = face(x, s); jx, ya, yb = j.center[0] + j.size[0] / 2 + .0075, s * .35, s * (Wd / 2 - .45); n = 7; Y = np.linspace(ya, yb, n); Z = jb + .10 + .02 * rng.standard_normal(n)
        for a, b in zip(range(n - 1), range(1, n)):
            R.cyl("cable", (jx, Y[a], Z[a]), (jx, Y[b], Z[b]), .011, ("cable", "cable_white")[int(rng.random() < .35)] if a == 0 else R.parts[-1].material, False)
    boxes = []
    for y, x0, x1 in ((-3.15, -6.7, 6.5), (3.55, -6.5, 5.2)):  # home runs through the joists
        z = jb + .115; R.cyl("cable", (x0, y, z), (x1, y, z), .011, "cable", False); R.cyl("cable", (x0 + .6, y + .016, z - .004), (x1 - 1.5, y + .016, z - .004), .011, "cable_white", False)
        for x in np.linspace(x0 + 1.0, x1 - 1.0, 3) + rng.uniform(-.5, .5, 3):
            j = face(x, np.sign(y)); boxes.append((j.center[0] + j.size[0] / 2, y))
    steel = rng.random(len(boxes)) < .5; order = rng.permutation(len(boxes)); opened = int(order[0])
    for i, (x, y) in enumerate(boxes):
        R.parts.append(Part("junction_box", "box", (float(x + .027), float(y + .075), float(jb + .115)), (.052, .102, .102), "galv" if steel[i] else "box_blue", False, (0, 0, 0)))
        if i != opened:  # one box has no cover
            R.box("box_cover", (x + .0545, y + .075, jb + .115), (.003, .108, .108), "galv" if steel[i] else "box_blue", False)
    lx, ly = -6.3, -2.15; j = face(lx, -1); R.cyl("lamp_holder", (j.center[0], ly, jb - .045), (j.center[0], ly, jb), .11, "white"); R.parts.append(Part("bulb", "rock", (float(j.center[0]), ly, jb - .085), (.060, .060, .095), "bulb", False)); R.parts.append(Part("junction_box", "box", (float(j.center[0] + j.size[0] / 2 + .027), ly + .35, jb + .08), (.052, .070, .115), "box_blue", False)); R.cyl("cable", (j.center[0] + .027, ly + .40, jb + .13), (j.center[0] + .027, -.4, jb + .15), .011, "cable", False)
    a = face(-2.2, -1).center[0]; X = np.array([a + k * 3 * sp for k in range(4)]); pts = []
    for p, q in zip(X[:-1], X[1:]):
        d = rng.uniform(.05, .20); t = np.linspace(0, 1, 7)[:-1]; pts += [(p + (q - p) * v, -3.75 + .05 * np.sin(9 * v), jb - .006 - 4 * d * v * (1 - v)) for v in t]
    for p, q in zip(pts[:-1], pts[1:]):
        R.cyl("lv_cable", p, q, .006, "lv", False)


# ---------------------------------------------------------------- things lying about
def _litter(c, parts):
    D = c["debris"]; rng = stream(c, "litter"); L, Wd = c["length"] * IN, c["width"] * IN; piers, low = _fixed(c); doors = [np.array(p) for p in _doors(c)]; S = sites(c); put = []
    holes = [(np.array(p), r) for q in S for p, r in ((q["at"], q["r"] + .28), (q.get("exit") or q["at"], q["r"] + .15))] + [(np.array(q["at"]) + .35 * np.array([np.cos(q["yaw"]), np.sin(q["yaw"])]), .35) for q in S if q["kind"] == "rat_burrow"]

    def spot(r, wall=.35, door=1.6):
        for _ in range(3000):
            q = rng.uniform([-L / 2 + .2 + wall, -Wd / 2 + .2 + wall], [L / 2 - .2 - wall, Wd / 2 - .2 - wall])
            if min(np.linalg.norm(q - d) for d in doors) > door and all(np.linalg.norm(q - np.array(p)) > h * 1.3 + r for p, h in piers + low) and all(np.linalg.norm(q - p) > h + r for p, h in holes) and all(np.linalg.norm(q - p) > h + r for p, h in put):
                put.append((q, r)); return q
        raise RuntimeError("no room for litter")
    flat = lambda q: ground_height({**c, "sites": False}, *q)  # the same with and without holes
    for i in range(D["offcuts"]):
        l, (w, h) = rng.uniform(.18, .85), [(.089, .038), (.140, .038), (.089, .019)][rng.integers(3)]; q = spot(l / 2, .5); parts.append(Part("offcut", "box", (*map(float, q), float(flat(q) + h * .45)), (float(l), w, h), "wood", True, (float(rng.uniform(-3, 3)), float(rng.uniform(-3, 3)), float(rng.uniform(0, 180)))))
    for i in range(D["blocks"]):
        q = spot(.24, .5); half = rng.random() < .5; parts.append(Part("loose_block", "box", (*map(float, q), float(flat(q) + .080)), (.194 if half else .397, .194, .194), "cmu", True, (float(rng.uniform(-4, 4)), float(rng.uniform(-4, 4)), float(rng.uniform(0, 180)))))
    for i in range(25):  # loose rocks: obstacles on the ground; many lie near the walls
        a = .06 + .12 * rng.random() ** 2; s = np.array([a, a * rng.uniform(.65, .95), a * rng.uniform(.5, .75)]); q = spot(a / 2, .02 if i % 2 else .5); parts.append(Part("rock", "rock", (*map(float, q), float(flat(q) + s[2] * .22)), tuple(map(float, s)), "stone", True, (float(rng.uniform(-15, 15)), float(rng.uniform(-15, 15)), float(rng.uniform(0, 360)))))
    for i in range(14):
        q = spot(.03, .02); parts.append(Part("chip", "rock", (*map(float, q), float(flat(q) + .005)), tuple(map(float, rng.uniform(.02, .045, 3) * [1, .8, .5])), "cmu", False, (0., 0., float(rng.uniform(0, 360)))))


def finish(c, parts):
    parts, lift = _frame(c, parts); _services(c, parts, lift); old = []
    if c.get("rough"):
        from scene import rough

        old = rough.parts(c, parts)
    _litter(c, parts); keep = [(np.array(p.bounds()[0]) - .25, np.array(p.bounds()[1]) + .25) for p in old if p.kind == "pier_core"]
    return [p for p in parts if not old or p.kind not in ("offcut", "loose_block", "rock", "chip") or not any((a[:2] < p.center[:2]).all() and (b[:2] > p.center[:2]).all() for a, b in keep)] + old if old else parts
