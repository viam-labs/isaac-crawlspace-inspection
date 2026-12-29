"""Crawlspace layout as plain records (no USD), so it can be checked without a simulator. Metres."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

IN = 0.0254
CONFIG = Path(__file__).resolve().parent.parent / "house.yaml"


@dataclass
class Part:
    kind: str  # semantic class
    shape: str  # box | cyl (axis = local z, size = (diameter, diameter, length)) | rock (ellipsoid, size = full axes)
    center: tuple
    size: tuple
    material: str
    collide: bool = True
    rpy: tuple = (0.0, 0.0, 0.0)  # degrees

    def bounds(self):
        c, h = np.array(self.center), np.array(self.size) / 2
        r, p, y = np.radians(self.rpy)
        cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
        m = (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
             @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))
        e = np.abs(m) @ h
        return c - e, c + e


def load(path=CONFIG, **over):
    """The house as house.yaml describes it. over: other values for a test, for example seed=7."""
    c = {**yaml.safe_load(Path(path).read_text()), **over}; c["ground"]["seed"] = c["debris"]["seed"] = c["seed"]; return c


def walls(c):
    """name -> (axis along the wall, fixed centre coordinate, half length along). Long walls own the corners."""
    hl, hw, t = c["length"] * IN / 2, c["width"] * IN / 2, c["block"]["t"] * IN
    return {"south": (0, -hw + t / 2, hl), "north": (0, hw - t / 2, hl), "west": (1, -hl + t / 2, hw - t),
            "east": (1, hl - t / 2, hw - t)}


def vent_positions(c):
    """wall -> centres along the wall, moved off doors and the girder pockets."""
    v, out = c["vents"], {}
    for name, (_, _, half) in walls(c).items():
        n = v["count_long"] if name in ("south", "north") else v["count_short"]
        e = half - v["corner"] * IN
        keep = [(d["pos"] * IN, (d["w"] / 2 + v["w"] / 2 + 8) * IN) for d in c["doors"].values() if d["wall"] == name]
        if name in ("west", "east"):
            keep.append((0.0, 16 * IN))
        out[name] = [p for p in np.linspace(-e, e, n) if all(abs(p - k) > g for k, g in keep)]
    return out


def openings(c):
    """wall -> [(along lo, along hi, z lo, z hi, what)]"""
    top = c["courses"] * c["block"]["h"] * IN
    out = {n: [] for n in walls(c)}
    for name, d in c["doors"].items():
        p, w = d["pos"] * IN, d["w"] * IN / 2
        out[d["wall"]].append((p - w, p + w, -1.0, d["h"] * IN, "door_" + name))
    for name, ps in vent_positions(c).items():
        w = c["vents"]["w"] * IN / 2
        out[name] += [(p - w, p + w, top - c["vents"]["h"] * IN, top, "vent") for p in ps]
    g = (c["girder"]["plies"] * 1.5 / 2 + 0.5) * IN
    for n in ("west", "east"):
        out[n].append((-g, g, top - c["block"]["h"] * IN, top, "pocket"))
    return out


def door_clear_width(c, name):
    return (c["doors"][name]["w"] - 2 * c["door_frame"]["t"]) * IN


def _cut(lo, hi, holes):
    spans = [(lo, hi)]
    for a, b in holes:
        spans = [s for x, y in spans for s in ((x, min(y, a)), (max(x, b), y)) if s[1] - s[0] > 1e-4]
    return spans


def build(c):
    parts = []

    def box(kind, center, size, mat, collide=True, rpy=(0, 0, 0)):
        parts.append(Part(kind, "box", tuple(map(float, center)), tuple(map(float, size)), mat, collide, rpy))

    def cyl(kind, a, b, dia, mat, collide=True):
        a, b = np.array(a, float), np.array(b, float); d = b - a; n = np.linalg.norm(d)
        pitch, yaw = np.degrees(np.arccos(d[2] / n)), np.degrees(np.arctan2(d[1], d[0]))
        parts.append(Part(kind, "cyl", tuple((a + b) / 2), (dia, dia, n), mat, collide, (0, float(pitch), float(yaw))))

    def along(axis, s, fixed, z):
        return (s, fixed, z) if axis == 0 else (fixed, s, z)

    def dims(axis, length, thick, h):
        return (length, thick, h) if axis == 0 else (thick, length, h)

    B, L, Wd = c["block"], c["length"] * IN, c["width"] * IN
    bl, bh, bt, mo = (B[k] * IN for k in ("l", "h", "t", "mortar"))
    top, W, O = c["courses"] * bh, walls(c), openings(c)
    ft = c["footing"]
    # stem wall: visible blocks per course in running bond, over a slightly recessed mortar core that also collides
    for name, (ax, fixed, half) in W.items():
        fl = 2 * half
        box("footing", along(ax, 0, fixed, (ft["top"] - ft["h"] / 2) * IN), dims(ax, fl, ft["w"] * IN, ft["h"] * IN), "concrete")
        for k in range(-1, c["courses"]):  # course -1 is below grade
            z0 = k * bh
            holes = [(a, b) for a, b, lo, hi, _ in O[name] if lo < z0 + bh - 1e-3 and hi > z0 + 1e-3 and k >= 0]
            for a, b in _cut(-half, half, holes):
                # the core stops short of the outside corners so that only block shows there
                ca, cb = a + 0.01 * (ax == 0 and a == -half), b - 0.01 * (ax == 0 and b == half)
                box("stem_wall_core", along(ax, (ca + cb) / 2, fixed, z0 + bh / 2), dims(ax, cb - ca, bt - 0.008, bh), "mortar")
                if k < 0:
                    continue
                s = -half - (bl / 2 if k % 2 else 0)
                while s < half:
                    x0, x1 = max(s, a), min(s + bl, b); s += bl
                    if x1 - x0 > 0.03:
                        g0, g1 = x0 + mo / 2 * (x0 > a), x1 - mo / 2 * (x1 < b)  # no joint at a corner or opening
                        box("cmu", along(ax, (g0 + g1) / 2, fixed, z0 + bh / 2), dims(ax, g1 - g0, bt, bh - mo), "cmu", False)
    # sill plate with anchor bolts, broken at the girder pockets
    sw, sh = c["sill"]["w"] * IN, c["sill"]["h"] * IN
    for name, (ax, fixed, half) in W.items():
        sign = np.sign(fixed); f = fixed + sign * (bt - sw) / 2
        h2 = half if ax == 0 else half + (bt - sw)
        holes = [(a, b) for a, b, _, _, w in O[name] if w == "pocket"]
        for a, b in _cut(-h2, h2, holes):
            n = max(1, int(np.ceil((b - a) / (c["sill"]["piece"] * IN)))); e = np.linspace(a, b, n + 1)
            box("termite_shield", along(ax, (a + b) / 2, f, top + 0.0005), dims(ax, b - a, sw + 0.03, 0.001), "metal", False)
            for p, q in zip(e[:-1], e[1:]):
                box("sill_plate", along(ax, (p + q) / 2, f, top + sh / 2), dims(ax, q - p - 0.002, sw, sh), "pt_wood")
                end = c["anchor_bolts"]["end"] * IN
                k = max(2, int(np.ceil((q - p - 2 * end) / (c["anchor_bolts"]["spacing"] * IN))) + 1)
                for s in np.linspace(p + end, q - end, k):
                    x, y, _ = along(ax, s, f, 0)
                    inner = 0.03  # nut sits toward the inside edge, clear of the rim joist
                    x, y = (x, y - sign * inner) if ax == 0 else (x - sign * inner, y)
                    box("anchor_washer", (x, y, top + sh + 0.003), (0.05, 0.05, 0.006), "metal", False)
                    cyl("anchor_bolt", (x, y, top + sh), (x, y, top + sh + 0.04), 0.0127, "metal", False)
    # floor framing
    J = c["joist"]; jt, jh = J["t"] * IN, J["h"] * IN; z0 = top + sh; zj = z0 + jh / 2
    g_w = c["girder"]["plies"] * 1.5 * IN; gh = c["girder"]["h"] * IN
    for s in (-1, 1):
        box("rim_joist", (0, s * (Wd / 2 - jt / 2), zj), (L, jt, jh), "wood")
        box("rim_joist", (s * (L / 2 - jt / 2), 0, zj), (jt, Wd - 2 * jt, jh), "wood")
    xs = np.arange(-L / 2 + J["spacing"] * IN, L / 2 - 4 * IN, J["spacing"] * IN)
    span = Wd / 2 - jt
    for i, x in enumerate(xs):
        for s in (-1, 1):
            box("joist", (x, s * span / 2, zj), (jt, span - 0.002, jh), "wood")
    edges = np.concatenate([[-L / 2 + jt / 2], xs, [L / 2 - jt / 2]])
    for a, b in zip(edges[:-1], edges[1:]):
        for s in (-1, 1):
            box("blocking", ((a + b) / 2, s * Wd / 4, zj), (b - a - jt - 0.001, jt, jh), "wood", False)
            if c["insulated"]:
                box("insulation", ((a + b) / 2, s * Wd / 4, z0 + jh * 0.6), (b - a - jt, Wd / 2 - 0.4, jh * 0.7), "insulation", False)
    gl = L - 2 * bt + 2 * 4 * IN  # 4 in bearing in each pocket
    for p in range(c["girder"]["plies"]):
        y = (p - (c["girder"]["plies"] - 1) / 2) * 1.5 * IN
        box("girder", (0, y, z0 - gh / 2), (gl, 1.5 * IN - 0.001, gh), "wood")
    P = c["piers"]; ps = P["size"] * IN; ptop = P["courses"] * bh; g_bot = z0 - gh
    n = int(round((L - 2 * bt) / (P["spacing"] * IN)))
    for x in np.linspace(-L / 2 + bt, L / 2 - bt, n + 1)[1:-1]:
        box("pier_pad", (x, 0, -0.13), (0.61, 0.61, 0.25), "concrete")
        box("pier_core", (x, 0, (ptop - bh) / 2), (ps - 0.02, ps - 0.02, ptop + bh), "mortar")
        for k in range(P["courses"]):
            for s in (-1, 1):
                o = (0, s * ps / 4) if k % 2 else (s * ps / 4, 0); d = (ps, ps / 2 - mo) if k % 2 else (ps / 2 - mo, ps)
                box("cmu", (x + o[0], o[1], (k + .5) * bh), (d[0], d[1], bh - mo), "cmu", False)
        box("shim", (x, 0, (ptop + g_bot) / 2), (0.2, g_w, g_bot - ptop), "metal")
    st = c["subfloor"]["t"] * IN; sx, sy = (v * IN for v in c["subfloor"]["sheet"]); zs = z0 + jh + st / 2
    r = 0
    for y in np.arange(-Wd / 2, Wd / 2 - 1e-6, sy):
        x = -L / 2 - (sx / 2 if r % 2 else 0); r += 1
        while x < L / 2 - 1e-6:
            a, b, y1 = max(x, -L / 2), min(x + sx, L / 2), min(y + sy, Wd / 2); x += sx
            box("subfloor", ((a + b) / 2, (y + y1) / 2, zs), (b - a - 0.003, y1 - y - 0.003, st), "osb")
    for s in (-1, 1):  # siding shell, so that the outside reads as a house and no light comes in from above
        box("siding", (0, s * (Wd / 2 + 0.01), z0 + 1.35), (L + 0.04, 0.02, 2.7), "siding")
        box("siding", (s * (L / 2 + 0.01), 0, z0 + 1.35), (0.02, Wd, 2.7), "siding")
    box("house_top", (0, 0, z0 + 2.72), (L + 0.6, Wd + 0.6, 0.04), "siding")
    # access doors: PT frame at the opening, threshold bedded in dirt, plywood panel standing open outside
    fr = c["door_frame"]; ftk = fr["t"] * IN
    for name, d in c["doors"].items():
        ax, fixed, _ = W[d["wall"]]; p, w, h = d["pos"] * IN, d["w"] * IN, d["h"] * IN; out = np.sign(fixed)
        for s in (-1, 1):
            box("door_frame", along(ax, p + s * (w - ftk) / 2, fixed, h / 2), dims(ax, ftk, bt, h), "pt_wood")
        box("door_frame", along(ax, p, fixed, h - ftk / 2), dims(ax, w - 2 * ftk, bt, ftk), "pt_wood")
        tp = fr["threshold_proud"] * IN
        box("door_threshold", along(ax, p, fixed, tp - ftk / 2), dims(ax, w - 2 * ftk, bt, ftk), "pt_wood")
        hinge = p + w / 2 + 0.02  # panel swung 90 degrees, perpendicular to the wall
        box("door_panel", along(ax, hinge, fixed + out * (bt / 2 + 0.03 + w / 2), h / 2 + 0.03),
            dims(ax, 0.018, w - 0.02, h - 0.02), "plywood")
    for name, ps_ in vent_positions(c).items():
        ax, fixed, _ = W[name]; vw, vh = c["vents"]["w"] * IN, c["vents"]["h"] * IN; zc = top - vh / 2
        for i in range(6):
            for q in ps_:
                box("vent_louver", along(ax, q, fixed + np.sign(fixed) * 0.08, zc - vh / 2 + (i + .5) * vh / 6),
                    dims(ax, vw - 0.005, 0.02, 0.008), "metal", i in (0, 5))
    from scene import real

    return real.finish(c, parts)


def ground_height(c, x, y):
    """Height of the dirt, vectorised; level at both doors."""
    from scene import real

    return real.ground_height(c, x, y)
