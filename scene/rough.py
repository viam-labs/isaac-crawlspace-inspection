"""Rough ground: trenches, mounds, divots and a washout; with rough: 2 also an old foundation wall across the space, partly torn down, and another floor level behind it.
Everything follows from the seed in house.yaml."""
import numpy as np
from scipy import ndimage

IN = .0254


def _hill(d, half, side):
    """1 inside half, falling to 0 over `side` metres."""
    t = np.clip((half + side - d) / side, 0, 1); return t * t * (3 - 2 * t)


def features(c):
    """[{kind, ...}] in metres. Kept clear of the doors; piers may stand beside a trench but not in it."""
    from scene import real

    rng = real.stream(c, "rough"); hx, hy, bt = c["length"] * IN / 2, c["width"] * IN / 2, c["block"]["t"] * IN; doors = [np.array(p, float) for p in real._doors(c)]; piers = [np.array(p) for p, _ in real._fixed(c)[0]]; out = []
    if c["rough"] == 2:
        S = [np.array(q["at"]) for q in real.sites(c)]; X = [x for x in (2.12, -2.12, 0., -4.24) if min(abs(x - d[0]) for d in doors) > 2.2]; x = max(X, key=lambda x: min(min(abs(q[0] - x) for q in S), .6) + .1 * rng.random())
        yc = float(rng.choice([-1, 1]) * rng.uniform(1.5, 2.4)); out.append(dict(kind="old_wall", x=float(x), y=yc, half=float(rng.uniform(.80, .95)), level=float(rng.choice([-1, 1]) * rng.uniform(.06, .10))))
    wx = out[0]["x"] if out else None; clear = lambda q, d: min(np.linalg.norm(q - p) for p in doors) > d and (wx is None or abs(q[0] - wx) > .9)

    def spot(edge, door, pier, tries=4000):
        for _ in range(tries):
            q = rng.uniform([-hx + edge, -hy + edge], [hx - edge, hy - edge])
            if clear(q, door) and min(np.linalg.norm(q - p) for p in piers) > pier and all(np.linalg.norm(q - np.array(o["at"])) > o["r"] + .4 for o in out if "at" in o):
                return q
        raise RuntimeError("no room for a rough feature")
    side = -1 if doors[1][1] > 0 else 1  # the long wall without a door
    n = rng.uniform(2.6, 4.0); a = rng.uniform(-hx + 1.2, hx - 1.2 - n)
    if wx is not None:  # keep the trench on one side of the old wall
        lo, hi = max(((-hx + 1., wx - 1.), (wx + 1., hx - 1.)), key=lambda r: r[1] - r[0]); n = min(n, hi - lo - .2); a = rng.uniform(lo, hi - n)
    out.append(dict(kind="footing_trench", x0=float(a), x1=float(a + n), y=float(side * (hy - bt - .52)), half=float(rng.uniform(.16, .24)), depth=float(rng.uniform(.17, .25)), side=.05, spoil=float(-side * .42)))
    y0 = float(rng.choice([-1, 1]) * rng.uniform(2.0, 2.8)); out.append(dict(kind="drain_trench", y=y0, bend=float(rng.uniform(.15, .35)), f=float(rng.uniform(.5, .9)), ph=float(rng.uniform(0, 6.3)), x0=float(rng.uniform(-hx + 2.4, -2.)), x1=float(rng.uniform(1., hx - 2.6)), half=float(rng.uniform(.06, .10)), depth=float(rng.uniform(.10, .15)), side=float(rng.uniform(.18, .24))))
    e = -side if rng.random() < .5 else side; s = next(v for v in (rng.uniform(-hx + 1.5, hx - 1.5) for _ in range(999)) if clear(np.array([v, e * hy]), 2.2) and (e != side or not a - .9 < v < a + n + .9)); out.append(dict(kind="washout", at=[float(s), float(e * (hy - bt - .12))], r=float(rng.uniform(.45, .65)), depth=float(rng.uniform(.14, .20))))
    for _ in range(4):
        q = spot(1.0, 1.9, .55); out.append(dict(kind="mound", at=q.tolist(), r=float(rng.uniform(.28, .42)), h=float(rng.uniform(.08, .15)), squash=float(rng.uniform(.6, 1.)), yaw=float(rng.uniform(0, 3.14))))
    for _ in range(14):
        q = spot(.45, 1.5, .42); r = rng.uniform(.07, .22); out.append(dict(kind="divot", at=q.tolist(), r=float(r), depth=float(min(rng.uniform(.03, .10), .55 * r))))
    return out


def shape(c, X, Y, z):
    """The ground with the rough features carved in."""
    from scene.real import _smooth, stream

    rng = stream(c, "rough_edges"); wob = _smooth(rng, X, Y, .25); fine = _smooth(rng, X, Y, .08); hx = c["length"] * IN / 2; hy = c["width"] * IN / 2; inside = (np.abs(X) < hx - .1) & (np.abs(Y) < hy - .1); z = z.copy()
    for q in features(c):
        k = q["kind"]
        if k == "old_wall":
            t = np.clip((X - q["x"]) / 1.0 + .5, 0, 1); z += np.where(inside, q["level"] * t * t * (3 - 2 * t), 0)
        elif k == "footing_trench":
            d = np.maximum(np.abs(Y - q["y"]) - q["half"], np.maximum(q["x0"] - X, X - q["x1"]) * .35) + .012 * wob + .006 * fine; z -= q["depth"] * _hill(d, 0, q["side"]) * (1 + .06 * wob)
            e = np.abs(Y - q["y"] - q["spoil"]); z += .08 * np.exp(-(e / .13) ** 2) * np.clip(np.minimum(X - q["x0"], q["x1"] - X) / .3, 0, 1) * (1 + .25 * wob).clip(.3, 1.7)  # the soil that came out of it
        elif k == "drain_trench":
            d = np.maximum(np.abs(Y - q["y"] - q["bend"] * np.sin(q["f"] * X + q["ph"])) - q["half"], np.maximum(q["x0"] - X, X - q["x1"]) * .5) + .02 * wob; z -= q["depth"] * _hill(d, 0, q["side"])
        elif k == "washout":
            z -= np.where(inside, q["depth"] * np.exp(-(np.hypot((X - q["at"][0]) / 1.5, Y - q["at"][1]) / q["r"]) ** 4) * (1 + .1 * wob), 0)
        elif k == "mound":
            u, v = X - q["at"][0], Y - q["at"][1]; cs, sn = np.cos(q["yaw"]), np.sin(q["yaw"]); z += q["h"] * np.exp(-((u * cs + v * sn) ** 2 + ((v * cs - u * sn) / q["squash"]) ** 2) / (2 * (q["r"] * .75) ** 2)) * (1 + .08 * wob)
        elif k == "divot":
            z -= q["depth"] * np.exp(-(np.hypot(X - q["at"][0], Y - q["at"][1]) / q["r"]) ** 3)
    return z


def parts(c, have):
    """The old foundation wall in running bond with a broken, stepped opening, and its rubble. Blocks where a pipe or duct passes are left out."""
    from scene.house import Part, ground_height
    from scene.real import stream

    w = next((q for q in features(c) if q["kind"] == "old_wall"), None)
    if w is None:
        return []
    rng = stream(c, "old_wall"); B = c["block"]; bl, bh, bt, mo = (B[k] * IN for k in ("l", "h", "t", "mortar")); hy = c["width"] * IN / 2 - bt; out = []
    hard = [p.bounds() for p in have if p.kind not in ("cmu", "stem_wall_core", "footing", "subfloor") and p.bounds()[0][2] < 3 * bh]; low = min(0., w["level"]) - .12
    out.append(Part("footing", "box", (w["x"], 0., low - .05), (.40, 2 * hy, .14), "concrete", True))
    for k in range(-1, 3):
        s = -hy - (bl / 2 if k % 2 else 0); wide = w["half"] + .20 * max(k, 0) + rng.uniform(0, .10)
        while s < hy:
            y0, y1 = max(s, -hy), min(s + bl, hy); s += bl; m = (y0 + y1) / 2; off = abs(m - w["y"])
            if y1 - y0 < .05 or (k >= 0 and off < wide) or (k < 0 and w["level"] < 0 and off < w["half"] + .25) or (k == 2 and off < wide + 1.6 and rng.random() < .45):
                continue
            lo, hi = np.array([w["x"] - bt / 2, y0, k * bh]) - .015, np.array([w["x"] + bt / 2, y1, (k + 1) * bh]) + .015
            if any((a < hi).all() and (b > lo).all() for a, b in hard):
                continue
            lean = 0. if off > wide + .5 else float(rng.normal(0, 1.6)); c0 = (w["x"] + (float(rng.normal(0, .010)) if lean else 0.), m, (k + .5) * bh)
            out += [Part("cmu", "box", c0, (bt, y1 - y0 - mo, bh - mo), "cmu", False, (0., lean, lean)), Part("pier_core", "box", c0, (bt - .012, y1 - y0, bh), "mortar", True, (0., lean, lean))]
    put = []
    for i in range(22):  # rubble on both sides, a lane of 0.95 m through the middle of the opening stays free
        for _ in range(400):
            y, x = w["y"] + rng.normal(0, .95), w["x"] + rng.choice([-1, 1]) * abs(rng.normal(.10, .45)); r = .22 if i < 9 else .09
            if abs(y) < hy - .3 and abs(y - w["y"]) > .475 + r and (abs(x - w["x"]) > bt / 2 + r or abs(y - w["y"]) < w["half"] - r) and all(np.hypot(x - a, y - b) > .75 * (r + q) for a, b, q in put) and not any(a[0] - r < x < b[0] + r and a[1] - r < y < b[1] + r for a, b in hard):
                break
        else:
            continue
        put.append((x, y, r)); g = float(ground_height(c, x, y))
        if i < 9:
            half = rng.random() < .55; out.append(Part("loose_block", "box", (float(x), float(y), g + float(rng.uniform(.04, .09))), (.194 if half else .397, .194, .194), "cmu", True, (float(rng.uniform(-28, 28)), float(rng.uniform(-28, 28)), float(rng.uniform(0, 180)))))
        else:
            s = rng.uniform(.06, .15) * np.array([1, rng.uniform(.6, .95), rng.uniform(.45, .75)]); out.append(Part("rock", "rock", (float(x), float(y), g + float(s[2]) * .25), tuple(map(float, s)), "stone", True, (float(rng.uniform(-20, 20)), float(rng.uniform(-20, 20)), float(rng.uniform(0, 360)))))
    return out


STEEP = dict(slope=30., step=.08)


def steep(ground, cell):
    """Banks and edges: steeper than 30 degrees over 15 cm, or a stair of 8 cm. Nothing is placed there."""
    k = max(1, round(.075 / cell)); g = ndimage.gaussian_filter(ground, .5); a = np.zeros(g.shape, bool)
    for ax in (0, 1):
        d = np.abs(np.roll(g, -k, ax) - np.roll(g, k, ax)) / (2 * k * cell); a |= d > np.tan(np.radians(STEEP["slope"])); e = np.abs(np.roll(ground, -1, ax) - ground) > STEEP["step"]; a |= e | np.roll(e, 1, ax)
    return a
