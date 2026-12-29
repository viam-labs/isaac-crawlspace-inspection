"""Does every placed item lie on its surface, apart from the others, where a camera in the open space can see it? Measured on the finished meshes, not on the numbers used to place them."""
import numpy as np
from pxr import Usd, UsdGeom

from scene import house
from scene.ground import Ground
from scene.issues import CONFUSED, ISSUES
from scene.looks import turn

ON_GROUND = ("rat", "snake", "puddle", "pipe_leak", "garden_hose", "coiled_cable", "work_glove_rag", "mud_tubes")
PAINTED = {"damp_block": 400, "dark_dirt": 400, "mould": 100, "rotted_joist": 400, "wood_knots": 20, "scorched_joist": 200, "hot_cable": 60}  # cm2 that must differ plainly from the surface around them
GAP, APART, SEEN = .015, 1.3, 2.5


def points(stage, paths):
    out = []; X = UsdGeom.XformCache()
    for r in paths:
        for p in Usd.PrimRange(stage.GetPrimAtPath(r)):
            if p.IsA(UsdGeom.Mesh):
                M = np.array(X.GetLocalToWorldTransform(p)); P = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(), float); out.append(P @ M[:3, :3] + M[3, :3])
    return np.concatenate(out)


def to_box(P, p):
    """Distance of points to the surface of a box part, with its tilt."""
    q = np.abs((P - np.array(p.center)) @ turn(p.rpy)) - np.array(p.size) / 2; return np.abs(np.linalg.norm(q.clip(0), axis=1) + q.max(1).clip(None, 0))


def sees(a, b, parts):
    """Straight view from a to b, ignoring what lies within 6 cm of b."""
    a, b = np.asarray(a, float), np.asarray(b, float); n = np.linalg.norm(b - a); t = np.linspace(0, 1 - .06 / n, int(n / .02)); S = a + t[:, None] * (b - a)
    for p in parts:
        lo, hi = p.bounds()
        if ((S > lo) & (S < hi)).all(1).any() and (np.abs((S - np.array(p.center)) @ turn(p.rpy)) < np.array(p.size) / 2).all(1).any():
            return False
    return True


def check_placed(layer, c, parts, found, prims, shown):
    st = Usd.Stage.Open(str(layer)); H = lambda P: house.ground_height(c, P[:, 0], P[:, 1]); t = Ground(c, parts); cells = np.argwhere(t.open); free = np.c_[t.x[cells[:, 0]], t.y[cells[:, 1]]]; bad, lines = [], []
    solid = [p for p in parts if p.shape == "box"]; hard = [p for p in parts if p.collide]
    for q in found:
        k = q["item"]; at = np.array(q["at"]); P = points(st, prims[k]) if prims[k] else None
        if k in PAINTED and (shown[k] or 0) < PAINTED[k]:
            bad.append(f"{k}: only {shown[k] or 0:.0f} cm2 of it can be made out")
        if P is None:  # painted into the surface itself
            gap = 0. if k in PAINTED else np.inf
        elif k in ON_GROUND:
            d = P[:, 2] - H(P); cell = np.round(P[:, :2] / .04).astype(int); _, i = np.unique(cell, axis=0, return_inverse=True); i = i.ravel(); low = np.full(i.max() + 1, np.inf); np.minimum.at(low, i, d); gap = float(np.median(low)) if k not in ("rat", "garden_hose", "work_glove_rag", "mud_tubes") else float(low.min())
            if k in ("rat", "garden_hose"):  # feet and coil: several places must touch, and nothing may be buried
                gap = float(np.percentile(low, 15))
        else:
            near = [p for p in solid if (np.array(p.bounds()[0]) - .1 < P.max(0)).all() and (np.array(p.bounds()[1]) + .1 > P.min(0)).all()]; D = np.min([to_box(P, p) for p in near], axis=0); gap = float(D.min() if k == "wasp_nest" else np.percentile(D, 90))
        if abs(gap) > GAP:
            bad.append(f"{k}: {100 * gap:.1f} cm from its surface")
        ends = np.array(q["line"]) if "line" in q else at[None]
        for o in found:
            if o is not q and (ISSUES.get(o["item"], o["item"]) in CONFUSED[k]):
                d = min(np.linalg.norm(e[:2] - np.array(o["at"])[:2]) for e in np.linspace(ends[0], ends[-1], 9))
                if d < APART:
                    bad.append(f"{k} and {o['item']}: only {d:.2f} m apart")
        r = np.linalg.norm(free - at[:2], axis=1); near = free[(r > .4) & (r < SEEN)]; near = near[np.random.default_rng(0).permutation(len(near))[:80]]; aim = at + .02 * np.array(q["normal"]); n = sum(sees([*v, float(house.ground_height(c, *v)) + z], aim, hard) for v in near for z in (.25,)) if len(near) else 0
        if n < 3:
            bad.append(f"{k}: seen from {n} of {len(near)} places")
        lines.append(f"  {k:15s} {100 * gap:5.1f} cm from its surface, seen from {n} of {len(near)} places" + (f", {shown[k]:.0f} cm2 marked" if shown[k] else ""))
    if bad:
        raise SystemExit("\n".join(lines) + "\nPLACEMENT CHECK FAILED\n" + "\n".join(bad))
    return lines
