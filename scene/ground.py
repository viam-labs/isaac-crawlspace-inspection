"""Plan view of the finished space on a 5 cm grid: ground height, what is inside the walls, and the open ground that no part stands on."""
import numpy as np
from scipy import ndimage

from scene import house, real, rough

CELL, HEADROOM, STEP, CLEAR = .05, .35, .04, .30  # metres; CLEAR: distance to the nearest part


class Ground:
    def __init__(self, c, parts=None, margin=2.0):
        self.c = c; hx, hy = c["length"] * house.IN / 2, c["width"] * house.IN / 2; self.half = np.array([hx, hy]); self.origin = -(self.half + margin); n = np.ceil(2 * (self.half + margin) / CELL).astype(int)
        self.x, self.y = (self.origin[k] + (np.arange(n[k]) + .5) * CELL for k in (0, 1)); X, Y = np.meshgrid(self.x, self.y, indexing="ij"); self.height = house.ground_height(c, X, Y); taken = np.zeros(X.shape, bool)
        for p in parts if parts is not None else house.build(c):
            if p.collide:
                lo, hi = p.bounds(); m = (X > lo[0] - CELL / 2) & (X < hi[0] + CELL / 2) & (Y > lo[1] - CELL / 2) & (Y < hi[1] + CELL / 2); taken |= m & (lo[2] < self.height + HEADROOM) & (hi[2] > self.height + STEP)
        self.taken = taken | real.keep_out(c, X, Y) | (rough.steep(self.height, CELL) if c.get("rough") else False)
        bt = c["block"]["t"] * house.IN; self.inside = (abs(X) < hx - bt) & (abs(Y) < hy - bt); room = ndimage.distance_transform_edt(~self.taken) * CELL > CLEAR; lab, _ = ndimage.label(room & self.inside)
        self.open = lab == np.bincount(lab[lab > 0]).argmax()  # one connected space

    def cell(self, xy):
        return tuple(((np.asarray(xy) - self.origin) / CELL).astype(int))


def measure(c, parts, path):
    """What score/score.py measures a scan against: points on the inner face of the foundation wall in half-metre pieces, and every cell of open ground with its height."""
    t = Ground(c, parts); bt, top = c["block"]["t"] * house.IN, c["courses"] * c["block"]["h"] * house.IN; op = house.openings(c); P, piece, names, at = [], [], [], []
    hard = [p.bounds() for p in parts if p.collide and p.kind not in ("stem_wall_core", "footing")]
    for name, ax, sg in (("west", 0, -1), ("east", 0, 1), ("south", 1, -1), ("north", 1, 1)):
        h, H = t.half[ax] - bt, t.half[1 - ax] - bt; s, z = (v.ravel() for v in np.meshgrid(np.arange(-H + .025, H, .05), np.arange(.025, top, .05), indexing="ij")); Q = np.zeros((len(s), 3)); Q[:, ax], Q[:, 1 - ax], Q[:, 2] = sg * h, s, z
        front = Q.copy(); front[:, ax] -= sg * .02; ok = z > house.ground_height(c, front[:, 0], front[:, 1]) + .01
        for a, b, lo, hi, _ in op[name]:
            ok &= ~((s > a) & (s < b) & (z > lo) & (z < hi))
        for lo, hi in hard:  # covered by something that stands against the wall
            ok &= ~((front > lo) & (front < hi)).all(1)
        n = max(1, round(2 * H / .5)); b = ((s + H) / (2 * H) * n).astype(int).clip(0, n - 1)
        for i in range(n):
            k = ok & (b == i)
            if k.sum() >= 10:  # not the doorway
                q = np.zeros(2); q[ax], q[1 - ax] = sg * h, -H + (i + .5) * 2 * H / n; P.append(Q[k]); piece.append(np.full(k.sum(), len(names))); names.append(name); at.append(q)
    X, Y = np.meshgrid(t.x, t.y, indexing="ij"); floor = t.inside.copy()
    for p in parts:
        lo, hi = p.bounds()
        if p.collide and max(p.size) > .1:
            floor &= ~((X > lo[0] - CELL / 2) & (X < hi[0] + CELL / 2) & (Y > lo[1] - CELL / 2) & (Y < hi[1] + CELL / 2) & (lo[2] < t.height + .04) & (hi[2] > t.height + .04))
    np.savez_compressed(path, wall=np.concatenate(P).astype(np.float32), piece=np.concatenate(piece).astype(np.int16), piece_wall=np.array(names), piece_at=np.array(at, np.float32), inner=(t.half - bt).astype(np.float32),
                        origin=t.origin.astype(np.float32), cell=np.float32(CELL), floor=floor, height=t.height.astype(np.float32))
    return len(names), float(floor.sum() * CELL ** 2)
