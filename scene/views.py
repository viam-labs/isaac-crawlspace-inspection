"""Choose the camera views of the scripted tour (scripts/views.json): positions in the open space from which, together, every measured piece of wall and patch of ground is in sight.

    python -m scene.views

It works from the layout only. It is a check that the scene can be scanned completely, not a way to do the inspection: it knows the house beforehand."""
import argparse
import json
from pathlib import Path

import numpy as np

from scene import house
from scene.ground import Ground
from scene.looks import turn

FOV, ASPECT = np.radians(80.), 9 / 16  # the inspection camera in machine.json
UP, NEAR, FAR, GRAZE, SPACING, ROOM, TWICE = .42, .25, 2.6, .11, .35, .12, 2  # m above the ground; m to a target; least sine of the angle to its surface; m between positions; m free around the camera; times each target should be seen


class Space:
    """What blocks the view: every solid part as a tilted box, and the ground."""

    def __init__(self, c, parts):
        self.c, self.t = c, Ground(c, parts); hard = [p for p in parts if p.collide and p.kind not in ("stem_wall_core", "footing")]
        self.C, self.H, self.R = np.array([p.center for p in hard], float), np.array([p.size for p in hard], float) / 2, np.array([turn(p.rpy) for p in hard]); self.reach = np.linalg.norm(self.H, axis=1)

    def ground(self, X, Y):
        i, j = (np.clip(((v - o) / .05).astype(int), 0, n - 1) for v, o, n in zip((X, Y), self.t.origin, self.t.height.shape)); return self.t.height[i, j]

    def free(self, e, room=ROOM):
        q = np.abs(np.einsum("bij,bi->bj", self.R, e - self.C)) - self.H; return bool((np.linalg.norm(q.clip(0), axis=1) > room).all())

    def seen(self, e, T):
        """Which targets have a clear line from e, ignoring the last 3 cm."""
        d = T - e; n = np.linalg.norm(d, axis=1); ok = np.ones(len(T), bool); s = np.linspace(.05, .95, 24)[:, None, None]; S = e + s * d; ok &= (S[..., 2] > self.ground(S[..., 0], S[..., 1]) - .005).all(0); end = 1 - .03 / n
        for b in np.flatnonzero(np.linalg.norm(self.C - e, axis=1) < self.reach + FAR):
            a, v = (e - self.C[b]) @ self.R[b], d[ok] @ self.R[b]; v = np.where(np.abs(v) < 1e-9, 1e-9, v); t0, t1 = (-self.H[b] - a) / v, (self.H[b] - a) / v; lo, hi = np.minimum(t0, t1).max(1), np.maximum(t0, t1).min(1); k = np.flatnonzero(ok); ok[k[(lo < hi) & (hi > 0) & (lo < end[k])]] = False
        return ok


def pose(yaw, pitch):
    """Quaternion (w, x, y, z) of a mount that looks along its +x axis; pitch > 0 looks down."""
    a, b = yaw / 2, pitch / 2; return [float(v) for v in (np.cos(a) * np.cos(b), -np.sin(a) * np.sin(b), np.cos(a) * np.sin(b), np.sin(a) * np.cos(b))]


def axes(yaw, pitch):
    f = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]); r = np.array([np.sin(yaw), -np.cos(yaw), 0]); return f, r, np.cross(r, f)


def targets(space):
    """Every other ground cell each way and every second wall point, with the direction they face."""
    m = space["floor"].copy(); m[1::2] = False; m[:, 1::2] = False; ij = np.argwhere(m); G = np.c_[space["origin"] + (ij + .5) * float(space["cell"]), space["height"][m]].astype(float); W = space["wall"][::2].astype(float); face = {"west": (1, 0, 0), "east": (-1, 0, 0), "south": (0, 1, 0), "north": (0, -1, 0)}
    N = np.array([face[str(space["piece_wall"][k])] for k in space["piece"][::2]], float); return np.r_[G, W], np.r_[np.tile([0., 0, 1], (len(G), 1)), N], len(G)


def plan(limit=400):
    c = house.load(); parts = house.build(c); S = Space(c, parts); T, N, ng = targets(np.load("truth/space.npz")); cells = np.argwhere(S.t.open); rng = np.random.default_rng(0); keep = []
    for k in rng.permutation(len(cells)):  # positions spread over the open space
        p = np.array([S.t.x[cells[k][0]], S.t.y[cells[k][1]]]); e = np.r_[p, S.t.height[tuple(cells[k])] + UP]
        if (not keep or np.linalg.norm(np.array(keep)[:, :2] - p, axis=1).min() > SPACING) and S.free(e):
            keep.append(e)
    tx, ty = np.tan(FOV / 2) * .96, np.tan(FOV / 2) * ASPECT * .96; heads = [(np.radians(y), np.radians(p)) for y in range(0, 360, 30) for p in (12, 38)]; views, sets = [], []
    for e in keep:
        d = T - e; r = np.linalg.norm(d, axis=1); k = np.flatnonzero((r > NEAR) & (r < FAR) & (-(d * N).sum(1) > GRAZE * r)); k = k[S.seen(e, T[k])]
        for yaw, pitch in heads:
            f, s, u = axes(yaw, pitch); z = d[k] @ f; q = k[(z > .1) & (np.abs(d[k] @ s) < tx * z) & (np.abs(d[k] @ u) < ty * z)]; views.append((e, yaw, pitch)); sets.append(q)
    need = np.zeros(len(T), int); np.add.at(need, np.concatenate(sets), 1); never = need == 0; need = np.minimum(need, TWICE); print(len(keep), "positions,", len(views), "views;", f"in sight of none: ground {never[:ng].mean():.2%}, wall {never[ng:].mean():.2%}"); out, gain = [], np.array([len(q) for q in sets], float)
    weight = np.r_[np.ones(ng), np.full(len(T) - ng, 2.)]
    while len(out) < limit and (need > 0).any():  # greedy; gains only fall, so the largest stale one is refreshed until it stays the largest
        while True:
            i = int(gain.argmax()); g = float((weight[sets[i]] * (need[sets[i]] > 0) * np.where(need[sets[i]] == TWICE, 1., .35)).sum()); done = g >= np.partition(gain, -2)[-2] or gain[i] == g; gain[i] = g
            if done:
                break
        if g < 6:
            break
        out.append(i); need[sets[i]] = np.maximum(0, need[sets[i]] - 1); gain[i] = -1
    seen = np.zeros(len(T), int)
    for i in out:
        seen[sets[i]] += 1
    piece = np.load("truth/space.npz")["piece"][::2]; share = np.bincount(piece, seen[ng:] > 0) / np.bincount(piece); print(f"{len(out)} views: ground {(seen[:ng] > 0).mean():.2%} (twice {(seen[:ng] > 1).mean():.2%}), worst wall piece {share.min():.0%}, pieces under 90 %: {(share < .9).sum()}")
    left, order = list(out), []; at = np.array([-9., 0, 0])
    while left:  # a short way round
        i = min(left, key=lambda j: np.linalg.norm(views[j][0] - at) + .01 * j / len(views)); left.remove(i); order.append(i); at = views[i][0]
    return [dict(position=[round(float(v), 3) for v in views[i][0]], orientation_wxyz=[round(v, 5) for v in pose(*views[i][1:])]) for i in order]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="scripts/views.json"); a = ap.parse_args(); v = plan(); Path(a.out).write_text("[\n " + ",\n ".join(json.dumps(q) for q in v) + "\n]\n"); print("wrote", a.out)
