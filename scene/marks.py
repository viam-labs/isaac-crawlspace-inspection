"""Stains and other flat marks. The renderer does not draw partly see-through surfaces reliably, so nothing here is see-through: marks on block walls and dirt are painted into the picture of that wall or
piece of ground, and marks on lumber are patches that carry a copy of the wood under them."""
from pathlib import Path

import cv2
import numpy as np

from scene import bake
from scene.looks import INNER

STEP = .001  # metres per pixel of a patch


def sample(im, col, row):
    return cv2.remap(im, col.astype(np.float32), row.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class Marks:
    def __init__(self, look, tex, meshes, walls):
        self.look, self.tex, self.walls, self.pics, self.shown = Path(look), Path(tex), walls, {}, []; P, F, N, uv, _ = meshes.m["lumber"]
        P, F, N, uv = (np.concatenate(v) for v in (P, F, N, uv)); self.P, self.uv, self.N = P[F], uv[F], N[F[:, 0]]

    def picture(self, name):
        if name not in self.pics:
            self.pics[name] = cv2.imread(str(self.look / f"{name}.jpg")); assert self.pics[name] is not None, name
        return self.pics[name]

    def ink(self, tex, A, B):
        """Colour and strength of a mark at A, B = -.5 .. .5 along its width and height."""
        c, a = cv2.imread(str(self.tex / f"{tex}.png")).astype(np.float32), cv2.imread(str(self.tex / f"{tex}_a.png"), 0).astype(np.float32) / 255; out = []
        for im in (c, a):
            h, w = im.shape[:2]; out.append(sample(im, (A + .5) * w - .5, (.5 - B) * h - .5))
        return out[0], out[1] * ((np.abs(A) <= .5) & (np.abs(B) <= .5))

    def blend(self, under, tex, A, B, px):
        c, a = self.ink(tex, A, B); new = under + (c - under) * a[..., None]; self.shown.append(float((np.abs(new - under).mean(2) > 15).sum() * px * px * 1e4)); return new.round().astype(np.uint8)  # cm2 that changed plainly

    def ground(self, at, up, w, h, tex):
        """On the dirt, seen from above. up: direction of the mark's height in plan."""
        up = np.array(up[:2], float); r = np.array([up[1], -up[0]]); x0, y0, x1, y1 = INNER; W, H = (x1 - x0) / 2, (y1 - y0) / 2; reach = np.hypot(w, h) / 2; parts = []
        for i in (0, 1):
            for j in (0, 1):
                a, b = x0 + i * W, y0 + j * H
                if not (a - reach < at[0] < a + W + reach and b - reach < at[1] < b + H + reach):
                    continue
                im = self.picture(f"ground_{i}{j}"); n, m = im.shape[:2]; c0, c1 = (int(np.clip((at[0] + s * reach - a) / W * m, 0, m)) for s in (-1, 1)); r0, r1 = (int(np.clip((b + H - at[1] - s * reach) / H * n, 0, n)) for s in (1, -1))
                if c1 - c0 < 2 or r1 - r0 < 2:
                    continue
                X, Y = np.meshgrid(a + (np.arange(c0, c1) + .5) * W / m - at[0], b + H - (np.arange(r0, r1) + .5) * H / n - at[1]); q = np.s_[r0:r1, c0:c1]; im[q] = self.blend(im[q].astype(np.float32), tex, (X * r[0] + Y * r[1]) / w, (X * up[0] + Y * up[1]) / h, W / m); parts.append(self.shown.pop())
        self.shown.append(sum(parts))

    def wall(self, at, n, w, h, tex):
        """On the inside of a block wall."""
        at, n = np.array(at, float), np.array(n, float); r = np.cross([0, 0, 1.], n); k, s0 = self.walls.at(at, n, at); _, s1 = self.walls.at(at + .1 * r, n, at); sg = np.sign(s1 - s0); im = self.picture(k); H, W = im.shape[:2]; width = self.walls.width[k]; z0, z1 = bake.WALL_Z
        c0, c1 = (int(np.clip((s0 + v * w / 2) / width * W, 0, W)) for v in (-1, 1)); r0, r1 = (int(np.clip((z1 - at[2] - v * h / 2) / (z1 - z0) * H, 0, H)) for v in (1, -1)); S, Z = np.meshgrid((np.arange(c0, c1) + .5) * width / W - s0, z1 - (np.arange(r0, r1) + .5) * (z1 - z0) / H - at[2]); q = np.s_[r0:r1, c0:c1]
        im[q] = self.blend(im[q].astype(np.float32), tex, sg * S / w, Z / h, width / W)

    def wood(self, layer, at, n, up, w, h, tex, off=.0015):
        """A patch on the face of a board, its width along the board."""
        at, n, up = (np.array(v, float) for v in (at, n, up)); r = np.cross(up, n); e, f = self.P[:, 1] - self.P[:, 0], self.P[:, 3] - self.P[:, 0]; d = at - self.P[:, 0]; a, b = (d * e).sum(1) / (e * e).sum(1), (d * f).sum(1) / (f * f).sum(1)
        hit = np.flatnonzero((np.abs((d * self.N).sum(1)) < .004) & (self.N @ n > .95) & (a > 0) & (a < 1) & (b > 0) & (b < 1)); assert len(hit), f"no board under the mark at {at.round(2)}"
        i = hit[0]; A, B = np.meshgrid((np.arange(int(w / STEP)) + .5) / int(w / STEP) - .5, .5 - (np.arange(int(h / STEP)) + .5) / int(h / STEP)); P = at + A[..., None] * w * r + B[..., None] * h * up; d = P - self.P[i, 0]; a, b = d @ e[i] / (e[i] @ e[i]), d @ f[i] / (f[i] @ f[i])
        uv = self.uv[i]; q = uv[0] + a[..., None] * (uv[1] - uv[0]) + b[..., None] * (uv[3] - uv[0]); name = f"wood{len([p for p in self.look.glob('wood*_n.jpg')])}"; flip = np.sign(q[0, -1, 0] - q[0, 0, 0]), np.sign(q[0, 0, 1] - q[-1, 0, 1])
        for s in ("", "_n"):
            im = self.picture("lumber" + s); H, W = im.shape[:2]; p = sample(im, q[..., 0] * W - .5, (1 - q[..., 1]) * H - .5)
            if s:
                p[..., 2] = p[..., 2] if flip[0] > 0 else 255 - p[..., 2]; p[..., 1] = p[..., 1] if flip[1] > 0 else 255 - p[..., 1]
            else:
                p = self.blend(p.astype(np.float32), tex, A, B, STEP)
            cv2.imwrite(str(self.look / f"{name}{s}.jpg"), p, [cv2.IMWRITE_JPEG_QUALITY, 95])
        c = np.array([(-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5)]); layer.mesh(name, at + off * n + c[:, :1] * w * r + c[:, 1:] * h * up, [[0, 1, 2, 3]], c + .5, layer.mat(name, rough=.92, tex=f"../look/{name}.jpg", bump=f"../look/{name}_n.jpg"), False)

    def save(self):
        for k, im in self.pics.items():
            if not k.startswith("lumber"):
                cv2.imwrite(str(self.look / f"{k}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
