"""What a camera sees: detailed meshes with baked surfaces over the plain records of scene/house.py, which stay in the scene as invisible colliders.
A picture stays within 5 mm of its record; holes, the open box and small stones are the exceptions. Meshes are merged by surface."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scene import bake, house
from scene.real import sites, stream

IN = house.IN
WOOD, INNER = ("wood", "pt_wood"), (-7.7, -4.65, 7.7, 4.65)
PLAIN = {  # colour, roughness, metal, print, crinkled
    "pvc": ((.80, .80, .77), .38, 0, "DRAIN 3 IN", 0), "metal": ((.50, .51, .52), .5, .6, "", 0), "duct": ((.60, .61, .63), .4, .6, "", 0), "duct_wrap": ((.60, .61, .64), .38, .55, "DUCT WRAP", 1), "flex": ((.52, .53, .56), .42, .45, "FLEX DUCT", 1),
    "pex_red": ((.55, .05, .04), .4, 0, "WATER 3/4", 0), "pex_blue": ((.05, .11, .50), .4, 0, "WATER 3/4", 0), "cable": ((.70, .60, .16), .5, 0, "INDOOR CABLE 12-2", 0), "cable_white": ((.74, .74, .70), .5, 0, "INDOOR CABLE 14-2", 0), "lv": ((.12, .16, .36), .5, 0, "", 0), "copper": ((.50, .25, .14), .4, .7, "", 0),
    "brass": ((.52, .41, .18), .4, .7, "", 0), "galv": ((.48, .49, .50), .45, .6, "", 0), "box_blue": ((.06, .17, .46), .5, 0, "", 0), "red": ((.48, .04, .03), .5, 0, "", 0), "white": ((.76, .76, .73), .5, 0, "", 0), "foam": ((.06, .06, .065), .9, 0, "", 0), "bulb": ((.80, .80, .77), .25, 0, "", 0), "insulation": ((.70, .48, .50), .95, 0, "", 1),
    "siding": ((.68, .70, .70), .7, 0, "", 0), "concrete": ((.45, .44, .42), .92, 0, "", 0), "plywood": ((.58, .45, .30), .8, 0, "", 0), "stone": ((.41, .33, .25), .95, 0, "", 0), "stone_dark": ((.27, .22, .175), .95, 0, "", 0), "tunnel": ((.10, .070, .048), .98, 0, "", 0), "wire_black": ((.03, .03, .03), .4, 0, "", 0), "nut": ((.6, .25, .04), .5, 0, "", 0)}


def turn(rpy):
    r, p, y = np.radians(rpy); cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])


class Meshes:
    """Quads gathered by surface."""

    def __init__(self):
        self.m = {}

    def add(self, mat, P, F, N, uv):
        P, F, N, uv = np.asarray(P, float).reshape(-1, 3), np.asarray(F, int).reshape(-1, 4), np.asarray(N, float).reshape(-1, 3), np.asarray(uv, float).reshape(-1, 2); assert len(P) == len(N) == len(uv); a = self.m.setdefault(mat, [[], [], [], [], 0]); a[0].append(P); a[1].append(F + a[4]); a[2].append(N); a[3].append(uv); a[4] += len(P)

    def write(self, stage, mats, root="/World/Look"):
        from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

        for k, (P, F, N, uv, _) in self.m.items():
            P, F, N, uv = (np.concatenate(v) for v in (P, F, N, uv)); P = P.astype(np.float32); m = UsdGeom.Mesh.Define(stage, f"{root}/{k}"); m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(P)); m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(F.ravel().astype(np.int32))); m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(F), 4, np.int32)))
            m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy((N / np.linalg.norm(N, axis=1, keepdims=True).clip(1e-9)).astype(np.float32))); m.SetNormalsInterpolation("vertex"); UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(Vt.Vec2fArray.FromNumpy(uv.astype(np.float32)))
            m.CreateSubdivisionSchemeAttr("none"); m.CreateDoubleSidedAttr(True); m.CreateExtentAttr([Gf.Vec3f(*map(float, P.min(0))), Gf.Vec3f(*map(float, P.max(0)))]); UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mats[k])


def box_faces(size, c):
    """Six faces of a box with a bevel c, then the 12 bevels: (corners 4x3, normal, axis along u, axis along v, sign) in the box's frame."""
    h = np.asarray(size) / 2; c = min(c, .3 * h.min()); out = []
    for ax in range(3):
        u, v = sorted((k for k in range(3) if k != ax), key=lambda k: -h[k])
        for sg in (-1, 1):
            q = np.zeros((4, 3)); q[:, ax] = sg * h[ax]; q[:, u] = np.array([-1, 1, 1, -1]) * (h[u] - c); q[:, v] = np.array([-1, -1, 1, 1]) * (h[v] - c); n = np.zeros(3); n[ax] = sg; out.append((q, n, u, v))
    if c > 1e-4:
        for ax in range(3):
            a, b = (k for k in range(3) if k != ax)
            for sa in (-1, 1):
                for sb in (-1, 1):
                    q = np.zeros((4, 3)); q[:, ax] = np.array([-1, 1, 1, -1]) * (h[ax] - c); q[:, a] = sa * np.array([h[a], h[a], h[a] - c, h[a] - c]); q[:, b] = sb * np.array([h[b] - c, h[b] - c, h[b], h[b]]); n = np.zeros(3); n[a], n[b] = sa, sb; out.append((q, n / np.sqrt(2), ax, a if h[a] > h[b] else b))
    return out


def tube(M, mat, C, R, sides=20, length0=0., cap=True, wave=None):
    """Swept tube; the top of the pipe is at v = 0 so dust lies there. wave(L) -> extra radius along the length."""
    C, R = np.asarray(C, float), np.broadcast_to(np.asarray(R, float), (len(C),)); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))] + length0
    if wave:
        n = max(2, int((L[-1] - L[0]) / .006)); l = np.linspace(L[0], L[-1], n); C = np.stack([np.interp(l, L, C[:, k]) for k in range(3)], 1); R = np.interp(l, L, R) + wave(l); L = l
        for _ in range(6):
            C[1:-1] = (C[:-2] + 2 * C[1:-1] + C[2:]) / 4
    t = np.gradient(C, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); u = np.zeros_like(t); up = np.array([0, 0, 1.]) if abs(t[0, 2]) < .95 else np.array([1., 0, 0])
    for i in range(len(t)):  # carried along, so the skin never twists where a pipe turns upright
        up = up - (up @ t[i]) * t[i]; up /= np.linalg.norm(up); u[i] = up
    s = np.cross(t, u); a = np.linspace(0, 2 * np.pi, sides + 1)
    D = np.cos(a)[None, :, None] * u[:, None] + np.sin(a)[None, :, None] * s[:, None]; P = C[:, None] + R[:, None, None] * D; N = D - (np.gradient(R, L)[:, None, None] * t[:, None] if wave else 0); k = sides + 1; i, j = np.meshgrid(range(len(C) - 1), range(sides), indexing="ij"); q = (i * k + j).ravel()
    M.add(mat, P, np.stack([q, q + k, q + k + 1, q + 1], 1), N, np.stack(np.broadcast_arrays(L[:, None] / 1.2, .49 - .48 * a[None] / (2 * np.pi)), -1))
    if cap:
        for e, sg in ((0, -1), (-1, 1)):
            r = P[e, :-1]; c = np.repeat(C[e][None], sides, 0); i = np.arange(sides); M.add(mat, np.r_[c, r], np.stack([i, i, sides + i, sides + (i + 1) % sides], 1), np.tile(sg * t[e], (2 * sides, 1)), np.tile([[.1, .75]], (2 * sides, 1)))
    return L[-1]


def ball(n=2):
    """Unit icosphere as quads with a doubled corner."""
    g = (1 + 5**.5) / 2; V = [np.array(v, float) for v in ((-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g), (0, -1, -g), (0, 1, -g), (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1))]; V = [v / np.linalg.norm(v) for v in V]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(n):
        mid, G = {}, []

        def m(a, b):
            k = (min(a, b), max(a, b))
            if k not in mid:
                v = V[a] + V[b]; V.append(v / np.linalg.norm(v)); mid[k] = len(V) - 1
            return mid[k]
        for a, b, c in F:
            x, y, z = m(a, b), m(b, c), m(c, a); G += [(a, x, z), (b, y, x), (c, z, y), (x, y, z)]
        F = G
    F = np.array(F); return np.array(V), np.c_[F, F[:, 2]]


def stone(rng, V, rough):
    """Unit stone: flattened facets and dents, never outside 1 +- rough."""
    d = np.ones(len(V))
    for _ in range(9):
        n = rng.normal(size=3); n /= np.linalg.norm(n); d = np.minimum(d, (1 - rough * rng.uniform(.3, 1.)) / np.maximum(V @ n, .3))
    w = rng.normal(0, 3, (4, 3)); d = d + .25 * rough * np.sin(V @ w.T + rng.uniform(0, 6, 4)).mean(1); P = V * np.clip(d, 1 - rough, 1 + .3 * rough)[:, None]; return P


def normals(P, F):
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); N = np.zeros_like(P)
    for k in range(3):
        np.add.at(N, F[:, k], n)
    return N / np.linalg.norm(N, axis=1, keepdims=True).clip(1e-12)


# ---------------------------------------------------------------- surfaces
def _job(a):
    what, folder, tex, args = a; c = house.load(); rng = stream(c, "bake_" + what); f = Path(folder) / what
    if what == "lumber":
        bake.lumber(f, rng, bake.load(tex, "framing_pine"))
    elif what == "osb":
        bake.osb(f, rng)
    elif what.startswith("ground"):
        bake.ground(folder, c, tex, INNER, only=args)
    elif what == "block":
        bake.blocks(f, rng, [(1.6, .325, 3.3, 1.1)], 3.2, lambda s: np.full(np.shape(s), -.05), tone=.8)
    elif what.startswith("wall") or what == "piers":
        faces, width, soil = args; out = []; bake.blocks(f, rng, faces, width, lambda s: np.interp(s, *soil), out); return what, out
    else:
        rgb, _, _, text, foil = PLAIN[what]; bake.stones(f, rng, rgb) if what.startswith("stone") else bake.grime(f, rng, rgb, text, bool(foil))
    return what, []


def material(stage, name, folder, rough, metal=0.):
    from pxr import Sdf, UsdShade

    m = UsdShade.Material.Define(stage, f"/World/Looks/look_{name}"); s = UsdShade.Shader.Define(stage, f"/World/Looks/look_{name}/Shader"); T = Sdf.ValueTypeNames; s.CreateImplementationSourceAttr("sourceAsset"); s.SetSourceAsset("OmniPBR.mdl", "mdl"); s.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    s.CreateInput("reflection_roughness_constant", T.Float).Set(rough); s.CreateInput("metallic_constant", T.Float).Set(float(metal)); s.CreateInput("diffuse_texture", T.Asset).Set(str((Path(folder) / f"{name}.jpg").resolve())); s.GetInput("diffuse_texture").GetAttr().SetColorSpace("sRGB"); s.CreateInput("normalmap_texture", T.Asset).Set(str((Path(folder) / f"{name}_n.jpg").resolve())); s.GetInput("normalmap_texture").GetAttr().SetColorSpace("raw")
    for o in (m.CreateSurfaceOutput("mdl"), m.CreateDisplacementOutput("mdl"), m.CreateVolumeOutput("mdl")):
        o.ConnectToSource(s.ConnectableAPI(), "out")
    return m


class Walls:
    """Where on which wall picture a point of a block or its mortar lies: the four outer walls, all pier faces side by side, and the old broken wall across the space (kind pier_core too, but one block high; one picture for both of its sides)."""

    def __init__(self, c, parts):
        self.c = c; self.hx, self.hy = c["length"] * IN / 2, c["width"] * IN / 2; self.t = c["block"]["t"] * IN; cores = [p for p in parts if p.kind == "pier_core"]; self.px = sorted(p.center[0] for p in cores if p.size[2] > .3); old = [p.center[0] for p in cores if p.size[2] <= .3]; self.xo = float(np.median(old)) if old else None; self.half = .2; self.width = dict(wall_s=2 * self.hx, wall_n=2 * self.hx, wall_w=2 * self.hy, wall_e=2 * self.hy, piers=.45 * 4 * len(self.px), **({"wall_old": 2 * self.hy} if old else {})); self.faces = {k: [] for k in self.width}
        for p in parts:
            if p.kind == "cmu":
                for q, n, u, v in box_faces(p.size, 0)[:4]:
                    k, s = self.at(np.array(p.center) + n * np.array(p.size) / 2, n, p.center); l = p.size[1 if abs(n[0]) > .5 else 0]
                    if k == "piers" or (abs(n[1]) > .5) == (k in ("wall_s", "wall_n")):
                        self.faces[k].append((float(s), float(p.center[2]), float(l), float(p.size[2])))
        self.faces = {k: sorted(set(v)) for k, v in self.faces.items()}

    def at(self, P, n, centre):
        P = np.asarray(P, float); d = [("wall_s", abs(centre[1] + self.hy), P[..., 0] + self.hx), ("wall_n", abs(centre[1] - self.hy), P[..., 0] + self.hx), ("wall_w", abs(centre[0] + self.hx), P[..., 1] + self.hy), ("wall_e", abs(centre[0] - self.hx), P[..., 1] + self.hy)]
        if self.xo is not None and abs(centre[0] - self.xo) < .2 and abs(centre[1]) < self.hy - self.t and not (abs(centre[1]) < .25 and min(abs(centre[0] - x) for x in self.px) < .25):
            return "wall_old", P[..., 1] + self.hy
        if min(abs(centre[1] + self.hy), abs(centre[1] - self.hy), abs(centre[0] + self.hx), abs(centre[0] - self.hx)) > .4:
            i = int(np.argmin([abs(centre[0] - x) for x in self.px])); f = (0 if n[0] < -.5 else 1) if abs(n[0]) > .5 else (2 if n[1] < 0 else 3); return "piers", .45 * (4 * i + f) + .225 + (P[..., 1] if f < 2 else P[..., 0] - self.px[i])
        k = min(d, key=lambda v: v[1]) if abs(n[2]) > .5 else min((d[:2] if abs(n[1]) > .5 else d[2:]), key=lambda v: v[1]) if min(v[1] for v in (d[:2] if abs(n[1]) > .5 else d[2:])) < .4 else min(d, key=lambda v: v[1]); return k[0], k[2]

    def soil(self, k):
        s = np.linspace(0, self.width[k], 400); e = .02
        if k == "piers":
            i = np.minimum((s / .45).astype(int), 4 * len(self.px) - 1); o = s - .45 * i - .225; x = np.array(self.px)[i // 4] + np.where(i % 4 == 0, -.22, np.where(i % 4 == 1, .22, o)); y = np.where(i % 4 == 2, -.22, np.where(i % 4 == 3, .22, o))
        else:
            x, y = {"wall_s": (s - self.hx, -self.hy + self.t + e), "wall_n": (s - self.hx, self.hy - self.t - e), "wall_w": (-self.hx + self.t + e, s - self.hy), "wall_e": (self.hx - self.t - e, s - self.hy), "wall_old": ((self.xo or 0.) + self.t / 2 + e, s - self.hy)}[k]
        return s.tolist(), house.ground_height(self.c, x, np.broadcast_to(y, np.shape(x)) if np.ndim(x) else y).tolist() if np.ndim(x) else house.ground_height(self.c, np.full(s.shape, x), y).tolist()


def uv_wall(W, P, n, centre):
    k, s = W.at(P, n, centre); return k, np.stack([s / W.width[k], (P[..., 2] - bake.WALL_Z[0]) / (bake.WALL_Z[1] - bake.WALL_Z[0])], -1)


def pictures(c, parts, M, W):
    """Everything but the ground."""
    rng = stream(c, "looks"); V2, F2 = ball(2); V3, F3 = ball(3); covers = [np.array(p.center) for p in parts if p.kind == "box_cover"]; i = 0
    ends = lambda p: (np.array(p.center) - turn(p.rpy)[:, 2] * p.size[2] / 2, np.array(p.center) + turn(p.rpy)[:, 2] * p.size[2] / 2)
    while i < len(parts):
        p = parts[i]; i += 1; o, R = np.array(p.center), turn(p.rpy)
        if p.shape == "cyl":
            a, b = ends(p); C = [a, b]
            while i < len(parts) and parts[i].shape == "cyl" and parts[i].kind == p.kind and parts[i].material == p.material and abs(parts[i].size[0] - p.size[0]) < 1e-6 and np.linalg.norm(ends(parts[i])[0] - C[-1]) < 2e-3:
                C.append(ends(parts[i])[1]); i += 1
            r = p.size[0] / 2; L0 = float(rng.uniform(0, 1.2))
            if p.kind == "flex_duct":
                k, f = rng.uniform(0, 6), 2 * np.pi / .036; tube(M, "flex", C, r - .001, 28, L0, wave=lambda l: .0024 * np.sin(f * l) + .0008 * np.sin(7 * l + k))
            else:
                tube(M, p.material, C, r, 24 if r > .02 else 12 if r > .008 else 8, L0)
        elif p.shape == "rock":
            big = p.kind in ("rock", "bulb"); P = (V3 if big else V2) if p.kind == "bulb" else stone(rng, V3 if big else V2, .20 if big else .3); P = P * np.array(p.size) / 2; F = F3 if big else F2; N = normals(P, F); uv = np.stack([.05 + .4 * (P[:, 0] / p.size[0] + .5), .55 + .4 * (P[:, 1] / p.size[1] + .5)], 1); m = p.material if p.kind == "bulb" else ("stone", "stone_dark")[int(rng.random() < .35)]; M.add(m, P @ R.T + o, F, N @ R.T, uv)
        else:
            wood = p.material in WOOD; lane = int(rng.integers(12, 16) if p.material == "pt_wood" else rng.integers(0, 12)); u0 = rng.uniform(0, max(1e-3, bake.SHEET - max(p.size))); openbox = p.kind == "junction_box" and min((np.linalg.norm(o - q) for q in covers), default=9) > .06 and p.size[1] > .09
            flip, off = rng.integers(2), rng.uniform(0, 2, 2)
            for q, n, au, av in box_faces(p.size, .0025 if wood else .001 if min(p.size) > .01 else 0.):
                w, nw = q @ R.T + o, R @ n; m = p.material; l, t = q[:, au] + p.size[au] / 2, q[:, av] + p.size[av] / 2
                if np.cross(np.eye(3)[au], np.eye(3)[av]) @ n < 0:
                    l = p.size[au] - l
                if openbox and n[0] > .5:
                    continue
                if m in ("cmu", "mortar") and p.kind not in ("loose_block", "chip"):
                    m, uv = uv_wall(W, w, nw, o)
                elif m == "cmu":
                    m = "block"; uv = np.stack([(off[0] + l) / 3.2, (.2 + .3 * off[1] + t - bake.WALL_Z[0]) / (bake.WALL_Z[1] - bake.WALL_Z[0])], 1)
                elif wood:
                    m = "lumber"; k = (lane + (0 if av != 0 else 1)) % 12 if lane < 12 else lane; m0 = min(.98, p.size[av] / bake.LANE_W); v0 = (1 - m0) * (off[0] / 2); uv = np.stack([(u0 + l) / bake.SHEET, 1 - (k + .01 + (v0 + m0 * (1 - t / p.size[av])) * .98) / bake.LANES], 1); uv = uv if p.size[au] < bake.SHEET - .01 else np.stack([uv[:, 0] * (bake.SHEET - .01) / p.size[au], uv[:, 1]], 1)
                elif m == "osb":
                    sg = 1 if nw[2] > 0 else -1; uv = np.stack([(-1 if flip else 1) * sg * w[:, 0] / 2.44 + off[0], (-1 if flip else 1) * w[:, 1] / 2.44 + off[1]], 1)
                else:
                    top = nw[2] > .5; s = 1 / 1.2 if max(p.size) < 1.1 else .45 / max(p.size); uv = np.stack([(.52 if top else .02) + (l * s) % .46 if max(p.size) * s < .46 else (.52 if top else .02) + .46 * l / p.size[au], .52 + .46 * np.minimum(t * s, 1)], 1)
                M.add(m, w, [[0, 1, 2, 3]], np.repeat(nw[None], 4, 0), uv)
            if openbox:  # no cover: inside of the box, wires and wire nuts
                h = np.array(p.size) / 2
                for q, n, au, av in box_faces(np.array(p.size) - .004, 0)[:6]:
                    if n[0] < .5:
                        M.add(p.material, q @ R.T + o, [[0, 1, 2, 3]], np.repeat(-(R @ n)[None], 4, 0), np.tile([[.1, .7]], (4, 1)))
                for k in range(7):
                    y0, z0 = rng.uniform(-.6, .6, 2) * h[1:]; y1, z1 = rng.uniform(-.7, .7, 2) * h[1:]; t = np.linspace(0, 1, 9)[:, None]; C = (1 - t) * [-h[0] + .004, y0, h[2] * .9 * np.sign(z0)] + t * [h[0] + rng.uniform(-.004, .012), y1, z1] + np.sin(np.pi * t) * [[.012, *rng.uniform(-.02, .02, 2)]]; C[:, 1:] = C[:, 1:].clip(-h[1:] + .005, h[1:] - .005); tube(M, ("wire_black", "white", "copper", "wire_black", "white", "red", "wire_black")[k], C @ R.T + o, .0017, 7)
                    if k % 3 == 0:
                        d = C[-1] - C[-2]; d /= np.linalg.norm(d); tube(M, ("nut", "red", "nut")[k // 3], np.array([C[-1] - .004 * d, C[-1] + .016 * d]) @ R.T + o, [.0065, .004], 10)
            elif p.kind == "box_cover":
                for z in (-.041, .041):
                    tube(M, "metal", [o + [.0012, 0, z], o + [.0032, 0, z]], .0036, 10)


def cut_banks(z, step):
    """Per quad of a height grid: 0 where a picture from above fits, else 1..4 for the steep sides facing -x, +x, -y, +y (steeper than 42 degrees; smoothed over 5 cm so that clods do not break the picture up)."""
    from scipy.ndimage import uniform_filter

    gx, gy = (uniform_filter(g, 5) for g in ((z[1:, :-1] - z[:-1, :-1] + z[1:, 1:] - z[:-1, 1:]) / 2 / step, (z[:-1, 1:] - z[:-1, :-1] + z[1:, 1:] - z[1:, :-1]) / 2 / step)); side = np.where(np.abs(gx) > np.abs(gy), np.where(gx > 0, 1, 2), np.where(gy > 0, 3, 4)); return np.where(np.maximum(np.abs(gx), np.abs(gy)) > .9, side, 0).ravel()


def dirt(c, M):
    """The ground: four 1 cm meshes with baked dirt inside the walls, one coarse mesh outside, and real holes with a tunnel."""
    x0, y0, x1, y1 = INNER; H = lambda x, y: house.ground_height(c, x, y); holes = []
    for q in sites(c) if c["sites"] else []:
        if q["kind"] in ("rat_burrow", "snake_hole"):
            holes += [(np.array(p), q["r"] * k, q["yaw"], q["kind"]) for p, k in ((q["at"], 1.), (q.get("exit"), .8)) if p]
    X = [(x0, (x0 + x1) / 2), ((x0 + x1) / 2, x1)]; Y = [(y0, (y0 + y1) / 2), ((y0 + y1) / 2, y1)]
    for i, (a, b) in enumerate(X):
        for j, (e, f) in enumerate(Y):
            nx, ny = int(round((b - a) / .01)) + 1, int(round((f - e) / .01)) + 1; x, y = np.meshgrid(np.linspace(a, b, nx), np.linspace(e, f, ny), indexing="ij"); z = H(x, y); gx, gy = np.gradient(z, x[:, 0], y[0]); u, v = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing="ij"); q = (u * ny + v).ravel(); F = np.stack([q, q + ny, q + ny + 1, q + 1], 1); cx, cy = x[:-1, :-1].ravel() + .005, y[:-1, :-1].ravel() + .005; keep = np.ones(len(F), bool)
            for p, r, *_ in holes:
                keep &= np.hypot(cx - p[0], cy - p[1]) > 3.2 * r - .016
            Q, N = np.stack([x, y, z], -1).reshape(-1, 3), np.stack([-gx, -gy, np.ones_like(z)], -1).reshape(-1, 3); steep = cut_banks(z, .01) if c.get("rough") else np.zeros(len(F), int)
            M.add(f"ground_{i}{j}", Q, F[keep & (steep == 0)], N, np.stack([(Q[:, 0] - a) / (b - a), (Q[:, 1] - e) / (f - e)], -1))
            for k, (ux, uy) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1)), 1):  # the picture follows the slope there instead of being stretched down it
                if (g := keep & (steep == k)).any():
                    ix, G = np.unique(F[g], return_inverse=True); q = Q[ix]; u = q[:, 0] + ux * q[:, 2], q[:, 1] + uy * q[:, 2]; M.add(f"ground_{i}{j}", q, G.reshape(-1, 4), N[ix], np.clip(np.stack([(u[0] - a) / (b - a), (u[1] - e) / (f - e)], -1), .001, .999))
    for p, r, yaw, kind in holes:  # rings from the ground around it to the rim, then down the tunnel away from the room
        rng = np.random.default_rng(int(1e4 * abs(p[0] * p[1]))); n = 48; a = np.linspace(0, 2 * np.pi, n + 1); lump = 1 + .05 * np.sin(3 * a + rng.uniform(0, 6)) + .04 * np.sin(5 * a + rng.uniform(0, 6)); D = np.stack([np.cos(a), np.sin(a)], 1); rings = []
        for s in np.linspace(3.2, 1.0, 16):
            q = p + D * (r * s * (lump if s < 2 else 1 + (lump - 1) * (3.2 - s) / 1.2))[:, None]; rings.append(np.c_[q, H(q[:, 0], q[:, 1]) + .0005 + .004 * np.exp(-((s - 1.4) / .3) ** 2) - .010 * np.exp(-((s - 1.) / .12) ** 2)])
        base, d = rings[-1], np.array([-np.sin(yaw), np.cos(yaw)]); zc = base[:, 2].mean()
        for t in np.linspace(.06, 1, 14):
            tilt = np.radians(20 + 45 * min(1, 1.6 * t)); depth = .25 * t; off = d * (.22 * t**1.3); q = p + D * (r * (lump + .05 * np.sin(17 * t + 4 * a)) * (1 + .1 * t))[:, None] * [1, 1] + off; along = (D @ d) * r * np.sin(tilt) * min(1, 2 * t); rings.append(np.c_[q, zc - .72 * depth - .4 * along + (base[:, 2] - zc) * (1 - t)])
        P = np.array(rings); m, k = P.shape[:2]; u, v = np.meshgrid(np.arange(m - 1), np.arange(k - 1), indexing="ij"); q = (u * k + v).ravel(); F = np.stack([q, q + 1, q + k + 1, q + k], 1); Q = P.reshape(-1, 3); N = normals(Q, F); i, j = int(p[0] > (x0 + x1) / 2), int(p[1] > (y0 + y1) / 2); (a0, b0), (e0, f0) = X[i], Y[j]; deep = np.arange(m)[:, None] * np.ones(k)
        uv = np.stack([(Q[:, 0] + .3 * (Q[:, 2] - zc) * (deep.ravel() > 15) - a0) / (b0 - a0), (Q[:, 1] + .3 * (Q[:, 2] - zc) * (deep.ravel() > 15) - e0) / (f0 - e0)], 1).clip(.001, .999); cut = 17 * (k - 1); M.add(f"ground_{i}{j}", Q, F[:cut], N, uv); M.add("tunnel", Q, F[cut:], N, np.stack([.02 + .4 * deep.ravel() / m, .52 + .4 * np.tile(np.linspace(0, 1, k), m)], 1))
    g = c["ground"]; ex, ey = c["length"] * IN / 2 + g["margin_m"], c["width"] * IN / 2 + g["margin_m"]; x, y = np.r_[np.arange(-ex, x0, .03), np.linspace(x0, x1, 500), np.arange(x1, ex, .03)[1:]], np.r_[np.arange(-ey, y0, .03), np.linspace(y0, y1, 300), np.arange(y1, ey, .03)[1:]]
    xx, yy = np.meshgrid(x, y, indexing="ij"); z = H(xx, yy); gx, gy = np.gradient(z, x, y); u, v = np.meshgrid(np.arange(len(x) - 1), np.arange(len(y) - 1), indexing="ij"); q = (u * len(y) + v).ravel(); mx, my = ((s[:-1] + s[1:]) / 2 for s in (x, y)); out = ~((mx[:, None] > x0) & (mx[:, None] < x1) & (my > y0) & (my < y1)).ravel()
    M.add("yard", np.stack([xx, yy, z], -1), np.stack([q, q + len(y), q + len(y) + 1, q + 1], 1)[out], np.stack([-gx, -gy, np.ones_like(z)], -1), np.stack([xx / 1.6, yy / 1.6], -1))


def gravel(stage, c, mats, n=60000):
    """Small stones and crumbs lying on the dirt, thicker in patches: pictures only."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

    rng = stream(c, "gravel"); V, F = ball(1); I = UsdGeom.PointInstancer.Define(stage, "/World/Gravel"); names = []
    for k in range(6):
        P = stone(rng, V, .35) * [.5, .5 * rng.uniform(.6, .95), .5 * rng.uniform(.45, .8)]; m = UsdGeom.Mesh.Define(stage, f"/World/Gravel/p{k}"); m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(P.astype(np.float32))); m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(F[:, :3].ravel().astype(np.int32))); m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(F), 3, np.int32))); m.CreateSubdivisionSchemeAttr("none"); m.CreateExtentAttr([Gf.Vec3f(-.6), Gf.Vec3f(.6)])
        UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(Vt.Vec2fArray.FromNumpy((P[:, :2] * .3 + [.25, .75]).astype(np.float32))); UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mats["stone" if k % 3 else "stone_dark"]); names.append(m.GetPath())
    q = rng.uniform([-7.45, -4.4], [7.45, 4.4], (4 * n, 2)); f = np.zeros(len(q))
    for _ in range(12):
        w = rng.normal(0, 2.2, 2); f += np.sin(q @ w + rng.uniform(0, 6))
    q = q[rng.random(len(q)) < 1 / (1 + np.exp(-1.1 * f + 1.6))][:n]; s = .002 + .012 * rng.random(len(q)) ** 5; a = rng.uniform(0, np.pi, len(q)); z = house.ground_height(c, q[:, 0], q[:, 1]) + .12 * s
    I.CreatePrototypesRel().SetTargets(names); I.CreateProtoIndicesAttr(Vt.IntArray.FromNumpy(rng.integers(0, 6, len(q)).astype(np.int32))); I.CreatePositionsAttr(Vt.Vec3fArray.FromNumpy(np.c_[q, z].astype(np.float32))); I.CreateScalesAttr(Vt.Vec3fArray.FromNumpy(np.repeat(s[:, None], 3, 1).astype(np.float32))); I.CreateOrientationsAttr(Vt.QuathArray([Gf.Quath(float(np.cos(v)), 0, 0, float(np.sin(v))) for v in a])); I.CreateExtentAttr([Gf.Vec3f(-7.5, -4.5, -.3), Gf.Vec3f(7.5, 4.5, .4)]); return len(q)


def webs(stage, c, parts, folder):
    """Cobwebs in corners between joists and blocking and across vents."""
    import cv2
    from pxr import Gf, Sdf, UsdShade

    rng = stream(c, "webs"); n = 512; im = np.zeros((n, n), np.uint8); hub = np.array([60., 60.]); A = np.sort(rng.uniform(0, np.pi / 2, 13)); far = [hub + 620 * np.array([np.cos(a), np.sin(a)]) for a in A]
    for f in far:
        cv2.line(im, tuple(map(int, hub)), tuple(map(int, f)), 190, 1, cv2.LINE_AA)
    for r in np.arange(40, 560, 17) * rng.uniform(.9, 1.1, 31):
        for a, b in zip(A[:-1], A[1:]):
            if rng.random() < .8:
                p = [hub + r * rng.uniform(.97, 1.03) * np.array([np.cos(v), np.sin(v)]) for v in np.linspace(a, b, 4)]; p[1], p[2] = (hub + .94 * (v - hub) for v in p[1:3]); cv2.polylines(im, [np.array(p, np.int32)], False, 150, 1, cv2.LINE_AA)
    im = np.maximum(im, (110 * (cv2.GaussianBlur(rng.random((n, n)).astype(np.float32), (0, 0), 2) > .56) * (np.hypot(*np.mgrid[:n, :n]) < 260)).astype(np.uint8)); cv2.imwrite(str(Path(folder) / "web_a.png"), np.where(im > 85, 255, 0).astype(np.uint8)); cv2.imwrite(str(Path(folder) / "web.png"), np.full((8, 8, 3), 120, np.uint8))
    m = UsdShade.Material.Define(stage, "/World/Looks/look_web"); s = UsdShade.Shader.Define(stage, "/World/Looks/look_web/Shader"); T = Sdf.ValueTypeNames; s.CreateImplementationSourceAttr("sourceAsset"); s.SetSourceAsset("OmniPBR.mdl", "mdl"); s.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    for k, t, v in (("diffuse_texture", T.Asset, str((Path(folder) / "web.png").resolve())), ("reflection_roughness_constant", T.Float, .8), ("enable_opacity", T.Bool, True), ("enable_opacity_texture", T.Bool, True), ("opacity_texture", T.Asset, str((Path(folder) / "web_a.png").resolve())), ("opacity_mode", T.Int, 1), ("opacity_constant", T.Float, 1.)):
        s.CreateInput(k, t).Set(v)
    for o in (m.CreateSurfaceOutput("mdl"), m.CreateDisplacementOutput("mdl"), m.CreateVolumeOutput("mdl")):
        o.ConnectToSource(s.ConnectableAPI(), "out")
    M = Meshes(); B = [p for p in parts if p.kind == "blocking"]; J = [p for p in parts if p.kind == "joist"]
    for p in [B[i] for i in rng.choice(len(B), 26, replace=False)]:
        sx, sy = rng.choice([-1, 1], 2); l = rng.uniform(.10, .26); o = np.array(p.center) + [sx * p.size[0] / 2 * .98, sy * (p.size[1] / 2 + .001), -p.size[2] / 2 * rng.uniform(.0, .9)]; q = np.array([o, o + [-sx * l, 0, 0], o + [-sx * l * .9, sy * l * .9, .01], o + [0, sy * l, -.012]]); M.add("web", q, [[0, 1, 2, 3]], np.tile([[0, 0, -1.]], (4, 1)), [[.1, .9], [.95, .9], [.95, .05], [.1, .05]])
    for p in [J[i] for i in rng.choice(len(J), 22, replace=False)]:  # hanging in the corner under the floor
        sx = rng.choice([-1, 1]); l = rng.uniform(.10, .22); o = np.array(p.center) + [sx * (p.size[0] / 2 + .005), rng.uniform(-.4, .4) * p.size[1], p.size[2] / 2 - .002]; q = np.array([o, o + [sx * l, 0, 0], o + [sx * l * .8, rng.uniform(-.03, .03), -l * .8], o + [0, .01, -l]]); M.add("web", q, [[0, 1, 2, 3]], np.tile([[0, 1., 0]], (4, 1)), [[.1, .9], [.95, .9], [.95, .05], [.1, .05]])
    M.write(stage, {"web": m}, "/World/Webs")


def build(stage, c, parts, folder, tex, workers=2):
    """Bake the surfaces (one process each) and write the visible meshes. Returns the marks on the walls that are not damage, the meshes and the walls."""
    from pxr import UsdGeom

    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True); W = Walls(c, parts); M = Meshes(); dirt(c, M); pictures(c, parts, M, W); jobs = [("lumber", None), ("osb", None), ("block", None)] + [(f"ground_{i}{j}", (i, j)) for i in (0, 1) for j in (0, 1)] + [(k, (W.faces[k], W.width[k], W.soil(k))) for k in W.width] + [(k, None) for k in PLAIN if k in M.m or k.startswith("stone")]; found = {}
    with ProcessPoolExecutor(workers) as ex:
        for k, f in ex.map(_job, [(k, str(folder), str(tex), a) for k, a in jobs]):
            found[k] = f
    import shutil

    shutil.copy(Path(tex) / "brown_mud_dry_diff.jpg", folder / "yard.jpg"); shutil.copy(Path(tex) / "brown_mud_dry_nor_gl.jpg", folder / "yard_n.jpg")
    mats = {k: material(stage, k, folder, *(PLAIN[k][1:3] if k in PLAIN else (.92, 0))) for k in sorted({*M.m, "stone", "stone_dark"})}; M.write(stage, mats); n = gravel(stage, c, mats); webs(stage, c, parts, folder); marks = []
    for k, L in found.items():
        for q in L:
            s, y, half = q["s"], None, (W.hx, W.hy)
            if k != "piers":
                x, y = {"wall_s": (s - half[0], -half[1] + W.t), "wall_n": (s - half[0], half[1] - W.t), "wall_w": (-half[0] + W.t, s - half[1]), "wall_e": (half[0] - W.t, s - half[1]), "wall_old": ((W.xo or 0.) + W.t / 2, s - half[1])}[k]; marks.append(dict(kind=q["kind"], at=[x, y, float(np.mean(q["z"]))], r=q["r"]))
    UsdGeom.Imageable(stage.GetPrimAtPath("/World/Ground")).MakeInvisible()
    for q in [UsdGeom.Xform.Define(stage, "/World/House").GetPrim(), *stage.GetPrimAtPath("/World/House").GetChildren()]:  # untyped folders do not pass visibility on
        UsdGeom.Xform.Define(stage, q.GetPath()).MakeInvisible()
    for q in stage.GetPrimAtPath("/World/House").GetChildren():
        for r in q.GetChildren():
            UsdGeom.Imageable(r).MakeInvisible()
    print("LOOK", len(M.m), "surfaces", sum(sum(len(f) for f in a[1]) for a in M.m.values()), "quads", n, "stones"); return marks, M, W
