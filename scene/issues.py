"""What an inspection should find, and harmless look-alikes, as an extra USD layer on top of the built house. Called by scene/build.py; returns the list for truth/issues.json."""
from pathlib import Path
import zlib

import cv2
import numpy as np
from scipy.spatial import cKDTree

from scene import house
from scene.ground import Ground
from scene.looks import ball, turn
from scene.marks import Marks
from scene.real import _doors as real_doors, sites as real_sites

ISSUES = {"rat": "animal", "snake": "animal", "wasp_nest": "nest", "scorched_joist": "overheating", "hot_cable": "overheating", "puddle": "water", "pipe_leak": "water", "damp_block": "water",
          "block_crack": "crack", "split_joist": "split", "rotted_joist": "rot", "mud_tubes": "termite", "mould": "mould"}  # what is there -> kind to report
neutral = lambda name: f"s{zlib.crc32(name.encode()) % 10**6:06d}"  # names inside the scene file give nothing away
LOOKALIKES = ("garden_hose", "coiled_cable", "dark_dirt", "wood_knots", "work_glove_rag")

BESIDE = {"rat": "rat_burrow", "snake": "snake_hole", "puddle": "puddle", "pipe_leak": "drip_pool"}  # item -> its place in the ground
_ALIKE = {"garden_hose": {"animal"}, "coiled_cable": {"animal"}, "work_glove_rag": {"animal"}, "dark_dirt": {"water"}, "wood_knots": {"mould", "rot", "overheating"}}
CONFUSED = {**_ALIKE, **{k: {g} | {a for a, h in _ALIKE.items() if g in h} for k, g in ISSUES.items()}}  # what each item must be kept well away from


def noise(rng, n, scale, octaves=4):
    """Smooth noise 0..1, n x n."""
    out = np.zeros((n, n), np.float32)
    for k in range(octaves):
        m = max(2, int(scale * 2**k)); out += cv2.resize(rng.random((m, m)).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC) / 2**k
    out -= out.min(); return out / out.max()


def blob(rng, n=512, ragged=.35, soft=.06):
    """Irregular round alpha mask."""
    y, x = np.mgrid[-1:1:n * 1j, -1:1:n * 1j]; r = np.hypot(x, y) + ragged * (noise(rng, n, 4) - .5) * 1.6; return np.clip((.72 - r) / soft, 0, 1)


def shade(lo, hi, v):
    return (np.asarray(lo) + (np.asarray(hi) - np.asarray(lo)) * v[..., None]).clip(0, 1)


def blocked(a, b, boxes):
    """Does the segment a-b pass through any axis-aligned box (n,2,3)?"""
    a, d = np.asarray(a, float), np.asarray(b, float) - a; d = np.where(np.abs(d) < 1e-9, 1e-9, d); t = (boxes - a) / d; return bool(((t.min(1).max(1).clip(0) < t.max(1).min(1).clip(None, .97))).any())


def textures(rng, out):
    """name -> (colour png, alpha png). Colours are sRGB 0..1."""
    out.mkdir(parents=True, exist_ok=True); n = 512; T = {}; y, x = np.mgrid[0:1:n * 1j, 0:1:n * 1j]

    def put(name, rgb, a):
        cv2.imwrite(str(out / f"{name}.png"), (255 * rgb[..., ::-1]).astype(np.uint8)); cv2.imwrite(str(out / f"{name}_a.png"), (255 * a).astype(np.uint8)); T[name] = name
    f, g = noise(rng, n, 6), noise(rng, n, 24)
    put("damp", shade((.20, .19, .17), (.30, .285, .26), f), blob(rng, n, .4, .45) * (.55 + .25 * g)); ring = blob(rng, n, .4, .1); edge = np.clip(cv2.GaussianBlur(ring.astype(np.float32), (0, 0), 9) * (1 - ring) * 4, 0, 1)
    put("efflorescence", shade((.75, .75, .72), (.92, .92, .9), g), edge * np.clip((g - .42) * 5, 0, 1) * (.3 + .5 * f)); put("wet_dirt", shade((.05, .035, .025), (.10, .07, .05), f), blob(rng, n, .5, .35) * .68); put("dark_dirt", shade((.13, .09, .06), (.19, .13, .09), f), blob(rng, n, .5, .4) * .7)
    spots = (noise(rng, n, 30, 4) > .50) * np.clip(blob(rng, n, .6, .5) * 2, 0, 1) * (.55 + .45 * g); put("mould", shade((.03, .04, .03), (.17, .20, .14), g), cv2.GaussianBlur(spots.astype(np.float32), (0, 0), 1.2))
    grain = np.sin(2 * np.pi * (y * 26 + 1.8 * f)) * .5 + .5; wx, wy = x + .05 * (f - .5) + .02 * (g - .5), y + .06 * (noise(rng, n, 5) - .5); keep = noise(rng, n, 9); cube = (np.abs((wx * 14) % 1 - .5) < .035 + .05 * f) & (keep > .42) | (np.abs((wy * 7 + .5 * (np.floor(wx * 14) % 2)) % 1 - .5) < .05 + .06 * g) & (keep < .62)  # broken-up cubes, not tiles
    put("rot", shade((.17, .085, .035), (.42, .25, .12), .45 * grain + .35 * g + .2 * f) * np.where(cube, .3, 1)[..., None], np.clip(.95 - np.hypot(2 * x - 1, .45 * (2 * y - 1)) - 1.1 * (f - .5) - .3 * (g - .5), 0, .22) / .22)
    heat = blob(rng, n, .47, .45); burnt = np.clip((heat - .45) * 4, 0, 1)[..., None]; put("char", (shade((.022, .019, .017), (.12, .105, .09), g) * np.where(cube, 1.7, 1)[..., None]) * burnt + shade((.15, .085, .045), (.30, .19, .10), g) * (1 - burnt), np.clip(heat * 2.2, 0, 1)); put("scorch", shade((.02, .013, .01), (.20, .12, .07), g * np.abs(2 * x - 1)), np.clip(1.15 - 1.3 * np.abs(2 * x - 1) - .5 * (f - .5), 0, 1))
    dx, dy = np.hypot((x - .3) * 1.6, y - .55), np.hypot((x - .75) * 1.6, y - .4); k = np.minimum(dx, dy); put("knots", shade((.16, .09, .04), (.40, .26, .14), (np.sin(k * 160) * .5 + .5)), np.clip((.115 - k) / .02, 0, 1))
    s = noise(rng, n, 5); cv2.imwrite(str(out / "nest.png"), (255 * shade((.30, .27, .23), (.62, .58, .50), .35 + .3 * np.sin((y * 24 + 3 * s) * 2 * np.pi) * s)[..., ::-1]).astype(np.uint8))
    return T


class Layer:
    def __init__(self, out, models):
        from pxr import Usd, UsdGeom

        self.out, self.models = out, Path(models).resolve(); self.stage = Usd.Stage.CreateNew(str(out / "details.usda")); UsdGeom.SetStageUpAxis(self.stage, "Z"); UsdGeom.SetStageMetersPerUnit(self.stage, 1.0); self.stage.SetDefaultPrim(UsdGeom.Xform.Define(self.stage, "/World").GetPrim()); self.n, self.mats = 0, {}

    def mat(self, key, color=(1, 1, 1), rough=.8, tex=None, metal=0.0, bump=None):
        from pxr import Gf, Sdf, UsdShade

        if key in self.mats:
            return self.mats[key]
        m = UsdShade.Material.Define(self.stage, f"/World/Details/Looks/{neutral(key)}"); s = UsdShade.Shader.Define(self.stage, f"/World/Details/Looks/{neutral(key)}/S"); T = Sdf.ValueTypeNames; s.CreateImplementationSourceAttr("sourceAsset"); s.SetSourceAsset("OmniPBR.mdl", "mdl"); s.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
        put = lambda n, t, v: s.CreateInput(n, t).Set(v); path = lambda f: str((self.out / "tex" / f).resolve()); put("diffuse_color_constant", T.Color3f, Gf.Vec3f(*color)); put("reflection_roughness_constant", T.Float, rough); put("metallic_constant", T.Float, metal)
        if tex:
            put("diffuse_texture", T.Asset, path(tex)); s.GetInput("diffuse_texture").GetAttr().SetColorSpace("sRGB")
        if bump:
            put("normalmap_texture", T.Asset, path(bump)); s.GetInput("normalmap_texture").GetAttr().SetColorSpace("raw")
        for o in (m.CreateSurfaceOutput("mdl"), m.CreateDisplacementOutput("mdl"), m.CreateVolumeOutput("mdl")):
            o.ConnectToSource(s.ConnectableAPI(), "out")
        self.mats[key] = m; return m

    def mesh(self, name, P, F, uv, mat, smooth=True):
        from pxr import Sdf, UsdGeom, UsdShade, Vt

        self.n += 1; m = UsdGeom.Mesh.Define(self.stage, f"/World/Details/d{self.n:03d}"); P = np.asarray(P, np.float32); F = np.asarray(F, np.int32); m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(P)); m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(F.ravel())); m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(F), F.shape[1], np.int32)))
        m.CreateSubdivisionSchemeAttr("none"); m.CreateDoubleSidedAttr(True); m.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.array([P.min(0), P.max(0)], np.float32))); UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(Vt.Vec2fArray.FromNumpy(np.asarray(uv, np.float32))); UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
        if smooth:
            a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]; fn = np.cross(b - a, c - a); N = np.zeros_like(P)
            for k in range(F.shape[1]):
                np.add.at(N, F[:, k], fn)
            m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy((N / np.linalg.norm(N, axis=1, keepdims=True).clip(1e-9)).astype(np.float32))); m.SetNormalsInterpolation("vertex")

    def tube(self, name, C, R, mat, flat=1.0, sides=14):
        """Swept tube along points C with radii R; flat < 1 squashes it vertically."""
        C, R = np.asarray(C, float), np.asarray(R, float); t = np.gradient(C, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True).clip(1e-9); ref = np.where(np.abs(t[:, 2:]) < .9, [[0, 0, 1.]], [[1., 0, 0]]); s = np.cross(t, ref); s /= np.linalg.norm(s, axis=1, keepdims=True); u = np.cross(s, t)
        w = u[0]
        for i in range(len(t)):  # frame carried along the tube: no twists where it turns upright
            w = w - (w @ t[i]) * t[i]; w /= np.linalg.norm(w); u[i] = w
        s = np.cross(t, u)
        a = np.linspace(0, 2 * np.pi, sides + 1)
        P = C[:, None] + R[:, None, None] * (np.cos(a)[None, :, None] * s[:, None] + flat * np.sin(a)[None, :, None] * u[:, None]); k = sides + 1; i, j = np.meshgrid(range(len(C) - 1), range(sides), indexing="ij"); q = (i * k + j).ravel(); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
        self.mesh(name, P.reshape(-1, 3), np.stack([q, q + k, q + k + 1, q + 1], 1), np.c_[np.repeat(L / L[-1], k), np.tile(a / (2 * np.pi), len(C))], mat)

    def model(self, name, at, yaw, scale=1.0, lay=None):
        """Shape of a downloaded model with one plain material (its own materials never finish loading). Base at `at`. lay: height of the ground; the model is put on its back and follows it, like a hose left lying."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

        d = self.models / name; st = Usd.Stage.Open(str(d / f"{name}_1k.usdc")); self.n += 1; root = f"/World/Details/d{self.n:03d}"; x = UsdGeom.Xform.Define(self.stage, root); x.AddTranslateOp().Set(Gf.Vec3d(*map(float, at))); x.AddRotateZOp().Set(float(yaw)); x.AddScaleOp().Set(Gf.Vec3f(scale))
        dst = self.out / "tex" / f"{name}.jpg"; dst.write_bytes((d / f"textures/{name}_diff_1k.jpg").read_bytes()); mat = self.mat(name, rough=.8, tex=dst.name); k, box = 0, UsdGeom.BBoxCache(0, ["default"]).ComputeWorldBound(st.GetDefaultPrim()).ComputeAlignedRange(); c = box.GetMidpoint(); low = Gf.Vec3d(c[0], c[1], box.GetMin()[2])
        lo, hi = np.array(box.GetMin()), np.array(box.GetMax()); cs, sn = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))

        def place(V):
            if lay is None:
                return V - np.array(low)
            V = np.c_[V[:, 0] - (lo[0] + hi[0]) / 2, V[:, 2] - (lo[2] + hi[2]) / 2, hi[1] - V[:, 1]]; X, Y = (cs * V[:, 0] - sn * V[:, 1]) * scale + at[0], (sn * V[:, 0] + cs * V[:, 1]) * scale + at[1]; V[:, 2] += (lay(X, Y) - at[2]) / scale; return V
        for p in st.Traverse():
            if p.IsA(UsdGeom.Mesh) and "bracket" not in str(p.GetPath()):  # the hose lies on the ground, without its wall bracket
                g = UsdGeom.Mesh(p); M = UsdGeom.XformCache().GetLocalToWorldTransform(p); m = UsdGeom.Mesh.Define(self.stage, f"{root}/m{k}"); k += 1; m.CreatePointsAttr([Gf.Vec3f(*map(float, v)) for v in place(np.array([M.Transform(Gf.Vec3d(v)) for v in g.GetPointsAttr().Get()]))]); m.CreateFaceVertexCountsAttr(g.GetFaceVertexCountsAttr().Get()); m.CreateFaceVertexIndicesAttr(g.GetFaceVertexIndicesAttr().Get()); m.CreateSubdivisionSchemeAttr("none"); m.CreateDoubleSidedAttr(True)
                a = UsdGeom.PrimvarsAPI(p).GetPrimvar("st"); UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, a.GetInterpolation()).Set(a.ComputeFlattened()); n = g.GetNormalsAttr().Get()
                if n and lay is None:
                    m.CreateNormalsAttr(n); m.SetNormalsInterpolation(g.GetNormalsInterpolation())
                UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
        size = box.GetSize(); print("model", name, [round(v * scale, 3) for v in size]); return [v * scale for v in size]


def soften(folder):
    """No straight edges on the marks."""
    rot(folder)
    for n in ("rot", "mould", "knots"):
        a = cv2.imread(str(folder / f"{n}_a.png"), 0).astype(np.float32); m = len(a); y, x = np.mgrid[-1:1:m * 1j, -1:1:m * 1j]; w = np.sin(9 * y + 4 * np.sin(5 * y)) * .06; cv2.imwrite(str(folder / f"{n}_a.png"), (a * np.clip((.90 + w - np.abs(x)) * 5, 0, 1)).astype(np.uint8))


def rot(folder):
    """Brown rot: the wood shrinks into uneven blocks along and across the grain. The old picture had straight courses and read as brickwork."""
    rng = np.random.default_rng(11); m = 768; W, H = .60, .24; y, x = np.mgrid[0:1:m * 1j, 0:1:m * 1j]; f, g, h = noise(rng, m, 5), noise(rng, m, 20), noise(rng, m, 9)
    px, py = x * W + .022 * (f - .5) + .006 * (g - .5), y * H + .016 * (h - .5) + .005 * (g - .5); nx, ny = 17, 9; c = np.stack(np.meshgrid((np.arange(nx) + .5) / nx * W, (np.arange(ny) + .5) / ny * H, indexing="ij"), -1).reshape(-1, 2); c = c + rng.uniform(-.48, .48, c.shape) * [W / nx, H / ny]
    d, i = cKDTree(c * [.8, 1.15]).query(np.c_[px.ravel() * .8, py.ravel() * 1.15], k=2); gap = (d[:, 1] - d[:, 0]).reshape(m, m); cell = i[:, 0].reshape(m, m); deep = np.clip(1.25 - gap / (.0008 + .0034 * h ** 2 * 2), 0, 1) * np.clip((f + .25 * g - .32) * 5, .10, 1)
    grain = np.sin(2 * np.pi * (y * 30 + 2.5 * f)) * .5 + .5; tint = .84 + .32 * rng.random(len(c))[cell]; rgb = shade((.115, .066, .036), (.29, .185, .105), .40 * grain + .35 * g + .25 * h) * (tint * (1 - .86 * deep))[..., None]
    cv2.imwrite(str(folder / "rot.png"), (255 * rgb.clip(0, 1)[..., ::-1]).astype(np.uint8)); cv2.imwrite(str(folder / "rot_a.png"), (255 * np.clip((.92 - np.hypot(2 * x - 1, .55 * (2 * y - 1)) - 1.2 * (f - .5) - .5 * (g - .5)) / .42, 0, 1)).astype(np.uint8))


def fill(c, G, q, reach):
    """Flat water in a hollow: the ground itself makes the shore. (points, quads, level, radius)"""
    p, r = np.array(q["at"]), q["r"]; a = np.linspace(0, 2 * np.pi, 72, endpoint=False); ring = p + 1.25 * r * np.c_[np.cos(a), np.sin(a)]; low = float(G(*p)); lev = min(float(np.percentile(G(ring[:, 0], ring[:, 1]), 12)) - .003, low + reach); n = int(2.8 * r / .01); x, y = np.meshgrid(p[0] + np.linspace(-1.4 * r, 1.4 * r, n), p[1] + np.linspace(-1.4 * r, 1.4 * r, n), indexing="ij"); wet = G(x, y) < lev
    from scipy import ndimage

    lab, _ = ndimage.label(wet); near = lab[np.abs(x - p[0]) + np.abs(y - p[1]) < .5 * r]; wet = lab == np.bincount(near[near > 0]).argmax(); use = ndimage.binary_dilation(wet, iterations=2); i, j = np.nonzero(use[:-1, :-1]); f = i * n + j; return np.c_[x.ravel(), y.ravel(), np.full(n * n, lev)], np.stack([f, f + n, f + n + 1, f + 1], 1), lev, float(np.sqrt(wet.sum() * (2.8 * r / n) ** 2 / np.pi))


def fur(L, root, rng, count=26000, hair=.0085):
    """Short hairs on a downloaded animal, lying towards the tail, coloured by its own picture; bare tail, feet and snout."""
    from pxr import Sdf, UsdGeom, UsdShade, Vt

    ms = [p for p in L.stage.GetPrimAtPath(root).GetChildren() if p.IsA(UsdGeom.Mesh)]; k = max(ms, key=lambda p: len(UsdGeom.Mesh(p).GetPointsAttr().Get())); m = UsdGeom.Mesh(k); P = np.array(m.GetPointsAttr().Get()); idx, cnt = np.array(m.GetFaceVertexIndicesAttr().Get()), np.array(m.GetFaceVertexCountsAttr().Get()); pv = UsdGeom.PrimvarsAPI(k).GetPrimvar("st"); uv = np.array(pv.Get()); fv = pv.GetInterpolation() == "faceVarying"; st = np.r_[0, np.cumsum(cnt)[:-1]]; T = np.concatenate([np.stack([st, st + 1, st + 2], 1)] + [np.stack([st[cnt > 3], st[cnt > 3] + 2, st[cnt > 3] + 3], 1)]); A = P[idx[T]]; U = uv[T] if fv else uv[idx[T]]; n = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]); area = np.linalg.norm(n, axis=1); n /= area[:, None].clip(1e-12)
    lo, hi = P.min(0), P.max(0); ax = int(np.argmax((hi - lo)[:2])); s = (A.mean(1)[:, ax] - lo[ax]) / (hi - lo)[ax]; bins = np.clip((s * 40).astype(int), 0, 39); wide = np.array([np.ptp(A[bins == b].reshape(-1, 3)[:, 1 - ax]) if (bins == b).any() else 0 for b in range(40)]); body = wide > .45 * wide.max(); b = np.flatnonzero(body); tail_low = b[0] > 39 - b[-1]; back = -1. if tail_low else 1.; ok = body[bins] & (A.mean(1)[:, 2] > lo[2] + .16 * (hi - lo)[2]); w = area * ok; f = rng.choice(len(A), count, p=w / w.sum()); g = rng.dirichlet([1, 1, 1], count)[..., None]; o, q, N = (A[f] * g).sum(1), (U[f] * g).sum(1), n[f]
    scale = float(UsdGeom.Xformable(L.stage.GetPrimAtPath(root)).GetOrderedXformOps()[-1].Get()[0]); d = np.zeros((count, 3)); d[:, ax] = back; d += .55 * N + rng.normal(0, .16, (count, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True); side = np.cross(d, N + 1e-6); side /= np.linalg.norm(side, axis=1, keepdims=True).clip(1e-9); l = hair / scale * rng.uniform(.6, 1.15, (count, 1)); wd = .00016 / scale; mid = o + .55 * l * d; tip = o + l * (d - .35 * N); V = np.stack([o - wd * side, o + wd * side, mid + .8 * wd * side, mid - .8 * wd * side, tip], 1).reshape(-1, 3); i = 5 * np.arange(count); F = np.concatenate([np.stack([i, i + 1, i + 2, i + 3], 1), np.stack([i + 3, i + 2, i + 4, i + 4], 1)])
    h = UsdGeom.Mesh.Define(L.stage, f"{root}/m9"); h.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(V.astype(np.float32))); h.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(F.ravel().astype(np.int32))); h.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(F), 4, np.int32))); h.CreateSubdivisionSchemeAttr("none"); h.CreateDoubleSidedAttr(True); h.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.repeat(N, 5, 0).astype(np.float32))); h.SetNormalsInterpolation("vertex"); UsdGeom.PrimvarsAPI(h).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(Vt.Vec2fArray.FromNumpy(np.repeat(q, 5, 0).astype(np.float32))); UsdShade.MaterialBindingAPI.Apply(h.GetPrim()).Bind(UsdShade.MaterialBindingAPI(k).ComputeBoundMaterial()[0]); return dict(tail_low=bool(tail_low), axis=ax)


def snake_skin(out):
    """Blotched back, pale belly, overlapping scales; u runs along the body, v around it from the side."""
    n, m = 2048, 512; u, v = np.meshgrid((np.arange(n) + .5) / n, (np.arange(m) + .5) / m); a, b = u * 300, v * 34; row = np.floor(a); x, y = a % 1 - .5, (b + .5 * (row % 2)) % 1 - .5; h = (1 - (np.abs(x) * 1.1) ** 2.2 - (np.abs(y) * 1.9) ** 2).clip(0, 1); back = np.cos(2 * np.pi * (v - .25)); q = np.abs((u * 31) % 1 - .5) * 2; blotch = ((.62 - q) * 5).clip(0, 1) * ((back - .15) * 4).clip(0, 1); side = ((.42 - np.abs((u * 31 + .5) % 1 - .5) * 2) * 5).clip(0, 1) * np.exp(-((back - -.05) / .2) ** 2); w = np.maximum(blotch, .8 * side)[..., None]; rim = (np.exp(-((q - .62) / .07) ** 2) * (back > .2))[..., None]
    base = np.array([.40, .33, .24]) * (1 - .5 * rim); col = base * (1 - w) + np.array([.20, .11, .07]) * w; belly = ((-back - .45) * 4).clip(0, 1)[..., None]; col = col * (1 - belly) + np.array([.62, .58, .49]) * belly; col = col * (.72 + .34 * h)[..., None] * (.94 + .12 * np.random.default_rng(3).random((m, n)))[..., None]; cv2.imwrite(str(out / "snake2.png"), (255 * col.clip(0, 1)[::-1, :, ::-1]).astype(np.uint8)); g = cv2.GaussianBlur(h.astype(np.float32), (0, 0), 1); gx, gy = np.gradient(g, axis=1), np.gradient(g, axis=0); N = np.dstack([np.ones_like(g), -2.2 * gy, -2.2 * gx]); N /= np.linalg.norm(N, axis=2, keepdims=True); cv2.imwrite(str(out / "snake2_n.png"), (255 * (N * .5 + .5)[::-1]).astype(np.uint8))


def in_place(k, L, paint, S, c, t, rng, G, add, signs, water, far, parts):
    """Animals beside their holes and water in its hollow."""
    from pxr import UsdGeom

    q = S[BESIDE[k]]; Z = np.array([0, 0, 1.])
    p0, yaw = np.array(q["at"]), q["yaw"]; e = lambda a: np.array([np.cos(a), np.sin(a)]); solid = np.array([(*p.center[:2], max(p.size) / 2) for p in parts if p.kind in ("rock", "offcut", "loose_block", "pier_pad")])
    clear = lambda p, r: t.inside[t.cell(p)] and (np.hypot(solid[:, 0] - p[0], solid[:, 1] - p[1]) > solid[:, 2] + r).all()

    def pellets(n, at, spread, l=.015):
        V, F = ball(1); o = at + rng.normal(0, spread, (n, 2)); P, Q = [], []
        for i, b in enumerate(o):
            a = rng.uniform(0, 3.14); s = V * [l * rng.uniform(.4, .6), .0026, .0026]; s[:, 1] += 18 * s[:, 0] ** 2 * rng.uniform(-1, 1); R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]); P.append(np.c_[s[:, :2] @ R + b, s[:, 2] + float(G(*b)) + .002]); Q.append(F + i * len(V))
        P, Q = np.concatenate(P), np.concatenate(Q); L.mesh("droppings", P, Q, np.zeros((len(P), 2)), L.mat("droppings", (.020, .014, .010), .9), False); signs.append(dict(kind="droppings", at=[*map(float, at), float(G(*at))], count=n))
    if k == "rat":
        run = np.zeros((128, 128, 3)) + [.21, .15, .10]; y_, x_ = np.mgrid[-1:1:128j, -1:1:128j]; cv2.imwrite(str(L.out / "tex/run.png"), (255 * run[..., ::-1]).astype(np.uint8)); cv2.imwrite(str(L.out / "tex/run_a.png"), (255 * .30 * np.clip(1 - np.hypot(x_, y_), 0, 1) ** .7).astype(np.uint8))
        for _ in range(400):
            a = yaw + rng.normal(0, .55); d = rng.uniform(.32, .95); p = p0 + d * e(a)
            if clear(p, .10) and far(p):
                break
        else:
            raise RuntimeError("no room for the rat")
        z = float(np.mean([G(*(p + .05 * e(v))) for v in np.linspace(0, 6.28, 9)])); face = np.degrees(rng.choice([a, a + np.pi]) + rng.normal(0, .5)); L.model("street_rat", (*p, z), face, 1.6); fur(L, f"/World/Details/d{L.n:03d}", rng); add(k, (*p, z + .03), .24, Z); signs.append(dict(kind="burrow", at=[*map(float, p0), float(G(*p0))], r=q["r"]))
        pellets(26, p0 + .30 * e(yaw + .5), .055); pellets(14, p0 + .55 * e(yaw - .4), .09)
        if q.get("exit"):  # trodden run between the two holes
            b = np.array(q["exit"]); signs.append(dict(kind="burrow", at=[*map(float, b), float(G(*b))], r=.8 * q["r"])); s = np.linspace(.06, .94, 26); off = .18 * np.sin(np.pi * s)[:, None] * e(yaw)
            for m in p0 + s[:, None] * (b - p0) + off:
                paint.ground(m, e(rng.uniform(0, 6.28)), .15, .15, "run")
        return
    if k == "snake":
        snake_skin(L.out / "tex"); s = np.linspace(0, 1, 260); length = rng.uniform(.95, 1.25)
        for _ in range(600):
            a0 = yaw + rng.normal(0, .5); p = p0 + rng.uniform(.45, .85) * e(a0); a = 1.25 * np.sin(2 * np.pi * 1.7 * s + rng.uniform(0, 6)) + .5 * np.sin(2 * np.pi * .7 * s + rng.uniform(0, 6)) + rng.uniform(0, 6.28); C = np.c_[np.cos(a), np.sin(a)].cumsum(0) * length / len(s); C += p - C.mean(0)
            if all(clear(v, .03) and np.linalg.norm(v - p0) > .1 for v in C[::12]) and far(C.mean(0)):
                break
        else:
            raise RuntimeError("no room for the snake")
        r = .0145 * np.interp(s, [0, .008, .02, .036, .055, .10, .35, .62, .82, 1], [.20, .52, .72, .80, .55, .66, 1, .92, .55, .08]); flat = .86; from scipy.ndimage import gaussian_filter1d; z = gaussian_filter1d(G(C[:, 0], C[:, 1]), 4) + .001; P = np.c_[C, z + r * flat]; L.tube(k, P, r, L.mat("snake2", rough=.42, tex="snake2.png", bump="snake2_n.png"), flat, 28); h, d = P[8], P[4] - P[12]; d /= np.linalg.norm(d); side = np.cross(d, Z)
        V, F = ball(1)
        for g in (-1, 1):
            L.mesh("snake_eye", V * .0021 + h + g * side * r[8] * .86 + [0, 0, .0032], F, np.zeros((len(V), 2)), L.mat("eye", (.01, .01, .01), .05), False)
        m = C.mean(0); add(k, (*m, float(G(*m)) + .02), np.ptp(C, axis=0).max(), Z); a = yaw + rng.choice([-1, 1]) * 1.0; u = np.linspace(0, 1, 90); w = p0 + (.14 + .42 * u)[:, None] * e(a) + .03 * np.sin(7 * u)[:, None] * e(a + 1.57); L.tube("shed_skin", np.c_[w, G(w[:, 0], w[:, 1]) + .003], .010 * np.interp(u, [0, .1, .8, 1], [.6, 1, .8, .2]), L.mat("shed", (.24, .20, .14), .55, bump="snake2_n.png"), .25, 12); signs.append(dict(kind="snake_hole", at=[*map(float, p0), float(G(*p0))], r=q["r"])); signs.append(dict(kind="shed_skin", at=[*map(float, w[45]), float(G(*w[45]))]))
        return
    P, F, lev, rad = fill(c, G, q, .030 if k == "puddle" else .016); paint.ground(p0, (1, 0), 4.2 * rad, 4.2 * rad, "wet_dirt"); L.mesh("puddle" if k == "puddle" else "pool", P, F, np.zeros((len(P), 2)), water(), False)
    if k == "pipe_leak":
        d = max((p for p in parts if p.kind == "drain"), key=lambda p: p.size[2]); lo, hi = d.bounds(); f = (p0[0] - d.center[0]) / d.size[2]; R = turn(d.rpy); ax = R @ Z; f = (p0[0] - d.center[0]) / ax[0]; zb = (np.array(d.center) + f * ax)[2] - d.size[0] / 2; x, y = p0; wat = L.mat("drip", (.22, .24, .25), .03)
        for i, v in enumerate(np.sort(rng.uniform(.03, .97, 7))):
            zz = zb - (zb - lev) * v; L.tube(f"drip{i}", np.c_[np.full((12, 2), (x, y)), zz + np.linspace(-.0030, .0075, 12)], .0028 * np.sqrt(np.linspace(0, 1, 12)[::1] * 4 * (1 - np.linspace(0, 1, 12)) ** 1.6 + .001), wat)
        L.tube("bead", [[x, y, zb + .002], [x, y, zb - .004], [x, y, zb - .010], [x, y, zb - .013]], [.010, .008, .005, .001], wat); add(k, (x, y, lev + .02), max(2.5 * rad, .4), Z, [(x, y, lev), (x, y, zb)])
    else:
        add(k, (*p0, lev), 2 * rad, Z)


def make(c, parts, out, models, meshes, walls, old=(), issues=True):
    """Writes out/details.usda and out/tex; paints marks into out/look, away from the old marks on the walls; returns (issues and look-alikes, signs, prims of each, painted cm2 of each). issues=False leaves everything out but the look-alikes."""
    out = Path(out); rng = np.random.default_rng(1000 + c["seed"]); textures(rng, out / "tex"); soften(out / "tex"); t = Ground(c, parts); L = Layer(out, models); paint = Marks(out / "look", out / "tex", meshes, walls); G = lambda x, y: house.ground_height(c, x, y); found, signs, used, now = [], [], [], [None]
    S = {q["kind"]: q for q in real_sites(c)}; used += [(np.array(q["at"]), "animal" if q["kind"] in ("rat_burrow", "snake_hole") else "water") for q in S.values()]
    hx, hy = t.half; doors = np.array(real_doors(c)); cells = np.argwhere(t.open); xy = np.c_[t.x[cells[:, 0]], t.y[cells[:, 1]]]; xy = xy[np.linalg.norm(xy[:, None] - doors[None], axis=2).min(1) > 1.6]

    def far(p, d=1.0):
        """Not beside another item; well away from one that could be reported as the same kind."""
        g = CONFUSED[now[0]]; return all(np.linalg.norm(np.asarray(p[:2]) - q) > (1.9 if h in g else d) for q, h in used if not (now[0] in BESIDE and h == ISSUES[now[0]] and np.allclose(q, S[BESIDE[now[0]]]["at"])))

    def floor(d=1.0):
        for _ in range(900):
            p = xy[rng.integers(len(xy))]
            if far(p, d):
                return p, float(G(*p))
        raise RuntimeError("no room left on the floor")

    def on_joist(beside=()):
        """Point on the side of a joist that has clear floor below: centre, normal, joist. beside: kinds of parts that must not run close by in plan."""
        js = [p for p in parts if p.kind == "joist"]
        for _ in range(900):
            p = js[rng.integers(len(js))]; lo, hi = p.bounds(); s = rng.choice([-1, 1]); y = rng.uniform(lo[1] + .4, hi[1] - .4); q = np.array([p.center[0] + s * p.size[0] / 2, y, p.center[2]])
            if any(b.kind in beside and (np.array(b.bounds()[0][:2]) - (.35, .75) < q[:2]).all() and (np.array(b.bounds()[1][:2]) + (.35, .75) > q[:2]).all() for b in parts):
                continue
            if abs(q[0]) < hx - .5 and far(q) and t.open[t.cell(q[:2] + [s * .3, 0])] and not any(b.kind == "blocking" and (b.bounds()[0] - .35 < q).all() and (b.bounds()[1] + .35 > q).all() for b in parts):
                R = turn(p.rpy); q = np.array(p.center) + R @ [s * p.size[0] / 2, y - p.center[1], 0]  # joists are rolled and set by hand: the real face
                if any(b.kind in ("junction_box", "drain", "duct", "duct_boot") and np.linalg.norm(np.array(b.center) - q) < .5 for b in parts if max(b.size) < 1):
                    continue
                return q, R @ [s, 0, 0.], p
        raise RuntimeError("no joist")

    def on_wall(marks=0.):
        """Point on an inside face of the block wall with free floor in front, at least so far from old marks on the wall."""
        W = house.walls(c); bt = c["block"]["t"] * house.IN; op = house.openings(c)
        for _ in range(900):
            n = rng.choice(["south", "north", "west", "east"]); ax, fixed, half = W[n]; s = rng.uniform(-half + .6, half - .6); nrm = np.zeros(3); nrm[1 - ax] = -np.sign(fixed); q = np.zeros(3); q[ax], q[1 - ax] = s, fixed + nrm[1 - ax] * bt / 2; q[2] = .32
            if far(q) and not any(np.linalg.norm(np.array(m["at"][:2]) - q[:2]) < marks for m in old) and not any(a - .7 < s < b + .7 and k != "vent" for a, b, _, _, k in op[n]) and t.open[t.cell((q + .45 * nrm)[:2])]:
                return q, nrm
        raise RuntimeError("no wall")

    def add(kind, at, size, normal, line=None):
        found.append(dict(item=kind, kind=ISSUES.get(kind, "lookalike"), at=[round(float(v), 3) for v in at], size=round(float(size), 3), normal=[round(float(v), 3) for v in normal], **({"line": [[round(float(v), 3) for v in p] for p in line]} if line is not None else {}))); used.append((np.array(at[:2], float), ISSUES.get(kind, kind)))
    mud = c["seed"] % 2 == 0; water = lambda: L.mat("water", (.026, .018, .011) if mud else (.010, .008, .006), .015)  # muddy in even houses, clear in odd ones
    Z = np.array([0, 0, 1.]); prims, shown = {}, {}
    for k in [k for k in ISSUES if issues] + list(LOOKALIKES):
        now[0], first = k, L.n + 1; paint.shown.clear()
        yaw = rng.uniform(0, 2 * np.pi); e = np.array([np.cos(yaw), np.sin(yaw)])
        if k in BESIDE:
            in_place(k, L, paint, S, c, t, rng, G, add, signs, water, far, parts)
        elif k == "coiled_cable":
            p, z = floor(); s = np.linspace(0, 1, 160); a = 2 * np.pi * 3.2 * s; q = np.c_[np.cos(a), np.sin(a)] * (.13 + .009 * np.sin(1.3 * a + 1) + .006 * np.sin(2.7 * a))[:, None]; r = np.full(len(s), .006)
            C = np.c_[q + p, G(q[:, 0] + p[0], q[:, 1] + p[1]) + r * .8 + .010 * np.floor(3.2 * s)]; L.tube(k, C, r, L.mat("rubber", (.02, .02, .02), .5), .85); add(k, (*p, z + .02), np.ptp(q, axis=0).max(), Z)
        elif k == "wasp_nest":
            q, n, j = on_joist(); u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 33), np.linspace(0, np.pi, 17)); R = .075; P = np.stack([R * np.sin(v) * np.cos(u), R * np.sin(v) * np.sin(u), 1.15 * R * np.cos(v)], -1).reshape(-1, 3) * (1 + .05 * np.sin(9 * v.ravel()))[:, None]; b = q + n * .10; b[2] = j.bounds()[1][2] - .08; i, m = np.meshgrid(range(16), range(32), indexing="ij"); f = (i * 33 + m).ravel()
            L.mesh(k, P + b, np.stack([f, f + 33, f + 34, f + 1], 1), np.c_[u.ravel() / 6.283, v.ravel() / 3.1416], L.mat("nest", rough=.95, tex="nest.png")); add(k, b, .16, -Z)
        elif k in ("scorched_joist", "rotted_joist", "split_joist", "mould", "wood_knots"):
            q, n, j = on_joist(); up = turn(j.rpy) @ Z; H = j.size[2]; lay = lambda P: (P - q) @ turn(j.rpy).T + q
            if k == "scorched_joist":  # charred by heat, long cold
                paint.wood(L, q, n, up, .38, H * .97, "char")
            elif k == "split_joist":
                s = np.linspace(-.35, .35, 60); wob = .012 * np.interp(s, np.linspace(-.35, .35, 14), rng.standard_normal(14)); zc = q[2] - .02 + .10 * s + wob; w = .0025 * np.clip(1 - (np.abs(s) / .36) ** 2, .05, 1); y = q[1] + s; x = np.full(60, q[0] + .0025 * n[0]); P = np.r_[np.c_[x, y, zc - w], np.c_[x, y, zc + w]]; i = np.arange(59); L.mesh(k, lay(P), np.stack([i, i + 1, i + 61, i + 60], 1), np.zeros((120, 2)), L.mat("gap", (.012, .008, .005), 1.0), False)
                x2 = x + .0005 * n[0]; P = np.r_[np.c_[x2, y, zc + w], np.c_[x2, y, zc + w + .0008]]; L.mesh(k + "_edge", lay(P), np.stack([i, i + 1, i + 61, i + 60], 1), np.zeros((120, 2)), L.mat("fresh", (.85, .68, .42), .8), False)
            else:
                paint.wood(L, q, n, up, dict(rotted_joist=.6, mould=.7, wood_knots=.35)[k], H * .97, dict(rotted_joist="rot", mould="mould", wood_knots="knots")[k])
            add(k, q, dict(scorched_joist=.38, split_joist=.7, rotted_joist=.6, mould=.6, wood_knots=.3)[k], n)
        elif k == "hot_cable":  # a cable stapled under a joist that has overheated: jacket browned in the middle, wood scorched above it
            q, n, j = on_joist(("drain", "drain_hub", "duct", "flex_duct", "duct_boot", "pex", "cable", "lv_cable", "girder", "condensate", "blocking")); R = turn(j.rpy); y = np.linspace(-.4, .4, 81); w = np.array(j.center) + (np.c_[.004 * np.sin(9 * y), q[1] - j.center[1] + y, np.full(81, -j.size[2] / 2)]) @ R.T; down = -(R @ Z); C = w + .0065 * down; mid = w[40]
            side = j.size[0] / 2 + .007; turnup = lambda s: np.array([[0, .02, 0], [.6 * side, .05, 0], [side, .07, .012], [side, .08, .05], [side, .08, j.size[2] - .012]]) * [1, s, 1] @ R.T  # both ends go up beside the joist to the floor above
            T = np.r_[(C[-1] + turnup(1))[::-1], C[::-1], C[0] + turnup(-1)]; L.tube(k, T, np.full(len(T), .0055), L.mat("jacket", (.62, .55, .22), .5)); paint.wood(L, mid, down, R @ [1., 0, 0], .60, j.size[0] * .86, "scorch", off=.0008)
            for lo, hi, rgb, d in ((12, 69, (.26, .15, .06), .0058), (24, 57, (.045, .03, .022), .0061)):
                L.tube(k, C[lo:hi], np.full(hi - lo, d), L.mat(f"jacket{lo}", rgb, .7))
            add(k, C[40], .8, down, [C[0], C[-1]])
        elif k == "dark_dirt":
            p, z = floor(); w = rng.uniform(.5, .8); paint.ground(p, e, w, w, "dark_dirt"); add(k, (*p, z), w, Z)
        elif k in ("damp_block", "block_crack", "mud_tubes"):
            q, n = on_wall(1.1 if k == "damp_block" else .3); r = np.cross(Z, n)
            if k == "damp_block":
                q[2] = .24; paint.wall(q, n, .9, .55, "damp"); paint.wall(q, n, 1.0, .6, "efflorescence"); add(k, q, .9, n)
            elif k == "block_crack":  # follows the joints: along the bed joint, then up the head joint
                bh, bl = c["block"]["h"] * house.IN, c["block"]["l"] * house.IN; z0 = bh; s0 = -bl * .75; pts = []
                for i in range(3):
                    pts += [(s0 + i * bl / 2, z0 + i * bh), (s0 + (i + 1) * bl / 2, z0 + i * bh)]
                pts.append((s0 + 3 * bl / 2, min(z0 + 3 * bh, .79))); D = np.concatenate([np.linspace(a, b, 24) for a, b in zip(pts[:-1], pts[1:])]); D += .0022 * np.c_[np.interp(np.arange(len(D)), np.arange(0, len(D), 4), rng.standard_normal(-(-len(D) // 4))), np.interp(np.arange(len(D)), np.arange(0, len(D), 4), rng.standard_normal(-(-len(D) // 4)))]; g = np.gradient(D, axis=0); g /= np.linalg.norm(g, axis=1, keepdims=True).clip(1e-9); w = np.interp(np.arange(len(D)), [0, len(D) - 1], [.0005, .0017]); m = np.c_[-g[:, 1], g[:, 0]] * w[:, None]
                base = np.array([q[0], q[1], 0]) + .0025 * n; to = lambda d: base + d[:, :1] * r + d[:, 1:] * Z; i = np.arange(len(D) - 1); K = len(D); L.mesh(k, np.r_[to(D - m), to(D + m)], np.stack([i, i + 1, i + K + 1, i + K], 1), np.zeros((2 * K, 2)), L.mat("gap", (.012, .008, .005), 1.0), False); add(k, (q[0], q[1], .45), 1.0, n)
            else:
                for i in range(3):  # thin, branching, the colour of the soil
                    s = np.linspace(0, 1, 160); o = .07 * (i - 1) + .035 * cv2.resize(rng.standard_normal((9, 1)).astype(np.float32), (1, 160), interpolation=cv2.INTER_CUBIC)[:, 0] + .0015 * rng.standard_normal(160).cumsum() * .3; C = np.array([q[0], q[1], 0]) + .0015 * n + o[:, None] * r + 0 * Z; g0 = float(G(C[0, 0], C[0, 1])) - .003; C[:, 2] = g0 + s * (rng.uniform(.45, .78) - g0); L.tube(k, C, .0034 + .0016 * noise(rng, 160, 40)[0], L.mat("mudtube", (.115, .075, .048), 1.0), 1.0, 9)
                add(k, (*q[:2], .32), .7, n)
        elif k == "garden_hose":
            p, z = floor(); b = L.model("garden_hose_wall_mounted_01", (*p, z), np.degrees(yaw), lay=G); add(k, (*p, z + b[1] / 2), max(b), Z)
        elif k == "work_glove_rag":  # crumpled cloth
            p, z = floor(); u, v = np.meshgrid(np.linspace(-1, 1, 40), np.linspace(-1, 1, 40), indexing="ij"); hgt = .05 * noise(rng, 40, 5, 3) * np.clip(1.3 - np.hypot(u, v), 0, 1); a = p[0] + .13 * u * (1 + .2 * noise(rng, 40, 3)), p[1] + .10 * v; i, j = np.meshgrid(range(39), range(39), indexing="ij"); f = (i * 40 + j).ravel(); L.mesh(k, np.c_[a[0].ravel(), a[1].ravel(), (G(a[0], a[1]) + .004 + hgt).ravel()], np.stack([f, f + 40, f + 41, f + 1], 1), np.zeros((1600, 2)), L.mat("cloth", (.45, .40, .30), .95)); add(k, (*p, z + .03), .26, Z)
        prims[k] = [f"/World/Details/d{n:03d}" for n in range(first, L.n + 1)]; shown[k] = max(paint.shown, default=None)
    paint.save(); L.stage.GetRootLayer().Save(); return found, signs, prims, shown
