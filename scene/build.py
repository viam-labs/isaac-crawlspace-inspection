"""Build the whole scene from house.yaml: python -m scene.build [--sources DIR] [--out build/scene]

Writes stage.usda (the file to load), house.usdc, details.usdc, tex/, and truth/issues.json. Stops if a placed item does not lie on its surface."""
import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils, Vt

from scene import house, issues, looks
from scene.check import check_placed
from scene.ground import measure
from scene.labels import check

# fallback colour, roughness, texture set (Poly Haven id), metres per texture repeat
MATERIALS = {
    "dirt": ((.24, .17, .11), .95, "brown_mud_dry", 1.6), "cmu": ((.42, .41, .39), .9, "concrete_wall_007", 1.2),
    "mortar": ((.36, .35, .33), .95, None, 1), "concrete": ((.45, .44, .42), .9, "concrete_floor_02", 1.5),
    "wood": ((.66, .49, .29), .85, "framing_pine", 1.2), "pt_wood": ((.40, .42, .25), .85, "framing_pine", 1.2),
    "osb": ((.60, .45, .27), .85, "plywood", 1.6), "plywood": ((.62, .48, .31), .8, "plywood", 1.6),
    "metal": ((.55, .56, .57), .4, None, 1), "pvc": ((.85, .85, .83), .35, None, 1), "duct": ((.62, .63, .65), .35, None, 1),
    "flex": ((.55, .56, .60), .5, None, 1), "pex_red": ((.6, .05, .04), .4, None, 1), "pex_blue": ((.04, .1, .55), .4, None, 1),
    "cable": ((.75, .68, .35), .5, None, 1), "insulation": ((.78, .52, .55), .95, None, 1), "siding": ((.70, .72, .72), .7, None, 1),
    "duct_wrap": ((.62, .63, .66), .35, None, 1), "copper": ((.55, .27, .15), .35, None, 1), "brass": ((.55, .43, .18), .35, None, 1), "red": ((.5, .03, .02), .5, None, 1), "white": ((.8, .8, .77), .5, None, 1), "foam": ((.05, .05, .055), .9, None, 1),
    "cable_white": ((.78, .78, .74), .5, None, 1), "lv": ((.12, .16, .4), .5, None, 1), "galv": ((.5, .51, .52), .4, None, 1), "box_blue": ((.05, .16, .5), .5, None, 1), "bulb": ((.85, .85, .82), .2, None, 1), "stone": ((.33, .29, .25), .9, "concrete_floor_02", .5),
}


def material(stage, name, tex_dir):
    rgb, rough, tex, scale = MATERIALS[name]
    m = UsdShade.Material.Define(stage, f"/World/Looks/{name}"); s = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/Shader")
    s.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    s.SetSourceAsset("OmniPBR.mdl", "mdl"); s.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    T = Sdf.ValueTypeNames
    s.CreateInput("diffuse_color_constant", T.Color3f).Set(Gf.Vec3f(*rgb))
    s.CreateInput("reflection_roughness_constant", T.Float).Set(rough)
    s.CreateInput("metallic_constant", T.Float).Set(0.6 if name in ("metal", "duct", "galv", "copper", "brass", "duct_wrap") else 0.0)
    files = {k: Path(tex_dir) / f"{tex}_{k}.jpg" for k in ("diff", "nor_gl", "rough")} if tex and tex_dir else {}
    if files and files["diff"].exists():  # triplanar in world space: the parts carry no UVs
        s.CreateInput("diffuse_texture", T.Asset).Set(str(files["diff"].resolve()))
        if name == "pt_wood":
            s.CreateInput("diffuse_tint", T.Color3f).Set(Gf.Vec3f(.72, .80, .52))
        if name != "dirt":  # the ground has its own coordinates: projection changes direction on slopes and leaves blotches
            s.CreateInput("project_uvw", T.Bool).Set(True); s.CreateInput("world_or_object", T.Bool).Set(True)
        s.CreateInput("texture_scale", T.Float2).Set(Gf.Vec2f(1 / scale, 1 / scale))
        if files["nor_gl"].exists():
            s.CreateInput("normalmap_texture", T.Asset).Set(str(files["nor_gl"].resolve()))
    for out in (m.CreateSurfaceOutput("mdl"), m.CreateDisplacementOutput("mdl"), m.CreateVolumeOutput("mdl")):
        out.ConnectToSource(s.ConnectableAPI(), "out")
    return m


def ground(stage, c, mat):
    g = dict(c["ground"], cell_m=.02); hx, hy = c["length"] * house.IN / 2 + g["margin_m"], c["width"] * house.IN / 2 + g["margin_m"]
    xs, ys = np.arange(-hx, hx + 1e-9, g["cell_m"]), np.arange(-hy, hy + 1e-9, g["cell_m"])
    X, Y = np.meshgrid(xs, ys, indexing="ij"); Z = house.ground_height(c, X, Y); nx, ny = X.shape
    i, j = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing="ij"); q = (i * ny + j).ravel()
    m = UsdGeom.Mesh.Define(stage, "/World/Ground")
    pts = np.stack([X, Y, Z], -1).reshape(-1, 3).astype(np.float32)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.stack([q, q + ny, q + ny + 1, q + 1], 1).ravel().astype(np.int32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(q.size, 4, np.int32)))
    gx, gy = np.gradient(Z, xs, ys); N = np.stack([-gx, -gy, np.ones_like(Z)], -1).reshape(-1, 3); m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy((N / np.linalg.norm(N, axis=1, keepdims=True)).astype(np.float32))); m.SetNormalsInterpolation("vertex")  # smooth shading, no facets
    UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(Vt.Vec2fArray.FromNumpy(pts[:, :2].copy()))
    m.CreateSubdivisionSchemeAttr("none"); m.CreateExtentAttr([Gf.Vec3f(*map(float, pts.min(0))), Gf.Vec3f(*map(float, pts.max(0)))])
    UsdPhysics.CollisionAPI.Apply(m.GetPrim()); UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("none")
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    return xs, ys, Z


MOUNT = """#usda 1.0
(
    defaultPrim = "Mount"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "Mount" (kind = "component")
{
    def SphereLight "Lamp" (prepend apiSchemas = ["ShapingAPI"])
    {
        float inputs:intensity = 500000
        float inputs:radius = 0.03
        color3f inputs:color = (1, 0.95, 0.88)
        float inputs:shaping:cone:angle = 65
        float inputs:shaping:cone:softness = 0.4
        double3 xformOp:translate = (0, 0.08, 0.05)
        float3 xformOp:rotateXYZ = (0, -90, 0)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ"]
    }
}
"""  # carries the inspection camera and its lamp; moved with set_prop_pose


def build(out, sources, truth):
    out, sources = Path(out), Path(sources); shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True); textures = sources / "textures"; c = house.load(); parts = house.build(c); check(p.kind for p in parts)
    stage = Usd.Stage.CreateNew(str(out / "house.usdc"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/World"); stage.SetDefaultPrim(root.GetPrim())
    mats = {n: material(stage, n, textures) for n in MATERIALS}
    phys = UsdShade.Material.Define(stage, "/World/Looks/physics_ground"); pm = UsdPhysics.MaterialAPI.Apply(phys.GetPrim())
    pm.CreateStaticFrictionAttr(0.8); pm.CreateDynamicFrictionAttr(0.7); pm.CreateRestitutionAttr(0.0)
    n = Counter()
    for p in parts:
        path = f"/World/House/{p.kind}/{p.kind}_{n[p.kind]:03d}"; n[p.kind] += 1
        if p.shape == "box":
            g = UsdGeom.Cube.Define(stage, path); g.CreateSizeAttr(1.0); g.CreateExtentAttr([(-.5,) * 3, (.5,) * 3])
        elif p.shape == "rock":
            g = UsdGeom.Sphere.Define(stage, path); g.CreateRadiusAttr(.5); g.CreateExtentAttr([(-.5,) * 3, (.5,) * 3])
        else:
            g = UsdGeom.Cylinder.Define(stage, path); g.CreateRadiusAttr(.5); g.CreateHeightAttr(1.0); g.CreateAxisAttr("Z")
            g.CreateExtentAttr([(-.5,) * 3, (.5,) * 3])
        x = UsdGeom.Xformable(g)
        x.AddTranslateOp().Set(Gf.Vec3d(*p.center))
        if any(p.rpy):
            x.AddRotateXYZOp().Set(Gf.Vec3f(*p.rpy))
        x.AddScaleOp().Set(Gf.Vec3f(*p.size))
        prim = g.GetPrim(); UsdShade.MaterialBindingAPI.Apply(prim).Bind(mats[p.material])
        prim.CreateAttribute("part:kind", Sdf.ValueTypeNames.Token).Set(p.kind)
        if p.collide:
            UsdPhysics.CollisionAPI.Apply(prim)
            if p.shape == "rock":
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
    xs, ys, Z = ground(stage, c, mats["dirt"])
    for prim in (stage.GetPrimAtPath("/World/Ground"), stage.GetPrimAtPath("/World/House")):
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(phys, materialPurpose="physics")
    marks, meshes, walls = looks.build(stage, c, parts, out / "look", textures); stage.GetRootLayer().Save()
    found, signs, prims, shown = issues.make(c, parts, out, sources / "models", meshes, walls, marks); report = check_placed(out / "details.usda", c, parts, found, prims, shown)
    pack(out); w = lambda p: [round(float(v), 3) for v in p]
    Path(truth).parent.mkdir(parents=True, exist_ok=True); Path(truth).write_text(json.dumps(dict(seed=c["seed"], units="metres", issues=[q for q in found if q["kind"] != "lookalike"], lookalikes=[q for q in found if q["kind"] == "lookalike"], signs=[dict(q, at=w(q["at"])) for q in signs], harmless_marks=marks), indent=1) + "\n")
    pieces, floor = measure(c, parts, Path(truth).parent / "space.npz"); print(f"wall in {pieces} pieces, {floor:.1f} m2 of open ground")
    print(f"{len(parts)} parts, ground {Z.shape}, z {Z.min():.3f}..{Z.max():.3f}, {len(found)} items placed"); print("\n".join(report))


def plain(f):
    """The picture without what cameras and programs write into it (names, dates, programs)."""
    b = f.read_bytes()
    if b[:2] != b"\xff\xd8":
        return b
    out, i = [b[:2]], 2
    while b[i + 1] != 0xDA:  # up to the picture itself, keep only what is needed to read it
        n = 2 + int.from_bytes(b[i + 2:i + 4], "big"); keep = not (0xE1 <= b[i + 1] <= 0xEF or b[i + 1] == 0xFE) or b[i + 1] == 0xEE; keep and out.append(b[i:i + n]); i += n
    return b"".join(out) + b[i:]


def pack(out):
    """All pictures in tex/ under neutral names, all paths relative, one stage file on top."""
    (out / "tex").rename(out / "raw"); (out / "tex").mkdir(); names = {}

    def path(p):
        if not p or p.endswith(".mdl"):
            return p
        f = Path(p); f = f if f.exists() else out / "raw" / f.name
        if f not in names:
            k = f.name if f.parent.name == "look" and not f.stem.startswith("wood") else issues.neutral(f.stem) + f.suffix; assert k not in names.values(), k; names[f] = k; (out / "tex" / k).write_bytes(plain(f))
        return "./tex/" + names[f]
    for a, b in (("house.usdc", "house.usdc"), ("details.usda", "details.usdc")):
        src = Sdf.Layer.FindOrOpen(str(out / a)); new = Sdf.Layer.CreateAnonymous(".usdc"); new.TransferContent(src); UsdUtils.ModifyAssetPaths(new, path); del src; (out / a).unlink(); new.Export(str(out / b))
    root = Sdf.Layer.CreateNew(str(out / "stage.usda")); root.subLayerPaths = ["./details.usdc", "./house.usdc"]; root.defaultPrim = "World"; root.pseudoRoot.SetInfo("metersPerUnit", 1.0); root.pseudoRoot.SetInfo("upAxis", "Z"); root.Save()
    shutil.rmtree(out / "raw"); shutil.rmtree(out / "look"); (out / "mount.usda").write_text(MOUNT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--sources", default="assets/source"); ap.add_argument("--out", default="build/scene"); ap.add_argument("--truth", default="truth/issues.json"); a = ap.parse_args(); build(a.out, a.sources, a.truth)
