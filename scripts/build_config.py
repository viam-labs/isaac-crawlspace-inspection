"""Write the machine config: python scripts/build_config.py --org ORG_ID --package NAME --version V [--out machine.json]"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scene import house
from scene.ground import Ground
from scene.looks import turn

ap = argparse.ArgumentParser(); ap.add_argument("--org", required=True); ap.add_argument("--package", default="crawlspace-inspection-assets"); ap.add_argument("--version", required=True); ap.add_argument("--module-version", default="0.0.8"); ap.add_argument("--out", default="machine.json"); a = ap.parse_args()
PKG, W, WARM, DAY = "${packages.archive.%s}" % a.package, "sim-world", [1, .95, .85], [.78, .88, 1]
c = house.load(); parts = house.build(c); t = Ground(c, parts); hard = [p for p in parts if p.collide]


def clear(P, r):
    return all(np.linalg.norm((np.abs((P - np.array(p.center)) @ turn(p.rpy)) - np.array(p.size) / 2).clip(0)) > r for p in hard)


def near(x, y, z, r):
    """The free place nearest to (x, y) at height z."""
    d = np.array([(i, j) for i in np.arange(-1, 1.01, .05) for j in np.arange(-1, 1.01, .05)]); d = d[np.argsort(np.linalg.norm(d, axis=1), kind="stable")]
    return next([round(float(x + i), 3), round(float(y + j), 3), z] for i, j in d if clear(np.array([x + i, y + j, z]), r))


def quat(at, to):
    """Orientation of a camera at `at` looking at `to`: its z axis along the view, x to the right, y down."""
    f = np.subtract(to, at).astype(float); f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1.]); r /= np.linalg.norm(r); R = np.c_[r, np.cross(f, r), f]; w = np.sqrt(max(0, 1 + np.trace(R))) / 2
    if w > 1e-3:
        q = [w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)]
    else:
        v, E = np.linalg.eigh(R + R.T); k = E[:, -1]; q = [0, *k]
    return {"type": "quaternion", "value": dict(zip("wxyz", (round(float(v), 6) for v in q)))}


lights = [{"type": "point", "position": near(x, y, .72, .06), "color": WARM} for x, y in [(x, y) for x in (-6, -3.1, -.2, 2.9, 5.8) for y in (-3.1, -.75, .75, 3.1)] + [(-4.4, 3.95)]]  # one more over the deep trench
hx, hy = t.half
for name, d in c["doors"].items():  # daylight just outside each access door
    s, w = d["pos"] * house.IN, d["wall"]; lights.append({"type": "point", "position": [round(float(v), 3) for v in {"west": (-hx - .6, s, .6), "east": (hx + .6, s, .6), "south": (s, -hy - .6, .6), "north": (s, hy + .6, .6)}[w]], "color": DAY})
world = {"name": W, "model": "viam-labs:isaac-sim:world", "type": "generic", "attributes": {"headless": True, "livestream": False, "usd_stage": f"{PKG}/stage.usda", "physics_dt": 1 / 60, "rendering_dt": 1 / 15, "real_time": True, "boot_timeout_sec": 900, "camera_idle_sec": .5,
         "lighting": {"lights": lights}, "props": [{"type": "usd", "name": "mount", "usd_path": f"{PKG}/mount.usda", "position": near(-1.35, .65, .43, .15)}]}}
comps = [world, {"name": "inspection-camera", "model": "viam-labs:isaac-sim:camera", "type": "camera", "depends_on": [W], "attributes": {"world": W, "parent_prim": "/World/mount", "local_position": [0, 0, 0], "local_orientation_rpy_deg": [90, 0, -90], "width": 1280, "height": 720, "fov_deg": 80, "depth": True}}]
for ns, sy in (("south", -1), ("north", 1)):
    for ew, sx in (("west", -1), ("east", 1)):
        at = near(sx * (hx - .75), sy * (hy - .75), .5, .15); comps.append({"name": f"{ns}-{ew}-camera", "model": "viam-labs:isaac-sim:camera", "type": "camera", "depends_on": [W], "frame": {"parent": "world", "translation": dict(zip("xyz", (round(1000 * v, 1) for v in at))), "orientation": quat(at, [sx * (hx - 4), sy * (hy - 2.6), .1])},
                      "attributes": {"world": W, "width": 1280, "height": 720, "fov_deg": 80}})
cfg = {"modules": [{"type": "registry", "name": "isaac-sim", "module_id": "viam-labs:isaac-sim", "version": a.module_version, "first_run_timeout": "2h0m0s"}], "packages": [{"name": a.package, "package": f"{a.org}/{a.package}", "type": "archive", "version": a.version}], "components": comps, "services": []}
Path(a.out).write_text(json.dumps(cfg, indent=1) + "\n"); print("wrote", a.out, len(comps), "components,", len(lights), "lights")
