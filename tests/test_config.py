"""The camera's start position and the README's example are in open space, with something further off than a wall in front of the lens."""
import json
import re
from pathlib import Path

import numpy as np

from scene import house
from scene.looks import turn

ROOT = Path(__file__).resolve().parents[1]
HARD = [p for p in house.build(house.load()) if p.collide]


def room(at):
    """Distance from a point to the nearest solid part; 0 when it is inside one."""
    return min(np.linalg.norm((np.abs((np.array(at) - np.array(p.center)) @ turn(p.rpy)) - np.array(p.size) / 2).clip(0)) for p in HARD)


def ahead(w, x, y, z):
    return np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])


def check(at, q):
    assert room(at) > .15
    assert all(room(np.array(at) + d * ahead(*q)) > .1 for d in np.arange(.1, .65, .05))


def test_a_point_in_a_pier_has_no_room():
    assert room([0, .9, .35]) == 0


def test_start_position():
    world = next(c for c in json.loads((ROOT / "machine.json").read_text())["components"] if c["name"] == "sim-world")
    check(next(p for p in world["attributes"]["props"] if p["name"] == "mount")["position"], (1, 0, 0, 0))


def test_readme_example():
    v = json.loads(re.search(r'\{"command": "set_prop_pose".*\}', (ROOT / "README.md").read_text())[0]); q = v["orientation_wxyz"]
    assert abs(np.linalg.norm(q) - 1) < 1e-3
    check(v["position"], q); f = ahead(*q); assert abs(f[0]) < .01 and f[1] > 0 and abs(f[2] + .5) < .01
