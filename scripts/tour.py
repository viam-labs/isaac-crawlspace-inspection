"""Move the inspection camera through the views in scripts/views.json, save every picture, and join the depth pictures into one scan.
usage: python scripts/tour.py [--out tour] [--views scripts/views.json]
Needs VIAM_ADDRESS, VIAM_API_KEY_ID and VIAM_API_KEY. Views already saved are skipped, so a tour that was cut off goes on where it stopped.
It shows that the scene can be scanned completely; it is not a way to do the inspection, because its views were planned from the layout of the house."""
import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from viam.components.camera import Camera
from viam.components.generic import Generic
from viam.robot.client import RobotClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from score.cloud import depth_picture, points, thin, write_pcd

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="tour"); ap.add_argument("--views", default=str(ROOT / "scripts/views.json")); ap.add_argument("--far", type=float, default=4.0, help="use depth up to this many metres"); a = ap.parse_args()

async def look(world, camera, view):
    """Two reads: the first one after a move can still show blurred surfaces."""
    await world.do_command({"command": "set_prop_pose", "prop": "mount", **view}); await camera.get_images(); images, _ = await camera.get_images(); im = {i.name: i for i in images}; return im["color"].data, im["depth"].data


async def main():
    views = json.loads(Path(a.views).read_text()); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); t0 = time.time(); n = 0
    robot = await RobotClient.at_address(os.environ["VIAM_ADDRESS"], RobotClient.Options.with_api_key(api_key=os.environ["VIAM_API_KEY"], api_key_id=os.environ["VIAM_API_KEY_ID"]))
    try:
        bad = [f"{r.name.name}: {r.error}" for r in (await robot.get_machine_status()).resources if r.error]
        if bad or "sim-world" not in {n.name for n in robot.resource_names}:
            raise SystemExit("the simulator is not ready; wait a minute and try again\n" + "\n".join(bad[:3]))
        world, camera = Generic.from_robot(robot, "sim-world"), Camera.from_robot(robot, "inspection-camera"); k = (await camera.get_properties()).intrinsic_parameters; before = (await world.do_command({"command": "status"}))["perf_totals"]
        for i, v in enumerate(views):
            f = out / f"view_{i:03d}.npz"
            if f.exists():
                continue
            color, depth = await look(world, camera, v); (out / f"view_{i:03d}.jpg").write_bytes(color); part = out / "part.npz"; np.savez_compressed(part, points=thin(points(depth_picture(depth), k, v, a.far)).astype(np.float32), view=json.dumps(v)); part.replace(f); n += 1
            if n % 20 == 0:
                print(f"{i + 1} of {len(views)} views, {(time.time() - t0) / n:.1f} s each", flush=True)
        after = (await world.do_command({"command": "status"}))["perf_totals"]; wall = after["playing_loop_s"] - before["playing_loop_s"]
        print(f"{n} views in {time.time() - t0:.0f} s; the simulation ran at {(after['sim_s'] - before['sim_s']) / wall:.2f} of real time" if n and wall > 0 else "every view was already saved")
    finally:
        await robot.close()
    P = np.zeros((0, 3))
    for i in range(len(views)):
        P = thin(np.r_[P, np.load(out / f"view_{i:03d}.npz")["points"]])
    write_pcd(out / "scan.pcd", P); print("wrote", out / "scan.pcd", len(P), "points. Score it: python -m score.score --scan", out / "scan.pcd", "--findings findings.json")


if __name__ == "__main__":
    asyncio.run(main())
