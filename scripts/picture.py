"""Save one picture from a camera.
usage: python scripts/picture.py CAMERA [--out tour/CAMERA.jpg]
Needs VIAM_ADDRESS, VIAM_API_KEY_ID and VIAM_API_KEY. CAMERA is a camera's name in machine.json, for example south-west-camera."""
import argparse
import asyncio
import os
from pathlib import Path

from viam.components.camera import Camera
from viam.robot.client import RobotClient

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("camera"); ap.add_argument("--out"); a = ap.parse_args()


async def main():
    robot = await RobotClient.at_address(os.environ["VIAM_ADDRESS"], RobotClient.Options.with_api_key(api_key=os.environ["VIAM_API_KEY"], api_key_id=os.environ["VIAM_API_KEY_ID"]))
    try:
        camera = Camera.from_robot(robot, a.camera); await camera.get_images(); images, _ = await camera.get_images()  # the first picture can be blurred
        out = Path(a.out or f"tour/{a.camera}.jpg"); out.parent.mkdir(parents=True, exist_ok=True); out.write_bytes(next(i for i in images if i.name != "depth").data); print("wrote", out)
    finally:
        await robot.close()


asyncio.run(main())
