"""Write machine.json to a machine as its whole config, and print the machine's address for the other scripts.
usage: python scripts/set_config.py --machine-id MACHINE_ID [--config machine.json]
Needs VIAM_API_KEY_ID and VIAM_API_KEY of a key that may edit the machine (for example one from `viam machines api-key create --machine-id MACHINE_ID --name scripts`)."""
import argparse
import asyncio
import json
import os
from pathlib import Path

from viam.app.viam_client import ViamClient
from viam.rpc.dial import DialOptions

ap = argparse.ArgumentParser(); ap.add_argument("--machine-id", required=True); ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "machine.json")); a = ap.parse_args()


async def main():
    cfg = json.loads(Path(a.config).read_text()); client = await ViamClient.create_from_dial_options(DialOptions.with_api_key(os.environ["VIAM_API_KEY"], os.environ["VIAM_API_KEY_ID"]))
    try:
        part = next(p for p in await client.app_client.get_robot_parts(a.machine_id) if p.main_part); await client.app_client.update_robot_part(part.id, part.name, cfg)
        print(f"config written to {part.name}: {len(cfg['components'])} components\nexport VIAM_ADDRESS={part.fqdn}")
    finally:
        client.close()


asyncio.run(main())
