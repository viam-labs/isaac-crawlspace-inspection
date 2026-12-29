"""Pack the built scene, upload it to your own organization as a Viam File (an archive package), and write a machine config that uses it.
usage: python scripts/upload_assets.py --org-id ORG_ID --version 0.0.1 [--name crawlspace-inspection-assets] [--out machine.mine.json]
Build the scene first (python -m scene.build). Needs the `viam` CLI, logged in."""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from pack import pack

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--org-id", required=True); ap.add_argument("--version", required=True); ap.add_argument("--name", default="crawlspace-inspection-assets"); ap.add_argument("--out", default="machine.mine.json"); a = ap.parse_args()
with tempfile.TemporaryDirectory() as d:
    arc = Path(d) / "scene.tar.gz"; print("%d files, %d bytes, sha256 %s" % pack(ROOT / "build/scene", arc))
    subprocess.run(["viam", "packages", "upload", "--path", str(arc), "--org-id", a.org_id, "--name", a.name, "--version", a.version, "--type", "archive"], check=True, stdout=subprocess.DEVNULL)
subprocess.run([sys.executable, str(ROOT / "scripts/build_config.py"), "--org", a.org_id, "--package", a.name, "--version", a.version, "--out", a.out], check=True)
print("uploaded", f"{a.org_id}/{a.name}", a.version, "- use", a.out, "as the machine's config")
