"""Pack the built scene into one archive: python scripts/pack.py [--scene build/scene] [--out build/crawlspace.tar.gz]. The same files always give the same archive, and it carries no user or group names."""
import argparse
import gzip
import hashlib
import tarfile
from pathlib import Path

ALLOWED = {".usda", ".usdc", ".png", ".jpg"}


def pack(scene, out):
    scene, out = Path(scene), Path(out); files = sorted(p for p in scene.rglob("*") if p.is_file()); bad = [p for p in files if p.suffix not in ALLOWED]; assert files and not bad, f"only {sorted(ALLOWED)} files belong in the scene: {bad}"

    def clean(t):
        t.uid = t.gid = 0; t.uname = t.gname = ""; t.mtime = 0; t.mode = 0o644; return t
    with open(out, "wb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0, compresslevel=6) as z, tarfile.open(fileobj=z, mode="w") as tar:
        for p in files:
            tar.add(p, arcname=str(p.relative_to(scene)), filter=clean)
    return len(files), out.stat().st_size, hashlib.sha256(out.read_bytes()).hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--scene", default="build/scene"); ap.add_argument("--out", default="build/crawlspace.tar.gz"); a = ap.parse_args(); print("%d files, %d bytes, sha256 %s" % pack(a.scene, a.out))
