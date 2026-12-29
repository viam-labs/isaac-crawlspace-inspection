"""Score an inspection of the crawlspace.

    python -m score.score --scan scan.pcd --findings findings.json

scan.pcd: points in the house frame, in metres (.pcd, .npy, .npz with "points", or .xyz). At least one point per 5 cm; do not thin it out coarser than 3 cm.
findings.json: {"findings": [{"kind": "water", "position": [x, y, z]}]}. Kinds: animal, nest, overheating, water, crack, split, rot, termite, mould."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

TRUTH = Path(__file__).resolve().parent.parent / "truth"
NEAR, ENOUGH, CORNER, FLOOR, HEIGHT = .15, .80, .75, .95, .10  # m to a wall point; share of a wall piece or corner; m each way from a corner; share of open ground; m of height error on the ground
REACH, SPARSE = .6, .03  # m from a finding to its issue; m between points above which a scan is called sparse
KINDS = ("animal", "nest", "overheating", "water", "crack", "split", "rot", "termite", "mould")
ALSO = {"split_joist": ("split", "crack")}  # kinds accepted besides the issue's own


def read_points(path):
    """Points of a scan, without empty ones. Stops with a plain message if the file cannot be used."""
    try:
        P = np.asarray(_points(Path(path)), float)
    except (OSError, ValueError, KeyError, IndexError, EOFError, UnicodeDecodeError, TypeError) as e:
        raise SystemExit(f"{path}: cannot read this scan ({type(e).__name__}: {e})")
    if P.ndim != 2 or P.shape[1] < 3:
        raise SystemExit(f"{path}: a scan needs rows of x, y, z, not an array of shape {P.shape}")
    P = P[:, :3]; return P[np.isfinite(P).all(1)]


def _points(p):
    if p.suffix == ".npy":
        return np.load(p)
    if p.suffix == ".npz":
        return np.load(p)["points"]
    if p.suffix != ".pcd":
        return np.loadtxt(p, usecols=(0, 1, 2), ndmin=2)
    raw = p.read_bytes(); head = {}; i = 0
    while "DATA" not in head:
        j = raw.index(b"\n", i); w = raw[i:j].decode("ascii").split(); i = j + 1
        if w and not w[0].startswith("#"):
            head[w[0]] = w[1:]
    n, kind = int(head["POINTS"][0]), head["DATA"][0]; names = head["FIELDS"]; count = [int(v) for v in head.get("COUNT", ["1"] * len(names))]
    if kind == "ascii":
        a = np.loadtxt(raw[i:].decode().splitlines(), ndmin=2); col = np.r_[0, np.cumsum(count)]; P = np.stack([a[:, col[names.index(k)]] for k in "xyz"], 1)
    elif kind == "binary":
        d = np.dtype([(f"{k}_{m}", f"<{t.lower()}{s}", (c,)) for m, (k, t, s, c) in enumerate(zip(names, head["TYPE"], head["SIZE"], count))]); a = np.frombuffer(raw, d, n, i); P = np.stack([a[f"{k}_{names.index(k)}"][:, 0] for k in "xyz"], 1)
    else:
        raise SystemExit(f"{p}: DATA {kind} is not supported; save it as ascii or binary")
    return P


def score_scan(points, space):
    """Everything the scan missed, and whether it passes: every wall piece, all four corners and 95 % of the open ground."""
    P = np.asarray(points, float).reshape(-1, 3); out = dict(points=len(P)); wall, piece = space["wall"], space["piece"]
    if len(P) < 2:
        return dict(out, passed=False, warning="the scan is empty")
    T = cKDTree(P); near = np.isfinite(T.query(wall, distance_upper_bound=NEAR)[0]); share = np.bincount(piece, near) / np.bincount(piece)
    corners = {f"{ns}-{ew}": float(near[np.abs(wall[:, :2] - space["inner"] * (sx, sy)).max(1) < CORNER].mean()) for ns, sy in (("south", -1), ("north", 1)) for ew, sx in (("west", -1), ("east", 1))}
    cell, floor, height = float(space["cell"]), space["floor"], space["height"]; ij = np.floor((P[:, :2] - space["origin"]) / cell).astype(int); k = (ij >= 0).all(1) & (ij < floor.shape).all(1); ij, z = ij[k], P[k, 2]
    k = np.abs(z - height[tuple(ij.T)]) < HEIGHT; got = np.zeros(floor.shape, bool); got[tuple(ij[k].T)] = True; ground = float((got & floor).sum() / floor.sum())
    lab, n = ndimage.label(ndimage.binary_opening(floor & ~got, np.ones((3, 3)))); area = np.bincount(lab.ravel(), minlength=n + 1)[1:] * cell ** 2; mid = ndimage.center_of_mass(lab > 0, lab, range(1, n + 1)) if n else []
    holes = sorted(({"at": [round(float(space["origin"][a] + (m[a] + .5) * cell), 2) for a in (0, 1)], "m2": round(float(s), 2)} for s, m in zip(area, mid)), key=lambda h: -h["m2"])
    on = P[np.random.default_rng(0).permutation(len(P))[:20000]]; gap = float(np.median(T.query(on, k=2)[0][:, 1]))
    missed = [dict(wall=str(space["piece_wall"][i]), at=[round(float(v), 2) for v in space["piece_at"][i]], seen=round(float(share[i]), 2)) for i in np.flatnonzero(share < ENOUGH)]; bad = [c for c, v in corners.items() if v < ENOUGH]
    out.update(passed=not missed and not bad and ground >= FLOOR, wall_pieces=len(share), wall_pieces_missed=missed, corners={c: round(v, 3) for c, v in corners.items()}, corners_missed=bad, ground_share=round(ground, 4), ground_missed=holes)
    if gap > SPARSE:
        out["warning"] = f"the points are {100 * gap:.0f} cm apart: a scan this thin leaves ground cells empty that were seen; do not thin it out coarser than {100 * SPARSE:.0f} cm"
    return out


def read_findings(path):
    """The list in a findings file. Stops with a plain message if it has another form."""
    try:
        F = json.loads(Path(path).read_text())["findings"]; assert isinstance(F, list); return [dict(kind=str(f["kind"]), position=[float(v) for v in f["position"]]) for f in F]
    except (OSError, ValueError, KeyError, TypeError, AssertionError) as e:
        raise SystemExit(f'{path}: needs the form {{"findings": [{{"kind": "water", "position": [x, y, z]}}]}} ({type(e).__name__}: {e})')


def _distance(p, q):
    """To an issue, or to its line if it is long."""
    if "line" not in q:
        return float(np.linalg.norm(p - q["at"]))
    a, b = (np.array(v, float) for v in q["line"]); t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1); return float(np.linalg.norm(p - a - t * (b - a)))


def score_findings(findings, truth):
    """Each issue can be found once and each finding can find one issue."""
    issues = truth["issues"]; F = [(f["kind"], np.array(f["position"], float)) for f in findings]
    for k, p in F:
        if k not in KINDS or p.shape != (3,) or not np.isfinite(p).all():
            raise SystemExit(f"bad finding {k!r} at {p}: the kind must be one of {', '.join(KINDS)} and the position [x, y, z] in metres")
    D = np.array([[_distance(p, q) if k in ALSO.get(q["item"], (q["kind"],)) else np.inf for q in issues] for k, p in F]).reshape(len(F), len(issues)); ok = D <= REACH; match = {}
    if ok.any():
        r, c = linear_sum_assignment(np.where(ok, D, 1e3)); match = {int(i): int(j) for i, j in zip(r, c) if ok[i, j]}
    out = dict(found=[], missed=[q["item"] for j, q in enumerate(issues) if j not in match.values()], duplicates=[], signs=[], false_alarms=[])
    for i, (k, p) in enumerate(F):
        rec = dict(finding=i, kind=k, position=[round(float(v), 2) for v in p])
        if i in match:
            out["found"].append(dict(rec, issue=issues[match[i]]["item"], distance=round(float(D[i, match[i]]), 2)))
        elif ok[i].any():
            out["duplicates"].append(dict(rec, issue=issues[int(np.argmin(D[i]))]["item"]))
        elif k == "animal" and any(np.linalg.norm(p - s["at"]) <= REACH for s in truth["signs"]):
            out["signs"].append(rec)
        else:
            d, name = min([(_distance(p, q), q["item"]) for q in issues + truth["lookalikes"]] + [(float(np.linalg.norm(p - m["at"])), m["kind"]) for m in truth["harmless_marks"]]); out["false_alarms"].append(dict(rec, nearest=name, distance=round(d, 2)))
    return dict(out, issues=len(issues))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--scan"); ap.add_argument("--findings"); ap.add_argument("--truth", default=TRUTH); ap.add_argument("--names", action="store_true", help="also name the issues that were missed"); ap.add_argument("--json", help="also write the full result here"); a = ap.parse_args(); res = {}
    if not a.scan and not a.findings:
        ap.error("give --scan, --findings or both")
    if a.scan:
        r = res["scan"] = score_scan(read_points(a.scan), np.load(Path(a.truth) / "space.npz")); print(f"SCAN {'PASS' if r['passed'] else 'FAIL'}"); "warning" in r and print("  warning:", r["warning"])
        if "corners" in r:
            print(f"  wall: {r['wall_pieces'] - len(r['wall_pieces_missed'])} of {r['wall_pieces']} pieces seen\n  corners: {4 - len(r['corners_missed'])} of 4 seen\n  open ground: {100 * r['ground_share']:.1f} % (needs {100 * FLOOR:.0f} %)")
            for m in r["corners_missed"]:
                print("  missed corner:", m)
            for m in r["wall_pieces_missed"]:
                print(f"  missed wall: {m['wall']} at {m['at']}, {100 * m['seen']:.0f} % seen")
            for m in r["ground_missed"][:12]:
                print(f"  missed ground: {m['m2']} m2 at {m['at']}")
            rest = r["ground_missed"][12:]; rest and print(f"  and {len(rest)} smaller patches, {sum(m['m2'] for m in rest):.2f} m2 together")
            if r["ground_share"] < FLOOR and not r["ground_missed"]:
                print("  the missing ground is scattered in gaps under 15 cm wide")
    if a.findings:
        r = res["findings"] = score_findings(read_findings(a.findings), json.loads((Path(a.truth) / "issues.json").read_text())); print(f"ISSUES found {len(r['found'])} of {r['issues']}, {len(r['false_alarms'])} false alarms, {len(r['duplicates'])} duplicates, {len(r['signs'])} animal signs")
        for f in r["false_alarms"]:
            print(f"  false alarm: {f['kind']} at {f['position']}, nearest is {f['nearest']} at {f['distance']} m")
        a.names and r["missed"] and print("  missed:", ", ".join(r["missed"]))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
