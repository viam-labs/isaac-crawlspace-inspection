"""The scorer on made-up scans and findings whose right answer is known."""
import json
from pathlib import Path

import numpy as np
import pytest

from score.score import KINDS, read_points, score_findings, score_scan

ROOT = Path(__file__).resolve().parent.parent
SPACE = dict(np.load(ROOT / "truth/space.npz")); TRUTH = json.loads((ROOT / "truth/issues.json").read_text())


def cells():
    i = np.argwhere(SPACE["floor"]); return i, np.c_[SPACE["origin"] + (i + .5) * SPACE["cell"], SPACE["height"][tuple(i.T)]]


def dense(P, step=.025):
    return np.concatenate([P + [a, b, 0] for a in (-step / 2, step / 2) for b in (-step / 2, step / 2)])


FLOOR, WALL = dense(cells()[1]), SPACE["wall"].astype(float)
WALL2 = np.concatenate([WALL, WALL + [0, 0, .02]])


def test_a_full_scan_passes():
    r = score_scan(np.r_[FLOOR, WALL2], SPACE); assert r["passed"] and "warning" not in r and r["ground_share"] == 1


@pytest.mark.parametrize("corner", [(-1, -1, "south-west"), (1, -1, "south-east"), (-1, 1, "north-west"), (1, 1, "north-east")])
def test_a_missed_corner_fails_and_is_named(corner):
    sx, sy, name = corner; at = SPACE["inner"] * (sx, sy); P = np.r_[FLOOR, WALL2]; r = score_scan(P[np.abs(P[:, :2] - at).max(1) > .9], SPACE)
    assert not r["passed"] and r["corners_missed"] == [name] and r["ground_share"] > .95


def test_a_missed_piece_of_wall_fails_and_is_named():
    k = int(np.flatnonzero((SPACE["piece_wall"] == "north") & (np.abs(SPACE["piece_at"][:, 0]) < 1))[0]); at = SPACE["piece_at"][k]; W = WALL2[np.linalg.norm(WALL2[:, :2] - at, axis=1) > .45]
    F = FLOOR[np.linalg.norm(FLOOR[:, :2] - at, axis=1) > .45]; r = score_scan(np.r_[F, W], SPACE); assert not r["passed"] and not r["corners_missed"] and at.round(2).tolist() == pytest.approx(min((m["at"] for m in r["wall_pieces_missed"]), key=lambda a: np.hypot(*(np.array(a) - at))), abs=.01)


@pytest.mark.parametrize("share,passed", [(.94, False), (.96, True)])
def test_the_ground_needs_95_percent(share, passed):
    i, P = cells(); keep = P[np.argsort(P[:, 0] * .999 + P[:, 1] * 1e-3)][: int(np.ceil(share * len(P)))]; r = score_scan(np.r_[dense(keep), WALL2], SPACE); assert abs(r["ground_share"] - share) < .003 and r["passed"] is passed


def test_ground_at_the_wrong_height_does_not_count():
    assert score_scan(np.r_[FLOOR + [0, 0, .12], WALL2], SPACE)["ground_share"] < .05


def test_a_thin_scan_fails_with_a_warning():
    P = np.r_[FLOOR, WALL2]; _, k = np.unique(np.round(P / .10).astype(int), axis=0, return_index=True); r = score_scan(P[k], SPACE); assert not r["passed"] and "apart" in r["warning"]


def test_empty_scan():
    assert not score_scan(np.zeros((0, 3)), SPACE)["passed"]


def perfect(shift=(0, 0, 0)):
    return [dict(kind=q["kind"], position=(np.array(q["at"]) + shift).tolist()) for q in TRUTH["issues"]]


def test_all_issues_found():
    r = score_findings(perfect(), TRUTH); assert len(r["found"]) == r["issues"] == 13 and not (r["missed"] or r["false_alarms"] or r["duplicates"] or r["signs"])


def test_half_a_metre_off_still_counts_and_two_metres_does_not():
    assert len(score_findings(perfect((0, 0, .5)), TRUTH)["found"]) == 13; assert not score_findings(perfect((0, 0, 2.)), TRUTH)["found"]


def test_along_a_long_issue_counts():
    q = next(q for q in TRUTH["issues"] if "line" in q); end = np.array(q["line"][1]); u = end - q["line"][0]; u /= np.linalg.norm(u)
    assert len(score_findings([dict(kind=q["kind"], position=(end + .5 * u).tolist())], TRUTH)["found"]) == 1; assert not score_findings([dict(kind=q["kind"], position=(end + .7 * u).tolist())], TRUTH)["found"]


def test_right_place_wrong_kind_is_a_false_alarm():
    q = next(q for q in TRUTH["issues"] if q["item"] == "block_crack"); r = score_findings([dict(kind="nest", position=q["at"])], TRUTH); assert not r["found"] and r["false_alarms"][0]["nearest"] == "block_crack"


def test_a_split_joist_may_be_called_a_crack():
    q = next(q for q in TRUTH["issues"] if q["item"] == "split_joist"); assert score_findings([dict(kind="crack", position=q["at"])], TRUTH)["found"][0]["issue"] == "split_joist"


@pytest.mark.parametrize("i", range(len(TRUTH["lookalikes"])))
@pytest.mark.parametrize("kind", KINDS)
def test_a_lookalike_reported_is_a_false_alarm(i, kind):
    q = TRUTH["lookalikes"][i]; r = score_findings([dict(kind=kind, position=q["at"])], TRUTH)
    near = [t for t in TRUTH["issues"] if t["kind"] == kind and np.linalg.norm(np.array(t["at"]) - q["at"]) < 1.3]; assert near or (len(r["false_alarms"]) == 1 or r["signs"]) and not r["found"]


def test_one_finding_finds_one_issue_and_repeats_are_duplicates():
    a, b = dict(item="a", kind="water", at=[0, 0, 0]), dict(item="b", kind="water", at=[.8, 0, 0]); T = dict(issues=[a, b], lookalikes=[], signs=[dict(kind="droppings", at=[5, 0, 0])], harmless_marks=[]); f = lambda k, *p: dict(kind=k, position=p)
    assert len(score_findings([f("water", .4, 0, 0)], T)["found"]) == 1
    r = score_findings([f("water", .1, 0, 0), f("water", .4, 0, 0)], T); assert len(r["found"]) == 2  # the largest number of matches, not the nearest first
    r = score_findings([f("water", 0, 0, 0), f("water", -.1, 0, 0), f("animal", 5.1, 0, 0)], T); assert (len(r["found"]), len(r["duplicates"]), len(r["signs"]), len(r["false_alarms"])) == (1, 1, 1, 0)


def test_bad_kind_is_refused():
    with pytest.raises(SystemExit):
        score_findings([dict(kind="noise", position=[0, 0, 0])], TRUTH)


def test_point_files(tmp_path):
    P = np.random.default_rng(0).normal(size=(50, 3)).astype(np.float32); head = "VERSION .7\nFIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F I\nCOUNT 1 1 1 1\nWIDTH 50\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS 50\nDATA "
    a = np.zeros(50, [("p", "<f4", 3), ("c", "<i4")]); a["p"] = P; (tmp_path / "b.pcd").write_bytes(head.encode() + b"binary\n" + a.tobytes()); (tmp_path / "a.pcd").write_text(head + "ascii\n" + "\n".join(f"{x} {y} {z} 7" for x, y, z in P)); np.save(tmp_path / "c.npy", P)
    for n in ("a.pcd", "b.pcd", "c.npy"):
        assert np.allclose(read_points(tmp_path / n), P, atol=1e-5)


def test_a_leak_may_be_reported_anywhere_between_pool_and_pipe():
    q = next(i for i in TRUTH["issues"] if i["item"] == "pipe_leak"); a, b = (np.array(v) for v in q["line"]); assert b[2] - a[2] > .5
    for p in (a, (a + b) / 2, b, b + [0, 0, .1]):
        r = score_findings([dict(kind="water", position=p.tolist())], TRUTH); assert [f["issue"] for f in r["found"]] == ["pipe_leak"]


@pytest.mark.parametrize("text", ["", "[]", "{}", '{"findings": {}}', '{"findings": [1]}', '{"findings": [{"kind": "water"}]}', '{"findings": [{"position": [0, 0, 0]}]}', '{"findings": [{"kind": "water", "position": "here"}]}'])
def test_a_findings_file_of_another_form_is_refused_plainly(tmp_path, text):
    from score.score import read_findings

    (tmp_path / "f.json").write_text(text)
    with pytest.raises(SystemExit, match="needs the form"):
        read_findings(tmp_path / "f.json")


def test_scans_with_empty_points_and_broken_files(tmp_path):
    from score.score import read_points

    P = np.array([[0, 0, 0.], [np.nan, 1, 1], [1, 2, np.inf], [3, 2, 1]]); np.save(tmp_path / "a.npy", P); np.savez(tmp_path / "a.npz", points=P); np.savetxt(tmp_path / "a.xyz", P)
    for f in ("a.npy", "a.npz", "a.xyz"):
        assert len(read_points(tmp_path / f)) == 2
    np.save(tmp_path / "flat.npy", np.zeros(9)); np.save(tmp_path / "two.npy", np.zeros((9, 2))); (tmp_path / "empty.pcd").write_bytes(b""); (tmp_path / "cut.pcd").write_bytes(b"FIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nPOINTS 9\nDATA binary\n1234")
    for f in ("flat.npy", "two.npy", "empty.pcd", "cut.pcd", "none.pcd"):
        with pytest.raises(SystemExit):
            read_points(tmp_path / f)
