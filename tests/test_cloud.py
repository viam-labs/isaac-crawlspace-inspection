from types import SimpleNamespace

import numpy as np

from score import cloud
from score.score import read_points

K = SimpleNamespace(focal_x_px=100., focal_y_px=100., center_x_px=80., center_y_px=45.)


def raw(depth_m):
    h, w = depth_m.shape; return b"DEPTHMAP" + np.array([w, h], ">u8").tobytes() + np.round(depth_m * 1000).astype(">u2").tobytes()


def test_a_flat_wall_comes_back_flat_and_in_place():
    """Camera at (1, 2, 0.4) looking along +y at a wall at y = 4: every point must lie on it, with left, right and up the right way round."""
    s = np.sqrt(.5); P = cloud.points(cloud.depth_picture(raw(np.full((90, 160), 2.))), K, dict(position=[1, 2, .4], orientation_wxyz=[s, 0, 0, s]), 4.)
    assert np.allclose(P[:, 1], 4, atol=1e-6) and len(P) == 90 * 160
    assert P[0, 0] < 1 < P[159, 0] and P[0, 2] > .4 > P[-1, 2]  # first pixel: left and up; looking along +y, right is +x


def test_looking_down_hits_the_ground():
    p = np.radians(90) / 2; P = cloud.points(np.full((90, 160), .5), K, dict(position=[0, 0, .5], orientation_wxyz=[np.cos(p), 0, np.sin(p), 0]), 4.); assert np.allclose(P[:, 2], 0, atol=1e-6)


def test_empty_and_far_pixels_are_left_out():
    d = np.full((90, 160), 2.); d[0] = 0; d[1] = 9; assert len(cloud.points(d, K, dict(position=[0, 0, 0], orientation_wxyz=[1, 0, 0, 0]), 4.)) == 88 * 160


def test_scan_file_reads_back(tmp_path):
    P = np.random.default_rng(0).random((500, 3)); cloud.write_pcd(tmp_path / "a.pcd", P); assert np.allclose(read_points(tmp_path / "a.pcd"), P, atol=1e-6)
