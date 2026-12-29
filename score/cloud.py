"""Depth pictures to points in the house frame."""
from pathlib import Path

import numpy as np

VOXEL = .02  # metres between points of a joined scan


def turned(q):
    """Rotation matrix of a quaternion (w, x, y, z)."""
    w, x, y, z = np.array(q, float) / np.linalg.norm(q); return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def depth_picture(data):
    """Viam raw depth: 8 bytes of name, width and height as 8 bytes each, then millimetres in 2 bytes, all big-endian."""
    w, h = (int(v) for v in np.frombuffer(data, ">u8", 2, 8)); return np.frombuffer(data, ">u2", w * h, 24).reshape(h, w) / 1000.


def points(depth, k, view, far):
    """Depth picture to points in the house frame. The mount looks along its x axis with z up; depth is measured along the view."""
    v, u = np.mgrid[:depth.shape[0], :depth.shape[1]]; m = (depth > .05) & (depth < far); d = depth[m]; return np.stack([d, -(u[m] - k.center_x_px) / k.focal_x_px * d, -(v[m] - k.center_y_px) / k.focal_y_px * d], 1) @ turned(view["orientation_wxyz"]).T + view["position"]


def thin(P, size=VOXEL):
    _, i = np.unique(np.floor(P / size).astype(np.int32), axis=0, return_index=True); return P[i]


def write_pcd(path, P):
    P = P.astype("<f4"); Path(path).write_bytes(f"VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\nWIDTH {len(P)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(P)}\nDATA binary\n".encode() + P.tobytes())
