"""Pale, dry framing lumber from the Poly Haven coated pine scan (which is varnished): keep the grain, replace the colour. usage: python scripts/make_lumber.py assets/source/textures"""
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

d = Path(sys.argv[1]); g = cv2.cvtColor(cv2.imread(str(d / "coated_pine_diff.jpg")), cv2.COLOR_BGR2GRAY).astype(np.float32); g = g / cv2.GaussianBlur(g, (0, 0), 200); lo, hi = np.percentile(g, [1, 99]); v = ((g - lo) / (hi - lo)).clip(0, 1)[..., None]
rgb = np.array([.60, .43, .26]) * (1 - v) + np.array([.87, .74, .54]) * v; cv2.imwrite(str(d / "framing_pine_diff.jpg"), (255 * rgb[..., ::-1]).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 93]); shutil.copy(d / "coated_pine_nor_gl.jpg", d / "framing_pine_nor_gl.jpg")
