"""Draw packaging/icon.png (1024 px): white fingerprint ridges on a blue rounded square. PyInstaller turns it into
the .icns (macOS) and .ico (Windows) icons.   python packaging/make_icon.py"""
import os

import cv2
import numpy as np

N = 1024
yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
# background: rounded square with a vertical blue gradient
r = 200
inside = np.ones((N, N), bool)
for cx, cy in ((r, r), (N - r, r), (r, N - r), (N - r, N - r)):
    corner = ((xx < r) if cx == r else (xx > N - r)) & ((yy < r) if cy == r else (yy > N - r))
    inside &= ~(corner & (np.hypot(xx - cx, yy - cy) > r))
top, bottom = np.array([226, 110, 26], np.float32), np.array([145, 52, 11], np.float32)   # BGR
t = (yy / N)[..., None]
img = (top * (1 - t) + bottom * t)
# fingerprint: elliptical whorl rings, slightly spiralled, faded at the edge of an oval pad
cx, cy = N / 2, N * 0.53
dx, dy = (xx - cx) / 1.0, (yy - cy) / 1.25
rad = np.hypot(dx, dy)
ang = np.arctan2(dy, dx)
phase = rad / 34.0 + ang / (2 * np.pi) * 0.9
ridge = (np.cos(2 * np.pi * phase) > 0.15).astype(np.float32)
pad = np.clip((330 - np.hypot((xx - cx) / 0.82, (yy - cy) / 1.0)) / 40, 0, 1)
ridge = cv2.GaussianBlur(ridge * pad, (0, 0), 2.2)
img = img * (1 - ridge[..., None]) + 255 * ridge[..., None]
out = np.dstack([np.clip(img, 0, 255).astype(np.uint8), (inside * 255).astype(np.uint8)])
out[..., 3] = cv2.GaussianBlur(out[..., 3], (0, 0), 1.0)
cv2.imwrite(os.path.join(os.path.dirname(os.path.abspath(__file__)), "icon.png"), out)
print("wrote packaging/icon.png")
