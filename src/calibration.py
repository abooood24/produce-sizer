"""Camera calibration from chessboard photos (Zhang's method via OpenCV)."""
import json
from pathlib import Path
import numpy as np
import cv2


def calibrate(image_paths, pattern=(9, 6), square_mm=25.0, fix_k3=True):
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_mm
    obj_pts, img_pts, size, used = [], [], None, []
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    for p in image_paths:
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        size = gray.shape[::-1]
        ok, corners = cv2.findChessboardCorners(gray, pattern)
        if not ok:
            continue
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)
        obj_pts.append(objp)
        img_pts.append(corners)
        used.append(Path(p).name)
    if len(obj_pts) < 3:
        raise RuntimeError(f"chessboard found in only {len(obj_pts)} images; need >= 3")
    # k3 is poorly constrained by a dozen photos and tends to over-fit; fix it to 0 by default
    flags = cv2.CALIB_FIX_K3 if fix_k3 else 0
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None, flags=flags)
    return {"rms_px": float(rms), "K": K.tolist(), "dist": dist.ravel().tolist(),
            "image_size": list(size), "images_used": used}


def save(calib, path):
    Path(path).write_text(json.dumps(calib, indent=1))


def load(path):
    c = json.loads(Path(path).read_text())
    return np.array(c["K"]), np.array(c["dist"]), c
