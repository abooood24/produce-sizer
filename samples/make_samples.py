"""Synthesise (1) chessboard calibration photos and (2) produce photos taken with the SAME
distorting camera, with a 50 mm ArUco marker on the table. Ground-truth sizes go to JSON.
"""
import json
from pathlib import Path
import numpy as np
import cv2

OUT = Path(__file__).parent
rng = np.random.default_rng(8)
W, H = 1280, 960
K = np.array([[1100.0, 0, 652], [0, 1100.0, 470], [0, 0, 1]])
DIST = np.array([-0.18, 0.08, 0.0005, -0.0004, 0.0])
MM_PX = 0.2  # plane texture resolution


def render_plane(plane_img, rvec, tvec):
    """Render a textured plane (z=0, units mm via MM_PX) through the distorting camera."""
    R, _ = cv2.Rodrigues(rvec)
    # homography: plane px -> ideal pixel
    S = np.diag([MM_PX, MM_PX, 1.0])
    Hp = K @ np.c_[R[:, :2], tvec] @ S
    # for each distorted output pixel find its ideal (undistorted) pixel, then plane pixel
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    pts = np.stack([xs.ravel(), ys.ravel()], 1).reshape(-1, 1, 2)
    und = cv2.undistortPoints(pts, K, DIST, P=K).reshape(H, W, 2)
    Hinv = np.linalg.inv(Hp)
    uh = np.c_[und.reshape(-1, 2), np.ones(H * W)] @ Hinv.T
    mapx = (uh[:, 0] / uh[:, 2]).reshape(H, W).astype(np.float32)
    mapy = (uh[:, 1] / uh[:, 2]).reshape(H, W).astype(np.float32)
    return cv2.remap(plane_img, mapx, mapy, cv2.INTER_LINEAR, borderValue=(70, 70, 70))


def pose(dist_mm, tilt_deg, centre_mm):
    rx, ry = np.deg2rad(rng.uniform(-tilt_deg, tilt_deg, 2))
    rz = np.deg2rad(rng.uniform(-20, 20))
    R = cv2.Rodrigues(np.array([rx, ry, 0]))[0] @ cv2.Rodrigues(np.array([0, 0, rz]))[0]
    t = np.array([0, 0, dist_mm]) - R @ np.array([centre_mm[0], centre_mm[1], 0])
    return cv2.Rodrigues(R)[0], t.reshape(3, 1)


def chessboard():
    sq = int(25 / MM_PX)
    board = np.full(((6 + 3) * sq, (9 + 3) * sq, 3), 255, np.uint8)
    for r in range(7):
        for c in range(10):
            if (r + c) % 2 == 0:
                y, x = int((r + 0.5) * sq), int((c + 0.5) * sq)
                board[y:y + sq, x:x + sq] = 0
    return board, (board.shape[1] * MM_PX / 2, board.shape[0] * MM_PX / 2)


def produce_scene(i):
    size_mm = 400
    n = int(size_mm / MM_PX)
    img = np.full((n, n, 3), (215, 222, 228), np.uint8)
    img = np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    marker = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 7, int(50 / MM_PX))
    m0 = int(60 / MM_PX)
    q = int(8 / MM_PX)  # white quiet zone
    img[m0 - q:m0 + marker.shape[0] + q, m0 - q:m0 + marker.shape[1] + q] = 255
    img[m0:m0 + marker.shape[0], m0:m0 + marker.shape[1]] = marker[..., None]
    items = []
    colours = {"ripe": (40, 40, 200), "turning": (40, 120, 235), "unripe": (60, 170, 90)}
    spots = [(150, 120), (280, 110), (130, 280), (280, 270), (210, 195)]
    rng.shuffle(spots)
    for k in range(int(rng.integers(3, 5))):
        major = rng.uniform(48, 85)
        minor = major * rng.uniform(0.85, 0.98)
        rip = ["ripe", "turning", "unripe"][int(rng.integers(3))]
        cx, cy = spots[k]
        ang = rng.uniform(0, 180)
        axes = (int(major / 2 / MM_PX), int(minor / 2 / MM_PX))
        cv2.ellipse(img, (int(cx / MM_PX), int(cy / MM_PX)), axes, ang, 0, 360, colours[rip], -1)
        # shading + highlight for realism
        cv2.ellipse(img, (int((cx - major * 0.15) / MM_PX), int((cy - minor * 0.15) / MM_PX)),
                    (axes[0] // 5, axes[1] // 6), ang, 0, 360, tuple(min(255, c + 60) for c in colours[rip]), -1)
        items.append({"major_mm": major, "minor_mm": minor, "ripeness": rip})
    img = cv2.GaussianBlur(img, (5, 5), 0)
    rvec, tvec = pose(rng.uniform(560, 640), 15, (200, 200))
    photo = render_plane(img, rvec, tvec)
    photo = np.clip(photo + rng.normal(0, 3, photo.shape), 0, 255).astype(np.uint8)
    cv2.imwrite(str(OUT / f"produce_{i:02d}.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 93])
    (OUT / f"produce_{i:02d}.json").write_text(json.dumps({"items": items}, indent=1))


if __name__ == "__main__":
    (OUT / "calib").mkdir(exist_ok=True)
    board, centre = chessboard()
    for i in range(12):
        rvec, tvec = pose(rng.uniform(420, 600), 30, centre)
        im = render_plane(board, rvec, tvec)
        cv2.imwrite(str(OUT / "calib" / f"chess_{i:02d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 93])
    for i in range(1, 7):
        produce_scene(i)
    (OUT / "true_camera.json").write_text(json.dumps({"K": K.tolist(), "dist": DIST.tolist()}, indent=1))
    print("wrote 12 calibration photos and 6 produce photos")
