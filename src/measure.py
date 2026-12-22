"""Undistort -> find reference marker -> metric plane rectification -> segment -> measure + grade."""
import numpy as np
import cv2

ARUCO_DICT = cv2.aruco.DICT_4X4_50


def undistort(img, K, dist):
    return cv2.undistort(img, K, dist)


def find_marker(img, marker_id=None):
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(ARUCO_DICT),
                                  cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if ids is None or len(ids) == 0:
        raise RuntimeError("reference marker not found")
    i = 0 if marker_id is None else int(np.where(ids.ravel() == marker_id)[0][0])
    return np.asarray(corners[i]).reshape(4, 2)


def plane_homography(marker_px, marker_mm, mm_per_px_out=0.25, origin_mm=(0, 0)):
    """Homography image -> rectified top-down image where 1 px = mm_per_px_out mm.

    Marker corners (TL, TR, BR, BL as ArUco returns them) are placed at known mm positions.
    """
    ox, oy = origin_mm
    s = marker_mm
    mm = np.float32([[ox, oy], [ox + s, oy], [ox + s, oy + s], [ox, oy + s]])
    return cv2.getPerspectiveTransform(np.float32(marker_px), mm / mm_per_px_out)


def segment_produce(rect_bgr, marker_mask):
    """Saturated, non-background blobs (Otsu on saturation) refined with GrabCut."""
    hsv = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2HSV)
    sat = cv2.GaussianBlur(hsv[..., 1], (7, 7), 0)
    _, fg = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg[marker_mask > 0] = 0
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    # GrabCut refinement: Otsu result as probable fg, its eroded core as sure fg
    gc = np.full(fg.shape, cv2.GC_BGD, np.uint8)
    gc[cv2.dilate(fg, np.ones((25, 25), np.uint8)) > 0] = cv2.GC_PR_BGD
    gc[fg > 0] = cv2.GC_PR_FGD
    gc[cv2.erode(fg, np.ones((25, 25), np.uint8)) > 0] = cv2.GC_FGD
    if (gc == cv2.GC_FGD).any():
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(rect_bgr, gc, None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK)
        fg = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    return fg


def ripeness(hsv_pixels):
    """Tomato-style ripeness from median hue (OpenCV hue 0-180)."""
    h = np.median(hsv_pixels[:, 0])
    h = h if h < 150 else h - 180  # wrap reds
    if h < 10:
        return "ripe (red)", h
    if h < 22:
        return "turning (orange)", h
    return "unripe (green)", h


def size_grade(d_mm, grades):
    for name, lo in grades:
        if d_mm >= lo:
            return name
    return "undersize"


GRADES = [("XL", 80), ("L", 67), ("M", 57), ("S", 47)]  # illustrative diameter classes


def measure(img, K, dist, marker_mm, mm_per_px=0.25, min_area_mm2=300):
    und = undistort(img, K, dist)
    mk = find_marker(und)
    # put the marker in the middle of a generous metric canvas
    canvas_mm = 500
    H = plane_homography(mk, marker_mm, mm_per_px, origin_mm=(canvas_mm / 2, canvas_mm / 2))
    # shift so the whole photo fits: compute where the image corners land
    h, w = und.shape[:2]
    c = cv2.perspectiveTransform(np.float32([[[0, 0], [w, 0], [w, h], [0, h]]]), H)[0]
    xmin, ymin = c.min(0)
    xmax, ymax = c.max(0)
    S = np.array([[1, 0, -xmin], [0, 1, -ymin], [0, 0, 1]])
    Hs = S @ H
    size = (int(xmax - xmin), int(ymax - ymin))
    if size[0] * size[1] > 40e6:
        raise RuntimeError("rectified plane too large - check the marker size / detection")
    rect = cv2.warpPerspective(und, Hs, size)
    valid = cv2.warpPerspective(np.full((h, w), 255, np.uint8), Hs, size)
    mk_rect = cv2.perspectiveTransform(mk.reshape(1, -1, 2).astype(np.float32), Hs)[0]
    marker_mask = np.zeros(size[::-1], np.uint8)
    cv2.fillPoly(marker_mask, [cv2.convexHull(mk_rect.astype(np.int32))], 255)
    marker_mask = cv2.dilate(marker_mask, np.ones((41, 41), np.uint8))
    marker_mask[valid == 0] = 255
    fg = segment_produce(rect, marker_mask)
    hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    items = []
    for cnt in contours:
        area_mm2 = cv2.contourArea(cnt) * mm_per_px ** 2
        if area_mm2 < min_area_mm2 or len(cnt) < 5:
            continue
        (cx, cy), (a, b), ang = cv2.fitEllipse(cnt)
        m = np.zeros(fg.shape, np.uint8)
        cv2.drawContours(m, [cnt], -1, 255, -1)
        rip, hue = ripeness(hsv[m > 0])
        d_eq = 2 * np.sqrt(area_mm2 / np.pi)
        items.append({"centre_px": (cx, cy), "major_mm": max(a, b) * mm_per_px,
                      "minor_mm": min(a, b) * mm_per_px, "eq_diameter_mm": d_eq, "area_mm2": area_mm2,
                      "ripeness": rip, "hue": float(hue), "grade": size_grade(d_eq, GRADES), "contour": cnt})
    return items, rect, fg


def annotate(rect, items, scale=0.5):
    vis = rect.copy()
    for k, it in enumerate(items, 1):
        cv2.drawContours(vis, [it["contour"]], -1, (255, 255, 0), 3)
        x, y = map(int, it["centre_px"])
        for txt, dy, fs in ((f"{it['eq_diameter_mm']:.1f} mm  {it['grade']}", 0, 1.8),
                            (it["ripeness"], 60, 1.4)):
            (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 4)
            org = (x - tw // 2, y + dy)
            cv2.putText(vis, txt, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 10)
            cv2.putText(vis, txt, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 4)
    return cv2.resize(vis, None, fx=scale, fy=scale)
