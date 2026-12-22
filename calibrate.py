"""Calibrate the camera once from chessboard photos.

    python calibrate.py --images samples/calib/ --pattern 9x6 --square 25 --output calib.json
"""
import argparse
from pathlib import Path
from src.calibration import calibrate, save

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--images", required=True)
ap.add_argument("--pattern", default="9x6", help="inner corners, e.g. 9x6")
ap.add_argument("--square", type=float, default=25.0, help="square size in mm")
ap.add_argument("--output", default="calib.json")
a = ap.parse_args()
paths = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in {".jpg", ".png"})
c = calibrate(paths, tuple(int(v) for v in a.pattern.split("x")), a.square)
save(c, a.output)
print(f"RMS reprojection error: {c['rms_px']:.3f} px from {len(c['images_used'])}/{len(paths)} images")
print(f"fx={c['K'][0][0]:.1f} fy={c['K'][1][1]:.1f} cx={c['K'][0][2]:.1f} cy={c['K'][1][2]:.1f}")
print(f"distortion k1..k3: {c['dist'][0]:.4f} {c['dist'][1]:.4f} {c['dist'][4]:.4f} -> {a.output}")
