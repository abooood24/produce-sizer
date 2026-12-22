"""Measure produce on a flat surface next to a printed ArUco reference marker.

    python measure.py --input samples/produce_01.jpg --calib calib.json --marker-mm 50
"""
import argparse
import csv
import json
from pathlib import Path

import cv2

from src.calibration import load
from src.measure import measure, annotate


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="image or folder")
    ap.add_argument("--calib", default="calib.json")
    ap.add_argument("--marker-mm", type=float, default=50.0, help="printed marker side length")
    ap.add_argument("--output", default="results")
    ap.add_argument("--evaluate", action="store_true", help="compare with <image>.json ground truth")
    args = ap.parse_args()
    K, dist, _ = load(args.calib)
    p = Path(args.input)
    files = sorted(p.glob("produce_*.jpg")) if p.is_dir() else [p]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rows, errs = [], []
    for f in files:
        items, rect, _ = measure(cv2.imread(str(f)), K, dist, args.marker_mm)
        cv2.imwrite(str(out / f"{f.stem}_measured.jpg"), annotate(rect, items))
        print(f"{f.name}: {len(items)} items")
        for k, it in enumerate(items, 1):
            print(f"   #{k}: {it['major_mm']:.1f} x {it['minor_mm']:.1f} mm, eq. diameter "
                  f"{it['eq_diameter_mm']:.1f} mm, grade {it['grade']}, {it['ripeness']}")
            rows.append([f.name, k, round(it["major_mm"], 1), round(it["minor_mm"], 1),
                         round(it["eq_diameter_mm"], 1), it["grade"], it["ripeness"]])
        gt_path = f.with_suffix(".json")
        if args.evaluate and gt_path.exists():
            gt = json.loads(gt_path.read_text())["items"]
            for g in gt:  # match by nearest size (order in the rectified image is arbitrary)
                best = min(items, key=lambda it: abs(it["major_mm"] - g["major_mm"]) + abs(it["minor_mm"] - g["minor_mm"]))
                errs.append((abs(best["major_mm"] - g["major_mm"]), abs(best["minor_mm"] - g["minor_mm"]),
                             best["ripeness"].split()[0] == g["ripeness"]))
    with open(out / "measurements.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([["image", "item", "major_mm", "minor_mm", "eq_diameter_mm", "grade", "ripeness"]] + rows)
    if errs:
        import numpy as np
        e = np.array(errs, float)
        print(f"\n{len(e)} items: mean abs error major {e[:, 0].mean():.2f} mm, minor {e[:, 1].mean():.2f} mm; "
              f"ripeness correct {int(e[:, 2].sum())}/{len(e)}")


if __name__ == "__main__":
    main()
