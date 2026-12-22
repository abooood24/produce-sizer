# Photogrammetric Fruit & Produce Sizer

Measures the real size of fruit and vegetables (tomatoes, dates, oranges…) from a single phone photo and grades them by size and ripeness, an agricultural quality-grading tool. The camera is calibrated once with a chessboard; after that, a printed 50 mm ArUco marker on the table is enough to turn pixels into millimetres, even when the photo is taken at an angle.

![demo](results/demo.jpg)

*Left: angled photo with lens distortion. Right: undistorted, rectified to a metric top-down view, measured and graded.*

## Result
Calibration: **0.11 px** RMS reprojection error (focal length recovered within 0.1%) · 19 items in 6 photos: mean absolute size error **1.3 mm** on both axes · ripeness class correct 18/19.

## Pipeline
1. **One-time camera calibration** (`calibrate.py`): chessboard corners → `calibrateCamera` → intrinsics K and lens distortion (k3 fixed to 0 to avoid over-fitting).
2. **Undistort** each produce photo.
3. Detect the **ArUco reference marker** (known side length) → homography from the image to the table plane in millimetres.
4. **Rectify** the table plane (`warpPerspective`) at 0.25 mm per pixel, so lengths can be read directly.
5. **Segment** the produce: Otsu threshold on HSV saturation → morphology → **GrabCut** refinement.
6. **Measure** each blob: fitted ellipse (major/minor axis), area, equivalent diameter → size grade (S/M/L/XL).
7. Stretch goal: **ripeness by colour** (median hue → ripe / turning / unripe).

## How to run
```bash
git clone https://github.com/<username>/produce-sizer
cd produce-sizer
pip install -r requirements.txt
python samples/make_samples.py                        # chessboard + produce photos from one simulated camera
python calibrate.py --images samples/calib/ --pattern 9x6 --square 25 --output calib.json
python measure.py --input samples/ --calib calib.json --marker-mm 50 --evaluate
```
Outputs `results/measurements.csv` and an annotated image per photo.

## Project structure
```
calibrate.py / measure.py   CLIs
src/calibration.py          chessboard calibration, save/load
src/measure.py              undistortion, ArUco plane homography, segmentation, measurement, grading
samples/make_samples.py     physically simulated camera (K + distortion) with ground-truth sizes
```

## Using your own camera
1. Print a 9×6 chessboard (`cv2` docs or calib.io), tape it flat, take 12–20 photos at different angles → `calibrate.py`.
2. Print an ArUco marker from the `DICT_4X4_50` dictionary (any id), measure its printed side with a ruler, and pass it as `--marker-mm`.
3. Shoot from roughly overhead on a plain, low-saturation surface.

**Known limitation:** this measures the produce's outline on the table plane. A real fruit's widest point sits above the table, so photos taken at steep angles slightly over-estimate size. Shooting from overhead keeps that bias small.

## What I learned
Calibration and the reference marker solve two different problems: calibration removes lens distortion, and the marker fixes the scale and orientation of the table. Fixing k3 made the calibration more stable with only a dozen photos.

## Built with
Python · OpenCV (calib3d, aruco) · NumPy — CSE381 Computer Vision, MSA University
