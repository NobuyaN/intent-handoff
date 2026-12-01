# Ball XY in link_base

This script supports a **fixed camera and a fixed ball-center height**. It fits
an image-to-plane homography from measured correspondences. It does not perform
ZED depth estimation or a ROS TF transform. Balls at different heights require
a different approach (camera calibration plus depth/plane intersection).

Run in a ROS 2 environment with `rclpy`, `geometry_msgs`, NumPy, and OpenCV
with GUI and V4L2 support. The script opens camera index `0` by default and
requests a 2560 × 720 YUYV stream at 30 FPS. It uses the left half of the
side-by-side stereo stream and prints the actual left image size on the first
frame. Use `--camera-index` to select another device. On Linux,
`v4l2-ctl --list-devices` lists available cameras.

Run without calibration to inspect original left-image pixel coordinates:

```sh
python3 ml/camera_ZED.py
```

The default view is a 2× center crop. Labels `u,v` are pixel coordinates in the
original uncropped left image. Use `--zoom 1` to detect across the full left
image. Press `q` to quit.

## Interactive calibration (recommended)

Measure the fixed ball-center Z in link_base first. For example, **only if your
measured Z is 0.10 m**, start with:

```sh
python3 ml/camera_ZED.py --collect-calibration ml/ball_calibration.json --plane-z 0.10 --calibration-color Red --zoom 1
```

Collection requires a new output filename and a finite `--plane-z` value.
Use `--calibration-color` to select `Red` (the default), `Green`, or `Blue`.
Keep the camera stationary and keep other objects of the selected color out of
view. Place the ball at a measured `link_base` XY location and keep it still.
With the camera window focused, press
`c`. Then focus the terminal and type the measured `X Y` in meters, separated by
a space, and press Enter. The captured pixel center comes from the frame when
`c` was pressed; terminal entry does not change that captured position.
Repeat at four or more well-spread locations surrounding the intended workspace.
Prefer six to ten points. Return focus to the camera window for each keypress.
Press `s` in the camera window to validate, save, and exit. `q` discards unsaved
points.

Run the saved calibration with:

```sh
python3 ml/camera_ZED.py --calibration ml/ball_calibration.json --zoom 1
```

For troubleshooting, add `--show-masks`. White pixels are accepted by each
color's HSV thresholds; black pixels are rejected. A white dot is the current
colored-contour centroid, and the yellow outline shows that contour. It is an
estimate of the visible color center, not a guaranteed geometric sphere center.
If no white ball-shaped region appears in the mask, adjust the color thresholds
for your lighting. `--min-area 50` permits smaller blobs; it also admits more noise.
The contour area must exceed `--min-area`, which defaults to 80 px² in the
original image. `--min-circularity` accepts values from 0 to 1 and defaults to
0, which disables the shape filter. Use `--min-circularity 0.6` to require
circularity of at least 0.6.

## Manual calibration file

1. Keep the camera fixed. Place a ball at at least four well-spread, noncollinear
   locations covering the workspace (more than four is preferable).
2. For each location, record the detected `u,v` and independently measure the
   ball center's `X,Y` **in meters in link_base**. Use the actual robot axis
   directions, not image directions. Keep every ball center at the same known
   `Z` in link_base. Using the ball detections themselves helps make calibration
   consistent with the detector, although contour centroids remain approximate.
3. Create a JSON file with these fields:

   - `frame_id`: `"link_base"`
   - `units`: `"m"`
   - `left_image_size`: actual `[width, height]` printed at startup
   - `plane_z_m`: measured fixed ball-center Z in meters, stored as calibration metadata
   - `image_points_px`: measured `[[u1,v1], [u2,v2], ...]`
   - `robot_points_m`: corresponding measured `[[X1,Y1], [X2,Y2], ...]`

   The two point lists must have the same order. No example numeric calibration
   is supplied because it would not describe your camera/robot installation.

```sh
python3 ml/camera_ZED.py --calibration /path/to/measured_calibration.json
```

The screen now reads, for example, `Red: X=0.250 Y=-0.100 m`, under the heading
`link_base XY [m]`. HSV is displayed as (H, S, V): H is 0–179, S and V are 0–255.
Values summarize the color-matching pixels inside the detected contour before
overlays: hue uses a wrap-aware median, saturation and value use medians. Labels are blue
with a white outline. Contour area is not displayed. Missing detections
are cleared immediately. Points outside the calibration points' convex hull
are marked outside the calibrated workspace rather than extrapolated.

## ROS 2 output

The `zed_ball_detector` node publishes `geometry_msgs/msg/PoseArray` on
`/target_position` with a queue depth of 10. It publishes only in calibrated
mode and only when the same frame yields valid robot XY for all three colors.
A missing detection or a centroid outside the calibrated workspace suppresses
publication for that frame.

The message header uses `link_base` and the node's current timestamp. The poses
are ordered `Red`, `Green`, `Blue`. Each pose contains X and Y in meters, uses
the default Z of `0.0`, and has identity orientation (`w = 1.0`). The measured
`plane_z_m` describes the ball-center height used for calibration.

## Validate before collecting experiment data

Use additional ball positions **not included in the fit**, compare displayed
XY against measured link_base XY, and record error in meters across the
workspace. Four correspondences can fit exactly even when measurements are
wrong. This script does not certify accuracy. Lens distortion is not corrected;
if validation shows systematic error, calibrate/undistort the camera first and
use the same image pipeline for calibration and detection. Recalibrate after
moving the camera, changing capture settings, or changing ball-center height.

Detection chooses the largest color contour passing the area and optional circularity
filters. It can still select another similarly colored round object. The area
threshold is independent of display zoom. Tune --min-area and the optional
--min-circularity cutoff for the actual balls/lighting.

Only targets in the selected crop are detected (use --zoom 1 for the full left image). Camera mode must actually be
side-by-side stereo; even image width alone cannot prove this. The script
checks calibration image size but cannot detect camera motion or mode changes
that preserve the same size.

Calibration is performed once per fixed camera/height setup, not once per trial.
Balls may move anywhere inside the calibrated workspace between trials.
ArUco references can replace manual pixel collection if their robot-frame
locations are measured once. Table-plane markers and elevated ball centers are
not coplanar: directly reusing a table homography for ball centers introduces
parallax. That setup needs calibrated camera intrinsics and camera-to-link_base
pose, followed by intersection of the ball-center viewing ray with its known
height plane. ArUco support is not implemented in this script.
