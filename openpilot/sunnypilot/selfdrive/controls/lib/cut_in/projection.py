"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Project a vehicle seen by radar or the model onto the road camera image,
so we know which pixels hold its tail lights.
"""
import numpy as np

# Known road (narrow) camera configs, keyed by frame width -> focal length in pixels.
# Matches common/transformations/camera.py (AR0231/OX03C10 full res, OS04C10 half res).
ROAD_CAM_FOCAL_BY_WIDTH = {
  1928: 2648.0,
  1344: 1522.0 * 3 / 4,
}

CAMERA_HEIGHT = 1.22        # m, typical comma mount height above the road
LAMP_HEIGHT = 0.85          # m, typical tail-light height above the road
CAR_HALF_WIDTH = 0.9        # m
BOX_UP = 0.35               # m above lamp center
BOX_DOWN = 0.25             # m below lamp center
PAD_SIDE = 0.4              # m extra on each side (calibration error; real cars measured ~2.1-2.3 m wide on video)
PAD_UP = 0.15               # m extra on top (SUVs/trucks have higher lamps)
LEAD_TO_CAMERA = 1.52       # m, openpilot lead dRel is measured from ~1.5 m ahead of the camera

# device frame: x forward, y right, z down. view frame: x right, y down, z forward
_VIEW_FROM_DEVICE = np.array([[0., 1., 0.],
                              [0., 0., 1.],
                              [1., 0., 0.]])


def rot_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
  """Same convention as common/transformations/orientation.rot_from_euler (R = Rz(yaw) Ry(pitch) Rx(roll))."""
  cr, sr = np.cos(roll), np.sin(roll)
  cp, sp = np.cos(pitch), np.sin(pitch)
  cy, sy = np.cos(yaw), np.sin(yaw)
  rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
  ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
  rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
  return rz @ ry @ rx


def vehicle_box(d_rel: float, y_right: float, rpy_calib, width: int, height: int,
                focal: float | None = None, pad_side: float = PAD_SIDE, pad_up: float = PAD_UP) -> tuple[int, int, int, int] | None:
  """
  Pixel box (x0, y0, x1, y1) around the tail-light band of a vehicle.

  d_rel: forward distance in radar convention (m). y_right: lateral offset, positive = right (m).
  rpy_calib: [roll, pitch, yaw] from liveCalibration. Returns None if off-screen or too small.
  """
  if focal is None:
    focal = ROAD_CAM_FOCAL_BY_WIDTH.get(width)
  if focal is None or d_rel < 3.0:
    return None

  x = d_rel + LEAD_TO_CAMERA
  z_lamp = CAMERA_HEIGHT - LAMP_HEIGHT  # positive = below the camera (device z is down)
  hw = CAR_HALF_WIDTH + pad_side
  top = z_lamp - BOX_UP - pad_up
  corners_calib = np.array([
    [x, y_right - hw, top],
    [x, y_right + hw, top],
    [x, y_right - hw, z_lamp + BOX_DOWN],
    [x, y_right + hw, z_lamp + BOX_DOWN],
  ])

  device_from_calib = rot_from_euler(*[float(v) for v in rpy_calib]) if len(rpy_calib) == 3 else np.eye(3)
  pts_view = (_VIEW_FROM_DEVICE @ device_from_calib @ corners_calib.T).T
  if np.any(pts_view[:, 2] <= 0.5):
    return None

  u = focal * pts_view[:, 0] / pts_view[:, 2] + width / 2.0
  v = focal * pts_view[:, 1] / pts_view[:, 2] + height / 2.0

  x0, x1 = int(np.floor(u.min())), int(np.ceil(u.max()))
  y0, y1 = int(np.floor(v.min())), int(np.ceil(v.max()))

  # need most of the car on screen, otherwise the left/right split is meaningless
  full_w = x1 - x0
  x0c, x1c = max(0, x0), min(width, x1)
  y0c, y1c = max(0, y0), min(height, y1)
  if full_w <= 0 or (x1c - x0c) < 0.8 * full_w or (x1c - x0c) < 8 or (y1c - y0c) < 4:
    return None
  # keep chroma alignment simple
  return x0c & ~1, y0c & ~1, x1c & ~1, y1c & ~1
