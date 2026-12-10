"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Camera-only vehicle tracker for Cut-In Assist.

Turns detector boxes into tracked vehicles with distance, near-side lateral offset and speed,
using flat-ground geometry: the bottom of a box is where the tires meet the road, and the camera's
height and calibrated pitch/yaw tell us how far away that row of pixels is on the road.
"""
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from openpilot.sunnypilot.selfdrive.controls.lib.cut_in.blinker_detector import BlinkerDetector, light_scores_nv12
from openpilot.sunnypilot.selfdrive.controls.lib.cut_in.cut_in_predictor import TargetObs
from openpilot.sunnypilot.selfdrive.controls.lib.cut_in.projection import LEAD_TO_CAMERA, rot_from_euler

CAMERA_HEIGHT = 1.22       # m
MAX_MISSING_S = 0.35       # keep a track alive through brief detector misses
MATCH_IOU = 0.25
SPEED_FIT_S = 1.0
MIN_BOX_W = 10             # px; smaller boxes are too far for useful geometry
EDGE_MARGIN = 3            # px; boxes cut off by the image border give bad geometry

_DEVICE_FROM_VIEW = np.array([[0., 0., 1.],
                              [1., 0., 0.],
                              [0., 1., 0.]])


@dataclass
class CameraModel:
  width: int
  height: int
  focal: float
  rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)   # liveCalibration rpyCalib
  height_m: float = CAMERA_HEIGHT

  def __post_init__(self):
    k_inv = np.array([[1 / self.focal, 0, -self.width / 2 / self.focal],
                      [0, 1 / self.focal, -self.height / 2 / self.focal],
                      [0, 0, 1]])
    calib_from_device = rot_from_euler(*self.rpy).T
    self._ray = calib_from_device @ _DEVICE_FROM_VIEW @ k_inv

  def ground_point(self, u: float, v: float) -> tuple[float, float] | None:
    """Pixel -> (x forward, y right) on the road plane in the calibrated frame, from the camera."""
    d = self._ray @ np.array([u, v, 1.0])
    if d[2] <= 1e-4:      # at or above the horizon
      return None
    s = self.height_m / d[2]
    return float(s * d[0]), float(s * d[1])

  def horizon_row(self) -> float:
    # row where a far-away road point lands (for placing the detector's road strip)
    dev = rot_from_euler(*self.rpy) @ np.array([1000.0, 0.0, self.height_m])
    view = _DEVICE_FROM_VIEW.T @ dev
    return float(self.focal * view[1] / view[2] + self.height / 2)


def iou(a, b) -> float:
  x0, y0 = max(a[0], b[0]), max(a[1], b[1])
  x1, y1 = min(a[2], b[2]), min(a[3], b[3])
  inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
  ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
  return inter / ua if ua > 0 else 0.0


@dataclass
class _VTrack:
  tid: int
  box: tuple
  last_t: float
  t: deque = field(default_factory=lambda: deque(maxlen=40))
  d: deque = field(default_factory=lambda: deque(maxlen=40))
  hits: int = 0


class VisionTracker:
  def __init__(self, cam: CameraModel):
    self.cam = cam
    self.tracks: dict[int, _VTrack] = {}
    self.blinkers = BlinkerDetector()
    self._next = 1

  def set_camera(self, cam: CameraModel) -> None:
    self.cam = cam

  def update(self, t: float, boxes: list[tuple], v_ego: float, y_plane=None, uv_plane=None,
             light_scores: list[tuple[float, float]] | None = None, lateral_fn=None) -> list[TargetObs]:
    """
    boxes: [(x0, y0, x1, y1), ...] vehicle detections in camera pixels for this frame.
    Either pass the frame planes (to measure tail lights here) or precomputed light_scores per box.
    lateral_fn(x_cam, y) -> y relative to our lane/path (default: straight ahead). Pass the model's path or
    lane center here so curves don't look like sideways motion.
    Returns camera-only TargetObs: y is the car's NEAR side relative to the path (half_width=0), d_rel in lead convention.
    """
    if lateral_fn is None:
      def lateral_fn(_x, y):
        return y
    # --- associate (greedy, best IoU first) ---
    pairs = sorted(((iou(tr.box, b), tid, j) for tid, tr in self.tracks.items() for j, b in enumerate(boxes)), reverse=True)
    used_t, used_b, assign = set(), set(), {}
    for o, tid, j in pairs:
      if o < MATCH_IOU or tid in used_t or j in used_b:
        continue
      used_t.add(tid)
      used_b.add(j)
      assign[j] = tid
    for j in range(len(boxes)):
      if j not in assign:
        assign[j] = self._next
        self.tracks[self._next] = _VTrack(self._next, boxes[j], t)
        self._next += 1

    out = []
    for j, b in enumerate(boxes):
      tr = self.tracks[assign[j]]
      tr.box, tr.last_t = b, t
      tr.hits += 1
      x0, y0, x1, y1 = b
      if x1 - x0 < MIN_BOX_W or y1 >= self.cam.height - EDGE_MARGIN:
        continue
      if x0 <= EDGE_MARGIN or x1 >= self.cam.width - EDGE_MARGIN:
        continue   # partly off-screen: the visible edge is not the car's edge

      gl = self.cam.ground_point(x0, y1)
      gr = self.cam.ground_point(x1, y1)
      if gl is None or gr is None:
        continue
      x_cam = 0.5 * (gl[0] + gr[0])
      yl, yr = lateral_fn(gl[0], gl[1]), lateral_fn(gr[0], gr[1])
      # near side: the box edge closest to our path; a box spanning our path is in our lane
      near = 0.0 if yl < 0.0 < yr else (yl if yl > 0 else yr)

      d_rel = x_cam - LEAD_TO_CAMERA
      tr.t.append(t)
      tr.d.append(d_rel)
      v_lead = v_ego + self._range_rate(tr)

      # tail lights for the blinker detector, measured inside the actual box
      if light_scores is not None:
        ls = light_scores[j]
      elif y_plane is not None:
        bx = (int(x0) & ~1, int(y0) & ~1, int(x1) & ~1, int(y1) & ~1)
        ls = light_scores_nv12(y_plane, uv_plane, bx)
      else:
        ls = None
      if ls is not None:
        self.blinkers.add_sample(tr.tid, t, ls[0], ls[1])
      est = self.blinkers.estimate(tr.tid)

      if tr.hits >= 3:
        out.append(TargetObs(target_id=tr.tid, d_rel=float(d_rel), y=float(near), v_lead=float(max(0.0, v_lead)),
                             source="vision", blinker_left=est.left, blinker_right=est.right))

    for tid in [k for k, tr in self.tracks.items() if t - tr.last_t > MAX_MISSING_S]:
      del self.tracks[tid]
    self.blinkers.prune(t)
    return out

  @staticmethod
  def _range_rate(tr: _VTrack) -> float:
    if len(tr.t) < 4:
      return 0.0
    t = np.asarray(tr.t)
    d = np.asarray(tr.d)
    m = t >= t[-1] - SPEED_FIT_S
    if m.sum() < 4:
      return 0.0
    t, d = t[m], d[m]
    tc = t - t.mean()
    den = float((tc * tc).sum())
    # robust-ish: ground-plane range noise grows with distance, a plain least-squares slope is fine over 1 s
    return float((tc * (d - d.mean())).sum() / den) if den > 1e-6 else 0.0
