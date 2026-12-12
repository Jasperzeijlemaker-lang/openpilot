"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Vehicle Watch tracker: camera boxes -> tracked vehicles. Camera only, no radar.

The bottom of a box is where the tires meet the road. The camera's height and calibrated pitch/yaw turn that
row of pixels into a distance on the road. The box edges at that row give where the vehicle's sides are.
Speed comes from how the distance changes. Turn signals are measured inside each box (blinker.py).
"""
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from openpilot.sunnypilot.selfdrive.vehicle_watch.blinker import BlinkerDetector, light_scores_nv12

CAMERA_HEIGHT = 1.22       # m, comma mount height above the road
LEAD_TO_CAMERA = 1.52      # m, openpilot reports lead distances from ~1.5 m ahead of the camera
CAR_HALF_WIDTH = 0.9       # m
CAR_LENGTH = 4.5           # m. For a vehicle off to one side, the box's inner edge is its FRONT corner (further away, so
                           # it lands nearer the picture centre than the rear corner). Measured on comma2k19: without this,
                           # next-lane cars read 3.2 m out at 10 m and 3.7 m at 40 m, so passing one looked like it moved over.
MAX_MISSING_S = 0.35       # keep a track through brief detector misses
MATCH_IOU = 0.25
SPEED_FIT_S = 1.0
MIN_BOX_W = 10             # px. Smaller boxes are too far away for useful geometry
EDGE_MARGIN = 3            # px. A box cut off by the picture edge does not show the vehicle's real edge
MIN_HITS = 3               # detections before a track is reported
SIGNAL_ON = 0.55           # blinker probability that counts as "signalling"...
SIGNAL_HOLD_FRAMES = 10    # ...for this many camera frames in a row (0.5 s) before it is reported. Video replay: cut false
                           # slowdowns from 15 to 6 an hour without losing any merge it caught.

# Distance and sideways position are smoothed with a small Kalman filter each (constant-speed model).
# Measured on comma2k19 video: the box-bottom distance wobbles ~0.4 m at 10 m, ~1.4 m at 30 m, ~3 m at 55 m
# (one pixel at the bottom of a far box is a lot of road), so the filter trusts far readings less.
DIST_NOISE = (0.3, 0.0016)     # m: sd = a + b * d^2
LAT_NOISE = (0.08, 0.004)      # m: sd = a + b * d
ACCEL_NOISE = 2.0              # m/s^2, how quickly a vehicle's speed relative to us can change
LAT_ACCEL_NOISE = 1.0          # m/s^2 sideways
BEARING_FIT_S = 1.0            # s of fresh readings used for the sideways speed from direction
OUTLIER_SIGMA = 4.0            # readings this far from the prediction are skipped...
MAX_OUTLIERS = 3               # ...unless this many in a row (then the vehicle really moved: start over)

_DEVICE_FROM_VIEW = np.array([[0., 0., 1.],
                              [1., 0., 0.],
                              [0., 1., 0.]])


def rot_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
  """Same convention as common/transformations/orientation.rot_from_euler (R = Rz(yaw) Ry(pitch) Rx(roll))."""
  cr, sr = np.cos(roll), np.sin(roll)
  cp, sp = np.cos(pitch), np.sin(pitch)
  cy, sy = np.cos(yaw), np.sin(yaw)
  rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
  ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
  rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
  return rz @ ry @ rx


@dataclass
class CameraModel:
  width: int
  height: int
  focal: float
  rpy: tuple = (0.0, 0.0, 0.0)     # calibration roll/pitch/yaw (device from road, extrinsicsCalibration.rpyCalib)
  height_m: float = CAMERA_HEIGHT
  cam_from_device_rpy: tuple = (0.0, 0.0, 0.0)   # the wide camera's small tilt from the device (wideFromDeviceEuler); 0 for narrow

  def __post_init__(self):
    k_inv = np.array([[1 / self.focal, 0, -self.width / 2 / self.focal],
                      [0, 1 / self.focal, -self.height / 2 / self.focal],
                      [0, 0, 1]])
    self._cam_from_road = rot_from_euler(*self.cam_from_device_rpy) @ rot_from_euler(*self.rpy)
    self._ray = self._cam_from_road.T @ _DEVICE_FROM_VIEW @ k_inv

  def ground_point(self, u: float, v: float) -> tuple[float, float] | None:
    """Pixel -> (x forward, y right) on the road, in metres from the camera. None at or above the horizon."""
    d = self._ray @ np.array([u, v, 1.0])
    if d[2] <= 1e-4:
      return None
    s = self.height_m / d[2]
    return float(s * d[0]), float(s * d[1])

  def horizon_row(self) -> float:
    dev = self._cam_from_road @ np.array([1000.0, 0.0, self.height_m])
    view = _DEVICE_FROM_VIEW.T @ dev
    return float(self.focal * view[1] / view[2] + self.height / 2)


@dataclass
class CameraVehicle:
  vid: int
  d_rel: float          # m ahead (openpilot lead convention, from ~1.5 m ahead of the camera)
  y_rel: float          # m, positive = LEFT, the middle of the vehicle
  y_near: float         # m, positive = RIGHT, the vehicle's side nearest to straight ahead (0 if it spans it)
  v_rel: float          # m/s, negative = we are catching up
  signal: int           # -1 left turn signal, +1 right, 0 none (sides as seen from behind the vehicle)
  signal_prob: float
  box: tuple
  lat_speed: float = 0.0  # m/s, positive = LEFT, from how the direction to its near side changes (not from distance)


def iou(a, b) -> float:
  x0, y0 = max(a[0], b[0]), max(a[1], b[1])
  x1, y1 = min(a[2], b[2]), min(a[3], b[3])
  inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
  ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
  return inter / ua if ua > 0 else 0.0


class Kalman1D:
  """Position + speed, constant-speed model. Measurement: position only."""

  def __init__(self, pos: float, accel_noise: float):
    self.x = np.array([pos, 0.0])
    self.P = np.diag([4.0, 25.0])
    self.q = accel_noise ** 2
    self.outliers = 0

  def predict(self, dt: float) -> None:
    if dt <= 0:
      return
    F = np.array([[1.0, dt], [0.0, 1.0]])
    G = np.array([0.5 * dt * dt, dt])
    self.x = F @ self.x
    self.P = F @ self.P @ F.T + self.q * np.outer(G, G)

  def update(self, z: float, sd: float) -> None:
    S = self.P[0, 0] + sd * sd
    innov = z - self.x[0]
    if innov * innov > (OUTLIER_SIGMA ** 2) * S:
      self.outliers += 1
      if self.outliers < MAX_OUTLIERS:
        return
      self.x = np.array([z, 0.0])
      self.P = np.diag([sd * sd, 25.0])
      self.outliers = 0
      return
    self.outliers = 0
    K = self.P[:, 0] / S
    self.x = self.x + K * innov
    self.P = self.P - np.outer(K, self.P[0, :])


@dataclass
class _Track:
  vid: int
  box: tuple
  last_t: float
  t: deque = field(default_factory=lambda: deque(maxlen=40))
  d: deque = field(default_factory=lambda: deque(maxlen=40))
  hits: int = 0
  kf_d: Kalman1D | None = None
  kf_y: Kalman1D | None = None
  kf_t: float = 0.0
  signal_side: int = 0
  signal_frames: int = 0
  bt: deque = field(default_factory=lambda: deque(maxlen=40))   # time of each fresh reading
  bearing: deque = field(default_factory=lambda: deque(maxlen=40))   # tan of the direction to the near side, right positive


class VehicleTracker:
  def __init__(self, cam: CameraModel):
    self.cam = cam
    self.tracks: dict[int, _Track] = {}
    self.blinkers = BlinkerDetector()
    self._next = 1

  def set_camera(self, cam: CameraModel) -> None:
    self.cam = cam

  def reset(self) -> None:
    self.tracks = {}
    self.blinkers = BlinkerDetector()

  def update(self, t: float, boxes: list[tuple], v_ego: float, y_plane=None, uv_plane=None,
             light_scores: list[tuple[float, float]] | None = None, new_boxes: bool = True) -> list[CameraVehicle]:
    """boxes: vehicle detections (x0, y0, x1, y1) in camera pixels. Pass the frame planes, or light scores per box.
    new_boxes: False when the detector did not run this frame and these are last frame's boxes again (the filters then
    only predict, so one reading is not counted twice)."""
    pairs = sorted(((iou(tr.box, b), vid, j) for vid, tr in self.tracks.items() for j, b in enumerate(boxes)), reverse=True)
    used_t, used_b, assign = set(), set(), {}
    for o, vid, j in pairs:
      if o < MATCH_IOU or vid in used_t or j in used_b:
        continue
      used_t.add(vid)
      used_b.add(j)
      assign[j] = vid
    for j in range(len(boxes)):
      if j not in assign:
        assign[j] = self._next
        self.tracks[self._next] = _Track(self._next, tuple(boxes[j]), t)
        self._next = self._next % 65000 + 1

    out = []
    for j, b in enumerate(boxes):
      tr = self.tracks[assign[j]]
      tr.box, tr.last_t = tuple(b), t
      tr.hits += 1
      x0, y0, x1, y1 = b
      if x1 - x0 < MIN_BOX_W or y1 >= self.cam.height - EDGE_MARGIN or x0 <= EDGE_MARGIN or x1 >= self.cam.width - EDGE_MARGIN:
        continue
      gl = self.cam.ground_point(x0, y1)
      gr = self.cam.ground_point(x1, y1)
      if gl is None or gr is None:
        continue
      x_cam = 0.5 * (gl[0] + gr[0])
      yl, yr = gl[1], gr[1]
      if yl < 0.0 < yr:                       # spans straight ahead: in our lane
        near, middle = 0.0, 0.5 * (yl + yr)
      else:
        near = yl if yl > 0 else yr
        near *= (gl[0] + CAR_LENGTH) / max(gl[0], 1.0)    # the inner edge is the front corner, one car length further on
        middle = near + np.sign(near) * CAR_HALF_WIDTH
      d_meas = x_cam - LEAD_TO_CAMERA
      if tr.kf_d is None:
        tr.kf_d, tr.kf_y, tr.kf_t = Kalman1D(d_meas, ACCEL_NOISE), Kalman1D(middle, LAT_ACCEL_NOISE), t
      else:
        dt = t - tr.kf_t
        tr.kf_t = t
        tr.kf_d.predict(dt)
        tr.kf_y.predict(dt)
        if new_boxes:
          tr.kf_d.update(d_meas, DIST_NOISE[0] + DIST_NOISE[1] * d_meas * d_meas)
          tr.kf_y.update(middle, LAT_NOISE[0] + LAT_NOISE[1] * d_meas)
      if new_boxes and near != 0.0:
        tr.bt.append(t)
        tr.bearing.append(near / (gl[0] + CAR_LENGTH))       # = tan(direction to the near side); pure pixel geometry
      elif near == 0.0:
        tr.bt.clear()
        tr.bearing.clear()
      d_rel, v_rel = float(tr.kf_d.x[0]), float(tr.kf_d.x[1])
      middle_f = float(tr.kf_y.x[0])
      near_f = 0.0 if near == 0.0 else middle_f - np.sign(middle_f) * CAR_HALF_WIDTH
      tr.t.append(t)
      tr.d.append(d_rel)

      if light_scores is not None:
        ls = light_scores[j]
      elif y_plane is not None:
        ls = light_scores_nv12(y_plane, uv_plane, (int(x0) & ~1, int(y0) & ~1, int(x1) & ~1, int(y1) & ~1))
      else:
        ls = None
      if ls is not None:
        self.blinkers.add_sample(tr.vid, t, ls[0], ls[1])
      est = self.blinkers.estimate(tr.vid)
      if est.left >= SIGNAL_ON and est.left >= est.right:
        raw, prob = -1, est.left
      elif est.right >= SIGNAL_ON:
        raw, prob = 1, est.right
      else:
        raw, prob = 0, max(est.left, est.right)
      tr.signal_frames = tr.signal_frames + 1 if raw != 0 and raw == tr.signal_side else (1 if raw != 0 else 0)
      tr.signal_side = raw
      signal = raw if tr.signal_frames >= SIGNAL_HOLD_FRAMES else 0

      if tr.hits >= MIN_HITS:
        lat_right = self._bearing_rate(tr) * (d_rel + LEAD_TO_CAMERA + CAR_LENGTH)
        out.append(CameraVehicle(vid=tr.vid, d_rel=d_rel, y_rel=-middle_f, y_near=float(near_f),
                                 v_rel=v_rel, signal=signal, signal_prob=float(prob), box=tuple(b), lat_speed=-lat_right))

    for vid in [k for k, tr in self.tracks.items() if t - tr.last_t > MAX_MISSING_S]:
      del self.tracks[vid]
    self.blinkers.prune(t)
    return out

  @staticmethod
  def _bearing_rate(tr: _Track) -> float:
    """How fast the direction to the near side turns (tan per second, right positive), over the last second."""
    if len(tr.bt) < 5:
      return 0.0
    t = np.asarray(tr.bt)
    b = np.asarray(tr.bearing)
    m = t >= t[-1] - BEARING_FIT_S
    if m.sum() < 5:
      return 0.0
    t, b = t[m], b[m]
    tc = t - t.mean()
    den = float((tc * tc).sum())
    return float((tc * (b - b.mean())).sum() / den) if den > 1e-6 else 0.0

  @staticmethod
  def _range_rate(tr: _Track) -> float:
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
    return float((tc * (d - d.mean())).sum() / den) if den > 1e-6 else 0.0
