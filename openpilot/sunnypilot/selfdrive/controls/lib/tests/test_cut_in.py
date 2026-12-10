"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Scenario tests for Cut-In Assist: simulated cars beside us, with and without blinkers.
"""
import numpy as np

from openpilot.sunnypilot.selfdrive.controls.lib.cut_in.blinker_detector import BlinkerDetector, flash_probability, light_scores_nv12
from openpilot.sunnypilot.selfdrive.controls.lib.cut_in.cut_in_predictor import (
  DT, YIELD_A_MIN, CutInPredictor, CutInState, TargetObs)
from openpilot.sunnypilot.selfdrive.controls.lib.cut_in.projection import vehicle_box

V_EGO = 25.0  # m/s (~56 mph)


def run(pred, seconds, make_target, ego_blinker=False):
  out = []
  for i in range(int(seconds / DT)):
    t = i * DT
    tgt = make_target(t)
    out.append(pred.update(V_EGO, [tgt] if tgt is not None else [], ego_blinker=ego_blinker))
  return out


def first_time(results, state):
  for i, r in enumerate(results):
    if r.state == state:
      return i * DT
  return None


# ---------------- predictor ----------------
# Targets use source="model" (y = car center) unless a test is about radar (y = near corner).

def M(tid, **kw):
  return TargetObs(tid, source="model", **kw)


def test_drifting_car_lift_then_commit():
  # right-lane car (center 3.6 m) moving left at 0.8 m/s: near side reaches our line (2.7 m) at ~1.1 s,
  # 0.3 m over it (2.4 m) at ~1.5 s
  pred = CutInPredictor()
  res = run(pred, 3.0, lambda t: M(1, d_rel=20.0, y=3.6 - 0.8 * t, v_lead=V_EGO - 2.0))
  t_pred = first_time(res, CutInState.PREDICTED)
  t_commit = first_time(res, CutInState.COMMITTED)
  assert t_pred is not None and t_pred < 0.8, t_pred          # soft reaction well before the line
  assert t_commit is not None and 1.2 < t_commit < 1.8, t_commit
  assert min(r.yield_accel for r in res[:int(t_commit / DT)]) >= -1.5 - 1e-6   # gentle until it's actually over
  vl = next(r for r in res if r.state == CutInState.COMMITTED).virtual_lead
  assert vl is not None and abs(vl.vLead - (V_EGO - 2.0)) < 1e-6


def test_radar_near_corner_geometry():
  # radar reports the near corner: a normal neighbour shows up at ~2.7 m, not 3.6 m, and must be ignored
  pred = CutInPredictor()
  res = run(pred, 4.0, lambda t: TargetObs(20, d_rel=18.0, y=2.7 + 0.08 * np.sin(2 * np.pi * 0.4 * t), v_lead=V_EGO))
  assert all(r.state == CutInState.NONE for r in res)


def test_steady_neighbor_ignored():
  pred = CutInPredictor()
  res = run(pred, 5.0, lambda t: M(2, d_rel=15.0, y=3.6 + 0.12 * np.sin(2 * np.pi * 0.3 * t), v_lead=V_EGO))
  assert all(r.state == CutInState.NONE for r in res)
  assert all(r.yield_accel == 0.0 for r in res)


def test_car_leaving_our_lane_ignored():
  pred = CutInPredictor()
  res = run(pred, 3.0, lambda t: M(3, d_rel=25.0, y=2.4 + 0.8 * t, v_lead=V_EGO))
  assert all(r.state not in (CutInState.COMMITTED, CutInState.PREDICTED) for r in res)


def test_lead_already_in_lane_not_flagged():
  # a lead wandering a bit inside our lane never came from outside: not a cut-in
  pred = CutInPredictor()
  res = run(pred, 4.0, lambda t: M(4, d_rel=30.0, y=0.8 * np.sin(2 * np.pi * 0.25 * t), v_lead=V_EGO))
  assert all(r.state == CutInState.NONE for r in res)


def test_blinker_only_gives_gentle_yield():
  pred = CutInPredictor()
  res = run(pred, 4.0, lambda t: M(5, d_rel=12.0, y=3.6, v_lead=V_EGO - 1.0, blinker_left=0.9))
  assert first_time(res, CutInState.INTENT) is not None
  accels = [r.yield_accel for r in res]
  assert min(accels) < -0.3
  assert min(accels) >= YIELD_A_MIN - 1e-6
  assert np.max(np.abs(np.diff(accels))) <= 0.8 * DT + 1e-6
  assert all(r.state not in (CutInState.COMMITTED, CutInState.PREDICTED) for r in res)


def test_wrong_side_blinker_ignored():
  pred = CutInPredictor()
  res = run(pred, 3.0, lambda t: M(6, d_rel=12.0, y=3.6, v_lead=V_EGO, blinker_right=0.9))
  assert all(r.state == CutInState.NONE for r in res)


def test_blinker_makes_reaction_earlier():
  slow = lambda b: (lambda t: M(7, d_rel=18.0, y=4.8 - 0.8 * t, v_lead=V_EGO - 1.0, blinker_left=b))  # noqa: E731
  first = lambda res: min((x for x in (first_time(res, CutInState.PREDICTED), first_time(res, CutInState.COMMITTED)) if x is not None),  # noqa: E731
                          default=None)
  t_plain = first(run(CutInPredictor(), 5.0, slow(0.0)))
  t_blink = first(run(CutInPredictor(), 5.0, slow(0.9)))
  assert t_blink is not None and t_plain is not None and t_blink < t_plain


def test_faster_car_signalling_needs_no_yield():
  pred = CutInPredictor()
  res = run(pred, 3.0, lambda t: M(8, d_rel=10.0 + 4.0 * t, y=3.6, v_lead=V_EGO + 4.0, blinker_left=0.9))
  assert all(r.yield_accel == 0.0 for r in res)


def test_ego_blinker_suppresses_intent():
  pred = CutInPredictor()
  res = run(pred, 3.0, lambda t: M(9, d_rel=12.0, y=-3.6, v_lead=V_EGO, blinker_right=0.9), ego_blinker=True)
  assert all(r.state != CutInState.INTENT for r in res)


def test_stationary_clutter_ignored():
  pred = CutInPredictor()
  res = run(pred, 2.0, lambda t: M(10, d_rel=30.0 - V_EGO * t, y=2.6, v_lead=0.0))
  assert all(r.state == CutInState.NONE for r in res)


def test_released_when_car_vanishes():
  pred = CutInPredictor()
  res = run(pred, 3.0, lambda t: M(11, d_rel=20.0, y=3.6 - 1.0 * t, v_lead=V_EGO) if t < 1.5 else None)
  assert res[int(1.4 / DT)].state == CutInState.COMMITTED
  assert res[-1].state == CutInState.NONE


def test_passing_slower_car_needs_clearer_motion():
  # we're overtaking a slower car at close range; radar corner slides 0.35 m/s toward us -> ignore
  pred = CutInPredictor()
  res = run(pred, 2.0, lambda t: TargetObs(12, d_rel=20.0 - 5.0 * t, y=2.9 - 0.35 * t, v_lead=V_EGO - 5.0))
  assert all(r.state not in (CutInState.PREDICTED, CutInState.COMMITTED) for r in res)


def test_curved_road_uses_path():
  pred = CutInPredictor()
  for _ in range(60):
    r = pred.update(V_EGO, [M(13, d_rel=20.0, y=5.6, v_lead=V_EGO)], path_y=lambda x: 0.1 * x)
  assert r.state == CutInState.NONE


# ---------------- blinker detector ----------------

def _series(fn, seconds=2.0, hz=20.0, noise=1.0, seed=0):
  rng = np.random.default_rng(seed)
  t = np.arange(0, seconds, 1 / hz)
  return t, np.array([fn(x) for x in t]) + rng.normal(0, noise, len(t))


def test_flash_detected_at_blinker_rates():
  for hz in (1.0, 1.5, 2.0):
    t, v = _series(lambda x, f=hz: 40.0 * (np.sin(2 * np.pi * f * x) > 0) + 10.0)
    assert flash_probability(t, v) > 0.6, hz


def test_steady_and_noise_not_flashing():
  t, v = _series(lambda x: 50.0)                       # brake light on
  assert flash_probability(t, v) < 0.1
  t, v = _series(lambda x: 20.0, noise=6.0, seed=3)    # sensor noise
  assert flash_probability(t, v) < 0.3
  t, v = _series(lambda x: 10.0 + 15.0 * x)            # car getting closer, light growing
  assert flash_probability(t, v) < 0.2


def test_hazards_not_directional():
  det = BlinkerDetector()
  for i in range(40):
    t = i * 0.05
    on = 40.0 if np.sin(2 * np.pi * 1.5 * t) > 0 else 5.0
    det.add_sample(1, t, on, on)
  est = det.estimate(1)
  assert est.hazard > 0.5 and est.left < 0.2 and est.right < 0.2


def test_left_signal_only():
  det = BlinkerDetector()
  for i in range(40):
    t = i * 0.05
    det.add_sample(1, t, 40.0 if np.sin(2 * np.pi * 1.5 * t) > 0 else 5.0, 8.0)
  est = det.estimate(1)
  assert est.left > 0.6 and est.right < 0.1


def test_light_scores_left_vs_right():
  h, w = 64, 96
  y = np.full((h, w), 60, np.uint8)
  uv = np.full((h // 2, w // 2, 2), 128, np.uint8)
  # amber lamp on the left third
  y[20:30, 4:20] = 190
  uv[10:15, 2:10, 0] = 40    # Cb low
  uv[10:15, 2:10, 1] = 190   # Cr high
  left, right = light_scores_nv12(y, uv, (0, 0, w, h))
  assert left > 20 and right < 1


# ---------------- projection ----------------

def test_projection_side_and_size():
  w, h = 1928, 1208
  ahead = vehicle_box(20.0, 0.0, [0, 0, 0], w, h)
  right = vehicle_box(20.0, 3.6, [0, 0, 0], w, h)
  far = vehicle_box(60.0, 0.0, [0, 0, 0], w, h)
  assert ahead is not None and right is not None and far is not None
  assert right[0] > ahead[0]                                   # right lane car appears to the right
  assert (far[2] - far[0]) < (ahead[2] - ahead[0])             # farther = smaller
  assert ahead[1] > h / 2 - 50                                 # tail lights sit a bit below the horizon
  assert vehicle_box(6.0, 3.6, [0, 0, 0], w, h) is None        # too close/wide angle for the narrow cam


# ---------------- camera-only pipeline ----------------

from openpilot.sunnypilot.selfdrive.controls.lib.cut_in.vision_detector import StripLayout, make_layout, postprocess  # noqa: E402
from openpilot.sunnypilot.selfdrive.controls.lib.cut_in.vision_tracker import CameraModel, VisionTracker  # noqa: E402

CAM = CameraModel(1928, 1208, 2648.0)


def _box_for(cam, x, y_near_left, y_near_right, car_h=1.4):
  """Synthetic detector box for a car whose rear spans [y_left, y_right] at forward distance x (camera frame)."""
  f, cx, cy, h = cam.focal, cam.width / 2, cam.height / 2, cam.height_m
  u0, u1 = cx + f * y_near_left / x, cx + f * y_near_right / x
  v_bottom = cy + f * h / x
  v_top = cy - f * (car_h - h) / x
  return (u0, v_top, u1, v_bottom)


def test_ground_geometry_distance_and_side():
  x, yl, yr = 30.0, 2.7, 4.5           # right-lane car, near side 2.7 m right
  gl = CAM.ground_point(*_box_for(CAM, x, yl, yr)[0::3])
  assert abs(gl[0] - x) < 0.05 and abs(gl[1] - yl) < 0.05
  assert CAM.ground_point(CAM.width / 2, CAM.height / 2 - 5) is None    # above the horizon: not on the road


def test_tracker_reports_near_side_and_speed():
  trk = VisionTracker(CAM)
  out = []
  for i in range(30):
    t = i * 0.05
    x = 30.0 + 2.0 * t                 # pulling away at 2 m/s
    out = trk.update(t, [_box_for(CAM, x, 2.7 - 0.5 * t, 4.5 - 0.5 * t)], v_ego=25.0)
  assert len(out) == 1
  o = out[0]
  assert o.source == "vision" and o.half_width is None   # predictor applies VISION_EDGE_HALF_WIDTH
  assert abs(o.y - (2.7 - 0.5 * 1.45)) < 0.1             # near side, drifting toward us
  assert abs(o.v_lead - 27.0) < 0.5                      # 25 + 2 m/s


def test_tracker_box_spanning_path_is_in_lane():
  trk = VisionTracker(CAM)
  for i in range(5):
    out = trk.update(i * 0.05, [_box_for(CAM, 40.0, -0.9, 0.9)], v_ego=25.0)
  assert out and out[0].y == 0.0


def test_tracker_skips_cut_off_boxes():
  trk = VisionTracker(CAM)
  for i in range(5):
    out = trk.update(i * 0.05, [(0.0, 600.0, 300.0, 900.0)], v_ego=25.0)   # touches the image edge
  assert out == []


def test_detector_postprocess_maps_back_to_camera():
  lay = make_layout(1164, 874, horizon_y=405.0)
  assert isinstance(lay, StripLayout)
  n = sum((416 // s) ** 2 for s in (8, 16, 32))
  raw = np.zeros((1, n, 85), np.float32)        # YOLOX exports objectness/class already as probabilities
  raw[..., 2:4] = 0.0
  # one confident "car" in the bottom (right) half at stride-8 cell (30, 40)
  cell = (208 // 8 + 12) * (416 // 8) + 30
  raw[0, cell, 0:2] = 0.0
  raw[0, cell, 2:4] = np.log(40.0 / 8)                   # 40 px box in model space
  raw[0, cell, 4] = 1.0
  raw[0, cell, 5 + 2] = 1.0                              # COCO class 2 = car
  dets = postprocess(raw, lay, conf=0.5)
  assert len(dets) == 1 and dets[0].cls == 2
  d = dets[0]
  assert d.x0 > lay.right_x0 and d.x1 < 1164              # landed in the right half of the camera image
  assert lay.band_y0 <= d.y0 < d.y1 <= lay.band_y0 + lay.band_h + 1
