"""Vehicle Watch (camera only): geometry, tracking, turn signals, and the whole chain into Merge Assist."""
import numpy as np

from openpilot.cereal import messaging
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.car.cruise import V_CRUISE_UNSET
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.merge_controller import SmartCruiseControlMerge, MergeState, TRIGGER_BLINKER
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.tests.test_merge_controller import make_model, make_car_state
from openpilot.sunnypilot.selfdrive.vehicle_watch.blinker import BlinkerDetector, flash_probability, light_scores_nv12
from openpilot.sunnypilot.selfdrive.vehicle_watch.detector import StripLayout, join_seam, make_layout, postprocess
from openpilot.sunnypilot.selfdrive.vehicle_watch.tracker import CameraModel, VehicleTracker
from openpilot.sunnypilot.selfdrive.vehicle_watch.vehicle_watchd import fill_message

W, H, F = 1344, 760, 1141.5          # comma 4 narrow road camera
CAM = CameraModel(W, H, F)
V_EGO = 31.


CAR_LEN = 4.5


def box_for(cam, x, y_left_side, y_right_side, car_h=1.4):
  """Picture box of a vehicle whose rear spans [y_left_side, y_right_side] (m, right positive) at x m from the camera.
  Like a real camera sees it: a vehicle off to one side also shows its flank, so the box's inner edge is its front corner."""
  cx, cy, h = cam.width / 2, cam.height / 2, cam.height_m
  u_l = cam.focal * y_left_side / (x + CAR_LEN if y_left_side > 0 else x)
  u_r = cam.focal * y_right_side / (x + CAR_LEN if y_right_side < 0 else x)
  return (cx + u_l, cy - cam.focal * (car_h - h) / x, cx + u_r, cy + cam.focal * h / x)


class Scene:
  """A grey road with one vehicle drawn as a box, with tail lamps that can flash."""

  def __init__(self, x=40., y_center=3.6, closing=6., signal=0, brake=False, hazards=False, seed=0):
    self.x, self.y, self.closing = x, y_center, closing
    self.signal, self.brake, self.hazards = signal, brake, hazards
    self.rng = np.random.default_rng(seed)
    self.t = 0.

  def frame(self, dt):
    self.t += dt
    self.x -= self.closing * dt
    b = box_for(CAM, self.x, self.y - 0.9, self.y + 0.9)
    y = np.full((H, W), 90, np.uint8)
    uv = np.full((H // 2, W // 2, 2), 128, np.uint8)
    x0, y0, x1, y1 = (int(v) for v in b)
    y[y0:y1, x0:x1] = 70
    lamp_h = max(2, (y1 - y0) // 6)
    lamp_w = max(2, (x1 - x0) // 6)
    ly0 = y0 + (y1 - y0) // 2
    on = (self.t * 1.5) % 1.0 < 0.5
    for side, x_from in ((-1, x0 + 1), (1, x1 - lamp_w - 1)):
      lit = self.brake or (on and (self.hazards or side == self.signal))
      if lit:
        y[ly0:ly0 + lamp_h, x_from:x_from + lamp_w] = 200
        uv[ly0 // 2:(ly0 + lamp_h) // 2 + 1, x_from // 2:(x_from + lamp_w) // 2 + 1] = (60, 190)
    y = np.clip(y.astype(int) + self.rng.integers(-3, 4, y.shape), 0, 255).astype(np.uint8)
    return y, uv, b


def run_chain(seconds=5., **scene_kw):
  params = Params()
  for key, val in (("SmartCruiseControlMerge", True), ("SmartCruiseControlMergeTestOnly", False),
                   ("SmartCruiseControlMergeBothSides", True), ("BlinkerWatch", True)):
    params.put_bool(key, val, block=True)
  params.put("SmartCruiseControlMergeMaxDrop", 30, block=True)
  scc = SmartCruiseControlMerge()
  tracker = VehicleTracker(CAM)
  scene = Scene(**scene_kw)
  cs = make_car_state(False, V_EGO)
  first = None
  for i in range(int(seconds / DT_MDL)):
    y, uv, b = scene.frame(DT_MDL)
    vehicles = tracker.update(i * DT_MDL, [b], V_EGO, y, uv)
    msg = messaging.new_message('cameraVehiclesSP')
    fill_message(msg, vehicles, i, True)
    scc.update({'modelV2': make_model([]), 'carState': cs, 'cameraVehiclesSP': msg.cameraVehiclesSP}, True, False, V_EGO, 0., V_EGO)
    if scc.state == MergeState.slowing and scc.output_v_target != V_CRUISE_UNSET and first is None:
      first = (i + 1) * DT_MDL, scc.candidate.trigger if scc.candidate is not None else None
  return first, scc


# ---------------- geometry and tracking ----------------

def test_ground_point_distance_and_side():
  x, yl, yr = 30.0, 2.7, 4.5
  b = box_for(CAM, x, yl, yr)
  gx, gy = CAM.ground_point(b[2], b[3])     # outer (rear) corner: on the road at the rear's distance
  assert abs(gx - x) < 0.05 and abs(gy - yr) < 0.05
  assert CAM.ground_point(W / 2, H / 2 - 5) is None


def test_tracker_reports_the_fields_merge_assist_reads():
  trk = VehicleTracker(CAM)
  out = []
  for i in range(30):
    t = i * 0.05
    x = 30.0 + 2.0 * t
    out = trk.update(t, [box_for(CAM, x, 2.7, 4.5)], V_EGO)
  assert len(out) == 1
  v = out[0]
  assert abs(v.y_near - 2.7) < 0.1                 # near side, right of us
  assert abs(v.y_rel - (-3.6)) < 0.15              # middle of the vehicle, LEFT positive (it is on the right)
  assert abs(v.v_rel - 2.0) < 0.3                  # pulling away at 2 m/s
  assert abs(v.d_rel - (x - 1.52)) < 0.3


def test_box_spanning_straight_ahead_is_in_our_lane():
  trk = VehicleTracker(CAM)
  for i in range(5):
    out = trk.update(i * 0.05, [box_for(CAM, 40.0, -0.9, 0.9)], V_EGO)
  assert out and out[0].y_near == 0.0 and abs(out[0].y_rel) < 0.05


def test_box_cut_off_by_the_picture_edge_is_not_reported():
  trk = VehicleTracker(CAM)
  for i in range(5):
    out = trk.update(i * 0.05, [(0.0, 400.0, 200.0, 700.0)], V_EGO)
  assert out == []


def test_ramp_vehicle_far_to_the_side_is_seen():
  # an on-ramp vehicle 8 m to our right at 25 m is inside the comma 4 narrow camera's view
  trk = VehicleTracker(CAM)
  for i in range(5):
    out = trk.update(i * 0.05, [box_for(CAM, 25.0, 7.1, 8.9)], V_EGO)
  assert out and abs(out[0].y_rel - (-8.0)) < 0.2


def test_detector_output_maps_back_to_the_picture():
  lay = make_layout(1164, 874, horizon_y=405.0)
  assert isinstance(lay, StripLayout)
  n = sum((416 // s) ** 2 for s in (8, 16, 32))
  raw = np.zeros((1, n, 85), np.float32)           # YOLOX exports objectness and class as probabilities
  cell = (208 // 8 + 12) * (416 // 8) + 30
  raw[0, cell, 2:4] = np.log(40.0 / 8)
  raw[0, cell, 4] = 1.0
  raw[0, cell, 5 + 2] = 1.0                        # COCO class 2 = car
  dets = postprocess(raw, lay, conf=0.5)
  assert len(dets) == 1 and dets[0].cls == 2
  assert dets[0].x0 > lay.right_x0 and dets[0].x1 < 1164


# ---------------- turn signals ----------------

def _seam_layout():
  return make_layout(964, 604, 304.)    # left half-strip ends at x=530, right one starts at x=434


def _join(boxes, scores=None):
  b = np.array(boxes, dtype=np.float32)
  sc = np.array(scores or [0.8] * len(boxes), dtype=np.float32)
  out_b, _out_s, _out_c = join_seam(b, sc, np.full(len(boxes), 2), _seam_layout())
  return sorted(tuple(int(v) for v in x) for x in out_b)


def test_vehicle_cut_in_two_by_the_strip_seam_is_joined():
  # a close car straight ahead, x 380..600: the left strip sees 380..530, the right strip 434..600
  assert _join([(380, 280, 530, 400), (434, 282, 600, 398)]) == [(380, 280, 600, 400)]


def test_cut_off_sliver_inside_a_whole_vehicle_box_is_dropped():
  # the left strip sees the whole car (333..492); the right strip adds a sliver that starts at its edge (434)
  assert _join([(333, 272, 492, 392), (434, 290, 491, 391)]) == [(333, 272, 492, 392)]


def test_two_separate_vehicles_near_the_seam_are_kept():
  # a car ahead-left ending at the seam and a different, higher-up (further) car starting at the other seam
  assert len(_join([(380, 330, 530, 400), (434, 290, 470, 318)])) == 2
  # vehicles away from the seam are untouched
  assert _join([(100, 300, 200, 360), (700, 300, 800, 360)]) == [(100, 300, 200, 360), (700, 300, 800, 360)]


def test_flash_detected_at_turn_signal_rates_only():
  t = np.arange(0, 2.5, 0.05)
  for hz in (1.0, 1.5, 2.0):
    assert flash_probability(t, 40.0 * (np.sin(2 * np.pi * hz * t) > 0) + 10.0) > 0.6
  assert flash_probability(t, np.full_like(t, 50.0)) < 0.1                  # brake light on
  assert flash_probability(t, 10.0 + 15.0 * t) < 0.2                         # vehicle getting closer


def test_hazards_are_not_a_turn_signal():
  det = BlinkerDetector()
  for i in range(50):
    on = 40.0 if np.sin(2 * np.pi * 1.5 * i * 0.05) > 0 else 5.0
    det.add_sample(1, i * 0.05, on, on)
  est = det.estimate(1)
  assert est.hazard > 0.5 and est.left < 0.2 and est.right < 0.2


def test_light_score_sees_the_lamp_on_its_side():
  y = np.full((64, 96), 60, np.uint8)
  uv = np.full((32, 48, 2), 128, np.uint8)
  y[20:30, 4:20] = 190
  uv[10:15, 2:10] = (40, 190)
  left, right = light_scores_nv12(y, uv, (0, 0, 96, 64))
  assert left > 5 and right < 1


# ---------------- whole chain: picture -> Vehicle Watch -> Merge Assist -> cruise speed ----------------

def test_right_lane_vehicle_signalling_left_brings_the_cruise_down():
  first, scc = run_chain(signal=-1)
  assert first is not None and first[1] == TRIGGER_BLINKER and first[0] < 4.5
  assert not scc.fault


def test_left_lane_vehicle_signalling_right_brings_the_cruise_down():
  first, _ = run_chain(signal=1, y_center=-3.6)
  assert first is not None and first[1] == TRIGGER_BLINKER


def test_no_signal_brake_lights_hazards_or_signalling_away_change_nothing():
  for kw in ({}, {"brake": True}, {"hazards": True}, {"signal": 1}):
    first, scc = run_chain(**kw)
    assert first is None and not scc.fault, kw
