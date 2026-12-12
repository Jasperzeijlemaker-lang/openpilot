import numpy as np

from openpilot.sunnypilot.selfdrive.vehicle_watch.fusion import CameraFusion, WIDE_MAX_DIST
from openpilot.sunnypilot.selfdrive.vehicle_watch.tracker import CameraModel, CameraVehicle, VehicleTracker, _DEVICE_FROM_VIEW
from openpilot.sunnypilot.selfdrive.vehicle_watch.tests.test_vehicle_watch import box_for

NARROW = (1344, 760, 1141.5)   # comma 4 road cameras, as vehicle_watchd sets them up
WIDE = (1344, 760, 567.0 / 4 * 3)


def project(cam, x, y_right, z_down):
  """Road point (m from the camera: ahead, right, down) -> pixel, through the same rotations the camera model inverts."""
  view = _DEVICE_FROM_VIEW.T @ cam._cam_from_road @ np.array([x, y_right, z_down])
  return cam.focal * view[0] / view[2] + cam.width / 2, cam.focal * view[1] / view[2] + cam.height / 2


def test_wide_camera_tilt_is_undone():
  # The wide camera sits slightly turned against the device (wideFromDeviceEuler). Road points must still come back right.
  cam = CameraModel(*WIDE, rpy=(0., 0.02, -0.01), cam_from_device_rpy=(0.005, -0.03, 0.04))
  for x, y in ((5., 3.5), (12., -3.5), (30., 0.)):
    u, v = project(cam, x, y, cam.height_m)
    gx, gy = cam.ground_point(u, v)
    assert abs(gx - x) < 1e-6 and abs(gy - y) < 1e-6


def test_no_tilt_is_the_same_as_before():
  a = CameraModel(*NARROW, rpy=(0., 0.03, 0.01))
  b = CameraModel(*NARROW, rpy=(0., 0.03, 0.01), cam_from_device_rpy=(0., 0., 0.))
  assert a.ground_point(700., 600.) == b.ground_point(700., 600.)
  assert a.horizon_row() == b.horizon_row()


def run_tracker(cam, x0, y_side, closing=0., seconds=1.0, dt=0.05):
  trk = VehicleTracker(cam)
  out, x = [], x0
  for i in range(int(seconds / dt)):
    box = box_for(cam, x, *y_side)
    in_view = 0 < box[0] and box[2] < cam.width and box[3] < cam.height
    out = trk.update(i * dt, [box] if in_view else [], 25., light_scores=[(0., 0.)] if in_view else None)
    x -= closing * dt
  return out


def test_car_close_in_the_next_lane_is_seen_by_the_wide_camera_only():
  # Rear bumper 4 m ahead of the camera, in the lane on our right: outside the narrow camera's view
  side = (2.7, 4.5)
  assert run_tracker(CameraModel(*NARROW), 4., side) == []
  seen = run_tracker(CameraModel(*WIDE), 4., side)
  assert len(seen) == 1
  v = seen[0]
  assert abs(v.d_rel - (4. - 1.52)) < 0.5      # openpilot lead convention: from ~1.5 m ahead of the camera
  assert -4.3 < v.y_rel < -3.0                 # about one lane to the right (y_rel is left positive)


def test_far_car_is_still_measured_by_the_narrow_camera():
  side = (2.7, 4.5)
  assert len(run_tracker(CameraModel(*NARROW), 30., side)) == 1


def car(vid, d, y_left, signal=0, prob=0.):
  return CameraVehicle(vid=vid, d_rel=d, y_rel=y_left, y_near=0., v_rel=0., signal=signal, signal_prob=prob, box=(0, 0, 1, 1))


def test_a_car_keeps_its_id_from_the_wide_view_into_the_narrow_view():
  f = CameraFusion()
  ids = set()
  # beside us: wide only (wide id 7)
  for i in range(10):
    out = f.update(i * 0.05, [], [car(7, 2. + 0.2 * i, -3.5)])
    ids |= {v.vid for v in out}
  # it pulls ahead: both cameras (narrow id 31)
  for i in range(10, 20):
    out = f.update(i * 0.05, [car(31, 2. + 0.2 * i, -3.4)], [car(7, 2.3 + 0.2 * i, -3.6)])
    assert len(out) == 1
    ids |= {v.vid for v in out}
  # far ahead: narrow only
  for i in range(20, 30):
    out = f.update(i * 0.05, [car(31, 2. + 0.2 * i, -3.4)], [])
    ids |= {v.vid for v in out}
  assert len(ids) == 1


def test_narrow_numbers_win_where_both_cameras_see_it():
  out = CameraFusion().update(0., [car(1, 20., -3.5)], [car(2, 21.5, -3.9)])
  assert len(out) == 1 and out[0].d_rel == 20. and out[0].y_rel == -3.5


def test_the_wide_camera_can_supply_the_turn_signal():
  out = CameraFusion().update(0., [car(1, 12., -3.5)], [car(2, 12.5, -3.6, signal=-1, prob=0.8)])
  assert out[0].signal == -1 and out[0].signal_prob == 0.8
  out = CameraFusion().update(0., [car(1, 12., -3.5, signal=-1, prob=0.9)], [car(2, 12.5, -3.6)])
  assert out[0].signal == -1 and out[0].signal_prob == 0.9


def test_two_different_cars_are_not_joined():
  # one in our lane ahead, one in the next lane at the same distance
  out = CameraFusion().update(0., [car(1, 15., 0.)], [car(2, 15., -3.5)])
  assert len(out) == 2 and len({v.vid for v in out}) == 2


def test_far_cars_from_the_wide_camera_are_left_out():
  out = CameraFusion().update(0., [], [car(2, WIDE_MAX_DIST + 5., -3.5)])
  assert out == []


def test_ids_are_unique_every_frame():
  f = CameraFusion()
  rng = np.random.default_rng(0)
  for i in range(200):
    n = [car(int(k), float(rng.uniform(5, 60)), float(rng.choice([-3.5, 0., 3.5]))) for k in rng.choice(20, 4, replace=False)]
    w = [car(int(k), float(rng.uniform(2, 40)), float(rng.choice([-7., -3.5, 3.5, 7.]))) for k in rng.choice(20, 3, replace=False)]
    out = f.update(i * 0.05, n, w)
    assert len({v.vid for v in out}) == len(out)
    assert all(0 < v.vid <= 65000 for v in out)
