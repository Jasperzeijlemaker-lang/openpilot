import numpy as np

import openpilot.cereal.messaging as messaging
from openpilot.cereal import log
from openpilot.common.params import Params
from openpilot.selfdrive.car.cruise import V_CRUISE_UNSET
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.model_speed import (
  PARAM, SmartCruiseControlModelSpeed)

T_IDXS = np.array(ModelConstants.T_IDXS)
V_EGO = 29.   # m/s, about 65 mph
V_SET = 33.   # the driver's max, about 74 mph


def model(points, lead=None, stop=False):
  """A model speed plan through (t, v) points. lead: (prob, dist, speed)."""
  md = messaging.new_message('modelV2').modelV2
  ts, vs = zip(*points, strict=True)
  vel = log.XYZTData.new_message()
  vel.x = [float(v) for v in np.interp(T_IDXS, ts, vs)]
  vel.t = [float(t) for t in T_IDXS]
  md.velocity = vel
  md.action.shouldStop = stop
  if lead is not None:
    leads = md.init('leadsV3', 1)
    leads[0].prob = lead[0]
    leads[0].x = [lead[1]] * 6
    leads[0].v = [lead[2]] * 6
  return md


def steady(v):
  return model([(0., v), (10., v)])


class TestModelSpeed:
  def setup_method(self):
    Params().put_bool(PARAM, True)
    self.ms = SmartCruiseControlModelSpeed()

  def drive(self, md, seconds, v_ego=V_EGO, enabled=True, override=False, v_set=V_SET):
    out = []
    for _ in range(int(seconds * 20)):
      self.ms.update({'modelV2': md}, enabled, override, v_ego, 0., v_set)
      out.append(self.ms.output_v_target)
    return out

  def test_curve_ahead_slows_early(self):
    # plan: from 29 m/s down to 22 m/s in 2.5 s (a curve), then back up
    self.drive(model([(0., V_EGO), (2.5, 22.), (6., 22.), (10., V_EGO)]), 2.)
    assert 21.5 < self.ms.output_v_target < 23.
    assert self.ms.slowing

  def test_speeds_back_up_after(self):
    self.drive(model([(0., V_EGO), (2.5, 22.), (10., 22.)]), 2.)
    low = self.ms.output_v_target
    self.drive(model([(0., 22.), (3., 27.), (10., 30.)]), 3., v_ego=22.)
    assert self.ms.output_v_target > low + 3.
    assert not self.ms.slowing

  def test_lets_go_at_once_when_the_model_is_done_slowing(self):
    # owner, fork 1.3: it kept slowing ~2 s after the reason was gone. Going back up must not be smoothed.
    self.drive(model([(0., V_EGO), (2.5, 22.), (10., 22.)]), 2.)
    assert self.ms.output_v_target < 23.
    self.drive(steady(V_EGO), 1. / 20)             # one model frame later the plan is flat again
    assert self.ms.output_v_target > V_EGO - 0.6

  def test_ramp_up_looks_ahead(self):
    # merging onto the highway at 20 m/s, the plan climbs to 30 m/s: aim for where it will be in 3 s, not where it is now
    self.drive(model([(0., 20.), (3., 26.), (8., 30.)]), 2., v_ego=20.)
    assert 25. < self.ms.output_v_target < 27.

  def test_never_above_the_drivers_set_speed(self):
    out = self.drive(steady(40.), 3.)
    assert max(out) <= V_SET

  def test_steady_cruise_follows_the_plan(self):
    self.drive(steady(31.), 3.)
    assert abs(self.ms.output_v_target - 31.) < 0.6

  def test_small_wiggles_do_not_hunt_the_buttons(self):
    rng = np.random.default_rng(0)
    out = []
    for _ in range(200):
      out += self.drive(steady(31. + rng.normal(0., 0.15)), 0.05)
    changes = sum(abs(a - b) > 1e-6 for a, b in zip(out[1:], out[:-1], strict=True))
    assert changes <= 2

  def test_not_set_below_the_car_ahead(self):
    # the plan sits just behind a car going 25 m/s: the radar cruise follows it, the set speed stays above it
    self.drive(model([(0., V_EGO), (3., 24.5), (10., 24.5)], lead=(0.9, 35., 25.)), 3.)
    assert self.ms.output_v_target >= 25.9

  def test_an_unsure_car_ahead_is_ignored(self):
    self.drive(model([(0., V_EGO), (3., 22.), (10., 22.)], lead=(0.2, 35., 28.)), 3.)
    assert self.ms.output_v_target < 23.

  def test_red_light_with_no_car_ahead_asks_to_brake(self):
    self.drive(model([(0., 15.), (3., 0.5), (10., 0.)], stop=True), 1., v_ego=15.)
    assert self.ms.wants_stop

  def test_stopping_behind_a_car_is_left_to_the_stock_cruise(self):
    self.drive(model([(0., 15.), (3., 0.5), (10., 0.)], lead=(0.9, 20., 2.), stop=True), 1., v_ego=15.)
    assert not self.ms.wants_stop

  def test_gas_pedal_disengaged_or_slow_traffic_hands_back(self):
    for kw in ({'override': True}, {'enabled': False}, {'v_ego': 3.}):
      self.drive(steady(25.), 2.)
      self.drive(steady(25.), 0.1, **kw)
      assert not self.ms.active and self.ms.output_v_target == V_CRUISE_UNSET

  def test_off_does_nothing(self):
    Params().put_bool(PARAM, False)
    ms = SmartCruiseControlModelSpeed()
    for _ in range(60):
      ms.update({'modelV2': steady(20.)}, True, False, V_EGO, 0., V_SET)
    assert not ms.active and ms.output_v_target == V_CRUISE_UNSET
