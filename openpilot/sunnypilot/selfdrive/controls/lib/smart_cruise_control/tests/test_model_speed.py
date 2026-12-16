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
V_SET = 31.


def model(v_plan_end, v_now=V_EGO, lead=None, stop=False, accel=0.):
  """A model plan that goes from v_now to v_plan_end over 3 s and stays there. lead: (prob, dist, speed)."""
  md = messaging.new_message('modelV2').modelV2
  vel = log.XYZTData.new_message()
  vel.x = [float(v) for v in np.interp(T_IDXS, [0., 3.], [v_now, v_plan_end])]
  vel.t = [float(t) for t in T_IDXS]
  md.velocity = vel
  md.action.desiredAcceleration = accel
  md.action.shouldStop = stop
  if lead is not None:
    leads = md.init('leadsV3', 1)
    leads[0].prob = lead[0]
    leads[0].x = [lead[1]] * 6
    leads[0].v = [lead[2]] * 6
  return md


class TestModelSpeed:
  def setup_method(self):
    Params().put_bool(PARAM, True)
    self.ms = SmartCruiseControlModelSpeed()

  def drive(self, md, seconds, v_ego=V_EGO, enabled=True, override=False):
    out = []
    for _ in range(int(seconds * 20)):
      self.ms.update({'modelV2': md}, enabled, override, v_ego, 0., V_SET)
      out.append((self.ms.active, self.ms.output_v_target))
    return out

  def test_slower_plan_lowers_the_set_speed(self):
    out = self.drive(model(V_EGO - 4.), 2.)
    assert self.ms.active
    assert V_EGO - 4.5 < self.ms.output_v_target < V_EGO - 2.
    assert all(v <= V_SET for a, v in out if a)

  def test_a_short_dip_does_nothing(self):
    self.drive(model(V_EGO - 4.), 0.3)
    self.drive(model(V_EGO), 2.)
    assert not self.ms.active

  def test_a_small_difference_does_nothing(self):
    self.drive(model(V_EGO - 0.6), 3.)
    assert not self.ms.active and self.ms.output_v_target == V_CRUISE_UNSET

  def test_following_the_car_ahead_is_left_to_the_stock_cruise(self):
    # the plan only slows to the speed of a car 30 m ahead: the radar cruise already does that
    self.drive(model(V_EGO - 4., lead=(0.9, 30., V_EGO - 4.)), 3.)
    assert not self.ms.active

  def test_slowing_below_the_car_ahead_still_counts(self):
    # e.g. a car cutting in between: the plan wants to go well below the car further ahead
    self.drive(model(V_EGO - 6., lead=(0.9, 40., V_EGO - 1.)), 2.)
    assert self.ms.active

  def test_an_unsure_lead_is_ignored(self):
    self.drive(model(V_EGO - 4., lead=(0.2, 30., V_EGO)), 2.)
    assert self.ms.active

  def test_lets_go_once_the_plan_is_back_up(self):
    self.drive(model(V_EGO - 4.), 2.)
    assert self.ms.active
    self.drive(model(V_EGO), 0.5)
    assert self.ms.active          # holds a moment
    self.drive(model(V_EGO), 2.)
    assert not self.ms.active and self.ms.output_v_target == V_CRUISE_UNSET

  def test_never_above_the_set_speed(self):
    self.drive(model(V_EGO - 3.), 2., v_ego=V_SET + 5.)   # going faster than set, e.g. downhill
    assert self.ms.output_v_target <= V_SET

  def test_gas_pedal_or_disengaged_resets(self):
    self.drive(model(V_EGO - 4.), 2.)
    self.drive(model(V_EGO - 4.), 0.1, override=True)
    assert not self.ms.active
    self.drive(model(V_EGO - 4.), 2.)
    self.drive(model(V_EGO - 4.), 0.1, enabled=False)
    assert not self.ms.active

  def test_wanting_to_stop_asks_the_driver_to_brake(self):
    self.drive(model(0.5, stop=True), 2.)
    assert self.ms.active and self.ms.wants_stop

  def test_off_does_nothing(self):
    Params().put_bool(PARAM, False)
    ms = SmartCruiseControlModelSpeed()
    for _ in range(60):
      ms.update({'modelV2': model(V_EGO - 6.)}, True, False, V_EGO, 0., V_SET)
    assert not ms.active and ms.output_v_target == V_CRUISE_UNSET

  def test_slow_traffic_is_left_alone(self):
    self.drive(model(1.), 2., v_ego=3.)
    assert not self.ms.active
