"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Smart Cruise Control - Model Speed: lets the driving model choose the speed on cars where openpilot cannot use the gas
and brake itself (stock cruise, like the Hyundai Ioniq 6). The model plans a speed for the next few seconds, learned
from millions of minutes of people driving: slower for curves, merging cars, slowing traffic, back up again after.
Model Speed turns that plan into a cruise set speed, and Intelligent Cruise Button Management presses the stock
cruise's buttons until the car's set speed matches. The car's own cruise does the actual speeding up and slowing down.

Limits:
  * never above the driver's set speed (the "max"), which stays in charge
  * cannot stop: the stock cruise will not go below its lowest set speed (20 mph / 30 km/h). When the model wants to
    stop with no car in front (a red light, a stop sign), an alert tells the driver to brake
  * the stock radar cruise keeps the gap to the car in front. The set speed is never put below that car's speed (plus a
    little), so the two don't fight and the car isn't held back when the car in front pulls away
Camera only: everything it reads comes from the driving model, which only sees the road cameras.
"""
import numpy as np

import openpilot.cereal.messaging as messaging
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.car.cruise import V_CRUISE_UNSET
from openpilot.selfdrive.modeld.constants import ModelConstants

PARAM = "SmartCruiseControlModelSpeed"

SLOW_WINDOW = (0.5, 3.0)   # s: slowing down, aim for the slowest point of the plan in this window (be early)
T_AHEAD = 3.0              # s: speeding up, aim for where the plan is this far ahead (cruise buttons are slow)
DOWN_DEADBAND = 0.5        # m/s below our speed before the plan counts as slowing
FILTER_TAU = 0.5           # s: smoothing of the target, on the way down only (going back up is immediate)
HYSTERESIS = 0.5           # m/s (~1 mph): the target only moves when the plan moved this much, so buttons don't hunt
LEAD_PROB = 0.5            # the model must be at least this sure about a car in front to count it
LEAD_MAX_DIST = 80.        # m
LEAD_HEADROOM = 1.0        # m/s: never set below the car-in-front's speed plus this; the radar cruise follows it
SLOWING_ALERT = 1.5        # m/s: show "slowing" when the target is this far below our speed
STOP_SPEED = 2.0           # m/s: the model wants to stop when its plan gets this slow
MIN_V_EGO = 5.0            # m/s: below this (stop-and-go) it hands back to the stock cruise


class SmartCruiseControlModelSpeed:
  def __init__(self):
    self.params = Params()
    self.frame = -1
    self.enabled = bool(self.params.get(PARAM, return_default=True))
    self.active = False
    self.slowing = False
    self.wants_stop = False
    self.v_plan_raw = 0.
    self._v_filt: float | None = None
    self.output_v_target = V_CRUISE_UNSET
    self.output_a_target = 0.
    self._alpha = DT_MDL / (FILTER_TAU + DT_MDL)
    self._t_idxs = np.array(ModelConstants.T_IDXS)
    self._t_slow = np.linspace(*SLOW_WINDOW, 6)

  @property
  def is_enabled(self) -> bool:
    return self.enabled

  @property
  def is_active(self) -> bool:
    return self.active

  def reset(self) -> None:
    self.active = self.slowing = self.wants_stop = False
    self._v_filt = None
    self.output_v_target = V_CRUISE_UNSET
    self.output_a_target = 0.

  def plan_target(self, md, v_ego: float) -> tuple[float, bool]:
    """The speed the model wants a cruise set speed to aim for, and whether it wants to stop."""
    vx = list(md.velocity.x)
    if len(vx) != len(self._t_idxs):
      return v_ego, False
    plan = np.interp(self._t_slow, self._t_idxs, vx)
    v_min = float(np.min(plan))
    if v_min < v_ego - DOWN_DEADBAND:
      target = v_min                                                # slowing: be early
    else:
      target = float(np.interp(T_AHEAD, self._t_idxs, vx))          # cruising or speeding up: look ahead
    wants_stop = bool(md.action.shouldStop) or v_min < STOP_SPEED
    if len(md.leadsV3):
      lead = md.leadsV3[0]
      if lead.prob > LEAD_PROB and len(lead.x) and lead.x[0] < LEAD_MAX_DIST and len(lead.v):
        target = max(target, float(lead.v[0]) + LEAD_HEADROOM)     # keeping the gap is the radar cruise's job
        wants_stop = False                                          # it also stops behind that car by itself
    return max(target, 0.), wants_stop

  def update(self, sm: messaging.SubMaster, long_enabled: bool, long_override: bool, v_ego: float, a_ego: float,
             v_cruise_setpoint: float) -> None:
    self.frame += 1
    if self.frame % int(1. / DT_MDL) == 0:
      self.enabled = bool(self.params.get(PARAM, return_default=True))

    if not self.enabled or not long_enabled or long_override or v_ego < MIN_V_EGO:
      self.reset()
      return

    md = sm['modelV2']
    self.v_plan_raw, stop = self.plan_target(md, v_ego)
    if self._v_filt is None:
      self._v_filt = self.v_plan_raw
    if self.v_plan_raw >= self._v_filt:
      self._v_filt = self.v_plan_raw   # the model is done slowing: let go at once
    else:
      self._v_filt += self._alpha * (self.v_plan_raw - self._v_filt)

    target = min(self._v_filt, v_cruise_setpoint)
    # Coming back up from a slowdown skips the hysteresis, so the cruise stops braking at once.
    letting_go = self.active and target > self.output_v_target and self.output_v_target < v_ego - DOWN_DEADBAND
    if not self.active or abs(target - self.output_v_target) >= HYSTERESIS or target >= v_cruise_setpoint or letting_go:
      self.output_v_target = float(target)
    self.active = True
    self.output_a_target = float(md.action.desiredAcceleration)
    self.slowing = self.output_v_target < v_ego - SLOWING_ALERT
    self.wants_stop = stop
