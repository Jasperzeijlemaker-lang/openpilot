"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Smart Cruise Control - Model Speed: lets the driving model slow the car on cars where openpilot cannot use the gas and
brake (stock cruise, like the Hyundai Ioniq 6). The model plans a speed for the next few seconds, learned from millions
of minutes of people driving. When that plan is clearly slower than we are going, this asks for a lower set speed,
and Intelligent Cruise Button Management presses the stock cruise's speed-down button until it matches. The car's own
cruise does the actual slowing, as it does for any set-speed change.

What it does not do:
  * speed up: it only ever asks for less than the driver's set speed (the stock cruise and the driver do the rest)
  * stop: the stock cruise will not go below its lowest set speed (20 mph / 30 km/h). When the model wants to stop,
    an alert tells the driver to brake
  * follow cars: the stock radar cruise already keeps the gap to the car in front, so a slowdown that only matches the
    car ahead is left to it. That keeps the set speed from being dragged down every time we follow someone.
Camera only: everything it reads comes from the driving model, which only sees the road cameras.
"""
import numpy as np

import openpilot.cereal.messaging as messaging
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.car.cruise import V_CRUISE_UNSET
from openpilot.selfdrive.modeld.constants import ModelConstants

PARAM = "SmartCruiseControlModelSpeed"

PLAN_T = (0.5, 3.0)        # s: the part of the model's speed plan that matters for a cruise button loop
START_MARGIN = 1.0         # m/s (~2 mph) below our speed before it asks for anything
STOP_MARGIN = 0.3          # m/s: let go once the plan is this close to our speed again
START_TIME = 0.5           # s the plan must stay slower before it starts (no single-frame flickers)
RELEASE_TIME = 1.0         # s the plan must be back up before it lets go
FILTER_TAU = 0.5           # s: smoothing of the planned speed
LEAD_PROB = 0.5            # the model must be at least this sure about a car in front to count it
LEAD_MAX_DIST = 80.        # m
LEAD_SPEED_MARGIN = 0.5    # m/s: a plan down to the car-in-front's speed (minus this) is the radar cruise's job
STOP_SPEED = 2.0           # m/s: the model wants to stop when its plan gets this slow
MIN_V_EGO = 5.0            # m/s: below this the driver is in stop-and-go traffic; nothing to add


class SmartCruiseControlModelSpeed:
  def __init__(self):
    self.params = Params()
    self.frame = -1
    self.enabled = self.params.get_bool(PARAM)
    self.active = False
    self.wants_stop = False
    self.v_plan: float | None = None
    self.v_plan_raw = 0.
    self.output_v_target = V_CRUISE_UNSET
    self.output_a_target = 0.
    self._below_t = 0.
    self._above_t = 0.
    self._alpha = DT_MDL / (FILTER_TAU + DT_MDL)
    self._t_idxs = np.array(ModelConstants.T_IDXS)

  @property
  def is_enabled(self) -> bool:
    return self.enabled

  @property
  def is_active(self) -> bool:
    return self.active

  def reset(self, v_ego: float) -> None:
    self.active = False
    self.wants_stop = False
    self._below_t = self._above_t = 0.
    self.v_plan = None
    self.output_v_target = V_CRUISE_UNSET
    self.output_a_target = 0.

  def planned_speed(self, md, v_ego: float) -> float:
    """Slowest speed in the model's plan over the next PLAN_T seconds, not counting what following the car ahead needs."""
    vx = list(md.velocity.x)
    if len(vx) != len(self._t_idxs):
      return v_ego
    t = np.linspace(*PLAN_T, 6)
    v = float(np.min(np.interp(t, self._t_idxs, vx)))
    if len(md.leadsV3):
      lead = md.leadsV3[0]
      if lead.prob > LEAD_PROB and len(lead.x) and lead.x[0] < LEAD_MAX_DIST and len(lead.v):
        if v >= float(lead.v[0]) - LEAD_SPEED_MARGIN:
          return max(v_ego, v)   # the plan only follows the car ahead: that is the radar cruise's job
    return v

  def update(self, sm: messaging.SubMaster, long_enabled: bool, long_override: bool, v_ego: float, a_ego: float,
             v_cruise_setpoint: float) -> None:
    self.frame += 1
    if self.frame % int(1. / DT_MDL) == 0:
      self.enabled = self.params.get_bool(PARAM)

    if not self.enabled or not long_enabled or long_override or v_ego < MIN_V_EGO:
      self.reset(v_ego)
      return

    md = sm['modelV2']
    self.v_plan_raw = self.planned_speed(md, v_ego)
    if self.v_plan is None:
      self.v_plan = self.v_plan_raw
    self.v_plan += self._alpha * (self.v_plan_raw - self.v_plan)
    stop = bool(md.action.shouldStop) or self.v_plan_raw < STOP_SPEED

    if not self.active:
      slower = max(self.v_plan, self.v_plan_raw) < v_ego - START_MARGIN   # now and smoothed: no flicker starts it
      self._below_t = self._below_t + DT_MDL if slower else 0.
      if self._below_t >= START_TIME:
        self.active = True
        self._above_t = 0.
    else:
      self._above_t = self._above_t + DT_MDL if self.v_plan > v_ego - STOP_MARGIN else 0.
      if self._above_t >= RELEASE_TIME:
        self.active = False
        self._below_t = 0.

    self.wants_stop = self.active and stop
    if self.active:
      self.output_v_target = float(min(max(self.v_plan, 0.), v_cruise_setpoint))
      self.output_a_target = float(md.action.desiredAcceleration)
    else:
      self.output_v_target = V_CRUISE_UNSET
      self.output_a_target = 0.
