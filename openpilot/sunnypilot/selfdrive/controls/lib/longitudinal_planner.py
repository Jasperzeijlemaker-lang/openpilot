"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""

from openpilot.cereal import messaging, custom
from opendbc.car import structs
from openpilot.common.constants import CV
from openpilot.selfdrive.car.cruise import V_CRUISE_MAX
from openpilot.selfdrive.controls.lib.curve_speed import CurveSpeed
from openpilot.sunnypilot.selfdrive.controls.lib.e2e_alerts_helper import E2EAlertsHelper
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.smart_cruise_control import SmartCruiseControl
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.merge_controller import MergeState
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.curve_speed import button_cruise_curve_speed
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.speed_limit_assist import SpeedLimitAssist
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.speed_limit_resolver import SpeedLimitResolver
from openpilot.sunnypilot.selfdrive.controls.lib.stop_hold import StopHold
from openpilot.sunnypilot.selfdrive.selfdrived.events import EventsSP
from openpilot.sunnypilot.models.helpers import get_active_bundle

SET_SPEED_LEASH = 5. * CV.MPH_TO_MS  # m/s: our set speed is never more than this below the car's speed
LEASHED_SOURCES = (custom.LongitudinalPlanSP.LongitudinalPlanSource.sccMerge,
                   custom.LongitudinalPlanSP.LongitudinalPlanSource.sccModel)

LongitudinalPlanSource = custom.LongitudinalPlanSP.LongitudinalPlanSource
EventNameSP = custom.OnroadEventSP.EventName


class NoCurveSpeed:
  def reset(self):
    pass

  def update(self, model, roll) -> float:
    return 0.0


class LongitudinalPlannerSP:
  dt: float

  def __init__(self, CP: structs.CarParams, CP_SP: structs.CarParamsSP, mpc):
    self.events_sp = EventsSP()
    self.resolver = SpeedLimitResolver()
    self.scc = SmartCruiseControl()
    self.resolver = SpeedLimitResolver()
    self.sla = SpeedLimitAssist(CP, CP_SP)
    self.generation = int(model_bundle.generation) if (model_bundle := get_active_bundle()) else None
    self.source = LongitudinalPlanSource.cruise
    self.e2e_alerts_helper = E2EAlertsHelper()
    self.openpilot_longitudinal = CP.openpilotLongitudinalControl

    self.output_v_target = 0.
    self.output_a_target = 0.
    self.stop_hold = StopHold()

  # LongitudinalPlanner assigns this every frame: a release shorter than the debounce keeps the stop
  @property
  def output_should_stop(self) -> bool:
    return self.stop_hold.should_stop

  @output_should_stop.setter
  def output_should_stop(self, should_stop: bool) -> None:
    self.stop_hold.update(should_stop)

  def _vision_v_target(self) -> float:
    vision = self.scc.vision
    if self.openpilot_longitudinal:
      return vision.output_v_target
    # Button-driven cruise: the number becomes the set speed as it is, so hand out the real curve speed.
    # v_target only exists once the vision controller has run with the cruise engaged
    return button_cruise_curve_speed(vision.is_active, vision.output_v_target, getattr(vision, 'v_target', 0.))

  def update_targets(self, sm: messaging.SubMaster, v_ego: float, a_ego: float, v_cruise: float) -> tuple[float, float]:
    CS = sm['carState']
    v_cruise_cluster_kph = min(CS.vCruiseCluster, V_CRUISE_MAX)
    v_cruise_cluster = v_cruise_cluster_kph * CV.KPH_TO_MS

    long_enabled = sm['carControl'].enabled
    long_override = sm['carControl'].cruiseControl.override

    # Smart Cruise Control
    self.scc.update(sm, long_enabled, long_override, v_ego, a_ego, v_cruise)
    if self.scc.merge.fault_alert:
      self.events_sp.add(EventNameSP.mergeAssistFault)
    elif self.scc.merge.brake_warning:
      self.events_sp.add(EventNameSP.mergeAssistBrake)
    elif self.scc.merge.state == MergeState.slowing:
      self.events_sp.add(EventNameSP.mergeAssistTest if self.scc.merge.test_only else EventNameSP.mergeAssistSlowing)
    elif self.scc.exit_watch.split:
      self.events_sp.add(EventNameSP.exitWatchTest)
    if self.scc.model_speed.wants_stop:
      self.events_sp.add(EventNameSP.modelSpeedStop)

    # Speed Limit Resolver
    self.resolver.update(v_ego, sm)

    # Speed Limit Assist
    has_speed_limit = self.resolver.speed_limit_valid or self.resolver.speed_limit_last_valid
    self.sla.update(long_enabled, long_override, v_ego, a_ego, v_cruise_cluster, self.resolver.speed_limit,
                    self.resolver.speed_limit_final_last, has_speed_limit, self.resolver.distance, self.events_sp)

    targets = {
      LongitudinalPlanSource.cruise: (v_cruise, a_ego),
      LongitudinalPlanSource.sccVision: (self._vision_v_target(), self.scc.vision.output_a_target),
      LongitudinalPlanSource.sccMap: (self.scc.map.output_v_target, self.scc.map.output_a_target),
      LongitudinalPlanSource.sccMerge: (self.scc.merge.output_v_target, self.scc.merge.output_a_target),
      LongitudinalPlanSource.sccModel: (self.scc.model_speed.output_v_target, self.scc.model_speed.output_a_target),
      LongitudinalPlanSource.speedLimitAssist: (self.sla.output_v_target, self.sla.output_a_target),
    }

    self.source = min(targets, key=lambda k: targets[k][0])
    self.output_v_target, self.output_a_target = targets[self.source]
    if self.source in LEASHED_SOURCES and not long_override:
      # The car's own cruise brakes until it reaches the set speed. A set speed far below our speed means it keeps
      # braking after the reason is gone, while the buttons climb back up. Keep the set speed just under our speed
      # and let it walk down with the car instead (owner, fork 1.3: kept slowing ~2 s, got honked at).
      self.output_v_target = max(self.output_v_target, min(v_ego - SET_SPEED_LEASH, v_cruise))
    if self.source == LongitudinalPlanSource.sccModel and self.scc.model_speed.slowing and not self.scc.model_speed.wants_stop:
      self.events_sp.add(EventNameSP.modelSpeedSlowing)
    return self.output_v_target, self.output_a_target

  def _update_curve_speed(self) -> None:
    # with Smart Cruise Control vision on, curve slowdown is its job, not upstream's e2e curve offset
    scc_curves = self.scc.vision.enabled and self.openpilot_longitudinal
    if scc_curves != isinstance(self.curve_speed, NoCurveSpeed):
      self.curve_speed = NoCurveSpeed() if scc_curves else CurveSpeed(self.dt)

  def update(self, sm: messaging.SubMaster) -> None:
    self._update_curve_speed()

    self.events_sp.clear()
    self.e2e_alerts_helper.update(sm, self.events_sp)

  def publish_longitudinal_plan_sp(self, sm: messaging.SubMaster, pm: messaging.PubMaster) -> None:
    plan_sp_send = messaging.new_message('longitudinalPlanSP')

    plan_sp_send.valid = sm.all_checks(service_list=['carState', 'controlsState'])

    longitudinalPlanSP = plan_sp_send.longitudinalPlanSP
    longitudinalPlanSP.longitudinalPlanSource = self.source
    longitudinalPlanSP.vTarget = float(self.output_v_target)
    longitudinalPlanSP.aTarget = float(self.output_a_target)
    longitudinalPlanSP.events = self.events_sp.to_msg()

    # Smart Cruise Control
    smartCruiseControl = longitudinalPlanSP.smartCruiseControl
    # Vision Control
    sccVision = smartCruiseControl.vision
    sccVision.state = self.scc.vision.state
    sccVision.vTarget = float(self.scc.vision.output_v_target)
    sccVision.aTarget = float(self.scc.vision.output_a_target)
    sccVision.currentLateralAccel = float(self.scc.vision.current_lat_acc)
    sccVision.maxPredictedLateralAccel = float(self.scc.vision.max_pred_lat_acc)
    sccVision.enabled = self.scc.vision.is_enabled
    sccVision.active = self.scc.vision.is_active
    # Map Control
    sccMap = smartCruiseControl.map
    sccMap.state = self.scc.map.state
    sccMap.vTarget = float(self.scc.map.output_v_target)
    sccMap.aTarget = float(self.scc.map.output_a_target)
    sccMap.enabled = self.scc.map.is_enabled
    sccMap.active = self.scc.map.is_active
    # Merge Control
    merge = self.scc.merge
    sccMerge = smartCruiseControl.merge
    sccMerge.state = merge.state
    sccMerge.vTarget = float(merge.output_v_target)
    sccMerge.aTarget = float(merge.output_a_target)
    sccMerge.enabled = merge.is_enabled
    sccMerge.active = merge.is_active
    sccMerge.testOnly = merge.test_only
    sccMerge.detected = merge.detected
    sccMerge.fault = merge.fault
    if merge.candidate is not None:
      sccMerge.leadDistance = float(merge.candidate.dist)
      sccMerge.leadLateralOffset = float(merge.candidate.offset)
      sccMerge.leadClosingSpeed = float(merge.candidate.closing_speed)
      sccMerge.leadSpeed = float(merge.candidate.v_lead)
      sccMerge.trigger = int(merge.candidate.trigger)
    sccMerge.rightLaneEnding = bool(merge.lane_ending[1.])
    sccMerge.leftLaneEnding = bool(merge.lane_ending[-1.])
    sccMerge.leadsProb = [float(v) for v in merge.debug_prob]
    sccMerge.leadsDistance = [float(v) for v in merge.debug_dist]
    sccMerge.leadsLateralOffset = [float(v) for v in merge.debug_offset]
    sccMerge.leadsSpeed = [float(v) for v in merge.debug_speed]
    sccMerge.sideVehicles = int(merge.side_objects)
    sccMerge.ready = bool(merge.ready)
    sccMerge.brakeWarning = bool(merge.brake_warning)
    exit_watch = self.scc.exit_watch
    sccMerge.exitSplit = bool(exit_watch.split)
    sccMerge.exitFollowing = bool(exit_watch.following)
    sccMerge.exitSide = int(exit_watch.side)
    sccMerge.exitDrift = float(exit_watch.drift)
    sccMerge.exitLeadDistance = float(exit_watch.lead_dist)
    sccMerge.exitLaneWidening = float(exit_watch.lane_widening)

    # Speed Limit
    speedLimit = longitudinalPlanSP.speedLimit
    resolver = speedLimit.resolver
    resolver.speedLimit = float(self.resolver.speed_limit)
    resolver.speedLimitLast = float(self.resolver.speed_limit_last)
    resolver.speedLimitFinal = float(self.resolver.speed_limit_final)
    resolver.speedLimitFinalLast = float(self.resolver.speed_limit_final_last)
    resolver.speedLimitValid = self.resolver.speed_limit_valid
    resolver.speedLimitLastValid = self.resolver.speed_limit_last_valid
    resolver.speedLimitOffset = float(self.resolver.speed_limit_offset)
    resolver.distToSpeedLimit = float(self.resolver.distance)
    resolver.source = self.resolver.source
    assist = speedLimit.assist
    assist.state = self.sla.state
    assist.enabled = self.sla.is_enabled
    assist.active = self.sla.is_active
    assist.vTarget = float(self.sla.output_v_target)
    assist.aTarget = float(self.sla.output_a_target)

    # E2E Alerts
    e2eAlerts = longitudinalPlanSP.e2eAlerts
    e2eAlerts.greenLightAlert = self.e2e_alerts_helper.green_light_alert
    e2eAlerts.leadDepartAlert = self.e2e_alerts_helper.lead_depart_alert

    pm.send('longitudinalPlanSP', plan_sp_send)
