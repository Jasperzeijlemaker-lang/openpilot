"""Merge Assist acting on turn signals seen by Vehicle Watch (camera)."""

import numpy as np

from openpilot.common.constants import CV
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.car.cruise import V_CRUISE_UNSET
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control import merge_controller as mc
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.merge_controller import SmartCruiseControlMerge, MergeState, TRIGGER_BLINKER, \
  TRIGGER_SIDE_CONVERGING
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.tests.test_merge_controller import make_vehicles, make_model, make_car_state

V_EGO = 31.          # ~70 mph
LEFT, RIGHT = -1, 1


class TestMergeBlinker:
  def setup_method(self):
    self.params = Params()
    self.params.put_bool("SmartCruiseControlMerge", True, block=True)
    self.params.put_bool("SmartCruiseControlMergeTestOnly", False, block=True)
    self.params.put("SmartCruiseControlMergeMaxDrop", 30, block=True)
    self.params.put_bool("SmartCruiseControlMergeBothSides", True, block=True)
    self.params.put_bool("BlinkerWatch", True, block=True)
    self.now = 100.
    self.scc = SmartCruiseControlMerge()
    self.lowest = V_CRUISE_UNSET
    self.triggers: set[int] = set()

  def drive(self, seconds, dist=40., right=3.6, v_obj=V_EGO - 6., signal=0, note_from=0., note_until=1e9, note_slot=5,
            raw_signal=None, lat_speed=0., v_ego=V_EGO, v_cruise=None):
    """One vehicle (id 5) beside us. `signal` is what Vehicle Watch reports on vehicle `note_slot` between note_from and
    note_until. raw_signal: put this odd value in the signal field instead."""
    cs = make_car_state(False, v_ego)
    for i in range(int(seconds / DT_MDL)):
      t = i * DT_MDL
      self.now += DT_MDL
      signals = {note_slot: signal} if signal and note_from <= t < note_until else {}
      msg = make_vehicles([(5, dist, right, v_obj, v_ego)], signals)
      if raw_signal is not None:
        msg.vehicles[0].signal = raw_signal[0]
        msg.vehicles[0].signalProb = raw_signal[1]
      sm = {'modelV2': make_model([]), 'carState': cs, 'cameraVehiclesSP': msg}
      self.scc.update(sm, True, False, v_ego, 0., v_ego if v_cruise is None else v_cruise)
      out = self.scc.output_v_target
      assert out == V_CRUISE_UNSET or (np.isfinite(out) and mc.MIN_V_TARGET <= out <= max(v_ego, v_cruise or 0.) + 1e-6)
      if self.scc.state == MergeState.slowing and self.scc.candidate is not None:
        self.triggers.add(self.scc.candidate.trigger)
        self.lowest = min(self.lowest, out)
      dist = max(5., dist + (v_obj - v_ego) * DT_MDL)
      right = right - lat_speed * DT_MDL if right > 0 else right + lat_speed * DT_MDL
    return dist

  def test_signal_toward_us_from_the_right_slows_to_its_speed_plus_5mph(self):
    self.drive(3., right=3.6, signal=LEFT)
    assert self.triggers == {TRIGGER_BLINKER}
    np.testing.assert_allclose(self.lowest, V_EGO - 6. + 5. * CV.MPH_TO_MS, atol=0.05)

  def test_signal_toward_us_from_the_left(self):
    self.drive(3., right=-3.6, signal=RIGHT)
    assert self.triggers == {TRIGGER_BLINKER}

  def test_left_side_is_ignored_when_only_the_right_is_watched(self):
    self.params.put_bool("SmartCruiseControlMergeBothSides", False, block=True)
    self.scc = SmartCruiseControlMerge()
    self.drive(3., right=-3.6, signal=RIGHT)
    assert not self.triggers

  def test_no_signal_no_slowdown(self):
    self.drive(3., signal=0)
    assert not self.triggers and self.scc.state == MergeState.enabled

  def test_signal_away_from_us_does_nothing(self):
    self.drive(3., right=3.6, signal=RIGHT)
    assert not self.triggers

  def test_switched_off_means_signals_are_ignored(self):
    self.params.put_bool("BlinkerWatch", False, block=True)
    self.scc = SmartCruiseControlMerge()
    self.drive(3., signal=LEFT)
    assert not self.triggers

  def test_test_only_mode_changes_no_speed(self):
    self.params.put_bool("SmartCruiseControlMergeTestOnly", True, block=True)
    self.scc = SmartCruiseControlMerge()
    cs = make_car_state(False, V_EGO)
    for _ in range(60):
      self.now += DT_MDL
      self.scc.update({'modelV2': make_model([]), 'carState': cs,
                       'cameraVehiclesSP': make_vehicles([(5, 40., 3.6, V_EGO - 6., V_EGO)], {5: LEFT})}, True, False, V_EGO, 0., V_EGO)
      assert self.scc.output_v_target == V_CRUISE_UNSET
    assert self.scc.state == MergeState.slowing and self.scc.candidate.trigger == TRIGGER_BLINKER

  def test_vehicle_as_fast_as_us_or_faster_is_left_alone(self):
    self.drive(3., v_obj=V_EGO + 1., signal=LEFT)
    assert not self.triggers

  def test_vehicle_two_lanes_over_or_far_ahead_is_left_alone(self):
    self.drive(3., right=7.2, signal=LEFT)
    assert not self.triggers
    self.setup_method()
    self.drive(1.5, dist=75., v_obj=V_EGO - 1., signal=LEFT)
    assert not self.triggers

  def test_signal_on_another_vehicle_is_ignored(self):
    self.drive(3., signal=LEFT, note_slot=6)
    assert not self.triggers

  def test_signal_that_stops_is_forgotten(self):
    self.drive(2.6, signal=LEFT, note_until=1.)
    assert TRIGGER_BLINKER in self.triggers
    assert not self.scc.blinkers                      # 1.6 s after the last signal
    self.drive(1.5, signal=0, dist=34., v_obj=V_EGO - 1.)
    self.drive(8., signal=0, dist=34., v_obj=V_EGO - 1.)
    assert self.scc.state == MergeState.enabled and self.scc.output_v_target == V_CRUISE_UNSET

  def test_odd_signal_values_never_cause_a_fault_or_a_slowdown(self):
    for junk in ((0, 0.9), (2, 0.9), (-7, 0.9), (127, float('nan')), (0, float('inf'))):
      self.setup_method()
      self.drive(1., raw_signal=junk)
      assert not self.triggers and not self.scc.fault, junk

  def test_slow_vehicle_signalling_away_is_not_hung_back_for(self):
    # we do 70, a car in the right lane does 40, signalling right (leaving): no reason to slow, with or without the signal
    v_slow = 40 * CV.MPH_TO_MS
    self.drive(1.5, dist=90., right=3.6, v_obj=v_slow, signal=RIGHT)
    assert not self.triggers and self.scc.output_v_target == V_CRUISE_UNSET

  def test_a_real_move_over_still_wins_over_an_away_signal(self):
    # the signal says "away" but the vehicle is visibly coming into our lane: the movement is believed
    self.drive(3., dist=45., right=3.6, v_obj=V_EGO - 4.5, signal=RIGHT, lat_speed=0.7)
    assert TRIGGER_SIDE_CONVERGING in self.triggers

  def test_signal_then_move_over_hands_on_to_the_normal_merge_rule(self):
    self.drive(1.5, dist=45., right=3.6, v_obj=V_EGO - 5., signal=LEFT)
    first = self.lowest
    assert self.triggers == {TRIGGER_BLINKER}
    self.drive(2.5, dist=36., right=3.6, v_obj=V_EGO - 5., signal=LEFT, lat_speed=0.8)
    assert TRIGGER_SIDE_CONVERGING in self.triggers and self.lowest < first      # now it makes real room
