"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Smart Cruise Control - Merge (SCC-Merge)

Watches the driving model's lead outputs for a vehicle that sits in the lane next to ours
and is about to come into our path (an on-ramp merge or a cut-in). Four things can trigger it:
measured sideways motion, the model predicting lane entry, a slower vehicle hugging our lane line,
or a slower vehicle in a lane that ends ahead. By default only the
right side is watched; the "both sides" setting adds the left. While that is true,
it lowers the cruise target so the merging vehicle has room to slot in ahead of us.

It only ever lowers the target. Like the other Smart Cruise Control controllers, the result is
picked up either by openpilot longitudinal control, or by ICBM, which presses the car's own
cruise buttons (the only option on cars such as the Hyundai Ioniq 6, where the car's own stock
cruise stays in charge of gas and brake).

All thresholds below are first estimates. Use "test only" mode and the logged
longitudinalPlanSP.smartCruiseControl.merge fields to tune them before trusting them.

Failsafes, in the order they apply:
  1. Any exception inside this controller is caught. The controller then switches itself off
     until the next restart (fault latch) and the rest of the planner keeps running.
  2. Every input is checked for NaN/inf and for a plausible range before it is used.
  3. A repeated or late model frame is never treated as new information.
  4. The output is either "no request" or a finite speed that is at or below the set speed,
     at most the configured drop below the speed we had when the event began, and never
     below an absolute floor.
  5. One event lasts at most _MAX_EVENT_TIME. An event that had to be cut off this way locks
     the feature out for _TIMEOUT_LOCKOUT_TIME.
  6. After any event the road must be clear of candidates for _REARM_TIME before a new one may start.
  7. Gas pedal, cruise off, our own turn signal, low speed, or the toggle going off all cancel at once.
"""
import math
from collections import deque

import numpy as np

import openpilot.cereal.messaging as messaging
from openpilot.cereal import custom
from openpilot.common.constants import CV
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.car.cruise import V_CRUISE_UNSET
from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.merge_net import HIST_FRAMES, MergeNet, window_features

MergeState = custom.LongitudinalPlanSP.SmartCruiseControl.MergeState

ACTIVE_STATES = (MergeState.slowing, MergeState.holding)
ENABLED_STATES = (MergeState.enabled, MergeState.overriding, *ACTIVE_STATES)

# +1: watch the right side (on-ramps in right-hand traffic). -1: watch the left side.
# Lateral values follow the model frame: positive y is to the right.
# The "both sides" setting watches the other side as well.
MERGE_SIDE = 1.

MIN_V_HIGHWAY = 20.  # m/s (~45 mph). Below this we are not on a highway; do nothing.
MAX_V_CRUISE = 50.  # m/s (~112 mph). A set speed above this means "cruise speed not set"; do nothing.
MIN_V_TARGET = 15.6  # m/s (~35 mph). Never ask for less than this, whatever the settings say.

# --- Which model leads count as "a vehicle merging into our lane" ---
_LEAD_PROB_TH = 0.3  # model confidence that this vehicle is or will become our lead
_IN_PATH_OFFSET = 1.2  # m. Closer to our path center than this: already in our lane, normal cruise handles it
_MAX_OFFSET = 4.6  # m. Farther than this: more than one lane away, ignore
_MIN_DIST = 2.  # m
_MAX_TIME_GAP = 5.  # s. Ignore vehicles farther ahead than this many seconds of travel
_MIN_MAX_DIST = 30.  # m. Floor for the distance limit above
_MAX_FASTER = 2.  # m/s. A vehicle pulling away from us faster than this needs no room

_CLOSING_SPEED_TH = 0.2  # m/s. Measured sideways speed toward our path that counts as merging
_MAX_CLOSING_SPEED = 3.  # m/s. No real vehicle changes lanes faster than this; treat as a glitch
_PRED_HORIZON_IDX = 1  # index into lead trajectory: the model's prediction 2 s ahead
_PRED_ENTRY_MIN_MOVE = 0.4  # m. Predicted sideways move needed for the "model predicts lane entry" trigger

# Trigger 3: a clearly slower vehicle that is already close to our lane line. No sideways motion needed.
_ENCROACH_OFFSET = 2.7  # m from our path center. A vehicle centered in the next lane sits at about 3.6 m
_ENCROACH_SLOWER = 3.  # m/s. It must be at least this much slower than us

# Trigger 4: the lane next to us ends ahead (on-ramp, lane drop). Whoever is in it has to come over.
_LANE_END_SLOWER = 1.  # m/s. The vehicle in the ending lane must be at least this much slower than us
_LANE_END_NEAR_X = 8.  # m ahead. Where we measure the next lane's width "here"
_LANE_END_FAR_T = 4.  # s of travel ahead. Where we measure it "ahead"
_LANE_END_FAR_X_LIMITS = (50., 110.)  # m
_LANE_END_NEAR_WIDTH = (2.5, 6.)  # m. Here, there must be about one lane between our lane line and the road edge
_LANE_END_FAR_WIDTH = 1.6  # m. Ahead, less than this is left of it
_LANE_END_MIN_SHRINK = 1.5  # m
_LANE_END_LINE_PROB = 0.3  # model confidence in our own lane line on that side
_LANE_END_EDGE_STD = 1.  # m. Model uncertainty of the road edge on that side must be below this
_LANE_END_TIME = 0.5  # s. The lane must look like it ends for this long

TRIGGER_NONE, TRIGGER_MEASURED, TRIGGER_PREDICTED, TRIGGER_ENCROACHING, TRIGGER_LANE_ENDING = range(5)
TRIGGER_SIDE_CONVERGING, TRIGGER_SIDE_SLOW, TRIGGER_SIDE_FOLLOW, TRIGGER_SIDE_EARLY = 5, 6, 7, 8
TRIGGER_BLINKER = 9
TRIGGER_NET = 10  # the merge-intent network is sure this vehicle is coming over

# Pass or wait. A vehicle that wants into our lane is only worth slowing for if we cannot simply be past it first.
_PASS_CLEAR_GAP = 10.  # m. Measured distance is our nose to its tail. Add both car lengths to be clear in front
_PASS_MARGIN = 1.  # s. We must be clear at least this long before it would arrive
_PASS_MAX_TIME = 5.  # s. Never plan on a pass that takes longer than this
_PASS_MIN_CLOSING = 1.5  # m/s. We must really be faster
_PASS_MOVING_IN_MAX_TIME = 2.  # s. A vehicle already moving over is only passed if we are almost past it
_BLINKER_MOVE_TIME = 3.  # s. A driver who signals usually starts across about this long after
_BLINKER_WAIT_TIME = 5.  # s. ...but a slower one whose lane goes on (no lane end seen) waits for a gap: we keep going if we are past by then
# Waiting must also be possible. This cruise can only lift off, not brake: if getting in behind the vehicle would take
# more slowing than that, hanging back is not an option. Then we keep our speed and go by. This is only used while it
# is still more than a lane away (an on-ramp car). Once it is in the next lane we slow as much as the cruise can.
_WAIT_GAP = 8.  # m we would want to be behind it
_WAIT_MAX_DECEL = 1.5  # m/s2. More than the cruise can do
_WAIT_WIDE_OFFSET = 5.  # m. Only for a vehicle still more than a lane away. One in the next lane always gets the slowdown
# Alongside. A vehicle whose tail is only this far ahead of our nose, while we are not falling back, is beside us:
# it cannot come in ahead of us, and slowing only keeps us next to it for longer.
# (2026-11-26 afternoon, 08:12: a car came off a ramp into the NEXT lane 7 to 11 m ahead of our nose, 6 mph slower.
# We were asked down to 48 mph and lost 4 mph for 8 s.)
_ALONGSIDE_DIST = 12.  # m
_ALONGSIDE_MIN_CLOSING = -0.5  # m/s. We are as fast as it, or faster
# Fits ahead: it comes in far enough in front that matching its speed is all that is needed. No extra room is made.
_FIT_GAP_NOW = 10.  # m between us and it now
_FIT_GAP_ON_ARRIVAL = 7.  # m (_MERGE_ROOM, about 1.5 car lengths) still left when it reaches our lane (we may be catching it meanwhile)
# ...and if we are hardly catching it, nothing is done at all: the car's own cruise follows it once it is in front.
# (2026-11-26 08:11: a car came in 41 m ahead at our speed and we dropped 4 mph for it.)
_FIT_IGNORE_CLOSING = 2.  # m/s
# Catching it a bit faster than that is fine too while the room on arrival still has space for the stock cruise to match
# its speed gently afterwards. Real drivers do the same: on US-101 and I-80 (NGSIM), when a car moved in 10-35 m ahead
# that we were catching at 1.5-3 m/s, only about a third of drivers eased off before it crossed.
_FIT_GENTLE_DECEL = 1.  # m/s2 the stock cruise may use once it is in front
_FIT_MAX_CLOSING = 4.  # m/s (~9 mph). Catching it faster than this, we always start slowing before it arrives
_FIT_MAX_ARRIVAL_TIME = 4.  # s. Do not look further ahead than this when working out the gap on arrival

# Turn signals seen by Vehicle Watch (camera). A signal is a hint, not a move: it gives a head start, nothing more.
_BLINKER_MAX_AGE = 1.2  # s. A signal stays counted this long after Vehicle Watch last reported it
_BLINKER_MATCH_DIST = 6.  # m. Where the signal was seen and where that vehicle is now must agree
_BLINKER_MAX_DIST = 60.  # m
_BLINKER_DELTA = 5. * CV.MPH_TO_MS  # signalling toward our lane: come down to its speed plus this, before it moves

# --- Vehicles beside us, from the road camera (Vehicle Watch, see sunnypilot/selfdrive/vehicle_watch). No radar. ---
# Unlike the driving model's leads, Vehicle Watch reports vehicles in the lanes beside us. Two things are acted on:
#   converging: a vehicle beside us is moving sideways toward our path           -> make room, match its speed
#   slow:       vehicles beside us are much slower than us (a queue, an on-ramp) -> defensive: limit how fast we pass them
_SIDE_MIN_OBJ_SPEED = 4.  # m/s. Slower than this over the ground: a sign, a barrier, a parked car. Ignore
# ...and slower than this share of our own speed: a wall or barrier mistaken for a slow vehicle
# (2026-11-26 16:02: a row of those beside the lane pulled the set speed down). Real slow traffic is well above it.
_SIDE_MIN_OBJ_SPEED_SHARE = 0.4
# Camera-only candidates. 2026-11-26 09:28 and 16:10: the camera reported a "vehicle" 4 m ahead doing 2 mph while we
# did 68. That set off a slowdown and the brake warning.
_CAMERA_MIN_DIST = 8.  # m
_CAMERA_MIN_SPEED_SHARE = 0.2
_SIDE_SEEN_TIME = 30.  # s. Vehicle Watch reported vehicles this recently: it works
_SIDE_MIN_DIST = 4.  # m
_SIDE_MAX_DIST = 160.  # m
_SIDE_IN_PATH_OFFSET = 1.3  # m. Closer to our path than this: in our lane, the stock cruise handles it
_SIDE_MAX_OFFSET = 8.5  # m. About two lanes to the side. An on-ramp usually starts that far out
_SIDE_CONVERGE_MAX_OFFSET = 4.5  # m. A sideways move only counts for a vehicle in the lane next to ours
_SIDE_CONVERGE_MAX_DIST = 40.  # m. Beyond this the camera's sideways reading is too noisy to trust a move (dashcam video replay)
_SIDE_CONVERGE_SPEED = (0.25, 3.)  # m/s toward our path, right now
_SIDE_CONVERGE_WINDOW = 1.5  # s. ...and it must have come this much closer over this long:
_SIDE_CONVERGE_MOVE = 0.9  # m. Less let a far vehicle's distance estimate settling count as a move (video replay)
_SIDE_CONVERGE_AVG = 5  # readings averaged at each end of the window, so one jittery reading cannot fake a move
_SIDE_CONVERGE_MAX_FASTER = 0.5  # m/s. A vehicle faster than us needs no room
_SIDE_CONFIRM_TIME = 0.4  # s. A vehicle must be tracked this long before it counts
_SIDE_PASS_DELTA = 20. * CV.MPH_TO_MS  # Defensive mode: never pass vehicles beside us more than this much faster
# A slow line that is leaving the highway is no reason to slow down. It shows as a line of slow vehicles whose
# sideways distance from our path grows the further ahead they are, or as one slow vehicle moving steadily away.
_EXIT_PEEL_MIN_SLOWER = 3.  # m/s slower than us to count as part of a slow line
_EXIT_PEEL_MIN_SPAN = 15.  # m between the nearest and the farthest vehicle of the line
_EXIT_PEEL_SLOPE = 0.035  # m sideways per m ahead (1.75 m over 50 m)
_EXIT_PEEL_AWAY_SPEED = 0.3  # m/s sideways away from us, for a single vehicle
_SIDE_SLOW_TTC = 0.  # s. Off: the camera's speed of far vehicles beside us is not exact enough to judge 'much slower' (video replay)
_SIDE_SLOW_MIN_DELTA = 2.  # m/s over the pass limit before defensive mode reacts at all
# Vehicle Watch also reports how fast the DIRECTION to each vehicle turns. That is measured straight from the picture,
# while distance (and so sideways position) is a camera estimate that can drift as a far vehicle comes closer.
# When it is reported, a sideways move only counts if the direction agrees (2026-12 video replay: slower cars in the
# next lane, first seen far away, looked like they were moving over while their distance estimate corrected).
_SIDE_BEARING_TOWARD = 0.4  # m/s toward our path, from the direction alone
_SIDE_TRACK_JUMP_DIST = 4.  # m between frames: the tracker gave the id to another vehicle
# Early: a vehicle further out that is coming across quickly and would reach our lane within a few seconds.
# The evidence is weaker than for a vehicle right next to us, so the response is gentler.
_SIDE_EARLY_WINDOW = 1.  # s
_SIDE_EARLY_MOVE = 1.2  # m toward our path within that window. An ordinary lane change is slower than this
_SIDE_EARLY_TIME_TO_LANE = 4.  # s until it reaches our lane at its current sideways speed
_SIDE_EARLY_DELTA = 0.  # match its speed. The cruise slows so gently that a softer first step only wastes time
# Get ready: this car can only slow down by pressing the cruise 'speed down' button, and the set speed often sits
# well above the speed we are really driving (traffic). Pressing it down to our speed takes seconds and slows nothing.
# So when a vehicle beside us starts drifting our way, do that part in advance. It does not slow the car.
_READY_MOVE = 0.35  # m toward our path within the early window
_READY_MAX_DIST = 80.  # m
_READY_MAX_FASTER = 2.  # m/s
_READY_HOLD_TIME = 2.  # s
_READY_MARGIN = 2.5  # m/s above our speed. Leaves room to speed up and go by (2026-11-26 08:26: 1 m/s held us back)
_READY_MIN_SLOWER = 1.  # m/s. Only for a vehicle slower than us. One at our speed or faster needs no getting ready
# Brake warning: the cruise cannot brake. Tell the driver when the gap is closing faster than it can handle.
_BRAKE_WARN_MIN_CLOSING = 2.  # m/s
_BRAKE_WARN_HEADWAY = 0.8  # s of following distance we want to keep to the vehicle coming in
_BRAKE_WARN_DECEL = 1.0  # m/s2 needed to keep that distance. The cruise manages about half of this
_BRAKE_WARN_CROSSING_SPEED = 1.0  # m/s sideways toward us: counts even when it is still more than a lane away
_BRAKE_WARN_MAX_OFFSET = 4.  # m. It must be next to our lane or entering it
_BRAKE_WARN_HOLD_TIME = 1.5  # s
_SIDE_EARLY_MAX_DIST = 0.  # m. Off: with the camera a quick move further out was mostly a distance estimate settling (video replay)
# Follow-through: once a vehicle made us slow down, keep the lower speed until it is in our lane or clearly not coming.
_SIDE_FOLLOW_TIME = 8.  # s after the last real trigger. A vehicle that just drives next to us is let go after this
_SIDE_FOLLOW_MAX_OFFSET = 5.  # m
_SIDE_FOLLOW_MAX_FASTER = 2.  # m/s. It is pulling away; no room needed
_SIDE_FOLLOW_MAX_AWAY = 0.3  # m/s sideways away from our path: it changed its mind
_SIDE_FOLLOW_STOPPED_SPEED = 0.15  # m/s toward our path. Slower than this...
_SIDE_FOLLOW_STOPPED_TIME = 0.8  # s ...for this long, while still outside our lane: it stopped in the next lane

# --- Merge-intent network (merge_net.py): a learned judgment of whether a vehicle beside us is really coming over ---
_NET_GATE = 0.35  # below this, a sideways move or a turn signal alone does not slow us (most phantom slowdowns)
_NET_TRIGGER = 0.8  # at or above this, slow for it even before the hand-written rules see a clear move
_NET_FOLLOW_DROP = 0.05  # already slowing for it, but the network is now this sure it is not coming: let go
_DEBUG_SLOTS = 3

_CLOSING_FILTER_TAU = 0.4  # s. Low-pass on the measured sideways speed
_TRACK_JUMP_DIST = 6.  # m. Jump in distance between frames: the model switched to another vehicle
_TRACK_JUMP_OFFSET = 1.  # m. Same, sideways
_MAX_FRAME_GAP = 3  # model frames. A longer gap than this: forget what we were tracking

# --- Sanity limits on raw inputs. Anything outside is ignored. ---
_SANE_DIST = 250.  # m
_SANE_OFFSET = 30.  # m
_SANE_SPEED = 70.  # m/s
_SANE_ACCEL = 5.  # m/s^2

# --- Timing ---
_ENTER_TIME = 0.25  # s. A candidate must persist this long before we slow down
_LOST_TIME = 0.4  # s. Candidate gone for this long: stop tracking it, start the hold timer (0.5 before fork 1.3).
# Not shorter: Vehicle Watch can drop a car for a few frames, and that must not end the slowdown.
_HOLD_TIME = 0.3  # s. Keep the reduced speed this long after the vehicle is gone or has merged.
# Owner, fork 1.3: it kept slowing ~2 s after the car was gone and got honked at. Was 1 s.
_MAX_EVENT_TIME = 40.  # s. Hard cap on one slowdown, guards against a stuck false detection
# Once the vehicle we slowed for is in our lane, the car's own cruise follows it (and that cruise can brake).
# Asked for by the owner: let go right away so the gap closes, instead of holding the lower speed for 3 s.
_MERGED_SLOWER_OK = 1.  # m/s. In front of us and no more than this much slower than us: let go at once
_MERGED_HOLD_TIME = 0.  # s. In front but slower: let go at once too; the car's own cruise follows it (owner, 2026-12-10)
_COOLDOWN_TIME = 3.  # s. Quiet time after an event before a new one may start
_REARM_TIME = 1.  # s. After an event, no candidate may be seen for this long before a new event
_TIMEOUT_LOCKOUT_TIME = 30.  # s. Quiet time after an event that hit _MAX_EVENT_TIME
_BLINKER_SUPPRESS_TIME = 3.  # s. Ignore everything this long after our own turn signal (we are changing lanes)
_FAULT_ALERT_TIME = 5.  # s. How long the fault alert is requested

# --- How much to slow ---
_SPEED_MARGIN = 0.5  # m/s. Aim this far below the merging vehicle's speed
# Like a human driver letting someone in: make about a car and a half of room (our nose to its tail), no more.
# Once it is in, the car's own cruise sets the following distance. (Asked for by the owner, 2026-12-10.)
_MERGE_ROOM = 7.  # m, about 1.5 car lengths
_GAP_EXTRA_V = [2., 0.]  # m/s. Extra slowdown while there is less room than that
_GAP_EXTRA_BP = [2., _MERGE_ROOM]  # m
_DEFAULT_MAX_DROP_MPH = 30
_MAX_DROP_LIMITS_MPH = (5, 40)


def _FRAMES(t: float) -> int:
  return int(round(t / DT_MDL))


def _finite(*values: float) -> bool:
  return all(math.isfinite(v) for v in values)


class MergeCandidate:
  def __init__(self, dist: float, offset: float, closing_speed: float, v_lead: float, trigger: int = TRIGGER_NONE, slot: int = -1,
               fits_ahead: bool = False):
    self.slot = slot  # Vehicle Watch id of the vehicle, -1 for driving-model candidates
    self.fits_ahead = fits_ahead  # it arrives with room to spare in front of us
    self.dist = dist
    self.offset = offset
    self.closing_speed = closing_speed
    self.v_lead = v_lead
    self.trigger = trigger

  def wanted_speed(self, v_ego: float) -> float:
    if self.trigger == TRIGGER_SIDE_SLOW:
      # Defensive: keep passing, but not much faster than the vehicles beside us.
      return self.v_lead + _SIDE_PASS_DELTA
    if self.trigger == TRIGGER_BLINKER:
      # It has only signalled. Take most of the speed difference out; a real move over is handled by the other triggers.
      return self.v_lead + _BLINKER_DELTA
    if self.trigger == TRIGGER_LANE_ENDING and self.slot >= 0:
      # Vehicle beside us whose lane is ending: come down to its speed so it can come in ahead of us.
      return self.v_lead
    if self.trigger == TRIGGER_SIDE_EARLY:
      # Proactive: take most of the speed difference out before it arrives.
      return self.v_lead + _SIDE_EARLY_DELTA
    if self.fits_ahead:
      return self.v_lead  # there is room already: just do not run up on it
    # Make room: a little under its speed, lower still while it is closer than about 1.5 car lengths.
    return self.v_lead - _SPEED_MARGIN - float(np.interp(self.dist, _GAP_EXTRA_BP, _GAP_EXTRA_V))


class LeadTrack:
  """Follows one model lead slot and measures how fast it moves sideways toward our path."""

  def __init__(self):
    self.reset()

  def reset(self) -> None:
    self.valid = False
    self.dist = 0.
    self.offset = 0.
    self.closing_speed = 0.

  def update(self, dist: float, offset: float, dt: float) -> None:
    # The model may switch this slot to a different vehicle. Do not treat that as motion.
    if not self.valid or dt <= 0. or abs(dist - self.dist) > _TRACK_JUMP_DIST or abs(offset - self.offset) > _TRACK_JUMP_OFFSET:
      self.valid = True
      self.closing_speed = 0.
    else:
      # Positive when the vehicle moves toward our path center.
      raw = (abs(self.offset) - abs(offset)) / dt
      if abs(raw) > _MAX_CLOSING_SPEED * 4.:
        # One-frame spike. Start over instead of letting it leak into the filter.
        self.closing_speed = 0.
      else:
        alpha = dt / (_CLOSING_FILTER_TAU + dt)
        self.closing_speed += alpha * (raw - self.closing_speed)

    self.dist = dist
    self.offset = offset


class SideTrack:
  """One Vehicle Watch id: how long we have seen it and how fast it moves sideways toward our path."""

  def __init__(self):
    self.frames = 0
    self.dist = 0.
    self.offset = 0.
    self.closing_speed = 0.
    self.updated = False
    self.history: deque[float] = deque(maxlen=_FRAMES(_SIDE_CONVERGE_WINDOW) + 1)  # |offset|, one per model frame
    self.still_frames = 0  # frames in a row it has not been coming toward our path
    self.net_rows: deque = deque(maxlen=HIST_FRAMES)  # what the merge-intent network looks at, one row per model frame

  def update(self, dist: float, offset: float, dt: float) -> None:
    same = self.frames > 0 and dt > 0. and abs(dist - self.dist) < _SIDE_TRACK_JUMP_DIST and abs(offset - self.offset) < _TRACK_JUMP_OFFSET
    if not same:
      self.frames = 1
      self.closing_speed = 0.
      self.still_frames = 0
      self.history.clear()
      self.net_rows.clear()
    else:
      self.frames += 1
      raw = (abs(self.offset) - abs(offset)) / dt
      alpha = dt / (_CLOSING_FILTER_TAU + dt)
      self.closing_speed += alpha * (raw - self.closing_speed)
    self.dist = dist
    self.offset = offset
    self.history.append(abs(offset))
    self.still_frames = self.still_frames + 1 if self.closing_speed < _SIDE_FOLLOW_STOPPED_SPEED else 0
    self.updated = True

  @property
  def moved_closer(self) -> float:
    """How much closer to our path it is now than a full window ago. 0 until we have watched it that long."""
    if len(self.history) < self.history.maxlen:
      return 0.
    values = list(self.history)
    n = _SIDE_CONVERGE_AVG
    return sum(values[:n]) / n - sum(values[-n:]) / n

  @property
  def moved_closer_early(self) -> float:
    """The same over the shorter early window. 0 until we have watched it that long."""
    count = _FRAMES(_SIDE_EARLY_WINDOW) + 1
    if len(self.history) < count:
      return 0.
    values = list(self.history)[-count:]
    n = min(_SIDE_CONVERGE_AVG, 3)
    return sum(values[:n]) / n - sum(values[-n:]) / n


class SmartCruiseControlMerge:
  v_target: float = V_CRUISE_UNSET
  a_target: float = 0.
  v_ego: float = 0.
  a_ego: float = 0.
  output_v_target: float = V_CRUISE_UNSET
  output_a_target: float = 0.

  def __init__(self):
    self.params = Params()
    self.frame = -1
    self.long_enabled = False
    self.long_override = False
    self.is_enabled = False
    self.is_active = False
    self.v_cruise_setpoint = 0.
    self.v_ref = 0.

    self.enabled = False
    self.test_only = True
    self.both_sides = False
    self.use_blinkers = False
    self.blinkers: dict[int, tuple[int, float]] = {}  # vehicle id -> (signal side: -1 left, +1 right; distance)
    self.side_seen_frames = 0
    self.event_slot = -1  # Vehicle Watch id of the vehicle the running slowdown is for
    self.merged_in = False
    self.merged_v = 0.
    self.passes = 0  # times we chose to keep our speed and pass (for the log and for replays)
    self.last_pass: tuple | None = None
    self.blinker_seen: dict[int, tuple[int, float, int]] = {}  # vehicle id -> (signal side, distance, frame seen)
    self.max_drop = _DEFAULT_MAX_DROP_MPH * CV.MPH_TO_MS

    self.state = MergeState.disabled
    self.tracks: list[LeadTrack] = []
    self.candidate: MergeCandidate | None = None
    self.detected = False
    self.fault = False
    self.fault_frames = 0

    # Kept only for the log, so a drive can be studied afterwards. Never used for control.
    self.debug_prob = [0.] * _DEBUG_SLOTS
    self.debug_dist = [0.] * _DEBUG_SLOTS
    self.debug_offset = [0.] * _DEBUG_SLOTS
    self.debug_speed = [0.] * _DEBUG_SLOTS
    self.lane_ending = {1.: False, -1.: False}  # +1 right, -1 left
    self.side_tracks: dict[int, SideTrack] = {}
    self.side_objects = 0
    self.follow_slot = -1
    self.follow_side = 1.
    self.net = MergeNet.load()
    self.use_net = False
    self.net_probs: dict[int, float] = {}  # Vehicle Watch id -> merge-intent probability, this frame
    self.follow_frames = 0
    self.ready_frames = 0
    self.ready = False  # the set speed is being brought down to our own speed, nothing more
    self.brake_warning_frames = 0
    self.brake_warning = False
    self.event_v_lead = 0.
    self.event_make_room = False
    self.lane_ending_frames = {1.: 0, -1.: 0}

    self.last_model_frame_id: int | None = None
    self.candidate_frames = 0
    self.lost_frames = 0
    self.clear_frames = 0
    self.armed = True
    self.hold_frames = 0
    self.event_frames = 0
    self.cooldown_frames = 0
    self.blinker_frames = 0

    try:
      self._read_params()
    except Exception:
      self._set_fault()

  # ----- settings -----

  def _read_params(self) -> None:
    self.enabled = bool(self.params.get("SmartCruiseControlMerge", return_default=True))
    self.test_only = self.params.get_bool("SmartCruiseControlMergeTestOnly")
    self.both_sides = self.params.get_bool("SmartCruiseControlMergeBothSides")
    self.use_net = self.net is not None and self.params.get_bool("SmartCruiseControlMergeNet")
    self.use_blinkers = self.params.get_bool("BlinkerWatch")
    try:
      max_drop_mph = float(self.params.get("SmartCruiseControlMergeMaxDrop", return_default=True))
    except (TypeError, ValueError):
      max_drop_mph = float(_DEFAULT_MAX_DROP_MPH)
    if not math.isfinite(max_drop_mph):
      max_drop_mph = float(_DEFAULT_MAX_DROP_MPH)
    self.max_drop = float(np.clip(max_drop_mph, *_MAX_DROP_LIMITS_MPH)) * CV.MPH_TO_MS

  def _update_params(self) -> None:
    if self.frame % int(PARAMS_UPDATE_PERIOD / DT_MDL) == 0:
      self._read_params()

  # ----- detection -----

  def _time_to_pass(self, dist: float, closing: float) -> float:
    """Seconds until we are clear in front of a vehicle `dist` ahead that we are catching at `closing` m/s."""
    if closing < _PASS_MIN_CLOSING:
      return float('inf')
    return (dist + _PASS_CLEAR_GAP) / closing

  def _lane_end_time(self, dist: float, v_obj: float, side: float) -> float:
    """Seconds until a vehicle in the next lane runs out of lane. inf when the camera sees no lane end on that side.
    The camera reports a lane end when the lane is gone about _LANE_END_FAR_T seconds of our travel ahead."""
    if not self.lane_ending[side]:
      return float('inf')
    far_x = min(max(self.v_ego * _LANE_END_FAR_T, _LANE_END_FAR_X_LIMITS[0]), _LANE_END_FAR_X_LIMITS[1])
    return max(far_x - dist, 0.) / max(v_obj, 1.)

  def _read_blinkers(self, points) -> None:
    """Which vehicles Vehicle Watch currently sees signalling. Any problem here means 'none', never a fault."""
    if not self.use_blinkers:
      self.blinkers, self.blinker_seen = {}, {}
      return
    try:
      for point in points:
        side = int(point.signal)
        if side in (-1, 1) and _finite(float(point.dRel)):
          self.blinker_seen[int(point.id)] = (side, float(point.dRel), self.frame)
      max_age = _FRAMES(_BLINKER_MAX_AGE)
      self.blinker_seen = {vid: seen for vid, seen in self.blinker_seen.items() if self.frame - seen[2] <= max_age}
      self.blinkers = {vid: (side, dist) for vid, (side, dist, _) in self.blinker_seen.items()}
    except Exception:
      self.blinkers, self.blinker_seen = {}, {}

  def _reset_tracking(self) -> None:
    for track in self.tracks:
      track.reset()
    self.candidate = None
    self.candidate_frames = 0
    self.side_tracks = {}
    self.side_objects = 0
    self.follow_slot = -1
    self.follow_frames = 0
    self.ready_frames = 0
    self.blinkers = {}
    self.blinker_seen = {}
    self.brake_warning_frames = 0
    for side in self.lane_ending:
      self.lane_ending[side] = False
      self.lane_ending_frames[side] = 0

  def _update_lane_ending(self, md) -> None:
    """Does the lane next to ours run out ahead? Compare its width here with its width further on."""
    far_x = min(max(self.v_ego * _LANE_END_FAR_T, _LANE_END_FAR_X_LIMITS[0]), _LANE_END_FAR_X_LIMITS[1])
    for side, line_idx, edge_idx in ((1., 2, 1), (-1., 1, 0)):
      ending = False
      if (len(md.laneLines) > line_idx and len(md.roadEdges) > edge_idx and len(md.laneLineProbs) > line_idx and
          len(md.roadEdgeStds) > edge_idx):
        line, edge = md.laneLines[line_idx], md.roadEdges[edge_idx]
        lx, ly = np.asarray(line.x, dtype=float), np.asarray(line.y, dtype=float)
        ex, ey = np.asarray(edge.x, dtype=float), np.asarray(edge.y, dtype=float)
        line_prob, edge_std = float(md.laneLineProbs[line_idx]), float(md.roadEdgeStds[edge_idx])
        usable = (len(lx) > 1 and len(lx) == len(ly) and len(ex) > 1 and len(ex) == len(ey) and
                  bool(np.all(np.isfinite(lx))) and bool(np.all(np.isfinite(ly))) and bool(np.all(np.isfinite(ex))) and
                  bool(np.all(np.isfinite(ey))) and bool(np.all(np.diff(lx) > 0.)) and bool(np.all(np.diff(ex) > 0.)) and
                  lx[-1] >= far_x and ex[-1] >= far_x and _finite(line_prob, edge_std) and
                  line_prob >= _LANE_END_LINE_PROB and 0. <= edge_std < _LANE_END_EDGE_STD)
        if usable:
          near = side * float(np.interp(_LANE_END_NEAR_X, ex, ey) - np.interp(_LANE_END_NEAR_X, lx, ly))
          far = side * float(np.interp(far_x, ex, ey) - np.interp(far_x, lx, ly))
          ending = (_LANE_END_NEAR_WIDTH[0] < near < _LANE_END_NEAR_WIDTH[1] and far < _LANE_END_FAR_WIDTH and
                    near - far > _LANE_END_MIN_SHRINK)
      self.lane_ending_frames[side] = self.lane_ending_frames[side] + 1 if ending else 0
      self.lane_ending[side] = self.lane_ending_frames[side] >= _FRAMES(_LANE_END_TIME)

  def _model_dt(self, md) -> float:
    """Time since the last model frame we used. 0 means this frame is not new: use nothing from it."""
    frame_id = int(md.frameId)
    last = self.last_model_frame_id
    self.last_model_frame_id = frame_id
    if last is None:
      return 0.
    delta = frame_id - last
    if delta <= 0:
      return 0.
    if delta > _MAX_FRAME_GAP:
      self._reset_tracking()
      return 0.
    return delta * DT_MDL

  def _find_candidate(self, md, dt: float) -> MergeCandidate | None:
    leads = md.leadsV3
    path_x = np.asarray(md.position.x, dtype=float)
    path_y = np.asarray(md.position.y, dtype=float)
    has_path = (len(path_x) > 1 and len(path_x) == len(path_y) and bool(np.all(np.isfinite(path_x))) and
                bool(np.all(np.isfinite(path_y))) and bool(np.all(np.diff(path_x) > 0.)))
    if not has_path:
      self._reset_tracking()
      return None

    # The model reports lead speed on its own speed scale. Shift it onto the car's measured speed, like radard does.
    model_v_ego = float(md.velocity.x[0]) if len(md.velocity.x) > 0 else self.v_ego
    if not _finite(model_v_ego) or abs(model_v_ego - self.v_ego) > 5.:
      model_v_ego = self.v_ego

    while len(self.tracks) < len(leads):
      self.tracks.append(LeadTrack())

    max_dist = max(self.v_ego * _MAX_TIME_GAP, _MIN_MAX_DIST)
    best: MergeCandidate | None = None
    self._update_lane_ending(md)
    for i in range(_DEBUG_SLOTS):
      self.debug_prob[i] = self.debug_dist[i] = self.debug_offset[i] = self.debug_speed[i] = 0.

    for slot, (track, lead) in enumerate(zip(self.tracks, leads, strict=False)):
      if len(lead.x) <= _PRED_HORIZON_IDX or len(lead.y) <= _PRED_HORIZON_IDX or len(lead.v) < 1:
        track.reset()
        continue

      prob = float(lead.prob)
      dist = float(lead.x[0])
      lead_y = float(lead.y[0])
      pred_dist = float(lead.x[_PRED_HORIZON_IDX])
      pred_y = float(lead.y[_PRED_HORIZON_IDX])
      v_lead = self.v_ego + (float(lead.v[0]) - model_v_ego)
      sane = (_finite(prob, dist, lead_y, pred_dist, pred_y, v_lead) and 0. <= dist < _SANE_DIST and
              abs(lead_y) < _SANE_OFFSET and abs(pred_y) < _SANE_OFFSET and abs(pred_dist) < _SANE_DIST and
              -5. < v_lead < _SANE_SPEED)
      if not sane or not 0. <= prob <= 1.:
        track.reset()
        continue

      # Sideways distance from where *we* plan to be when we reach the vehicle's position.
      # Measuring against our path, not straight ahead, keeps this correct in curves.
      offset = lead_y - float(np.interp(dist, path_x, path_y))
      track.update(dist, offset, dt)
      if slot < _DEBUG_SLOTS:
        self.debug_prob[slot], self.debug_dist[slot], self.debug_offset[slot], self.debug_speed[slot] = prob, dist, offset, v_lead

      on_watched_side = self.both_sides or offset * MERGE_SIDE > 0.
      in_next_lane = _IN_PATH_OFFSET < abs(offset) < _MAX_OFFSET
      in_range = _MIN_DIST < dist < max_dist
      needs_room = v_lead < self.v_ego + _MAX_FASTER
      if not (prob >= _LEAD_PROB_TH and on_watched_side and in_next_lane and in_range and needs_room):
        continue

      # Trigger 1: we measure it moving sideways toward us, at a speed a real vehicle could have.
      measured = _CLOSING_SPEED_TH < track.closing_speed < _MAX_CLOSING_SPEED

      # Trigger 2: the model itself predicts it will be in our lane 2 s from now.
      pred_offset = pred_y - float(np.interp(pred_dist, path_x, path_y))
      predicted = abs(pred_offset) < _IN_PATH_OFFSET and (abs(offset) - abs(pred_offset)) > _PRED_ENTRY_MIN_MOVE

      # Trigger 3: clearly slower than us and already close to our lane line.
      encroaching = abs(offset) < _ENCROACH_OFFSET and v_lead < self.v_ego - _ENCROACH_SLOWER

      # Trigger 4: its lane ends ahead, so it has to come over, and it is slower than us.
      lane_ending = self.lane_ending[1. if offset > 0. else -1.] and v_lead < self.v_ego - _LANE_END_SLOWER

      trigger = (TRIGGER_MEASURED if measured else TRIGGER_PREDICTED if predicted else
                 TRIGGER_ENCROACHING if encroaching else TRIGGER_LANE_ENDING if lane_ending else TRIGGER_NONE)
      if trigger != TRIGGER_NONE and (best is None or dist < best.dist):
        best = MergeCandidate(dist, offset, track.closing_speed, v_lead, trigger)

    return best

  @staticmethod
  def _slow_line_is_leaving(candidate: MergeCandidate, line: list[tuple[float, float]]) -> bool:
    """True when the slow traffic beside us is heading off the highway (an exit), not staying next to our lane."""
    if candidate.closing_speed < -_EXIT_PEEL_AWAY_SPEED:
      return True  # this vehicle itself is moving steadily away from us
    if len(line) >= 2:
      near, far = min(line), max(line)
      span = far[0] - near[0]
      if span >= _EXIT_PEEL_MIN_SPAN and (far[1] - near[1]) / span > _EXIT_PEEL_SLOPE:
        return True  # the further ahead, the further off to the side: the line is peeling away
    return False

  def _find_side_candidate(self, sm: messaging.SubMaster, md, dt: float) -> MergeCandidate | None:
    """Vehicles beside our lane, from the road camera (Vehicle Watch). Returns the one that asks for the lowest speed."""
    try:
      points = sm['cameraVehiclesSP'].vehicles
      bearing_speeds = bool(getattr(sm['cameraVehiclesSP'], 'bearingSpeeds', False))
    except (KeyError, AttributeError):
      return None

    path_x = np.asarray(md.position.x, dtype=float)
    path_y = np.asarray(md.position.y, dtype=float)
    if not (len(path_x) > 1 and len(path_x) == len(path_y) and bool(np.all(np.isfinite(path_x))) and
            bool(np.all(np.isfinite(path_y))) and bool(np.all(np.diff(path_x) > 0.))):
      self.side_tracks = {}
      self.side_objects = 0
      return None

    for track in self.side_tracks.values():
      track.updated = False
    self.net_probs = {}
    self._read_blinkers(points)

    max_dist = min(max(self.v_ego * _MAX_TIME_GAP, _MIN_MAX_DIST), _SIDE_MAX_DIST)
    best: MergeCandidate | None = None
    best_wanted = float('inf')
    slow_candidates: list[MergeCandidate] = []
    slow_line: dict[float, list[tuple[float, float]]] = {1.: [], -1.: []}  # side -> (distance, sideways distance)
    beside = 0

    if len(points) > 0:
      self.side_seen_frames = _FRAMES(_SIDE_SEEN_TIME)
    self.merged_in = False
    for point in points:
      slot, dist, y_left, v_rel = int(point.id), float(point.dRel), float(point.yRel), float(point.vRel)
      v_obj = self.v_ego + v_rel
      if not (_finite(dist, y_left, v_rel) and _SIDE_MIN_DIST < dist < _SANE_DIST and abs(y_left) < _SANE_OFFSET and
              max(_SIDE_MIN_OBJ_SPEED, _SIDE_MIN_OBJ_SPEED_SHARE * self.v_ego) < v_obj < _SANE_SPEED):
        continue

      # Vehicle Watch measures from straight ahead of the car. Our path may curve, so measure from the path. Positive = right.
      offset = -y_left - float(np.interp(dist, path_x, path_y))
      track = self.side_tracks.setdefault(slot, SideTrack())
      track.update(dist, offset, dt)
      lat_left = float(getattr(point, 'latSpeed', 0.))
      signal, signal_prob = int(getattr(point, 'signal', 0)), float(getattr(point, 'signalProb', 0.))
      track.net_rows.append((offset, dist, v_rel, lat_left if math.isfinite(lat_left) else 0., signal,
                             signal_prob if math.isfinite(signal_prob) else 0., self.v_ego))

      if slot == self.event_slot and self.state in ACTIVE_STATES and abs(offset) <= _SIDE_IN_PATH_OFFSET:
        self.merged_in, self.merged_v = True, v_obj  # the vehicle we slowed for is in our lane now

      if not _SIDE_IN_PATH_OFFSET < abs(offset) < _SIDE_MAX_OFFSET:
        continue
      if not (self.both_sides or offset * MERGE_SIDE > 0.):
        continue
      if track.frames < _FRAMES(_SIDE_CONFIRM_TIME):
        continue
      beside += 1
      if dist > max_dist:
        continue

      closing = self.v_ego - v_obj  # how fast we catch up with it
      # sideways speed toward our path from the direction alone (positive = coming our way); unchecked if not reported
      bearing_ok = (not bearing_speeds) or (_finite(lat_left) and (1. if offset > 0. else -1.) * lat_left > _SIDE_BEARING_TOWARD)
      converging = (abs(offset) < _SIDE_CONVERGE_MAX_OFFSET and dist < _SIDE_CONVERGE_MAX_DIST and
                    v_obj < self.v_ego + _SIDE_CONVERGE_MAX_FASTER and
                    _SIDE_CONVERGE_SPEED[0] < track.closing_speed < _SIDE_CONVERGE_SPEED[1] and
                    track.moved_closer > _SIDE_CONVERGE_MOVE and bearing_ok)
      slow = closing > _SIDE_PASS_DELTA + _SIDE_SLOW_MIN_DELTA and dist / closing < _SIDE_SLOW_TTC
      early = (not converging and dist < _SIDE_EARLY_MAX_DIST and v_obj < self.v_ego + _SIDE_CONVERGE_MAX_FASTER and
               track.moved_closer_early > _SIDE_EARLY_MOVE and track.closing_speed > _SIDE_CONVERGE_SPEED[0] and
               (abs(offset) - _SIDE_IN_PATH_OFFSET) / track.closing_speed < _SIDE_EARLY_TIME_TO_LANE and bearing_ok)
      # The vehicle we are already slowing for: stay with it while it is still next to us and not backing out.
      follow = (not converging and slot == self.follow_slot and self.follow_frames > 0 and self.state in ACTIVE_STATES and
                offset * self.follow_side > 0. and abs(offset) < _SIDE_FOLLOW_MAX_OFFSET and dist < _SIDE_CONVERGE_MAX_DIST and
                v_obj < self.v_ego + _SIDE_FOLLOW_MAX_FASTER and track.closing_speed > -_SIDE_FOLLOW_MAX_AWAY and
                not (track.still_frames >= _FRAMES(_SIDE_FOLLOW_STOPPED_TIME) and abs(offset) > _SIDE_CONVERGE_MAX_OFFSET - 2.))

      # Turn signal seen on this vehicle. Sides: signal -1 = left, offset > 0 = it is on our right.
      seen = self.blinkers.get(slot)
      signal = seen[0] if seen is not None and abs(seen[1] - dist) < _BLINKER_MATCH_DIST else 0
      toward_us, away_from_us = signal * offset < 0., signal * offset > 0.
      blinker = (toward_us and not converging and not early and not follow and dist < _BLINKER_MAX_DIST and
                 abs(offset) < _SIDE_CONVERGE_MAX_OFFSET and v_obj < self.v_ego + _SIDE_CONVERGE_MAX_FASTER and
                 track.closing_speed > -_SIDE_FOLLOW_MAX_AWAY)
      if away_from_us:
        slow = False  # it is signalling out of the way (an exit, or further over): no reason to hang back for it

      # Merge-intent network: does it look like this vehicle is really coming over?
      net = False
      if self.use_net:
        p_net = self.net.predict(window_features(track.net_rows))
        self.net_probs[slot] = p_net
        if p_net < _NET_GATE:
          converging = early = blinker = False  # the rules saw a move or a signal, but it does not look like a merge
          follow = follow and p_net >= _NET_FOLLOW_DROP  # and stop following one it is now sure is not coming
        net = (p_net >= _NET_TRIGGER and not converging and not follow and abs(offset) < _SIDE_CONVERGE_MAX_OFFSET and
               dist < _SIDE_CONVERGE_MAX_DIST and v_obj < self.v_ego + _SIDE_CONVERGE_MAX_FASTER)

      # Its lane is ending (camera) and it is slower than us: it has to come over.
      side = 1. if offset > 0. else -1.
      lane_end_time = self._lane_end_time(dist, v_obj, side)
      lane_ending = (lane_end_time < float('inf') and not converging and not early and not follow and
                     abs(offset) < _SIDE_CONVERGE_MAX_OFFSET and dist < _SIDE_CONVERGE_MAX_DIST and
                     v_obj < self.v_ego - _LANE_END_SLOWER)

      # Pass or wait: how long until we are clear in front of it, against how long until it arrives in our lane.
      time_to_pass = self._time_to_pass(dist, closing)
      time_to_lane = ((abs(offset) - _SIDE_IN_PATH_OFFSET) / track.closing_speed if track.closing_speed > 0.05 else float('inf'))
      if converging:
        time_it_needs, pass_limit = time_to_lane, _PASS_MOVING_IN_MAX_TIME
      elif early:
        time_it_needs, pass_limit = time_to_lane, _PASS_MAX_TIME
      elif net:
        time_it_needs, pass_limit = (time_to_lane if track.closing_speed > 0.05 else _BLINKER_MOVE_TIME), _PASS_MAX_TIME
      elif blinker or lane_ending:
        signal_time = _BLINKER_WAIT_TIME if (blinker and v_obj < self.v_ego - _PASS_MIN_CLOSING and lane_end_time == float('inf')) \
          else _BLINKER_MOVE_TIME
        time_it_needs, pass_limit = min(signal_time if blinker else float('inf'), lane_end_time), _PASS_MAX_TIME
      else:
        time_it_needs, pass_limit = 0., 0.
      can_pass = time_to_pass < pass_limit and time_to_pass + _PASS_MARGIN < time_it_needs
      decel_to_wait = closing ** 2 / (2. * max(dist - _WAIT_GAP, 1.)) if closing > 0. else 0.
      cannot_wait = decel_to_wait > _WAIT_MAX_DECEL and abs(offset) > _WAIT_WIDE_OFFSET
      can_pass = can_pass or cannot_wait
      arrival = min(time_to_lane, _FIT_MAX_ARRIVAL_TIME)
      fits_ahead = dist > _FIT_GAP_NOW and dist - max(closing, 0.) * arrival > _FIT_GAP_ON_ARRIVAL
      room_after_matching = dist - max(closing, 0.) * arrival - max(closing, 0.) ** 2 / (2. * _FIT_GENTLE_DECEL)
      if fits_ahead and (closing < _FIT_IGNORE_CLOSING or (closing < _FIT_MAX_CLOSING and room_after_matching > _FIT_GAP_ON_ARRIVAL)):
        can_pass = True  # comes in ahead with room, and the cruise can match its speed gently once it is in: nothing to do
      if dist < _ALONGSIDE_DIST and closing > _ALONGSIDE_MIN_CLOSING:
        can_pass = True  # it is beside us
      if can_pass and not follow and (converging or early or blinker or lane_ending or net):
        # We are past before it gets here: keep our speed, it comes in behind us.
        self.passes += 1
        self.last_pass = (slot, dist, closing, time_to_pass, time_it_needs,
                          5 if converging else 8 if early else 9 if blinker else 10 if net else 4)
        converging = early = blinker = lane_ending = net = False
      elif (blinker or lane_ending) and v_obj < self.v_ego - _READY_MIN_SLOWER:
        self.ready_frames = _FRAMES(_READY_HOLD_TIME)

      if (dist < _READY_MAX_DIST and v_obj < self.v_ego - _READY_MIN_SLOWER and track.moved_closer_early > _READY_MOVE and
          track.closing_speed > _SIDE_CONVERGE_SPEED[0] and not can_pass):
        self.ready_frames = _FRAMES(_READY_HOLD_TIME)

      if closing > _EXIT_PEEL_MIN_SLOWER:
        slow_line[1. if offset > 0. else -1.].append((dist, abs(offset)))

      if converging or slow or follow or early or blinker or lane_ending or net:
        trigger = (TRIGGER_SIDE_CONVERGING if converging else TRIGGER_SIDE_FOLLOW if follow else
                   TRIGGER_SIDE_EARLY if early else TRIGGER_LANE_ENDING if lane_ending else
                   TRIGGER_NET if net else TRIGGER_BLINKER if blinker else TRIGGER_SIDE_SLOW)
        candidate = MergeCandidate(dist, offset, track.closing_speed, v_obj, trigger, slot, fits_ahead)
        if trigger == TRIGGER_SIDE_SLOW:
          slow_candidates.append(candidate)  # decided below, once the whole line has been seen
          continue
        wanted = candidate.wanted_speed(self.v_ego)
        if wanted < best_wanted:
          best, best_wanted = candidate, wanted

    for candidate in slow_candidates:
      if self._slow_line_is_leaving(candidate, slow_line[1. if candidate.offset > 0. else -1.]):
        continue
      wanted = candidate.wanted_speed(self.v_ego)
      if wanted < best_wanted:
        best, best_wanted = candidate, wanted

    self.side_tracks = {slot: track for slot, track in self.side_tracks.items() if track.updated}
    self.side_objects = min(beside, 255)

    # Remember which vehicle is moving in. Only a real sideways move starts or renews the follow-through.
    self.follow_frames = max(0, self.follow_frames - 1)
    if best is not None and best.trigger in (TRIGGER_SIDE_CONVERGING, TRIGGER_NET):
      self.follow_slot = best.slot
      self.follow_side = 1. if best.offset > 0. else -1.
      self.follow_frames = _FRAMES(_SIDE_FOLLOW_TIME)
    track = self.side_tracks.get(self.follow_slot)
    if self.follow_frames == 0 or track is None or track.frames < _FRAMES(_SIDE_CONFIRM_TIME):
      # Time is up, Vehicle Watch lost it, or the id now belongs to a different vehicle.
      self.follow_slot = -1
      self.follow_frames = 0
    return best

  def _update_calculations(self, sm: messaging.SubMaster) -> None:
    self.cooldown_frames = max(0, self.cooldown_frames - 1)
    self.blinker_frames = max(0, self.blinker_frames - 1)

    CS = sm['carState']
    if CS.leftBlinker or CS.rightBlinker:
      self.blinker_frames = _FRAMES(_BLINKER_SUPPRESS_TIME)

    # Use the car's measured speed. Fall back to the planner's value only if it is unusable.
    v_ego_measured = float(CS.vEgo)
    if _finite(v_ego_measured):
      self.v_ego = v_ego_measured

    md = sm['modelV2']
    dt = self._model_dt(md)

    inputs_ok = _finite(self.v_ego, self.a_ego, self.v_cruise_setpoint)
    cruise_set = inputs_ok and MIN_V_TARGET < self.v_cruise_setpoint < MAX_V_CRUISE
    watching = (self.long_enabled and not self.long_override and self.enabled and cruise_set and
                MIN_V_HIGHWAY <= self.v_ego < _SANE_SPEED and self.blinker_frames == 0)

    if watching and dt > 0.:
      camera = self._find_candidate(md, dt)
      side = self._find_side_candidate(sm, md, dt)
      self.side_seen_frames = max(0, self.side_seen_frames - 1)
      if camera is not None and (self.side_seen_frames > 0 or camera.dist < _CAMERA_MIN_DIST or
                                 camera.v_lead < _CAMERA_MIN_SPEED_SHARE * self.v_ego):
        # Vehicle Watch is the better judge of vehicles beside us, so with it working the model's lead guesses are not used.
        # Without it, a "vehicle" a few metres ahead or nearly standing still on a highway is not a merging car.
        camera = None
      # Whichever asks for the lower speed wins.
      if camera is not None and side is not None:
        self.candidate = camera if camera.wanted_speed(self.v_ego) <= side.wanted_speed(self.v_ego) else side
      else:
        self.candidate = camera if camera is not None else side
    else:
      if not watching:
        self._reset_tracking()
      for i in range(_DEBUG_SLOTS):
        self.debug_prob[i] = self.debug_dist[i] = self.debug_offset[i] = self.debug_speed[i] = 0.
      # Not watching, or no new model frame: we have learned nothing new, so there is no candidate.
      self.candidate = None

    if self.candidate is not None:
      self.candidate_frames += 1
      self.lost_frames = 0
      self.clear_frames = 0
    else:
      self.candidate_frames = 0
      self.lost_frames += 1
      self.clear_frames += 1

    if self.clear_frames >= _FRAMES(_REARM_TIME):
      self.armed = True

    self.detected = self.candidate_frames >= _FRAMES(_ENTER_TIME)

  # ----- state machine -----

  def _end_event(self, timed_out: bool = False) -> None:
    was_active = self.state in ACTIVE_STATES
    self.state = MergeState.enabled
    self.event_frames = 0
    self.hold_frames = 0
    self.event_make_room = False
    self.event_slot = -1
    self.merged_in = False
    self.v_target = V_CRUISE_UNSET
    if was_active:
      # Only an event that had to be cut off needs the road to look clear again before the next one.
      if timed_out:
        self.armed = False
        self.clear_frames = 0
      self.cooldown_frames = max(self.cooldown_frames, _FRAMES(_TIMEOUT_LOCKOUT_TIME if timed_out else _COOLDOWN_TIME))

  def _update_state_machine(self) -> tuple[bool, bool]:
    # ENABLED, SLOWING, HOLDING, OVERRIDING
    if self.state != MergeState.disabled:
      # longitudinal and feature disable always have priority in a non-disabled state
      if not self.long_enabled or not self.enabled:
        self._end_event()
        self.state = MergeState.disabled
      elif self.long_override:
        # Driver is on the gas. Their call; drop the event.
        self._end_event()
        self.state = MergeState.overriding

      else:
        if self.state in ACTIVE_STATES:
          self.event_frames += 1

        # ENABLED
        if self.state == MergeState.enabled:
          if self.detected and self.armed and self.cooldown_frames == 0:
            self.state = MergeState.slowing
            self.event_frames = 0
            self.v_target = V_CRUISE_UNSET
            # Everything in this event is measured from the speed we have right now.
            self.v_ref = min(self.v_cruise_setpoint, self.v_ego)

        # OVERRIDING
        elif self.state == MergeState.overriding:
          if not self.long_override:
            self.state = MergeState.enabled

        # SLOWING
        elif self.state == MergeState.slowing:
          if self.event_frames >= _FRAMES(_MAX_EVENT_TIME):
            self._end_event(timed_out=True)
          elif self.merged_in and self.candidate is None:
            if self.merged_v >= self.v_ego - _MERGED_SLOWER_OK:
              self._end_event()  # it is in front and not slower than us: nothing left to do
            else:
              # In front but slower: stop making room, hold its speed for a moment while the car's cruise picks it up.
              self.state = MergeState.holding
              self.hold_frames = _FRAMES(_MERGED_HOLD_TIME)
              if _finite(self.merged_v, self.v_target, self.v_cruise_setpoint):
                self.v_target = min(max(self.v_target, self.merged_v), self.v_cruise_setpoint)
          elif self.lost_frames >= _FRAMES(_LOST_TIME):
            # Vehicle is gone, or it finished merging and is now a normal lead.
            self.state = MergeState.holding
            self.hold_frames = _FRAMES(_HOLD_TIME)
            # The gap is made. Stop aiming below its speed, or we fall back and then have to speed up again.
            ease = self.event_v_lead - _SPEED_MARGIN
            if self.event_make_room and _finite(ease, self.v_target) and self.v_target < ease:
              self.v_target = min(ease, self.v_cruise_setpoint) if _finite(self.v_cruise_setpoint) else self.v_target

        # HOLDING
        elif self.state == MergeState.holding:
          self.hold_frames -= 1
          if self.event_frames >= _FRAMES(_MAX_EVENT_TIME):
            self._end_event(timed_out=True)
          elif self.hold_frames <= 0:
            self._end_event()
          elif self.merged_in and self.candidate is None and self.merged_v >= self.v_ego - _MERGED_SLOWER_OK:
            self._end_event()  # it is in front and we are no longer catching it
          elif self.detected:
            self.state = MergeState.slowing

    # DISABLED
    elif self.state == MergeState.disabled:
      if self.long_enabled and self.enabled:
        if self.long_override:
          self.state = MergeState.overriding
        else:
          self.state = MergeState.enabled

    enabled = self.state in ENABLED_STATES
    active = self.state in ACTIVE_STATES

    return enabled, active

  # ----- output -----

  def _update_solution(self) -> None:
    # The planner works out the deceleration itself from the lower speed target.
    self.a_target = min(max(self.a_ego, -_SANE_ACCEL), _SANE_ACCEL) if _finite(self.a_ego) else 0.

    if self.state not in ACTIVE_STATES:
      self.v_target = V_CRUISE_UNSET
      return

    if self.state == MergeState.slowing and self.candidate is not None:
      wanted = self.candidate.wanted_speed(self.v_ego)
      self.event_v_lead = self.candidate.v_lead
      self.event_slot = self.candidate.slot
      self.event_make_room = self.candidate.trigger not in (TRIGGER_SIDE_SLOW, TRIGGER_SIDE_EARLY, TRIGGER_BLINKER)
      # Lowest speed we may ask for: the configured drop below where we started, and never under the absolute floor.
      floor = max(self.v_ref - self.max_drop, MIN_V_TARGET)
      ceiling = self.v_cruise_setpoint
      if _finite(wanted, floor, ceiling) and floor <= ceiling:
        wanted = min(max(wanted, floor), ceiling)
        # Within one event the target only goes down. It is released in one step when the event ends.
        self.v_target = min(self.v_target, wanted)

  def get_v_target_from_control(self) -> float:
    if self.fault or not self.is_active or self.test_only:
      return V_CRUISE_UNSET

    v = self.v_target
    # Last line of defence. Whatever happened above, only a sane number may leave this controller.
    if not _finite(v, self.v_cruise_setpoint) or not MIN_V_TARGET < self.v_cruise_setpoint < MAX_V_CRUISE:
      return V_CRUISE_UNSET
    # The drop limit can be changed in settings while an event is running. Always honour the current one.
    if _finite(self.v_ref, self.max_drop):
      v = max(v, self.v_ref - self.max_drop)
    if v < MIN_V_TARGET or v > self.v_cruise_setpoint:
      return V_CRUISE_UNSET

    return float(v)

  def get_a_target_from_control(self) -> float:
    return self.a_target

  # ----- fault handling -----

  @property
  def fault_alert(self) -> bool:
    return self.fault and self.fault_frames < _FRAMES(_FAULT_ALERT_TIME)

  def _set_fault(self) -> None:
    """Something unexpected happened. Switch off and stay off until the next restart."""
    if not self.fault:
      try:
        cloudlog.exception("SmartCruiseControlMerge fault, controller disabled until restart")
      except Exception:
        pass
    self.fault = True
    self.state = MergeState.disabled
    self.is_enabled = False
    self.is_active = False
    self.detected = False
    self.candidate = None
    self.v_target = V_CRUISE_UNSET
    self.output_v_target = V_CRUISE_UNSET
    ok = isinstance(self.a_ego, (int, float)) and math.isfinite(self.a_ego)
    self.output_a_target = min(max(float(self.a_ego), -_SANE_ACCEL), _SANE_ACCEL) if ok else 0.

  def _update(self, sm: messaging.SubMaster) -> None:
    self._update_params()
    self._update_calculations(sm)

    self.is_enabled, self.is_active = self._update_state_machine()
    self._update_solution()

    self.output_v_target = self.get_v_target_from_control()
    self.output_a_target = self.get_a_target_from_control()
    self._update_ready()
    self._update_brake_warning()

  def _update_ready(self) -> None:
    """Bring the set speed down to just above our own speed while a vehicle beside us drifts our way."""
    self.ready_frames = max(0, self.ready_frames - 1)
    self.ready = False
    if (self.ready_frames == 0 or self.state != MergeState.enabled or self.test_only or self.fault or
        self.output_v_target != V_CRUISE_UNSET):
      return
    cruise = self.v_cruise_setpoint
    if not (_finite(cruise, self.v_ego, self.max_drop) and MIN_V_TARGET < cruise < MAX_V_CRUISE):
      return
    v = max(self.v_ego + _READY_MARGIN, cruise - self.max_drop, MIN_V_TARGET)
    if v < cruise - 0.5:
      self.v_ref = cruise
      self.output_v_target = float(v)
      self.ready = True

  def _update_brake_warning(self) -> None:
    self.brake_warning_frames = max(0, self.brake_warning_frames - 1)
    c = self.candidate
    # Near our lane already, or still further out but coming across fast (2026-11-26 afternoon, 12:09: a 47 mph car
    # 36 m ahead and 7.7 m to the right, crossing at 1.7 m/s while we did 67. No warning then; the driver braked hard).
    if (self.state == MergeState.slowing and c is not None and c.trigger != TRIGGER_SIDE_SLOW and
        _finite(c.dist, c.v_lead, c.offset, c.closing_speed, self.v_ego) and
        (abs(c.offset) < _BRAKE_WARN_MAX_OFFSET or
         (c.closing_speed > _BRAKE_WARN_CROSSING_SPEED and abs(c.offset) < _SIDE_MAX_OFFSET))):
      closing = self.v_ego - c.v_lead
      room = max(c.dist - _BRAKE_WARN_HEADWAY * self.v_ego, 2.)
      if closing > _BRAKE_WARN_MIN_CLOSING and closing ** 2 / (2. * room) > _BRAKE_WARN_DECEL:
        self.brake_warning_frames = _FRAMES(_BRAKE_WARN_HOLD_TIME)
    self.brake_warning = self.brake_warning_frames > 0 and self.state in ACTIVE_STATES and not self.fault

  def update(self, sm: messaging.SubMaster, long_enabled: bool, long_override: bool, v_ego: float, a_ego: float,
             v_cruise_setpoint: float) -> None:
    self.frame += 1
    self.a_ego = a_ego

    if self.fault:
      self.fault_frames += 1
      self._set_fault()
      return

    try:
      self.long_enabled = bool(long_enabled)
      self.long_override = bool(long_override)
      self.v_ego = float(v_ego)
      self.a_ego = float(a_ego)
      self.v_cruise_setpoint = float(v_cruise_setpoint)
      self._update(sm)
    except Exception:
      self._set_fault()
