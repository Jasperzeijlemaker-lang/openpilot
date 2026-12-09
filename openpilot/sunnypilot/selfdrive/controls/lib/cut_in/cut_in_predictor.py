"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Cut-in predictor: decides when a vehicle beside/ahead of us is about to enter our lane.

Two cues, combined:
  1. Motion: the vehicle's sideways speed toward our lane and how long until its near side
     crosses our lane line ("time to entry").
  2. Intent: its turn signal on the side facing our lane (from BlinkerDetector).

Outputs:
  - COMMITTED: the car is coming in. We hand the planner a virtual lead (the car itself, with a little
    extra distance while it's still crossing), so the normal follow-distance MPC slows us down.
  - INTENT: blinker on but the car isn't moving over yet. We only ease off (capped gentle decel) to open
    a gap, like a polite human driver.
All positions use y positive = right of our planned path.
"""
from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

DT = 0.05

# geometry
CAR_HALF_WIDTH = 0.9
DEFAULT_LANE_HALF_WIDTH = 1.8
MIN_LANE_HALF_WIDTH = 1.5
MAX_LANE_HALF_WIDTH = 2.3
ADJACENT_GAP = 2.2           # m between target's near side and our lane edge to still count as "next to us"

# relevance window
MIN_D_REL = 2.0
MAX_D_REL = 80.0
MIN_TARGET_SPEED = 2.0       # ignore stationary clutter (parked cars, signs) unless we're crawling

# motion cue
LAT_HIST_S = 0.8
LAT_FIT_S = 0.6
MIN_TOWARD_SPEED = 0.25      # m/s, lane-keeping wobble is usually below this
TTE_COMMIT = 1.5             # s, commit when entry is this close
TTE_COMMIT_WITH_BLINKER = 2.5
TTE_HORIZON = 2.5            # s, motion score ramps up inside this horizon

# intent cue
BLINKER_ON = 0.55
INTENT_MAX_D_REL = 50.0
INTENT_MAX_GAP = 1.4

# persistence / hysteresis (frames at 20 Hz)
COMMIT_FRAMES = 3
INTENT_FRAMES = 6
COMMIT_HOLD_S = 1.0
INTENT_HOLD_S = 0.6
INSIDE_RELEASE_S = 2.0       # s fully inside our lane before handing the car back to normal lead logic

# outputs
DIST_SLACK_PER_S = 3.0       # extra virtual distance per second of remaining time-to-entry
YIELD_A_MIN = -1.0           # m/s^2, strongest decel from blinker-only intent
YIELD_JERK = 0.8             # m/s^3, how fast the yield decel can build/release


class CutInState(IntEnum):
  NONE = 0
  INTENT = 1
  COMMITTED = 2


@dataclass
class TargetObs:
  """One vehicle observation for this frame."""
  target_id: int
  d_rel: float                 # m, forward distance (radar convention)
  y: float                     # m, lateral offset, + = right
  v_lead: float                # m/s, absolute speed
  a_lead: float = 0.0
  source: str = "radar"        # "radar" or "model"
  pred_lat_speed: float | None = None  # m/s (+ = moving right), model's own prediction if available
  blinker_left: float = 0.0    # target's own left signal probability
  blinker_right: float = 0.0


@dataclass
class VirtualLead:
  dRel: float
  vLead: float
  aLeadK: float
  aLeadTau: float = 1.5
  present: bool = True
  modelProb: float = 0.0
  radar: bool = False
  radarTrackId: int = -1
  yRel: float = 0.0
  vRel: float = 0.0
  vLeadK: float = 0.0


@dataclass
class CutInResult:
  state: CutInState = CutInState.NONE
  target_id: int = -1
  source: str = ""
  d_rel: float = 0.0
  y: float = 0.0
  v_lead: float = 0.0
  lat_speed_toward: float = 0.0
  time_to_entry: float = float("inf")
  blinker_prob: float = 0.0
  motion_score: float = 0.0
  virtual_lead: VirtualLead | None = None
  yield_accel: float = 0.0     # <= 0, only meaningful in INTENT


@dataclass
class _Track:
  t: deque = field(default_factory=lambda: deque(maxlen=int(LAT_HIST_S / DT) + 2))
  y: deque = field(default_factory=lambda: deque(maxlen=int(LAT_HIST_S / DT) + 2))
  commit_cnt: int = 0
  intent_cnt: int = 0
  inside_time: float = 0.0
  last_seen: float = 0.0


@dataclass
class _Eval:
  obs: TargetObs
  side: int
  gap: float
  toward: float
  tte: float
  blink: float
  motion_score: float
  commit_cue: bool
  intent_cue: bool


def lane_half_width(left_y: float | None, right_y: float | None) -> float:
  if left_y is None or right_y is None:
    return DEFAULT_LANE_HALF_WIDTH
  return float(np.clip((right_y - left_y) / 2.0, MIN_LANE_HALF_WIDTH, MAX_LANE_HALF_WIDTH))


def fit_lateral_speed(times, ys) -> float:
  """Least-squares slope of y over the recent window (m/s)."""
  if len(times) < 4:
    return 0.0
  t = np.asarray(times)
  y = np.asarray(ys)
  m = t >= t[-1] - LAT_FIT_S
  if m.sum() < 4:
    return 0.0
  t, y = t[m], y[m]
  tc = t - t.mean()
  denom = float((tc * tc).sum())
  return float((tc * (y - y.mean())).sum() / denom) if denom > 1e-6 else 0.0


class CutInPredictor:
  def __init__(self):
    self._tracks: dict[int, _Track] = {}
    self._t = 0.0
    self._committed: CutInResult | None = None
    self._commit_last_cue = -1e9
    self._intent: CutInResult | None = None
    self._intent_last_cue = -1e9
    self._yield_accel = 0.0

  def reset(self) -> None:
    self.__init__()

  def _evaluate(self, obs: TargetObs, path_y, half_w: float, v_ego: float) -> _Eval | None:
    if not (MIN_D_REL <= obs.d_rel <= MAX_D_REL):
      return None
    if obs.v_lead < MIN_TARGET_SPEED and v_ego > 4.0:
      return None

    y_path = obs.y - float(path_y(obs.d_rel))
    tr = self._tracks.setdefault(obs.target_id, _Track())
    tr.t.append(self._t)
    tr.y.append(y_path)
    tr.last_seen = self._t

    side = 1 if y_path > 0 else -1           # +1: target on our right
    gap = abs(y_path) - CAR_HALF_WIDTH - half_w
    if gap > ADJACENT_GAP:
      return None

    lat = fit_lateral_speed(tr.t, tr.y)
    if obs.pred_lat_speed is not None:
      lat = 0.5 * lat + 0.5 * obs.pred_lat_speed
    toward = -side * lat                     # + = moving toward our lane center

    # Fully inside our lane already: normal lead logic owns it, unless we were already tracking it coming in.
    inside = abs(y_path) + CAR_HALF_WIDTH < half_w
    tr.inside_time = tr.inside_time + DT if inside else 0.0
    if inside and not (self._committed and self._committed.target_id == obs.target_id):
      return None
    if tr.inside_time > INSIDE_RELEASE_S:
      return None  # settled in our lane: normal lead tracking owns it now

    if gap <= 0.0:
      tte = 0.0 if toward > -0.1 else float("inf")
    elif toward > MIN_TOWARD_SPEED:
      tte = gap / toward
    else:
      tte = float("inf")

    # a car signalling toward us: right-side car uses its LEFT signal, left-side car its RIGHT signal
    blink = obs.blinker_left if side > 0 else obs.blinker_right
    has_blink = blink >= BLINKER_ON

    motion_score = float(np.clip((TTE_HORIZON - tte) / TTE_HORIZON, 0.0, 1.0)) if toward > MIN_TOWARD_SPEED or gap <= 0 else 0.0

    tte_limit = TTE_COMMIT_WITH_BLINKER if has_blink else TTE_COMMIT
    commit_cue = (tte <= tte_limit and (toward > MIN_TOWARD_SPEED or (gap <= 0.0 and toward > 0.0))) or \
                 (gap <= -0.3 and toward > -0.1)   # clearly straddling our line and not leaving

    intent_cue = (not commit_cue) and has_blink and gap <= INTENT_MAX_GAP and obs.d_rel <= INTENT_MAX_D_REL \
                 and toward > -0.2

    return _Eval(obs, side, gap, toward, tte, blink, motion_score, commit_cue, intent_cue)

  @staticmethod
  def _obstacle(e: _Eval) -> float:
    # same idea as the MPC: distance + how far the lead needs to stop
    return e.obs.d_rel + e.obs.v_lead ** 2 / (2 * 2.5)

  def _make_result(self, e: _Eval, state: CutInState) -> CutInResult:
    return CutInResult(state=state, target_id=e.obs.target_id, source=e.obs.source, d_rel=e.obs.d_rel, y=e.obs.y,
                       v_lead=e.obs.v_lead, lat_speed_toward=e.toward, time_to_entry=e.tte, blinker_prob=e.blink,
                       motion_score=e.motion_score)

  def update(self, v_ego: float, targets: list[TargetObs], path_y=None, lane_left_y: float | None = None,
             lane_right_y: float | None = None, ego_blinker: bool = False, a_lead_floor: float = -3.0) -> CutInResult:
    self._t += DT
    if path_y is None:
      def path_y(_x):
        return 0.0
    half_w = lane_half_width(lane_left_y, lane_right_y)

    evals = [e for e in (self._evaluate(o, path_y, half_w, v_ego) for o in targets) if e is not None]
    seen = {o.target_id for o in targets}

    # forget stale tracks
    for tid in [k for k, tr in self._tracks.items() if self._t - tr.last_seen > 0.5]:
      del self._tracks[tid]

    # persistence counters
    for e in evals:
      tr = self._tracks[e.obs.target_id]
      tr.commit_cnt = tr.commit_cnt + 1 if e.commit_cue else 0
      tr.intent_cnt = tr.intent_cnt + 1 if (e.intent_cue or e.commit_cue) else 0

    commit_ready = [e for e in evals if self._tracks[e.obs.target_id].commit_cnt >= COMMIT_FRAMES]
    intent_ready = [e for e in evals if e.intent_cue and self._tracks[e.obs.target_id].intent_cnt >= INTENT_FRAMES]

    # --- committed cut-in: most critical target wins ---
    if commit_ready:
      e = min(commit_ready, key=self._obstacle)
      self._committed = self._make_result(e, CutInState.COMMITTED)
      self._commit_last_cue = self._t
    elif self._committed is not None:
      # hold briefly through flicker, but drop if the car vanished or is clearly moving away from our lane
      cur = next((e for e in evals if e.obs.target_id == self._committed.target_id), None)
      leaving = cur is not None and cur.toward < -MIN_TOWARD_SPEED and cur.gap > 0.3
      expired = self._t - self._commit_last_cue > COMMIT_HOLD_S
      if self._committed.target_id not in seen or leaving or expired:
        self._committed = None
      elif cur is not None:
        held = self._make_result(cur, CutInState.COMMITTED)
        self._committed = held

    # --- blinker-only intent ---
    if intent_ready and not ego_blinker:
      e = min(intent_ready, key=self._obstacle)
      self._intent = self._make_result(e, CutInState.INTENT)
      self._intent_last_cue = self._t
    elif self._intent is not None:
      if self._intent.target_id not in seen or self._t - self._intent_last_cue > INTENT_HOLD_S or ego_blinker:
        self._intent = None

    # --- outputs ---
    if self._committed is not None:
      res = self._committed
      tte = min(res.time_to_entry, TTE_HORIZON)
      slack = max(0.0, tte - 0.5) * DIST_SLACK_PER_S
      res.virtual_lead = VirtualLead(dRel=res.d_rel + slack, vLead=max(0.0, res.v_lead), aLeadK=0.0,
                                     yRel=-res.y, vRel=res.v_lead - v_ego, vLeadK=res.v_lead,
                                     modelProb=1.0 if res.source == "radar" else 0.0,
                                     radar=res.source == "radar",
                                     radarTrackId=res.target_id if res.source == "radar" else -1)
      self._yield_accel = self._ramp(0.0)
      res.yield_accel = self._yield_accel
      return res

    if self._intent is not None:
      res = self._intent
      self._yield_accel = self._ramp(self._yield_target(res, v_ego))
      res.yield_accel = self._yield_accel
      return res

    self._yield_accel = self._ramp(0.0)
    return CutInResult(yield_accel=self._yield_accel)

  @staticmethod
  def _yield_target(res: CutInResult, v_ego: float) -> float:
    """Gentle decel to open a ~1 s gap for a car that's signalling into our lane."""
    v_rel = res.v_lead - v_ego
    if v_rel > 2.0:          # it's faster than us, it'll slot in ahead without us doing anything
      return 0.0
    desired_gap = max(6.0, 1.0 * v_ego)
    err = res.d_rel - desired_gap
    a = 0.08 * err + 0.25 * v_rel
    return float(np.clip(a, YIELD_A_MIN, 0.0) * min(1.0, res.blinker_prob / 0.8))

  def _ramp(self, target: float) -> float:
    step = YIELD_JERK * DT
    return float(np.clip(target, self._yield_accel - step, self._yield_accel + step))
