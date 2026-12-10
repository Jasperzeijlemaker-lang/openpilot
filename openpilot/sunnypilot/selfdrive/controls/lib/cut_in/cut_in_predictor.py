"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Cut-in predictor: decides when a vehicle beside/ahead of us is about to enter our lane.

Two cues, combined:
  1. Motion: the vehicle's sideways speed toward our lane and how long until its near side
     crosses our lane line ("time to entry").
  2. Intent: its turn signal on the side facing our lane (from BlinkerDetector).

Outputs, from strongest to weakest (tuned on comma2k19 real highway radar, see tools/cut_in_eval):
  - COMMITTED: the car's near side is over our lane line and it isn't leaving. We hand the planner the
    car as a lead, so the normal follow-distance MPC handles it (it may brake firmly if it's close).
  - PREDICTED: it's moving toward our line and will cross soon, but hasn't yet. Many of these abort
    (drivers drift and correct), so we only lift / brake lightly (capped) like a human covering the brake.
  - INTENT: blinker on toward us but no movement yet. Gentle ease-off to open a gap.
All positions use y positive = right of our planned path.
"""
from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

DT = 0.05

# geometry
CAR_HALF_WIDTH = 0.9         # model leads report the car's center
RADAR_EDGE_HALF_WIDTH = 0.15  # radar reports the nearest reflection (the near corner), measured on comma2k19
DEFAULT_LANE_HALF_WIDTH = 1.8
MIN_LANE_HALF_WIDTH = 1.5
MAX_LANE_HALF_WIDTH = 2.3
ADJACENT_GAP = 2.2           # m between target's near side and our lane edge to still count as "next to us"

# relevance window
MIN_D_REL = 2.0
MAX_D_REL = 55.0             # beyond this, radar lateral noise + curvature error blur the lanes together
MIN_TARGET_SPEED = 2.0       # ignore stationary clutter (parked cars, signs) unless we're crawling

# motion cue
LAT_HIST_S = 3.0
LAT_FIT_S = 0.6              # s, grows with distance (see lat_fit_window)
MIN_TOWARD_SPEED = 0.3       # m/s at close range, lane-keeping wobble is usually below this
TOWARD_SPEED_PER_M = 0.004   # m/s per m of range, radar lateral noise grows with distance
CAME_FROM_OUTSIDE_S = 3.0    # straddling only counts if the car was outside our lane this recently
PASSING_V_REL = -2.0         # m/s, we're overtaking this car...
PASSING_MAX_D = 40.0         # m, ...at close range: radar reflection slides along its body as we pass
PASSING_EXTRA_TOWARD = 0.5   # m/s, so demand clearer sideways motion before reacting
TTE_COMMIT = 2.0             # s, predict entry when it's this close
TTE_COMMIT_WITH_BLINKER = 3.5
COMMIT_OVER_LINE = -0.3      # m, near side this far over our line = committed
TTE_HORIZON = 3.5            # s, motion score ramps up inside this horizon

# intent cue
BLINKER_ON = 0.55
INTENT_MAX_D_REL = 50.0
INTENT_MAX_GAP = 1.4

# persistence / hysteresis (frames at 20 Hz)
COMMIT_FRAMES = 2
PREDICT_FRAMES = 4
INTENT_FRAMES = 6
COMMIT_HOLD_S = 1.0
PREDICT_HOLD_S = 0.6
INTENT_HOLD_S = 0.6
INSIDE_RELEASE_S = 2.0       # s fully inside our lane before handing the car back to normal lead logic

# outputs
YIELD_A_MIN = -1.0           # m/s^2, strongest decel from blinker-only intent
PREDICT_A_MIN = -1.5         # m/s^2, strongest decel before the car is actually over our line
YIELD_JERK = 0.8             # m/s^3, how fast the intent decel can build/release
PREDICT_JERK = 1.5           # m/s^3, faster build-up when the car is visibly moving over


class CutInState(IntEnum):
  NONE = 0
  INTENT = 1
  COMMITTED = 2
  PREDICTED = 3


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
  half_width: float | None = None      # m from reported y to the car's near side; default by source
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
  predict_cnt: int = 0
  intent_cnt: int = 0
  inside_time: float = 0.0
  last_outside_t: float = -1e9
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
  predict_cue: bool
  intent_cue: bool


def lane_half_width(left_y: float | None, right_y: float | None) -> float:
  if left_y is None or right_y is None:
    return DEFAULT_LANE_HALF_WIDTH
  return float(np.clip((right_y - left_y) / 2.0, MIN_LANE_HALF_WIDTH, MAX_LANE_HALF_WIDTH))


def lat_fit_window(d_rel: float) -> float:
  return float(np.clip(LAT_FIT_S + 0.012 * d_rel, LAT_FIT_S, 1.2))


def min_toward_speed(d_rel: float) -> float:
  return MIN_TOWARD_SPEED + TOWARD_SPEED_PER_M * max(0.0, d_rel - 10.0)


def fit_lateral_speed(times, ys, window: float = LAT_FIT_S) -> float:
  """Least-squares slope of y over the recent window (m/s)."""
  if len(times) < 4:
    return 0.0
  t = np.asarray(times)
  y = np.asarray(ys)
  m = t >= t[-1] - window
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
    self._predicted: CutInResult | None = None
    self._predict_last_cue = -1e9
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
    obj_hw = obs.half_width if obs.half_width is not None else (RADAR_EDGE_HALF_WIDTH if obs.source == "radar" else CAR_HALF_WIDTH)
    gap = abs(y_path) - obj_hw - half_w      # m between its near side and our lane line (<0: over the line)
    if gap > 0.2:
      tr.last_outside_t = self._t
    if gap > ADJACENT_GAP:
      return None

    lat = fit_lateral_speed(tr.t, tr.y, lat_fit_window(obs.d_rel))
    if obs.pred_lat_speed is not None:
      lat = 0.5 * lat + 0.5 * obs.pred_lat_speed
    toward = -side * lat                     # + = moving toward our lane center
    v_min = min_toward_speed(obs.d_rel)
    if obs.source == "radar" and obs.v_lead - v_ego < PASSING_V_REL and obs.d_rel < PASSING_MAX_D:
      v_min += PASSING_EXTRA_TOWARD

    # Already centered in our lane: normal lead logic owns it, unless we're already tracking it coming in.
    inside = abs(y_path) < 0.6
    tr.inside_time = tr.inside_time + DT if inside else 0.0
    if inside and not (self._committed and self._committed.target_id == obs.target_id):
      return None
    if tr.inside_time > INSIDE_RELEASE_S:
      return None  # settled in our lane: normal lead tracking owns it now

    came_from_outside = self._t - tr.last_outside_t < CAME_FROM_OUTSIDE_S

    if gap <= 0.0:
      tte = 0.0 if toward > v_min else float("inf")
    elif toward > v_min:
      tte = gap / toward
    else:
      tte = float("inf")

    # a car signalling toward us: right-side car uses its LEFT signal, left-side car its RIGHT signal
    blink = obs.blinker_left if side > 0 else obs.blinker_right
    has_blink = blink >= BLINKER_ON

    motion_score = float(np.clip((TTE_HORIZON - tte) / TTE_HORIZON, 0.0, 1.0))

    tte_limit = TTE_COMMIT_WITH_BLINKER if has_blink else TTE_COMMIT
    commit_cue = came_from_outside and gap <= COMMIT_OVER_LINE and toward > -0.1   # over our line, not leaving
    predict_cue = came_from_outside and not commit_cue and tte <= tte_limit and toward > v_min

    intent_cue = not (commit_cue or predict_cue) and has_blink and gap <= INTENT_MAX_GAP \
                 and obs.d_rel <= INTENT_MAX_D_REL and toward > -0.2

    return _Eval(obs, side, gap, toward, tte, blink, motion_score, commit_cue, predict_cue, intent_cue)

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

    # persistence counters (a stronger cue also counts toward the weaker levels)
    for e in evals:
      tr = self._tracks[e.obs.target_id]
      tr.commit_cnt = tr.commit_cnt + 1 if e.commit_cue else 0
      tr.predict_cnt = tr.predict_cnt + 1 if (e.predict_cue or e.commit_cue) else 0
      tr.intent_cnt = tr.intent_cnt + 1 if (e.intent_cue or e.predict_cue or e.commit_cue) else 0

    by_id = {e.obs.target_id: e for e in evals}
    commit_ready = [e for e in evals if self._tracks[e.obs.target_id].commit_cnt >= COMMIT_FRAMES]
    predict_ready = [e for e in evals if self._tracks[e.obs.target_id].predict_cnt >= PREDICT_FRAMES and not e.commit_cue]
    intent_ready = [e for e in evals if e.intent_cue and self._tracks[e.obs.target_id].intent_cnt >= INTENT_FRAMES]

    def leaving(e: _Eval | None) -> bool:
      return e is not None and e.toward < -min_toward_speed(e.obs.d_rel) and e.gap > 0.3

    def step(cur: CutInResult | None, ready: list, last_cue: float, hold: float, state: CutInState):
      """Pick the most critical ready target, or hold the previous one through brief flicker."""
      if ready:
        e = min(ready, key=self._obstacle)
        return self._make_result(e, state), self._t
      if cur is None:
        return None, last_cue
      e = by_id.get(cur.target_id)
      if cur.target_id not in seen or leaving(e) or self._t - last_cue > hold:
        return None, last_cue
      return (self._make_result(e, state) if e is not None else cur), last_cue

    self._committed, self._commit_last_cue = step(self._committed, commit_ready, self._commit_last_cue,
                                                  COMMIT_HOLD_S, CutInState.COMMITTED)
    self._predicted, self._predict_last_cue = step(self._predicted, predict_ready, self._predict_last_cue,
                                                   PREDICT_HOLD_S, CutInState.PREDICTED)
    self._intent, self._intent_last_cue = step(None if ego_blinker else self._intent, [] if ego_blinker else intent_ready,
                                               self._intent_last_cue, INTENT_HOLD_S, CutInState.INTENT)

    # --- outputs (strongest level wins) ---
    if self._committed is not None:
      res = self._committed
      res.virtual_lead = VirtualLead(dRel=res.d_rel, vLead=max(0.0, res.v_lead), aLeadK=0.0,
                                     yRel=-res.y, vRel=res.v_lead - v_ego, vLeadK=res.v_lead,
                                     modelProb=1.0 if res.source == "radar" else 0.0,
                                     radar=res.source == "radar",
                                     radarTrackId=res.target_id if res.source == "radar" else -1)
      self._yield_accel = self._ramp(0.0, PREDICT_JERK)
      res.yield_accel = self._yield_accel
      return res

    if self._predicted is not None:
      res = self._predicted
      weight = max(0.5, res.motion_score)
      self._yield_accel = self._ramp(self._yield_target(res, v_ego, PREDICT_A_MIN) * weight, PREDICT_JERK)
      res.yield_accel = self._yield_accel
      return res

    if self._intent is not None:
      res = self._intent
      weight = min(1.0, res.blinker_prob / 0.8)
      self._yield_accel = self._ramp(self._yield_target(res, v_ego, YIELD_A_MIN) * weight, YIELD_JERK)
      res.yield_accel = self._yield_accel
      return res

    self._yield_accel = self._ramp(0.0, PREDICT_JERK)
    return CutInResult(yield_accel=self._yield_accel)

  @staticmethod
  def _yield_target(res: CutInResult, v_ego: float, a_min: float) -> float:
    """Gentle decel to open a ~1 s gap for a car that's coming into our lane."""
    v_rel = res.v_lead - v_ego
    if v_rel > 2.0:          # it's faster than us, it'll slot in ahead without us doing anything
      return 0.0
    desired_gap = max(6.0, 1.0 * v_ego)
    err = res.d_rel - desired_gap
    a = 0.08 * err + 0.25 * v_rel
    return float(np.clip(a, a_min, 0.0))

  def _ramp(self, target: float, jerk: float) -> float:
    step = jerk * DT
    return float(np.clip(target, self._yield_accel - step, self._yield_accel + step))
