#!/usr/bin/env python3
"""
Replay comma2k19 highway segments (real Toyota radar tracks) through CutInPredictor.

Builds ground-truth cut-in events from what the radar tracks actually did later,
then scores how early and how often the predictor fires.
Usage: python3 c2k19_replay.py DATA_DIR [--plot OUT_DIR]
"""
import argparse
import glob
import json
import sys
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[4]))
from openpilot.sunnypilot.selfdrive.controls.lib.cut_in import cut_in_predictor as cip  # noqa: E402
from openpilot.sunnypilot.selfdrive.controls.lib.cut_in.cut_in_predictor import CutInPredictor, CutInState, TargetObs  # noqa: E402
import os
DATA = os.environ.get("CUT_IN_DATA", os.path.expanduser("~/cut_in_data"))

DT = 0.05
STEER_RATIO = 15.3      # Toyota RAV4/Corolla class
WHEELBASE = 2.66
TRACK_TIMEOUT = 0.25    # s without an update -> track gone
LANE_FUTURE_S = 5.0     # s of our own future driving used as the lane reference

# ground truth definition
OUTSIDE_Y = 2.4         # radar near-corner this far off our path = clearly in the next lane
INSIDE_Y = 1.0          # radar point this close = in our lane
GT_MAX_CROSS_S = 7.0    # outside -> inside within this time
GT_MIN_CROSS_S = 0.6    # ...but not faster than ~2.3 m/s sideways
GT_INSIDE_HOLD_S = 1.0  # must stay inside this long (rejects radar glitches)
GT_MAX_D = 80.0


@dataclass
class Segment:
  name: str
  t: np.ndarray                         # frame times
  v_ego: np.ndarray
  curvature: np.ndarray
  ego_blinker: np.ndarray
  frames: list                          # per frame: list of (id, d, y_right, v_rel)


def decode_blinker(log, t_frames):
  addr = np.asarray(log["processed_log__CAN__raw_can__address"])
  src = np.asarray(log["processed_log__CAN__raw_can__src"])
  ts = np.asarray(log["processed_log__CAN__raw_can__t"])
  data = log["processed_log__CAN__raw_can__data"]
  idx = np.where((addr == 1556) & (src == 0))[0]
  if len(idx) == 0:
    return np.zeros(len(t_frames), bool), False
  vals = np.array([(data[i][3] >> 4) & 3 for i in idx])
  on = (vals == 1) | (vals == 2)
  j = np.searchsorted(ts[idx], t_frames, side="right") - 1
  out = np.where(j >= 0, on[np.clip(j, 0, None)], False)
  return out, True


def load_segment(name, log) -> Segment | None:
  rt = np.asarray(log["processed_log__CAN__radar__t"])
  rv = np.asarray(log["processed_log__CAN__radar__value"], dtype=float)
  st = np.asarray(log["processed_log__CAN__speed__t"])
  sv = np.asarray(log["processed_log__CAN__speed__value"], dtype=float).reshape(-1)
  if len(rt) < 100 or len(st) < 10:
    return None

  t0, t1 = max(rt[0], st[0]), min(rt[-1], st[-1])
  t = np.arange(t0 + 0.5, t1, DT)
  v_ego = np.interp(t, st, sv)
  ego_blinker, _ = decode_blinker(log, t)

  # ego odometry from wheel speed + gyro yaw (axis 2, sign flipped -> left-positive yaw)
  gt_ = np.asarray(log["processed_log__IMU__gyro__t"])
  gv_ = np.asarray(log["processed_log__IMU__gyro__value"], dtype=float)
  yaw_rate = -np.interp(t, gt_, gv_[:, 2]) if len(gt_) else np.zeros_like(t)
  yaw_rate -= np.median(yaw_rate)
  psi = np.cumsum(yaw_rate) * DT
  ex = np.cumsum(v_ego * np.cos(psi)) * DT
  ey = np.cumsum(v_ego * np.sin(psi)) * DT

  # walk radar messages, keep latest state per address, new id when NEW_TRACK
  order = np.argsort(rt, kind="stable")
  rt, rv = rt[order], rv[order]
  state = {}           # addr -> [track_id, d, y, vrel, t_last]
  next_id = 0
  frames = []
  k = 0
  for tf in t:
    while k < len(rt) and rt[k] <= tf:
      d, lat, vrel, _, _, addr, new = rv[k]
      if d >= 255 or np.isnan(d):
        state.pop(addr, None)
      else:
        if addr not in state or new:
          state[addr] = [next_id, 0, 0, 0, 0]
          next_id += 1
        state[addr][1:] = [d, -lat, vrel, rt[k]]   # comma2k19 processed radar: + = left (checked against video)
      k += 1
    frames.append([(s[0], s[1], s[2], s[3]) for s in state.values() if tf - s[4] < TRACK_TIMEOUT])

  # Re-express every target relative to the lane, approximated by where we actually drove next (an
  # "oracle" stand-in for the model's lane lines, which openpilot has live). Drop frames without enough future.
  n_fut = int(LANE_FUTURE_S / DT)
  keep = len(t) - n_fut
  if keep < 100:
    return None
  lane_frames = []
  for i in range(keep):
    px, py = ex[i:i + n_fut], ey[i:i + n_fut]
    c, s_ = np.cos(psi[i]), np.sin(psi[i])
    out = []
    for tid, d, y_r, vrel in frames[i]:
      wx = ex[i] + c * d - s_ * (-y_r)
      wy = ey[i] + s_ * d + c * (-y_r)
      if np.hypot(px[-1] - px[0], py[-1] - py[0]) < 0.6 * d + 5.0:
        out.append((tid, d, y_r, vrel))   # we're (nearly) stopped: no future path to use, assume a straight lane
        continue
      k = int(np.argmin((px - wx) ** 2 + (py - wy) ** 2))
      k = min(max(k, 1), n_fut - 1)
      tx, ty = px[k] - px[k - 1], py[k] - py[k - 1]
      nrm = np.hypot(tx, ty)
      if nrm < 1e-3:
        out.append((tid, d, y_r, vrel))
        continue
      left = ((wx - px[k]) * (-ty) + (wy - py[k]) * tx) / nrm
      out.append((tid, d, -left, vrel))
    lane_frames.append(out)
  return Segment(name, t[:keep], v_ego[:keep], np.zeros(keep), ego_blinker[:keep], lane_frames)


def path_offset(curv, d):
  return 0.5 * curv * d * d


def ground_truth(seg: Segment):
  """Return list of (track_id, t_outside_last, t_cross_line, t_inside) for real cut-ins."""
  hist = {}
  for i, fr in enumerate(seg.frames):
    for tid, d, y, vrel in fr:
      hist.setdefault(tid, []).append((i, d, y - path_offset(seg.curvature[i], d)))
  events = []
  for tid, rows in hist.items():
    idx = np.array([r[0] for r in rows])
    d = np.array([r[1] for r in rows])
    y = np.abs(np.array([r[2] for r in rows]))
    ok = (d > 2) & (d < GT_MAX_D)
    inside = ok & (y < INSIDE_Y)
    outside = ok & (y > OUTSIDE_Y)
    hold_n = int(GT_INSIDE_HOLD_S / DT)
    for j in np.where(inside)[0]:
      if j + hold_n > len(inside) or not inside[j:j + hold_n].all():
        continue
      prev_out = np.where(outside[:j])[0]
      if len(prev_out) == 0:
        break
      jo = prev_out[-1]
      if (idx[j] - idx[jo]) * DT > GT_MAX_CROSS_S:
        break
      if (idx[j] - idx[jo]) * DT < GT_MIN_CROSS_S:
        break   # faster than any car can move sideways: radar re-used a track slot for a different car
      # exclude ego lane changes: our blinker on around the event or everything shifting
      i0, i1 = idx[jo], idx[j]
      lo, hi = max(0, i0 - int(3 / DT)), min(len(seg.t), i1 + int(3 / DT))
      if seg.ego_blinker[lo:hi].any():
        break
      jc = jo + np.argmax(y[jo:j + 1] < 1.8)   # radar near corner crosses our lane line
      events.append((tid, seg.t[idx[jo]], seg.t[idx[jc]], seg.t[idx[j]]))
      break
  return events


T_FOLLOW = 1.45         # standard personality
COMFORT_BRAKE = 2.5
STOP_DISTANCE = 6.0


def obstacle(d, v_lead):
  return d + v_lead ** 2 / (2 * COMFORT_BRAKE)


def safe_distance(v_ego):
  return v_ego ** 2 / (2 * COMFORT_BRAKE) + T_FOLLOW * v_ego + STOP_DISTANCE


def extra_brake_deficit(seg, i, vl):
  """Meters by which the virtual lead pulls the MPC's target closer than both 'safe' and the real lead (0 = no braking)."""
  v = float(seg.v_ego[i])
  obs_v = obstacle(vl.dRel, vl.vLead)
  real = [obstacle(d, vr + v) for _, d, y, vr in seg.frames[i] if abs(y) < 1.0 and 2 < d < 150]
  limit = min([safe_distance(v)] + real)
  return max(0.0, limit - obs_v)


def run_predictor(seg: Segment):
  pred = CutInPredictor()
  out = []
  for i, fr in enumerate(seg.frames):
    v = float(seg.v_ego[i])
    targets = [TargetObs(target_id=int(tid), d_rel=float(d), y=float(y), v_lead=float(vrel) + v, source="radar")
               for tid, d, y, vrel in fr]
    c = float(seg.curvature[i])
    res = pred.update(v, targets, path_y=lambda x, c=c: path_offset(c, x), ego_blinker=bool(seg.ego_blinker[i]))
    deficit = extra_brake_deficit(seg, i, res.virtual_lead) if res.virtual_lead is not None else 0.0
    out.append((res.state, res.target_id, res.d_rel, res.yield_accel, deficit))
  return out


def episodes(seg, out):
  """Contiguous reaction runs (PREDICTED or COMMITTED) per target ->
  [target_id, t_start, t_end, d_rel_start, max_mpc_deficit, min_yield_accel, reached_committed]."""
  eps, cur = [], None
  for i, (st, tid, d, ya, deficit) in enumerate(out):
    if st in (CutInState.COMMITTED, CutInState.PREDICTED):
      if cur is None or cur[0] != tid:
        if cur is not None:
          eps.append(cur)
        cur = [tid, seg.t[i], seg.t[i], d, deficit, ya, st == CutInState.COMMITTED]
      else:
        cur[2] = seg.t[i]
        cur[4] = max(cur[4], deficit)
        cur[5] = min(cur[5], ya)
        cur[6] = cur[6] or st == CutInState.COMMITTED
    elif cur is not None:
      eps.append(cur)
      cur = None
  if cur is not None:
    eps.append(cur)
  return eps


def evaluate(segments, verbose=False):
  total_s = 0.0
  gt_all, hits, lead_vs_inside, lead_vs_cross, fps = 0, 0, [], [], []
  missed = []
  partial = 0
  near_gt = near_hit = 0
  for seg in segments:
    total_s += seg.t[-1] - seg.t[0]
    gts = ground_truth(seg)
    out = run_predictor(seg)
    eps = episodes(seg, out)
    gt_ids = {g[0]: g for g in gts}
    gt_all += len(gts)
    for tid, t_out, t_cross, t_in in gts:
      starts = [e[1] for e in eps if e[0] == tid and t_out - 1.0 <= e[1] <= t_in + 0.5]
      if starts:
        hits += 1
        lead_vs_inside.append(t_in - min(starts))
        lead_vs_cross.append(t_cross - min(starts))
      else:
        missed.append((seg.name, tid, t_out, t_in))
      i_in = int(round((t_in - seg.t[0]) / DT))
      d_in = next((f[1] for f in seg.frames[min(i_in, len(seg.frames) - 1)] if f[0] == tid), 99.0)
      if d_in <= 55.0:
        near_gt += 1
        near_hit += 1 if starts else 0
    seen_events = []
    for tid, ts, te, d, deficit, ya, committed in eps:
      g = gt_ids.get(tid)
      if g is not None and g[1] - 1.0 <= ts <= g[3] + 0.5:
        continue
      # one car often gives 2 radar tracks: count overlapping episodes at the same distance once
      if any(abs(ts - t2) < 1.5 and abs(d - d2) < 4.0 for t2, d2 in seen_events):
        continue
      seen_events.append((ts, d))
      # partial intrusion: its near side got >= 0.3 m over our line within 4 s (reacting is fine, humans do too)
      i0 = int(round((ts - seg.t[0]) / DT))
      ys = [abs(f[2]) for j in range(i0, min(len(seg.frames), i0 + int(4 / DT))) for f in seg.frames[j] if f[0] == tid]
      if ys and min(ys) < 1.5:
        partial += 1
        continue
      i = int(round((ts - seg.t[0]) / DT))
      y0 = next((abs(f[2] - path_offset(seg.curvature[i], f[1])) for f in seg.frames[i] if f[0] == tid), 9.0)
      fps.append((seg.name, tid, round(ts - seg.t[0], 2), round(te - ts, 2), round(d, 1), round(y0, 2), round(deficit, 1),
                  round(ya, 2), committed))
  hours = total_s / 3600
  res = {
    "hours": round(hours, 3),
    "gt_cut_ins": gt_all,
    "caught": hits,
    "gt_within_55m": near_gt,
    "recall_within_55m": round(near_hit / near_gt, 3) if near_gt else None,
    "recall": round(hits / gt_all, 3) if gt_all else None,
    "median_lead_vs_fully_in_s": round(float(np.median(lead_vs_inside)), 2) if lead_vs_inside else None,
    "median_lead_vs_line_cross_s": round(float(np.median(lead_vs_cross)), 2) if lead_vs_cross else None,
    "partial_intrusions_reacted": partial,
    "false_episodes": len(fps),
    "false_per_hour": round(len(fps) / hours, 1) if hours else None,
    # a car still clearly outside our lane when we reacted, that then never came in: these would brake for nothing
    "false_lift_per_hour": round(sum(1 for f in fps if f[7] < -0.5) / hours, 1) if hours else None,
    # what matters: false episodes that would actually make the planner brake (>2 m inside the safe gap)
    "false_braking_per_hour": round(sum(1 for f in fps if f[6] > 2.0) / hours, 1) if hours else None,
    "false_hard_braking_per_hour": round(sum(1 for f in fps if f[6] > 10.0) / hours, 1) if hours else None,
  }
  if verbose:
    res["false_examples"] = sorted(fps, key=lambda f: -f[6])[:15]
    res["missed_examples"] = missed[:15]
  return res


def load_all(data_dir):
  segs = []
  for f in sorted(glob.glob(f"{data_dir}/*.parquet")):
    tab = pq.read_table(f, columns=["segment_id", "log"])
    names = tab.column("segment_id").to_pylist()
    for i, name in enumerate(names):
      s = load_segment(name, tab.column("log")[i].as_py())
      if s is not None:
        segs.append(s)
  return segs


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("data_dir")
  ap.add_argument("--cache", default=f"{DATA}/segments.pkl")
  args = ap.parse_args()
  import os
  import pickle
  if os.path.exists(args.cache):
    segments = pickle.load(open(args.cache, "rb"))
  else:
    segments = load_all(args.data_dir)
    pickle.dump(segments, open(args.cache, "wb"))
  print(f"loaded {len(segments)} segments; predictor thresholds: TTE_COMMIT={cip.TTE_COMMIT} MIN_TOWARD={cip.MIN_TOWARD_SPEED}")
  print(json.dumps(evaluate(segments, verbose=True), indent=1))
