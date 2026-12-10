#!/usr/bin/env python3
"""
Stage 2 (fast): camera detections -> VisionTracker -> CutInPredictor, scored against a camera-only answer key.

Lane reference: where our car drove over the next 5 s (wheel speed + gyro), standing in for the model's
lane lines that the comma has live. The answer key uses only the camera tracks' own future positions.
Usage: evaluate.py DIR [DIR ...]
"""
import glob, json, pickle, sys
import numpy as np

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[4]))
from openpilot.sunnypilot.selfdrive.controls.lib.cut_in import cut_in_predictor as cip  # noqa: E402
from openpilot.sunnypilot.selfdrive.controls.lib.cut_in.cut_in_predictor import CutInPredictor, CutInState, TargetObs  # noqa: E402
from openpilot.sunnypilot.selfdrive.controls.lib.cut_in.vision_tracker import CameraModel, VisionTracker  # noqa: E402

W, H, F = 1164, 874, 910.0
LANE_FUTURE_S = 5.0
OUTSIDE_Y = 2.4      # near side this far from our path = clearly in the next lane
INSIDE_Y = 0.3       # near side this close (box straddles our path) = in our lane
GT_MIN_S, GT_MAX_S, GT_HOLD_S, GT_MAX_D = 0.6, 7.0, 1.0, 55.0
T_FOLLOW, COMFORT_BRAKE, STOP_DISTANCE = 1.45, 2.5, 6.0


def odometry(seg):
  t = seg['t']
  dt = np.diff(t, prepend=t[0])
  psi = np.cumsum(seg['yaw_rate'] * dt)
  ex = np.cumsum(seg['v_ego'] * np.cos(psi) * dt)
  ey = np.cumsum(seg['v_ego'] * np.sin(psi) * dt)
  return psi, ex, ey


def lateral_fn_factory(i, t, psi, ex, ey):
  """(x_cam, y_right) in the car frame now -> y_right relative to our future path."""
  j1 = np.searchsorted(t, t[i] + LANE_FUTURE_S)
  px, py = ex[i:j1], ey[i:j1]
  c, s = np.cos(psi[i]), np.sin(psi[i])
  path_len = np.hypot(px[-1] - px[0], py[-1] - py[0]) if len(px) > 1 else 0.0

  def fn(x, y_r):
    if path_len < 0.6 * x + 5.0 or len(px) < 3:
      return y_r                                  # nearly stopped: assume a straight lane
    wx, wy = ex[i] + c * x + s * y_r, ey[i] + s * x - c * y_r
    k = int(np.argmin((px - wx) ** 2 + (py - wy) ** 2))
    k = min(max(k, 1), len(px) - 1)
    tx, ty = px[k] - px[k - 1], py[k] - py[k - 1]
    n = np.hypot(tx, ty)
    if n < 1e-3:
      return y_r
    left = ((wx - px[k]) * (-ty) + (wy - py[k]) * tx) / n
    return -left
  return fn, (t[-1] - t[i]) >= LANE_FUTURE_S


def track_segment(seg):
  """Camera tracker + lane transform (independent of predictor settings, so cache it)."""
  if '_tracked' in seg:
    return seg['_tracked']
  cam = CameraModel(W, H, F, tuple(seg['rpy']))
  trk = VisionTracker(cam)
  psi, ex, ey = odometry(seg)
  t = seg['t']
  out = []
  for i in range(len(t)):
    fn, ok = lateral_fn_factory(i, t, psi, ex, ey)
    if not ok:
      break
    boxes = [tuple(b) for b in seg['boxes'][i]]
    lights = [tuple(x) for x in seg['lights'][i]]
    tg = trk.update(float(t[i]), boxes, float(seg['v_ego'][i]), light_scores=lights, lateral_fn=fn)
    out.append((float(t[i]), float(seg['v_ego'][i]), tg))
  seg['_tracked'] = out
  return out


def run_segment(seg):
  pred = CutInPredictor()
  rows = []       # per frame: (t, v_ego, [targets], result)
  for i, (t, v, tg) in enumerate(track_segment(seg)):
    tg2 = [TargetObs(**{**vars(o), "half_width": None}) for o in tg]    # fresh copies; predictor applies its own edge offset
    res = pred.update(v, tg2, path_y=None, ego_blinker=bool(seg['ego_blinker'][i]))
    rows.append((t, v, tg2, res))
  return rows


def ground_truth(rows, ego_blinker):
  hist = {}
  for i, (t, v, tg, _) in enumerate(rows):
    for o in tg:
      hist.setdefault(o.target_id, []).append((i, o.d_rel, o.y))
  ev = []
  for tid, h in hist.items():
    idx = np.array([r[0] for r in h])
    d = np.array([r[1] for r in h])
    y = np.abs(np.array([r[2] for r in h]))
    ok = (d > 2) & (d < GT_MAX_D)
    inside, outside = ok & (y < INSIDE_Y), ok & (y > OUTSIDE_Y)
    hold = int(GT_HOLD_S * 20)
    for j in np.where(inside)[0]:
      if j + hold > len(inside) or not inside[j:j + hold].all():
        continue
      prev = np.where(outside[:j])[0]
      if len(prev) == 0:
        break
      jo = prev[-1]
      dur = rows[idx[j]][0] - rows[idx[jo]][0]
      if not (GT_MIN_S <= dur <= GT_MAX_S):
        break
      lo, hi = max(0, idx[jo] - 60), min(len(rows), idx[j] + 60)
      if ego_blinker[lo:hi].any():
        break     # our own lane change
      jc = jo + int(np.argmax(y[jo:j + 1] < 1.8))
      ev.append((tid, rows[idx[jo]][0], rows[idx[jc]][0], rows[idx[j]][0], float(d[j])))
      break
  return ev, hist


def deficit(v_ego, vl, tg):
  obs = vl.dRel + vl.vLead ** 2 / (2 * COMFORT_BRAKE)
  real = [o.d_rel + o.v_lead ** 2 / (2 * COMFORT_BRAKE) for o in tg if abs(o.y) < INSIDE_Y and 2 < o.d_rel < 150]
  safe = v_ego ** 2 / (2 * COMFORT_BRAKE) + T_FOLLOW * v_ego + STOP_DISTANCE
  return max(0.0, min([safe] + real) - obs)


def episodes(rows):
  eps, cur = [], None
  for t, v, tg, r in rows:
    if r.state in (CutInState.PREDICTED, CutInState.COMMITTED):
      df = deficit(v, r.virtual_lead, tg) if r.virtual_lead is not None else 0.0
      if cur is None or cur['tid'] != r.target_id:
        if cur:
          eps.append(cur)
        cur = dict(tid=r.target_id, ts=t, te=t, d=r.d_rel, deficit=df, ya=r.yield_accel, committed=r.state == CutInState.COMMITTED,
                   blink=r.blinker_prob)
      else:
        cur.update(te=t, deficit=max(cur['deficit'], df), ya=min(cur['ya'], r.yield_accel),
                   committed=cur['committed'] or r.state == CutInState.COMMITTED, blink=max(cur['blink'], r.blinker_prob))
    elif cur:
      eps.append(cur)
      cur = None
  if cur:
    eps.append(cur)
  return eps


def evaluate(segs, verbose=False):
  secs = 0.0
  gt_n = hit = partial = 0
  leads_in, leads_cross, fps, missed = [], [], [], []
  blink_on_hits = 0
  for seg in segs:
    rows = run_segment(seg)
    if not rows:
      continue
    secs += rows[-1][0] - rows[0][0]
    gts, hist = ground_truth(rows, seg['ego_blinker'])
    eps = episodes(rows)
    gt_ids = {g[0]: g for g in gts}
    for tid, t_out, t_cross, t_in, d_in in gts:
      gt_n += 1
      st = [e for e in eps if e['tid'] == tid and t_out - 1.0 <= e['ts'] <= t_in + 0.5]
      if st:
        hit += 1
        leads_in.append(t_in - min(e['ts'] for e in st))
        leads_cross.append(t_cross - min(e['ts'] for e in st))
        blink_on_hits += any(e['blink'] >= cip.BLINKER_ON for e in st)
      else:
        missed.append((seg['name'], tid, round(t_out - rows[0][0], 2), round(t_in - t_out, 2), round(d_in, 1)))
    seen = []
    for e in eps:
      g = gt_ids.get(e['tid'])
      if g and g[1] - 1.0 <= e['ts'] <= g[3] + 0.5:
        continue
      if any(abs(e['ts'] - t2) < 1.5 and abs(e['d'] - d2) < 4 for t2, d2 in seen):
        continue
      seen.append((e['ts'], e['d']))
      h = hist.get(e['tid'], [])
      i0 = next((k for k, (t, *_r) in enumerate(rows) if t >= e['ts']), 0)
      ys = [abs(y) for (i, d, y) in h if i0 <= i < i0 + 80]
      if ys and min(ys) < 1.5:
        partial += 1
        continue
      fps.append((seg['name'], e['tid'], round(e['ts'] - rows[0][0], 2), round(e['d'], 1), round(e['deficit'], 1), round(e['ya'], 2)))
  hours = secs / 3600
  r = dict(hours=round(hours, 2), gt_cut_ins=gt_n, caught=hit, recall=round(hit / gt_n, 3) if gt_n else None,
           median_lead_vs_fully_in_s=round(float(np.median(leads_in)), 2) if leads_in else None,
           median_lead_vs_line_cross_s=round(float(np.median(leads_cross)), 2) if leads_cross else None,
           caught_with_blinker=blink_on_hits, partial_intrusions_reacted=partial,
           false_lift_per_hour=round(sum(f[5] < -0.5 for f in fps) / hours, 1) if hours else None,
           false_braking_per_hour=round(sum(f[4] > 2.0 for f in fps) / hours, 1) if hours else None,
           false_hard_braking_per_hour=round(sum(f[4] > 10.0 for f in fps) / hours, 1) if hours else None)
  if verbose:
    r['false_examples'] = sorted(fps, key=lambda f: (-f[4], f[5]))[:10]
    r['missed_examples'] = missed[:10]
  return r


def load(dirs):
  """Loads stage-1 pickles; tracker output is cached next to them (tracked/*.pkl) on first use."""
  import os
  segs = []
  for d in dirs:
    os.makedirs(f"{d}/tracked", exist_ok=True)
    for f in sorted(glob.glob(f"{d}/*.pkl")):
      seg = pickle.load(open(f, 'rb'))
      cache = f"{d}/tracked/{os.path.basename(f)}"
      if os.path.exists(cache):
        seg['_tracked'] = pickle.load(open(cache, 'rb'))
      else:
        pickle.dump(track_segment(seg), open(cache, 'wb'))
      segs.append(seg)
  return segs


if __name__ == '__main__':
  segs = load(sys.argv[1:])
  print(len(segs), 'segments')
  print(json.dumps(evaluate(segs, verbose=True), indent=1, default=str))
