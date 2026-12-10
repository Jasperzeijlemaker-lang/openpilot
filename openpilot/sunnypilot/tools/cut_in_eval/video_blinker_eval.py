import io, json, sys, subprocess, numpy as np, collections
from concurrent.futures import ThreadPoolExecutor
from remotezip import RemoteZip
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[4]))
from openpilot.sunnypilot.selfdrive.controls.lib.cut_in.blinker_detector import BlinkerDetector, light_scores_nv12
from openpilot.sunnypilot.selfdrive.controls.lib.cut_in.projection import vehicle_box
import os
DATA = os.environ.get("CUT_IN_DATA", os.path.expanduser("~/cut_in_data"))
URL = "https://huggingface.co/datasets/commaai/comma2k19/resolve/main/raw_data/Chunk_6.zip"
W, H, F = 1164, 874, 910.0           # EON road camera
EDGE_TO_CENTER = 0.75
RPY = [0.0, 0.03, 0.026]       # this dashcam's mount, from the lane vanishing point (openpilot gets it from liveCalibration)
VD = f"{DATA}/video"
CROPS = []

def fetch(seg):
  key = seg.replace('/', '_').replace('|', '_')
  with RemoteZip(URL) as z:
    open(f"{VD}/{key}.hevc", "wb").write(z.read(seg + "/video.hevc"))
    ft = np.load(io.BytesIO(z.read(seg + "/global_pose/frame_times")))
    rt = np.load(io.BytesIO(z.read(seg + "/processed_log/CAN/radar/t")))
    rv = np.load(io.BytesIO(z.read(seg + "/processed_log/CAN/radar/value")))
  return seg, key, ft, rt, rv

def radar_at_frames(ft, rt, rv):
  """Same id assignment as c2k19_replay.load_segment; returns per frame {tid: (d, y_right)}."""
  order = np.argsort(rt, kind="stable"); rt, rv = rt[order], rv[order]
  state, nid, k, out = {}, 0, 0, []
  for tf in ft:
    while k < len(rt) and rt[k] <= tf:
      d, lat, vrel, _, _, addr, new = rv[k]
      if d >= 255 or np.isnan(d): state.pop(addr, None)
      else:
        if addr not in state or new: state[addr] = [nid, 0, 0, 0]; nid += 1
        state[addr][1:] = [d, -lat, rt[k]]
      k += 1
    out.append({s[0]: (s[1], s[2]) for s in state.values() if tf - s[3] < 0.25})
  return out

def frames(path):
  p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "nv12", "-"], stdout=subprocess.PIPE)
  n = W * H * 3 // 2
  while True:
    b = p.stdout.read(n)
    if len(b) < n: break
    a = np.frombuffer(b, np.uint8)
    yield a[:W * H].reshape(H, W), a[W * H:].reshape(H // 2, W // 2, 2)

def box_for(pos):
  d, y = pos
  yc = y + np.sign(y) * EDGE_TO_CENTER
  return vehicle_box(d, yc, RPY, W, H, focal=F)

def process(item, windows, debug_frames=()):
  seg, key, ft, rt, rv = item
  rad = radar_at_frames(ft, rt, rv)
  dets = {i: BlinkerDetector() for i in range(len(windows))}
  dbg = []
  crops = {}
  for fi, (yp, uvp) in enumerate(frames(f"{VD}/{key}.hevc")):
    if fi >= len(ft): break
    t = ft[fi]
    for wi, w in enumerate(windows):
      if w["t_end"] - 2.5 <= t <= w["t_end"] and w["tid"] in rad[fi]:
        b = box_for(rad[fi][w["tid"]])
        if b is None: continue
        l, r = light_scores_nv12(yp, uvp, b)
        dets[wi].add_sample(0, t, l, r)
        x0, y0, x1, y1 = b
        crops.setdefault(wi, []).append((t, yp[y0:y1, x0:x1].copy(), uvp[y0 // 2:y1 // 2, x0 // 2:x1 // 2].copy()))
        if debug_frames == "all_end" and abs(t - (w["t_end"] - 1.0)) < 0.026:
          dbg.append((fi, wi, b, yp.copy()))
  res = []
  for wi, w in enumerate(windows):
    est = dets[wi].estimate(0)
    n = len(dets[wi]._hist.get(0).t) if 0 in dets[wi]._hist else 0
    toward = est.left if w["side"] > 0 else est.right
    away = est.right if w["side"] > 0 else est.left
    res.append(dict(w, toward=toward, away=away, hazard=est.hazard, n=n))
    if wi in crops:
      CROPS.append((dict(w), crops[wi]))
  return res, dbg

if __name__ == "__main__":
  wins = json.load(open("video_windows.json"))
  per_seg = collections.defaultdict(list)
  for kind in ("events", "controls"):
    for w in wins[kind]:
      per_seg[w["seg"]].append(dict(w, kind=kind))
  max_segs = int(sys.argv[1]) if len(sys.argv) > 1 else 40
  ranked = sorted(per_seg, key=lambda s: -sum(1 for w in per_seg[s] if w["kind"] == "events"))[:max_segs]
  results = []
  with ThreadPoolExecutor(3) as ex:
    for item in ex.map(fetch, ranked):
      r, _ = process(item, per_seg[item[0]])
      results += r
      import os; os.remove(f"{VD}/{item[1]}.hevc")
      print(item[0], len(r), flush=True)
  json.dump(results, open("video_results.json", "w"))
  import pickle
  pickle.dump(CROPS, open(f"{VD}/crops.pkl", "wb"))
