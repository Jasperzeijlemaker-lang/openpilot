#!/usr/bin/env python3
"""
Stage 1 (slow): comma2k19 video -> camera detections + tail-light scores per frame. Camera only.
Also keeps ego speed, gyro yaw rate and our own turn signal (car's own sensors, not radar).
Usage: extract.py CHUNK N_SEGMENTS OUT_DIR
"""
import io, json, os, pickle, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from remotezip import RemoteZip

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[4]))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from openpilot.sunnypilot.selfdrive.controls.lib.cut_in.vision_detector import VehicleDetector  # noqa: E402
from openpilot.sunnypilot.selfdrive.controls.lib.cut_in.blinker_detector import light_scores_nv12  # noqa: E402
from openpilot.sunnypilot.selfdrive.controls.lib.cut_in.vision_tracker import CameraModel  # noqa: E402
import calib  # noqa: E402

W, H, F = 1164, 874, 910.0
MODEL = os.environ.get('CUT_IN_DETECTOR', os.path.expanduser('~/cut_in_data/yolox_nano.onnx'))
DET_EVERY = 2   # detect at 10 Hz, measure lights at 20 Hz on the latest boxes


def url(chunk):
  return f"https://huggingface.co/datasets/commaai/comma2k19/resolve/main/raw_data/{chunk}.zip"


def fetch(chunk, seg, tmp):
  with RemoteZip(url(chunk)) as z:
    vid = f"{tmp}/{seg.replace('/', '_').replace('|', '_')}.hevc"
    open(vid, 'wb').write(z.read(seg + '/video.hevc'))
    rd = lambda rel: np.load(io.BytesIO(z.read(f"{seg}/{rel}")), allow_pickle=True)  # noqa: E731
    log = dict(ft=rd('global_pose/frame_times'), st=rd('processed_log/CAN/speed/t'), sv=rd('processed_log/CAN/speed/value'),
               gt=rd('processed_log/IMU/gyro/t'), gv=rd('processed_log/IMU/gyro/value'),
               ca=rd('processed_log/CAN/raw_can/address'), cs=rd('processed_log/CAN/raw_can/src'),
               ct=rd('processed_log/CAN/raw_can/t'), cd=rd('processed_log/CAN/raw_can/data'))
  return seg, vid, log


def frames(path):
  p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "nv12", "-"], stdout=subprocess.PIPE)
  n = W * H * 3 // 2
  try:
    while True:
      b = p.stdout.read(n)
      if len(b) < n:
        break
      a = np.frombuffer(b, np.uint8)
      yield a[:W * H].reshape(H, W), a[W * H:].reshape(H // 2, W // 2, 2)
  finally:
    p.kill()


def ego_blinker(log, t):
  idx = np.where((log['ca'] == 1556) & (log['cs'] == 0))[0]   # Toyota BLINKERS_STATE
  if len(idx) == 0:
    return np.zeros(len(t), bool)
  vals = np.array([(bytes(log['cd'][i])[3] >> 4) & 3 for i in idx])
  on = (vals == 1) | (vals == 2)
  j = np.searchsorted(log['ct'][idx], t, side='right') - 1
  return np.where(j >= 0, on[np.clip(j, 0, None)], False)


def process(seg, vid, log, rpy, det):
  cam = CameraModel(W, H, F, rpy)
  hz = cam.horizon_row()
  ft = log['ft']
  out_t, out_boxes, out_lights = [], [], []
  boxes = []
  for fi, (yp, uvp) in enumerate(frames(vid)):
    if fi >= len(ft):
      break
    if fi % DET_EVERY == 0:
      boxes = [(d.x0, d.y0, d.x1, d.y1) for d in det.detect(yp, uvp, hz)]
    lights = []
    for b in boxes:
      x0, y0, x1, y1 = [int(np.clip(v, 0, lim)) & ~1 for v, lim in zip(b, (W, H, W, H), strict=True)]
      lights.append(light_scores_nv12(yp, uvp, (x0, y0, x1, y1)) if x1 - x0 >= 6 and y1 - y0 >= 4 else (0.0, 0.0))
    out_t.append(float(ft[fi]))
    out_boxes.append(np.array(boxes, np.float32).reshape(-1, 4))
    out_lights.append(np.array(lights, np.float32).reshape(-1, 2))
  t = np.array(out_t)
  sv = np.asarray(log['sv'], float).reshape(-1)
  yaw = -np.interp(t, log['gt'], np.asarray(log['gv'], float)[:, 2])
  return dict(name=seg, t=t, boxes=out_boxes, lights=out_lights, v_ego=np.interp(t, log['st'], sv),
              yaw_rate=yaw - np.median(yaw), ego_blinker=ego_blinker(log, t), rpy=rpy)


def calibrate(chunk, seg, tmp):
  _, vid, _ = fetch(chunk, seg, tmp)
  fr = [yp for i, (yp, _) in enumerate(frames(vid)) if i % 15 == 0]
  os.remove(vid)
  return calib.estimate(fr, W, H, F)


if __name__ == '__main__':
  chunk, n, out_dir = sys.argv[1], int(sys.argv[2]), sys.argv[3]
  os.makedirs(out_dir, exist_ok=True)
  tmp = os.path.join(os.path.dirname(os.path.abspath(out_dir)), 'video_tmp'); os.makedirs(tmp, exist_ok=True)
  with RemoteZip(url(chunk)) as z:
    segs = sorted({'/'.join(x.split('/')[:3]) for x in z.namelist() if x.count('/') >= 3})
  pick = [segs[int(i)] for i in np.linspace(0, len(segs) - 1, n)]
  # camera-only mount calibration per device (lane vanishing point), from a few segments each
  cal_path = f"{out_dir}/calib.json"
  cals = json.load(open(cal_path)) if os.path.exists(cal_path) else {}
  for dev in sorted({s.split('/')[1].split('|')[0] for s in pick}):
    if dev in cals:
      continue
    dsegs = [s for s in pick if s.split('/')[1].startswith(dev)]
    vps = [calibrate(chunk, s, tmp)[0] for s in dsegs[:: max(1, len(dsegs) // 4)][:4]]
    vps = [v for v in vps if v is not None]
    u, v = float(np.median([p[0] for p in vps])), float(np.median([p[1] for p in vps]))
    cals[dev] = dict(vp=[u, v], rpy=calib.rpy_from_vp(u, v, W, H, F))
    json.dump(cals, open(cal_path, 'w'), indent=1)
    print('calib', dev, cals[dev], flush=True)
  det = VehicleDetector.from_onnx(MODEL)
  todo = [s for s in pick if not os.path.exists(f"{out_dir}/{s.replace('/', '_').replace('|', '_')}.pkl")]
  with ThreadPoolExecutor(2) as ex:
    futs = [ex.submit(fetch, chunk, s, tmp) for s in todo[:2]]
    for k, s in enumerate(todo):
      t0 = time.time()
      seg, vid, log = futs[k].result()
      if k + 2 < len(todo):
        futs.append(ex.submit(fetch, chunk, todo[k + 2], tmp))
      dev = seg.split('/')[1].split('|')[0]
      res = process(seg, vid, log, tuple(cals[dev]['rpy']), det)
      os.remove(vid)
      pickle.dump(res, open(f"{out_dir}/{seg.replace('/', '_').replace('|', '_')}.pkl", 'wb'))
      print(f"{k + 1}/{len(todo)} {seg} {time.time() - t0:.0f}s dets/frame={np.mean([len(b) for b in res['boxes']]):.1f}", flush=True)
