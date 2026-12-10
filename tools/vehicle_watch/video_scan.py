#!/usr/bin/env python3
"""
Vehicle Watch on a recording (desktop, TEST ONLY). Camera only, no radar.

Runs the same detector, tracker and turn-signal reader that sunnypilot's vehicle_watchd runs, on a road-camera
recording (comma fcamera.hevc, or any 20 fps road video), and writes:
  - an annotated video: a box around every vehicle, its distance and side offset, BLINK L/R when a turn signal is seen,
    and MOVING IN when its side offset shrinks toward our lane (what Merge Assist reacts to)
  - a JSON file with every turn signal and every "moving in" moment

It never touches a car. The camera's mount angle is found from the lane lines (or pass --rpy from the drive's
liveCalibration). Distances assume a flat road and a 1.22 m camera height (--height).

  pip install numpy opencv-python onnxruntime
  curl -L -o yolox_nano.onnx https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx
  python video_scan.py fcamera.hevc --model yolox_nano.onnx --out scan.mp4 --json scan.json
"""
import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root, for openpilot.*
from openpilot.sunnypilot.selfdrive.vehicle_watch.detector import VehicleDetector
from openpilot.sunnypilot.selfdrive.vehicle_watch.tracker import CameraModel, VehicleTracker, rot_from_euler, _DEVICE_FROM_VIEW

FOCAL_BY_SIZE = {(1928, 1208): 2648.0, (1344, 760): 1141.5, (1164, 874): 910.0, (2688, 1520): 2283.0}
MOVING_IN_SPEED = 0.4      # m/s toward our lane, from the change of direction (same check Merge Assist uses)


def probe(path):
  out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                        "-of", "csv=p=0", path], capture_output=True, text=True, check=True).stdout.strip()
  w, h = (int(v) for v in out.split(",")[:2])
  return w, h


def frames(path, w, h):
  p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "nv12", "-"], stdout=subprocess.PIPE)
  n = w * h * 3 // 2
  try:
    while True:
      b = p.stdout.read(n)
      if len(b) < n:
        return
      a = np.frombuffer(b, np.uint8)
      yield a[:w * h].reshape(h, w), a[w * h:].reshape(h // 2, w // 2, 2)
  finally:
    p.kill()


def lane_vanishing_point(y_frames, w, h):
  """Where the painted lane lines meet: gives the camera's pitch and yaw."""
  pts = []
  clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
  v_lo, v_hi = int(h * 0.42), int(h * 0.72)
  for yp in y_frames:
    edges = cv2.Canny(cv2.GaussianBlur(clahe.apply(yp[v_lo:v_hi]), (5, 5), 0), 40, 110)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 40, minLineLength=40, maxLineGap=15)
    if lines is None:
      continue
    left, right = [], []
    for x1, y1, x2, y2 in lines.reshape(-1, 4).astype(float):
      if x2 != x1 and 0.3 < abs((y2 - y1) / (x2 - x1)) < 2.5:
        (left if (y2 - y1) / (x2 - x1) < 0 else right).append((x1, y1 + v_lo, x2, y2 + v_lo))
    for (x1, y1, x2, y2), (x3, y3, x4, y4) in itertools.product(left, right):
      den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
      if abs(den) > 1e-6:
        px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / den
        py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / den
        if 0.3 * w < px < 0.7 * w and 0.3 * h < py < 0.6 * h:
          pts.append((px, py))
  if len(pts) < 20:
    return None
  return float(np.median([p[0] for p in pts])), float(np.median([p[1] for p in pts]))


def rpy_from_vp(u, v, w, h, f):
  def proj(p, yw):
    vv = _DEVICE_FROM_VIEW.T @ rot_from_euler(0, p, yw) @ np.array([1000., 0, 0])
    return f * vv[0] / vv[2] + w / 2, f * vv[1] / vv[2] + h / 2
  best = min(((proj(p, yw)[0] - u) ** 2 + (proj(p, yw)[1] - v) ** 2, p, yw)
             for p in np.arange(-0.1, 0.1001, 0.002) for yw in np.arange(-0.1, 0.1001, 0.002))
  return (0.0, float(best[1]), float(best[2]))


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("video")
  ap.add_argument("--model", required=True, help="yolox_nano.onnx (see top of this file)")
  ap.add_argument("--out", default="vehicle_watch_scan.mp4")
  ap.add_argument("--json", default="vehicle_watch_scan.json")
  ap.add_argument("--rpy", help="roll,pitch,yaw from liveCalibration (radians); default: found from the lane lines")
  ap.add_argument("--height", type=float, default=1.22, help="camera height above the road, m")
  ap.add_argument("--focal", type=float, help="focal length in pixels (default: known comma cameras by picture size)")
  ap.add_argument("--speed", type=float, default=29.0, help="our speed in m/s, for the vehicles' speeds (default 29 = 65 mph)")
  ap.add_argument("--fps", type=float, default=20.0)
  args = ap.parse_args()

  w, h = probe(args.video)
  focal = args.focal or FOCAL_BY_SIZE.get((w, h))
  if focal is None:
    sys.exit(f"unknown camera {w}x{h}: pass --focal")
  if args.rpy:
    rpy = tuple(float(x) for x in args.rpy.split(","))
  else:
    sample = [yp.copy() for i, (yp, _) in enumerate(frames(args.video, w, h)) if i % 15 == 0][:80]
    vp = lane_vanishing_point(sample, w, h)
    rpy = rpy_from_vp(*vp, w, h, focal) if vp else (0.0, 0.0, 0.0)
    print(f"camera mount from lane lines: vanishing point {vp}, pitch {rpy[1]:+.3f}, yaw {rpy[2]:+.3f} rad")

  cam = CameraModel(w, h, focal, rpy, args.height)
  det = VehicleDetector.from_onnx(args.model)
  trk = VehicleTracker(cam)
  writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
  events, active = [], {}
  boxes = []
  for i, (yp, uvp) in enumerate(frames(args.video, w, h)):
    t = i / args.fps
    fresh = i % 2 == 0
    if fresh:
      boxes = [(d.x0, d.y0, d.x1, d.y1) for d in det.detect(yp, uvp, cam.horizon_row())]
    vehicles = trk.update(t, boxes, args.speed, yp, uvp, new_boxes=fresh)
    bgr = cv2.cvtColor(np.vstack([yp, uvp.reshape(h // 2, w)]), cv2.COLOR_YUV2BGR_NV12)
    for v in vehicles:
      off_right = -v.y_rel
      toward = (1. if off_right > 0 else -1.) * v.lat_speed           # m/s toward our lane, from direction only
      moving_in = abs(off_right) > 1.3 and toward > MOVING_IN_SPEED and v.d_rel < 40.
      colour = (0, 0, 255) if moving_in else (0, 200, 255) if v.signal else (200, 200, 200)
      x0, y0, x1, y1 = (int(c) for c in v.box)
      cv2.rectangle(bgr, (x0, y0), (x1, y1), colour, 2, cv2.LINE_AA)
      label = f"{v.d_rel:.0f}m {off_right:+.1f}m"
      if v.signal:
        label += " BLINK " + ("L" if v.signal < 0 else "R")
      if moving_in:
        label += " MOVING IN"
      cv2.putText(bgr, label, (x0, max(12, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
      cv2.putText(bgr, label, (x0, max(12, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
      for kind, on in (("signal", v.signal != 0), ("moving_in", moving_in)):
        key = (v.vid, kind)
        if on and key not in active:
          active[key] = len(events)
          events.append({"kind": kind, "vehicle": v.vid, "start_s": round(t, 2), "end_s": round(t, 2), "dist_m": round(v.d_rel, 1),
                         "side_m": round(off_right, 2), "signal": "left" if v.signal < 0 else "right" if v.signal > 0 else None})
        elif on:
          events[active[key]]["end_s"] = round(t, 2)
        elif key in active:
          del active[key]
    cv2.putText(bgr, f"t={t:5.1f}s  Vehicle Watch (camera only, test)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    writer.write(bgr)
  writer.release()
  camera = {"width": w, "height": h, "focal": focal, "rpy": rpy, "height_m": args.height}
  Path(args.json).write_text(json.dumps({"video": args.video, "camera": camera, "events": events}, indent=1))
  n_signal = sum(e["kind"] == "signal" for e in events)
  n_moving = sum(e["kind"] == "moving_in" for e in events)
  print(f"wrote {args.out} and {args.json}: {n_signal} turn signals, {n_moving} vehicles moving in")


if __name__ == "__main__":
  main()
