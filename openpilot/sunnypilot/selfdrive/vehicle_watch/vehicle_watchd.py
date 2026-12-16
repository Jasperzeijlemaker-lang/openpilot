#!/usr/bin/env python3
"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Vehicle Watch: finds the vehicles around us with the road camera only (no radar), tracks them, reads their turn
signals, and publishes them as cameraVehiclesSP for Smart Cruise Control - Merge and Exit Watch.

narrow road camera -> YOLOX-nano vehicle boxes (~10 a second) -> VehicleTracker (distance, sideways position, speed,
turn signal) \
                                                                                    CameraFusion -> cameraVehiclesSP
wide road camera (cars close beside us) -> YOLOX-nano (~10 a second, between the narrow runs) -> VehicleTracker /

The wide camera can be turned off with the VehicleWatchWideCamera setting (takes effect on the next drive).

This process never touches speed or steering. It is optional: if it stops, Merge Assist sees no vehicles beside us
(it still has the driving model's own leads) and everything else keeps running.
"""
import hashlib
import os
import time
import urllib.request

from openpilot.common.swaglog import cloudlog

MODEL_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx"   # Apache-2.0
MODEL_SHA256 = "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d"
MODEL_PATH = "/data/media/0/vehicle_watch/yolox_nano.onnx"
DETECT_EVERY = 2        # camera frames between detector runs (20 fps camera -> 10 detections a second)
STATS_EVERY = 60.0      # s between "still running" lines
MAX_FRAME_GAP = 2       # frames; more than this missing and the tracks are thrown away
IDLE_SLEEP = 0.05
FOCAL_BY_WIDTH = {1928: 2648.0, 1344: 1141.5}   # narrow road camera: comma 3/3X (AR0231/OX03C10), comma 4 (OS04C10)
WIDE_FOCAL_BY_WIDTH = {1928: 567.0, 1344: 567.0 / 4 * 3}   # wide road camera, as common/transformations/camera.py has it
REPORT_EVERY = 1.0      # s between small-log lines for a vehicle that keeps signalling


def ensure_model(path: str = MODEL_PATH) -> str | None:
  try:
    if os.path.isfile(path):
      with open(path, "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() == MODEL_SHA256:
          return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = urllib.request.urlopen(MODEL_URL, timeout=30).read()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
      cloudlog.error("vehicle_watch: detector download did not match its checksum")
      return None
    with open(path + ".tmp", "wb") as f:
      f.write(data)
    os.replace(path + ".tmp", path)
    return path
  except Exception:
    cloudlog.exception("vehicle_watch: detector download failed")
    return None


def _onnx_runner(path: str):
  """tinygrad's ONNX runner. The device has no `onnx` package (openpilot 1.0's tinygrad reads ONNX files itself),
  so try that first. The fork 1.0 drive log showed "No module named 'onnx'" and Vehicle Watch saw nothing."""
  try:
    from tinygrad.nn.onnx import OnnxRunner   # openpilot 1.0 tinygrad: takes the file path, no onnx package
    return OnnxRunner(path)
  except ImportError:
    pass
  import onnx
  try:
    from tinygrad.frontend.onnx import OnnxRunner
  except ImportError:
    from extra.onnx import OnnxRunner   # older tinygrad layout
  return OnnxRunner(onnx.load(path))


def load_detector(path: str):
  """tinygrad (on the device) first, onnxruntime as a fallback (PC, replay)."""
  from openpilot.sunnypilot.selfdrive.vehicle_watch.detector import VehicleDetector
  try:
    from tinygrad import Tensor, TinyJit
    runner = _onnx_runner(path)

    @TinyJit
    def _run(x):
      return next(iter(runner({"images": x}).values())).realize()

    return VehicleDetector(lambda x: _run(Tensor(x)).numpy(), 416)
  except Exception:
    cloudlog.exception("vehicle_watch: tinygrad detector unavailable, trying onnxruntime")
  try:
    return VehicleDetector.from_onnx(path)
  except Exception:
    cloudlog.exception("vehicle_watch: no detector backend")
    return None


def planes_from_buf(buf):
  """Brightness plane (H, W) and colour plane (H/2, W/2, 2) of an NV12 camera buffer, as views (no big copies)."""
  import numpy as np
  data = np.frombuffer(buf.data, dtype=np.uint8)
  stride, height, width, uv_offset = int(buf.stride), int(buf.height), int(buf.width), int(buf.uv_offset)
  y = data[:stride * height].reshape(height, stride)[:, :width]
  uv = data[uv_offset:uv_offset + stride * (height // 2)].reshape(height // 2, stride)[:, :width]
  return y, uv.reshape(height // 2, width // 2, 2)


def fill_message(msg, vehicles, frame_id: int, detector_ok: bool) -> None:
  cv = msg.cameraVehiclesSP
  cv.frameId = frame_id
  cv.detectorOk = detector_ok
  cv.bearingSpeeds = True
  out = cv.init('vehicles', len(vehicles))
  for o, v in zip(out, vehicles, strict=True):
    o.id = int(v.vid)
    o.dRel = float(v.d_rel)
    o.yRel = float(v.y_rel)
    o.vRel = float(v.v_rel)
    o.signal = int(v.signal)
    o.signalProb = float(v.signal_prob)
    o.latSpeed = float(v.lat_speed)


def run() -> None:
  import openpilot.cereal.messaging as messaging
  from openpilot.cereal.visionipc import VisionStreamType
  from msgq.visionipc import VisionIpcClient
  from openpilot.common.params import Params
  from openpilot.sunnypilot.selfdrive.vehicle_watch.fusion import CameraFusion
  from openpilot.sunnypilot.selfdrive.vehicle_watch.tracker import CameraModel, VehicleTracker

  params = Params()
  sm = messaging.SubMaster(['carState', 'extrinsicsCalibration'])
  pm = messaging.PubMaster(['cameraVehiclesSP'])
  client = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_NARROW_ROAD, True)
  use_wide = params.get_bool("VehicleWatchWideCamera")
  client_w = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_WIDE_ROAD, True) if use_wide else None
  tracker_w: VehicleTracker | None = None
  boxes_w: list = []
  fusion = CameraFusion()
  cloudlog.event("vehicle_watch", error=True, what="started")   # error=True routes the line into the small logs

  path = ensure_model()
  detector = load_detector(path) if path else None
  tracker: VehicleTracker | None = None
  boxes: list = []
  reported: dict[int, tuple[int, float]] = {}
  last_frame_id = None
  frames = spent = errors = signals_seen = 0
  last_stats = time.monotonic()

  while True:
    try:
      if not client.is_connected():
        if not client.connect(False):
          time.sleep(0.2)
          continue
        tracker = tracker_w = None
        fusion.reset()
      if client_w is not None and not client_w.is_connected():
        client_w.connect(False)
      buf = client.recv()
      if buf is None:
        time.sleep(IDLE_SLEEP)
        continue
      t0 = time.monotonic()
      sm.update(0)
      frame_id = int(client.frame_id)
      if tracker is not None and last_frame_id is not None and not 0 < frame_id - last_frame_id <= MAX_FRAME_GAP:
        tracker.reset()
        if tracker_w is not None:
          tracker_w.reset()
        fusion.reset()
      last_frame_id = frame_id

      vehicles = []
      w, h = int(buf.width), int(buf.height)
      focal = FOCAL_BY_WIDTH.get(w)
      if detector is not None and focal is not None and sm.seen['extrinsicsCalibration'] and sm.seen['carState']:
        cal = sm['extrinsicsCalibration']
        rpy = tuple(cal.rpyCalib) if len(cal.rpyCalib) == 3 else None
        if rpy is not None:
          cam = CameraModel(w, h, focal, rpy, float(cal.height[0]) if len(cal.height) else 1.22)
          if tracker is None:
            tracker = VehicleTracker(cam)
          tracker.set_camera(cam)
          y, uv = planes_from_buf(buf)
          fresh = frames % DETECT_EVERY == 0
          if fresh:
            boxes = [(d.x0, d.y0, d.x1, d.y1) for d in detector.detect(y, uv, cam.horizon_row())]
          v_ego = float(sm['carState'].vEgo)
          vehicles = tracker.update(t0, boxes, v_ego, y, uv, new_boxes=fresh)

          # wide camera: the detector runs on the frames the narrow one skips
          vehicles_w = []
          buf_w = client_w.recv() if client_w is not None and client_w.is_connected() else None
          focal_w = WIDE_FOCAL_BY_WIDTH.get(int(buf_w.width)) if buf_w is not None else None
          if focal_w is not None:
            wide_euler = tuple(cal.wideFromDeviceEuler) if len(cal.wideFromDeviceEuler) == 3 else (0., 0., 0.)
            cam_w = CameraModel(int(buf_w.width), int(buf_w.height), focal_w, rpy, cam.height_m, wide_euler)
            if tracker_w is None:
              tracker_w = VehicleTracker(cam_w)
            tracker_w.set_camera(cam_w)
            yw, uvw = planes_from_buf(buf_w)
            fresh_w = not fresh
            if fresh_w:
              boxes_w = [(d.x0, d.y0, d.x1, d.y1) for d in detector.detect(yw, uvw, cam_w.horizon_row())]
            vehicles_w = tracker_w.update(t0, boxes_w, v_ego, yw, uvw, new_boxes=fresh_w)
          vehicles = fusion.update(t0, vehicles, vehicles_w)   # always, so ids do not change when the wide camera comes and goes

      msg = messaging.new_message('cameraVehiclesSP')
      fill_message(msg, vehicles, frame_id, detector is not None)
      pm.send('cameraVehiclesSP', msg)

      # a few small-log lines about turn signals, so drives can be checked without the big logs
      now = time.monotonic()
      current = set()
      for v in vehicles:
        if v.signal == 0:
          continue
        current.add(v.vid)
        prev = reported.get(v.vid)
        if prev is None or prev[0] != v.signal or now - prev[1] >= REPORT_EVERY:
          reported[v.vid] = (v.signal, now)
          signals_seen += prev is None or prev[0] != v.signal
          cloudlog.event("vehicle_watch", error=True, what="signal", id=v.vid, side="left" if v.signal < 0 else "right",
                         confidence=round(v.signal_prob, 2), dist=round(v.d_rel, 1), y_left=round(v.y_rel, 1))
      for vid in [k for k in reported if k not in current]:
        del reported[vid]

      frames += 1
      spent += time.monotonic() - t0
      if now - last_stats > STATS_EVERY:
        cloudlog.event("vehicle_watch", error=True, what="stats", frames=frames, ms_per_frame=round(1000. * spent / max(frames, 1), 2),
                       vehicles=len(vehicles), signals_seen=signals_seen, errors=errors, detector=detector is not None,
                       wide=tracker_w is not None,
                       merge=bool(params.get("SmartCruiseControlMerge", return_default=True)))
        frames, spent, last_stats = 0, 0., now
    except Exception:
      errors += 1
      if errors <= 5:
        cloudlog.exception("vehicle_watch error")
      tracker = tracker_w = None
      fusion.reset()
      time.sleep(1.0)


def main() -> None:
  try:
    run()
  except Exception:
    cloudlog.exception("vehicle_watch could not start")
  while True:   # stay alive but idle, so the manager does not keep restarting a helper that cannot work
    time.sleep(60.)


if __name__ == "__main__":
  main()
