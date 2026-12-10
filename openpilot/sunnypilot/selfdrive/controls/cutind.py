#!/usr/bin/env python3
"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

cutind: camera-only Cut-In Assist daemon. No radar is read anywhere.

road camera (VisionIPC) -> YOLOX vehicle boxes (~10 Hz) -> VisionTracker (distance, near side, speed,
blinkers) + driving-model future leads -> CutInPredictor -> cutInStateSP (20 Hz, consumed by plannerd).
"""
import hashlib
import os
import time
import urllib.request

import numpy as np

from openpilot.cereal import messaging
from openpilot.common.params import Params
from openpilot.common.realtime import Ratekeeper, config_realtime_process, Priority
from openpilot.common.swaglog import cloudlog
from openpilot.sunnypilot.selfdrive.controls.lib.cut_in.cut_in_assist import model_lead_targets, fill_cut_in_msg
from openpilot.sunnypilot.selfdrive.controls.lib.cut_in.cut_in_predictor import CutInPredictor, CutInResult, TargetObs
from openpilot.sunnypilot.selfdrive.controls.lib.cut_in.projection import ROAD_CAM_FOCAL_BY_WIDTH
from openpilot.sunnypilot.selfdrive.controls.lib.cut_in.vision_detector import VehicleDetector
from openpilot.sunnypilot.selfdrive.controls.lib.cut_in.vision_tracker import CameraModel, VisionTracker

MODEL_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx"
MODEL_SHA256 = "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d"
MODEL_PATH = "/data/media/0/cut_in/yolox_nano.onnx"
DETECT_HZ = 10.0
DEDUPE_D, DEDUPE_Y = 5.0, 1.5


def ensure_model() -> str | None:
  if os.path.isfile(MODEL_PATH):
    with open(MODEL_PATH, "rb") as f:
      if hashlib.sha256(f.read()).hexdigest() == MODEL_SHA256:
        return MODEL_PATH
  try:
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    data = urllib.request.urlopen(MODEL_URL, timeout=30).read()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
      cloudlog.error("cutind: detector download hash mismatch")
      return None
    with open(MODEL_PATH + ".tmp", "wb") as f:
      f.write(data)
    os.replace(MODEL_PATH + ".tmp", MODEL_PATH)
    return MODEL_PATH
  except Exception:
    cloudlog.exception("cutind: detector download failed")
    return None


def load_detector(path: str) -> VehicleDetector | None:
  """tinygrad (ships on the device) first, onnxruntime as a fallback for PC/replay."""
  try:
    from tinygrad import Tensor, TinyJit
    try:
      from tinygrad.frontend.onnx import OnnxRunner
    except ImportError:
      from extra.onnx import OnnxRunner  # older tinygrad layout
    import onnx
    runner = OnnxRunner(onnx.load(path))
    in_name = next(iter(runner.graph_inputs)) if hasattr(runner, "graph_inputs") else "images"

    @TinyJit
    def _run(x):
      return next(iter(runner({in_name: x}).values())).realize()

    return VehicleDetector(lambda x: _run(Tensor(x)).numpy(), 416)
  except Exception:
    cloudlog.exception("cutind: tinygrad detector unavailable, trying onnxruntime")
  try:
    return VehicleDetector.from_onnx(path)
  except Exception:
    cloudlog.exception("cutind: no detector backend")
    return None


def dedupe(vision: list[TargetObs], model: list[TargetObs]) -> list[TargetObs]:
  """The driving model's future leads are camera-based too; keep one only if no box already covers it."""
  keep = [m for m in model if not any(abs(v.d_rel - m.d_rel) < DEDUPE_D and abs(v.y - m.y) < DEDUPE_Y + 0.9 for v in vision)]
  return vision + keep


def main():
  config_realtime_process(5, Priority.CTRL_LOW)
  params = Params()
  sm = messaging.SubMaster(['modelV2', 'carState', 'liveCalibration'], poll='modelV2')
  pm = messaging.PubMaster(['cutInStateSP'])

  enabled = params.get_bool("CutInAssist")
  detector = None
  if enabled:
    path = ensure_model()
    detector = load_detector(path) if path else None

  from msgq.visionipc import VisionIpcClient
  from openpilot.cereal.visionipc import VisionStreamType
  vipc = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_ROAD, True)

  pred = CutInPredictor()
  tracker = None
  model_ids = None
  last_det_t = 0.0
  boxes: list = []
  last_params = time.monotonic()
  rk = Ratekeeper(20.0, print_delay_threshold=None)

  while True:
    sm.update()
    now = time.monotonic()
    if now - last_params > 3.0:
      last_params = now
      enabled = params.get_bool("CutInAssist")
      if enabled and detector is None:
        path = ensure_model()
        detector = load_detector(path) if path else None

    result = CutInResult()
    if enabled and sm.updated['modelV2']:
      cs, md = sm['carState'], sm['modelV2']
      v_ego = float(cs.vEgo)
      path_x, path_y = np.asarray(md.position.x), np.asarray(md.position.y)

      def lateral_fn(x, y):
        return y - float(np.interp(x, path_x, path_y)) if len(path_x) > 1 else y

      vision_targets: list[TargetObs] = []
      if detector is not None and (vipc.is_connected() or vipc.connect(False)):
        buf = vipc.recv(timeout_ms=0)
        if buf is not None:
          w, h, stride = int(buf.width), int(buf.height), int(buf.stride)
          focal = ROAD_CAM_FOCAL_BY_WIDTH.get(w)
          if focal is not None:
            data = np.frombuffer(buf.data, dtype=np.uint8)
            y_plane = data[:h * stride].reshape(h, stride)[:, :w]
            uv_off = int(buf.uv_offset)
            uv_plane = data[uv_off:uv_off + (h // 2) * stride].reshape(h // 2, stride)[:, :w].reshape(h // 2, w // 2, 2)
            rpy = tuple(sm['liveCalibration'].rpyCalib) if len(sm['liveCalibration'].rpyCalib) == 3 else (0.0, 0.0, 0.0)
            cam = CameraModel(w, h, focal, rpy)
            if tracker is None:
              tracker = VisionTracker(cam)
            tracker.set_camera(cam)
            if now - last_det_t >= 1.0 / DETECT_HZ:
              last_det_t = now
              boxes = [(d.x0, d.y0, d.x1, d.y1) for d in detector.detect(y_plane, uv_plane, cam.horizon_row())]
            vision_targets = tracker.update(now, boxes, v_ego, y_plane, uv_plane, lateral_fn=lateral_fn)

      model_targets, model_ids = model_lead_targets(md, model_ids, path_x, path_y)
      targets = dedupe(vision_targets, model_targets)
      result = pred.update(v_ego, targets, path_y=None, ego_blinker=bool(cs.leftBlinker or cs.rightBlinker))
    elif not enabled:
      pred.reset()
      tracker = None

    msg = messaging.new_message('cutInStateSP')
    fill_cut_in_msg(msg.cutInStateSP, enabled, result)
    pm.send('cutInStateSP', msg)
    rk.keep_time()


if __name__ == "__main__":
  main()
