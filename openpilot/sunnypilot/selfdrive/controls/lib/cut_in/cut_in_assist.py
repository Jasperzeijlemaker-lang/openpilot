"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Cut-In Assist: glue between sunnypilot messages, the road camera, and CutInPredictor.

Runs inside plannerd at the model rate (20 Hz):
  - gathers candidate vehicles from radar tracks (if the car publishes them) and the model's
    "future lead" predictions (leadsV3[1], leadsV3[2]), which is all a radarless car like the Ioniq 6 has
  - optionally grabs the latest road-camera frame and measures each vehicle's tail-light brightness
    for the blinker detector
  - returns a radarState view for the MPC with the cut-in car injected as leadTwo, plus a gentle
    yield accel for blinker-only intent
"""
import time
from types import SimpleNamespace

import numpy as np

from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog
from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD
from openpilot.sunnypilot.selfdrive.controls.lib.cut_in.blinker_detector import BlinkerDetector, light_scores_nv12
from openpilot.sunnypilot.selfdrive.controls.lib.cut_in.cut_in_predictor import (CAR_HALF_WIDTH, RADAR_EDGE_HALF_WIDTH, CutInPredictor,
                                                                                 CutInResult, CutInState, TargetObs)
from openpilot.sunnypilot.selfdrive.controls.lib.cut_in.projection import RADAR_TO_CAMERA, vehicle_box

MODEL_LEAD_MIN_PROB = 0.3
MODEL_ID_BASE = 10000
MAX_VISION_TARGETS = 6
MAX_VISION_D_REL = 60.0
STOPPING_DIST_DECEL = 2.5


def center_y(t: TargetObs) -> float:
  """Radar reports the car's nearest corner; the camera box needs its center."""
  if t.source == "radar":
    return t.y + np.sign(t.y) * (CAR_HALF_WIDTH - RADAR_EDGE_HALF_WIDTH)
  return t.y


def _obstacle(lead) -> float:
  if lead is None or not lead.present:
    return float("inf")
  return float(lead.dRel) + float(lead.vLead) ** 2 / (2 * STOPPING_DIST_DECEL)


class _ModelTargetIds:
  """Gives model-predicted vehicles a stable id across frames by nearest-neighbour matching."""

  def __init__(self):
    self._prev: dict[int, tuple[float, float]] = {}
    self._next = MODEL_ID_BASE

  def assign(self, pts: list[tuple[float, float]]) -> list[int]:
    ids, used = [], set()
    for x, y in pts:
      best, best_d = None, 1e9
      for tid, (px, py) in self._prev.items():
        if tid in used:
          continue
        if abs(px - x) < 5.0 and abs(py - y) < 1.2:
          d = abs(px - x) + 2 * abs(py - y)
          if d < best_d:
            best, best_d = tid, d
      if best is None:
        best = self._next
        self._next += 1
      used.add(best)
      ids.append(best)
    self._prev = {tid: p for tid, p in zip(ids, pts, strict=True)}
    return ids


class CutInAssist:
  def __init__(self, CP):
    self.CP = CP
    self.params = Params()
    self.enabled = False
    self.vision_enabled = False
    self._last_params_t = 0.0
    self._read_params()

    self.predictor = CutInPredictor()
    self.blinkers = BlinkerDetector()
    self._model_ids = _ModelTargetIds()
    self._vipc = None
    self._vipc_retry_t = 0.0

    self.result = CutInResult()

  # ---------- params ----------
  def _read_params(self) -> None:
    self.enabled = self.params.get_bool("CutInAssist")
    self.vision_enabled = self.params.get_bool("CutInBlinkerVision")

  def _maybe_update_params(self) -> None:
    now = time.monotonic()
    if now - self._last_params_t > PARAMS_UPDATE_PERIOD:
      self._last_params_t = now
      was = self.enabled
      self._read_params()
      if was and not self.enabled:
        self.predictor.reset()

  # ---------- inputs ----------
  def _targets(self, sm, v_ego: float) -> list[TargetObs]:
    targets: list[TargetObs] = []

    if sm.valid.get('radarTracks', False) and sm.recv_frame['radarTracks'] > 0:
      for pt in sm['radarTracks'].points:
        targets.append(TargetObs(target_id=int(pt.trackId), d_rel=float(pt.dRel), y=-float(pt.yRel),
                                 v_lead=float(pt.vRel) + v_ego, source="radar"))

    md = sm['modelV2']
    model_pts, model_leads = [], []
    for lead in list(md.leadsV3)[1:3]:
      if lead.prob < MODEL_LEAD_MIN_PROB or len(lead.x) < 2:
        continue
      d = float(lead.x[0]) - RADAR_TO_CAMERA
      y = float(lead.y[0])
      # skip if a radar track already covers this car
      if any(abs(t.d_rel - d) < 5.0 and abs(t.y - y) < 1.2 for t in targets):
        continue
      model_pts.append((d, y))
      model_leads.append(lead)

    for tid, (d, y), lead in zip(self._model_ids.assign(model_pts), model_pts, model_leads, strict=True):
      lat_pred = float(lead.y[1] - lead.y[0]) / 2.0  # LEAD_T_IDXS[1] = 2 s
      targets.append(TargetObs(target_id=tid, d_rel=d, y=y, v_lead=float(lead.v[0]), a_lead=float(lead.a[0]),
                               source="model", pred_lat_speed=lat_pred))
    return targets

  def _get_frame(self):
    if self._vipc is None:
      now = time.monotonic()
      if now < self._vipc_retry_t:
        return None
      self._vipc_retry_t = now + 2.0
      try:
        from msgq.visionipc import VisionIpcClient
        from openpilot.cereal.visionipc import VisionStreamType
        client = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_ROAD, True)
        if not client.connect(False):
          return None
        self._vipc = client
      except Exception:
        cloudlog.exception("cut_in: visionipc connect failed")
        return None
    try:
      return self._vipc.recv(timeout_ms=0)
    except Exception:
      self._vipc = None
      return None

  def _update_blinkers(self, sm, targets: list[TargetObs]) -> None:
    now = time.monotonic()
    self.blinkers.prune(now)
    if not self.vision_enabled or not targets:
      return
    buf = self._get_frame()
    if buf is None:
      return

    w, h, stride = int(buf.width), int(buf.height), int(buf.stride)
    data = np.frombuffer(buf.data, dtype=np.uint8)
    try:
      y_plane = data[:h * stride].reshape(h, stride)[:, :w]
      uv_off = int(buf.uv_offset)
      uv_plane = data[uv_off:uv_off + (h // 2) * stride].reshape(h // 2, stride)[:, :w].reshape(h // 2, w // 2, 2)
    except ValueError:
      return

    rpy = list(sm['liveCalibration'].rpyCalib) if sm.recv_frame['liveCalibration'] > 0 else [0., 0., 0.]
    near = sorted((t for t in targets if t.d_rel < MAX_VISION_D_REL), key=lambda t: t.d_rel)[:MAX_VISION_TARGETS]
    for t in near:
      box = vehicle_box(t.d_rel, center_y(t), rpy, w, h)
      if box is None:
        continue
      left, right = light_scores_nv12(y_plane, uv_plane, box)
      self.blinkers.add_sample(t.target_id, now, left, right)

    for t in targets:
      est = self.blinkers.estimate(t.target_id)
      t.blinker_left, t.blinker_right = est.left, est.right

  # ---------- main ----------
  def update(self, sm, radar_state):
    """Returns (radar_state_for_mpc, yield_accel). Pass-through when disabled."""
    self._maybe_update_params()
    if not self.enabled or not self.CP.openpilotLongitudinalControl:
      self.result = CutInResult()
      return radar_state, 0.0

    cs = sm['carState']
    v_ego = float(cs.vEgo)
    targets = self._targets(sm, v_ego)
    self._update_blinkers(sm, targets)

    md = sm['modelV2']
    path_x, path_y = np.asarray(md.position.x), np.asarray(md.position.y)
    if len(path_x) > 1:
      def path_fn(d_rel):
        return float(np.interp(d_rel + RADAR_TO_CAMERA, path_x, path_y))
    else:
      path_fn = None

    left_y = right_y = None
    probs = list(md.laneLineProbs)
    if len(md.laneLines) >= 3 and len(probs) >= 3 and probs[1] > 0.5 and probs[2] > 0.5:
      left_y = float(np.interp(10.0, md.laneLines[1].x, md.laneLines[1].y))
      right_y = float(np.interp(10.0, md.laneLines[2].x, md.laneLines[2].y))

    prev_state = self.result.state
    self.result = self.predictor.update(v_ego, targets, path_fn, left_y, right_y,
                                        ego_blinker=bool(cs.leftBlinker or cs.rightBlinker))
    if self.result.state != prev_state:
      cloudlog.event("cut_in_state", state=int(self.result.state), target=self.result.target_id,
                     source=self.result.source, d_rel=self.result.d_rel, tte=self.result.time_to_entry,
                     blinker=self.result.blinker_prob)

    vl = self.result.virtual_lead
    if self.result.state == CutInState.COMMITTED and vl is not None and _obstacle(vl) < _obstacle(radar_state.leadTwo):
      radar_state = SimpleNamespace(leadOne=radar_state.leadOne, leadTwo=vl)
    return radar_state, float(self.result.yield_accel)

  def publish(self, pm) -> None:
    from openpilot.cereal import messaging
    msg = messaging.new_message('cutInStateSP')
    r = self.result
    cs = msg.cutInStateSP
    cs.enabled = self.enabled
    cs.state = int(r.state)
    cs.targetId = int(r.target_id)
    cs.source = r.source
    cs.dRel = float(r.d_rel)
    cs.y = float(r.y)
    cs.vLead = float(r.v_lead)
    cs.latSpeedToward = float(r.lat_speed_toward)
    cs.timeToEntry = float(min(r.time_to_entry, 99.0))
    cs.blinkerProb = float(r.blinker_prob)
    cs.motionScore = float(r.motion_score)
    cs.yieldAccel = float(r.yield_accel)
    cs.virtualLeadDRel = float(r.virtual_lead.dRel) if r.virtual_lead is not None else 0.0
    pm.send('cutInStateSP', msg)
