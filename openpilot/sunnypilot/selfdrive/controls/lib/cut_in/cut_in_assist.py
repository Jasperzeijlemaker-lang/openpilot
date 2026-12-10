"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Cut-In Assist glue. Camera only: radar is never read.

- cutind (separate process) does the camera work and publishes cutInStateSP.
- CutInAssist runs in plannerd and only reads cutInStateSP: a committed cut-in becomes leadTwo for the
  MPC, a predicted/intent cut-in becomes a gentle capped decel candidate.
"""
from types import SimpleNamespace

import numpy as np

from openpilot.sunnypilot.selfdrive.controls.lib.cut_in.cut_in_predictor import CutInResult, CutInState, TargetObs, VirtualLead
from openpilot.sunnypilot.selfdrive.controls.lib.cut_in.projection import LEAD_TO_CAMERA

MODEL_LEAD_MIN_PROB = 0.3
MODEL_ID_BASE = 1_000_000
STOPPING_DIST_DECEL = 2.5
MAX_MSG_AGE_FRAMES = 10     # plannerd frames (0.5 s) before a silent cutind is ignored


def _obstacle(lead) -> float:
  if lead is None or not lead.present:
    return float("inf")
  return float(lead.dRel) + float(lead.vLead) ** 2 / (2 * STOPPING_DIST_DECEL)


def model_lead_targets(md, prev_ids, path_x, path_y):
  """Driving-model future leads (leadsV3[1], [2]) as camera targets, relative to our path, with stable ids."""
  prev = prev_ids or {"pts": {}, "next": MODEL_ID_BASE}
  out, pts, used = [], {}, set()
  for lead in list(md.leadsV3)[1:3]:
    if lead.prob < MODEL_LEAD_MIN_PROB or len(lead.x) < 2:
      continue
    x_cam = float(lead.x[0])
    y_rel = float(lead.y[0]) - (float(np.interp(x_cam, path_x, path_y)) if len(path_x) > 1 else 0.0)
    d = x_cam - LEAD_TO_CAMERA
    best = None
    for tid, (px, py) in prev["pts"].items():
      if tid not in used and abs(px - d) < 5.0 and abs(py - y_rel) < 1.2:
        best = tid
        break
    if best is None:
      best = prev["next"]
      prev["next"] += 1
    used.add(best)
    pts[best] = (d, y_rel)
    out.append(TargetObs(target_id=best, d_rel=d, y=y_rel, v_lead=float(lead.v[0]), a_lead=float(lead.a[0]),
                         source="model", pred_lat_speed=float(lead.y[1] - lead.y[0]) / 2.0))
  prev["pts"] = pts
  return out, prev


def fill_cut_in_msg(cs, enabled: bool, r: CutInResult) -> None:
  cs.enabled = enabled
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
  vl = r.virtual_lead
  cs.virtualLeadPresent = vl is not None
  cs.virtualLeadDRel = float(vl.dRel) if vl is not None else 0.0
  cs.virtualLeadVLead = float(vl.vLead) if vl is not None else 0.0


class CutInAssist:
  def __init__(self, CP):
    self.CP = CP

  def update(self, sm, radar_state):
    """Returns (radar_state_for_mpc, yield_accel). Pass-through unless cutind reports a fresh cut-in."""
    if not self.CP.openpilotLongitudinalControl or 'cutInStateSP' not in sm.data:
      return radar_state, 0.0
    if sm.recv_frame['cutInStateSP'] == 0 or sm.frame - sm.recv_frame['cutInStateSP'] > MAX_MSG_AGE_FRAMES:
      return radar_state, 0.0
    c = sm['cutInStateSP']
    if not c.enabled:
      return radar_state, 0.0

    if c.state == CutInState.COMMITTED and c.virtualLeadPresent:
      vl = VirtualLead(dRel=float(c.virtualLeadDRel), vLead=max(0.0, float(c.virtualLeadVLead)), aLeadK=0.0,
                       yRel=-float(c.y), vRel=float(c.virtualLeadVLead) - float(sm['carState'].vEgo),
                       vLeadK=float(c.virtualLeadVLead))
      if _obstacle(vl) < _obstacle(radar_state.leadTwo):
        radar_state = SimpleNamespace(leadOne=radar_state.leadOne, leadTwo=vl)
    return radar_state, min(0.0, float(c.yieldAccel))
