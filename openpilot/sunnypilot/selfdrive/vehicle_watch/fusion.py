"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Vehicle Watch, two cameras: joins what the narrow and the wide road camera see into one list.

The narrow camera sees far and sharp but only straight ahead (about 60 degrees on a comma 4). The wide camera sees
about 115 degrees: cars in the next lane from roughly our front bumper onward, which the narrow camera cannot see.
Its picture is coarser, so where both cameras see a car the narrow one's numbers are used. A car keeps the same id
when it moves from one camera's view into the other's, so Merge Assist does not lose its history (or its blinker).
"""
from dataclasses import replace

from openpilot.sunnypilot.selfdrive.vehicle_watch.tracker import CameraVehicle

WIDE_MAX_DIST = 40.     # m. Further out the wide picture is too coarse to add anything the narrow camera does not see
MATCH_DIST = (2.0, 0.15)  # m: same car if the distances differ by less than a + b * d...
MATCH_SIDE = 1.5        # m ...and the sideways positions by less than this
FORGET_S = 1.0          # s an id link is kept after its car was last seen
MAX_ID = 65000


class CameraFusion:
  def __init__(self):
    self._from_narrow: dict[int, list] = {}   # narrow track id -> [fused id, last seen]
    self._from_wide: dict[int, list] = {}     # wide track id -> [fused id, last seen]
    self._next = 1

  def reset(self) -> None:
    self._from_narrow.clear()
    self._from_wide.clear()

  def _new_id(self, taken: set[int]) -> int:
    while True:
      fid = self._next
      self._next = self._next % MAX_ID + 1
      if fid not in taken:
        return fid

  @staticmethod
  def _match(narrow: list[CameraVehicle], wide: list[CameraVehicle]) -> dict[int, int]:
    """narrow index -> wide index for vehicles both cameras see, closest pairs first."""
    pairs = []
    for i, n in enumerate(narrow):
      for j, w in enumerate(wide):
        dd, dy = abs(n.d_rel - w.d_rel), abs(n.y_rel - w.y_rel)
        gate = MATCH_DIST[0] + MATCH_DIST[1] * max(n.d_rel, 0.)
        if dd < gate and dy < MATCH_SIDE:
          pairs.append((dd / gate + dy / MATCH_SIDE, i, j))
    out, used = {}, set()
    for _, i, j in sorted(pairs):
      if i not in out and j not in used:
        out[i] = j
        used.add(j)
    return out

  def update(self, t: float, narrow: list[CameraVehicle], wide: list[CameraVehicle]) -> list[CameraVehicle]:
    wide = [w for w in wide if w.d_rel < WIDE_MAX_DIST]
    pairs = self._match(narrow, wide)
    live = {v[0] for v in self._from_narrow.values()} | {v[0] for v in self._from_wide.values()}
    used: set[int] = set()
    out = []

    for i, n in enumerate(narrow):
      w = wide[pairs[i]] if i in pairs else None
      link = self._from_narrow.get(n.vid)
      if link is not None and link[0] not in used:
        fid = link[0]
      elif w is not None and w.vid in self._from_wide and self._from_wide[w.vid][0] not in used:
        fid = self._from_wide[w.vid][0]        # the wide camera saw it first: keep its id
      else:
        fid = self._new_id(live | used)
      used.add(fid)
      self._from_narrow[n.vid] = [fid, t]
      v = replace(n, vid=fid)
      if w is not None:
        self._from_wide[w.vid] = [fid, t]
        # close cars are bigger in the wide picture, so its turn-signal reading is often the better one
        if w.signal != 0 and (v.signal == 0 or w.signal_prob > v.signal_prob):
          v = replace(v, signal=w.signal, signal_prob=w.signal_prob)
      out.append(v)

    matched_wide = set(pairs.values())
    for j, w in enumerate(wide):
      if j in matched_wide:
        continue
      link = self._from_wide.get(w.vid)
      fid = link[0] if link is not None and link[0] not in used else self._new_id(live | used)
      used.add(fid)
      self._from_wide[w.vid] = [fid, t]
      out.append(replace(w, vid=fid))

    for links in (self._from_narrow, self._from_wide):
      for k in [k for k, (_, seen) in links.items() if t - seen > FORGET_S]:
        del links[k]
    return out
