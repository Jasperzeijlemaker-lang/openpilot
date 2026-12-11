"""
Merge-intent network: how likely is this vehicle beside us to come into our lane within the next 4 s?

Camera only. It looks at one vehicle's last 2 s as Vehicle Watch measured it (sampled at 10 Hz), mirrored so the vehicle
is always on our right:
  side offset from our path, distance, speed vs ours, sideways speed toward our lane (from its direction in the picture),
  blinker toward us, blinker away, our speed, and whether it was seen at that moment.
A small fully connected network (160 -> 48 -> 24 -> 1, about 9 thousand numbers) in plain numpy: no extra libraries on
the comma 4, well under a millisecond per vehicle.

Trained on comma2k19 highway video (car A) with labels from where each vehicle really went, corrected by the owner's reviews
(round 1: 21 clips). Tested against what the driver did on car B, which it never saw.
The same window_features() is used for training and on the car, so the two can never drift apart.
"""
import os

import numpy as np

HIST = 20                          # samples of history
STEP = 2                           # model frames (20 Hz) per sample -> 10 Hz, 2 s
HIST_FRAMES = STEP * (HIST - 1) + 1
N_FEAT = 8
LAYERS = (HIST * N_FEAT, 48, 24, 1)
WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'merge_net.npz')


def window_features(rows, v_rows=None) -> np.ndarray:
  """
  rows: the last HIST_FRAMES model frames for one vehicle, oldest first. Each is None (not seen) or
        (offset right of our path m, distance m, speed vs ours m/s, sideways speed m/s left+, signal -1/0/+1, signal prob, our speed m/s).
  """
  x = np.zeros((HIST, N_FEAT), np.float32)
  rows = list(rows)[-HIST_FRAMES:]
  if not rows or rows[-1] is None:
    return x
  side = 1. if rows[-1][0] > 0. else -1.
  first = len(rows) - 1 - STEP * (HIST - 1)
  for k in range(HIST):
    j = first + STEP * k
    if j < 0 or rows[j] is None:
      continue
    off, d, vr, lat_left, sig, sp, v_ego = rows[j]
    toward = sig != 0 and sig * side < 0.      # signal -1 = left: a vehicle on our right signalling left comes toward us
    away = sig != 0 and not toward
    x[k] = (side * off / 4., d / 50., vr / 5., lat_left * side, sp if toward else 0., sp if away else 0., v_ego / 30., 1.)
  return x


class MergeNet:
  def __init__(self, W, b):
    self.W, self.b = W, b

  @classmethod
  def load(cls, path: str = WEIGHTS) -> 'MergeNet | None':
    try:
      z = np.load(path)
      W = [z[f'W{k}'].astype(np.float32) for k in range(len(LAYERS) - 1)]
      b = [z[f'b{k}'].astype(np.float32) for k in range(len(LAYERS) - 1)]
    except (OSError, KeyError, ValueError):
      return None
    if any(w.shape != (i, o) for w, i, o in zip(W, LAYERS[:-1], LAYERS[1:], strict=True)):
      return None
    return cls(W, b)

  def predict(self, x: np.ndarray) -> float:
    h = x.reshape(-1)
    for k, (w, b) in enumerate(zip(self.W, self.b, strict=True)):
      h = h @ w + b
      if k < len(self.W) - 1:
        h = np.maximum(h, 0.)
    return float(1. / (1. + np.exp(-np.clip(h[0], -30., 30.))))
