"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Turn-signal detector for vehicles around us.

Idea: a blinker is a light that turns on and off at a regulated rate (about 1.5 +/- 0.5 Hz).
Brake lights and running lights are steady, so we look at how bright the light area on each
side of a car is over time, and check how much of that brightness change sits in the blinker
frequency band (FFT band power). Works for amber and red signals, because it only cares about
"bright reddish/orange light that pulses", not the exact color.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

SAMPLE_HZ = 20.0           # resample rate for the FFT
WINDOW_S = 2.5             # seconds of history used per decision
MIN_SPAN_S = 1.2           # need at least this much history (~2 blink cycles)
BAND_HZ = (0.75, 2.6)      # blinker band (regulation is 1.0-2.0 Hz, give some margin)
FULL_HZ = (0.3, 8.0)       # band we compare against (ignore DC/drift and high-freq noise)
MIN_AMPLITUDE = 6.0        # minimum swing of the light score to count as "on/off"
STALE_S = 0.5              # drop a target's history if we haven't seen it for this long


@dataclass
class BlinkerEstimate:
  left: float = 0.0        # probability the target's own LEFT signal is flashing (directional, hazards removed)
  right: float = 0.0       # probability the target's own RIGHT signal is flashing
  hazard: float = 0.0      # both sides flashing together


def flash_probability(times: np.ndarray, values: np.ndarray) -> float:
  """Probability that a 1-D brightness series is a blinker flashing."""
  if len(times) < 8 or times[-1] - times[0] < MIN_SPAN_S:
    return 0.0

  # resample onto an even grid so the FFT bins mean something
  t_uniform = np.arange(times[-1] - min(WINDOW_S, times[-1] - times[0]), times[-1], 1.0 / SAMPLE_HZ)
  if len(t_uniform) < 16:
    return 0.0
  x = np.interp(t_uniform, times, values)

  # remove the slow trend (car getting closer, exposure changes) before judging the on/off swing
  tt = t_uniform - t_uniform[0]
  x = x - np.polyval(np.polyfit(tt, x, 1), tt)
  amplitude = float(np.percentile(x, 95) - np.percentile(x, 5))
  if amplitude < MIN_AMPLITUDE:
    return 0.0
  x_detrended = x
  x = x * np.hanning(len(x))

  # zero-pad so the 1-2 Hz band has several bins even with a 2 s window
  n_fft = 256
  power = np.abs(np.fft.rfft(x, n=n_fft)) ** 2
  freqs = np.fft.rfftfreq(n_fft, d=1.0 / SAMPLE_HZ)

  full = power[(freqs >= FULL_HZ[0]) & (freqs <= FULL_HZ[1])].sum()
  if full <= 1e-9:
    return 0.0
  in_band = (freqs >= BAND_HZ[0]) & (freqs <= BAND_HZ[1])
  band_frac = power[in_band].sum() / full

  # the single strongest frequency must itself be a blinker rate (random flicker spreads low)
  full_mask = (freqs >= FULL_HZ[0]) & (freqs <= FULL_HZ[1])
  peak_hz = freqs[full_mask][np.argmax(power[full_mask])]
  if not (BAND_HZ[0] <= peak_hz <= BAND_HZ[1]):
    return 0.0

  # a real blinker repeats: the signal one period later should look like itself
  lag = int(round(SAMPLE_HZ / peak_hz))
  if lag >= len(x_detrended) - 4:
    return 0.0
  a, b = x_detrended[:-lag], x_detrended[lag:]
  denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
  repeat = float((a * b).sum() / denom) if denom > 1e-6 else 0.0
  if repeat < 0.3:
    return 0.0

  # squash: ~0.5 at band_frac 0.55, saturates near 0.8; amplitude ramps confidence in
  frac_conf = float(np.clip((band_frac - 0.35) / 0.4, 0.0, 1.0))
  amp_conf = float(np.clip((amplitude - MIN_AMPLITUDE) / (2 * MIN_AMPLITUDE), 0.0, 1.0))
  return frac_conf * (0.5 + 0.5 * amp_conf)


def phase_correlation(times: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
  """Correlation of two brightness series. Hazards flash both sides in phase (close to +1)."""
  if len(times) < 8:
    return 0.0
  a = a - a.mean()
  b = b - b.mean()
  denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
  return float((a * b).sum() / denom) if denom > 1e-6 else 0.0


class _TargetHistory:
  def __init__(self):
    maxlen = int(WINDOW_S * 30)  # enough even at 30 fps
    self.t: deque[float] = deque(maxlen=maxlen)
    self.left: deque[float] = deque(maxlen=maxlen)
    self.right: deque[float] = deque(maxlen=maxlen)


class BlinkerDetector:
  """Keeps a short brightness history per tracked vehicle and reports blinker state."""

  def __init__(self):
    self._hist: dict[int, _TargetHistory] = {}

  def add_sample(self, target_id: int, t: float, left_score: float, right_score: float) -> None:
    h = self._hist.setdefault(target_id, _TargetHistory())
    if len(h.t) and t <= h.t[-1]:
      return
    h.t.append(t)
    h.left.append(left_score)
    h.right.append(right_score)

  def prune(self, t_now: float) -> None:
    for tid in [k for k, h in self._hist.items() if not h.t or t_now - h.t[-1] > STALE_S]:
      del self._hist[tid]

  def estimate(self, target_id: int) -> BlinkerEstimate:
    h = self._hist.get(target_id)
    if h is None:
      return BlinkerEstimate()
    t = np.asarray(h.t)
    left = np.asarray(h.left)
    right = np.asarray(h.right)

    p_left = flash_probability(t, left)
    p_right = flash_probability(t, right)

    # hazards: both sides flashing, in phase
    corr = phase_correlation(t, left, right)
    hazard = min(p_left, p_right) * float(np.clip(corr, 0.0, 1.0))

    return BlinkerEstimate(left=max(0.0, p_left - hazard), right=max(0.0, p_right - hazard), hazard=hazard)


def light_scores_nv12(y_plane: np.ndarray, uv_plane: np.ndarray, box: tuple[int, int, int, int]) -> tuple[float, float]:
  """
  Brightness of warm (red/amber) light in the left and right halves of a vehicle box.

  y_plane: (H, W) uint8 luma. uv_plane: (H/2, W/2, 2) uint8 interleaved Cb, Cr (NV12).
  box: (x0, y0, x1, y1) in full-resolution pixel coordinates, already clipped to the image.
  Returns (left_score, right_score), in image left/right = the car's own left/right when seen from behind.

  Color is measured relative to the box itself (local white balance), because absolute chroma
  levels differ a lot between cameras and lighting: on comma2k19's EON in sunlight, lit lamps
  never get anywhere near the Cr levels of a saturated modern sensor.
  """
  x0, y0, x1, y1 = box
  if x1 - x0 < 6 or y1 - y0 < 4:
    return 0.0, 0.0

  ys = y_plane[y0:y1, x0:x1].astype(np.float32)
  uv = uv_plane[y0 // 2:(y1 + 1) // 2, x0 // 2:(x1 + 1) // 2].astype(np.float32)
  cb = np.repeat(np.repeat(uv[..., 0], 2, axis=0), 2, axis=1)[:ys.shape[0], :ys.shape[1]]
  cr = np.repeat(np.repeat(uv[..., 1], 2, axis=0), 2, axis=1)[:ys.shape[0], :ys.shape[1]]
  ys = ys[:cb.shape[0], :cb.shape[1]]

  # warm = redder than this box's typical pixel; amber is also less blue
  warmth = (cr - np.median(cr)) + 0.5 * (np.median(cb) - cb)
  bright = np.clip(ys - np.median(ys), 0.0, None)
  light = np.clip(warmth - 2.0, 0.0, None) * (8.0 + bright) / 8.0

  w = light.shape[1]
  half = max(1, w // 2)

  def region_score(region: np.ndarray) -> float:
    flat = region.ravel()
    if flat.size == 0:
      return 0.0
    k = max(4, flat.size // 10)
    return float(np.partition(flat, -k)[-k:].mean())

  # halves, not thirds: survives a box that's off by a fraction of a car width (the steady center
  # brake light lands in both halves, but steady light carries no blink-band energy)
  return region_score(light[:, :half]), region_score(light[:, w - half:])
