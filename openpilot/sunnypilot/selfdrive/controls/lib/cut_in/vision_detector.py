"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Camera vehicle detector for Cut-In Assist (camera only, no radar).

Runs a YOLOX model (Apache-2.0, https://github.com/Megvii-BaseDetection/YOLOX) on the road camera.
The road is a wide, short strip of the image, but the model wants a square, so we cut the strip into an
overlapping left and right half and stack them into one square input: one inference covers the whole
road at ~2x the resolution of squashing the full frame.
"""
from dataclasses import dataclass

import numpy as np

COCO_VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
STRIDES = (8, 16, 32)
NMS_IOU = 0.5


@dataclass
class Detection:
  x0: float
  y0: float
  x1: float
  y1: float
  score: float
  cls: int


def nv12_to_bgr(y_plane: np.ndarray, uv_plane: np.ndarray) -> np.ndarray:
  """Full-res BGR from NV12 (BT.601 limited range, what camerad/the EON produce)."""
  y = y_plane.astype(np.float32) - 16.0
  uv = uv_plane.astype(np.float32) - 128.0
  u = np.repeat(np.repeat(uv[..., 0], 2, axis=0), 2, axis=1)[:y.shape[0], :y.shape[1]]
  v = np.repeat(np.repeat(uv[..., 1], 2, axis=0), 2, axis=1)[:y.shape[0], :y.shape[1]]
  b = 1.164 * y + 2.018 * u
  g = 1.164 * y - 0.391 * u - 0.813 * v
  r = 1.164 * y + 1.596 * v
  return np.clip(np.stack([b, g, r], axis=-1), 0, 255).astype(np.uint8)


def _resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
  """Bilinear resize without cv2 (cv2 is not on the device image)."""
  ih, iw = img.shape[:2]
  ys = (np.arange(h) + 0.5) * ih / h - 0.5
  xs = (np.arange(w) + 0.5) * iw / w - 0.5
  y0 = np.clip(np.floor(ys).astype(int), 0, ih - 1)
  x0 = np.clip(np.floor(xs).astype(int), 0, iw - 1)
  y1 = np.clip(y0 + 1, 0, ih - 1)
  x1 = np.clip(x0 + 1, 0, iw - 1)
  wy = np.clip(ys - y0, 0, 1)[:, None, None]
  wx = np.clip(xs - x0, 0, 1)[None, :, None]
  im = img.astype(np.float32)
  top = im[y0][:, x0] * (1 - wx) + im[y0][:, x1] * wx
  bot = im[y1][:, x0] * (1 - wx) + im[y1][:, x1] * wx
  return top * (1 - wy) + bot * wy


@dataclass
class StripLayout:
  """Where the two half-strips of the road band come from in the camera image."""
  band_y0: int
  band_h: int
  tile_w: int        # source width of each half (they overlap in the middle)
  left_x0: int
  right_x0: int
  scale: float       # model pixels per source pixel
  in_size: int


def make_layout(width: int, height: int, horizon_y: float, in_size: int = 416) -> StripLayout:
  tile_w = int(width * 0.55)                     # 10% overlap in the middle
  scale = in_size / tile_w
  band_h = int((in_size / 2) / scale)            # each half fills half of the square
  band_y0 = int(np.clip(horizon_y - 0.35 * band_h, 0, height - band_h))
  return StripLayout(band_y0, band_h, tile_w, 0, width - tile_w, scale, in_size)


def preprocess(bgr: np.ndarray, lay: StripLayout) -> np.ndarray:
  half = lay.in_size // 2
  band = bgr[lay.band_y0:lay.band_y0 + lay.band_h]
  top = _resize(band[:, lay.left_x0:lay.left_x0 + lay.tile_w], lay.in_size, half)
  bot = _resize(band[:, lay.right_x0:lay.right_x0 + lay.tile_w], lay.in_size, half)
  img = np.concatenate([top, bot], axis=0)       # (in, in, 3) BGR, 0..255 (YOLOX >= 0.1.1 wants no normalization)
  return img.transpose(2, 0, 1)[None].astype(np.float32)


def _grids(in_size: int):
  gs, ss = [], []
  for s in STRIDES:
    n = in_size // s
    yv, xv = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    gs.append(np.stack([xv, yv], -1).reshape(-1, 2))
    ss.append(np.full((n * n, 1), s))
  return np.concatenate(gs).astype(np.float32), np.concatenate(ss).astype(np.float32)


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float = NMS_IOU) -> list[int]:
  order = scores.argsort()[::-1]
  keep = []
  while order.size:
    i = order[0]
    keep.append(int(i))
    xx0 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
    yy0 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
    xx1 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
    yy1 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
    inter = np.clip(xx1 - xx0, 0, None) * np.clip(yy1 - yy0, 0, None)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])  # noqa: E731
    o = inter / (area(boxes[i]) + area(boxes[order[1:]]) - inter + 1e-6)
    order = order[1:][o < iou]
  return keep


def postprocess(out: np.ndarray, lay: StripLayout, conf: float = 0.3) -> list[Detection]:
  grids, strides = _grids(lay.in_size)
  o = out[0].copy()
  o[:, :2] = (o[:, :2] + grids) * strides
  o[:, 2:4] = np.exp(o[:, 2:4]) * strides
  cls_ids = np.array(list(COCO_VEHICLES))
  cls_scores = o[:, 5 + cls_ids] * o[:, 4:5]
  best = cls_scores.argmax(1)
  score = cls_scores[np.arange(len(o)), best]
  m = score > conf
  if not m.any():
    return []
  o, score, cls = o[m], score[m], cls_ids[best[m]]
  half = lay.in_size / 2
  cx, cy, w, h = o[:, 0], o[:, 1], o[:, 2], o[:, 3]
  in_bottom = cy >= half
  # back to camera pixels: undo the stacking and scaling
  x_off = np.where(in_bottom, lay.right_x0, lay.left_x0)
  cy_tile = np.where(in_bottom, cy - half, cy)
  x0 = (cx - w / 2) / lay.scale + x_off
  x1 = (cx + w / 2) / lay.scale + x_off
  y0 = (cy_tile - h / 2) / lay.scale + lay.band_y0
  y1 = (cy_tile + h / 2) / lay.scale + lay.band_y0
  boxes = np.stack([x0, y0, x1, y1], 1)
  keep = nms(boxes, score)
  return [Detection(*map(float, boxes[i]), float(score[i]), int(cls[i])) for i in keep]


class VehicleDetector:
  """Backend-agnostic wrapper: pass any callable that maps a (1,3,N,N) float32 array to the raw YOLOX output."""

  def __init__(self, run_fn, in_size: int = 416, conf: float = 0.3):
    self.run_fn = run_fn
    self.in_size = in_size
    self.conf = conf

  @classmethod
  def from_onnx(cls, path: str, conf: float = 0.3):
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    size = int(sess.get_inputs()[0].shape[2])
    return cls(lambda x: sess.run(None, {name: x})[0], size, conf)

  def detect(self, y_plane: np.ndarray, uv_plane: np.ndarray, horizon_y: float) -> list[Detection]:
    h, w = y_plane.shape
    lay = make_layout(w, h, horizon_y, self.in_size)
    bgr = nv12_to_bgr(y_plane[lay.band_y0:lay.band_y0 + lay.band_h],
                      uv_plane[lay.band_y0 // 2:(lay.band_y0 + lay.band_h + 1) // 2])
    full = np.zeros((h, w, 3), np.uint8)
    full[lay.band_y0:lay.band_y0 + bgr.shape[0]] = bgr
    return postprocess(self.run_fn(preprocess(full, lay)), lay, self.conf)
