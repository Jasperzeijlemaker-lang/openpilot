"""Camera-only mount calibration: vanishing point of painted lane lines -> pitch/yaw."""
import itertools, sys, numpy as np, cv2
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[4]))
from openpilot.sunnypilot.selfdrive.controls.lib.cut_in.projection import rot_from_euler, _VIEW_FROM_DEVICE

def vp_from_frame(y_plane, v_lo, v_hi):
  roi = y_plane[v_lo:v_hi]
  roi = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(roi)
  edges = cv2.Canny(cv2.GaussianBlur(roi, (5, 5), 0), 40, 110)
  lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 40, minLineLength=40, maxLineGap=15)
  if lines is None: return []
  L, Rr = [], []
  for x0, y0, x1, y1 in lines.reshape(-1, 4).astype(float):
    if x1 == x0: continue
    k = (y1 - y0) / (x1 - x0)
    if 0.3 < abs(k) < 2.5:
      (L if k < 0 else Rr).append((x0, y0 + v_lo, x1, y1 + v_lo))
  pts = []
  for a, b in itertools.product(L, Rr):
    x1, y1, x2, y2 = a; x3, y3, x4, y4 = b
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < 1e-6: continue
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / den
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / den
    pts.append((px, py))
  return pts

def rpy_from_vp(u, v, w, h, f):
  def proj(p, yw):
    vv = _VIEW_FROM_DEVICE @ rot_from_euler(0, p, yw) @ np.array([1000., 0, 0])
    return f * vv[0] / vv[2] + w / 2, f * vv[1] / vv[2] + h / 2
  best = min((((proj(p, yw)[0] - u) ** 2 + (proj(p, yw)[1] - v) ** 2), p, yw)
             for p in np.arange(-0.1, 0.1001, 0.002) for yw in np.arange(-0.1, 0.1001, 0.002))
  return (0.0, float(best[1]), float(best[2]))

def estimate(frames, w, h, f):
  pts = []
  for yp in frames:
    pts += vp_from_frame(yp, int(h * 0.42), int(h * 0.72))
  pts = np.array([p for p in pts if 0.3 * w < p[0] < 0.7 * w and 0.3 * h < p[1] < 0.6 * h])
  if len(pts) < 20: return None, None
  u, v = np.median(pts[:, 0]), np.median(pts[:, 1])
  return (float(u), float(v)), rpy_from_vp(u, v, w, h, f)


LANE_WIDTH = 3.66   # m, US highway lane (12 ft)


def lane_width_ratio(y_plane, vp, v_lo, v_hi):
  """Per frame: (row - horizon) / (lane width in px) at a low row, from the ego lane's two painted lines."""
  roi = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(y_plane[v_lo:v_hi])
  edges = cv2.Canny(cv2.GaussianBlur(roi, (5, 5), 0), 40, 110)
  lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 40, minLineLength=40, maxLineGap=15)
  if lines is None:
    return None
  u0, v0 = vp
  row = v_hi - 10
  left, right = [], []
  for x1, y1, x2, y2 in lines.reshape(-1, 4).astype(float):
    y1 += v_lo; y2 += v_lo
    if x2 == x1:
      continue
    k = (y2 - y1) / (x2 - x1)
    if not 0.3 < abs(k) < 2.5:
      continue
    # keep only lines that point at the vanishing point (lane markings, not cars/shadows)
    u_at_vp = x1 + (v0 - y1) / k
    if abs(u_at_vp - u0) > 25:
      continue
    u_row = x1 + (row - y1) / k
    (left if k < 0 else right).append(u_row)
  left = [u for u in left if u < u0]
  right = [u for u in right if u > u0]
  if not left or not right:
    return None
  du = min(right) - max(left)     # innermost lines = our own lane
  return (row - v0) / du if du > 50 else None


def camera_height(frames, vp, h):
  r = [lane_width_ratio(yp, vp, int(h * 0.42), int(h * 0.72)) for yp in frames]
  r = [x for x in r if x is not None]
  if len(r) < 10:
    return None
  return float(LANE_WIDTH * np.median(r)), len(r)
