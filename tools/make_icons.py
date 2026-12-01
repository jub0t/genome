"""Draws the add-on's UI pictograms into addon/icons/*.png.

Pure NumPy: shapes are rasterised from distance fields at 4x and box-filtered
down, then written as PNGs with zlib. Run with any Python that has NumPy:

    python tools/make_icons.py

Conventions: faces are drawn as you look at them, so the subject's LEFT side
(GNM +X, e.g. `wink_left`) appears on the viewer's RIGHT.
"""

import pathlib
import struct
import zlib

import numpy as np

SIZE = 64
SS = 4  # Supersampling factor.
N = SIZE * SS
STROKE = 0.078  # Line width as a fraction of the icon.
INK = np.array([0.93, 0.93, 0.93])
HALO = np.array([0.08, 0.08, 0.08])
OUT = pathlib.Path(__file__).resolve().parents[1] / 'addon' / 'icons'

_y, _x = np.mgrid[0:N, 0:N]
X = (_x + 0.5) / N
Y = (_y + 0.5) / N


class Icon:
  """Accumulates coverage (0..1) of strokes and fills."""

  def __init__(self):
    self.cov = np.zeros((N, N))

  def _add(self, coverage):
    self.cov = np.maximum(self.cov, np.clip(coverage, 0.0, 1.0))

  def _stroke_distance(self, distance, width):
    self._add((width / 2 - distance) * N + 0.5)

  def polyline(self, points, width=STROKE, closed=False):
    points = np.asarray(points, dtype=float)
    if closed:
      points = np.vstack([points, points[:1]])
    best = np.full((N, N), np.inf)
    for (ax, ay), (bx, by) in zip(points[:-1], points[1:]):
      dx, dy = bx - ax, by - ay
      length2 = dx * dx + dy * dy or 1e-12
      t = np.clip(((X - ax) * dx + (Y - ay) * dy) / length2, 0, 1)
      d = np.hypot(X - (ax + t * dx), Y - (ay + t * dy))
      best = np.minimum(best, d)
    self._stroke_distance(best, width)

  def arc(self, cx, cy, rx, ry, start, end, width=STROKE, steps=48):
    """Elliptical arc; angles in degrees, 0 = +x, 90 = down (screen)."""
    a = np.radians(np.linspace(start, end, steps))
    self.polyline(np.stack([cx + rx * np.cos(a), cy + ry * np.sin(a)], 1),
                  width)

  def circle(self, cx, cy, r, width=STROKE):
    self._stroke_distance(np.abs(np.hypot(X - cx, Y - cy) - r), width)

  def disk(self, cx, cy, r):
    self._add((r - np.hypot(X - cx, Y - cy)) * N + 0.5)

  def ellipse(self, cx, cy, rx, ry, fill=False, width=STROKE):
    if fill:
      d = np.hypot((X - cx) / rx, (Y - cy) / ry)
      self._add((1 - d) * min(rx, ry) * N + 0.5)
    else:
      self.arc(cx, cy, rx, ry, 0, 360, width, steps=72)

  def bezier(self, p0, p1, p2, width=STROKE, steps=32):
    t = np.linspace(0, 1, steps)[:, None]
    p0, p1, p2 = map(np.asarray, (p0, p1, p2))
    self.polyline((1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t**2 * p2, width)

  def rgba(self):
    cov = self.cov.reshape(SIZE, SS, SIZE, SS).mean(axis=(1, 3))
    # Dark halo: dilate coverage a little and put it underneath the ink.
    halo = cov.copy()
    for dy in (-1, 0, 1):
      for dx in (-1, 0, 1):
        halo = np.maximum(halo, np.roll(np.roll(cov, dy, 0), dx, 1) * 0.55)
    alpha = cov + halo * (1 - cov)
    color = (INK * cov[..., None] + HALO * (halo * (1 - cov))[..., None])
    color = color / np.maximum(alpha[..., None], 1e-6)
    return np.dstack([color, alpha])


def write_png(path, rgba):
  data = (np.clip(rgba, 0, 1) * 255 + 0.5).astype(np.uint8)
  raw = b''.join(b'\x00' + row.tobytes() for row in data)

  def chunk(tag, payload):
    return (struct.pack('>I', len(payload)) + tag + payload
            + struct.pack('>I', zlib.crc32(tag + payload) & 0xFFFFFFFF))

  png = b'\x89PNG\r\n\x1a\n'
  png += chunk(b'IHDR', struct.pack('>IIBBBBB', SIZE, SIZE, 8, 6, 0, 0, 0))
  png += chunk(b'IDAT', zlib.compress(raw, 9))
  png += chunk(b'IEND', b'')
  path.write_bytes(png)


# ----------------------------------------------------------------- features


def almond(icon, cx=0.5, cy=0.5, w=0.4, h=0.22):
  icon.bezier((cx - w, cy), (cx, cy - 2 * h), (cx + w, cy))
  icon.bezier((cx - w, cy), (cx, cy + 2 * h), (cx + w, cy))


def tooth(icon, cx=0.5, cy=0.5, s=1.0):
  w, h = 0.2 * s, 0.34 * s
  icon.polyline([
      (cx - w, cy - h * 0.2), (cx - w * 0.9, cy - h * 0.75),
      (cx - w * 0.3, cy - h * 0.9), (cx, cy - h * 0.7),
      (cx + w * 0.3, cy - h * 0.9), (cx + w * 0.9, cy - h * 0.75),
      (cx + w, cy - h * 0.2), (cx + w * 0.6, cy + h * 0.9),
      (cx + w * 0.25, cy + h * 0.9), (cx, cy + h * 0.2),
      (cx - w * 0.25, cy + h * 0.9), (cx - w * 0.6, cy + h * 0.9),
  ], closed=True)


def arrow(icon, x0, y0, x1, y1, head=0.07):
  icon.polyline([(x0, y0), (x1, y1)])
  angle = np.arctan2(y1 - y0, x1 - x0)
  for side in (-1, 1):
    a = angle + np.pi - side * 0.6
    icon.polyline([(x1, y1), (x1 + head * np.cos(a), y1 + head * np.sin(a))])


# -------------------------------------------------------------------- icons
ICONS = {}


def icon(name):
  def register(fn):
    ICONS[name] = fn
    return fn
  return register


def lips(i, cx=0.5, cy=0.52, w=0.36, up=0.11, low=0.13, curve=0.0,
         opening=0.0, teeth=False, line=True):
  """Upper lip (with cupid's bow), lower lip and the mouth line between.

  curve > 0 lifts the corners (smile); opening > 0 parts the lips.
  """
  left, right = (cx - w, cy - curve), (cx + w, cy - curve)
  top = cy - opening / 2
  bottom = cy + opening / 2
  # Upper lip: corner -> bow peak -> centre dip -> bow peak -> corner.
  peak_y = top - up
  i.bezier(left, (cx - w * 0.55, peak_y + 0.01), (cx - w * 0.22, peak_y))
  i.bezier((cx - w * 0.22, peak_y), (cx - w * 0.08, peak_y),
           (cx, peak_y + up * 0.35))
  i.bezier((cx, peak_y + up * 0.35), (cx + w * 0.08, peak_y),
           (cx + w * 0.22, peak_y))
  i.bezier((cx + w * 0.22, peak_y), (cx + w * 0.55, peak_y + 0.01), right)
  # Lower lip.
  i.bezier(left, (cx, bottom + 2 * low + curve * 0.6), right)
  if line:
    if opening > 0:
      i.bezier(left, (cx, top + curve), right, STROKE * 0.8)
      i.bezier(left, (cx, bottom + curve * 1.4), right, STROKE * 0.8)
      if teeth:
        i.polyline([(cx - w * 0.6, top + opening * 0.45 + curve * 0.5),
                    (cx + w * 0.6, top + opening * 0.45 + curve * 0.5)],
                   STROKE * 0.55)
    else:
      i.bezier(left, (cx, cy + curve), right, STROKE * 0.8)


@icon('region_head')
def _(i):
  i.ellipse(0.5, 0.4, 0.27, 0.32)
  i.polyline([(0.38, 0.7), (0.36, 0.84), (0.14, 0.94)])
  i.polyline([(0.62, 0.7), (0.64, 0.84), (0.86, 0.94)])


@icon('region_eyes')
def _(i):
  almond(i); i.circle(0.5, 0.5, 0.15, STROKE * 0.8); i.disk(0.5, 0.5, 0.06)


@icon('region_left_eye')
def _(i):
  almond(i, cx=0.7, w=0.26, h=0.15)
  i.disk(0.7, 0.5, 0.1)
  i.polyline([(0.06, 0.5), (0.3, 0.5)], STROKE * 0.5)  # The other eye, dimmed.


@icon('region_right_eye')
def _(i):
  almond(i, cx=0.3, w=0.26, h=0.15)
  i.disk(0.3, 0.5, 0.1)
  i.polyline([(0.7, 0.5), (0.94, 0.5)], STROKE * 0.5)


@icon('region_mouth')
def _(i):
  lips(i, w=0.4, up=0.13, low=0.15)


@icon('region_teeth')
def _(i):
  tooth(i, 0.5, 0.52, 1.2)


@icon('region_tongue')
def _(i):
  i.polyline([(0.16, 0.14), (0.84, 0.14)])
  i.bezier((0.24, 0.14), (0.18, 0.9), (0.5, 0.88))
  i.bezier((0.5, 0.88), (0.82, 0.9), (0.76, 0.14))
  i.polyline([(0.5, 0.26), (0.5, 0.62)], STROKE * 0.6)


# Materials.
@icon('mat_skin')
def _(i):
  for y in (0.3, 0.5, 0.7):
    i.bezier((0.12, y), (0.5, y - 0.12), (0.88, y), STROKE * 0.8)
  i.polyline([(0.12, 0.14), (0.88, 0.14), (0.88, 0.86), (0.12, 0.86)],
             STROKE * 0.6, closed=True)


@icon('mat_mouth')
def _(i):
  i.ellipse(0.5, 0.5, 0.38, 0.24)
  i.ellipse(0.5, 0.52, 0.22, 0.11, fill=True)


@icon('mat_gums')
def _(i):
  i.arc(0.5, 0.75, 0.4, 0.45, 180, 360)
  for x in (0.3, 0.5, 0.7):
    i.arc(x, 0.52, 0.09, 0.12, 0, 180, STROKE * 0.8)


@icon('mat_cornea')
def _(i):
  almond(i); i.circle(0.5, 0.5, 0.15, STROKE * 0.8)
  i.disk(0.58, 0.42, 0.045)
  i.polyline([(0.78, 0.18), (0.78, 0.3)], STROKE * 0.6)
  i.polyline([(0.72, 0.24), (0.84, 0.24)], STROKE * 0.6)


@icon('mat_sclera')
def _(i):
  almond(i); i.circle(0.5, 0.5, 0.15, STROKE * 0.5)


@icon('mat_iris')
def _(i):
  almond(i)
  i.circle(0.5, 0.5, 0.17)
  for a in range(0, 360, 45):
    r = np.radians(a)
    i.polyline([(0.5 + 0.08 * np.cos(r), 0.5 + 0.08 * np.sin(r)),
                (0.5 + 0.14 * np.cos(r), 0.5 + 0.14 * np.sin(r))],
               STROKE * 0.45)


@icon('mat_pupil')
def _(i):
  almond(i); i.circle(0.5, 0.5, 0.17, STROKE * 0.6); i.disk(0.5, 0.5, 0.1)


# Generator and rig.
@icon('symmetry')
def _(i):
  i.arc(0.5, 0.5, 0.36, 0.42, 90, 270)
  i.polyline([(0.5, 0.04), (0.5, 0.96)], STROKE * 0.5)
  i.arc(0.5, 0.5, 0.36, 0.42, -90, 90)
  i.disk(0.36, 0.42, 0.04)
  i.disk(0.64, 0.42, 0.04)


@icon('gaze')
def _(i):
  almond(i, cx=0.38, cy=0.55, w=0.3, h=0.17)
  i.disk(0.44, 0.55, 0.07)
  i.circle(0.82, 0.25, 0.1, STROKE * 0.7)
  i.polyline([(0.82, 0.1), (0.82, 0.4)], STROKE * 0.5)
  i.polyline([(0.67, 0.25), (0.97, 0.25)], STROKE * 0.5)


def main():
  OUT.mkdir(parents=True, exist_ok=True)
  for old in OUT.glob('*.png'):
    old.unlink()
  for name, draw in ICONS.items():
    canvas = Icon()
    draw(canvas)
    write_png(OUT / f'{name}.png', canvas.rgba())
  print(f'Wrote {len(ICONS)} icons to {OUT}')


if __name__ == '__main__':
  main()
