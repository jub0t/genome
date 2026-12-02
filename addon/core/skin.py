# Copyright 2026 The Genome Authors.
# Licensed under the Apache License, Version 2.0.
"""Per-vertex shading masks derived from GNM's anatomy (no Blender needed).

GNM labels its mesh with semantic regions (lips, cheeks, nose, brows, ...).
These turn into smooth masks that the procedural skin shader uses to put
colour and texture where they belong on a real face.
"""

from __future__ import annotations

import numpy as np

# Mask channel -> [(vertex group, weight)].
_REGIONS = {
    # Flush: blood close to the surface.
    'redness': [('left_cheek_region', 1.0), ('right_cheek_region', 1.0),
                ('left_zygomatic_region', 0.5), ('right_zygomatic_region', 0.5),
                ('nose_region', 0.7), ('ears', 0.8), ('chin_region', 0.25)],
    'lips': [('upper_lip', 1.0), ('lower_lip', 1.0)],
    # Oily, pore-dense T-zone.
    'tzone': [('forehead_region', 0.8), ('middle_brow_region', 0.8),
              ('nose_region', 1.0), ('chin_region', 0.6)],
    'brows': [('left_brow_region', 1.0), ('right_brow_region', 1.0)],
}
CHANNELS = tuple(_REGIONS)



def _vertex_neighbours(quads: np.ndarray, num_vertices: int):
  edges = np.concatenate([quads[:, [0, 1]], quads[:, [1, 2]],
                          quads[:, [2, 3]], quads[:, [3, 0]]])
  edges = np.unique(np.sort(edges, axis=1), axis=0)
  degree = np.bincount(edges.ravel(), minlength=num_vertices).astype(np.float32)
  return edges, np.maximum(degree, 1.0)


def smooth(values: np.ndarray, quads: np.ndarray, iterations: int) -> np.ndarray:
  """Laplacian smoothing of per-vertex values (V,) or (V, C) over the mesh."""
  values = np.asarray(values, dtype=np.float32)
  squeeze = values.ndim == 1
  if squeeze:
    values = values[:, None]
  edges, degree = _vertex_neighbours(quads, len(values))
  for _ in range(iterations):
    total = np.zeros_like(values)
    np.add.at(total, edges[:, 0], values[edges[:, 1]])
    np.add.at(total, edges[:, 1], values[edges[:, 0]])
    values = 0.5 * values + 0.5 * total / degree[:, None]
  return values[:, 0] if squeeze else values


def region_masks(model, iterations: int = 12) -> np.ndarray:
  """(V, 4) float32 masks in [0, 1]: redness, lips, T-zone, brows."""
  masks = np.zeros((model.num_vertices, len(_REGIONS)), dtype=np.float32)
  skin = model.vertex_group('skin') if 'skin' in model.vertex_group_names \
      else np.ones(model.num_vertices, np.float32)
  for c, groups in enumerate(_REGIONS.values()):
    for name, weight in groups:
      if name in model.vertex_group_names:
        masks[:, c] = np.maximum(masks[:, c], model.vertex_group(name) * weight)
  masks = smooth(masks, model.quads, iterations)
  # Lips stay crisp at the vermilion border; smooth them less.
  lips = [n for n, _ in _REGIONS['lips'] if n in model.vertex_group_names]
  if lips:
    raw = np.max([model.vertex_group(n) for n in lips], axis=0)
    masks[:, 1] = smooth(raw, model.quads, 3)
  return np.clip(masks * skin[:, None], 0.0, 1.0)


def iris_polar(model) -> np.ndarray:
  """(V, 2): angle (0..1) and normalised radius around each iris centre.

  Lets the shader draw radial iris fibres and limbal rings. Vertices outside
  the irises get (0, 0).
  """
  polar = np.zeros((model.num_vertices, 2), dtype=np.float32)
  if 'irises' not in model.vertex_group_names:
    return polar
  verts = model.template_vertices
  for side in ('left_eye', 'right_eye'):
    if side not in model.vertex_group_names:
      continue
    eye = model.vertex_group_mask(side)
    iris = model.vertex_group_mask('irises', '&' + side)
    if not iris.any():
      continue
    pupil_names = [n for n in ('pupils',) if n in model.vertex_group_names]
    region = iris | (model.vertex_group_mask(*pupil_names, '&' + side)
                     if pupil_names else False)
    centre = verts[region].mean(axis=0)
    # The iris is roughly a disc: its normal is the least-variance axis.
    _, _, axes = np.linalg.svd(verts[region] - centre, full_matrices=False)
    normal, u, v = axes[2], axes[0], axes[1]
    rel = verts[eye] - centre
    x, y = rel @ u, rel @ v
    radius = np.hypot(x, y)
    outer = np.percentile(radius[iris[eye]], 98)
    angle = (np.arctan2(y, x) / (2 * np.pi)) % 1.0
    polar[eye, 0] = angle
    polar[eye, 1] = np.clip(radius / max(outer, 1e-6), 0.0, 1.5)
    del normal
  return polar
