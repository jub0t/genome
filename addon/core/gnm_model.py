# Copyright 2026 The Genome Authors.
# Portions ported from google/gnm (gnm/shape/gnm_common.py, gnm_xnp.py,
# gnm_udim.py), Copyright 2026 Google LLC, licensed under Apache 2.0.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
"""Pure-NumPy GNM Head model: loading, evaluation, UDIM layout, projection.

This module has no Blender dependency, so it can be tested against the official
`gnm.shape.gnm_numpy` implementation outside of Blender.

Conventions (identical to GNM):
  * Units are metres. GNM space is Y-up with the face looking down +Z.
  * `identity` is (I,), `expression` is (E,), `rotations` is (J, 3) axis-angle,
    `translation` is (3,).
"""

from __future__ import annotations

import os
import pathlib

import numpy as np

MODEL_URL = (
    'https://huggingface.co/google/gnm-v3/resolve/main/v3_0/gnm_head.npz'
)
MODEL_RELATIVE_PATH = pathlib.Path('v3_0') / 'gnm_head.npz'

_NONZERO_THRESHOLD = 1e-4
_EPSILON = 1e-8

# GNM (Y-up, face toward +Z)  ->  Blender (Z-up, face toward -Y).
GNM_TO_BLENDER = np.array(
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float32
)

# (tile, vertex-group expression) as in gnm_udim.UDIM_TILE_REGIONS.
UDIM_TILE_REGIONS = (
    (1001, ('skin',)),
    (1002, ('left_eye', '&eye_interiors')),
    (1003, ('left_eye', '&eye_exteriors')),
    (1004, ('right_eye', '&eye_interiors')),
    (1005, ('right_eye', '&eye_exteriors')),
    (1006, ('upper_teeth_and_gums', 'lower_teeth_and_gums')),
    (1007, ('tongue',)),
)

_REQUIRED_FIELDS = (
    'template_vertex_positions',
    'template_joint_positions',
    'vertex_identity_basis',
    'joint_identity_basis',
    'expression_basis',
    'identity_names',
    'expression_names',
    'joint_names',
    'joint_parent_indices',
    'skinning_weights',
    'quads',
    'quad_uvs',
    'vertex_group_names',
    'vertex_groups',
)


def default_cache_dir() -> pathlib.Path:
  """Mirrors gnm.shape.oss_data_loaders.get_default_gnm_cache_dir()."""
  if env_cache := os.getenv('GNM_CACHE_DIR'):
    return pathlib.Path(env_cache)
  if xdg_cache := os.getenv('XDG_CACHE_HOME'):
    return pathlib.Path(xdg_cache) / 'gnm' / 'models'
  return pathlib.Path(os.path.expanduser('~/.cache/gnm/models'))


def default_model_path() -> pathlib.Path:
  """Where the official GNM package caches the v3 head model."""
  return default_cache_dir() / MODEL_RELATIVE_PATH


def to_blender(points: np.ndarray) -> np.ndarray:
  """Converts (..., 3) points or offsets from GNM space to Blender space."""
  return points @ GNM_TO_BLENDER.T


def from_blender(points: np.ndarray) -> np.ndarray:
  """Converts (..., 3) points or offsets from Blender space to GNM space."""
  return points @ GNM_TO_BLENDER


def axis_angle_to_matrix(axis_angle: np.ndarray) -> np.ndarray:
  """Rodrigues' formula, (..., 3) -> (..., 3, 3), as gnm_common does."""
  axis_angle = np.asarray(axis_angle, dtype=np.float64)
  angle = np.sqrt(
      np.maximum(np.sum(axis_angle**2, axis=-1, keepdims=True), _EPSILON)
  )
  axis = axis_angle / angle
  x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
  zero = np.zeros_like(x)
  skew = np.stack(
      [
          np.stack([zero, -z, y], axis=-1),
          np.stack([z, zero, -x], axis=-1),
          np.stack([-y, x, zero], axis=-1),
      ],
      axis=-2,
  )
  sin, cos = np.sin(angle)[..., None], np.cos(angle)[..., None]
  eye = np.broadcast_to(np.eye(3), skew.shape)
  return eye + sin * skew + (1.0 - cos) * (skew @ skew)


def matrix_to_axis_angle(matrix: np.ndarray) -> np.ndarray:
  """Inverse of axis_angle_to_matrix for a single (3, 3) rotation."""
  matrix = np.asarray(matrix, dtype=np.float64)
  cos = np.clip((np.trace(matrix) - 1.0) / 2.0, -1.0, 1.0)
  angle = np.arccos(cos)
  if angle < 1e-7:
    return np.zeros(3)
  if np.pi - angle < 1e-4:
    # Near 180 degrees: take the axis from the symmetric part.
    sym = (matrix + np.eye(3)) / 2.0
    axis = np.sqrt(np.maximum(np.diag(sym), 0.0))
    i = int(np.argmax(axis))
    axis = sym[i] / max(axis[i], _EPSILON)
    return axis / np.linalg.norm(axis) * angle
  axis = np.array([
      matrix[2, 1] - matrix[1, 2],
      matrix[0, 2] - matrix[2, 0],
      matrix[1, 0] - matrix[0, 1],
  ]) / (2.0 * np.sin(angle))
  return axis * angle


class GNMHead:
  """A loaded GNM model, evaluated with NumPy."""

  def __init__(self, path: str | os.PathLike[str]):
    self.path = pathlib.Path(path)
    with np.load(self.path, allow_pickle=False) as data:
      missing = [f for f in _REQUIRED_FIELDS if f not in data.files]
      if missing:
        raise ValueError(f'{self.path} is not a GNM model; missing {missing}')
      get = lambda k: np.asarray(data[k])  # pylint: disable=unnecessary-lambda-assignment
      self.version = str(data['version']) if 'version' in data.files else '?'
      self.variant = str(data['variant']) if 'variant' in data.files else '?'
      self.template_vertices = get('template_vertex_positions').astype(
          np.float32
      )
      self.template_joints = get('template_joint_positions').astype(np.float32)
      num_vertices = self.template_vertices.shape[0]
      self.identity_basis = (
          get('vertex_identity_basis')
          .astype(np.float32)
          .reshape(-1, num_vertices * 3)
      )
      self.joint_identity_basis = get('joint_identity_basis').astype(
          np.float32
      )
      self.expression_basis = (
          get('expression_basis').astype(np.float32).reshape(-1, num_vertices * 3)
      )
      self.identity_names = [str(n) for n in get('identity_names')]
      self.expression_names = [str(n) for n in get('expression_names')]
      self.joint_names = [str(n) for n in get('joint_names')]
      self.joint_parents = [int(p) for p in get('joint_parent_indices')]
      self.skinning_weights = get('skinning_weights').astype(np.float32)
      self.quads = get('quads').astype(np.int32)
      self.quad_uvs = get('quad_uvs').astype(np.float32)
      self.vertex_group_names = [str(n) for n in get('vertex_group_names')]
      self.vertex_groups = get('vertex_groups').astype(np.float32)
      self.mirror_indices = (
          get('mirror_indices').astype(np.int64)
          if 'mirror_indices' in data.files
          else None
      )
      self.pose_correctives = (
          get('pose_correctives_regressor').astype(np.float32)
          if 'pose_correctives_regressor' in data.files
          else None
      )
    if self.pose_correctives is not None and not np.any(self.pose_correctives):
      self.pose_correctives = None  # GNM v3.0 ships an all-zero regressor.
    self._group_lookup = {n: i for i, n in enumerate(self.vertex_group_names)}
    self._quad_tiles = None
    self._gram_cache = {}
    self._symmetry_grams = None

  # ---------------------------------------------------------------- sizes
  @property
  def num_vertices(self) -> int:
    return self.template_vertices.shape[0]

  @property
  def num_joints(self) -> int:
    return self.template_joints.shape[0]

  @property
  def identity_dim(self) -> int:
    return self.identity_basis.shape[0]

  @property
  def expression_dim(self) -> int:
    return self.expression_basis.shape[0]

  @staticmethod
  def _name_ranges(names: list[str]) -> dict[str, tuple[int, int]]:
    """Contiguous [start, stop) per prefix, e.g. 'head_012' -> 'head'."""
    ranges = {}
    for i, name in enumerate(names):
      prefix = name.rsplit('_', 1)[0]
      start, _ = ranges.get(prefix, (i, i))
      ranges[prefix] = (start, i + 1)
    return ranges

  @property
  def identity_ranges(self) -> dict[str, tuple[int, int]]:
    return self._name_ranges(self.identity_names)

  @property
  def expression_ranges(self) -> dict[str, tuple[int, int]]:
    return self._name_ranges(self.expression_names)

  # --------------------------------------------------------- vertex groups
  def vertex_group(self, name: str) -> np.ndarray:
    return self.vertex_groups[self._group_lookup[name]]

  def vertex_group_mask(self, *names: str) -> np.ndarray:
    """Same operator semantics as gnm_xnp.GNM.vertex_group_mask."""
    mask = np.zeros(self.num_vertices, dtype=bool)
    for name in names:
      operator, inverse = '|', False
      if name[0] in '|&-':
        operator, name = name[0], name[1:]
      if name[0] == '~':
        inverse, name = True, name[1:]
      group = self.vertex_group(name) > _NONZERO_THRESHOLD
      if inverse:
        group = ~group
      if operator == '|':
        mask |= group
      elif operator == '&':
        mask &= group
      else:
        mask &= ~group
    return mask

  def quad_mask(self, *names: str) -> np.ndarray:
    """Quads whose four corners all lie in the vertex-group expression."""
    return np.all(self.vertex_group_mask(*names)[self.quads], axis=-1)

  # ------------------------------------------------------------------ UDIM
  @property
  def quad_udim_tiles(self) -> np.ndarray:
    if self._quad_tiles is None:
      tiles = np.zeros(len(self.quads), dtype=np.int32)
      for tile, groups in UDIM_TILE_REGIONS:
        if not all(g.lstrip('|&-~') in self._group_lookup for g in groups):
          continue
        indices = np.where(self.quad_mask(*groups))[0]
        if np.any(tiles[indices]):
          raise ValueError(f'UDIM tile {tile} overlaps another tile.')
        tiles[indices] = tile
      if np.any(tiles == 0):
        raise ValueError('Some quads lie in no UDIM tile region.')
      self._quad_tiles = tiles
    return self._quad_tiles

  @property
  def quad_uvs_udim(self) -> np.ndarray:
    index = self.quad_udim_tiles - 1001
    offsets = np.stack([index % 10, index // 10], axis=-1).astype(np.float32)
    return self.quad_uvs + offsets[:, None, :]

  # ------------------------------------------------------------ evaluation
  def _vector(self, value, size: int) -> np.ndarray:
    if value is None:
      return np.zeros(size, dtype=np.float32)
    value = np.asarray(value, dtype=np.float32).reshape(-1)
    if value.shape != (size,):
      raise ValueError(f'Expected {size} coefficients, got {value.shape}')
    return value

  def identity_offsets(self, identity) -> np.ndarray:
    """(V, 3) GNM-space vertex offsets for the identity coefficients."""
    identity = self._vector(identity, self.identity_dim)
    return (identity @ self.identity_basis).reshape(-1, 3)

  def expression_offsets(self, expression) -> np.ndarray:
    """(V, 3) GNM-space vertex offsets for the expression coefficients."""
    expression = self._vector(expression, self.expression_dim)
    return (expression @ self.expression_basis).reshape(-1, 3)

  def bind_joints(self, identity) -> np.ndarray:
    identity = self._vector(identity, self.identity_dim)
    return self.template_joints + np.einsum(
        'i,ijk->jk', identity, self.joint_identity_basis
    )

  def bind_vertices(self, identity=None, expression=None) -> np.ndarray:
    return (
        self.template_vertices
        + self.identity_offsets(identity)
        + self.expression_offsets(expression)
    )

  def joint_world_transforms(self, joints, rotations, translation):
    """(J, 4, 4) forward kinematics, as gnm_common.joint_transforms_world."""
    rot = axis_angle_to_matrix(rotations)
    world = []
    for j, parent in enumerate(self.joint_parents):
      local = np.eye(4)
      local[:3, :3] = rot[j]
      if j == 0:
        local[:3, 3] = joints[0] + translation
        world.append(local)
      else:
        local[:3, 3] = joints[j] - joints[parent]
        world.append(world[parent] @ local)
    return np.stack(world)

  def __call__(
      self, identity=None, expression=None, rotations=None, translation=None
  ) -> np.ndarray:
    """Posed (V, 3) vertices in GNM space, matching gnm_numpy.GNM.__call__."""
    rotations = (
        np.zeros((self.num_joints, 3))
        if rotations is None
        else np.asarray(rotations, dtype=np.float64).reshape(self.num_joints, 3)
    )
    translation = (
        np.zeros(3) if translation is None else np.asarray(translation).reshape(3)
    )
    vertices = self.bind_vertices(identity, expression).astype(np.float64)
    joints = self.bind_joints(identity).astype(np.float64)
    if self.pose_correctives is not None:
      features = (axis_angle_to_matrix(rotations) - np.eye(3)).reshape(-1)
      vertices = vertices + (features @ self.pose_correctives).reshape(-1, 3)
    world = self.joint_world_transforms(joints, rotations, translation)
    r_world = world[:, :3, :3]
    t_bind = world[:, :3, 3] - np.einsum('jmn,jn->jm', r_world, joints)
    per_vertex_r = np.einsum('jv,jmn->vmn', self.skinning_weights, r_world)
    per_vertex_t = self.skinning_weights.T @ t_bind
    return (
        np.einsum('vmn,vn->vm', per_vertex_r, vertices) + per_vertex_t
    ).astype(np.float32)

  def symmetrize_identity(self, identity, strength: float = 0.75) -> np.ndarray:
    """Identity whose offsets from the template are left/right symmetric.

    The template itself is slightly asymmetric (as are real faces, notably the
    teeth), so only the identity offsets are mirrored. Solves

      min_x ||B (x - x0)||^2 + mu ||S B x||^2

    where S takes the antisymmetric part of an offset field: the result stays
    as close as possible to the input face while removing its asymmetry.

    Args:
      identity: Input identity coefficients.
      strength: 0..1, mapped to mu = 10^(1 + 4 strength). 0.75 leaves about
        0.1 mm of asymmetry; 1 is as symmetric as GNM can express.
    """
    if self.mirror_indices is None:
      raise ValueError('This model has no mirror map.')
    if self._symmetry_grams is None:
      flip = np.array([-1.0, 1.0, 1.0], dtype=np.float32)
      basis = self.identity_basis.reshape(self.identity_dim, -1, 3)
      antisymmetric = (
          (basis - basis[:, self.mirror_indices] * flip) / 2
      ).reshape(self.identity_dim, -1)
      self._symmetry_grams = (
          (self.identity_basis @ self.identity_basis.T).astype(np.float64),
          (antisymmetric @ antisymmetric.T).astype(np.float64),
      )
    gram, antisymmetric_gram = self._symmetry_grams
    mu = 10.0 ** (1.0 + 4.0 * float(np.clip(strength, 0.0, 1.0)))
    identity = self._vector(identity, self.identity_dim).astype(np.float64)
    return np.linalg.solve(
        gram + mu * antisymmetric_gram, gram @ identity
    ).astype(np.float32)

  # ------------------------------------------------------------ projection
  def project(
      self,
      target_vertices: np.ndarray,
      *,
      identity_regularization: float = 1e-3,
      solve_expression: bool = False,
      expression=None,
      expression_regularization: float = 1e-2,
      vertex_mask: np.ndarray | None = None,
  ):
    """Least-squares GNM coefficients that best explain bind-pose vertices.

    Solves  min ||B^T x - (target - template)||^2 + lambda ||x||^2  with
    B the identity basis (optionally stacked with the expression basis).

    Args:
      target_vertices: (V, 3) bind-pose vertices in GNM space.
      identity_regularization: Ridge weight on identity coefficients, scaled by
        the mean squared norm of the basis so that it is unit-free.
      solve_expression: Also solve for expression coefficients.
      expression: When not solving for expression, an expression to subtract
        from the target first.
      expression_regularization: Ridge weight on expression coefficients.
      vertex_mask: Optional (V,) bool mask of vertices to fit.

    Returns:
      (identity, expression or None, rms_residual_metres)
    """
    target = np.asarray(target_vertices, dtype=np.float32).reshape(-1, 3)
    residual = target - self.template_vertices
    if not solve_expression and expression is not None:
      residual = residual - self.expression_offsets(expression)
    bases = [self.identity_basis]
    lambdas = [identity_regularization] * self.identity_dim
    if solve_expression:
      bases.append(self.expression_basis)
      lambdas += [expression_regularization] * self.expression_dim
    basis = np.concatenate(bases, axis=0)
    rhs = residual.reshape(-1)
    if vertex_mask is not None:
      coord_mask = np.repeat(np.asarray(vertex_mask, bool), 3)
      basis_fit, rhs_fit = basis[:, coord_mask], rhs[coord_mask]
    else:
      basis_fit, rhs_fit = basis, rhs
    cache_key = (solve_expression, None if vertex_mask is None else
                 hash(np.asarray(vertex_mask, bool).tobytes()))
    gram = self._gram_cache.get(cache_key)
    if gram is None:
      gram = (basis_fit @ basis_fit.T).astype(np.float64)
      self._gram_cache = {cache_key: gram}  # Keep only the latest.
    gram = gram.copy()
    scale = np.trace(gram) / gram.shape[0]
    gram[np.diag_indices_from(gram)] += np.asarray(lambdas) * scale
    coefficients = np.linalg.solve(gram, (basis_fit @ rhs_fit).astype(np.float64))
    coefficients = coefficients.astype(np.float32)
    fitted = coefficients @ basis_fit
    rms = float(np.sqrt(np.mean((fitted - rhs_fit).reshape(-1, 3) ** 2) * 3))
    identity = coefficients[: self.identity_dim]
    solved_expression = (
        coefficients[self.identity_dim :] if solve_expression else None
    )
    return identity, solved_expression, rms


_MODEL_CACHE: dict[str, GNMHead] = {}


def load(path: str | os.PathLike[str]) -> GNMHead:
  """Loads a model once per session and returns the shared instance."""
  key = str(pathlib.Path(path).expanduser().resolve())
  if key not in _MODEL_CACHE:
    _MODEL_CACHE.clear()  # Only ever keep one model (~50 MB) in memory.
    _MODEL_CACHE[key] = GNMHead(key)
  return _MODEL_CACHE[key]
