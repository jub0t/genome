# Copyright 2026 The Genome Authors.
# Ported from google/gnm (gnm/shape/semantic_sampler.py), Copyright 2026
# Google LLC, licensed under Apache 2.0.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
"""NumPy evaluation of GNM's semantic samplers (conditional VAE decoders).

The decoders take [latent z (64), one-hot label] and output GNM identity or
expression coefficients. Weights are converted from the official .h5 files by
tools/convert_semantic_sampler.py.
"""

from __future__ import annotations

import pathlib

import numpy as np

_WEIGHTS_PATH = (
    pathlib.Path(__file__).resolve().parent.parent
    / 'data'
    / 'semantic_sampler.npz'
)

# Order matches gnm.shape.semantic_sampler.Expression.
EXPRESSIONS = (
    ('surprise', 'Surprise'),
    ('disgust', 'Disgust'),
    ('suck', 'Suck'),
    ('compress_face', 'Compress Face'),
    ('stretch_face', 'Stretch Face'),
    ('happy', 'Happy'),
    ('squint', 'Squint'),
    ('platysma', 'Platysma'),
    ('blow', 'Blow'),
    ('funneler', 'Funneler'),
    ('smile_wide', 'Smile Wide'),
    ('corners_down', 'Corners Down'),
    ('pucker', 'Pucker'),
    ('wink_left', 'Wink Left'),
    ('wink_right', 'Wink Right'),
    ('mouth_left', 'Mouth Left'),
    ('mouth_right', 'Mouth Right'),
    ('lips_roll_in', 'Lips Roll In'),
    ('snarl', 'Snarl'),
    ('tongue_center', 'Tongue Center'),
)
# Order matches gnm.shape.semantic_sampler.Gender / Ethnicity.
GENDERS = ('Female', 'Male')
ETHNICITIES = ('Middle Eastern', 'Asian', 'White', 'Black')


class _Decoder:
  """A ReLU MLP evaluated on concat([z, label])."""

  def __init__(self, data, prefix: str):
    count = int(data[f'{prefix}_num_layers'])
    self.layers = [
        (data[f'{prefix}_W{i}'], data[f'{prefix}_b{i}']) for i in range(count)
    ]
    self.latent_dim = int(data[f'{prefix}_latent_dim'])
    self.label_dim = int(data[f'{prefix}_label_dim'])

  def __call__(self, z: np.ndarray, labels: np.ndarray) -> np.ndarray:
    z = np.atleast_2d(np.asarray(z, dtype=np.float32))
    labels = np.atleast_2d(np.asarray(labels, dtype=np.float32))
    h = np.concatenate([z, np.broadcast_to(labels, (len(z), self.label_dim))], 1)
    for i, (weights, bias) in enumerate(self.layers):
      h = h @ weights + bias
      if i < len(self.layers) - 1:
        h = np.maximum(h, 0.0)
    return h


class SemanticSampler:
  """Identity and expression decoders."""

  def __init__(self, path: pathlib.Path = _WEIGHTS_PATH):
    with np.load(path) as data:
      self.expression = _Decoder(data, 'expression')
      self.identity = _Decoder(data, 'identity')
    self._typical_norms = None

  def _latent(self, decoder, seed, temperature, count=1):
    if seed is None:
      return np.zeros((count, decoder.latent_dim), dtype=np.float32)
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(count, decoder.latent_dim)).astype(np.float32)
    return z * np.float32(temperature)

  def expression_vector(
      self, index: int, seed: int | None = None, temperature: float = 1.0
  ) -> np.ndarray:
    """Expression coefficients for one class; seed=None gives the canonical.

    The canonical vector decodes the latent mean (z = 0), which is
    deterministic and points the same way as the class mean (cosine ~0.95),
    but is noticeably weaker than a typical sample. It is rescaled to the
    median magnitude of the class's samples so that a shape key value of 1
    reads as a full-strength expression.
    """
    label = np.eye(self.expression.label_dim, dtype=np.float32)[index]
    vector = self.expression(
        self._latent(self.expression, seed, temperature), label
    )[0]
    if seed is None:
      vector = vector * (self._typical_norm(index) /
                         max(float(np.linalg.norm(vector)), 1e-8))
    return vector

  def _typical_norm(self, index: int) -> float:
    if self._typical_norms is None:
      rng = np.random.default_rng(0)
      z = rng.normal(size=(256, self.expression.latent_dim)).astype(np.float32)
      eye = np.eye(self.expression.label_dim, dtype=np.float32)
      self._typical_norms = [
          float(np.median(np.linalg.norm(self.expression(z, eye[i]), axis=1)))
          for i in range(self.expression.label_dim)
      ]
    return self._typical_norms[index]

  def random_expression(
      self, seed: int, max_categories: int = 3
  ) -> np.ndarray:
    """Random blend of 2..max_categories classes (randomize_expressions)."""
    rng = np.random.default_rng(seed)
    count = self.expression.label_dim
    chosen = rng.choice(
        count, size=rng.integers(2, min(max_categories, count) + 1),
        replace=False,
    )
    weights = rng.random(len(chosen))
    weights = (weights / weights.sum()).astype(np.float32)
    z = weights @ rng.normal(size=(len(chosen), self.expression.latent_dim))
    labels = np.zeros(count, dtype=np.float32)
    labels[chosen] = weights
    return self.expression(z.astype(np.float32), labels)[0]

  def identity_vector(
      self,
      gender_weights,
      ethnicity_weights,
      seed: int | None = None,
      temperature: float = 1.0,
  ) -> np.ndarray:
    """Identity coefficients from blended class weights (blend_identities)."""
    gender = np.asarray(gender_weights, dtype=np.float32)
    ethnicity = np.asarray(ethnicity_weights, dtype=np.float32)
    if gender.sum() <= 0 or ethnicity.sum() <= 0:
      raise ValueError('Gender and ethnicity weights must not all be zero.')
    labels = np.concatenate([gender / gender.sum(), ethnicity / ethnicity.sum()])
    return self.identity(
        self._latent(self.identity, seed, temperature), labels
    )[0]


_SAMPLER: SemanticSampler | None = None


def sampler() -> SemanticSampler:
  global _SAMPLER
  if _SAMPLER is None:
    _SAMPLER = SemanticSampler()
  return _SAMPLER
