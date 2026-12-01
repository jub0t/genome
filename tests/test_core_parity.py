"""Checks the addon's NumPy core against the official google/gnm package.

Run with the environment where `gnm-shape` (and TensorFlow) is installed:

    python -m pytest tests/test_core_parity.py -q
"""

import os
import pathlib
import sys

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'addon'))
from core import gnm_model  # pylint: disable=g-import-not-at-top
from core import semantic  # pylint: disable=g-import-not-at-top

gnm_numpy = pytest.importorskip('gnm.shape.gnm_numpy')

MODEL_PATH = gnm_model.default_model_path()
pytestmark = pytest.mark.skipif(
    not MODEL_PATH.exists(), reason=f'{MODEL_PATH} not downloaded'
)


@pytest.fixture(scope='module')
def models():
  official = gnm_numpy.GNM.from_custom_file(str(MODEL_PATH))
  ours = gnm_model.GNMHead(MODEL_PATH)
  return official, ours


def test_dimensions(models):
  official, ours = models
  assert ours.identity_dim == official.identity_dim
  assert ours.expression_dim == official.expression_dim
  assert ours.num_joints == official.num_joints
  assert ours.num_vertices == official.num_vertices


@pytest.mark.parametrize('seed', range(5))
def test_forward_pass(models, seed):
  official, ours = models
  rng = np.random.default_rng(seed)
  identity = rng.normal(size=ours.identity_dim).astype(np.float32)
  expression = rng.normal(size=ours.expression_dim).astype(np.float32)
  rotations = rng.uniform(-0.4, 0.4, size=(ours.num_joints, 3))
  translation = rng.uniform(-0.1, 0.1, size=3)
  expected = official(
      identity, expression, rotations.astype(np.float32),
      translation.astype(np.float32),
  )
  actual = ours(identity, expression, rotations, translation)
  assert np.abs(actual - expected).max() < 2e-6  # metres


def test_udim_layout(models):
  official, ours = models
  np.testing.assert_array_equal(ours.quad_udim_tiles, official.quad_udim_tiles)
  np.testing.assert_allclose(ours.quad_uvs_udim, official.quad_uvs_udim)


def test_projection_recovers_identity(models):
  _, ours = models
  identity = np.random.default_rng(7).normal(size=ours.identity_dim)
  target = ours.bind_vertices(identity)
  recovered, _, rms = ours.project(target, identity_regularization=1e-8)
  assert rms < 1e-5
  np.testing.assert_allclose(recovered, identity, atol=2e-2)


def test_axis_angle_roundtrip():
  rng = np.random.default_rng(0)
  for _ in range(50):
    aa = rng.normal(size=3) * rng.uniform(0, 3)
    back = gnm_model.matrix_to_axis_angle(gnm_model.axis_angle_to_matrix(aa))
    np.testing.assert_allclose(
        gnm_model.axis_angle_to_matrix(back),
        gnm_model.axis_angle_to_matrix(aa), atol=1e-6,
    )


def test_semantic_samplers_match_keras():
  official = pytest.importorskip('gnm.shape.semantic_sampler')
  ours = semantic.SemanticSampler()
  expr = official.ExpressionSampler()
  for index in (0, 5, 12, 19):
    expected = expr.sample_expression(
        official.Expression(index), 1, rng=np.random.default_rng(index)
    )[0]
    actual = ours.expression_vector(index, seed=index)
    np.testing.assert_allclose(actual, expected, atol=1e-4)
  ident = official.IdentitySampler()
  expected = ident.blend_identities(
      {official.Gender.FEMALE: 0.3, official.Gender.MALE: 0.7},
      {official.Ethnicity.ASIAN: 1.0, official.Ethnicity.BLACK: 1.0},
      rng=np.random.default_rng(3),
  )[0]
  actual = ours.identity_vector([0.3, 0.7], [0, 1, 0, 1], seed=3)
  np.testing.assert_allclose(actual, expected, atol=1e-4)
  assert [n for n, _ in semantic.EXPRESSIONS] == [
      e.name.lower() for e in official.Expression
  ]
