"""Converts GNM's Keras semantic-sampler decoders (.h5) into a plain .npz.

Blender's bundled Python has NumPy but neither TensorFlow nor h5py, so the
addon evaluates the decoders (small ReLU MLPs) in NumPy from these weights.

Run with the Python environment where `gnm-shape` and TensorFlow are installed:

    python tools/convert_semantic_sampler.py \
        --gnm-shape-dir /path/to/gnm/gnm/shape \
        --out addon/data/semantic_sampler.npz

The decoder weights come from google/gnm and are licensed under Apache 2.0.
"""

import argparse
import os
import pathlib

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

import numpy as np  # pylint: disable=g-import-not-at-top
import tensorflow as tf  # pylint: disable=g-import-not-at-top


def _dense_layers(model):
  """Returns [(W, b, activation)] for the Dense stack after Concatenate."""
  layers = []
  for layer in model.layers:
    if isinstance(layer, tf.keras.layers.Dense):
      weights, bias = layer.get_weights()
      layers.append((weights, bias, layer.get_config()['activation']))
    elif not isinstance(
        layer, (tf.keras.layers.InputLayer, tf.keras.layers.Concatenate)
    ):
      raise ValueError(f'Unsupported layer {type(layer).__name__}')
  # Inputs are concatenated as [latent, label]; the converter relies on it.
  if [i.name for i in model.inputs] != ['latent_input', 'decoder_label_input']:
    raise ValueError(f'Unexpected input order: {model.inputs}')
  return layers


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--gnm-shape-dir', required=True, type=pathlib.Path)
  parser.add_argument('--out', required=True, type=pathlib.Path)
  args = parser.parse_args()

  data_dir = args.gnm_shape_dir / 'data' / 'semantic_sampler'
  arrays = {}
  for prefix, filename in (
      ('expression', 'expression_decoder_model.h5'),
      ('identity', 'identity_decoder_model.h5'),
  ):
    model = tf.keras.models.load_model(str(data_dir / filename), compile=False)
    layers = _dense_layers(model)
    for i, (weights, bias, activation) in enumerate(layers):
      expected = 'linear' if i == len(layers) - 1 else 'relu'
      if activation != expected:
        raise ValueError(f'{prefix} layer {i}: {activation} != {expected}')
      arrays[f'{prefix}_W{i}'] = weights.astype(np.float32)
      arrays[f'{prefix}_b{i}'] = bias.astype(np.float32)
    arrays[f'{prefix}_num_layers'] = np.int32(len(layers))
    arrays[f'{prefix}_latent_dim'] = np.int32(model.inputs[0].shape[-1])
    arrays[f'{prefix}_label_dim'] = np.int32(model.inputs[1].shape[-1])

    # Self-check against Keras.
    rng = np.random.default_rng(0)
    z = rng.normal(size=(8, model.inputs[0].shape[-1])).astype(np.float32)
    c = rng.random((8, model.inputs[1].shape[-1])).astype(np.float32)
    h = np.concatenate([z, c], axis=1)
    for i, (weights, bias, _) in enumerate(layers):
      h = h @ weights + bias
      if i < len(layers) - 1:
        h = np.maximum(h, 0.0)
    err = np.abs(h - np.asarray(model([z, c], training=False))).max()
    print(f'{prefix}: {len(layers)} dense layers, max |numpy - keras| = {err:.2e}')
    if err > 1e-4:
      raise ValueError('NumPy decoder does not match Keras.')

  args.out.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(args.out, **arrays)
  print(f'Wrote {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)')


if __name__ == '__main__':
  main()
