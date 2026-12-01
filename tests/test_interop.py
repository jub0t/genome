"""Parameters exported from Blender reproduce Blender's mesh in google/gnm.

Runs Blender headless (isolated user directory) to pose a head and export
its parameters, then evaluates them with the official gnm.shape package.

    python -m pytest tests/test_interop.py -q
"""

import json
import os
import pathlib
import shutil
import subprocess
import tempfile

import numpy as np
import pytest

gnm_numpy = pytest.importorskip('gnm.shape.gnm_numpy')

ROOT = pathlib.Path(__file__).resolve().parents[1]
BLENDER = os.environ.get(
    'BLENDER', '/Applications/Blender.app/Contents/MacOS/Blender')


@pytest.mark.skipif(not shutil.which(BLENDER) and not os.path.exists(BLENDER),
                    reason='Blender not found (set $BLENDER)')
def test_exported_parameters_match_official_package():
  with tempfile.TemporaryDirectory() as work:
    env = dict(os.environ, BLENDER_USER_RESOURCES=f'{work}/user')
    run = lambda *a: subprocess.run(  # pylint: disable=unnecessary-lambda-assignment
        [BLENDER, '--factory-startup', *a], env=env, check=True,
        capture_output=True)
    run('--command', 'extension', 'build', '--source-dir', str(ROOT / 'addon'),
        '--output-dir', work)
    zip_path = next(pathlib.Path(work).glob('*.zip'))
    run('--command', 'extension', 'install-file', '-r', 'user_default',
        str(zip_path))
    params, verts = f'{work}/params.json', f'{work}/verts.npy'
    run('-b', '--python', str(ROOT / 'tests' / 'blender_export_for_interop.py'),
        '--', params, verts)
    with open(params) as f:
      p = json.load(f)
    blender = np.load(verts)

  gnm = gnm_numpy.GNM.from_remote(
      version=gnm_numpy.GNMMajorVersion.V3, variant=gnm_numpy.GNMVariant.HEAD)
  v = gnm(*(np.asarray(p[k], np.float32)
            for k in ('identity', 'expression', 'rotations', 'translation')))
  v_blender_axes = np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1)
  assert np.abs(v_blender_axes - blender).max() < 2e-5  # metres
