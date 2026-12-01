"""Renders the README images. Run via tools/render_readme_images.sh."""

import os
import sys

import addon_utils
import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import studio  # pylint: disable=g-import-not-at-top,wrong-import-position

MODULE = 'bl_ext.user_default.genome'
OUT = sys.argv[sys.argv.index('--') + 1]
ONLY = sys.argv[sys.argv.index('--') + 2:] or ['hero', 'expressions']

addon_utils.enable(MODULE, default_set=True)
rig = sys.modules[f'{MODULE}.rig']
semantic = sys.modules[f'{MODULE}.core.semantic']

SKIN_TONES = [(0.80, 0.57, 0.47), (0.45, 0.28, 0.19), (0.72, 0.50, 0.38),
              (0.30, 0.18, 0.12), (0.62, 0.42, 0.30)]
IRIS = [(0.22, 0.12, 0.06), (0.05, 0.03, 0.02), (0.10, 0.20, 0.28),
        (0.08, 0.05, 0.03), (0.18, 0.20, 0.10)]


def tint(head, skin, iris):
  for slot in head.material_slots:
    mat = slot.material.copy()
    slot.material = mat
    bsdf = mat.node_tree.nodes.get('Principled BSDF')
    if bsdf is None:
      continue
    if mat.name.startswith('GNM Skin'):
      bsdf.inputs['Base Color'].default_value = (*skin, 1)
    elif mat.name.startswith('GNM Iris'):
      bsdf.inputs['Base Color'].default_value = (*iris, 1)


def add(seed, weights, expression=None, value=0.0, x=0.0):
  bpy.context.scene.cursor.location = (x, 0.0, 0.0)
  bpy.ops.genome.add_head(start='TEMPLATE')
  head = bpy.context.active_object
  identity = semantic.sampler().identity_vector(*weights, seed=seed)
  rig.set_identity(head, identity)
  rig.sync_joints(bpy.context, head)
  if expression:
    for name, v in expression.items():
      head.data.shape_keys.key_blocks[name].value = v
  return head


def hero():
  studio.clear_scene()
  people = [
      (3, ([1, 0], [0, 0, 1, 0]), {'exp_happy': 0.7}),
      (8, ([0, 1], [0, 0, 0, 1]), {'exp_surprise': 0.5}),
      (5, ([1, 0], [0, 1, 0, 0]), {'exp_smile_wide': 0.45}),
      (12, ([0, 1], [1, 0, 0, 0]), {'exp_squint': 0.5, 'exp_happy': 0.3}),
      (21, ([1, 0], [0.5, 0, 0, 0.5]), {'exp_pucker': 0.6}),
  ]
  spacing = 0.27
  for i, (seed, weights, expression) in enumerate(people):
    x = (i - 2) * spacing
    head = add(seed, weights, expression, x=x)
    tint(head, SKIN_TONES[i], IRIS[i])
    rig_obj = head.genome.rig
    rig_obj.pose.bones['head'].rotation_mode = 'XYZ'
    rig_obj.pose.bones['head'].rotation_euler = (0.0, (i - 2) * -0.12, 0.0)
  studio.setup_studio(target=(0.0, 0.0, 0.24), distance=3.0,
                      resolution=(2000, 760), ortho_scale=1.42,
                      view=(0.0, -1.0, 0.08))
  studio.render(os.path.join(OUT, 'hero.png'))


def expressions():
  studio.clear_scene()
  shots = [('Neutral', {}), ('Happy', {'exp_happy': 1.0}),
           ('Surprise', {'exp_surprise': 1.0}), ('Pucker', {'exp_pucker': 1.0}),
           ('Wink', {'exp_wink_left': 1.0}),
           ('Disgust', {'exp_disgust': 1.0, 'exp_snarl': 0.6})]
  spacing = 0.27
  for i, (_, expression) in enumerate(shots):
    head = add(4, ([0.3, 0.7], [0.2, 0.3, 0.3, 0.2]), expression,
               x=(i - 2.5) * spacing)
    tint(head, SKIN_TONES[4], IRIS[0])
  studio.setup_studio(target=(0.0, 0.0, 0.26), distance=3.0,
                      resolution=(2400, 620), ortho_scale=1.66,
                      view=(0.0, -1.0, 0.05))
  studio.render(os.path.join(OUT, 'expressions.png'))


for name in ONLY:
  globals()[name]()
