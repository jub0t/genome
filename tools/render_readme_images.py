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

# Linear-RGB albedos and iris colours, chosen per phenotype for the demo.
PHENOTYPES = {
    # name: ((gender weights, ethnicity weights), skin, iris, brows)
    'm_white': (([0, 1], [0, 0, 1, 0]), (0.55, 0.36, 0.27), (0.09, 0.17, 0.26),
                (0.07, 0.045, 0.025)),
    'f_black': (([1, 0], [0, 0, 0, 1]), (0.075, 0.04, 0.024),
                (0.04, 0.022, 0.012), (0.008, 0.006, 0.005)),
    'm_asian': (([0, 1], [0, 1, 0, 0]), (0.45, 0.29, 0.18), (0.05, 0.03, 0.017),
                (0.012, 0.009, 0.007)),
    'f_middle_eastern': (([1, 0], [1, 0, 0, 0]), (0.31, 0.19, 0.11),
                         (0.1, 0.06, 0.025), (0.012, 0.008, 0.006)),
    'm_black': (([0, 1], [0, 0, 0, 1]), (0.15, 0.085, 0.05),
                (0.05, 0.028, 0.015), (0.01, 0.007, 0.006)),
}


def distinct_identities(names, candidates=400, shortlist=40, temperature=1.1):
    """One identity per phenotype, chosen to look as different as possible.

    For each phenotype, keep the candidates that lean furthest along the
    direction separating that phenotype from the average of all of them, then
    greedily pick one per phenotype maximising the minimum distance between
    the chosen faces.
    """
    model = rig.get_model()
    sampler = semantic.sampler()
    skin = model.vertex_group_mask('skin')

    def shape(identity):
      return model.identity_offsets(identity)[skin].reshape(-1)

    means = {n: shape(sampler.identity_vector(*PHENOTYPES[n][0])) for n in names}
    overall = np.mean(list(means.values()), axis=0)
    pools = {}
    for n in names:
      direction = means[n] - overall
      direction /= np.linalg.norm(direction) + 1e-12
      scored = []
      for seed in range(candidates):
        identity = sampler.identity_vector(*PHENOTYPES[n][0], seed=seed,
                                           temperature=temperature)
        geometry = shape(identity)
        scored.append((float((geometry - overall) @ direction), identity,
                       geometry))
      scored.sort(key=lambda t: -t[0])
      pools[n] = scored[:shortlist]
    chosen = {names[0]: pools[names[0]][0]}
    for n in names[1:]:
      chosen[n] = max(pools[n], key=lambda c: min(
          np.linalg.norm(c[2] - o[2]) for o in chosen.values()))
    return {n: chosen[n][1] for n in names}


def tint(head, skin, iris, brow=None):
  """Per-head copies of the skin and iris materials with these colours."""
  for slot in head.material_slots:
    if not slot.material.name.startswith(('GNM Skin', 'GNM Iris')):
      continue
    mat = slot.material.copy()
    slot.material = mat
    node = mat.node_tree.nodes['GNM Shader']
    if 'Skin Tone' in node.inputs:
      node.inputs['Skin Tone'].default_value = (*skin, 1)
      if brow is not None:
        node.inputs['Brow Color'].default_value = (*brow, 1)
    else:
      node.inputs['Iris Color'].default_value = (*iris, 1)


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
  names = list(PHENOTYPES)
  identities = distinct_identities(names)
  expressions = [{'exp_happy': 0.6}, {'exp_smile_wide': 0.35},
                 {'exp_surprise': 0.35}, {'exp_happy': 0.3, 'exp_squint': 0.3},
                 {}]
  spacing = 0.27
  for i, name in enumerate(names):
    bpy.context.scene.cursor.location = ((i - 2) * spacing, 0.0, 0.0)
    bpy.ops.genome.add_head(start='TEMPLATE')
    head = bpy.context.active_object
    rig.set_identity(head, identities[name])
    rig.sync_joints(bpy.context, head)
    for key, value in expressions[i].items():
      head.data.shape_keys.key_blocks[key].value = value
    _, skin, iris, brows = PHENOTYPES[name]
    tint(head, skin, iris, brows)
    bone = head.genome.rig.pose.bones['head']
    bone.rotation_mode = 'XYZ'
    bone.rotation_euler = (0.0, (i - 2) * -0.12, 0.0)
  studio.setup_studio(target=(0.0, 0.0, 0.24), distance=3.0,
                      resolution=(2000, 760), ortho_scale=1.42,
                      view=(0.0, -1.0, 0.08))
  bpy.context.scene.render.film_transparent = True
  bpy.context.scene.render.image_settings.color_mode = 'RGBA'
  path = os.path.join(OUT, 'hero.png')
  studio.render(path)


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
    _, skin, iris, brows = PHENOTYPES['f_middle_eastern']
    tint(head, skin, iris, brows)
  studio.setup_studio(target=(0.0, 0.0, 0.26), distance=3.0,
                      resolution=(2400, 620), ortho_scale=1.66,
                      view=(0.0, -1.0, 0.05))
  bpy.context.scene.render.film_transparent = True
  bpy.context.scene.render.image_settings.color_mode = 'RGBA'
  path = os.path.join(OUT, 'expressions.png')
  studio.render(path)


for name in ONLY:
  globals()[name]()
