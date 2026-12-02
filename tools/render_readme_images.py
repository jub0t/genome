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
ENGINE = os.environ.get('GENOME_RENDER_ENGINE', 'CYCLES')
ONLY = sys.argv[sys.argv.index('--') + 2:] or ['hero', 'closeup', 'expressions']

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


def typical_identities(names, candidates=300, band=(30, 60)):
    """One natural-looking identity per phenotype group.

    Samples each group at the generator's normal temperature, keeps only
    faces in a middle band of distance from the group's average (neither the
    bland mean face nor the tails, which drift towards caricature), then picks
    one per group so that the chosen people differ as individuals.
    """
    model = rig.get_model()
    sampler = semantic.sampler()
    skin = model.vertex_group_mask('skin')

    def shape(identity):
      return model.identity_offsets(identity)[skin].reshape(-1)

    pools = {}
    for n in names:
      labels = PHENOTYPES[n][0]
      mean = shape(sampler.identity_vector(*labels))
      samples = []
      for seed in range(candidates):
        identity = sampler.identity_vector(*labels, seed=seed)
        geometry = shape(identity)
        samples.append((float(np.linalg.norm(geometry - mean)), identity,
                        geometry))
      distances = np.array([d for d, _, _ in samples])
      low, high = np.percentile(distances, band)
      pools[n] = [c for c in samples if low <= c[0] <= high]
    chosen = {names[0]: pools[names[0]][0]}
    for n in names[1:]:
      chosen[n] = max(pools[n], key=lambda c: min(
          np.linalg.norm(c[2] - o[2]) for o in chosen.values()))
    return {n: chosen[n][1] for n in names}


def stitch(paths, out_path):
    """Joins RGBA renders left to right into one transparent strip."""
    tiles = []
    for path in paths:
      image = bpy.data.images.load(path)
      w, h = image.size
      px = np.empty(w * h * 4, dtype=np.float32)
      image.pixels.foreach_get(px)
      tiles.append(px.reshape(h, w, 4))
      bpy.data.images.remove(image)
    strip = np.concatenate(tiles, axis=1)
    h, w = strip.shape[:2]
    result = bpy.data.images.new('strip', w, h, alpha=True)
    result.pixels.foreach_set(strip.reshape(-1))
    result.filepath_raw = out_path
    result.file_format = 'PNG'
    result.save()
    for path in paths:
      os.remove(path)


def portrait(name, identity, expression, out_path, turn=0.42):
    """A three-quarter portrait of one head on a transparent background."""
    studio.clear_scene()
    bpy.ops.genome.add_head(start='TEMPLATE')
    head = bpy.context.active_object
    rig.set_identity(head, identity)
    rig.sync_joints(bpy.context, head)
    for key, value in expression.items():
      head.data.shape_keys.key_blocks[key].value = value
    _, skin, iris, brows = PHENOTYPES[name]
    tint(head, skin, iris, brows)
    eyes = [b.head_local for b in head.genome.rig.data.bones
            if b.name.startswith('eye')]
    eye_z = sum(e.z for e in eyes) / len(eyes)
    studio.setup_studio(target=(0.0, 0.0, eye_z - 0.035), distance=1.05,
                        lens=85, resolution=(720, 900),
                        view=(-turn, -1.0, 0.04), engine=ENGINE)
    scene = bpy.context.scene
    scene.render.film_transparent = True
    scene.render.image_settings.color_mode = 'RGBA'
    # Look at the camera, as in a portrait.
    head.genome.gaze_target.location = (
        scene.camera.location - head.genome.rig.location)
    studio.render(out_path)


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
  names = list(PHENOTYPES)
  identities = typical_identities(names)
  expressions = [{'exp_happy': 0.35}, {}, {'exp_happy': 0.2},
                 {'exp_smile_wide': 0.15}, {}]
  tiles = []
  for i, name in enumerate(names):
    path = os.path.join(OUT, f'_tile{i}.png')
    portrait(name, identities[name], expressions[i], path)
    tiles.append(path)
  stitch(tiles, os.path.join(OUT, 'hero.png'))


def closeup():
  """Skin detail at full resolution."""
  name = 'f_middle_eastern'
  identity = typical_identities([name])[name]
  path = os.path.join(OUT, 'skin.png')
  portrait(name, identity, {'exp_happy': 0.25}, path, turn=0.3)
  scene = bpy.context.scene
  scene.camera.data.lens = 135
  scene.render.resolution_x, scene.render.resolution_y = 1400, 900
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
