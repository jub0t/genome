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
    # (gender weights, ethnicity weights): (skin, iris)
    'm_white': (([0, 1], [0, 0, 1, 0]), (0.74, 0.52, 0.43), (0.09, 0.17, 0.26)),
    'f_black': (([1, 0], [0, 0, 0, 1]), (0.22, 0.12, 0.08), (0.05, 0.03, 0.015)),
    'm_asian': (([0, 1], [0, 1, 0, 0]), (0.70, 0.48, 0.31), (0.06, 0.035, 0.02)),
    'f_middle_eastern': (([1, 0], [1, 0, 0, 0]), (0.50, 0.32, 0.19),
                         (0.13, 0.08, 0.035)),
    'm_black': (([0, 1], [0, 0, 0, 1]), (0.30, 0.17, 0.11), (0.06, 0.035, 0.02)),
}
BACKGROUND = (0x1F / 255, 0x3A / 255, 0x5F / 255)  # Navy, sRGB.
CORNER_RADIUS = 40  # Pixels.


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


def round_corners(path, color=BACKGROUND, radius=CORNER_RADIUS):
    """Composites a transparent render onto a rounded rectangle, in place."""
    image = bpy.data.images.load(path)
    w, h = image.size
    px = np.empty(w * h * 4, dtype=np.float32)
    image.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)
    alpha = px[..., 3:4]
    rgb = px[..., :3] * alpha + np.array(color, np.float32) * (1 - alpha)
    y, x = np.mgrid[0:h, 0:w] + 0.5
    cx = np.clip(x, radius, w - radius)
    cy = np.clip(y, radius, h - radius)
    inside = np.clip(radius - np.hypot(x - cx, y - cy) + 0.5, 0, 1)
    out = np.dstack([rgb, inside]).astype(np.float32)
    result = bpy.data.images.new('rounded', w, h, alpha=True)
    result.pixels.foreach_set(out.reshape(-1))
    result.filepath_raw = path
    result.file_format = 'PNG'
    result.save()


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
    _, skin, iris = PHENOTYPES[name]
    tint(head, skin, iris)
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
  round_corners(path)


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
    _, skin, iris = PHENOTYPES['f_middle_eastern']
    tint(head, skin, iris)
  studio.setup_studio(target=(0.0, 0.0, 0.26), distance=3.0,
                      resolution=(2400, 620), ortho_scale=1.66,
                      view=(0.0, -1.0, 0.05))
  bpy.context.scene.render.film_transparent = True
  bpy.context.scene.render.image_settings.color_mode = 'RGBA'
  path = os.path.join(OUT, 'expressions.png')
  studio.render(path)
  round_corners(path)


for name in ONLY:
  globals()[name]()
