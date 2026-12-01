# Copyright 2026 The Genome Authors.
# Licensed under the Apache License, Version 2.0.
"""Builds and updates native Blender data for GNM heads.

A head is a regular Blender rig, so it renders, animates and exports (FBX,
glTF, USD) without this addon:

  * Mesh: GNM quads in Blender space (Z-up), UDIM + per-region UV maps,
    semantic vertex groups, region materials.
  * Shape keys, all relative to `Basis` (the GNM template):
      - `gnm_identity`: template + identity offsets. Its value is the identity
        strength (values above 1 caricature the face).
      - `exp_<name>`: one per semantic expression class.
      - `exp_pupil_dilation`: GNM's pupil component.
      - `gnm_custom_expression`: any 383-D expression (sliders, imports, fits).
    GNM is linear before skinning, so summing shape keys is exact.
  * Armature with bones neck / head / eye.L / eye.R and GNM's skinning weights.
    Blender's armature deform is linear blend skinning about the bone heads,
    which matches GNM exactly as long as the bone heads sit on the identity's
    joints (`sync_joints`).
"""

from __future__ import annotations

import math
import time

import bpy
from mathutils import Matrix, Quaternion, Vector
import numpy as np

from . import materials as procedural
from .core import gnm_model
from .core import semantic
from .core import skin as skin_masks

IDENTITY_KEY = 'gnm_identity'
CUSTOM_EXPRESSION_KEY = 'gnm_custom_expression'
PUPIL_KEY = 'exp_pupil_dilation'
EXPRESSION_KEY_PREFIX = 'exp_'
EXPRESSION_VECTORS_PROP = 'genome_expression_vectors'

JOINT_TO_BONE = {
    'neck': 'neck',
    'head': 'head',
    'left_eye': 'eye.L',
    'right_eye': 'eye.R',
}

C = Matrix(gnm_model.GNM_TO_BLENDER.tolist())  # GNM -> Blender rotation.
C_INV = C.transposed()

# Face material regions, applied in order (later ones win).
MATERIALS = (
    # name, vertex-group expression, base colour, roughness, subsurface
    ('Skin', None, (0.80, 0.57, 0.47), 0.45, 0.15),
    ('Mouth', ('mouth_sock',), (0.30, 0.07, 0.07), 0.50, 0.20),
    ('Tongue', ('tongue',), (0.70, 0.30, 0.32), 0.40, 0.30),
    ('Gums', ('gums',), (0.70, 0.30, 0.30), 0.35, 0.30),
    ('Teeth', ('teeth',), (0.88, 0.85, 0.76), 0.25, 0.20),
    ('Cornea', ('eye_exteriors',), (1.00, 1.00, 1.00), 0.02, 0.00),
    ('Sclera', ('eye_interiors',), (0.88, 0.85, 0.80), 0.35, 0.10),
    ('Iris', ('irises',), (0.22, 0.12, 0.06), 0.40, 0.00),
    ('Pupil', ('pupils',), (0.005, 0.005, 0.005), 0.30, 0.00),
)


# --------------------------------------------------------------------------
# Model access.
# --------------------------------------------------------------------------
class ModelMissingError(RuntimeError):
  pass


def model_path() -> str:
  addon = bpy.context.preferences.addons.get(__package__)
  custom = addon.preferences.model_path if addon and addon.preferences else ''
  path = bpy.path.abspath(custom) if custom else ''
  if path:
    return path
  return str(gnm_model.default_model_path())


def get_model() -> gnm_model.GNMHead:
  path = model_path()
  try:
    return gnm_model.load(path)
  except FileNotFoundError as e:
    raise ModelMissingError(
        f'GNM model not found at {path}. Download it from the Genome add-on '
        'preferences, or point the preferences at gnm_head.npz.'
    ) from e


def model_available() -> bool:
  import os  # pylint: disable=g-import-not-at-top
  return os.path.isfile(model_path())


# --------------------------------------------------------------------------
# Head lookup and parameters.
# --------------------------------------------------------------------------
def find_head(obj):
  """Returns the GNM head mesh for an object (the head itself or its rig)."""
  if obj is None:
    return None
  if obj.type == 'MESH' and obj.genome.is_head:
    return obj
  if obj.type == 'ARMATURE':
    for child in obj.children:
      if child.type == 'MESH' and child.genome.is_head:
        return child
  if obj.type == 'EMPTY' and obj.parent is not None:
    return find_head(obj.parent)
  return None


def get_identity(head) -> np.ndarray:
  model = get_model()
  flat = np.array(head.genome.identity, dtype=np.float32).reshape(-1)
  return flat[: model.identity_dim]


def set_identity(head, identity: np.ndarray, write: bool = True):
  flat = np.zeros(len(head.genome.identity) * 32, dtype=np.float32)
  flat[: len(identity)] = identity
  head.genome.identity.foreach_set(flat)
  if write:
    write_identity(head)


def get_custom_expression(head) -> np.ndarray:
  model = get_model()
  flat = np.array(head.genome.custom_expression, dtype=np.float32).reshape(-1)
  return flat[: model.expression_dim]


def set_custom_expression(head, expression: np.ndarray, write: bool = True):
  flat = np.zeros(len(head.genome.custom_expression) * 32, dtype=np.float32)
  flat[: len(expression)] = expression
  head.genome.custom_expression.foreach_set(flat)
  if write:
    write_custom_expression(head)


def shape_key(head, name):
  keys = head.data.shape_keys
  return keys.key_blocks.get(name) if keys else None


def identity_strength(head) -> float:
  key = shape_key(head, IDENTITY_KEY)
  return key.value if key and not key.mute else 1.0


def expression_vectors(head) -> dict[str, np.ndarray]:
  stored = head.get(EXPRESSION_VECTORS_PROP, {})
  return {k: np.array(v, dtype=np.float32) for k, v in stored.items()}


def current_expression(head) -> np.ndarray:
  """The full 383-D expression the shape keys currently add up to."""
  model = get_model()
  total = np.zeros(model.expression_dim, dtype=np.float32)
  for name, vector in expression_vectors(head).items():
    key = shape_key(head, name)
    if key is not None and not key.mute:
      total += key.value * vector
  key = shape_key(head, CUSTOM_EXPRESSION_KEY)
  if key is not None and not key.mute:
    total += key.value * get_custom_expression(head)
  return total


# --------------------------------------------------------------------------
# Writing geometry.
# --------------------------------------------------------------------------
def _blender_coords(model, offsets_gnm=None) -> np.ndarray:
  points = model.template_vertices
  if offsets_gnm is not None:
    points = points + offsets_gnm
  return np.ascontiguousarray(gnm_model.to_blender(points), dtype=np.float32)


def _write_key(head, name, coords: np.ndarray):
  key = shape_key(head, name)
  if key is None:
    return False
  key.data.foreach_set('co', coords.reshape(-1))
  return True


def _tag(head):
  head.data.update()
  if head.data.shape_keys:
    head.data.shape_keys.update_tag()
  head.update_tag()


def write_identity(head):
  model = get_model()
  coords = _blender_coords(model, model.identity_offsets(get_identity(head)))
  if not _write_key(head, IDENTITY_KEY, coords):
    head.data.vertices.foreach_set('co', coords.reshape(-1))
  _tag(head)
  if head.genome.rig is not None:
    request_joint_sync(head)


def write_custom_expression(head):
  model = get_model()
  offsets = model.expression_offsets(get_custom_expression(head))
  _write_key(head, CUSTOM_EXPRESSION_KEY, _blender_coords(model, offsets))
  _tag(head)


def forget_expression_key(head, name: str):
  stored = dict(head.get(EXPRESSION_VECTORS_PROP, {}))
  stored.pop(name, None)
  head[EXPRESSION_VECTORS_PROP] = stored


def write_expression_key(head, name: str, vector: np.ndarray):
  model = get_model()
  offsets = model.expression_offsets(vector)
  _write_key(head, name, _blender_coords(model, offsets))
  stored = dict(head.get(EXPRESSION_VECTORS_PROP, {}))
  stored[name] = vector.astype(np.float32).tolist()
  head[EXPRESSION_VECTORS_PROP] = stored
  _tag(head)


# --------------------------------------------------------------------------
# Building.
# --------------------------------------------------------------------------
def _add_vertex_group(obj, name, weights, threshold=1e-4):
  group = obj.vertex_groups.new(name=name)
  nonzero = np.where(weights > threshold)[0]
  if not len(nonzero):
    return group
  values = np.round(weights[nonzero], 4)
  order = np.argsort(values, kind='stable')
  values, nonzero = values[order], nonzero[order]
  splits = np.flatnonzero(np.diff(values)) + 1
  for indices, value in zip(np.split(nonzero, splits), values[np.r_[0, splits]]):
    group.add(indices.tolist(), float(value), 'REPLACE')
  return group


def _make_material(name, color, roughness, subsurface):
  mat = bpy.data.materials.new(f'GNM {name}')
  if mat.node_tree is None:
    mat.use_nodes = True
  tree = mat.node_tree
  bsdf = tree.nodes.get('Principled BSDF')
  output = tree.nodes.get('Material Output')
  mat.diffuse_color = (*color, 1.0)
  mat.roughness = roughness
  if name == 'Cornea':
    # Clear coat over the eye: transparent + Fresnel-weighted gloss. Works in
    # EEVEE and Cycles without refraction settings.
    tree.nodes.remove(bsdf)
    transparent = tree.nodes.new('ShaderNodeBsdfTransparent')
    glossy = tree.nodes.new('ShaderNodeBsdfGlossy')
    glossy.inputs['Roughness'].default_value = roughness
    fresnel = tree.nodes.new('ShaderNodeFresnel')
    fresnel.inputs['IOR'].default_value = 1.376
    mix = tree.nodes.new('ShaderNodeMixShader')
    tree.links.new(fresnel.outputs['Fac'], mix.inputs['Fac'])
    tree.links.new(transparent.outputs['BSDF'], mix.inputs[1])
    tree.links.new(glossy.outputs['BSDF'], mix.inputs[2])
    tree.links.new(mix.outputs['Shader'], output.inputs['Surface'])
    for i, node in enumerate((fresnel, transparent, glossy)):
      node.location = (-300, 200 - 150 * i)
    if hasattr(mat, 'surface_render_method'):
      mat.surface_render_method = 'DITHERED'
    mat.diffuse_color = (0.9, 0.9, 0.95, 0.15)
    return mat
  bsdf.inputs['Base Color'].default_value = (*color, 1.0)
  bsdf.inputs['Roughness'].default_value = roughness
  bsdf.inputs['Subsurface Weight'].default_value = subsurface
  bsdf.inputs['Subsurface Radius'].default_value = (1.0, 0.35, 0.2)
  bsdf.inputs['Subsurface Scale'].default_value = 0.004  # metres
  # An unlinked UDIM texture node, connected by "Load UDIM Textures".
  tex = tree.nodes.new('ShaderNodeTexImage')
  tex.name = tex.label = 'GNM UDIM'
  tex.location = (-400, 300)
  return mat


def _build_materials(obj, model):
  face_material = np.zeros(len(model.quads), dtype=np.int32)
  template = gnm_model.to_blender(model.template_vertices)
  size = template.max(axis=0) - template.min(axis=0)
  for index, (name, groups, color, roughness, subsurface) in enumerate(
      MATERIALS
  ):
    if name == 'Skin':
      mat = procedural.make_skin_material(size)
    elif name == 'Iris':
      mat = procedural.make_iris_material(color)
    else:
      mat = _make_material(name, color, roughness, subsurface)
    obj.data.materials.append(mat)
    if groups is not None and all(
        g in model.vertex_group_names for g in groups
    ):
      face_material[model.quad_mask(*groups)] = index
  obj.data.polygons.foreach_set('material_index', face_material)


def _build_mesh(name, model, *, vertex_groups=True, materials=True):
  mesh = bpy.data.meshes.new(name)
  verts = _blender_coords(model)
  mesh.from_pydata(verts.tolist(), [], model.quads.tolist())
  mesh.update(calc_edges=True)
  udim = mesh.uv_layers.new(name='UDIM')
  udim.data.foreach_set('uv', model.quad_uvs_udim.reshape(-1))
  regions = mesh.uv_layers.new(name='GNM_regions')
  regions.data.foreach_set('uv', model.quad_uvs.reshape(-1))
  mesh.uv_layers.active = udim
  udim.active_render = True
  if hasattr(mesh, 'shade_smooth'):
    mesh.shade_smooth()
  else:
    mesh.polygons.foreach_set('use_smooth', [True] * len(mesh.polygons))
  obj = bpy.data.objects.new(name, mesh)
  if vertex_groups:
    for group_name, weights in zip(model.vertex_group_names, model.vertex_groups):
      _add_vertex_group(obj, group_name, weights)
  _add_shading_attributes(mesh, model)
  if materials:
    _build_materials(obj, model)
  return obj


_SHADING_CACHE = {}


def _add_shading_attributes(mesh, model):
  """Anatomical masks and iris coordinates for the procedural shaders."""
  key = id(model)
  if key not in _SHADING_CACHE:
    _SHADING_CACHE.clear()
    _SHADING_CACHE[key] = (skin_masks.region_masks(model),
                           skin_masks.iris_polar(model))
  regions, iris = _SHADING_CACHE[key]
  attribute = mesh.color_attributes.new(
      procedural.REGIONS_ATTRIBUTE, 'FLOAT_COLOR', 'POINT')
  attribute.data.foreach_set('color', regions.reshape(-1))
  attribute = mesh.attributes.new(procedural.IRIS_ATTRIBUTE, 'FLOAT2', 'POINT')
  attribute.data.foreach_set('vector', iris.reshape(-1))


def _bone_frames(model, joints_blender):
  """(head, tail) per joint: neck/head point up, eyes point forward (-Y)."""
  frames = []
  for j, joint_name in enumerate(model.joint_names):
    head = Vector(joints_blender[j])
    if 'eye' in joint_name:
      tail = head + Vector((0.0, -0.025, 0.0))
    elif joint_name == 'neck' and model.num_joints > 1:
      tail = head + Vector((0.0, 0.0, max(joints_blender[1][2] - head.z, 0.03)))
    else:
      tail = head + Vector((0.0, 0.0, 0.18))
    frames.append((head, tail))
  return frames


def _with_object_mode(context, obj, mode, fn):
  """Runs fn() with obj in `mode` (EDIT/POSE), restoring the previous mode."""
  view_layer = context.view_layer
  previous_active = view_layer.objects.active
  previous_mode = obj.mode
  hidden, hidden_viewport = obj.hide_get(), obj.hide_viewport
  obj.hide_viewport = False
  obj.hide_set(False)
  override = dict(
      active_object=obj,
      object=obj,
      selected_objects=[obj],
      selected_editable_objects=[obj],
  )
  try:
    view_layer.objects.active = obj
    with context.temp_override(**override):
      if obj.mode != mode:
        bpy.ops.object.mode_set(mode=mode)
      fn()
      if previous_mode != mode:
        bpy.ops.object.mode_set(mode=previous_mode)
  finally:
    view_layer.objects.active = previous_active
    obj.hide_viewport = hidden_viewport
    obj.hide_set(hidden)


def _build_armature(context, name, model, joints_blender, collection):
  data = bpy.data.armatures.new(f'{name}_rig')
  data.display_type = 'OCTAHEDRAL'
  rig = bpy.data.objects.new(f'{name}_rig', data)
  rig.show_in_front = True
  collection.objects.link(rig)

  def make_bones():
    bones = []
    for j, (head, tail) in enumerate(_bone_frames(model, joints_blender)):
      bone = data.edit_bones.new(JOINT_TO_BONE.get(
          model.joint_names[j], model.joint_names[j]))
      bone.head, bone.tail, bone.roll = head, tail, 0.0
      parent = model.joint_parents[j]
      if 0 <= parent < j:
        bone.parent = bones[parent]
      bones.append(bone)

  _with_object_mode(context, rig, 'EDIT', make_bones)
  for pose_bone in rig.pose.bones:
    pose_bone.rotation_mode = 'QUATERNION'
  _apply_control_shapes(rig)
  return rig


# Ring controls instead of octahedra in front of the face:
# bone name -> (radius, offset along the bone, palette).
_CONTROL_SHAPES = {
    'neck': (0.068, 0.0, 'THEME04'),
    'head': (0.112, 0.155, 'THEME04'),  # Crown height, clear of the eyes.
    'eye.L': (0.013, 0.034, 'THEME09'),
    'eye.R': (0.013, 0.034, 'THEME09'),
}


def _ring_widget():
  """A unit circle in the bone's XZ plane, shared by every GNM rig."""
  name = 'WGT-GNM_ring'
  widget = bpy.data.objects.get(name)
  if widget is not None and widget.type == 'MESH':
    return widget
  count = 32
  angles = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
  verts = [(float(np.cos(a)), 0.0, float(np.sin(a))) for a in angles]
  edges = [(i, (i + 1) % count) for i in range(count)]
  mesh = bpy.data.meshes.new(name)
  mesh.from_pydata(verts, edges, [])
  widget = bpy.data.objects.new(name, mesh)
  widget.use_fake_user = True  # Not in any scene; keep it when saving.
  return widget


def _apply_control_shapes(rig):
  widget = _ring_widget()
  for name, (radius, offset, palette) in _CONTROL_SHAPES.items():
    pose_bone = rig.pose.bones.get(name)
    if pose_bone is None:
      continue
    pose_bone.custom_shape = widget
    pose_bone.use_custom_shape_bone_size = False
    pose_bone.custom_shape_scale_xyz = (radius, radius, radius)
    pose_bone.custom_shape_translation = (0.0, offset, 0.0)
    if hasattr(pose_bone, 'color'):
      pose_bone.color.palette = palette
    rig.data.bones[name].show_wire = True


def bone_names(model):
  return [JOINT_TO_BONE.get(n, n) for n in model.joint_names]


def build_head(
    context,
    name='GNM_Head',
    *,
    rig=True,
    expressions=True,
    materials=True,
    gaze=True,
    subdivision=False,
    identity=None,
    location=(0.0, 0.0, 0.0),
    vertex_groups=True,
    verbose=True,
):
  """Creates a GNM head (and rig) in the active collection; returns the mesh."""
  model = get_model()
  started = time.perf_counter()
  collection = context.collection or context.scene.collection
  obj = _build_mesh(name, model, vertex_groups=vertex_groups,
                    materials=materials)
  collection.objects.link(obj)
  obj.genome.is_head = True
  obj['genome_model_version'] = model.version

  # Shape keys.
  obj.shape_key_add(name='Basis', from_mix=False)
  key = obj.shape_key_add(name=IDENTITY_KEY, from_mix=False)
  key.slider_min, key.slider_max, key.value = 0.0, 2.0, 1.0
  if expressions:
    sampler = semantic.sampler()
    vectors = {}
    for index, (class_name, _) in enumerate(semantic.EXPRESSIONS):
      key = obj.shape_key_add(
          name=EXPRESSION_KEY_PREFIX + class_name, from_mix=False
      )
      key.slider_min, key.slider_max, key.value = 0.0, 1.0, 0.0
      vectors[key.name] = sampler.expression_vector(index)
    pupils = model.expression_ranges.get('pupils')
    if pupils:
      key = obj.shape_key_add(name=PUPIL_KEY, from_mix=False)
      key.slider_min, key.slider_max, key.value = -3.0, 3.0, 0.0
      vector = np.zeros(model.expression_dim, dtype=np.float32)
      vector[pupils[0]] = 1.0
      vectors[PUPIL_KEY] = vector
    for key_name, vector in vectors.items():
      write_expression_key(obj, key_name, vector)
  key = obj.shape_key_add(name=CUSTOM_EXPRESSION_KEY, from_mix=False)
  key.slider_min, key.slider_max, key.value = 0.0, 2.0, 1.0
  obj.active_shape_key_index = 0

  if identity is not None:
    set_identity(obj, identity, write=False)
  coords = _blender_coords(model, model.identity_offsets(get_identity(obj)))
  _write_key(obj, IDENTITY_KEY, coords)

  # Armature.
  if rig:
    for joint_name, weights in zip(model.joint_names, model.skinning_weights):
      _add_vertex_group(obj, JOINT_TO_BONE.get(joint_name, joint_name), weights)
    joints = gnm_model.to_blender(model.bind_joints(get_identity(obj)))
    rig_obj = _build_armature(context, name, model, joints, collection)
    rig_obj.location = location
    obj.parent = rig_obj
    obj.matrix_parent_inverse = Matrix.Identity(4)
    modifier = obj.modifiers.new('GNM Armature', 'ARMATURE')
    modifier.object = rig_obj
    obj.genome.rig = rig_obj
    if gaze:
      add_gaze_target(obj)
  else:
    obj.location = location

  if subdivision:
    modifier = obj.modifiers.new('Subdivision', 'SUBSURF')
    modifier.levels, modifier.render_levels = 0, 1

  _tag(obj)
  if verbose:
    print(f'Genome: built {obj.name} in '
          f'{time.perf_counter() - started:.2f}s')
  return obj


def add_gaze_target(head):
  rig = head.genome.rig
  if rig is None:
    return None
  eyes = [b for b in rig.data.bones if b.name.startswith('eye')]
  if not eyes:
    return None
  centre = sum((b.head_local for b in eyes), Vector()) / len(eyes)
  target = bpy.data.objects.new(f'{head.name}_gaze', None)
  target.empty_display_type = 'CIRCLE'
  target.empty_display_size = 0.035  # A circle empty already faces -Y.
  for collection in rig.users_collection:
    collection.objects.link(target)
  target.parent = rig
  target.location = centre + Vector((0.0, -0.6, 0.0))
  for bone in eyes:
    constraint = rig.pose.bones[bone.name].constraints.new('DAMPED_TRACK')
    constraint.name = 'GNM Gaze'
    constraint.target = target
    constraint.track_axis = 'TRACK_Y'
  head.genome.gaze_target = target
  return target


def gaze_constraints(head):
  rig = head.genome.rig
  if rig is None:
    return []
  return [
      c
      for pb in rig.pose.bones
      for c in pb.constraints
      if c.name.startswith('GNM Gaze')
  ]


# --------------------------------------------------------------------------
# Joint synchronisation (bone rest positions follow the identity).
# --------------------------------------------------------------------------
_pending_sync: dict[str, float] = {}
_SYNC_DELAY = 0.4


def request_joint_sync(head):
  head.genome.joints_dirty = True
  _pending_sync[head.name] = time.monotonic()
  if not bpy.app.timers.is_registered(_sync_timer):
    bpy.app.timers.register(_sync_timer, first_interval=_SYNC_DELAY)


def _sync_timer():
  now = time.monotonic()
  for name, changed in list(_pending_sync.items()):
    if now - changed < _SYNC_DELAY:
      continue
    head = bpy.data.objects.get(name)
    if head is None or not head.genome.is_head:
      _pending_sync.pop(name, None)
      continue
    try:
      if sync_joints(bpy.context, head):
        _pending_sync.pop(name, None)
    except Exception as e:  # pylint: disable=broad-except
      print(f'Genome: joint sync failed for {name}: {e}')
      _pending_sync.pop(name, None)
  return _SYNC_DELAY if _pending_sync else None


def target_joints(head) -> np.ndarray:
  """Bone head positions (armature space) the identity calls for."""
  model = get_model()
  identity = get_identity(head) * identity_strength(head)
  return gnm_model.to_blender(model.bind_joints(identity))


def joints_in_sync(head, tolerance=1e-6) -> bool:
  rig = head.genome.rig
  if rig is None:
    return True
  model = get_model()
  joints = target_joints(head)
  for name, joint in zip(bone_names(model), joints):
    bone = rig.data.bones.get(name)
    if bone is None or (bone.head_local - Vector(joint)).length > tolerance:
      return False
  return True


def sync_joints(context, head) -> bool:
  """Moves bone heads onto the identity's joints. False if it must wait."""
  rig = head.genome.rig
  if rig is None:
    head.genome.joints_dirty = False
    return True
  if joints_in_sync(head):
    head.genome.joints_dirty = False
    return True
  mode = context.mode
  if mode not in ('OBJECT', 'POSE') or (
      mode == 'POSE' and context.object is not rig
  ):
    return False  # Don't yank the user out of edit/sculpt/paint modes.
  if rig.name not in context.view_layer.objects:
    return False
  model = get_model()
  joints = target_joints(head)

  def move_bones():
    for name, joint in zip(bone_names(model), joints):
      bone = rig.data.edit_bones.get(name)
      if bone is not None:
        offset = bone.tail - bone.head
        roll = bone.roll
        bone.head = Vector(joint)
        bone.tail = bone.head + offset
        bone.roll = roll

  _with_object_mode(context, rig, 'EDIT', move_bones)
  head.genome.joints_dirty = False
  return True


# --------------------------------------------------------------------------
# Pose <-> GNM rotations.
# --------------------------------------------------------------------------
def get_gnm_pose(head, depsgraph=None):
  """GNM (rotations (J, 3), translation (3,)) of the evaluated rig."""
  model = get_model()
  rig = head.genome.rig
  rotations = np.zeros((model.num_joints, 3))
  translation = np.zeros(3)
  if rig is None:
    return rotations, translation
  if depsgraph is not None:
    rig = rig.evaluated_get(depsgraph)
  names = bone_names(model)
  deform = {}
  for j, name in enumerate(names):
    pose_bone = rig.pose.bones[name]
    deform[j] = pose_bone.matrix @ pose_bone.bone.matrix_local.inverted()
    parent = model.joint_parents[j]
    relative = deform[j] if parent < 0 else deform[parent].inverted() @ deform[j]
    rotation = C_INV @ relative.to_3x3() @ C
    rotations[j] = gnm_model.matrix_to_axis_angle(np.array(rotation))
    if parent < 0:
      rest = pose_bone.bone.head_local
      t_blender = relative.translation - rest + relative.to_3x3() @ rest
      translation = np.array(C_INV @ t_blender)
  return rotations, translation


def set_gnm_pose(head, rotations, translation=None):
  model = get_model()
  rig = head.genome.rig
  if rig is None:
    return
  rotations = np.asarray(rotations, dtype=np.float64).reshape(-1, 3)
  for j, name in enumerate(bone_names(model)):
    pose_bone = rig.pose.bones[name]
    rest = pose_bone.bone.matrix_local.to_3x3()
    rotation = Matrix(gnm_model.axis_angle_to_matrix(rotations[j]).tolist())
    local = rest.transposed() @ C @ rotation @ C_INV @ rest
    pose_bone.rotation_mode = 'QUATERNION'
    pose_bone.rotation_quaternion = local.to_quaternion()
    if model.joint_parents[j] < 0 and translation is not None:
      t = C @ Vector(np.asarray(translation, dtype=np.float64).reshape(3))
      pose_bone.location = rest.transposed() @ t


def reset_pose(head):
  rig = head.genome.rig
  if rig is None:
    return
  for pose_bone in rig.pose.bones:
    pose_bone.location = (0.0, 0.0, 0.0)
    pose_bone.rotation_quaternion = Quaternion()
    pose_bone.rotation_euler = (0.0, 0.0, 0.0)
    pose_bone.scale = (1.0, 1.0, 1.0)


# --------------------------------------------------------------------------
# Textures.
# --------------------------------------------------------------------------
def load_udim_textures(head, filepath: str, colorspace='sRGB'):
  """Loads a UDIM tile set and links it to every GNM material's base colour."""
  import re  # pylint: disable=g-import-not-at-top
  image = bpy.data.images.load(filepath, check_existing=True)
  if re.search(r'1\d{3}', bpy.path.basename(filepath)):
    image.source = 'TILED'
  image.colorspace_settings.name = colorspace
  linked = 0
  for slot in head.material_slots:
    mat = slot.material
    if mat is None or mat.node_tree is None:
      continue
    group = procedural.shader_node(mat)
    if group is not None:
      # Procedural skin/iris: the texture replaces the base tone and the
      # anatomical detail stays on top.
      tex = mat.node_tree.nodes.get('GNM UDIM') or mat.node_tree.nodes.new(
          'ShaderNodeTexImage')
      tex.name = tex.label = 'GNM UDIM'
      tex.location = (-650, 0)
      tex.image = image
      target = 'Skin Tone' if 'Skin Tone' in group.inputs else 'Iris Color'
      mat.node_tree.links.new(tex.outputs['Color'], group.inputs[target])
      linked += 1
      continue
    tex = mat.node_tree.nodes.get('GNM UDIM')
    bsdf = mat.node_tree.nodes.get('Principled BSDF')
    if tex is None or bsdf is None:
      continue
    tex.image = image
    mat.node_tree.links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])
    linked += 1
  return image, linked


def angle_to_text(radians: float) -> str:
  return f'{math.degrees(radians):.1f}°'


# --------------------------------------------------------------------------
# Identity generation, randomisation and projection.
# --------------------------------------------------------------------------
def generate_identity(head, seed=None):
  """Identity from the semantic generator settings stored on the head."""
  pg = head.genome
  gender = [pg.female, pg.male]
  ethnicity = [pg.middle_eastern, pg.asian, pg.white, pg.black]
  if sum(gender) <= 0 or sum(ethnicity) <= 0:
    return False
  identity = semantic.sampler().identity_vector(
      gender, ethnicity, seed=pg.seed if seed is None else seed,
      temperature=pg.temperature,
  )
  set_identity(head, identity)
  return True


def randomize_identity(head, scope: str, sigma: float, seed: int):
  model = get_model()
  identity = get_identity(head).copy()
  rng = np.random.default_rng(seed)
  ranges = model.identity_ranges
  regions = list(ranges) if scope == 'all' else [scope]
  for region in regions:
    if region in ranges:
      start, stop = ranges[region]
      identity[start:stop] = rng.normal(size=stop - start) * sigma
  set_identity(head, identity)


RESIDUAL_KEY = 'sculpt_detail'


def project_to_gnm(
    head,
    target_blender: np.ndarray,
    *,
    from_identity_key: bool,
    regularization: float,
    solve_expression: bool,
    keep_residual: bool,
):
  """Fits identity (and optionally expression) to bind-pose vertices.

  Args:
    head: The GNM head.
    target_blender: (V, 3) target vertices in the head's local space.
    from_identity_key: The target is the (sculpted) identity shape key, which
      holds the identity alone. Otherwise the target is a whole face: the
      identity scaled by its strength plus the current expression.
    regularization: Ridge weight; larger keeps the face more average.
    solve_expression: Also fit the expression (into the custom expression).
    keep_residual: Store what GNM cannot explain in a `sculpt_detail` key.

  Returns:
    RMS residual distance in metres.
  """
  model = get_model()
  target = gnm_model.from_blender(np.asarray(target_blender, np.float32))
  solve_expression = solve_expression and not from_identity_key
  identity, expression, rms = model.project(
      target,
      identity_regularization=regularization,
      solve_expression=solve_expression,
      expression=(
          None if solve_expression or from_identity_key
          else current_expression(head)
      ),
  )
  fitted_offsets = model.identity_offsets(identity)
  if not from_identity_key:
    if solve_expression:
      fitted_offsets = fitted_offsets + model.expression_offsets(expression)
    else:
      fitted_offsets = fitted_offsets + model.expression_offsets(
          current_expression(head))
    strength = identity_strength(head)
    identity = identity / (strength if abs(strength) > 1e-6 else 1.0)
  set_identity(head, identity)
  if solve_expression:
    for name in expression_vectors(head):
      key = shape_key(head, name)
      if key is not None:
        key.value = 0.0
    key = shape_key(head, CUSTOM_EXPRESSION_KEY)
    if key is not None:
      key.value = 1.0
    set_custom_expression(head, expression)
  if keep_residual:
    residual = target - (model.template_vertices + fitted_offsets)
    key = shape_key(head, RESIDUAL_KEY)
    if key is None:
      key = head.shape_key_add(name=RESIDUAL_KEY, from_mix=False)
      key.value = 1.0
    _write_key(head, RESIDUAL_KEY, _blender_coords(model, residual))
    _tag(head)
  return rms
