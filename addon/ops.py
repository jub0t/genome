# Copyright 2026 The Genome Authors.
# Licensed under the Apache License, Version 2.0.
"""Operators."""

import json
import random
import time

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    StringProperty,
)
from bpy_extras.io_utils import ExportHelper, ImportHelper
import numpy as np

from . import materials as procedural
from . import rig
from .core import gnm_model
from .core import semantic

PARAMS_FORMAT = 'gnm-params'


def _new_seed() -> int:
  return random.randrange(0, 2**31 - 1)


class _HeadOperator:
  """Mixin: operators that act on the active GNM head."""

  bl_options = {'REGISTER', 'UNDO'}

  @classmethod
  def poll(cls, context):
    return rig.find_head(context.active_object) is not None

  def head(self, context):
    return rig.find_head(context.active_object)

  def run(self, context, head):
    raise NotImplementedError

  def execute(self, context):
    try:
      return self.run(context, self.head(context))
    except rig.ModelMissingError as e:
      self.report({'ERROR'}, str(e))
      return {'CANCELLED'}


# --------------------------------------------------------------------------
# Creating heads.
# --------------------------------------------------------------------------
class GENOME_OT_add_head(bpy.types.Operator):
  """Add a GNM parametric head: mesh, shape keys, rig and materials"""

  bl_idname = 'genome.add_head'
  bl_label = 'GNM Head'
  bl_options = {'REGISTER', 'UNDO'}

  start: EnumProperty(
      name='Start From',
      items=[
          ('TEMPLATE', 'Average Face', 'The GNM template (all zeros)'),
          ('GENERATED', 'Generated', 'A random face from the semantic '
           'identity generator'),
          ('RANDOM', 'Random PCA', 'Random identity coefficients'),
      ],
      default='TEMPLATE',
  )
  seed: IntProperty(name='Seed', min=0, default=0)
  rig: BoolProperty(name='Rig', default=True,
                    description='Add an armature (neck, head, eyes)')
  gaze: BoolProperty(name='Gaze Target', default=True,
                     description='Eyes track an empty in front of the face')
  expressions: BoolProperty(name='Expression Shape Keys', default=True)
  materials: BoolProperty(name='Materials', default=True)
  subdivision: BoolProperty(name='Subdivision (Render)', default=False)

  @classmethod
  def poll(cls, context):
    return context.mode == 'OBJECT'

  def invoke(self, context, event):
    if not rig.model_available():
      bpy.ops.preferences.addon_show(module=__package__)
      self.report({'WARNING'}, 'Download or locate the GNM model first.')
      return {'CANCELLED'}
    self.seed = _new_seed() % 100000
    return self.execute(context)

  def draw(self, _context):
    layout = self.layout
    layout.use_property_split = True
    layout.prop(self, 'start')
    if self.start != 'TEMPLATE':
      layout.prop(self, 'seed')
    col = layout.column(heading='Include')
    col.prop(self, 'rig')
    sub = col.column()
    sub.active = self.rig
    sub.prop(self, 'gaze')
    col.prop(self, 'expressions')
    col.prop(self, 'materials')
    col.prop(self, 'subdivision')

  def execute(self, context):
    try:
      model = rig.get_model()
    except rig.ModelMissingError as e:
      self.report({'ERROR'}, str(e))
      return {'CANCELLED'}
    identity = None
    if self.start == 'GENERATED':
      rng = np.random.default_rng(self.seed)
      identity = semantic.sampler().identity_vector(
          rng.random(2), rng.random(4), seed=self.seed)
    elif self.start == 'RANDOM':
      identity = np.random.default_rng(self.seed).normal(
          size=model.identity_dim).astype(np.float32)
    for obj in context.selected_objects:
      obj.select_set(False)
    head = rig.build_head(
        context,
        rig=self.rig,
        gaze=self.gaze and self.rig,
        expressions=self.expressions,
        materials=self.materials,
        subdivision=self.subdivision,
        identity=identity,
        location=context.scene.cursor.location.copy(),
    )
    head.select_set(True)
    context.view_layer.objects.active = head
    return {'FINISHED'}


class GENOME_OT_add_crowd(bpy.types.Operator):
  """Add a grid of distinct GNM heads from the semantic generator"""

  bl_idname = 'genome.add_crowd'
  bl_label = 'GNM Crowd'
  bl_options = {'REGISTER', 'UNDO'}

  count: IntProperty(name='Count', min=1, soft_max=64, default=9)
  columns: IntProperty(name='Columns', min=1, default=3)
  spacing: FloatProperty(name='Spacing', min=0.0, default=0.32, unit='LENGTH')
  seed: IntProperty(name='Seed', min=0, default=0)
  variation: FloatProperty(name='Variation', min=0.0, soft_max=2.0,
                           default=1.0)
  expressions: BoolProperty(
      name='Random Expressions', default=True,
      description='Give every head a random blend of expressions')
  rigged: BoolProperty(
      name='Rigged', default=False,
      description='Full rig and expression keys per head (heavier)')

  @classmethod
  def poll(cls, context):
    return context.mode == 'OBJECT'

  def invoke(self, context, _event):
    if not rig.model_available():
      bpy.ops.preferences.addon_show(module=__package__)
      self.report({'WARNING'}, 'Download or locate the GNM model first.')
      return {'CANCELLED'}
    self.seed = _new_seed() % 100000
    return self.execute(context)

  def execute(self, context):
    try:
      rig.get_model()
    except rig.ModelMissingError as e:
      self.report({'ERROR'}, str(e))
      return {'CANCELLED'}
    started = time.perf_counter()
    sampler = semantic.sampler()
    rng = np.random.default_rng(self.seed)
    origin = context.scene.cursor.location.copy()
    collection = bpy.data.collections.new('GNM Crowd')
    context.collection.children.link(collection)
    layer_collection = context.view_layer.layer_collection
    stack = [layer_collection]
    while stack:  # Make the new collection active so heads land in it.
      lc = stack.pop()
      if lc.collection == collection:
        context.view_layer.active_layer_collection = lc
        break
      stack.extend(lc.children)
    shared = None
    for i in range(self.count):
      identity = sampler.identity_vector(
          rng.random(2), rng.random(4), seed=int(rng.integers(2**31)),
          temperature=self.variation)
      row, column = divmod(i, self.columns)
      location = origin.copy()
      location.x += (column - (self.columns - 1) / 2) * self.spacing
      location.z -= row * self.spacing * 1.4
      head = rig.build_head(
          context, name=f'GNM_Head_{i:02d}', rig=self.rigged,
          gaze=self.rigged, expressions=self.rigged,
          materials=shared is None, vertex_groups=self.rigged,
          identity=identity, location=location, verbose=False)
      if shared is None:
        shared = head
      else:
        for mat in shared.data.materials:
          head.data.materials.append(mat)
        indices = np.zeros(len(head.data.polygons), dtype=np.int32)
        shared.data.polygons.foreach_get('material_index', indices)
        head.data.polygons.foreach_set('material_index', indices)
      if self.expressions:
        rig.set_custom_expression(
            head, sampler.random_expression(int(rng.integers(2**31))))
    self.report({'INFO'}, f'Added {self.count} heads in '
                f'{time.perf_counter() - started:.1f}s')
    return {'FINISHED'}


# --------------------------------------------------------------------------
# Identity.
# --------------------------------------------------------------------------
class GENOME_OT_generate_identity(_HeadOperator, bpy.types.Operator):
  """Generate an identity from the gender / ethnicity weights and seed"""

  bl_idname = 'genome.generate_identity'
  bl_label = 'Generate Identity'

  new_seed: BoolProperty(name='New Seed', default=False,
                         options={'SKIP_SAVE'})

  def run(self, context, head):
    pg = head.genome
    if self.new_seed:
      pg.suspend_updates = True
      pg.seed = _new_seed() % 100000
      pg.suspend_updates = False
    if not rig.generate_identity(head):
      self.report({'ERROR'}, 'Give at least one gender and one ethnicity a '
                  'non-zero weight.')
      return {'CANCELLED'}
    return {'FINISHED'}


class GENOME_OT_randomize_identity(_HeadOperator, bpy.types.Operator):
  """Sample identity coefficients from a normal distribution"""

  bl_idname = 'genome.randomize_identity'
  bl_label = 'Randomize'

  def run(self, context, head):
    pg = head.genome
    rig.randomize_identity(head, pg.random_scope, pg.random_sigma, _new_seed())
    return {'FINISHED'}


class GENOME_OT_reset_identity(_HeadOperator, bpy.types.Operator):
  """Reset identity coefficients to zero (the average face)"""

  bl_idname = 'genome.reset_identity'
  bl_label = 'Reset Identity'

  scope: EnumProperty(
      name='Scope',
      items=[('all', 'All', ''), ('head', 'Head', ''), ('eyes', 'Eyes', ''),
             ('teeth', 'Teeth', ''), ('page', 'Page', 'Visible sliders')],
      default='all')

  def run(self, context, head):
    model = rig.get_model()
    identity = rig.get_identity(head).copy()
    if self.scope == 'all':
      identity[:] = 0.0
    elif self.scope == 'page':
      start, stop = _page_range(model.identity_ranges,
                                head.genome.identity_region,
                                head.genome.identity_page)
      identity[start:stop] = 0.0
    elif self.scope in model.identity_ranges:
      start, stop = model.identity_ranges[self.scope]
      identity[start:stop] = 0.0
    rig.set_identity(head, identity)
    return {'FINISHED'}


class GENOME_OT_mirror_identity(_HeadOperator, bpy.types.Operator):
  """Make the face left/right symmetric (as far as GNM can express)"""

  bl_idname = 'genome.symmetrize_identity'
  bl_label = 'Symmetrize'

  strength: FloatProperty(
      name='Strength', min=0.0, max=1.0, default=0.75, subtype='FACTOR',
      description='Higher removes more asymmetry but changes the face more')

  def run(self, context, head):
    model = rig.get_model()
    if model.mirror_indices is None:
      self.report({'ERROR'}, 'This model has no mirror map.')
      return {'CANCELLED'}
    identity = model.symmetrize_identity(rig.get_identity(head),
                                         self.strength)
    rig.set_identity(head, identity)
    return {'FINISHED'}


PAGE_SIZE = 16


def _page_range(ranges, region, page):
  start, stop = ranges.get(region, (0, 0))
  first = start + page * PAGE_SIZE
  return min(first, stop), min(first + PAGE_SIZE, stop)


class GENOME_OT_page(_HeadOperator, bpy.types.Operator):
  """Show the previous or next page of components"""

  bl_idname = 'genome.page'
  bl_label = 'Page'
  bl_options = {'INTERNAL'}

  target: EnumProperty(items=[('identity', 'Identity', ''),
                              ('expression', 'Expression', '')])
  delta: IntProperty(default=1)

  def run(self, context, head):
    model = rig.get_model()
    pg = head.genome
    if self.target == 'identity':
      ranges, region, attr = (model.identity_ranges, pg.identity_region,
                              'identity_page')
    else:
      ranges, region, attr = (model.expression_ranges, pg.expression_region,
                              'expression_page')
    start, stop = ranges.get(region, (0, 0))
    pages = max(1, -(-(stop - start) // PAGE_SIZE))
    setattr(pg, attr, (getattr(pg, attr) + self.delta) % pages)
    return {'FINISHED'}


# --------------------------------------------------------------------------
# Expressions.
# --------------------------------------------------------------------------
class GENOME_OT_reset_expression(_HeadOperator, bpy.types.Operator):
  """Set every expression shape key to zero"""

  bl_idname = 'genome.reset_expression'
  bl_label = 'Neutral'

  def run(self, context, head):
    for name in rig.expression_vectors(head):
      key = rig.shape_key(head, name)
      if key is not None:
        key.value = 0.0
    rig.set_custom_expression(
        head, np.zeros(rig.get_model().expression_dim, np.float32))
    return {'FINISHED'}


class GENOME_OT_random_expression(_HeadOperator, bpy.types.Operator):
  """Write a random blend of 2-3 semantic expressions into the custom \
expression key"""

  bl_idname = 'genome.random_expression'
  bl_label = 'Random Expression'

  def run(self, context, head):
    rig.set_custom_expression(
        head, semantic.sampler().random_expression(_new_seed()))
    key = rig.shape_key(head, rig.CUSTOM_EXPRESSION_KEY)
    if key is not None:
      key.value = 1.0
    return {'FINISHED'}


class GENOME_OT_vary_expression(_HeadOperator, bpy.types.Operator):
  """Replace an expression shape key with a new sample of its class, or \
restore the canonical one"""

  bl_idname = 'genome.vary_expression'
  bl_label = 'Vary Expression'

  key_name: StringProperty(options={'HIDDEN'})
  canonical: BoolProperty(name='Canonical', default=False)
  variation: FloatProperty(name='Variation', min=0.0, soft_max=2.0,
                           default=1.0)

  def run(self, context, head):
    names = [rig.EXPRESSION_KEY_PREFIX + n for n, _ in semantic.EXPRESSIONS]
    if self.key_name not in names:
      self.report({'ERROR'}, f'{self.key_name} is not a semantic expression.')
      return {'CANCELLED'}
    index = names.index(self.key_name)
    vector = semantic.sampler().expression_vector(
        index, seed=None if self.canonical else _new_seed(),
        temperature=self.variation)
    rig.write_expression_key(head, self.key_name, vector)
    return {'FINISHED'}


class GENOME_OT_save_expression(_HeadOperator, bpy.types.Operator):
  """Store the current expression mix as a new shape key"""

  bl_idname = 'genome.save_expression'
  bl_label = 'Save Expression as Shape Key'

  name: StringProperty(name='Name', default='my_expression')

  def invoke(self, context, _event):
    return context.window_manager.invoke_props_dialog(self)

  def run(self, context, head):
    vector = rig.current_expression(head)
    name = rig.EXPRESSION_KEY_PREFIX + bpy.path.clean_name(self.name).lower()
    key = rig.shape_key(head, name)
    if key is None:
      key = head.shape_key_add(name=name, from_mix=False)
      key.value = 0.0
    key.slider_min, key.slider_max = 0.0, 1.0
    rig.write_expression_key(head, key.name, vector)
    self.report({'INFO'}, f'Saved {key.name}')
    return {'FINISHED'}


# --------------------------------------------------------------------------
# Rig.
# --------------------------------------------------------------------------
class GENOME_OT_sync_rig(_HeadOperator, bpy.types.Operator):
  """Move the bones onto the joints of the current identity"""

  bl_idname = 'genome.sync_rig'
  bl_label = 'Sync Rig'

  def run(self, context, head):
    if not rig.sync_joints(context, head):
      self.report({'WARNING'}, 'Switch to Object or Pose mode to sync the rig.')
      return {'CANCELLED'}
    return {'FINISHED'}


class GENOME_OT_reset_pose(_HeadOperator, bpy.types.Operator):
  """Clear the rig's pose"""

  bl_idname = 'genome.reset_pose'
  bl_label = 'Reset Pose'

  def run(self, context, head):
    rig.reset_pose(head)
    return {'FINISHED'}


class GENOME_OT_add_gaze(_HeadOperator, bpy.types.Operator):
  """Make the eyes track an empty in front of the face"""

  bl_idname = 'genome.add_gaze'
  bl_label = 'Add Gaze Target'

  def run(self, context, head):
    if head.genome.rig is None:
      self.report({'ERROR'}, 'This head has no rig.')
      return {'CANCELLED'}
    if not rig.gaze_constraints(head):
      rig.add_gaze_target(head)
    return {'FINISHED'}


class GENOME_OT_pose_mode(_HeadOperator, bpy.types.Operator):
  """Select the rig and enter Pose Mode (or go back to the head)"""

  bl_idname = 'genome.pose_mode'
  bl_label = 'Pose Rig'

  def run(self, context, head):
    armature = head.genome.rig
    if armature is None:
      return {'CANCELLED'}
    if context.mode == 'POSE':
      bpy.ops.object.mode_set(mode='OBJECT')
      armature.select_set(False)
      head.select_set(True)
      context.view_layer.objects.active = head
    else:
      if context.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
      for obj in context.selected_objects:
        obj.select_set(False)
      armature.hide_set(False)
      armature.select_set(True)
      context.view_layer.objects.active = armature
      bpy.ops.object.mode_set(mode='POSE')
    return {'FINISHED'}


# --------------------------------------------------------------------------
# Sculpt & fit.
# --------------------------------------------------------------------------
class GENOME_OT_sculpt_identity(_HeadOperator, bpy.types.Operator):
  """Sculpt the identity shape key; then use Project to GNM to turn the \
sculpt back into identity coefficients"""

  bl_idname = 'genome.sculpt_identity'
  bl_label = 'Sculpt Identity'

  def run(self, context, head):
    keys = head.data.shape_keys
    if keys is None or rig.IDENTITY_KEY not in keys.key_blocks:
      return {'CANCELLED'}
    if context.mode != 'OBJECT':
      bpy.ops.object.mode_set(mode='OBJECT')
    for obj in context.selected_objects:
      obj.select_set(False)
    head.select_set(True)
    context.view_layer.objects.active = head
    head.active_shape_key_index = keys.key_blocks.find(rig.IDENTITY_KEY)
    head.show_only_shape_key = False
    bpy.ops.object.mode_set(mode='SCULPT')
    return {'FINISHED'}


class GENOME_OT_project(_HeadOperator, bpy.types.Operator):
  """Find the GNM coefficients that best reproduce a sculpt or another mesh \
with GNM topology"""

  bl_idname = 'genome.project'
  bl_label = 'Project to GNM'

  source: EnumProperty(
      name='Source',
      items=[
          ('IDENTITY_KEY', 'Sculpted Identity', 'The gnm_identity shape key '
           '(after Sculpt Identity)'),
          ('SELECTED', 'Selected Mesh', 'Another selected mesh with the same '
           'vertex count and order, e.g. an exported GNM fit'),
      ],
      default='IDENTITY_KEY',
  )
  regularization: FloatProperty(
      name='Regularization', min=0.0, soft_max=0.1, default=1e-3,
      precision=4, step=0.01,
      description='Higher values keep the result closer to an average face')
  solve_expression: BoolProperty(
      name='Solve Expression', default=False,
      description='Selected Mesh only: also fit the expression')
  keep_residual: BoolProperty(
      name='Keep Detail', default=False,
      description='Store what GNM cannot represent in a sculpt_detail key')

  def draw(self, _context):
    layout = self.layout
    layout.use_property_split = True
    layout.prop(self, 'source')
    layout.prop(self, 'regularization')
    row = layout.row()
    row.active = self.source == 'SELECTED'
    row.prop(self, 'solve_expression')
    layout.prop(self, 'keep_residual')

  def invoke(self, context, _event):
    others = [o for o in context.selected_objects
              if o.type == 'MESH' and rig.find_head(o) is not self.head(context)]
    self.source = 'SELECTED' if others else 'IDENTITY_KEY'
    return self.execute(context)

  def run(self, context, head):
    model = rig.get_model()
    if context.mode != 'OBJECT':
      bpy.ops.object.mode_set(mode='OBJECT')
    count = model.num_vertices
    coords = np.empty(count * 3, dtype=np.float32)
    if self.source == 'IDENTITY_KEY':
      key = rig.shape_key(head, rig.IDENTITY_KEY)
      if key is None:
        self.report({'ERROR'}, 'This head has no identity key.')
        return {'CANCELLED'}
      key.data.foreach_get('co', coords)
    else:
      others = [o for o in context.selected_objects
                if o.type == 'MESH' and o is not head]
      if not others:
        self.report({'ERROR'}, 'Select a mesh with GNM topology as well.')
        return {'CANCELLED'}
      source = others[0]
      evaluated = source.evaluated_get(context.evaluated_depsgraph_get())
      mesh = evaluated.to_mesh()
      try:
        if len(mesh.vertices) != count:
          self.report({'ERROR'}, f'{source.name} has {len(mesh.vertices)} '
                      f'vertices; GNM has {count}.')
          return {'CANCELLED'}
        mesh.vertices.foreach_get('co', coords)
      finally:
        evaluated.to_mesh_clear()
      world = np.array(source.matrix_world, dtype=np.float64)
      to_head = np.linalg.inv(np.array(head.matrix_world, dtype=np.float64))
      points = coords.reshape(-1, 3).astype(np.float64)
      points = points @ (to_head @ world)[:3, :3].T + (to_head @ world)[:3, 3]
      coords = points.astype(np.float32).reshape(-1)
    started = time.perf_counter()
    rms = rig.project_to_gnm(
        head, coords.reshape(-1, 3),
        from_identity_key=self.source == 'IDENTITY_KEY',
        regularization=self.regularization,
        solve_expression=self.solve_expression,
        keep_residual=self.keep_residual)
    self.report({'INFO'}, f'Projected in {time.perf_counter() - started:.2f}s;'
                f' RMS residual {rms * 1000:.2f} mm')
    return {'FINISHED'}


class GENOME_OT_skin_tone(_HeadOperator, bpy.types.Operator):
  """Set the skin tone to a Fitzpatrick-scale preset (I = lightest, \
VI = darkest)"""

  bl_idname = 'genome.skin_tone'
  bl_label = 'Skin Tone Preset'

  index: IntProperty(min=0, max=len(procedural.SKIN_TONES) - 1)

  @classmethod
  def description(cls, _context, properties):
    return (f'Fitzpatrick type {procedural.SKIN_TONES[properties.index][0]} '
            'skin tone')

  def run(self, context, head):
    _, tone = procedural.SKIN_TONES[self.index]
    for slot in head.material_slots:
      node = procedural.shader_node(slot.material)
      if node is not None and 'Skin Tone' in node.inputs:
        node.inputs['Skin Tone'].default_value = (*tone, 1.0)
        slot.material.diffuse_color = (*tone, 1.0)
    return {'FINISHED'}


# --------------------------------------------------------------------------
# Textures.
# --------------------------------------------------------------------------
class GENOME_OT_load_udim(_HeadOperator, bpy.types.Operator, ImportHelper):
  """Load a UDIM texture set (e.g. face.1001.png ... face.1007.png) as the \
base colour of every GNM material"""

  bl_idname = 'genome.load_udim'
  bl_label = 'Load UDIM Textures'

  filter_glob: StringProperty(
      default='*.png;*.jpg;*.jpeg;*.tif;*.tiff;*.exr;*.tga',
      options={'HIDDEN'})

  def execute(self, context):
    head = self.head(context)
    _, linked = rig.load_udim_textures(head, self.filepath)
    self.report({'INFO'}, f'Linked texture to {linked} materials')
    return {'FINISHED'}


# --------------------------------------------------------------------------
# Parameter import / export.
# --------------------------------------------------------------------------
def _head_params(context, head):
  model = rig.get_model()
  rotations, translation = rig.get_gnm_pose(
      head, context.evaluated_depsgraph_get())
  return {
      'identity': rig.get_identity(head) * rig.identity_strength(head),
      'expression': rig.current_expression(head),
      'rotations': rotations.astype(np.float32),
      'translation': translation.astype(np.float32),
  }, model


class GENOME_OT_export_params(_HeadOperator, bpy.types.Operator,
                              ExportHelper):
  """Export GNM parameters (identity, expression, rotations, translation) \
for use with the gnm Python package"""

  bl_idname = 'genome.export_params'
  bl_label = 'Export GNM Parameters'
  bl_options = {'REGISTER'}

  filename_ext = '.json'
  filter_glob: StringProperty(default='*.json;*.npz', options={'HIDDEN'})
  file_format: EnumProperty(
      name='Format',
      items=[('.json', 'JSON', ''), ('.npz', 'NumPy (.npz)', '')],
      default='.json')
  animation: BoolProperty(
      name='Animation', default=False,
      description='Export every frame of the scene range as a sequence')

  def check(self, context):
    self.filename_ext = self.file_format
    return super().check(context)

  def execute(self, context):
    head = self.head(context)
    scene = context.scene
    if self.animation:
      frames = range(scene.frame_start, scene.frame_end + 1)
      current = scene.frame_current
      rows = []
      for frame in frames:
        scene.frame_set(frame)
        rows.append(_head_params(context, head)[0])
      scene.frame_set(current)
      params = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
      fps = scene.render.fps / scene.render.fps_base
    else:
      params, _ = _head_params(context, head)
      fps = None
    model = rig.get_model()
    meta = {
        'format': PARAMS_FORMAT,
        'model_version': model.version,
        'joint_names': model.joint_names,
        'fps': fps,
    }
    path = bpy.path.ensure_ext(self.filepath, self.file_format)
    if self.file_format == '.npz':
      np.savez(path, **params, meta=json.dumps(meta))
    else:
      with open(path, 'w', encoding='utf-8') as f:
        json.dump({**meta, **{k: v.tolist() for k, v in params.items()}}, f)
    self.report({'INFO'}, f'Wrote {path}')
    return {'FINISHED'}


def _keyframe_curve(owner, data_path, index, frames, values):
  """Writes a whole F-curve at once (much faster than keyframe_insert)."""
  owner.keyframe_insert(data_path, index=index, frame=float(frames[0]))
  full_path = (data_path if owner == owner.id_data
               else owner.path_from_id(data_path))
  anim = owner.id_data.animation_data
  curve = None
  try:
    from bpy_extras import anim_utils  # pylint: disable=g-import-not-at-top
    bag = anim_utils.action_get_channelbag_for_slot(anim.action,
                                                    anim.action_slot)
    curve = bag.fcurves.find(full_path, index=max(index, 0))
  except (ImportError, AttributeError):
    curve = anim.action.fcurves.find(full_path, index=max(index, 0))
  curve.keyframe_points.clear()
  curve.keyframe_points.add(len(frames))
  points = np.empty(len(frames) * 2, dtype=np.float32)
  points[0::2], points[1::2] = frames, values
  curve.keyframe_points.foreach_set('co', points)
  curve.keyframe_points.foreach_set(
      'interpolation', [2] * len(frames))  # LINEAR
  curve.update()


class GENOME_OT_import_params(_HeadOperator, bpy.types.Operator,
                              ImportHelper):
  """Import GNM parameters from the gnm Python package (.json or .npz). A \
leading frame axis imports an animation"""

  bl_idname = 'genome.import_params'
  bl_label = 'Import GNM Parameters'

  filter_glob: StringProperty(default='*.json;*.npz', options={'HIDDEN'})
  start_frame: IntProperty(name='Start Frame', default=1)
  max_components: IntProperty(
      name='Max Shape Keys', min=1, max=383, default=48,
      description='Animated expressions are compressed (PCA) into at most '
      'this many shape keys')
  set_fps: BoolProperty(name='Use File FPS', default=True)

  def run(self, context, head):
    model = rig.get_model()
    if self.filepath.lower().endswith('.npz'):
      with np.load(self.filepath, allow_pickle=False) as data:
        params = {k: np.asarray(data[k]) for k in data.files if k != 'meta'}
        meta = json.loads(str(data['meta'])) if 'meta' in data.files else {}
    else:
      with open(self.filepath, encoding='utf-8') as f:
        raw = json.load(f)
      params = {k: np.asarray(raw[k], dtype=np.float32)
                for k in ('identity', 'expression', 'rotations', 'translation')
                if k in raw and raw[k] is not None}
      meta = raw
    if not params:
      self.report({'ERROR'}, 'No GNM parameters found.')
      return {'CANCELLED'}
    identity = params.get('identity')
    expression = params.get('expression')
    rotations = params.get('rotations')
    translation = params.get('translation')
    animated = any(
        p is not None and p.ndim == base + 1
        for p, base in ((identity, 1), (expression, 1), (rotations, 2),
                        (translation, 1)))
    if identity is not None:
      # Identity is static: take the first frame of a sequence.
      rig.set_identity(head, identity.reshape(-1, model.identity_dim)[0])
      key = rig.shape_key(head, rig.IDENTITY_KEY)
      if key is not None:
        key.value = 1.0
    for name in rig.expression_vectors(head):
      key = rig.shape_key(head, name)
      if key is not None:
        key.value = 0.0
    if not animated:
      if expression is not None:
        rig.set_custom_expression(head, expression.reshape(-1))
        key = rig.shape_key(head, rig.CUSTOM_EXPRESSION_KEY)
        if key is not None:
          key.value = 1.0
      if rotations is not None:
        rig.set_gnm_pose(head, rotations, translation)
      self.report({'INFO'}, 'Imported GNM parameters')
      return {'FINISHED'}
    return self._import_animation(context, head, model, expression, rotations,
                                  translation, meta)

  def _import_animation(self, context, head, model, expression, rotations,
                        translation, meta):
    started = time.perf_counter()
    count = next(len(p) for p in (expression, rotations, translation)
                 if p is not None)
    frames = np.arange(count, dtype=np.float32) + self.start_frame
    report = []
    if expression is not None:
      expression = expression.reshape(count, model.expression_dim)
      mean = expression.mean(axis=0)
      _, singular, components = np.linalg.svd(expression - mean,
                                               full_matrices=False)
      energy = np.cumsum(singular**2) / max(np.sum(singular**2), 1e-12)
      k = int(min(self.max_components,
                  np.searchsorted(energy, 1.0 - 1e-6) + 1, len(singular)))
      weights = (expression - mean) @ components[:k].T
      rig.set_custom_expression(head, mean)
      key = rig.shape_key(head, rig.CUSTOM_EXPRESSION_KEY)
      key.value = 1.0
      keys = head.data.shape_keys
      for old in [b for b in keys.key_blocks if b.name.startswith('anim_')]:
        rig.forget_expression_key(head, old.name)
        head.shape_key_remove(old)
      for i in range(k):
        name = f'anim_{i:02d}'
        block = head.shape_key_add(name=name, from_mix=False)
        block.value = 0.0
        scale = max(float(np.abs(weights[:, i]).max()), 1e-6)
        block.slider_min, block.slider_max = -1.0, 1.0
        rig.write_expression_key(head, name, components[i] * scale)
        _keyframe_curve(block, 'value', -1, frames, weights[:, i] / scale)
      kept = energy[k - 1] if len(energy) else 1.0
      report.append(f'{k} expression keys ({kept * 100:.3f}% variance)')
    if rotations is not None and head.genome.rig is not None:
      rotations = rotations.reshape(count, model.num_joints, 3)
      if translation is None:
        translation = np.zeros((count, 3), dtype=np.float32)
      translation = translation.reshape(count, 3)
      armature = head.genome.rig
      for constraint in rig.gaze_constraints(head):
        constraint.influence = 0.0
      quats = {n: np.empty((count, 4)) for n in rig.bone_names(model)}
      locs = np.empty((count, 3))
      for f in range(count):
        rig.set_gnm_pose(head, rotations[f], translation[f])
        for n in quats:
          quats[n][f] = armature.pose.bones[n].rotation_quaternion
        locs[f] = armature.pose.bones[rig.bone_names(model)[0]].location
      for n, q in quats.items():
        pose_bone = armature.pose.bones[n]
        for c in range(4):
          _keyframe_curve(pose_bone, 'rotation_quaternion', c, frames,
                          q[:, c])
      root = armature.pose.bones[rig.bone_names(model)[0]]
      for c in range(3):
        _keyframe_curve(root, 'location', c, frames, locs[:, c])
      report.append('rig animation')
    scene = context.scene
    scene.frame_start = int(frames[0])
    scene.frame_end = int(frames[-1])
    if self.set_fps and meta.get('fps'):
      scene.render.fps, scene.render.fps_base = round(meta['fps']), 1.0
    self.report({'INFO'}, f'Imported {count} frames: {", ".join(report)} in '
                f'{time.perf_counter() - started:.1f}s')
    return {'FINISHED'}


CLASSES = (
    GENOME_OT_add_head,
    GENOME_OT_add_crowd,
    GENOME_OT_generate_identity,
    GENOME_OT_randomize_identity,
    GENOME_OT_reset_identity,
    GENOME_OT_mirror_identity,
    GENOME_OT_page,
    GENOME_OT_reset_expression,
    GENOME_OT_random_expression,
    GENOME_OT_vary_expression,
    GENOME_OT_save_expression,
    GENOME_OT_sync_rig,
    GENOME_OT_reset_pose,
    GENOME_OT_add_gaze,
    GENOME_OT_pose_mode,
    GENOME_OT_sculpt_identity,
    GENOME_OT_project,
    GENOME_OT_skin_tone,
    GENOME_OT_load_udim,
    GENOME_OT_export_params,
    GENOME_OT_import_params,
)


def register():
  for cls in CLASSES:
    bpy.utils.register_class(cls)


def unregister():
  for cls in reversed(CLASSES):
    bpy.utils.unregister_class(cls)
