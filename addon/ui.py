# Copyright 2026 The Genome Authors.
# Licensed under the Apache License, Version 2.0.
"""Sidebar panels (View3D > Sidebar > Genome) and menu entries."""

import bpy

from . import icons
from . import materials as procedural
from . import ops
from . import prefs
from . import rig
from .core import semantic


def _iprop(layout, data, prop, icon, **kwargs):
  """A property with a pictogram in its own column (sliders draw no icon).

  `icon` is one of our pictograms (addon/icons) or a built-in icon name.
  """
  row = layout.row(align=True)
  value = icons.get(icon)
  if value:
    row.label(text='', icon_value=value)
  else:
    row.label(text='', icon=icon)
  row.prop(data, prop, **kwargs)
  return row


def _head(context):
  return rig.find_head(context.active_object)


def _model_or_none():
  try:
    return rig.get_model() if rig.model_available() else None
  except Exception:  # pylint: disable=broad-except
    return None


class _Panel:
  bl_space_type = 'VIEW_3D'
  bl_region_type = 'UI'
  bl_category = 'Genome'


class _HeadPanel(_Panel):
  @classmethod
  def poll(cls, context):
    return _head(context) is not None


class GENOME_PT_main(_Panel, bpy.types.Panel):
  bl_label = 'GNM Head'

  def draw_header(self, _context):
    self.layout.label(icon='USER')

  def draw(self, context):
    layout = self.layout
    if not rig.model_available():
      box = layout.box()
      box.label(text='GNM model not found', icon='ERROR')
      box.operator(prefs.GENOME_OT_download_model.bl_idname, icon='IMPORT')
      prefs.draw_download_status(box)
      box.operator('preferences.addon_show', text='Locate Model…',
                   icon='PREFERENCES').module = __package__
      return
    row = layout.row(align=True)
    row.scale_y = 1.3
    row.operator(ops.GENOME_OT_add_head.bl_idname, text='Add Head',
                 icon_value=icons.get('region_head'))
    row.operator(ops.GENOME_OT_add_crowd.bl_idname, text='Crowd',
                 icon='COMMUNITY')
    head = _head(context)
    if head is None:
      layout.label(text='Select a GNM head to edit it.', icon='INFO')
      return
    box = layout.box()
    row = box.row()
    row.label(text=head.name, icon='OUTLINER_OB_MESH')
    if head.genome.rig is not None:
      in_sync = not head.genome.joints_dirty
      row.label(text='', icon='CHECKMARK' if in_sync else 'TIME')


class GENOME_PT_identity(_HeadPanel, bpy.types.Panel):
  bl_label = 'Identity'
  bl_parent_id = 'GENOME_PT_main'

  def draw_header(self, _context):
    self.layout.label(icon_value=icons.get('region_head'))

  def draw(self, context):
    layout = self.layout
    head = _head(context)
    pg = head.genome

    box = layout.box()
    row = box.row()
    row.label(text='Generator', icon='EXPERIMENTAL')
    row.prop(pg, 'live_generate', toggle=True, icon='PLAY')
    col = box.column(align=True)
    col.label(text='Gender')
    row = col.row(align=True)
    row.prop(pg, 'female', slider=True)
    row.prop(pg, 'male', slider=True)
    col = box.column(align=True)
    col.label(text='Ethnicity')
    for name in ('middle_eastern', 'asian', 'white', 'black'):
      col.prop(pg, name, slider=True)
    col = box.column(align=True)
    row = col.row(align=True)
    row = col.row(align=True)
    row.prop(pg, 'seed')
    op = row.operator(ops.GENOME_OT_generate_identity.bl_idname, text='',
                      icon='FILE_REFRESH')
    op.new_seed = True
    col.prop(pg, 'temperature', slider=True)
    if not pg.live_generate:
      box.operator(ops.GENOME_OT_generate_identity.bl_idname,
                   icon='PLAY').new_seed = False

    key = rig.shape_key(head, rig.IDENTITY_KEY)
    if key is not None:
      layout.prop(key, 'value', text='Strength', slider=True)

    row = layout.row(align=True)
    row.prop(pg, 'random_scope', text='')
    row.prop(pg, 'random_sigma', text='σ')
    row.operator(ops.GENOME_OT_randomize_identity.bl_idname, text='',
                 icon='MOD_NOISE')
    row = layout.row(align=True)
    row.operator(ops.GENOME_OT_mirror_identity.bl_idname,
                 icon_value=icons.get('symmetry'))
    row.operator(ops.GENOME_OT_reset_identity.bl_idname, text='Reset',
                 icon='LOOP_BACK').scope = 'all'


def _draw_components(layout, pg, prop, region_prop, page_prop, ranges, names,
                     target):
  layout.row().prop(pg, region_prop, expand=True)
  region = getattr(pg, region_prop)
  start, stop = ranges.get(region, (0, 0))
  pages = max(1, -(-(stop - start) // ops.PAGE_SIZE))
  page = min(getattr(pg, page_prop), pages - 1)
  first, last = ops._page_range(ranges, region, page)  # pylint: disable=protected-access
  row = layout.row(align=True)
  op = row.operator(ops.GENOME_OT_page.bl_idname, text='', icon='TRIA_LEFT')
  op.target, op.delta = target, -1
  row.label(text=f'{first - start + 1}–{last - start} of {stop - start}')
  op = row.operator(ops.GENOME_OT_page.bl_idname, text='', icon='TRIA_RIGHT')
  op.target, op.delta = target, 1
  col = layout.column(align=True)
  for index in range(first, last):
    col.prop(pg, prop, index=index, text=names[index], slider=True)


class GENOME_PT_identity_components(_HeadPanel, bpy.types.Panel):
  bl_label = 'Components'
  bl_parent_id = 'GENOME_PT_identity'
  bl_options = {'DEFAULT_CLOSED'}

  def draw(self, context):
    model = _model_or_none()
    if model is None:
      return
    pg = _head(context).genome
    _draw_components(self.layout, pg, 'identity', 'identity_region',
                     'identity_page', model.identity_ranges,
                     model.identity_names, 'identity')
    op = self.layout.operator(ops.GENOME_OT_reset_identity.bl_idname,
                              text='Reset Page', icon='LOOP_BACK')
    op.scope = 'page'


class GENOME_PT_expression(_HeadPanel, bpy.types.Panel):
  bl_label = 'Expression'
  bl_parent_id = 'GENOME_PT_main'

  def draw_header(self, _context):
    self.layout.label(icon_value=icons.get('region_mouth'))

  def draw(self, context):
    layout = self.layout
    head = _head(context)
    row = layout.row(align=True)
    row.operator(ops.GENOME_OT_reset_expression.bl_idname, icon='LOOP_BACK')
    row.operator(ops.GENOME_OT_random_expression.bl_idname, text='Random',
                 icon='MOD_NOISE')
    row.operator(ops.GENOME_OT_save_expression.bl_idname, text='Save',
                 icon='FILE_TICK')

    semantic_names = set()
    col = layout.column(align=True)
    for class_name, label in semantic.EXPRESSIONS:
      name = rig.EXPRESSION_KEY_PREFIX + class_name
      semantic_names.add(name)
      key = rig.shape_key(head, name)
      if key is None:
        continue
      row = col.row(align=True)
      row.prop(key, 'value', text=label, slider=True)
      op = row.operator(ops.GENOME_OT_vary_expression.bl_idname, text='',
                        icon='FILE_REFRESH')
      op.key_name, op.canonical = name, False

    extra = []
    for name in rig.expression_vectors(head):
      if name in semantic_names or name.startswith('anim_'):
        continue
      key = rig.shape_key(head, name)
      if key is not None:
        extra.append(key)
    if extra:
      col = layout.column(align=True)
      col.label(text='Saved')
      for key in extra:
        label = key.name
        if label == rig.PUPIL_KEY:
          continue
        col.prop(key, 'value', text=label.removeprefix(
            rig.EXPRESSION_KEY_PREFIX).replace('_', ' ').title(), slider=True)

    col = layout.column(align=True)
    key = rig.shape_key(head, rig.PUPIL_KEY)
    if key is not None:
      col.prop(key, 'value', text='Pupil Dilation', slider=True)
    key = rig.shape_key(head, rig.CUSTOM_EXPRESSION_KEY)
    if key is not None:
      col.prop(key, 'value', text='Custom Expression', slider=True)
    anim = [b for b in head.data.shape_keys.key_blocks
            if b.name.startswith('anim_')] if head.data.shape_keys else []
    if anim:
      layout.label(text=f'{len(anim)} animated expression keys',
                   icon='ACTION')


class GENOME_PT_expression_components(_HeadPanel, bpy.types.Panel):
  bl_label = 'Custom Expression Components'
  bl_parent_id = 'GENOME_PT_expression'
  bl_options = {'DEFAULT_CLOSED'}

  def draw(self, context):
    model = _model_or_none()
    if model is None:
      return
    pg = _head(context).genome
    _draw_components(self.layout, pg, 'custom_expression',
                     'expression_region', 'expression_page',
                     model.expression_ranges, model.expression_names,
                     'expression')


class GENOME_PT_pose(_HeadPanel, bpy.types.Panel):
  bl_label = 'Pose & Gaze'
  bl_parent_id = 'GENOME_PT_main'

  def draw_header(self, _context):
    self.layout.label(icon='ARMATURE_DATA')

  def draw(self, context):
    layout = self.layout
    head = _head(context)
    pg = head.genome
    if pg.rig is None:
      layout.label(text='This head has no rig.', icon='INFO')
      return
    row = layout.row(align=True)
    row.scale_y = 1.2
    posing = context.mode == 'POSE'
    row.operator(ops.GENOME_OT_pose_mode.bl_idname,
                 text='Back to Head' if posing else 'Pose Rig',
                 icon='OBJECT_DATA' if posing else 'POSE_HLT')
    row.operator(ops.GENOME_OT_reset_pose.bl_idname, text='', icon='LOOP_BACK')
    if pg.joints_dirty:
      box = layout.box()
      box.alert = True
      row = box.row()
      row.label(text='Bones out of date', icon='ERROR')
      row.operator(ops.GENOME_OT_sync_rig.bl_idname, icon='FILE_REFRESH')
    constraints = rig.gaze_constraints(head)
    if constraints:
      col = layout.column(align=True)
      _iprop(col, pg, 'gaze_influence', 'gaze', slider=True)
      if pg.gaze_target is not None:
        col.prop(pg.gaze_target, 'location', text='Gaze Target')
    else:
      layout.operator(ops.GENOME_OT_add_gaze.bl_idname,
                      icon_value=icons.get('gaze'))


class GENOME_PT_materials(_HeadPanel, bpy.types.Panel):
  bl_label = 'Materials'
  bl_parent_id = 'GENOME_PT_main'
  bl_options = {'DEFAULT_CLOSED'}

  def draw_header(self, _context):
    self.layout.label(icon='MATERIAL')

  def draw(self, context):
    layout = self.layout
    head = _head(context)
    for slot in head.material_slots:
      node = procedural.shader_node(slot.material)
      if node is None:
        continue
      if 'Skin Tone' in node.inputs:
        box = layout.box()
        box.label(text='Skin', icon_value=icons.get('mat_skin'))
        row = box.row(align=True)
        for index, (label, _) in enumerate(procedural.SKIN_TONES):
          row.operator(ops.GENOME_OT_skin_tone.bl_idname,
                       text=label).index = index
        box.prop(node.inputs['Skin Tone'], 'default_value', text='Tone')
        col = box.column(align=True)
        for name in ('Redness', 'Mottling', 'Freckles', 'Lip Tint'):
          col.prop(node.inputs[name], 'default_value', text=name, slider=True)
        row = box.row(align=True)
        row.prop(node.inputs['Eyebrows'], 'default_value', text='Eyebrows',
                 slider=True)
        row.prop(node.inputs['Brow Color'], 'default_value', text='')
        col = box.column(align=True)
        for name in ('Pores', 'Roughness', 'Oiliness'):
          col.prop(node.inputs[name], 'default_value', text=name, slider=True)
        col.prop(node.inputs['Subsurface'], 'default_value',
                 text='Subsurface')
      elif 'Iris Color' in node.inputs:
        row = layout.row(align=True)
        row.label(text='Iris', icon_value=icons.get('mat_iris'))
        row.prop(node.inputs['Iris Color'], 'default_value', text='')
        row.prop(node.inputs['Fibers'], 'default_value', text='Fibers',
                 slider=True)
    col = layout.column(align=True)
    shown = 0
    for slot in head.material_slots:
      mat = slot.material
      if mat is None or mat.node_tree is None:
        continue
      bsdf = mat.node_tree.nodes.get('Principled BSDF')
      if bsdf is None:
        continue
      row = col.row(align=True)
      label = mat.name.removeprefix('GNM ').split('.')[0]
      row.label(text=label, icon_value=icons.get(f'mat_{label.lower()}'))
      base = bsdf.inputs['Base Color']
      if base.is_linked:
        row.label(text='Texture', icon='IMAGE_DATA')
      else:
        row.prop(base, 'default_value', text='')
      row.prop(bsdf.inputs['Roughness'], 'default_value', text='',
               slider=True)
      shown += 1
    if not shown:
      layout.label(text='No GNM materials.')
    layout.operator(ops.GENOME_OT_load_udim.bl_idname, icon='UV')


class GENOME_PT_fit(_HeadPanel, bpy.types.Panel):
  bl_label = 'Sculpt & Fit'
  bl_parent_id = 'GENOME_PT_main'
  bl_options = {'DEFAULT_CLOSED'}

  def draw_header(self, _context):
    self.layout.label(icon='SCULPTMODE_HLT')

  def draw(self, context):
    layout = self.layout
    col = layout.column(align=True)
    col.operator(ops.GENOME_OT_sculpt_identity.bl_idname, icon='SCULPTMODE_HLT')
    col.operator(ops.GENOME_OT_project.bl_idname, icon='SNAP_ON')
    layout.label(text='Sculpt freely, then project back:', icon='INFO')
    layout.label(text='the result stays a clean, riggable GNM face.')
    head = _head(context)
    key = rig.shape_key(head, rig.RESIDUAL_KEY)
    if key is not None:
      layout.prop(key, 'value', text='Sculpt Detail', slider=True)


class GENOME_PT_io(_HeadPanel, bpy.types.Panel):
  bl_label = 'Import / Export'
  bl_parent_id = 'GENOME_PT_main'
  bl_options = {'DEFAULT_CLOSED'}

  def draw_header(self, _context):
    self.layout.label(icon='FILE_FOLDER')

  def draw(self, _context):
    col = self.layout.column(align=True)
    col.operator(ops.GENOME_OT_import_params.bl_idname, text='Import Parameters',
                 icon='IMPORT')
    col.operator(ops.GENOME_OT_export_params.bl_idname, text='Export Parameters',
                 icon='EXPORT')
    self.layout.label(text='.json / .npz compatible with gnm.shape',
                      icon='INFO')


def _add_menu(self, _context):
  layout = self.layout
  layout.separator()
  layout.operator(ops.GENOME_OT_add_head.bl_idname,
                  icon_value=icons.get('region_head'))
  layout.operator(ops.GENOME_OT_add_crowd.bl_idname, icon='COMMUNITY')


CLASSES = (
    GENOME_PT_main,
    GENOME_PT_identity,
    GENOME_PT_identity_components,
    GENOME_PT_expression,
    GENOME_PT_expression_components,
    GENOME_PT_pose,
    GENOME_PT_materials,
    GENOME_PT_fit,
    GENOME_PT_io,
)


def register():
  for cls in CLASSES:
    bpy.utils.register_class(cls)
  bpy.types.VIEW3D_MT_mesh_add.append(_add_menu)


def unregister():
  bpy.types.VIEW3D_MT_mesh_add.remove(_add_menu)
  for cls in reversed(CLASSES):
    bpy.utils.unregister_class(cls)
