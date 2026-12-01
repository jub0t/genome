# Copyright 2026 The Genome Authors.
# Licensed under the Apache License, Version 2.0.
"""Per-object GNM head settings (`Object.genome`)."""

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
)


def _identity_changed(self, _context):
  if self.is_head and not self.suspend_updates:
    from . import rig  # pylint: disable=g-import-not-at-top
    try:
      rig.write_identity(self.id_data)
    except rig.ModelMissingError as e:
      print(f'Genome: {e}')


def _custom_expression_changed(self, _context):
  if self.is_head and not self.suspend_updates:
    from . import rig  # pylint: disable=g-import-not-at-top
    try:
      rig.write_custom_expression(self.id_data)
    except rig.ModelMissingError as e:
      print(f'Genome: {e}')


def _generator_changed(self, _context):
  if self.live_generate and self.is_head and not self.suspend_updates:
    from . import rig  # pylint: disable=g-import-not-at-top
    try:
      rig.generate_identity(self.id_data)
    except rig.ModelMissingError as e:
      print(f'Genome: {e}')


def _gaze_changed(self, _context):
  from . import rig  # pylint: disable=g-import-not-at-top
  for constraint in rig.gaze_constraints(self.id_data):
    constraint.influence = self.gaze_influence


_IDENTITY_REGIONS = [
    ('head', 'Head', 'Head and face shape (170 components)', 'region_head'),
    ('eyes', 'Eyes', 'Eyeball shape (3 components)', 'region_eyes'),
    ('teeth', 'Teeth', 'Teeth and gums (80 components)', 'region_teeth'),
]
_EXPRESSION_REGIONS = [
    ('lower_face_region', 'Mouth', 'Mouth, cheeks and jaw (150 components)',
     'region_mouth'),
    ('left_eye_region', 'Left Eye', 'Left eye region (100 components)',
     'region_left_eye'),
    ('right_eye_region', 'Right Eye', 'Right eye region (100 components)',
     'region_right_eye'),
    ('tongue', 'Tongue', 'Tongue (32 components)', 'region_tongue'),
]
# Blender requires Python to keep references to dynamic enum items.
_ENUM_CACHE = {}


def _enum_items(key, regions, extra=()):
  def items(_self, _context):
    from . import icons  # pylint: disable=g-import-not-at-top
    _ENUM_CACHE[key] = [
        (identifier, name, description, icons.get(icon) or 'NONE', index)
        for index, (identifier, name, description, icon) in enumerate(
            (*extra, *regions))
    ]
    return _ENUM_CACHE[key]
  return items


class GenomeHeadSettings(bpy.types.PropertyGroup):
  """Settings stored on each GNM head mesh."""

  is_head: BoolProperty(default=False, options={'HIDDEN'})
  suspend_updates: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})
  joints_dirty: BoolProperty(default=False, options={'HIDDEN'})
  rig: PointerProperty(type=bpy.types.Object, name='Rig')
  gaze_target: PointerProperty(type=bpy.types.Object, name='Gaze Target')
  gaze_influence: FloatProperty(
      name='Gaze', min=0.0, max=1.0, default=1.0, subtype='FACTOR',
      update=_gaze_changed,
      description='How strongly the eyes follow the gaze target')
  last_strength: FloatProperty(default=1.0, options={'HIDDEN'})

  # Multi-dimensional arrays: a flat FloatVectorProperty is capped at 32.
  identity: FloatVectorProperty(
      name='Identity',
      description='GNM identity coefficients (typical range -3 to 3)',
      size=(8, 32),
      soft_min=-3.0,
      soft_max=3.0,
      precision=2,
      update=_identity_changed,
      options=set(),
  )
  custom_expression: FloatVectorProperty(
      name='Custom Expression',
      description='GNM expression coefficients for the custom expression key',
      size=(12, 32),
      soft_min=-3.0,
      soft_max=3.0,
      precision=2,
      update=_custom_expression_changed,
      options=set(),
  )

  # Semantic identity generator.
  female: FloatProperty(update=_generator_changed, name='Female', min=0.0, max=1.0, default=0.5,
                        subtype='FACTOR')
  male: FloatProperty(update=_generator_changed, name='Male', min=0.0, max=1.0, default=0.5,
                      subtype='FACTOR')
  middle_eastern: FloatProperty(update=_generator_changed, name='Middle Eastern', min=0.0, max=1.0,
                                default=0.25, subtype='FACTOR')
  asian: FloatProperty(update=_generator_changed, name='Asian', min=0.0, max=1.0, default=0.25,
                       subtype='FACTOR')
  white: FloatProperty(update=_generator_changed, name='White', min=0.0, max=1.0, default=0.25,
                       subtype='FACTOR')
  black: FloatProperty(update=_generator_changed, name='Black', min=0.0, max=1.0, default=0.25,
                       subtype='FACTOR')
  seed: IntProperty(name='Seed', default=0, min=0, update=_generator_changed,
                    description='Latent sample; the same seed and weights '
                    'always give the same face')
  temperature: FloatProperty(
      name='Variation', min=0.0, soft_max=2.0, default=1.0,
      update=_generator_changed,
      description='Scale of the latent sample: 0 gives the most typical face '
      'for the chosen weights, higher values give more distinctive faces')
  live_generate: BoolProperty(
      name='Live', default=True,
      description='Regenerate the identity whenever a generator setting '
      'changes')

  # PCA randomiser.
  random_scope: EnumProperty(
      name='Scope',
      items=_enum_items('scope', _IDENTITY_REGIONS,
                        (('all', 'All', 'Head, eyes and teeth', ''),)),
      default=1,
  )
  random_sigma: FloatProperty(name='Sigma', min=0.0, soft_max=3.0,
                              default=1.0,
                              description='Standard deviation of samples')

  # UI state.
  identity_region: EnumProperty(
      name='Region', items=_enum_items('identity', _IDENTITY_REGIONS))
  identity_page: IntProperty(name='Page', min=0, default=0)
  expression_region: EnumProperty(
      name='Region', items=_enum_items('expression', _EXPRESSION_REGIONS))
  expression_page: IntProperty(name='Page', min=0, default=0)
  expression_seed: IntProperty(name='Seed', min=0, default=0)

CLASSES = (GenomeHeadSettings,)


def register():
  for cls in CLASSES:
    bpy.utils.register_class(cls)
  bpy.types.Object.genome = PointerProperty(type=GenomeHeadSettings)


def unregister():
  del bpy.types.Object.genome
  for cls in reversed(CLASSES):
    bpy.utils.unregister_class(cls)
