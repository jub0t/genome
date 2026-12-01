# Copyright 2026 The Genome Authors.
# Licensed under the Apache License, Version 2.0.
"""Genome: Google's GNM Head parametric model as native Blender rigs."""

import bpy

from . import icons
from . import ops
from . import prefs
from . import props
from . import rig
from . import ui

_MODULES = (icons, prefs, props, ops, ui)


@bpy.app.handlers.persistent
def _on_depsgraph_update(_scene, depsgraph):
  """Re-syncs bones when an identity key's strength changes."""
  screen = getattr(bpy.context, 'screen', None)
  if screen is not None and screen.is_animation_playing:
    return
  for update in depsgraph.updates:
    if not isinstance(update.id, bpy.types.Key):
      continue
    head = update.id.original.user if update.id.original else None
    if head is None or not isinstance(head, bpy.types.Mesh):
      continue
    for obj in bpy.data.objects:
      if obj.data is not head or not obj.genome.is_head or not obj.genome.rig:
        continue
      strength = rig.identity_strength(obj)
      if abs(strength - obj.genome.last_strength) > 1e-6:
        obj.genome.last_strength = strength
        if rig.model_available():
          rig.request_joint_sync(obj)


def register():
  for module in _MODULES:
    module.register()
  bpy.app.handlers.depsgraph_update_post.append(_on_depsgraph_update)


def unregister():
  if _on_depsgraph_update in bpy.app.handlers.depsgraph_update_post:
    bpy.app.handlers.depsgraph_update_post.remove(_on_depsgraph_update)
  if bpy.app.timers.is_registered(rig._sync_timer):  # pylint: disable=protected-access
    bpy.app.timers.unregister(rig._sync_timer)  # pylint: disable=protected-access
  for module in reversed(_MODULES):
    module.unregister()
