# Copyright 2026 The Genome Authors.
# Licensed under the Apache License, Version 2.0.
"""Add-on preferences and the GNM model download."""

import os
import pathlib
import threading
import urllib.request

import bpy

from .core import gnm_model


class _Download:
  """State of the background model download (one at a time)."""

  thread: threading.Thread | None = None
  done = 0
  total = 0
  error = ''
  finished = False


def _download_worker(url: str, destination: pathlib.Path):
  temp = destination.with_suffix(f'.npz.part{os.getpid()}')
  try:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={'User-Agent': 'genome-blender'})
    with urllib.request.urlopen(request, timeout=60) as response:
      _Download.total = int(response.headers.get('Content-Length') or 0)
      with open(temp, 'wb') as out:
        while chunk := response.read(256 * 1024):
          out.write(chunk)
          _Download.done += len(chunk)
    gnm_model.GNMHead(temp)  # Validate before publishing the file.
    temp.replace(destination)
  except Exception as e:  # pylint: disable=broad-except
    _Download.error = str(e)
    if temp.exists():
      temp.unlink()
  finally:
    _Download.finished = True


def _redraw_preferences():
  for window in bpy.context.window_manager.windows:
    for area in window.screen.areas:
      if area.type in ('PREFERENCES', 'VIEW_3D'):
        area.tag_redraw()
  if _Download.finished:
    _Download.thread = None
    return None
  return 0.25


def download_in_progress() -> bool:
  return _Download.thread is not None


def draw_download_status(layout):
  if download_in_progress():
    if _Download.total:
      factor = _Download.done / _Download.total
      text = (f'Downloading {_Download.done / 1e6:.1f} / '
              f'{_Download.total / 1e6:.1f} MB')
      if hasattr(layout, 'progress'):
        layout.progress(factor=factor, type='BAR', text=text)
      else:
        layout.label(text=text, icon='IMPORT')
    else:
      layout.label(text='Connecting…', icon='URL')
  elif _Download.error:
    layout.label(text=f'Download failed: {_Download.error}', icon='ERROR')


class GENOME_OT_download_model(bpy.types.Operator):
  """Download the GNM Head v3 model (~50 MB) from Hugging Face into the \
shared GNM cache"""

  bl_idname = 'genome.download_model'
  bl_label = 'Download GNM Model'

  @classmethod
  def poll(cls, _context):
    return not download_in_progress()

  def execute(self, _context):
    if not bpy.app.online_access:
      self.report(
          {'ERROR'},
          'Online access is disabled. Enable it in Preferences > System > '
          'Network, or download gnm_head.npz manually.')
      return {'CANCELLED'}
    destination = gnm_model.default_model_path()
    _Download.done = _Download.total = 0
    _Download.error, _Download.finished = '', False
    _Download.thread = threading.Thread(
        target=_download_worker, args=(gnm_model.MODEL_URL, destination),
        daemon=True)
    _Download.thread.start()
    bpy.app.timers.register(_redraw_preferences, first_interval=0.25)
    self.report({'INFO'}, f'Downloading GNM model to {destination}')
    return {'FINISHED'}


class GenomePreferences(bpy.types.AddonPreferences):
  bl_idname = __package__

  model_path: bpy.props.StringProperty(
      name='Model File',
      description='Path to gnm_head.npz. Leave empty to use the shared GNM '
      'cache (~/.cache/gnm/models, or $GNM_CACHE_DIR), the same location the '
      'official gnm Python package uses',
      subtype='FILE_PATH',
  )

  def draw(self, _context):
    from . import rig  # pylint: disable=g-import-not-at-top
    layout = self.layout
    layout.use_property_split = True
    layout.prop(self, 'model_path')
    box = layout.box()
    path = rig.model_path()
    if rig.model_available():
      size = os.path.getsize(path) / 1e6
      box.label(text=f'Model found: {path} ({size:.0f} MB)', icon='CHECKMARK')
    else:
      box.label(text=f'No model at {path}', icon='ERROR')
      row = box.row()
      row.operator(GENOME_OT_download_model.bl_idname, icon='IMPORT')
      if not bpy.app.online_access:
        box.label(text='Requires Preferences > System > Network > '
                  'Allow Online Access', icon='INFO')
    draw_download_status(box)
    col = layout.column(align=True)
    col.label(text='GNM Head is released by Google under Apache 2.0. '
              'This add-on is an independent integration.', icon='INFO')


CLASSES = (GENOME_OT_download_model, GenomePreferences)


def register():
  for cls in CLASSES:
    bpy.utils.register_class(cls)


def unregister():
  for cls in reversed(CLASSES):
    bpy.utils.unregister_class(cls)
