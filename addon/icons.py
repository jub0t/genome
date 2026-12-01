# Copyright 2026 The Genome Authors.
# Licensed under the Apache License, Version 2.0.
"""Custom UI pictograms (drawn by tools/make_icons.py)."""

import pathlib

import bpy
import bpy.utils.previews

_DIR = pathlib.Path(__file__).resolve().parent / 'icons'
_previews = None


def get(name: str) -> int:
  """icon_value for `name`, or 0 (no icon) if it is unknown."""
  if _previews is None:
    return 0
  preview = _previews.get(name)
  return preview.icon_id if preview is not None else 0


def register():
  global _previews
  _previews = bpy.utils.previews.new()
  for path in sorted(_DIR.glob('*.png')):
    _previews.load(path.stem, str(path), 'IMAGE')


def unregister():
  global _previews
  if _previews is not None:
    bpy.utils.previews.remove(_previews)
  _previews = None
