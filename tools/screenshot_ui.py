"""Opens Blender's UI with a GNM head and screenshots it (for the README)."""

import os
import sys

import addon_utils
import bpy

OUT = sys.argv[sys.argv.index('--') + 1]
addon_utils.enable('bl_ext.user_default.genome', default_set=True)
bpy.context.preferences.view.show_splash = False
for window in bpy.context.window_manager.windows:  # Close the splash.
  for area in window.screen.areas:
    area.tag_redraw()


def view3d():
  for window in bpy.context.window_manager.windows:
    for area in window.screen.areas:
      if area.type == 'VIEW_3D':
        region = next(r for r in area.regions if r.type == 'WINDOW')
        return window, area, region
  return None


def setup():
  for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj)
  window, area, region = view3d()
  with bpy.context.temp_override(window=window, area=area, region=region):
    bpy.context.scene.frame_set(1)
    bpy.ops.genome.add_head(start='GENERATED', seed=4)
    head = bpy.context.active_object
    head.data.shape_keys.key_blocks['exp_happy'].value = 0.55
    head.data.shape_keys.key_blocks['exp_squint'].value = 0.25
    head.genome.rig.pose.bones['head'].rotation_quaternion = (
        0.985, 0.0, 0.17, 0.0)  # Turn (about the bone's up axis).
    space = area.spaces.active
    space.shading.type = 'MATERIAL'
    space.show_region_ui = True
    space.overlay.show_floor = False
    space.overlay.show_relationship_lines = False
    space.overlay.show_cursor = False
    space.overlay.show_axis_x = space.overlay.show_axis_y = False
    bpy.ops.view3d.view_axis(type='FRONT')
    space.region_3d.view_perspective = 'PERSP'
    bpy.ops.view3d.view_selected()
    space.region_3d.view_distance *= 1.12
    for r in area.regions:
      if r.type == 'UI':
        try:
          r.active_panel_category = 'Genome'
        except (AttributeError, TypeError):
          pass
  return None


def open_tab():
  _, area, _ = view3d()
  for r in area.regions:
    if r.type == 'UI':
      try:
        r.active_panel_category = 'Genome'
      except (AttributeError, TypeError) as e:
        print('Genome screenshot: cannot switch tab:', e)
  return None


def shoot():
  window = bpy.context.window_manager.windows[0]
  with bpy.context.temp_override(window=window):
    if window.screen.is_animation_playing:
      bpy.ops.screen.animation_cancel(restore_frame=True)
    bpy.ops.screen.screenshot(filepath=OUT)
  bpy.ops.wm.quit_blender()


bpy.app.timers.register(setup, first_interval=1.0)
bpy.app.timers.register(open_tab, first_interval=3.0)
bpy.app.timers.register(shoot, first_interval=5.0)
