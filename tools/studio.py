"""Shared studio setup for README renders (run inside Blender)."""

import math
import os

import bpy
from mathutils import Vector

HDRI = os.path.join(
    os.path.dirname(bpy.app.binary_path), '..', 'Resources',
    '.'.join(map(str, bpy.app.version[:2])), 'datafiles', 'studiolights',
    'world', 'studio.exr')


def clear_scene():
  for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj)


def setup_studio(target=(0.0, 0.0, 0.24), distance=0.9, lens=85,
                 resolution=(1600, 1000), engine='BLENDER_EEVEE', ortho_scale=None,
                 view=(0.18, -1.0, 0.06), hdri=HDRI, hdri_strength=0.6,
                 background=(0.035, 0.037, 0.042)):
  scene = bpy.context.scene
  scene.render.engine = engine
  scene.render.resolution_x, scene.render.resolution_y = resolution
  scene.render.film_transparent = False
  scene.view_settings.view_transform = 'AgX'
  scene.view_settings.look = 'AgX - Medium High Contrast'
  if engine == 'CYCLES':
    scene.cycles.samples = 128
    scene.cycles.use_denoising = True
    scene.cycles.device = 'GPU'
    prefs = bpy.context.preferences.addons['cycles'].preferences
    for backend in ('METAL', 'OPTIX', 'CUDA', 'HIP', 'ONEAPI'):
      try:
        prefs.compute_device_type = backend
        break
      except TypeError:
        continue
    prefs.get_devices()
    for device in prefs.devices:
      device.use = True
  else:
    eevee = scene.eevee
    eevee.taa_render_samples = 64
    if hasattr(eevee, 'use_raytracing'):
      eevee.use_raytracing = True
    if hasattr(eevee, 'use_shadows'):
      eevee.use_shadows = True
  world = bpy.data.worlds.new('Studio')
  world.color = background
  if world.node_tree is None:
    world.use_nodes = True
  bg = world.node_tree.nodes.get('Background')
  bg.inputs['Color'].default_value = (*background, 1.0)
  bg.inputs['Strength'].default_value = 1.0
  if hdri and os.path.exists(hdri):
    # One of Blender's bundled studio lights: soft fill and reflections.
    env = world.node_tree.nodes.new('ShaderNodeTexEnvironment')
    env.image = bpy.data.images.load(hdri, check_existing=True)
    world.node_tree.links.new(env.outputs['Color'], bg.inputs['Color'])
    bg.inputs['Strength'].default_value = hdri_strength
  # EEVEE extracts a sun from the HDRI's hot spot; keep its shadow soft.
  if hasattr(world, 'sun_angle'):
    world.sun_angle = math.radians(45.0)
  if hasattr(world, 'use_sun_shadow_jitter'):
    world.use_sun_shadow_jitter = True
  scene.world = world

  target = Vector(target)
  cam_data = bpy.data.cameras.new('Camera')
  cam_data.lens = lens
  if ortho_scale:
    cam_data.type, cam_data.ortho_scale = 'ORTHO', ortho_scale
  cam = bpy.data.objects.new('Camera', cam_data)
  scene.collection.objects.link(cam)
  cam.location = target + Vector(view).normalized() * distance
  cam.rotation_euler = (target - cam.location).to_track_quat('-Z', 'Y').to_euler()
  scene.camera = cam

  def area(name, location, energy, size, color=(1, 1, 1)):
    data = bpy.data.lights.new(name, 'AREA')
    data.energy, data.size, data.color = energy, size, color
    light = bpy.data.objects.new(name, data)
    scene.collection.objects.link(light)
    if hasattr(data, 'use_shadow_jitter'):
      data.use_shadow_jitter = True  # Soft EEVEE shadows from the area size.
    light.location = target + Vector(location)
    light.rotation_euler = (target - light.location).to_track_quat(
        '-Z', 'Y').to_euler()

  area('Key', (-0.9, -1.1, 0.7), 28, 1.6, (1.0, 0.95, 0.88))
  area('Fill', (1.1, -0.8, 0.1), 7, 1.4, (0.85, 0.9, 1.0))
  area('Rim', (0.3, 1.0, 0.8), 14, 1.0, (0.9, 0.95, 1.0))
  return cam


def render(path):
  bpy.context.scene.render.filepath = path
  bpy.ops.render.render(write_still=True)
