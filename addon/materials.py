# Copyright 2026 The Genome Authors.
# Licensed under the Apache License, Version 2.0.
"""Procedural skin and iris shaders driven by GNM's anatomy.

Texture space is the mesh's undeformed (Generated) coordinates scaled back to
metres, so detail has a physical size, never swims when the face changes
identity or expression, and has no UV seams. Anatomical masks (flush, lips,
T-zone, brows) come from the `gnm_regions` colour attribute, and iris fibres
from the `gnm_iris` attribute (see core/skin.py).
"""

import math

import bpy

SKIN_GROUP = 'GNM Skin v3'
IRIS_GROUP = 'GNM Iris v1'
REGIONS_ATTRIBUTE = 'gnm_regions'
IRIS_ATTRIBUTE = 'gnm_iris'

# Linear albedo presets along the Fitzpatrick scale (I = lightest).
SKIN_TONES = (
    ('I', (0.62, 0.43, 0.34)),
    ('II', (0.53, 0.34, 0.25)),
    ('III', (0.42, 0.26, 0.17)),
    ('IV', (0.29, 0.17, 0.10)),
    ('V', (0.15, 0.083, 0.048)),
    ('VI', (0.065, 0.034, 0.020)),
)

# name, socket type, default, (min, max)
SKIN_INPUTS = (
    ('Skin Tone', 'NodeSocketColor', (*SKIN_TONES[1][1], 1.0), None),
    ('Redness', 'NodeSocketFloat', 0.5, (0.0, 1.0)),
    ('Mottling', 'NodeSocketFloat', 0.5, (0.0, 1.0)),
    ('Freckles', 'NodeSocketFloat', 0.0, (0.0, 1.0)),
    ('Lip Tint', 'NodeSocketFloat', 0.6, (0.0, 1.0)),
    ('Eyebrows', 'NodeSocketFloat', 0.9, (0.0, 1.0)),
    ('Brow Color', 'NodeSocketColor', (0.018, 0.011, 0.007, 1.0), None),
    ('Pores', 'NodeSocketFloat', 0.6, (0.0, 1.0)),
    ('Relief', 'NodeSocketFloat', 0.5, (0.0, 1.0)),
    ('Roughness', 'NodeSocketFloat', 0.45, (0.0, 1.0)),
    ('Oiliness', 'NodeSocketFloat', 0.4, (0.0, 1.0)),
    ('Subsurface', 'NodeSocketFloat', 0.004, (0.0, 0.05)),
    ('Object Size', 'NodeSocketVector', (0.26, 0.25, 0.34), None),
)
IRIS_INPUTS = (
    ('Iris Color', 'NodeSocketColor', (0.20, 0.11, 0.05, 1.0), None),
    ('Fibers', 'NodeSocketFloat', 0.7, (0.0, 1.0)),
)


class _Builder:
  """Small helpers for wiring node trees."""

  def __init__(self, tree):
    self.tree = tree
    self.x = 0

  def node(self, kind, **settings):
    node = self.tree.nodes.new(kind)
    for key, value in settings.items():
      setattr(node, key, value)
    node.location = (self.x, 0)
    self.x += 40
    return node

  def link(self, a, b):
    self.tree.links.new(a, b)

  @staticmethod
  def sock(sockets, identifier):
    for s in sockets:
      if s.identifier == identifier:
        return s
    return sockets[identifier]

  def mix(self, factor, a, b, blend='MIX'):
    node = self.node('ShaderNodeMix', data_type='RGBA', blend_type=blend)
    self._in(self.sock(node.inputs, 'Factor_Float'), factor)
    self._in(self.sock(node.inputs, 'A_Color'), a)
    self._in(self.sock(node.inputs, 'B_Color'), b)
    return self.sock(node.outputs, 'Result_Color')

  def tint(self, color, rgb):
    """color * rgb (component-wise)."""
    return self.mix(1.0, color, (*rgb, 1.0), 'MULTIPLY')

  def math(self, operation, a, b=None, c=None, *, clamp=False):
    node = self.node('ShaderNodeMath', operation=operation, use_clamp=clamp)
    for socket, value in zip(node.inputs, (a, b, c)):
      if value is not None:
        self._in(socket, value)
    return node.outputs[0]

  def ramp(self, value, stops):
    """Linear remap of `value` through [(position, grey), ...]."""
    node = self.node('ShaderNodeValToRGB')
    elements = node.color_ramp.elements
    while len(elements) > len(stops):
      elements.remove(elements[-1])
    while len(elements) < len(stops):
      elements.new(0.5)
    for element, (position, grey) in zip(elements, stops):
      element.position = position
      element.color = (grey, grey, grey, 1.0)
    self._in(node.inputs['Fac'], value)
    return node.outputs['Color']

  def noise(self, vector, scale, detail=2.0, roughness=0.5):
    node = self.node('ShaderNodeTexNoise')
    self._in(node.inputs['Vector'], vector)
    node.inputs['Scale'].default_value = scale
    node.inputs['Detail'].default_value = detail
    node.inputs['Roughness'].default_value = roughness
    return node.outputs['Fac']

  def voronoi(self, vector, scale, randomness=1.0):
    node = self.node('ShaderNodeTexVoronoi', feature='F1')
    self._in(node.inputs['Vector'], vector)
    node.inputs['Scale'].default_value = scale
    node.inputs['Randomness'].default_value = randomness
    return node.outputs['Distance']

  def _in(self, socket, value):
    if isinstance(value, bpy.types.NodeSocket):
      self.link(value, socket)
    else:
      socket.default_value = value


def _new_group(name, inputs, output_name, output_type):
  group = bpy.data.node_groups.new(name, 'ShaderNodeTree')
  for socket_name, socket_type, default, limits in inputs:
    socket = group.interface.new_socket(socket_name, in_out='INPUT',
                                        socket_type=socket_type)
    socket.default_value = default
    if limits is not None:
      socket.min_value, socket.max_value = limits
  group.interface.new_socket(output_name, in_out='OUTPUT',
                             socket_type=output_type)
  return group


def skin_group():
  """The shared skin node group (built once per file)."""
  group = bpy.data.node_groups.get(SKIN_GROUP)
  if group is not None:
    return group
  group = _new_group(SKIN_GROUP, SKIN_INPUTS, 'BSDF', 'NodeSocketShader')
  b = _Builder(group)
  gin = b.node('NodeGroupInput')
  gout = b.node('NodeGroupOutput')
  i = gin.outputs

  # Texture space in metres.
  coords = b.node('ShaderNodeTexCoord')
  p = b.node('ShaderNodeVectorMath', operation='MULTIPLY')
  b.link(coords.outputs['Generated'], p.inputs[0])
  b.link(i['Object Size'], p.inputs[1])
  p = p.outputs['Vector']

  regions = b.node('ShaderNodeAttribute', attribute_name=REGIONS_ATTRIBUTE,
                   attribute_type='GEOMETRY')
  split = b.node('ShaderNodeSeparateColor')
  b.link(regions.outputs['Color'], split.inputs['Color'])
  flush_mask, lips_mask, tzone_mask = split.outputs
  brow_mask = regions.outputs['Alpha']

  tone = i['Skin Tone']
  # 1. Mottling: broad warm/cool variation plus fine blotches.
  broad = b.noise(p, 14.0, detail=5.0, roughness=0.6)
  hue = b.mix(broad, b.tint(tone, (1.10, 0.86, 0.84)),
              b.tint(tone, (1.03, 1.0, 0.84)))
  color = b.mix(b.math('MULTIPLY', i['Mottling'], 0.8), tone, hue)
  fine = b.ramp(b.noise(p, 160.0, detail=3.0), [(0.3, 0.86), (0.7, 1.08)])
  color = b.mix(b.math('MULTIPLY', i['Mottling'], 0.6), color, fine,
                'MULTIPLY')
  # 2. Flush on cheeks, nose and ears.
  color = b.mix(b.math('MULTIPLY', flush_mask, i['Redness']), color,
                b.tint(color, (1.18, 0.70, 0.68)))
  # 3. Lips.
  color = b.mix(b.math('MULTIPLY', lips_mask, i['Lip Tint']), color,
                b.tint(color, (0.92, 0.52, 0.55)))
  # 4. Freckles, in clusters, never on the lips.
  spots = b.ramp(b.voronoi(p, 650.0), [(0.0, 1.0), (0.22, 0.0)])
  clusters = b.ramp(b.noise(p, 10.0), [(0.42, 0.0), (0.62, 1.0)])
  freckles = b.math('MULTIPLY', b.math('MULTIPLY', spots, clusters),
                    i['Freckles'])
  freckles = b.math('MULTIPLY', freckles, b.math('SUBTRACT', 1.0, lips_mask))
  color = b.mix(freckles, color, b.tint(color, (0.6, 0.43, 0.33)))
  # 5. Eyebrows: a soft base tint of dense short hairs plus long sparse
  #    strokes along the brow, all on the core of GNM's brow region.
  brow = b.ramp(brow_mask, [(0.5, 0.0), (0.85, 1.0)])
  brow = b.math('MULTIPLY', brow, i['Eyebrows'], clamp=True)
  color = b.mix(b.math('MULTIPLY', brow, 0.35), color, i['Brow Color'])
  strand_space = b.node('ShaderNodeVectorMath', operation='MULTIPLY')
  b.link(p, strand_space.inputs[0])
  strand_space.inputs[1].default_value = (0.06, 1.0, 1.0)  # Long along X.
  strands = b.ramp(b.noise(strand_space.outputs['Vector'], 2400.0,
                           detail=1.0), [(0.52, 0.0), (0.6, 1.0)])
  clumps = b.ramp(b.noise(p, 300.0, detail=2.0), [(0.3, 0.5), (0.6, 1.0)])
  strokes = b.math('MULTIPLY', brow, b.math('MULTIPLY', strands, clumps))
  color = b.mix(strokes, color, b.tint(i['Brow Color'], (0.7, 0.7, 0.7)))
  # 6. Surface: pores (slightly distorted cells, denser in the T-zone),
  #    micro grain and mid-scale relief.
  warp = b.node('ShaderNodeVectorMath', operation='MULTIPLY_ADD')
  warp_noise = b.node('ShaderNodeTexNoise')
  b.link(p, warp_noise.inputs['Vector'])
  warp_noise.inputs['Scale'].default_value = 700.0
  b.link(warp_noise.outputs['Color'], warp.inputs[0])
  warp.inputs[1].default_value = (0.0005, 0.0005, 0.0005)
  b.link(p, warp.inputs[2])
  skin_space = warp.outputs['Vector']
  # The polygonal cell network of real skin: raised cells, grooves between.
  edges = b.node('ShaderNodeTexVoronoi', feature='DISTANCE_TO_EDGE')
  b.link(skin_space, edges.inputs['Vector'])
  edges.inputs['Scale'].default_value = 700.0
  grooves = b.ramp(edges.outputs['Distance'], [(0.0, 0.0), (0.09, 1.0)])
  fine_edges = b.node('ShaderNodeTexVoronoi', feature='DISTANCE_TO_EDGE')
  b.link(skin_space, fine_edges.inputs['Vector'])
  fine_edges.inputs['Scale'].default_value = 1900.0
  fine_grooves = b.ramp(fine_edges.outputs['Distance'], [(0.0, 0.0),
                                                         (0.12, 1.0)])
  cells = b.math('MULTIPLY', grooves, b.math('MULTIPLY_ADD', fine_grooves,
                                              0.5, 0.5))
  # Pores: pits at cell junctions, denser in the T-zone.
  pits = b.ramp(b.voronoi(skin_space, 1100.0), [(0.0, 1.0), (0.2, 0.0)])
  density = b.math('MULTIPLY_ADD', tzone_mask, 0.8, 0.5)
  pits = b.math('MULTIPLY', pits, density)
  micro = b.noise(p, 4500.0, detail=2.0)
  relief = b.math('MULTIPLY_ADD', b.noise(p, 30.0, detail=6.0, roughness=0.6),
                  0.6, b.math('MULTIPLY', b.noise(p, 140.0, detail=4.0), 0.4))
  # Texture is weaker on the lips and eyelids' thin skin.
  texture = b.math('MULTIPLY', i['Pores'],
                   b.math('SUBTRACT', 1.0, b.math('MULTIPLY', lips_mask, 0.7)))
  height = b.math('MULTIPLY_ADD', cells, 0.8,
                  b.math('MULTIPLY', micro, 0.2))
  height = b.math('SUBTRACT', height, b.math('MULTIPLY', pits, 0.9))
  height = b.math('MULTIPLY', height, texture)
  height = b.math('MULTIPLY_ADD', relief, b.math('MULTIPLY', i['Relief'], 4.0),
                  height)
  bump = b.node('ShaderNodeBump')
  bump.inputs['Strength'].default_value = 0.6
  bump.inputs['Distance'].default_value = 0.0002
  b.link(height, bump.inputs['Height'])
  # Grooves and pores catch a little shadow and dirt.
  cavity = b.math('MULTIPLY', b.math('SUBTRACT', 1.0, cells),
                  b.math('MULTIPLY', texture, 0.18))
  cavity = b.math('MULTIPLY_ADD', pits, b.math('MULTIPLY', texture, 0.25),
                  cavity)
  color = b.mix(cavity, color, b.tint(color, (0.72, 0.62, 0.58)))
  # 7. Roughness: oily T-zone, glossier lips, micro variation.
  rough = b.math('SUBTRACT', i['Roughness'],
                 b.math('MULTIPLY', tzone_mask,
                        b.math('MULTIPLY', i['Oiliness'], 0.2)))
  rough = b.math('SUBTRACT', rough, b.math('MULTIPLY', lips_mask, 0.12))
  breakup = b.math('SUBTRACT', b.noise(p, 60.0, detail=4.0), 0.5)
  rough = b.math('MULTIPLY_ADD', breakup, 0.16, rough)
  rough = b.math('MULTIPLY_ADD', b.math('SUBTRACT', 1.0, cells), 0.12, rough)
  rough = b.math('MULTIPLY_ADD', micro, 0.08, b.math('SUBTRACT', rough, 0.04),
                 clamp=True)

  bsdf = b.node('ShaderNodeBsdfPrincipled')
  if hasattr(bsdf, 'subsurface_method'):
    bsdf.subsurface_method = 'RANDOM_WALK_SKIN'
  b.link(color, bsdf.inputs['Base Color'])
  b.link(rough, bsdf.inputs['Roughness'])
  b.link(bump.outputs['Normal'], bsdf.inputs['Normal'])
  bsdf.inputs['Subsurface Weight'].default_value = 1.0
  bsdf.inputs['Subsurface Radius'].default_value = (1.0, 0.35, 0.2)
  b.link(i['Subsurface'], bsdf.inputs['Subsurface Scale'])
  bsdf.inputs['Subsurface IOR'].default_value = 1.4
  bsdf.inputs['Subsurface Anisotropy'].default_value = 0.8
  bsdf.inputs['Specular IOR Level'].default_value = 0.5
  bsdf.inputs['Sheen Weight'].default_value = 0.06
  bsdf.inputs['Sheen Roughness'].default_value = 0.35
  b.link(bsdf.outputs['BSDF'], gout.inputs['BSDF'])
  return group


def iris_group():
  group = bpy.data.node_groups.get(IRIS_GROUP)
  if group is not None:
    return group
  group = _new_group(IRIS_GROUP, IRIS_INPUTS, 'BSDF', 'NodeSocketShader')
  b = _Builder(group)
  gin = b.node('NodeGroupInput')
  gout = b.node('NodeGroupOutput')
  attr = b.node('ShaderNodeAttribute', attribute_name=IRIS_ATTRIBUTE,
                attribute_type='GEOMETRY')
  sep = b.node('ShaderNodeSeparateXYZ')
  b.link(attr.outputs['Vector'], sep.inputs['Vector'])
  angle = b.math('MULTIPLY', sep.outputs['X'], 2 * math.pi)
  radius = sep.outputs['Y']
  fibre_space = b.node('ShaderNodeCombineXYZ')
  b.link(b.math('MULTIPLY', b.math('COSINE', angle), 9.0), fibre_space.inputs['X'])
  b.link(b.math('MULTIPLY', b.math('SINE', angle), 9.0), fibre_space.inputs['Y'])
  b.link(b.math('MULTIPLY', radius, 1.5), fibre_space.inputs['Z'])
  fibres = b.noise(fibre_space.outputs['Vector'], 2.5, detail=6.0,
                   roughness=0.65)
  fibres = b.ramp(fibres, [(0.3, 0.0), (0.7, 1.0)])
  iris = gin.outputs['Iris Color']
  color = b.mix(b.math('MULTIPLY', gin.outputs['Fibers'], 1.0),
                iris, b.mix(fibres, b.tint(iris, (0.45, 0.45, 0.45)),
                            b.tint(iris, (1.7, 1.6, 1.4))))
  collarette = b.ramp(radius, [(0.42, 0.0), (0.52, 1.0), (0.66, 0.0)])
  color = b.mix(b.math('MULTIPLY', collarette, 0.55), color,
                b.tint(iris, (2.2, 1.9, 1.3)))
  limbus = b.ramp(radius, [(0.78, 0.0), (1.0, 1.0)])
  color = b.mix(b.math('MULTIPLY', limbus, 0.85), color,
                b.tint(iris, (0.12, 0.12, 0.12)))
  bsdf = b.node('ShaderNodeBsdfPrincipled')
  b.link(color, bsdf.inputs['Base Color'])
  bsdf.inputs['Roughness'].default_value = 0.35
  bsdf.inputs['Subsurface Weight'].default_value = 0.2
  bsdf.inputs['Subsurface Scale'].default_value = 0.0005
  b.link(bsdf.outputs['BSDF'], gout.inputs['BSDF'])
  return group


def _group_material(name, group, values):
  mat = bpy.data.materials.new(name)
  if mat.node_tree is None:
    mat.use_nodes = True
  tree = mat.node_tree
  for node in list(tree.nodes):
    if node.type != 'OUTPUT_MATERIAL':
      tree.nodes.remove(node)
  output = next(n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL')
  node = tree.nodes.new('ShaderNodeGroup')
  node.node_tree = group
  node.name = node.label = 'GNM Shader'
  node.location = (-250, 0)
  for key, value in values.items():
    node.inputs[key].default_value = value
  tree.links.new(node.outputs['BSDF'], output.inputs['Surface'])
  return mat


def make_skin_material(object_size, tone=None):
  values = {'Object Size': tuple(object_size)}
  if tone is not None:
    values['Skin Tone'] = (*tone, 1.0)
  mat = _group_material('GNM Skin', skin_group(), values)
  mat.diffuse_color = (*(tone or SKIN_TONES[1][1]), 1.0)
  return mat


def make_iris_material(color=None):
  values = {} if color is None else {'Iris Color': (*color, 1.0)}
  mat = _group_material('GNM Iris', iris_group(), values)
  mat.diffuse_color = (*(color or (0.2, 0.11, 0.05)), 1.0)
  return mat


def shader_node(material):
  """The GNM group node of a procedural material, or None."""
  if material is None or material.node_tree is None:
    return None
  return material.node_tree.nodes.get('GNM Shader')
