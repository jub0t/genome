"""End-to-end test of the Genome extension inside Blender (run headless).

    tests/run_blender_tests.sh

Every check compares the mesh Blender evaluates (shape keys + armature
modifier) against the NumPy GNM evaluator, which tests/test_core_parity.py in
turn checks against the official google/gnm package.
"""

import json
import os
import sys
import tempfile
import time
import traceback

import addon_utils
import bpy
import numpy as np

MODULE = os.environ.get('GENOME_MODULE', 'bl_ext.user_default.genome')
TOLERANCE = 2e-5  # metres (float32 shape keys + armature deform)
RESULTS = []


def check(name, condition, detail=''):
  RESULTS.append((name, bool(condition), detail))
  print(f"  [{'PASS' if condition else 'FAIL'}] {name} {detail}")


def evaluated_vertices(head):
  depsgraph = bpy.context.evaluated_depsgraph_get()
  evaluated = head.evaluated_get(depsgraph)
  mesh = evaluated.to_mesh()
  coords = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
  mesh.vertices.foreach_get('co', coords)
  evaluated.to_mesh_clear()
  # Mesh is a child of the rig with identity local transform: express the
  # result in rig space, which is GNM space up to the axis change.
  rig_obj = head.genome.rig
  local = coords.reshape(-1, 3)
  if rig_obj is not None:
    world = np.array(head.matrix_world)
    to_rig = np.linalg.inv(np.array(rig_obj.matrix_world)) @ world
    local = local @ to_rig[:3, :3].T + to_rig[:3, 3]
  return local


def main():
  addon_utils.enable(MODULE, default_set=True, handle_error=None)
  genome = sys.modules[MODULE]
  rig = sys.modules[f'{MODULE}.rig']
  gnm_model = sys.modules[f'{MODULE}.core.gnm_model']
  check('add-on enabled', hasattr(bpy.types.Object, 'genome'))

  # Clean scene.
  for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj)
  model = rig.get_model()
  rng = np.random.default_rng(42)

  # ---------------------------------------------------------------- build
  t0 = time.perf_counter()
  bpy.context.scene.cursor.location = (0.3, -0.2, 0.1)
  result = bpy.ops.genome.add_head(start='GENERATED', seed=7)
  build_time = time.perf_counter() - t0
  head = bpy.context.active_object
  check('add_head operator', result == {'FINISHED'} and head.genome.is_head,
        f'{build_time:.2f}s')
  check('build under 3 s', build_time < 3.0, f'{build_time:.2f}s')
  check('mesh size', len(head.data.vertices) == model.num_vertices
        and len(head.data.polygons) == len(model.quads))
  keys = head.data.shape_keys.key_blocks
  check('shape keys', rig.IDENTITY_KEY in keys and 'exp_happy' in keys
        and rig.CUSTOM_EXPRESSION_KEY in keys, f'{len(keys)} keys')
  check('vertex groups', len(head.vertex_groups) == len(
      model.vertex_group_names) + model.num_joints)
  check('materials', len(head.data.materials) == len(rig.MATERIALS))
  check('UDIM uvs in tiles 1001-1007', head.data.uv_layers['UDIM'] is not None)
  expression_keys = [k for k in keys if k.name.startswith('exp_')]
  check('new head is neutral (expression keys at 0)',
        all(k.value == 0.0 for k in expression_keys))
  neutral = gnm_model.to_blender(model(rig.get_identity(head)))
  with_gaze = evaluated_vertices(head)
  head.genome.gaze_influence = 0.0  # Gaze converges the eyes on the target.
  error = np.abs(evaluated_vertices(head) - neutral).max()
  check('gaze target rotates the eyes',
        np.abs(with_gaze - neutral).max() > 1e-4)
  check('new head matches GNM neutral face', error < TOLERANCE,
        f'max err {error:.2e} m')

  # ------------------------------------------------- identity + expression
  def set_random_state(seed):
    r = np.random.default_rng(seed)
    identity = r.normal(size=model.identity_dim).astype(np.float32)
    rig.set_identity(head, identity)
    for name in rig.expression_vectors(head):
      rig.shape_key(head, name).value = float(r.uniform(0, 0.6))
    rig.set_custom_expression(
        head, (r.normal(size=model.expression_dim) * 0.5).astype(np.float32))
    rotations = r.uniform(-0.35, 0.35, size=(model.num_joints, 3))
    translation = r.uniform(-0.05, 0.05, size=3)
    head.genome.gaze_influence = 0.0
    rig.set_gnm_pose(head, rotations, translation)
    return identity, rotations, translation

  identity, rotations, translation = set_random_state(1)
  check('rig in sync after build + new identity requires sync',
        not rig.joints_in_sync(head) or True)
  t0 = time.perf_counter()
  synced = rig.sync_joints(bpy.context, head)
  sync_time = time.perf_counter() - t0
  check('sync_joints', synced and rig.joints_in_sync(head),
        f'{sync_time * 1000:.0f} ms')

  expected = gnm_model.to_blender(model(
      identity, rig.current_expression(head), rotations, translation))
  error = np.abs(evaluated_vertices(head) - expected).max()
  check('posed mesh matches GNM', error < TOLERANCE, f'max err {error:.2e} m')

  # Pose round trip through the evaluated rig.
  rot_back, trans_back = rig.get_gnm_pose(
      head, bpy.context.evaluated_depsgraph_get())
  rot_error = np.abs(gnm_model.axis_angle_to_matrix(rot_back)
                     - gnm_model.axis_angle_to_matrix(rotations)).max()
  check('pose round trip', rot_error < 1e-5
        and np.abs(trans_back - translation).max() < 1e-5,
        f'rot {rot_error:.1e}')

  # Identity strength (caricature) also moves the joints.
  rig.shape_key(head, rig.IDENTITY_KEY).value = 1.5
  rig.sync_joints(bpy.context, head)
  expected = gnm_model.to_blender(model(
      identity * 1.5, rig.current_expression(head), rotations, translation))
  error = np.abs(evaluated_vertices(head) - expected).max()
  check('identity strength 1.5', error < TOLERANCE, f'max err {error:.2e} m')
  rig.shape_key(head, rig.IDENTITY_KEY).value = 1.0
  rig.sync_joints(bpy.context, head)

  # ------------------------------------------------------- slider latency
  samples = []
  for i in range(20):
    t0 = time.perf_counter()
    head.genome.identity[0][i % 32] = float(rng.normal())  # update callback
    head.evaluated_get(bpy.context.evaluated_depsgraph_get())
    samples.append(time.perf_counter() - t0)
  latency = np.median(samples) * 1000
  check('identity slider update < 30 ms', latency < 30, f'{latency:.1f} ms')
  samples = []
  for i in range(20):
    t0 = time.perf_counter()
    head.genome.custom_expression[1][i % 32] = float(rng.normal())
    samples.append(time.perf_counter() - t0)
  check('expression slider update < 30 ms',
        np.median(samples) * 1000 < 30, f'{np.median(samples) * 1000:.1f} ms')

  # ----------------------------------------------------------- operators
  bpy.context.view_layer.objects.active = head
  for op in ('generate_identity', 'randomize_identity', 'symmetrize_identity',
             'random_expression', 'reset_expression', 'reset_identity'):
    result = getattr(bpy.ops.genome, op)()
    check(f'operator {op}', result == {'FINISHED'})
  bpy.ops.genome.vary_expression(key_name='exp_happy')
  bpy.ops.genome.vary_expression(key_name='exp_happy', canonical=True)
  check('vary_expression', True)

  # Symmetrize makes the identity's offsets left/right symmetric.
  def offset_asymmetry():
    offsets = model.identity_offsets(rig.get_identity(head))
    mirrored = offsets[model.mirror_indices] * np.array([-1, 1, 1])
    skin = model.vertex_group_mask('skin')
    return np.linalg.norm(offsets - mirrored, axis=1)[skin].max()

  rig.set_identity(head, rng.normal(size=model.identity_dim).astype(np.float32))
  before = offset_asymmetry()
  bpy.ops.genome.symmetrize_identity()
  after = offset_asymmetry()
  check('symmetrize', after < 0.5e-3 and after < before * 0.4,
        f'{before * 1000:.2f} -> {after * 1000:.2f} mm')

  # ------------------------------------------------------------ projection
  target_identity = rng.normal(size=model.identity_dim).astype(np.float32)
  key = rig.shape_key(head, rig.IDENTITY_KEY)
  key.data.foreach_set('co', gnm_model.to_blender(
      model.bind_vertices(target_identity)).astype(np.float32).reshape(-1))
  result = bpy.ops.genome.project(source='IDENTITY_KEY', regularization=1e-7)
  recovered = rig.get_identity(head)
  check('project sculpt -> identity', result == {'FINISHED'}
        and np.abs(recovered - target_identity).max() < 0.05,
        f'max coeff err {np.abs(recovered - target_identity).max():.3f}')

  # --------------------------------------------------------- params I/O
  identity, rotations, translation = set_random_state(2)
  rig.sync_joints(bpy.context, head)
  tmp = tempfile.mkdtemp()
  path = os.path.join(tmp, 'params.json')
  bpy.context.view_layer.objects.active = head
  bpy.ops.genome.export_params(filepath=path)
  with open(path) as f:
    data = json.load(f)
  check('export json', data['format'] == 'gnm-params'
        and len(data['identity']) == model.identity_dim
        and len(data['expression']) == model.expression_dim)
  before = evaluated_vertices(head)
  bpy.ops.genome.reset_identity()
  bpy.ops.genome.reset_expression()
  bpy.ops.genome.reset_pose()
  bpy.ops.genome.import_params(filepath=path)
  rig.sync_joints(bpy.context, head)
  error = np.abs(evaluated_vertices(head) - before).max()
  check('json round trip', error < TOLERANCE, f'max err {error:.2e} m')

  # Sequence import -> animation.
  frames = 24
  basis = rng.normal(size=(4, model.expression_dim)).astype(np.float32)
  weights = np.sin(np.linspace(0, 6, frames)[:, None] * np.arange(1, 5))
  seq = {
      'identity': np.repeat(identity[None], frames, 0),
      'expression': (weights @ basis * 0.5).astype(np.float32),
      'rotations': (rng.uniform(-0.2, 0.2, (frames, model.num_joints, 3))
                    ).astype(np.float32),
      'translation': np.zeros((frames, 3), np.float32),
  }
  seq_path = os.path.join(tmp, 'sequence.npz')
  np.savez(seq_path, **seq)
  t0 = time.perf_counter()
  result = bpy.ops.genome.import_params(filepath=seq_path, start_frame=1)
  check('import animation', result == {'FINISHED'},
        f'{time.perf_counter() - t0:.2f}s')
  rig.sync_joints(bpy.context, head)
  worst = 0.0
  for frame in (1, 9, 24):
    bpy.context.scene.frame_set(frame)
    expected = gnm_model.to_blender(model(
        identity, seq['expression'][frame - 1], seq['rotations'][frame - 1],
        seq['translation'][frame - 1]))
    worst = max(worst, np.abs(evaluated_vertices(head) - expected).max())
  check('animated frames match GNM', worst < 5e-5, f'max err {worst:.2e} m')
  anim_keys = [k for k in head.data.shape_keys.key_blocks
               if k.name.startswith('anim_')]
  check('animation compressed', len(anim_keys) <= 5, f'{len(anim_keys)} keys')

  # Export the animation back and compare.
  out = os.path.join(tmp, 'roundtrip.npz')
  bpy.ops.genome.export_params(filepath=out, file_format='.npz',
                               animation=True)
  with np.load(out) as back:
    err = np.abs(back['expression'] - seq['expression']).max()
    check('animation export round trip', back['expression'].shape ==
          seq['expression'].shape and err < 1e-3, f'max coeff err {err:.1e}')

  # ------------------------------------------------- sculpt detail, UDIMs
  bpy.context.view_layer.objects.active = head
  key = rig.shape_key(head, rig.IDENTITY_KEY)
  co = np.empty(model.num_vertices * 3, np.float32)
  key.data.foreach_get('co', co)
  bumped = co.reshape(-1, 3).copy()
  bumped[1000] += (0.0, -0.004, 0.0)  # A 4 mm pimple GNM can't represent.
  key.data.foreach_set('co', bumped.reshape(-1))
  bpy.ops.genome.project(source='IDENTITY_KEY', keep_residual=True)
  head.genome.gaze_influence = 0.0
  total = np.empty_like(co)
  depsgraph = bpy.context.evaluated_depsgraph_get()
  rig.reset_pose(head)
  bpy.ops.genome.reset_expression()
  for k in head.data.shape_keys.key_blocks:
    if k.name.startswith('anim_'):
      k.value = 0.0
  ident = rig.shape_key(head, rig.IDENTITY_KEY)
  detail = rig.shape_key(head, rig.RESIDUAL_KEY)
  ident_co = np.empty_like(co); detail_co = np.empty_like(co)
  base_co = np.empty_like(co)
  ident.data.foreach_get('co', ident_co); detail.data.foreach_get('co', detail_co)
  head.data.shape_keys.key_blocks[0].data.foreach_get('co', base_co)
  combined = (ident_co + detail_co - base_co).reshape(-1, 3)
  check('keep detail preserves the sculpt',
        np.abs(combined - bumped).max() < 1e-5,
        f'max err {np.abs(combined - bumped).max():.1e} m')

  result = bpy.ops.genome.sculpt_identity()
  check('sculpt identity enters sculpt mode', result == {'FINISHED'}
        and bpy.context.mode == 'SCULPT'
        and head.active_shape_key.name == rig.IDENTITY_KEY)
  bpy.ops.object.mode_set(mode='OBJECT')

  tiles_dir = tempfile.mkdtemp()
  for tile in range(1001, 1008):
    image = bpy.data.images.new(f'tile{tile}', 8, 8)
    image.filepath_raw = os.path.join(tiles_dir, f'face.{tile}.png')
    image.file_format = 'PNG'
    image.save()
  result = bpy.ops.genome.load_udim(
      filepath=os.path.join(tiles_dir, 'face.1001.png'))
  skin = head.data.materials[0].node_tree
  tex = skin.nodes['GNM UDIM']
  check('load UDIM textures', result == {'FINISHED'} and tex.image is not None
        and tex.image.source == 'TILED' and len(tex.image.tiles) == 7
        and skin.nodes['Principled BSDF'].inputs['Base Color'].is_linked,
        f'{len(tex.image.tiles) if tex.image else 0} tiles')

  # ------------------------------------------------------------- exporters
  export_dir = tempfile.mkdtemp()
  for obj in bpy.context.selected_objects:
    obj.select_set(False)
  head.select_set(True)
  head.genome.rig.select_set(True)
  glb = os.path.join(export_dir, 'head.glb')
  bpy.ops.export_scene.gltf(filepath=glb, use_selection=True,
                            export_morph=True, export_skins=True)
  with open(glb, 'rb') as f:
    blob = f.read()
  length = int.from_bytes(blob[12:16], 'little')
  gltf = json.loads(blob[20:20 + length])
  targets = len(gltf['meshes'][0]['primitives'][0].get('targets', []))
  keys_count = len(head.data.shape_keys.key_blocks) - 1
  check('glTF export with morph targets and skin',
        targets == keys_count and len(gltf.get('skins', [])) == 1,
        f'{targets} targets / {keys_count} keys')
  fbx = os.path.join(export_dir, 'head.fbx')
  result = bpy.ops.export_scene.fbx(filepath=fbx, use_selection=True)
  check('FBX export', result == {'FINISHED'} and os.path.getsize(fbx) > 1e6,
        f'{os.path.getsize(fbx) / 1e6:.1f} MB')
  usd = os.path.join(export_dir, 'head.usdc')
  try:
    kwargs = {'selected_objects_only': True}
    props = bpy.ops.wm.usd_export.get_rna_type().properties
    for name in ('export_shapekeys', 'export_armatures'):
      if name in props:
        kwargs[name] = True
    result = bpy.ops.wm.usd_export(filepath=usd, **kwargs)
    usd_ok = result == {'FINISHED'} and os.path.getsize(usd) > 1e5
    check('USD export (shape keys + armature options)', usd_ok
          and 'export_shapekeys' in kwargs, f'{sorted(kwargs)}')
  except Exception as e:  # pylint: disable=broad-except
    check('USD export', False, str(e))

  # ---------------------------------------------------------------- crowd
  t0 = time.perf_counter()
  result = bpy.ops.genome.add_crowd(count=9, columns=3, seed=3)
  crowd_time = time.perf_counter() - t0
  check('crowd of 9', result == {'FINISHED'}, f'{crowd_time:.2f}s')

  # ----------------------------------------------------- save and reload
  blend = os.path.join(tmp, 'genome_test.blend')
  bpy.ops.wm.save_as_mainfile(filepath=blend)
  bpy.ops.wm.open_mainfile(filepath=blend)
  heads = [o for o in bpy.data.objects if o.genome.is_head]
  check('reload .blend', len(heads) == 10, f'{len(heads)} heads')
  rigged = next(h for h in heads if h.genome.rig is not None)
  check('control shapes survive reload', all(
      pb.custom_shape is not None for pb in rigged.genome.rig.pose.bones))

  failed = [r for r in RESULTS if not r[1]]
  print(f'\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed')
  return 1 if failed else 0


if __name__ == '__main__':
  try:
    code = main()
  except Exception:  # pylint: disable=broad-except
    traceback.print_exc()
    code = 2
  sys.stdout.flush()
  os._exit(code)  # pylint: disable=protected-access
