"""Blender side of tests/test_interop.py: poses a head, exports parameters
and the evaluated vertices."""

import sys, addon_utils, bpy, numpy as np
addon_utils.enable("bl_ext.user_default.genome", default_set=True)
rig = sys.modules['bl_ext.user_default.genome.rig']
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
bpy.ops.genome.add_head(start='GENERATED', seed=5)
head = bpy.context.active_object
kb = head.data.shape_keys.key_blocks
kb['exp_happy'].value = 0.7; kb['exp_wink_left'].value = 0.5; kb['exp_pupil_dilation'].value = 1.2
rb = head.genome.rig.pose.bones
rb['head'].rotation_mode = 'XYZ'; rb['head'].rotation_euler = (0.2, 0.3, -0.1)
rb['neck'].rotation_quaternion = (0.98, 0.1, 0.05, 0.0)
head.genome.rig.location = (0.4, 0.2, -0.3)  # object transform is outside GNM
bpy.ops.genome.export_params(filepath=sys.argv[-2])
dg = bpy.context.evaluated_depsgraph_get(); ev = head.evaluated_get(dg); m = ev.to_mesh()
co = np.empty(len(m.vertices)*3); m.vertices.foreach_get('co', co)
np.save(sys.argv[-1], co.reshape(-1,3))  # head-local == rig space
