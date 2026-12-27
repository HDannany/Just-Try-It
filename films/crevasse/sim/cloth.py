#!/usr/bin/env python3
"""Simulate a jacket sleeve and a trouser leg being pushed together along a limb, and save their folds.

  python sim/cloth.py        writes sim/cloth.npz

Tube space: z from 0 (wrist or ankle) to 1 (elbow or knee), x and y in meters.
"""
from pathlib import Path
import numpy as np
import bpy

HERE = Path(__file__).resolve().parent


def tube(length, r0, r1, around, rows):
    a = np.arange(around) / around * 2 * np.pi
    t = np.linspace(0, 1, rows)
    r = (r0 + (r1 - r0) * t)[:, None]
    v = np.stack([r * np.cos(a), r * np.sin(a), np.repeat(t[:, None] * length, around, 1)], -1).reshape(-1, 3)
    i = np.arange(around * rows).reshape(rows, around)
    j = np.roll(i, -1, 1)
    f = np.stack([i[:-1], j[:-1], j[1:], i[1:]], -1).reshape(-1, 4)
    return v, f


def add(name, v, f):
    m = bpy.data.meshes.new(name); m.from_pydata(v.tolist(), [], f.tolist()); m.shade_smooth()
    o = bpy.data.objects.new(name, m); bpy.context.scene.collection.objects.link(o)
    return o


def run(length, squeeze, limb, cloth, around, rows, frames=60, seed=1):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.frame_end = frames
    s.gravity = (-6.0, -5.0, 0)
    v, f = tube(length * 1.4, *limb, 32, 30); v[:, 2] -= .2 * length
    arm = add("limb", v, f); arm.modifiers.new("c", "COLLISION"); arm.collision.thickness_outer = .003
    v, f = tube(length * squeeze, *cloth, around, rows)
    rng = np.random.default_rng(seed)
    z = v[:, 2] / v[:, 2].max()
    v[:, :2] *= (1 + .03 * np.sin(z * 31 + 2 * np.arctan2(v[:, 1], v[:, 0])) + rng.normal(0, .004, len(v)))[:, None]
    o = add("cloth", v, f)
    g = o.vertex_groups.new(name="pin"); g.add([int(i) for i in np.where((z < .02) | (z > .98))[0]], 1.0, "ADD")
    o.shape_key_add(name="basis"); k = o.shape_key_add(name="short")
    w = v.copy(); w[:, 2] = z * length
    k.data.foreach_set("co", w.astype(np.float32).ravel())
    k.value = 0; k.keyframe_insert("value", frame=1); k.value = 1; k.keyframe_insert("value", frame=int(frames * .7))
    c = o.modifiers.new("cloth", "CLOTH")
    q = c.settings
    q.vertex_group_mass = "pin"; q.mass = .25; q.quality = 6
    q.tension_stiffness = q.compression_stiffness = 25; q.shear_stiffness = 12; q.bending_stiffness = 14
    q.air_damping = 2
    c.collision_settings.use_self_collision = True
    c.collision_settings.self_distance_min = .002; c.collision_settings.distance_min = .002
    for n in range(1, frames + 1):
        s.frame_set(n)
    e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    out = np.empty(len(e.vertices) * 3, np.float32); e.vertices.foreach_get("co", out)
    out = out.reshape(-1, 3); out[:, 2] /= length
    rest = np.stack([np.tile(np.arange(around) / around, rows) * 2 * np.pi * cloth[0], z * length * squeeze], 1)
    return out, f, rest.astype(np.float32)


if __name__ == "__main__":
    # each limb runs on its own: python sim/cloth.py sleeve & python sim/cloth.py leg
    import sys
    data = {}
    todo = dict(sleeve=(.27, 1.24, (.036, .048), (.052, .072), 60, 60),
                        leg=(.86, 1.14, (.050, .080), (.074, .115), 64, 80))
    for name, a in ((k, v) for k, v in todo.items() if len(sys.argv) < 2 or k in sys.argv[1:]):
        v, f, r = run(*a)
        data |= {name + "_v": v, name + "_f": f.astype(np.int32), name + "_r": r}
        print(name, v.min(0), v.max(0), flush=True)
    np.savez_compressed(HERE / ("cloth.npz" if len(sys.argv) < 2 else f"_{sys.argv[1]}.npz"), **data)
