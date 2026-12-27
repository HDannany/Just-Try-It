"""The scene: builds the place, light and body, and asks motion.py where things are."""
import math, os, sys
from pathlib import Path
import numpy as np
import bpy
from mathutils import Matrix, Vector, Quaternion

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import place, motion, body

FPS, DURATION, SIZE = 60, motion.DURATION, (1920, 1080)
A = place.A
SUN_LEFT = 60.0                 # degrees the sun stands left of straight ahead; chosen for the picture, not from the calendar
SUN_UP = 11.0                  # height above the horizon
EXPOSURE = 0.05
SHUTTER = .5                    # part of a frame the shutter is open (180 degrees)
FRAME = 10                      # Blender's own frame number; every frame of the film is drawn as this one
SUN, SKY = 11.0, 0.50


def link(o):
    bpy.context.scene.collection.objects.link(o)
    return o


def grid_mesh(name, P, attrs=()):
    r, c = P.shape[:2]
    i = np.arange(r * c, dtype=np.int32).reshape(r, c)
    f = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    return mesh(name, P.reshape(-1, 3), f, attrs)


def mesh(name, v, f, attrs=()):
    m = bpy.data.meshes.new(name)
    f = np.asarray(f, np.int32)
    m.vertices.add(len(v)); m.vertices.foreach_set("co", np.asarray(v, np.float32).ravel())
    m.loops.add(f.size); m.loops.foreach_set("vertex_index", f.ravel())
    m.polygons.add(len(f)); m.polygons.foreach_set("loop_start", np.arange(0, f.size, f.shape[1], dtype=np.int32))
    m.update(calc_edges=True)
    for k, a in attrs:
        a = np.asarray(a, np.float32)
        if a.ndim == 2:
            m.attributes.new(k, "FLOAT_VECTOR", "POINT").data.foreach_set("vector", a.ravel())
        else:
            m.attributes.new(k, "FLOAT", "POINT").data.foreach_set("value", a)
    m.shade_smooth()
    return link(bpy.data.objects.new(name, m))


class Mat:
    """Small helper to write node materials as expressions."""

    def __init__(self, name):
        self.m = bpy.data.materials.new(name)
        self.m.use_nodes = True
        self.t = self.m.node_tree
        self.bsdf = next(n for n in self.t.nodes if n.type == "BSDF_PRINCIPLED")
        self.out = next(n for n in self.t.nodes if n.type == "OUTPUT_MATERIAL")

    def node(self, kind, **props):
        n = self.t.nodes.new(kind)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def put(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.t.links.new(v, sock)
        elif v is not None:
            if sock.type == "RGBA" and len(v) == 3:
                v = (*v, 1)
            sock.default_value = v

    def math(self, op, a, b=None, c=None, clamp=False):
        n = self.node("ShaderNodeMath", operation=op, use_clamp=clamp)
        for s, v in zip(n.inputs, (a, b, c)):
            self.put(s, v)
        return n.outputs[0]

    def step(self, v, a, b, lo=0.0, hi=1.0):
        n = self.node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        for s, x in zip(n.inputs, (v, a, b, lo, hi)):
            self.put(s, x)
        return n.outputs[0]

    def mix(self, f, a, b, blend="MIX"):
        n = self.node("ShaderNodeMix", data_type="RGBA", blend_type=blend)
        self.put(n.inputs[0], f); self.put(n.inputs[6], a); self.put(n.inputs[7], b)
        return n.outputs[2]

    def attr(self, name):
        return self.node("ShaderNodeAttribute", attribute_name=name).outputs["Fac"]

    def coord(self, scale, kind="Object"):
        n = self.node("ShaderNodeVectorMath", operation="MULTIPLY")
        self.put(n.inputs[0], self.node("ShaderNodeAttribute", attribute_name="rest").outputs["Vector"] if kind == "rest"
                 else self.node("ShaderNodeTexCoord").outputs[kind])
        n.inputs[1].default_value = scale if hasattr(scale, "__len__") else (scale,) * 3
        return n.outputs[0]

    def image(self, path, vec, color=False, box=0.3):
        n = self.node("ShaderNodeTexImage", projection="BOX" if box else "FLAT")
        n.projection_blend = box or 0
        n.image = bpy.data.images.load(str(path), check_existing=True)
        if not color:
            n.image.colorspace_settings.name = "Non-Color"
        self.put(n.inputs[0], vec)
        return n.outputs[0]

    def noise(self, vec, scale, detail=4, rough=.55):
        n = self.node("ShaderNodeTexNoise")
        self.put(n.inputs["Vector"], vec)
        n.inputs["Scale"].default_value, n.inputs["Detail"].default_value, n.inputs["Roughness"].default_value = scale, detail, rough
        return n.outputs[0]

    def bump(self, height, dist, strength=1.0, normal=None):
        n = self.node("ShaderNodeBump")
        n.inputs["Strength"].default_value, n.inputs["Distance"].default_value = strength, dist
        self.put(n.inputs["Height"], height); self.put(n.inputs["Normal"], normal)
        return n.outputs[0]

    def set(self, **k):
        for name, v in k.items():
            self.put(self.bsdf.inputs[name.replace("_", " ")], v)
        return self

    def stitched(self, dist, along, thread=.0004, off=.0030, dash=.0032):
        """A sewn seam at distance `dist` (m): returns height (0-1 around a middle) and where the thread shows."""
        groove = self.step(dist, 0, .0016, -1.0, 0.0)
        swell = self.step(self.math("ABSOLUTE", self.math("SUBTRACT", dist, off * .55)), 0, off * .6, .7, 0.0)
        line = self.step(self.math("ABSOLUTE", self.math("SUBTRACT", dist, off)), thread * .5, thread * 1.2, 1.0, 0.0)
        dashes = self.step(self.math("PINGPONG", along, dash / 2), dash * .10, dash * .18)
        th = self.math("MULTIPLY", line, dashes)
        return self.math("ADD", self.math("ADD", groove, swell), self.math("SUBTRACT", self.math("MULTIPLY", th, .8), self.math("MULTIPLY", line, .5))), th

    def haze(self, length, color):
        """Air between the camera and far things."""
        self.m.cycles.emission_sampling = "NONE"      # haze must not turn every snow triangle into a lamp
        d = self.node("ShaderNodeCameraData").outputs["View Distance"]
        f = self.math("SUBTRACT", 1.0, self.math("EXPONENT", self.math("DIVIDE", d, -length)))
        e = self.node("ShaderNodeEmission"); self.put(e.inputs[0], color)
        lp = self.node("ShaderNodeLightPath").outputs["Is Camera Ray"]
        s = self.node("ShaderNodeMixShader")
        self.put(s.inputs[0], self.math("MULTIPLY", f, lp)); self.put(s.inputs[1], self.bsdf.outputs[0]); self.put(s.inputs[2], e.outputs[0])
        self.put(self.out.inputs[0], s.outputs[0])
        return self


HAZE = (.50, .62, .80)


def glacier():
    m = Mat("glacier")
    depth, snow = m.attr("depth"), m.attr("snow")
    p2 = m.coord(1 / 2.0)
    n1 = m.noise(m.coord(1.0), 1.3, 5)
    up = m.node("ShaderNodeSeparateXYZ"); m.put(up.inputs[0], m.node("ShaderNodeNewGeometry").outputs["Normal"])
    ledge = m.step(m.math("ADD", up.outputs[2], m.math("MULTIPLY", n1, .35)), .78, .95)
    # snow hangs down into the ice in uneven tongues
    ragged = m.math("MULTIPLY", m.math("SUBTRACT", m.noise(m.coord((1, 1, .6)), 2.6, 5, .68), .5), 2.6)
    snow = m.step(m.math("ADD", snow, m.math("MULTIPLY", ragged, m.step(depth, .15, .5))), .22, .78)
    ice = m.math("MULTIPLY", m.math("SUBTRACT", 1.0, snow), m.math("SUBTRACT", 1.0, m.math("MULTIPLY", ledge, m.step(depth, 1.0, 3.2, .8, 0.0))), clamp=True)
    white = m.mix(.35, (.87, .885, .90), m.image(A / "snow_02" / "Diffuse.jpg", p2, True))
    band = m.noise(m.coord((.8, .8, 4.2)), .9, 6, .66)
    deep = m.step(m.math("ADD", depth, m.math("MULTIPLY", band, 1.0)), .9, 7.5)
    blue = m.mix(deep, (.60, .74, .80), (.035, .115, .17))
    blue = m.mix(m.step(band, .48, .80, 0, .34), blue, (.66, .83, .90))          # bubbly white ice
    blue = m.mix(m.step(band, .30, .46, .40, 0), blue, (.16, .30, .36))           # clear dark layers
    streak = m.noise(m.coord((.9, .9, 5.0)), 1.1, 5, .62)                     # layers, one for every winter
    blue = m.mix(m.step(streak, .52, .74, 0, .40), blue, (.70, .86, .92)); blue = m.mix(m.step(streak, .26, .44, .38, 0), blue, (.07, .20, .27))
    h = m.image(A / "snow_02" / "Displacement.jpg", p2)
    grain = m.noise(m.coord(1.0), 620, 3, .75)
    # broken faces: a scanned rock face at two sizes stands in for fractured ice, with soft noise in between
    rock = lambda k: m.image(A / "rock_face_03" / "Displacement.jpg", m.coord(k))
    b = m.bump(m.math("MULTIPLY", rock(1 / 3.1), ice), .10, .7)
    b = m.bump(m.math("MULTIPLY", rock(1 / 1.05), ice), .040, .7, b)
    # crumbly snow: lumps the size of a fist down to a pea where the snow is broken off, flat where wind has packed it
    broken = m.math("MULTIPLY", m.math("SUBTRACT", 1.0, ice), m.step(depth, .02, .20, .15, 1.0))
    b = m.bump(m.math("MULTIPLY", m.noise(m.coord(1.0), 16, 4, .72), broken), .085, .9, b)
    b = m.bump(m.math("MULTIPLY", h, m.math("SUBTRACT", 1.0, ice)), .040, .9, b)
    b = m.bump(m.math("MULTIPLY", grain, m.math("SUBTRACT", 1.0, ice)), .0016, 1.0, b)
    m.set(Base_Color=m.mix(ice, white, blue), Normal=b, Specular_IOR_Level=m.mix(ice, (.25,) * 3, (.5,) * 3),
          Roughness=m.mix(ice, (.62,) * 3, (.24,) * 3))
    # light that has travelled through the ice: strongest near the top, gone a few meters down
    glow = m.math("MULTIPLY", ice, m.math("ADD", m.step(depth, .3, 5.0, .018, 0.0), m.math("MULTIPLY", m.step(band, .45, .70), m.step(depth, .4, 4.0, .045, 0.0))))
    soak = m.math("MULTIPLY", m.math("SUBTRACT", 1.0, ice), m.math("MULTIPLY", m.step(depth, .01, .15), m.step(depth, .2, 1.6, .075, .03)))      # sunlight soaked through the snow edge
    soak = m.math("MULTIPLY", soak, m.math("MULTIPLY", m.step(m.noise(m.coord((1, 1, 1.8)), 9, 4, .70), .34, .66, .45, 1.45), m.step(m.noise(m.coord((.5, .5, 9)), 1.6, 3, .6), .36, .62, .75, 1.2)))
    m.set(Emission_Color=m.mix(ice, (.66, .80, .95), (.22, .58, .78)), Emission_Strength=m.math("ADD", glow, soak))
    return m.haze(9000, HAZE).m


def far_ground():
    m = Mat("far")
    rock = m.attr("rock")
    r = m.image(A / "rock_face_03" / "Diffuse.jpg", m.coord(1 / 70), True)
    hs = m.node("ShaderNodeHueSaturation"); hs.inputs["Saturation"].default_value, hs.inputs["Value"].default_value = .24, .72
    m.put(hs.inputs["Color"], r); r = hs.outputs[0]                             # the scan is warm sandstone; Baker is grey andesite
    s = m.mix(.2, (.86, .88, .90), m.image(A / "snow_field_aerial" / "Diffuse.jpg", m.coord(1 / 80), True))
    fine = m.noise(m.coord(1.0), .05, 8, .65)
    mask = m.step(m.math("ADD", rock, m.math("MULTIPLY", m.math("SUBTRACT", fine, .5), 1.1)), .34, .50)
    b = m.bump(m.image(A / "rock_face_03" / "Displacement.jpg", m.coord(1 / 70)), 6.0, .8)
    b = m.bump(m.noise(m.coord(1.0), .025, 9, .62), 14.0, .55, b)
    m.set(Base_Color=m.mix(mask, s, r), Roughness=.75, Normal=b, Specular_IOR_Level=.2)
    return m.haze(8800, HAZE).m


def metal():
    m = Mat("aluminium")
    v = m.coord(1.0)
    scratch = m.noise(m.coord((40, 3, 40)), 6, 6, .7)
    frost = m.step(m.math("ADD", m.noise(v, 60, 6, .7), m.math("MULTIPLY", m.noise(v, 7, 3), 1.7)), 1.36, 1.44)
    up = m.node("ShaderNodeSeparateXYZ"); m.put(up.inputs[0], m.node("ShaderNodeNewGeometry").outputs["Normal"])
    frost = m.math("MULTIPLY", frost, m.step(up.outputs[2], .55, .9))
    m.set(Base_Color=m.mix(frost, (.52, .53, .54), (.85, .87, .90)), Metallic=m.math("SUBTRACT", 1.0, frost),
          Roughness=m.mix(frost, m.mix(scratch, (.26,) * 3, (.55,) * 3), (.7,) * 3), Normal=m.bump(m.math("ADD", scratch, m.math("MULTIPLY", frost, 3.0)), .0012, .6))
    return m.m


def tube_box(a, b, w, h, bevel=.004):
    """A bar from a to b, w wide (x) and h high."""
    a, b = Vector(a), Vector(b)
    bpy.ops.mesh.primitive_cube_add(size=1)
    o = bpy.context.object
    L = (b - a).length
    o.data.transform(Matrix.Diagonal((w, L, h, 1)))
    o.matrix_world = Matrix.Translation((a + b) / 2) @ (b - a).to_track_quat("Y", "Z").to_matrix().to_4x4()
    if bevel:
        md = o.modifiers.new("b", "BEVEL"); md.width, md.segments = bevel, 2
    return o


def leather():
    """Worn tan leather with black stretch fabric where the glove has it."""
    m = Mat("glove")
    black = m.attr("black")
    p = m.coord(1 / .11, "rest")
    pore = m.node("ShaderNodeTexVoronoi"); m.put(pore.inputs["Vector"], m.coord(1.0, "rest")); pore.inputs["Scale"].default_value = 900
    grain = m.math("ADD", pore.outputs["Distance"], m.math("MULTIPLY", m.noise(m.coord(1.0, "rest"), 150, 5, .6), 2.0))
    c = m.image(A / "brown_leather" / "Diffuse.jpg", p, True)
    worn = m.noise(m.coord(1.0, "rest"), 38, 5, .65)
    tan = m.mix(m.step(worn, .38, .66), (.20, .105, .032), (.40, .215, .062))
    tan = m.mix(.35, tan, m.mix(1.0, tan, m.mix(0.0, c, c), "OVERLAY"))
    knit = m.noise(m.coord(1.0, "rest"), 900, 2)
    cloth = m.mix(m.step(worn, .45, .75), (.006, .0065, .008), (.020, .021, .025))
    rime = m.step(m.math("ADD", m.noise(m.coord(1.0, "rest"), 210, 3, .7), m.math("MULTIPLY", worn, .6)), 1.02, 1.10)
    # the edge where leather meets fabric is sewn: a groove and a row of light thread on the leather side
    rest = m.node("ShaderNodeSeparateXYZ"); m.put(rest.inputs[0], m.coord(1.0, "rest"))
    edge = m.math("SUBTRACT", 1.0, m.math("MULTIPLY", m.math("ABSOLUTE", m.math("SUBTRACT", black, .5)), 2.0), clamp=True)
    row = m.math("MULTIPLY", m.step(black, .04, .16), m.step(black, .20, .34, 1.0, 0.0))
    thread = m.math("MULTIPLY", row, m.step(m.math("PINGPONG", m.math("ADD", rest.outputs[2], m.math("MULTIPLY", rest.outputs[0], .6)), .0017), .0004, .0008))
    tan = m.mix(m.math("MULTIPLY", thread, .75), tan, (.55, .42, .22))
    fold = m.node("ShaderNodeTexNoise", noise_type="RIDGED_MULTIFRACTAL"); m.put(fold.inputs["Vector"], m.coord((60, 60, 130), "rest"))
    fold.inputs["Detail"].default_value = 3; fold.inputs["Distortion"].default_value = .6
    b = m.bump(m.math("SUBTRACT", m.math("MULTIPLY", thread, .6), edge), .0014, .9, m.bump(fold.outputs[0], .0016, .35))
    b = m.bump(m.mix(black, grain, knit), .0009, .8, b)
    m.set(Base_Color=m.mix(m.math("MULTIPLY", rime, .8), m.mix(black, tan, cloth), (.8, .83, .87)), Normal=b,
          Roughness=m.mix(black, m.mix(worn, (.42,) * 3, (.75,) * 3), (.85,) * 3), Specular_IOR_Level=.4)
    return m.m


def shell(name="shell", col=(.0030, .0036, .005), size=.045):
    """Tough woven jacket and trouser cloth."""
    m = Mat(name)
    weave = m.image(A / "Fabric086" / "Fabric086_4K-JPG_Displacement.jpg", m.coord(1 / size, "rest"), box=0)
    crease = m.node("ShaderNodeTexNoise", noise_type="RIDGED_MULTIFRACTAL"); m.put(crease.inputs["Vector"], m.coord((14, 26, 14), "rest"))
    crease.inputs["Detail"].default_value = 3; crease.inputs["Distortion"].default_value = .8
    dust = m.noise(m.coord(1.0, "rest"), 9, 6, .65)
    rime = m.step(m.math("ADD", m.noise(m.coord(1.0, "rest"), 160, 3, .7), m.math("MULTIPLY", dust, .9)), 1.17, 1.24)
    base = m.mix(m.step(dust, .4, .75), col, tuple(c * 1.9 + .003 for c in col))
    # panels sewn together: seams along the limb and across it, and a strap at the cuff
    uv = m.node("ShaderNodeSeparateXYZ"); m.put(uv.inputs[0], m.coord(1.0, "rest")); u, w = uv.outputs[0], uv.outputs[1]
    wave = m.math("ADD", w, m.math("MULTIPLY", m.math("SINE", m.math("MULTIPLY", u, 20)), .012))
    side = m.math("PINGPONG", m.math("ADD", u, .035), .0573)
    cross = m.math("ABSOLUTE", m.math("SUBTRACT", wave, .17))
    h1, t1 = m.stitched(side, w); h2, _ = m.stitched(cross, u)
    strap = m.math("MULTIPLY", m.step(w, .0145, .016), m.step(w, .042, .0435, 1.0, 0.0))
    patch = m.math("MULTIPLY", m.step(m.math("PINGPONG", m.math("ADD", u, .035), .1146), .0573, .0580), m.step(wave, .170, .1705))
    base = m.mix(m.math("MULTIPLY", patch, .15), base, tuple(c * 3.2 + .004 for c in col))
    base = m.mix(strap, base, (.014, .015, .018))
    base = m.mix(m.math("MULTIPLY", t1, .6), base, (.040, .040, .042))
    seams = m.bump(m.math("ADD", m.math("ADD", h1, h2), m.math("MULTIPLY", strap, 2.0)), .0013, .9, m.bump(crease.outputs[0], .0025, .30))
    m.set(Base_Color=m.mix(m.math("MULTIPLY", rime, .8), base, (.8, .83, .87)),
          Roughness=.72, Normal=m.bump(weave, .0003, .5, seams), Specular_IOR_Level=.14, Sheen_Weight=.02)
    return m.m


def rope_mat():
    """Pale braided climbing rope with dark flecks."""
    m = Mat("rope")
    s = m.node("ShaderNodeSeparateXYZ"); m.put(s.inputs[0], m.coord(1.0, "rest"))
    a, l = m.math("DIVIDE", s.outputs[0], .0055), s.outputs[1]
    w = lambda k: m.math("SINE", m.math("ADD", m.math("MULTIPLY", a, 8.0), m.math("MULTIPLY", l, k)))
    u, v = w(1150.0), w(-1150.0)
    braid = m.math("MAXIMUM", u, v)
    slow = m.math("SINE", m.math("ADD", m.math("MULTIPLY", a, 2.0), m.math("MULTIPLY", l, 290.0)))
    fleck = m.math("MULTIPLY", m.step(slow, .62, .8), m.step(u, -.2, .3))
    dirt = m.noise(m.coord(1.0, "rest"), 60, 4)
    m.set(Base_Color=m.mix(m.math("MULTIPLY", fleck, .85), m.mix(dirt, (.62, .57, .48), (.42, .38, .31)), (.03, .032, .04)), Roughness=.85,
          Normal=m.bump(braid, .0009, .9), Specular_IOR_Level=.25)
    return m.m


def plain(name, col, rough=.5, metal=0.0, bump=0.0, scale=60):
    m = Mat(name)
    n = m.noise(m.coord(1.0, "rest"), scale, 5, .65)
    m.set(Base_Color=m.mix(n, tuple(c * .6 for c in col), tuple(min(c * 1.35, .9) for c in col)), Metallic=metal, Roughness=m.mix(n, (rough * .7,) * 3, (min(rough * 1.3, 1),) * 3))
    if bump:
        m.set(Normal=m.bump(n, bump, .8))
    return m.m


def boot_mat():
    """Orange and black synthetic upper, rubber rand and sole."""
    m = Mat("boot")
    s = m.node("ShaderNodeSeparateXYZ"); m.put(s.inputs[0], m.coord(1.0, "rest"))
    y, z = s.outputs[1], s.outputs[2]
    n = m.noise(m.coord(1.0, "rest"), 30, 5, .6)
    weave = m.image(A / "Fabric086" / "Fabric086_4K-JPG_Displacement.jpg", m.coord(1 / .06, "rest"))
    line = m.math("ADD", z, m.math("MULTIPLY", y, -.12))
    rubber = m.step(line, .026, .029, 1, 0)
    toe = m.math("MULTIPLY", m.step(y, .243, .246), m.step(z, .066, .070, 1, 0))
    rubber = m.math("MAXIMUM", rubber, toe)
    panel = m.step(m.math("ADD", m.math("MULTIPLY", y, 1.0), m.math("MULTIPLY", z, .9)), .235, .238)
    panel = m.math("MULTIPLY", panel, m.step(z, .185, .190, 1, 0))
    seam = m.math("MULTIPLY", panel, m.math("SUBTRACT", 1.0, panel))
    up = m.mix(panel, (.013, .014, .017), (.55, .115, .012))
    col = m.mix(rubber, up, (.016, .016, .017))
    snow = m.step(m.math("ADD", m.noise(m.coord(1.0, "rest"), 90, 4, .7), m.math("MULTIPLY", n, .7)), 1.0, 1.08)
    h = m.math("ADD", m.mix(rubber, weave, n), m.math("ADD", m.math("MULTIPLY", rubber, 2.0), m.math("MULTIPLY", seam, -5.0)))
    m.set(Base_Color=m.mix(m.math("MULTIPLY", snow, .85), col, (.82, .85, .89)), Roughness=m.mix(rubber, (.62,) * 3, (.75,) * 3), Normal=m.bump(h, .0014, .7), Specular_IOR_Level=.35)
    return m.m


MATS = {}


def lens_mat():
    m = Mat("lens")
    m.set(Base_Color=(.010, .012, .018), Roughness=.06, Specular_IOR_Level=.9, Coat_Weight=1.0, Coat_Roughness=.03, Coat_Tint=(1.0, .62, .25))
    return m.m


def materials():
    MATS.clear()
    for c, rgb in JACKET.items():
        MATS[c] = shell(c, rgb, .045)
        MATS["helmet_" + c] = plain("helmet_" + c, dict(red=(.70, .70, .68), blue=(.60, .13, .02), mustard=(.03, .03, .035))[c], .32, 0, .0002, 30)
    MATS.update(lens=lens_mat(), scarf=plain("scarf", (.030, .040, .060), .9, 0, .0010, 700))
    MATS.update(glove=leather(), cloth=shell(), rope=rope_mat(), boot=boot_mat(),
                steel=plain("steel", (.42, .43, .45), .38, 1.0, .0006, 90), strap=plain("strap", (.012, .012, .013), .7, 0, .0004, 400),
                lace=plain("lace", (.55, .50, .40), .85, 0, .0004, 900), picket=plain("picket", (.5, .5, .52), .4, 1.0, .0005, 60))


made = []


def put(name, v, f, rest, mat, smooth_level=0, end=None, **attrs):
    """Draw a part. `end` holds its points when the shutter closes; Cycles blurs in between."""
    o = mesh(name, v, f, (("rest", rest), *attrs.items()))
    o.data.materials.append(MATS.get(mat) or bpy.data.materials[mat])
    if smooth_level:
        md = o.modifiers.new("s", "SUBSURF"); md.levels = md.render_levels = smooth_level
    if end is not None:
        o.shape_key_add(name="open"); k = o.shape_key_add(name="close")
        k.data.foreach_set("co", np.asarray(end, np.float32).ravel())
        for value, frame in ((0, FRAME - SHUTTER / 2), (1, FRAME + SHUTTER / 2)):
            k.value = value; k.keyframe_insert("value", frame=frame)
    made.append(o)
    return o


def put_moving(parts_open, parts_close):
    for (name, v, f, r, mat, lev, attrs), q in zip(parts_open, parts_close):
        put(name, v, f, r, mat, lev, q[1], **attrs)


def foot_frame(foot):
    heel, yaw, pitch = foot
    return Matrix.Translation(heel) @ Matrix.Rotation(math.radians(yaw), 4, "Z") @ Matrix.Rotation(math.radians(pitch), 4, "X")


ROPE_POINTS = 640
from functools import lru_cache
shape = lru_cache(None)(lambda name: getattr(body, name)())


def gripping(openness):
    """A closed glove, opened a little while it slides along the rope."""
    v, f, r, black = body.glove()
    if openness > 1e-4:
        v = v + openness * (body.glove("loose", 3, curl=(50, 74, 38), thumb=(20, 18, 24))[0] - v)
    return v, f, r, black


def me(p):
    """My own body, as far as the camera can see it: a list of parts."""
    from scipy.ndimage import gaussian_filter1d
    out = []
    add = lambda name, v, f, r, mat, lev=0, **attrs: out.append((name, v, f, r, mat, lev, attrs))
    for s, foot in p["feet"].items():
        M = np.array(foot_frame(foot)); w = lambda v: v @ M[:3, :3].T + M[:3, 3]
        for name, mat in (("boot", "boot"), ("laces", "lace"), ("crampon", "steel"), ("straps", "strap")):
            v, f, r = shape(name); add(name, w(v), f, r, mat)
        ankle, top = w(np.array([0, .078, .205])), w(np.array([0, .076, .27]))
        knee, hip = np.array(p["knees"][s]), np.array(p["hips"][s])
        fwd, thigh = M[:3, 1], hip - knee
        # shin and thigh are two tubes, so that the knee can fold
        v, f, r = body.limb_cloth("leg", body.bezier([ankle, top, top + (knee - top) * .6, knee], 16), fwd, .92, knee=2); add("shin", v, f, r, "cloth", 2)
        v, f, r = body.limb_cloth("leg", body.bezier([knee - thigh * .12, knee + thigh * .4, hip, hip + (0, -.30, -.02)], 16), (0, 0, 1), .95, knee=1); add("thigh", v, f, r, "cloth", 2)
    for s, (point, elbow, shoulder) in p["hands"].items():
        point, elbow, shoulder, stake, tail = (np.array(q, float) for q in (point, elbow, shoulder, motion.STAKES[s], motion.TAIL[s]))
        d = stake - point; d /= np.linalg.norm(d)
        hold = p["hold"][s]
        t = np.linspace(0, 1, 240)[:, None]
        front = point + hold * .055
        ahead = front + (stake - front) * t; ahead[:, 2] -= (p["sag"] * 4 * t * (1 - t))[:, 0]
        ahead[:, 0] += p["pluck"][s] * np.sin(np.pi * t[:, 0]); ahead[:, 2] += .6 * p["pluck"][s] * np.sin(2 * np.pi * t[:, 0])
        q = np.linspace(0, 1, 200)[1:, None]
        rear = point - hold * .125
        behind = rear + (tail - rear) * (.30 * q + .70 * q ** 2)
        behind[:, 2] = tail[2] + (rear[2] - tail[2]) * np.exp(-3.2 * q[:, 0] ** .92) + .10 * q[:, 0]
        # under my weight the rope behind me is pulled straight as well
        taut = min(p["load"], 1.0) * .92
        behind = behind * (1 - taut) + (rear + (tail - rear) * q) * taut
        behind[:, 0] -= (1 - taut) * s * .05 * np.sin(np.pi * np.minimum(q[:, 0] * 2.5, 1))
        line = np.concatenate([behind[::-1], point - hold * .125 * np.linspace(.9, 0, 20)[:, None], ahead])
        k = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
        line = np.stack([np.interp(np.linspace(0, k[-1], ROPE_POINTS), k, line[:, i]) for i in range(3)], 1)
        line = gaussian_filter1d(line, 2.5, axis=0, mode="nearest")
        v, f, r = body.pipe(line, .0056, 14)
        r[:, 1] = r[:, 1] - r[:, 1].max() + 9.0                 # the braid is fixed to the stake; hands slide over it
        add("rope", v, f, r, "rope")
        v, f, r, black = gripping(p["open"][s])
        v, f, wrist, axis = body.seat(v, f, s, point, hold, elbow)
        add("glove", v, f, r, "glove", 1, black=black)
        P = body.bezier([wrist - axis * .006, wrist + axis * .07, elbow, shoulder, shoulder + (-s * .05, -.30, .0)], 24)
        v, f, r = body.limb_cloth("sleeve", P, (0, 0, 1)); add("sleeve", v, f, r, "cloth", 2)
    return out


JACKET = dict(red=(.42, .022, .012), blue=(.016, .070, .23), mustard=(.50, .20, .018))


def teammate(p, waves=False):
    """Build one waiting teammate. Returns the function that places body points, for the waving arm."""
    c, (x, y), k = p["color"], p["at"], p["size"]
    gz = float(place.ground(np.array([x]), np.array([y]))[0]) - .060             # boots sink in
    R = np.array(Matrix.Rotation(math.radians(p["turn"]), 3, "Z"))
    w = lambda v: (np.asarray(v, float) * k) @ R.T + (x, y, gz)
    v, f, r = shape("torso"); put("jacket", w(v), f, r, c)
    v, f, r = shape("harness"); put("harness", w(v), f, r, "strap")
    for name, (v, f, r) in shape("head_parts").items():
        put(name, w(v), f, r, {"scarf": "scarf", "helmet": "helmet_" + c, "lens": "lens", "frame": "strap", "band": "strap"}[name], 1 if name == "scarf" else 0)
    for s in (-1, 1):
        ankle, knee, hip = np.array([s * .13, .015, .16]), np.array([s * .125, -.045, .50]), np.array([s * .095, -.01, .92])
        v, f, r = body.limb_cloth("leg", body.bezier([ankle, ankle + (knee - ankle) * .5, knee, knee + (hip - knee) * .5, hip], 14), (0, -1, 0)); put("trousers", w(v), f, r, "cloth", 1)
        F = np.array(Matrix.Translation((s * .13, .10, .03)) @ Matrix.Rotation(math.pi + s * .16, 4, "Z"))
        for name, mat in (("boot", "boot"), ("crampon", "steel"), ("straps", "strap"), ("laces", "lace")):
            v, f, r = shape(name); put(name, w(v @ F[:3, :3].T + F[:3, 3]), f, r, mat)
        if not (waves and s < 0):
            for q in arm(w, s, c, np.array([s * .25, -.17, .87]), np.array([s * .285, .05, 1.11]), np.array([.05, -.9, .35])):
                put(*q[:6], **q[6])
    return w


def arm(w, s, color, hand, elbow, axis):
    """Glove and sleeve of a teammate. Local x > 0 is this person's left side, because they face me."""
    shoulder = np.array([s * .175, .005, 1.405])
    v, f, r, black = body.glove("relaxed", 2, curl=(28, 40, 25), thumb=(12, 14, 16))
    v, f, wrist, ax = body.seat(v, f, -s, hand, axis, elbow)
    v2, f2, r2 = body.limb_cloth("sleeve", body.bezier([wrist - ax * .006, wrist + ax * .07, elbow, elbow + (shoulder - elbow) * .5, shoulder + (-s * .06, 0, 0)], 16), (0, -1, 0), 1.12, 1)
    return [("glove", w(v), f, r, "glove", 1, dict(black=black)), ("sleeve", w(v2), f2, r2, color, 1, {})]


def waving(t):
    """The raised right arm of the teammate who greets me."""
    d = motion.wave(t)
    return arm(waver, -1, motion.TEAM[motion.WAVER]["color"], np.array([-.43 - d, -.12, 1.72 - .8 * d * d]), np.array([-.43 - .15 * d, -.06, 1.44]), np.array([1, 0., .15 + 2.2 * d]))


@lru_cache(None)
def lumps(n):
    """Irregular lumps of snow, radius 1."""
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=1)
    o = bpy.context.object
    v = np.array([q.co[:] for q in o.data.vertices]); f = np.array([list(q.vertices) for q in o.data.polygons]); bpy.data.objects.remove(o)
    rng = np.random.default_rng(4)
    V = np.stack([v * (1 + .60 * place.fbm(v[:, 0] * 1.3 + 9 * i, v[:, 1] * 1.3, v[:, 2] * 1.3, octaves=2)[:, None]) * rng.uniform(.6, 1.2, 3) for i in range(n)])
    return V, np.concatenate([f + i * len(v) for i in range(n)])


def crumbs(t):
    """Broken snow falling past the slipping boot."""
    p, r, a = motion.crumbs(t)
    V, F = lumps(len(p))
    c, s = np.cos(a), np.sin(a)
    x, y, z = V[..., 0], V[..., 1], V[..., 2]
    y, z = y * c[:, :1] - z * s[:, :1], y * s[:, :1] + z * c[:, :1]
    x, z = x * c[:, 1:2] + z * s[:, 1:2], -x * s[:, 1:2] + z * c[:, 1:2]
    V = np.stack([x, y, z], -1) * r[:, None, None] + p[:, None]
    n = V.shape[0] * V.shape[1]
    return [("crumbs", V.reshape(-1, 3), F, V.reshape(-1, 3), "glacier", 0, dict(depth=np.zeros(n), snow=np.ones(n)))]


def pickets():
    for s, (x, y, z) in motion.STAKES.items():
        v, f, r = body.plate((x + s * .06, y + .12, -.3), (x, y - .01, z + .10), .045, .006, (0, 1, 0)); put("picket", v, f, r, "picket")
        a = np.linspace(0, 2 * np.pi * 3, 60)
        v, f, r = body.pipe(np.stack([x + .030 * np.cos(a), y + .020 * np.sin(a), z - .012 + .004 * a], 1), .0056, 10); put("knot", v, f, r, "rope")


def ladder():
    """Two aluminium lengths, clamped where they overlap at rungs 8 and 9."""
    parts, al = [], metal()
    root = link(bpy.data.objects.new("ladder", None))
    z, join = place.LADDER_Z, place.RUNG_1 + 7.5 * place.RUNG
    for k, (y0, y1, half, dz) in enumerate(((.42, join + .42, .235, 0), (join - .42, 6.95, .200, .012))):
        for s in (-1, 1):
            parts.append(tube_box((s * half, y0, z + dz), (s * half, y1, z + dz), .030, .070))
        n0 = math.ceil((y0 + .08 - place.RUNG_1) / place.RUNG)
        for n in range(n0, 40):
            y = place.RUNG_1 + n * place.RUNG
            if y > y1 - .06 or (k == 1 and y < join + .42):
                if y > y1 - .06:
                    break
                continue
            parts.append(tube_box((-half, y, z + dz + .008), (half, y, z + dz + .008), .030, .024))
    for y in (join - .22, join + .22):
        for s in (-1, 1):
            parts.append(tube_box((s * .2175, y - .022, z + .006), (s * .2175, y + .022, z + .006), .074, .092))
    for o in parts:
        o.data.materials.append(al)
        o.parent = root
    return root


def sun_direction():
    a = math.radians(SUN_LEFT)
    return Vector((-math.sin(a), math.cos(a), math.tan(math.radians(SUN_UP)))).normalized()


def light():
    """One low warm sun. The scanned sky lights the shadows; its own sun is removed because it stands too high."""
    s = bpy.context.scene
    w = bpy.data.worlds.new("sky"); s.world = w; w.use_nodes = True
    t = w.node_tree
    bg = next(n for n in t.nodes if n.type == "BACKGROUND")
    im = bpy.data.images.load(str(A / "sky" / "sky.exr"))
    im.scale(2048, 1024)
    px = np.empty(2048 * 1024 * 4, np.float32); im.pixels.foreach_get(px)
    px = px.reshape(1024, 2048, 4)
    col = int(px[..., :3].mean(2).max(0).argmax())
    row = int(px[..., :3].mean(2).max(1).argmax())
    drop = row - int((90 + SUN_UP) / 180 * 1024)
    px[512 - 60:] = np.concatenate([px[512 - 60 + drop:], np.repeat(px[-1:], drop, 0)])
    k = np.minimum(1, 3.0 / np.maximum(px[..., :3].max(2), 1e-6))
    px[..., :3] *= k[..., None]
    yy, xx = np.mgrid[:1024, :2048]
    disc = np.hypot((xx - col) * .97, yy - (90 + SUN_UP) / 180 * 1024) * 180 / 1024
    px[..., :3] += (np.array([900, 760, 560]) * np.clip(.45 - disc, 0, 1)[..., None] ** 2).astype(np.float32)
    im.pixels.foreach_set(px.ravel()); im.pack()
    env = t.nodes.new("ShaderNodeTexEnvironment"); env.image = im
    mp = t.nodes.new("ShaderNodeMapping"); co = t.nodes.new("ShaderNodeTexCoord")
    now = -math.radians((col + .5) / 2048 * 360 - 180)            # where Blender shows that column, from +x
    want = math.radians(90 + SUN_LEFT)
    mp.inputs["Rotation"].default_value[2] = now - want
    t.links.new(co.outputs["Generated"], mp.inputs[0]); t.links.new(mp.outputs[0], env.inputs[0]); t.links.new(env.outputs[0], bg.inputs[0])
    bg.inputs[1].default_value = SKY
    w.cycles.sampling_method = "MANUAL"; w.cycles.sample_map_resolution = 1024
    l = link(bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN")))
    l.data.energy, l.data.angle, l.data.color = SUN, math.radians(.6), (1.0, .80, .58)
    l.rotation_euler = sun_direction().to_track_quat("Z", "Y").to_euler()


def setup(quality):
    global cam
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    c = s.cycles
    c.use_denoising, c.denoiser = True, "OPENIMAGEDENOISE"
    c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    c.use_adaptive_sampling = False             # the same number of samples in every frame and place
    c.denoising_prefilter = "FAST"
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces = 4, 3, 2
    c.sample_clamp_indirect = 8
    c.use_light_tree = False                    # one sun and the sky: a tree only costs time
    c.samples = int(os.environ.get("SAMPLES", 6 if quality == "preview" else 8))
    s.render.resolution_x, s.render.resolution_y = SIZE
    s.render.resolution_percentage = int(os.environ.get("PERCENT", 25 if quality == "preview" else 100))
    s.render.use_persistent_data = True
    c.debug_bvh_type = "DYNAMIC_BVH"            # keep the still parts of the scene between frames
    s.view_settings.view_transform = "Filmic"
    s.view_settings.look = "High Contrast"
    s.view_settings.exposure = EXPOSURE
    s.render.image_settings.file_format = "PNG"
    light()
    P, depth, snow = place.sheet(.022 if quality == "preview" else .011)
    g = grid_mesh("glacier", P, (("depth", depth.ravel()), ("snow", snow.ravel()))); g.data.materials.append(glacier())
    M, rock = place.mountains()
    f = grid_mesh("mountains", M, (("rock", rock.ravel()),)); f.data.materials.append(far_ground())
    ice = glacier()
    for i, (v, q) in enumerate(place.seracs()):
        o = mesh(f"serac{i}", v, q, (("depth", np.full(len(v), 1.2)), ("snow", np.zeros(len(v))))); o.data.materials.append(ice)
    global steps, waver
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    s.render.use_motion_blur, s.render.motion_blur_shutter = True, SHUTTER
    s.frame_set(FRAME)
    steps = ladder()
    materials()
    pickets()
    for i, q in enumerate(motion.TEAM):
        w = teammate(q, i == motion.WAVER)
        if i == motion.WAVER:
            waver = w
    made.clear()
    cam = link(bpy.data.objects.new("head", bpy.data.cameras.new("head")))
    cam.data.sensor_width, cam.data.lens = 36, motion.LENS
    cam.data.clip_start, cam.data.clip_end = .02, 30000
    s.camera = cam


def aim(eye, yaw, pitch, roll):
    """Yaw left, pitch up and roll in degrees; 0, 0, 0 looks along +y."""
    y, p, r = map(math.radians, (yaw, pitch, roll))
    return Matrix.Translation(eye) @ Matrix.Rotation(y, 4, "Z") @ Matrix.Rotation(math.pi / 2 + p, 4, "X") @ Matrix.Rotation(r, 4, "Z")


def pin(o, M, frame):
    """Give an object a place at one moment."""
    o.rotation_mode = "QUATERNION"
    q = M.to_quaternion()
    if o.rotation_quaternion.dot(q) < 0:
        q.negate()
    o.location, o.rotation_quaternion = M.to_translation(), q
    o.keyframe_insert("location", frame=frame); o.keyframe_insert("rotation_quaternion", frame=frame)


def ladder_place(t):
    sag, twist = motion.ladder(t)
    return Matrix.Translation((0, 0, motion.AXIS_Z + sag)) @ Matrix.Rotation(math.radians(twist), 4, "Y") @ Matrix.Translation((0, 0, -motion.AXIS_Z))


def render(t, path):
    s = bpy.context.scene
    for o in made:
        m = o.data
        for d in (m.shape_keys, ):
            if d and d.animation_data and d.animation_data.action:
                bpy.data.actions.remove(d.animation_data.action)
        bpy.data.objects.remove(o); bpy.data.meshes.remove(m)
    made.clear()
    h = SHUTTER / 2 / FPS
    a, b = ([*me(motion.pose(q)), *waving(q), *crumbs(q)] for q in (t - h, t + h))
    put_moving(a, b)
    for o in (cam, steps):
        o.animation_data_clear()
    for q, frame in ((t - h, FRAME - SHUTTER / 2), (t + h, FRAME + SHUTTER / 2)):
        eye, *look = motion.head(q)
        pin(cam, aim(Vector(eye), *look), frame); pin(steps, ladder_place(q), frame)
    s.frame_set(FRAME)
    # render linear light, add the glow a lens gives a very bright spot, then apply the film look
    raw = path + ".exr"
    if os.environ.get("BORDER"):                # x0 y0 x1 y1 as parts of the frame, from the top left, for close looks
        x0, y0, x1, y1 = map(float, os.environ["BORDER"].split())
        s.render.use_border = s.render.use_crop_to_border = True
        s.render.border_min_x, s.render.border_max_x, s.render.border_min_y, s.render.border_max_y = x0, x1, 1 - y1, 1 - y0
    s.render.image_settings.file_format = "OPEN_EXR"
    s.render.filepath = raw
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(raw)
    w, h = im.size
    px = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(px); px = px.reshape(h, w, 4)
    import cv2
    hot = np.minimum(np.maximum(px[..., :3] - 2.5, 0), 60)
    for sigma, k in ((.004, .10), (.02, .05), (.07, .045), (.22, .035)):
        n = max(1, int(sigma * w / 6))            # a wide glow has no detail: blur a small copy
        small = cv2.resize(hot, (-(-w // n), -(-h // n)), interpolation=cv2.INTER_AREA) if n > 1 else hot
        glow = cv2.GaussianBlur(small, (0, 0), sigma * w / n)
        px[..., :3] += k * (cv2.resize(glow, (w, h), interpolation=cv2.INTER_CUBIC) if n > 1 else glow) * (1 + 40 * sigma)
    if not os.environ.get("BORDER"):
        # veil of light from the sun, also when it stands just outside the picture
        q = cam.matrix_world.inverted().to_3x3() @ sun_direction()
        if q.z < -.2:
            f = cam.data.lens / 36 * w
            yy, xx = np.mgrid[:h, :w]
            d = np.hypot(xx - (w / 2 + q.x / -q.z * f), yy - (h / 2 + q.y / -q.z * f)) / w
            px[..., :3] += (4.0 * np.exp(-(d / .012) ** 2) + .8 * np.exp(-d / .045) + .10 * np.exp(-d / .20))[..., None] * np.array([1.0, .86, .66])
    im.pixels.foreach_set(px.ravel())
    s.render.image_settings.file_format = "PNG"
    s.render.image_settings.color_mode, s.render.image_settings.color_depth = "RGB", "8"
    im.save_render(path, scene=s)
    bpy.data.images.remove(im)
    if not os.environ.get("RAW"):
        os.remove(raw)
