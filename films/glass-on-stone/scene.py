"""Rough clay version. Reads the saved simulation; holds no motion itself."""
import ctypes, math, os, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "sim"))
import motion
from cache import Cache

FPS, DURATION, SIZE = 60, motion.DURATION, (1080, 1350)
# one light, from the left and steep: a low light would bring the shadow into frame after the glass, too late to warn
TO_LIGHT = np.array([-0.62, 0.13, 0.79]) / np.linalg.norm([-0.62, 0.13, 0.79])


def setup(quality):
    global sim, lib, tris, tri_cell, W, H, SS, scale
    sim = Cache()
    so = HERE / "sim" / "build" / "clay.so"
    so.parent.mkdir(exist_ok=True)
    subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", str(HERE / "clay.c"), "-o", f"{so}.{os.getpid()}", "-lm"], check=True)
    os.replace(f"{so}.{os.getpid()}", so)      # several renders may start at once
    lib = ctypes.CDLL(str(so))
    k = 2 if quality == "preview" else 1
    SS = 2
    W, H = SIZE[0] // k * SS, SIZE[1] // k * SS
    # every point is a small tile with thickness: a closed box
    a, b, c = sim.frame[:, 0], sim.frame[:, 1], sim.frame[:, 2]
    corner = np.stack([sim.loc + sa * a + sb * b + sc * c for sa in (-1, 1) for sb in (-1, 1) for sc in (-1, 1)], 1)
    quads = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    idx = np.array([t for q in quads for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))])
    tris = corner[:, idx].reshape(-1, 3, 3)
    tri_cell = np.repeat(sim.cell, 12)


def raster(xyz, val, z, img):
    v = np.ascontiguousarray(xyz, np.float32)
    val = np.ascontiguousarray(val, np.float32)
    p = lambda x: x.ctypes.data_as(ctypes.c_void_p)
    lib.raster(len(v), p(v), p(val), W, H, p(z), p(img))


def render(t, path):
    X, R = sim.at(motion.real_time(t))
    world = np.einsum("nij,nkj->nki", R[tri_cell], tris) + X[tri_cell][:, None]
    eye, target, fov = motion.camera(t)
    eye, target = np.array(eye), np.array(target)
    fwd = target - eye; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    foc = H / 2 / math.tan(math.radians(fov) / 2)

    def project(p):
        d = p - eye
        z = d @ fwd
        return np.stack([W / 2 + foc * (d @ right) / z, H / 2 - foc * (d @ up) / z, z], -1)

    # floor: grey stone tiles of 20 cm as a scale
    px, py = np.meshgrid((np.arange(W) + .5 - W / 2) / foc, (H / 2 - np.arange(H) - .5) / foc)
    ray = fwd + px[..., None] * right + py[..., None] * up
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(ray[..., 2] < 0, -eye[2] / ray[..., 2], np.inf)
        fx, fy = eye[0] + s * ray[..., 0], eye[1] + s * ray[..., 1]
        line = (np.abs((fx / .2) % 1 - .5) > .493) | (np.abs((fy / .2) % 1 - .5) > .493)
        img = np.where(s < 1e3, 0.40 * np.exp(-0.25 * np.maximum(s - 1, 0)) - 0.10 * line, 0.0)
    img = np.nan_to_num(img).astype(np.float32)
    # shadow: every triangle slid along the light onto the floor
    flat = world - (world[..., 2:3] / TO_LIGHT[2]) * TO_LIGHT
    mask, far = np.zeros((H, W), np.float32), np.full((H, W), 1e9, np.float32)
    raster(project(flat), np.ones(len(flat)), far, mask)
    img *= 1 - 0.65 * mask
    n = np.cross(world[:, 1] - world[:, 0], world[:, 2] - world[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-20
    n *= np.sign((n * (eye - world[:, 0])).sum(1, keepdims=True))
    val = 0.22 + 0.75 * np.maximum(n @ TO_LIGHT, 0)
    raster(project(world), val, np.full((H, W), 1e9, np.float32), img)
    img = (np.clip(img, 0, 1) ** (1 / 1.8) * 255).astype(np.uint8)
    img = Image.fromarray(img).resize((W // SS, H // SS), Image.BOX).convert("RGB")
    img.save(path, compress_level=2)
