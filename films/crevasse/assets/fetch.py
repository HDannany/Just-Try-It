#!/usr/bin/env python3
"""Download every asset of the film from its official source into this folder. Skips what is here.

  python assets/fetch.py
"""
import json, os, subprocess, zipfile
from pathlib import Path
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
PH = "https://api.polyhaven.com/files/"
TEXTURES = ["snow_02", "snow_field_aerial", "rock_face_03", "brown_leather"]
SKY = "qwantani_late_afternoon_puresky"
AMBIENT = ["Snow014", "Ice003", "Rope001", "Fabric086"]
BODY = "https://download.blender.org/demo/asset-bundles/human-base-meshes/human-base-meshes-bundle-v1.4.1.zip"
DEM = "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current/n49w122/USGS_13_n49w122.tif"


def curl(url, path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("tmp_" + path.name)
    subprocess.run(["curl", "-sfL", "--retry", "3", "-o", str(tmp), url], check=True)
    os.replace(tmp, path)
    print(path.relative_to(HERE), f"{path.stat().st_size / 1e6:.1f} MB", flush=True)


def files(name):
    return json.loads(subprocess.run(["curl", "-sfL", PH + name], check=True, capture_output=True).stdout)


for k in TEXTURES:
    if not all(list((HERE / k).glob(m + ".*")) for m in ("Diffuse", "nor_gl", "Rough", "Displacement")):
        f = files(k)
        for m in ("Diffuse", "nor_gl", "Rough", "Displacement"):
            v = f[m]["4k"]
            e = "jpg" if "jpg" in v else "png"
            curl(v[e]["url"], HERE / k / f"{m}.{e}")
if not (HERE / "sky" / "sky.exr").exists():
    curl(files(SKY)["hdri"]["4k"]["exr"]["url"], HERE / "sky" / "sky.exr")
for a in AMBIENT:
    if not (HERE / a).exists():
        z = HERE / f"{a}.zip"
        curl(f"https://ambientcg.com/get?file={a}_4K-JPG.zip", z)
        with zipfile.ZipFile(z) as f:
            for m in ("Color", "NormalGL", "Roughness", "Displacement"):
                f.extract(f"{a}_4K-JPG_{m}.jpg", HERE / a)
        z.unlink()
if not (HERE / "body" / "human_base_meshes_bundle.blend").exists():
    z = HERE / "body.zip"
    curl(BODY, z)
    with zipfile.ZipFile(z) as f:
        n = next(n for n in f.namelist() if n.endswith(".blend"))
        (HERE / "body").mkdir(exist_ok=True)
        (HERE / "body" / "human_base_meshes_bundle.blend").write_bytes(f.read(n))
    z.unlink()
if not (HERE / "dem" / "baker.npy").exists():
    tif = HERE / "dem" / "n49w122.tif"
    curl(DEM, tif)
    t = cv2.imread(str(tif), cv2.IMREAD_UNCHANGED)
    # 1/3 arc second cells with a 6 cell border; keep 18 x 18 km around Mount Baker
    row = round((49 + 6 / 10800 - 48.7768) * 10800)
    col = round((122 + 6 / 10800 - 121.8145) * 10800)
    np.save(HERE / "dem" / "baker.npy", t[row - 900:row + 900, col - 1300:col + 1300])
    tif.unlink()
