#!/usr/bin/env python3
"""Frames and sound into out/NAME.mp4 (H.264, yuv420p), then check the result.

  python tools/encode.py films/NAME [--preview] [--silent] [--half]

--half uses only the even frames, at half the frame rate: a complete film while the odd frames still render.

Sound is sound/mix.wav. If the film has sound.py, it runs first and writes that file.
"""
import argparse, json, subprocess, sys
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("film", type=Path)
ap.add_argument("--preview", action="store_true")
ap.add_argument("--silent", action="store_true", help="allow a film without sound")
ap.add_argument("--half", action="store_true")
ap.add_argument("--crf", type=int, default=16)
a = ap.parse_args()
film = a.film.resolve()

folder = film / "frames" / ("preview" if a.preview else "final")
if not (folder / "render.json").exists():
    sys.exit(f"No rendered frames in {folder}")
info = json.loads((folder / "render.json").read_text())
if a.half:
    info["total"], info["fps"] = (info["total"] + 1) // 2, info["fps"] / 2
step = 2 if a.half else 1
gaps = [i for i in range(0, info["total"] * step, step) if not (folder / f"f_{i:05d}.png").exists()]
if gaps:
    sys.exit(f"{len(gaps)} of {info['total']} frames missing, first: {gaps[:10]}. Run render.py again.")

wav = film / "sound" / "mix.wav"
if not a.silent:
    if (film / "sound.py").exists():
        subprocess.run([sys.executable, str(film / "sound.py")], check=True, cwd=film)
    if not wav.exists():
        sys.exit(f"No sound at {wav}. Make it, or pass --silent.")

length = info["total"] / info["fps"]
out = film / "out" / f"{film.name}{'_preview' if a.preview else ''}{'_half' if a.half else ''}.mp4"
out.parent.mkdir(exist_ok=True)
cmd = ["ffmpeg", "-y", "-v", "error", "-framerate", str(info["fps"]), "-i", str(folder / "f_%05d.png")]
if a.half:
    cmd = ["ffmpeg", "-y", "-v", "error", "-framerate", str(info["fps"]), "-pattern_type", "glob", "-i", str(folder / "f_*[02468].png")]
if not a.silent:
    cmd += ["-i", str(wav), "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-af", "apad"]
cmd += ["-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2,scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p",
        "-c:v", "libx264", "-preset", "slow", "-crf", str(a.crf),
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
        "-t", f"{length:.6f}", "-movflags", "+faststart", str(out)]
subprocess.run(cmd, check=True)

probe = json.loads(subprocess.run(
    ["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(out)],
    check=True, capture_output=True, text=True).stdout)["streams"]
v = next(s for s in probe if s["codec_type"] == "video")
s = next((s for s in probe if s["codec_type"] == "audio"), None)
num, den = map(int, v["avg_frame_rate"].split("/"))
print(f"{out}\n{v['codec_name']} {v['pix_fmt']} {v['width']}x{v['height']} {num / den:g} fps, "
      f"{v['nb_read_frames']} frames, sound: {s['codec_name'] + ' ' + s['duration'] + ' s' if s else 'none'}, "
      f"{out.stat().st_size / 1e6:.1f} MB")
if (v["codec_name"], v["pix_fmt"], int(v["nb_read_frames"])) != ("h264", "yuv420p", info["total"]) or (not a.silent and not s):
    sys.exit("The MP4 does not match the film. Do not deliver it.")
