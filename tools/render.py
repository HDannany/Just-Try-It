#!/usr/bin/env python3
"""Render a film's frames. Skips finished frames and continues after a stop.

  python tools/render.py films/NAME --time              one final-quality frame, then the hours for the film
  python tools/render.py films/NAME --stills 0.4 1.5 2.6   stills into out/stills/ (seconds)
  python tools/render.py films/NAME --preview           fast draft into frames/preview/
  python tools/render.py films/NAME                     every frame into frames/final/
  python tools/render.py films/NAME --frames 60-119     only this range (last frame included)
  python tools/render.py films/NAME --share 1/2         only every second of the open frames, for two runs side by side

Every second frame is rendered first, so that a complete film at half the frame rate exists early.

A film folder holds scene.py with:
  FPS, DURATION (seconds), SIZE (width, height)
  setup(quality)      build the scene once; quality is "final" or "preview"
  render(t, path)     write the PNG for time t (seconds) to path
"""
import argparse, hashlib, importlib.util, json, os, shutil, statistics, sys, time
from pathlib import Path

PNG_END = b"\x00\x00\x00\x00IEND\xaeB`\x82"


def load_scene(film):
    film = Path(film).resolve()
    if not (film / "scene.py").is_file():
        sys.exit(f"No scene.py in {film}")
    sys.path.insert(0, str(film))
    spec = importlib.util.spec_from_file_location("scene", film / "scene.py")
    scene = importlib.util.module_from_spec(spec)
    sys.modules["scene"] = scene
    spec.loader.exec_module(scene)
    return film, scene


def finished(path):
    """A PNG counts as finished only if its closing bytes are there."""
    try:
        with open(path, "rb") as f:
            f.seek(-12, os.SEEK_END)
            return f.read() == PNG_END
    except OSError:
        return False


def fingerprint(film):
    """Hash of everything that decides how a frame looks."""
    h = hashlib.sha256()
    files = sorted([*film.glob("*.py"), *film.glob("*.c"), *(film / "sim").glob("*.npz")])
    files += sorted(p for p in (film / "assets").rglob("*") if p.is_file())
    for p in files:
        if p.name in ("sound.py", "sources.md", "check.py", "measure.py"):
            continue
        h.update(p.relative_to(film).as_posix().encode() + b"\0")
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def write_frame(scene, t, path):
    """Render beside the target and rename, so a stop never leaves half a frame."""
    tmp = path.with_name("tmp_" + path.name)
    scene.render(t, str(tmp))
    if not finished(tmp):
        sys.exit(f"The scene did not write a complete PNG for t={t:.3f}")
    os.replace(tmp, path)


def clock(seconds):
    if seconds < 90:
        return f"{seconds:.0f} s"
    return f"{seconds / 60:.0f} min" if seconds < 5400 else f"{seconds / 3600:.1f} hours"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("film")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--frames", metavar="A-B")
    ap.add_argument("--share", metavar="K/N", help="run K of N runs side by side")
    ap.add_argument("--fresh", action="store_true", help="delete this quality's old frames first")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--at", type=float, help="second used by --time (default: middle)")
    ap.add_argument("--stills", type=float, nargs="+", metavar="SEC")
    a = ap.parse_args()

    film, scene = load_scene(a.film)
    total = round(scene.FPS * scene.DURATION)
    quality = "preview" if a.preview else "final"

    if a.stills:
        folder = film / "out" / "stills"
        folder.mkdir(parents=True, exist_ok=True)
        scene.setup(quality)
        for t in a.stills:
            p = folder / f"still_{t:06.3f}s.png"
            write_frame(scene, t, p)
            print(p)
        return

    if a.time:
        folder = film / "frames"
        folder.mkdir(exist_ok=True)
        t = scene.DURATION / 2 if a.at is None else a.at
        t0 = time.time()
        scene.setup(quality)
        t1 = time.time()
        write_frame(scene, t, folder / "timing.png")
        one = time.time() - t1
        print(f"{quality}: setup {t1 - t0:.1f} s, one frame at t={t:.2f} s took {one:.2f} s")
        print(f"{total} frames: {one * total / 3600:.2f} hours ({clock(one * total)})")
        return

    folder = film / "frames" / quality
    stamp = folder / "render.json"
    now = fingerprint(film)
    old = json.loads(stamp.read_text())["fingerprint"] if stamp.exists() else None
    if a.fresh and folder.exists():
        shutil.rmtree(folder)
    elif old and old != now and any(folder.glob("f_*.png")):
        sys.exit(f"The scene or its assets changed since the frames in {folder} were made.\n"
                 "Mixing old and new frames makes jumps. Run again with --fresh to redo them.")
    folder.mkdir(parents=True, exist_ok=True)
    stamp.write_text(json.dumps({"fingerprint": now, "fps": scene.FPS, "total": total, "size": list(scene.SIZE)}))

    first, last = 0, total - 1
    if a.frames:
        try:
            first, last = (int(x) for x in a.frames.split("-"))
        except ValueError:
            ap.error("--frames wants A-B, for example 60-119")
        if not 0 <= first <= last < total:
            ap.error(f"--frames must stay inside 0-{total - 1}")
    todo = [i for i in range(first, last + 1) if not finished(folder / f"f_{i:05d}.png")]
    todo.sort(key=lambda i: (i % 2, i))
    done = last - first + 1 - len(todo)
    if a.share:
        try:
            k, n = (int(x) for x in a.share.split("/"))
        except ValueError:
            ap.error("--share wants K/N, for example 1/2")
        if not 1 <= k <= n or a.fresh:
            ap.error("--share wants K between 1 and N, and does not go with --fresh")
        todo = [i for i in todo if i // 2 % n == k - 1]
    print(f"{done} finished, {len(todo)} to render")
    if not todo:
        return
    scene.setup(quality)
    took = []
    for n, i in enumerate(todo, 1):
        t0 = time.time()
        write_frame(scene, i / scene.FPS, folder / f"f_{i:05d}.png")
        took.append(time.time() - t0)
        if n == 1 or n % 10 == 0 or n == len(todo):
            left = statistics.median(took[-20:]) * (len(todo) - n)
            print(f"frame {i} ({n}/{len(todo)}), {took[-1]:.2f} s, about {clock(left)} left", flush=True)


if __name__ == "__main__":
    main()
