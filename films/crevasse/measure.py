#!/usr/bin/env python3
"""Compare a frame with the tones measured from the reference photo.

  python measure.py out/stills/still_00.600s.png [reference.jpg out/compare.png]

With the photo given, both pictures are also written next to each other at full size.
"""
import sys
import numpy as np
from PIL import Image

REF = [10, 42, 107, 142, 187, 226, 241]      # 1, 5, 25, 50, 75, 95, 99 percent of the photo


def tones(im):
    a = np.asarray(im.convert("RGB")) / 255.0
    v = a @ [.2126, .7152, .0722]
    lin = np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4)
    p = (np.percentile(v, [1, 5, 25, 50, 75, 95, 99]) * 255).round().astype(int)
    lo, hi = np.percentile(v, [20, 80])
    br = lambda m: np.median(lin[m][:, 2]) / max(np.median(lin[m][:, 0]), 1e-4)
    return p, br((v < lo) & (v > .1)), br(v > hi)


if __name__ == "__main__":
    im = Image.open(sys.argv[1]).convert("RGB")
    p, dark, light = tones(im)
    print("percent       1    5   25   50   75   95   99   blue/red dark, light")
    print("photo     " + "".join(f"{x:5d}" for x in REF))
    print("render    " + "".join(f"{x:5d}" for x in p) + f"   {dark:.2f} {light:.2f}")
    if len(sys.argv) > 3:
        ref = Image.open(sys.argv[2]).convert("RGB")
        _, d, l = tones(ref)
        print(f"photo blue/red dark {d:.2f}, light {l:.2f}")
        ref = ref.resize((im.width, round(ref.height * im.width / ref.width)), Image.LANCZOS)
        both = Image.new("RGB", (im.width, ref.height + im.height + 10))
        both.paste(ref, (0, 0)); both.paste(im, (0, ref.height + 10))
        both.save(sys.argv[3])
