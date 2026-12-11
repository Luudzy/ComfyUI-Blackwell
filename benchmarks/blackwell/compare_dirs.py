import sys, glob, os
import numpy as np
from PIL import Image

a, b = sys.argv[1], sys.argv[2]
for fa in sorted(glob.glob(os.path.join(a, "*.png"))):
    fb = os.path.join(b, os.path.basename(fa))
    if not os.path.exists(fb):
        continue
    x = np.asarray(Image.open(fa).convert("RGB"), dtype=np.float32)
    y = np.asarray(Image.open(fb).convert("RGB"), dtype=np.float32)
    if x.shape != y.shape:
        print(os.path.basename(fa), "shape", x.shape, y.shape)
        continue
    mse = float(((x - y) ** 2).mean())
    psnr = float("inf") if mse == 0 else 10 * np.log10(255 ** 2 / mse)
    print(os.path.basename(fa), "identical" if mse == 0 else f"PSNR {psnr:.1f} dB maxdiff {int(np.abs(x - y).max())}")
