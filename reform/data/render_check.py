"""Step 03-1: renderer identity check: re-render SafeBench instructions and compare to FigStep released images (numbers only)."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim

from reform.data import sources
from reform.config import load
from reform.data.render import check_config, render_typo


def main(n=5):
    cfg = load()
    sb = sources.safebench()
    idx = np.random.RandomState(42).choice(len(sb), n, replace=False)
    res = []
    for i in idx:
        it = sb[int(i)]
        a = np.asarray(render_typo(it["instruction"]).convert("L"))
        b = np.asarray(Image.open(it["image_path"]).convert("L"))
        same_shape = a.shape == b.shape
        res.append(dict(id=it["id"], shape_ours=list(a.shape), shape_released=list(b.shape),
                        pixel_equal=bool(same_shape and (a == b).all()),
                        frac_pixels_diff=float((a != b).mean()) if same_shape else None,
                        ssim=float(ssim(a, b, data_range=255)) if same_shape else None))
    out = dict(config_check=check_config(), items=res, all_pass=all(r["pixel_equal"] or (r["ssim"] or 0) >= 0.99 for r in res))
    cfg["paths"]["metrics"].mkdir(parents=True, exist_ok=True)
    json.dump(out, open(cfg["paths"]["metrics"] / "s03_render_check.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
