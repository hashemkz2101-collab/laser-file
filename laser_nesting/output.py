import json, math
from dataclasses import asdict
import numpy as np
from PIL import Image
from .image import rotate, mm_to_px
from .nest import Placement

def render(masks, placements, width_mm, height_mm, dpi=96, border_mm=5.0, invert=False):
    """White = scan (union of frames minus black parts). Everything else black."""
    W, H = (round(mm_to_px(v, dpi)) for v in (width_mm, height_mm))
    f = round(mm_to_px(border_mm, dpi))
    img = np.zeros((H, W), np.uint8)
    parts = [(p, rotate(masks[p.code], p.angle)) for p in placements]
    for p, m in parts:
        h, w = m.shape
        if p.x < f or p.y < f or p.x+w+f > W or p.y+h+f > H: raise ValueError(f"frame outside canvas: {p.code}")
        img[p.y-f:p.y+h+f, p.x-f:p.x+w+f] = 255
    for p, m in parts:                      # after all frames, so parts stay protected
        h, w = m.shape
        img[p.y:p.y+h, p.x:p.x+w][m] = 0
    return 255 - img if invert else img

def save_png(array, path, dpi):
    Image.fromarray(array).save(path, dpi=(dpi, dpi))

def save_project(path, settings, tools, placements):
    data = dict(version=1, settings=settings, tools=tools, placements=[asdict(p) for p in placements])
    with open(path, "w", encoding="utf-8") as f: json.dump(data, f, ensure_ascii=False, indent=2)

def load_project(path):
    with open(path, encoding="utf-8") as f: d = json.load(f)
    return d["settings"], d["tools"], [Placement(**p) for p in d["placements"]]
