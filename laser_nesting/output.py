import json, math
from dataclasses import asdict
import numpy as np
from PIL import Image
from .image import mm_to_px
from .group import build_group
from .nest import Placement

def render(masks, placements, width_mm, height_mm, dpi=96, offset_mm=5.0, repeat_mm=0, invert=False, join="round"):
    """White background, black = scan (union of per-group contour offsets), tool pixels white."""
    W, H = (round(mm_to_px(v, dpi)) for v in (width_mm, height_mm))
    groups = []
    for p in placements:
        body, frame = build_group(masks[p.code], p.count, p.angle, repeat_mm, offset_mm, dpi, join)
        h, w = frame.shape
        if p.x < 0 or p.y < 0 or p.x+w > W or p.y+h > H: raise ValueError(f"frame outside canvas: {p.code}")
        groups.append((np.s_[p.y:p.y+h, p.x:p.x+w], body, frame))
    img = np.full((H, W), 255, np.uint8)
    for area, _, frame in groups: img[area][frame] = 0
    for area, body, _ in groups: img[area][body] = 255    # after the union of all frames
    return 255 - img if invert else img

def save_png(array, path, dpi):
    Image.fromarray(array).save(path, dpi=(dpi, dpi))

def save_project(path, settings, tools, placements):
    data = dict(version=3, settings=settings, tools=tools, placements=[asdict(p) for p in placements])
    with open(path, "w", encoding="utf-8") as f: json.dump(data, f, ensure_ascii=False, indent=2)

def load_project(path):
    with open(path, encoding="utf-8") as f: d = json.load(f)
    return d["settings"], d["tools"], [Placement(**p) for p in d["placements"]] if d["version"] >= 3 else []
