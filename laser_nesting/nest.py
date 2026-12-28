"""Pixel-mask bottom-left nesting with randomized restarts."""
import math, random, time
from dataclasses import dataclass
import cv2, numpy as np
from .image import mm_to_px
from .group import build_group

@dataclass
class Placement:
    code: str; angle: int; x: int; y: int; count: int = 1

def _attempt(order, variants, W, H, m, gap, stop):
    occ = np.zeros((H, W), np.float32)   # placed pixels, dilated by the gap
    placed, missed = [], []
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*gap+1, 2*gap+1))
    area = occ[m:H-m, m:W-m]
    for code in order:
        best = None
        if not stop():
            for angle, mask in variants[code]:
                h, w = mask.shape
                if h > area.shape[0] or w > area.shape[1]: continue
                hit = cv2.matchTemplate(area, mask.astype(np.float32), cv2.TM_CCORR)
                ys, xs = np.nonzero(hit < .5)    # row-major: top-most, then left-most
                if not len(ys): continue
                key = (ys[0] + h, xs[0] + w)
                if best is None or key < best[0]: best = (key, angle, mask, int(xs[0])+m, int(ys[0])+m)
        if best is None: missed.append(code); continue
        _, angle, mask, x, y = best
        h, w = mask.shape
        big = np.pad(mask.astype(np.uint8), gap)
        if gap: big = cv2.dilate(big, k)
        x0, y0 = x-gap, y-gap
        cx, cy = max(0, -x0), max(0, -y0)
        part = big[cy:min(big.shape[0], H-y0), cx:min(big.shape[1], W-x0)]
        view = occ[y0+cy:y0+cy+part.shape[0], x0+cx:x0+cx+part.shape[1]]
        np.maximum(view, part, out=view)
        placed.append(Placement(code, angle, x, y))
    return placed, missed

def nest(masks, counts, width_mm, height_mm, dpi=96, spacing_mm=0, margin_mm=5,
         angles=tuple(range(0, 360, 45)), seconds=20, seed=0, stop=lambda: False, border_mm=5.0):
    """Returns (placements, unplaced codes). Best = most parts, then lowest used height."""
    W, H = (round(mm_to_px(v, dpi)) for v in (width_mm, height_mm))
    margin, gap = (math.ceil(mm_to_px(v, dpi) - 1e-9) for v in (max(margin_mm, 5), spacing_mm))
    margin = max(0, margin - round(mm_to_px(border_mm, dpi)))   # inset of the frame box
    if W <= 2*margin or H <= 2*margin: raise ValueError("canvas smaller than margins")
    variants = {c: [(a, build_group(masks[c], k, a, spacing_mm, border_mm, dpi)[0]) for a in angles] for c, k in counts.items() if k}
    order = sorted(variants, key=lambda c: -masks[c].size * counts[c])
    rng, end, best, score = random.Random(seed), time.monotonic()+seconds, None, None
    while True:
        placed, missed = _attempt(order, variants, W, H, margin, gap, stop)
        used = max((p.y + dict(variants[p.code])[p.angle].shape[0] for p in placed), default=H)
        s = (sum(counts[p.code] for p in placed), -used)
        if score is None or s > score:
            for p in placed: p.count = counts[p.code]
            best, score = (placed, missed), s
        if stop() or time.monotonic() >= end: return best
        if len(order) < 2: return best
        order = order[:]
        i, j = rng.randrange(len(order)), rng.randrange(len(order))
        order[i], order[j] = order[j], order[i]
