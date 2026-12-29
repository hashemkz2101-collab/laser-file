"""Multi-sheet nesting, per-sheet validation, statistics and export. A sheet is {name, placements}."""
import pathlib, numpy as np
from .image import mm_to_px
from .group import build_group, keepout
from .nest import nest
from .output import render, save_png

def new_sheet(n, placements=()): return dict(name=f"بوم {n}", placements=list(placements))

def nest_sheets(masks, counts, width_mm, height_mm, stop=lambda: False, seed=0, **kw):
    """Fill sheet after sheet. Returns (sheets, {code: reason}). Groups are never split."""
    left, sheets = {c: n for c, n in counts.items() if n}, []
    while left:
        placed, _ = nest(masks, left, width_mm, height_mm, stop=stop, seed=seed, **kw)
        if not placed: break
        sheets.append(new_sheet(len(sheets)+1, placed))
        for p in placed: del left[p.code]
    why = "کل مجموعه حتی در یک بوم خالی جا نمی‌شود (ابعاد + حاشیه بزرگ‌تر از بوم است)"
    return sheets or [new_sheet(1)], {c: why for c in left}

def _size(width_mm, height_mm, dpi): return round(mm_to_px(width_mm, dpi)), round(mm_to_px(height_mm, dpi))

def conflicts(masks, placements, width_mm, height_mm, dpi=96, repeat_mm=0, group_mm=0, offset_mm=5, join="round"):
    W, H = _size(width_mm, height_mm, dpi); gap = round(mm_to_px(group_mm, dpi))
    occ, bad = np.full((H, W), -1, np.int32), set()
    for i, p in enumerate(placements):
        m = build_group(masks[p.code], p.count, p.angle, repeat_mm, offset_mm, dpi, join)[0]
        ys, xs = np.nonzero(keepout(m, gap)); ys, xs = ys+p.y-gap, xs+p.x-gap
        ok = (ys >= 0) & (ys < H) & (xs >= 0) & (xs < W)
        hit = set(occ[ys[ok], xs[ok]].tolist()) - {-1}
        if hit: bad |= hit | {i}
        yy, xx = np.nonzero(m); occ[yy+p.y, xx+p.x] = i
    return bad

def stats(image, placements, width_mm, height_mm, dpi, invert=False):
    """Used area = everything inside the offset contours (scan plus tools)."""
    scan = image == (255 if invert else 0)
    return dict(groups=len(placements), parts=sum(p.count for p in placements),
                scan_mm2=float(scan.sum()) * (25.4/dpi)**2, area_mm2=width_mm*height_mm)

def export_sheets(masks, sheets, folder, indexes=None, *, width_mm, height_mm, dpi=96, repeat_mm=0,
                  group_mm=0, offset_mm=5, join="round", invert=False):
    """One PNG per sheet. Returns [(file name, error or None)]; one failure does not stop the rest."""
    results = []
    for i in range(len(sheets)) if indexes is None else indexes:
        name, pl = f"Laser_Sheet_{i+1:02d}.png", sheets[i]["placements"]
        try:
            if conflicts(masks, pl, width_mm, height_mm, dpi, repeat_mm, group_mm, offset_mm, join):
                raise ValueError("تداخل قطعات")
            img = render(masks, pl, width_mm, height_mm, dpi, offset_mm, repeat_mm, invert, join)
            save_png(img, pathlib.Path(folder)/name, dpi); results.append((name, None))
        except Exception as e: results.append((name, str(e)))
    return results
