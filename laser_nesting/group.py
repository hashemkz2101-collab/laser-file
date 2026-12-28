"""Placement Group: N copies of one tool in a row, handled as one rigid unit."""
import math, cv2, numpy as np
from .image import mm_to_px

def _turn(m, angle):
    if angle % 90 == 0: return np.rot90(m, int(angle // 90) % 4)
    h, w = m.shape
    c, s = abs(math.cos(math.radians(angle))), abs(math.sin(math.radians(angle)))
    nw, nh = math.ceil(w*c + h*s) + 2, math.ceil(w*s + h*c) + 2
    M = cv2.getRotationMatrix2D(((w-1)/2, (h-1)/2), angle, 1)
    M[:, 2] += ((nw-w)/2, (nh-h)/2)
    return cv2.warpAffine(m.astype(np.float32), M, (nw, nh), flags=cv2.INTER_LINEAR) >= .5

def build_group(mask, count, angle=0, spacing_mm=0, border_mm=5.0, dpi=96):
    """Returns (body, frame), same shape. Both get the identical transform."""
    gap, f = round(mm_to_px(spacing_mm, dpi)), round(mm_to_px(border_mm, dpi))
    h, w = mask.shape
    row = np.zeros((h, count*w + (count-1)*gap), bool)
    for i in range(count): row[:, i*(w+gap):i*(w+gap)+w] = mask
    body, frame = _turn(np.pad(row, f), angle), _turn(np.ones((h+2*f, row.shape[1]+2*f), bool), angle)
    y, x = np.nonzero(frame)
    box = (slice(y.min(), y.max()+1), slice(x.min(), x.max()+1))
    return body[box].copy(), frame[box].copy()
