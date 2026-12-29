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

def build_group(mask, count, angle=0, repeat_mm=0, offset_mm=5.0, dpi=96, join="round"):
    """Returns (body, region), same shape. region = true offset of the pixel shape."""
    gap, r = round(mm_to_px(repeat_mm, dpi)), round(mm_to_px(offset_mm, dpi))
    h, w = mask.shape
    row = np.zeros((h, count*w + (count-1)*gap), bool)
    for i in range(count): row[:, i*(w+gap):i*(w+gap)+w] |= mask
    body = np.pad(_turn(row, angle), r+2)
    if join == "round":      # exact Euclidean distance to the nearest tool pixel
        near = cv2.distanceTransform((~body).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= r + 1e-3
    else:                    # sharp corners
        near = cv2.dilate(body.astype(np.uint8), np.ones((2*r+1, 2*r+1), np.uint8)) > 0
    outer, _ = cv2.findContours(near.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    region = cv2.drawContours(np.zeros(near.shape, np.uint8), outer, -1, 1, cv2.FILLED) > 0
    y, x = np.nonzero(region)
    box = (slice(y.min(), y.max()+1), slice(x.min(), x.max()+1))
    return body[box].copy(), region[box].copy()

def keepout(body, gap):
    """Pixels another group may not use so that at least `gap` empty pixels remain (Euclidean)."""
    p = np.pad(body, gap+1)
    return cv2.distanceTransform((~p).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1] < gap + 1 - 1e-3
