import math, cv2, numpy as np
from PIL import Image

def mm_to_px(mm, dpi): return mm * dpi / 25.4
def px_to_mm(px, dpi): return px * 25.4 / dpi

def load_mask(path, threshold=0.5, full_canvas=False):
    """True = protected black pixel. Source file is only read."""
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGBA"), np.float32) / 255
    mask = a[..., 3] * (1 - a[..., :3] @ np.float32([.299, .587, .114])) >= threshold
    if not mask.any(): raise ValueError(f"no black pixels: {path}")
    return mask if full_canvas else crop(mask)

def crop(m):
    y, x = np.nonzero(m)
    return m[y.min():y.max()+1, x.min():x.max()+1]

def rotate(mask, angle):
    """Counter-clockwise, scale 1."""
    if angle % 90 == 0: return np.rot90(mask, int(angle // 90) % 4).copy()
    h, w = mask.shape
    c, s = abs(math.cos(math.radians(angle))), abs(math.sin(math.radians(angle)))
    nw, nh = math.ceil(w*c + h*s) + 2, math.ceil(w*s + h*c) + 2
    M = cv2.getRotationMatrix2D(((w-1)/2, (h-1)/2), angle, 1)
    M[:, 2] += ((nw-w)/2, (nh-h)/2)
    return crop(cv2.warpAffine(mask.astype(np.float32), M, (nw, nh), flags=cv2.INTER_LINEAR) >= .5)
