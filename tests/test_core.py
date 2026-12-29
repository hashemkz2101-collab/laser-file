import glob, os, cv2, numpy as np, pytest
from PIL import Image
from scipy.spatial.distance import cdist
from laser_nesting.image import load_mask, mm_to_px, rotate
from laser_nesting.group import build_group
from laser_nesting.nest import nest, Placement
from laser_nesting.output import render, save_png, save_project, load_project

BOX = np.ones((20, 20), bool)
L = np.zeros((100, 100), bool); L[:, :10] = True; L[-10:, :] = True

def parts(mask):
    """Connected pixel sets of a mask."""
    n, lab = cv2.connectedComponents(mask.astype(np.uint8))
    return [np.argwhere(lab == i) for i in range(1, n)]

def empty_px(a, b): return cdist(a, b).min() - 1

@pytest.mark.parametrize("angle", [0, 45, 90])
def test_repeat_spacing_inside_group(angle):
    a, b = parts(build_group(BOX, 2, angle, repeat_mm=10)[0])
    assert empty_px(a, b) == pytest.approx(38, abs=1.5)

def test_three_repeats_touch():
    body, _ = build_group(BOX, 3)
    assert body.sum() == 1200 and len(parts(body)) == 1

@pytest.mark.parametrize("repeat,group", [(0, 10), (3, 10), (0, 4)])
@pytest.mark.parametrize("angles", [(0,), (45,), (90,)])
def test_two_spacings_are_independent(repeat, group, angles):
    masks = {"a": BOX, "b": BOX.copy()}
    placed, missed = nest(masks, {"a": 3, "b": 2}, 200, 200, repeat_mm=repeat, group_mm=group, angles=angles, seconds=0)
    assert not missed
    canvas = []
    for p in placed:
        body, _ = build_group(masks[p.code], p.count, p.angle, repeat)
        full = np.zeros((756, 756), bool); full[p.y:p.y+body.shape[0], p.x:p.x+body.shape[1]] = body
        canvas.append(np.argwhere(full))
        sets = parts(body)
        if repeat: assert min(empty_px(sets[0], s) for s in sets[1:]) == pytest.approx(mm_to_px(repeat, 96), abs=1.5)
        else: assert len(sets) == 1
    assert empty_px(*canvas) == pytest.approx(mm_to_px(group, 96), abs=1.5)

@pytest.mark.parametrize("dpi", [72, 96, 300])
def test_offset_is_exact_in_mm(dpi):
    body, region = build_group(L, 1, dpi=dpi)
    outside = cv2.distanceTransform((~body).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    r = round(mm_to_px(5, dpi))
    assert outside[region].max() <= r + .01
    y = np.flatnonzero(body.any(1))[10]; row = region[y]; cols = np.flatnonzero(body[y])
    assert row.sum() - len(cols) == 2*r

def test_follows_contour_not_rectangle():
    body, region = build_group(L, 1)
    assert not region[0, 0] and not region[0, -1]       # round convex corners
    assert not region[30, 80]                            # concave side stays white
    assert region[-25, 25]                               # concave corner is offset
    assert build_group(L, 1, join="square")[1][0, 0]

def test_colors_independent_union_no_lines(tmp_path):
    far = render({"a": BOX}, [Placement("a", 0, 0, 0), Placement("a", 0, 100, 0)], 60, 40)
    assert far[29, 29] == 255 and far[29, 15] == 0 and far[29, 80] == 255 and far[0, 0] == 255
    near = render({"a": BOX}, [Placement("a", 0, 0, 0), Placement("a", 0, 30, 0)], 60, 40)
    body, region = build_group(BOX, 1)
    black, tool = np.zeros(near.shape, bool), np.zeros(near.shape, bool)
    for x in (0, 30):
        black[:58, x:x+58] |= region; tool[:58, x:x+58] |= body
    assert np.array_equal(near == 0, black & ~tool)

@pytest.mark.parametrize("dpi", [72, 96, 300])
def test_physical_size(dpi, tmp_path):
    save_png(render({"a": BOX}, [], 100, 50, dpi), tmp_path/"o.png", dpi)
    with Image.open(tmp_path/"o.png") as r:
        assert r.size == (round(100*dpi/25.4), round(50*dpi/25.4)) and r.info["dpi"][0] == pytest.approx(dpi, abs=.02)

def test_mask_rotate_bounds_project(tmp_path):
    a = np.zeros((10, 10, 4), np.uint8); a[2:5, 3:8] = (0, 0, 0, 255)
    Image.fromarray(a).save(tmp_path/"a.png")
    assert load_mask(tmp_path/"a.png").shape == (3, 5)
    assert rotate(np.ones((40, 100), bool), 45).sum() == pytest.approx(4000, rel=.03)
    with pytest.raises(ValueError): render({"a": BOX}, [Placement("a", 0, 200, 0)], 60, 40)
    assert nest({"a": BOX}, {"a": 20}, 60, 60, seconds=0) == ([], ["a"])
    save_project(tmp_path/"p.json", {}, {}, [{"name": "x", "placements": [Placement("a", 45, 1, 2, 3)]}])
    assert load_project(tmp_path/"p.json")[2][0]["placements"] == [Placement("a", 45, 1, 2, 3)]

def test_nine_samples():
    masks = {os.path.basename(f): load_mask(f) for f in glob.glob(os.environ.get("SAMPLES", "samples") + "/*.png")}
    assert len(masks) == 9
    placed, missed = nest(masks, {c: 2 for c in masks}, 600, 600, group_mm=10, seconds=0)
    assert not missed and len(placed) == 9
    ids, scan = np.zeros((2268, 2268), np.uint8), np.zeros((2268, 2268), bool)
    for i, p in enumerate(placed, 1):
        body, region = build_group(masks[p.code], 2, p.angle)
        h, w = body.shape
        assert not (ids[p.y:p.y+h, p.x:p.x+w][body]).any()
        ids[p.y:p.y+h, p.x:p.x+w][body] = i; scan[p.y:p.y+h, p.x:p.x+w] |= region
    for i in range(1, 10):   # measured clearance to every other group >= 38 px
        d = cv2.distanceTransform((ids != i).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        assert d[(ids > 0) & (ids != i)].min() - 1 >= 37.99
    assert np.array_equal(render(masks, placed, 600, 600) == 0, scan & (ids == 0))
