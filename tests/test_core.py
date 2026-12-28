import glob, os, numpy as np, pytest
from PIL import Image
from laser_nesting.image import load_mask, mm_to_px, px_to_mm, rotate
from laser_nesting.group import build_group
from laser_nesting.nest import nest, Placement
from laser_nesting.output import render, save_png, save_project, load_project

T = np.zeros((20, 30), bool); T[5:15, 5:25] = True; T[0, 0] = T[-1, -1] = True
BOX = np.ones((20, 20), bool)

@pytest.mark.parametrize("n", [1, 2, 3, 5])
def test_group_is_one_unit_with_exact_gap(n):
    placed, missed = nest({"a": BOX}, {"a": n}, 300, 100, spacing_mm=2, seconds=0)
    assert not missed and len(placed) == 1 and placed[0].count == n
    body, _ = build_group(BOX, n, spacing_mm=2)
    cols = np.flatnonzero(body.any(0))
    assert len(cols) == 20*n and cols[-1]-cols[0]+1 == 20*n + 8*(n-1)

@pytest.mark.parametrize("angle", [45, 90])
def test_rotation_keeps_distance(angle):
    import cv2
    body, _ = build_group(BOX, 2, angle, spacing_mm=10)
    n, _, _, c = cv2.connectedComponentsWithStats(body.astype(np.uint8))
    assert n == 3 and np.linalg.norm(c[1]-c[2]) == pytest.approx(20+38, abs=1)

def test_frame_around_whole_group():
    img = render({"a": BOX}, [Placement("a", 0, 0, 0, 2)], 50, 30, spacing_mm=5)
    assert (img == 0).sum() == 97*58 - 800          # one rectangle minus the tools
    assert img[29, 48] == 0                         # gap between members is scanned
    assert img[19, 19] == 255 and img[18, 19] == 0  # tool white, 19 px border black

def test_union_colors_and_no_inner_lines():
    img = render({"a": BOX}, [Placement("a", 0, 10, 10), Placement("a", 0, 40, 10)], 60, 40)
    want = np.full_like(img, 255)
    want[10:68, 10:98] = 0
    for x in (29, 59): want[29:49, x:x+20] = 255
    assert np.array_equal(img, want)

def test_frame_stays_inside():
    with pytest.raises(ValueError): render({"a": BOX}, [Placement("a", 0, 200, 0)], 60, 40)

@pytest.mark.parametrize("dpi", [72, 96, 300])
def test_physical_size(dpi, tmp_path):
    assert px_to_mm(mm_to_px(123.4, dpi), dpi) == pytest.approx(123.4)
    save_png(render({"a": BOX}, [], 100, 50, dpi), tmp_path/"o.png", dpi)
    with Image.open(tmp_path/"o.png") as r:
        assert r.size == (round(100*dpi/25.4), round(50*dpi/25.4))
        assert r.info["dpi"][0] == pytest.approx(dpi, abs=.02)

def test_mask_and_rotate(tmp_path):
    a = np.zeros((10, 10, 4), np.uint8); a[2:5, 3:8] = (0, 0, 0, 255); a[8, 8] = (255,)*4
    Image.fromarray(a).save(tmp_path/"a.png")
    assert load_mask(tmp_path/"a.png").shape == (3, 5)
    assert rotate(np.ones((40, 100), bool), 45).sum() == pytest.approx(4000, rel=.03)

def test_too_wide_group_is_not_split():
    assert nest({"a": BOX}, {"a": 20}, 60, 60, seconds=0) == ([], ["a"])

def test_project_roundtrip(tmp_path):
    save_project(tmp_path/"p.json", {}, {}, [Placement("a", 45, 1, 2, 3)])
    assert load_project(tmp_path/"p.json")[2] == [Placement("a", 45, 1, 2, 3)]

def test_nine_samples():
    masks = {os.path.basename(f): load_mask(f) for f in glob.glob(os.environ.get("SAMPLES", "samples") + "/*.png")}
    assert len(masks) == 9
    placed, missed = nest(masks, {c: 2 for c in masks}, 600, 600, seconds=0)
    assert not missed and len(placed) == 9
    black, scan = np.zeros((2268, 2268), int), np.zeros((2268, 2268), bool)
    for p in placed:
        body, frame = build_group(masks[p.code], 2, p.angle)
        h, w = body.shape
        assert p.x >= 0 and p.y >= 0 and p.x+w <= 2268 and p.y+h <= 2268
        black[p.y:p.y+h, p.x:p.x+w] += body; scan[p.y:p.y+h, p.x:p.x+w] |= frame
    assert black.max() == 1
    assert np.array_equal(render(masks, placed, 600, 600) == 0, scan & (black == 0))
