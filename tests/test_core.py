import numpy as np, pytest, glob, os
from PIL import Image
from laser_nesting.image import *
from laser_nesting.nest import nest, Placement
from laser_nesting.output import *
S = os.environ.get("SAMPLES", "samples")

@pytest.mark.parametrize("dpi", [72, 96, 300])
def test_units(dpi):
    assert px_to_mm(mm_to_px(123.4, dpi), dpi) == pytest.approx(123.4)

def test_mask(tmp_path):
    a = np.zeros((10, 10, 4), np.uint8); a[2:5, 3:8] = (0,0,0,255); a[8, 8] = (255,255,255,255)
    Image.fromarray(a).save(tmp_path/"a.png")
    assert load_mask(tmp_path/"a.png").shape == (3, 5)

def test_rotate():
    m = np.ones((40, 100), bool)
    assert rotate(m, 90).shape == (100, 40)
    assert rotate(m, 45).sum() == pytest.approx(4000, rel=.03)

def test_samples_no_overlap_in_bounds():
    masks = {os.path.basename(f): load_mask(f) for f in glob.glob(S+"/*.png")}
    assert len(masks) == 9
    placed, missed = nest(masks, {c: 1 for c in masks}, 300, 300, margin_mm=5, seconds=0)
    assert not missed
    acc = np.zeros((1134, 1134), np.uint8)
    for p in placed:
        m = rotate(masks[p.code], p.angle); h, w = m.shape
        assert p.x >= 19 and p.y >= 19 and p.x+w <= 1115 and p.y+h <= 1115
        acc[p.y:p.y+h, p.x:p.x+w] += m
    assert acc.max() == 1

def test_unplaced_reported():
    assert nest({"a": np.ones((100,100), bool)}, {"a": 2}, 40, 40, seconds=0)[1] == ["a"]

def test_scan_area(tmp_path):
    m = {"a": np.ones((20, 20), bool)}
    img = render(m, [Placement("a",0,40,40), Placement("a",0,65,40)], 50, 30)
    assert img[0, 0] == 0 and img[50, 50] == 0 and img[50, 62] == 255 and img[30, 50] == 255
    assert (img == 255).sum() == 83*58 - 800
    save_png(img, tmp_path/"o.png", 96)
    with Image.open(tmp_path/"o.png") as r:
        assert r.size == (189, 113) and r.info["dpi"][0] == pytest.approx(96, abs=.02)

def test_frame_must_fit():
    with pytest.raises(ValueError):
        render({"a": np.ones((5,5), bool)}, [Placement("a",0,0,0)], 50, 30)

def test_project_roundtrip(tmp_path):
    save_project(tmp_path/"p.json", {"dpi": 96}, {}, [Placement("a",45,1,2)])
    assert load_project(tmp_path/"p.json")[2] == [Placement("a",45,1,2)]
