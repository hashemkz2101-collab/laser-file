import os, numpy as np, pytest
from PIL import Image
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication, QMessageBox, QFileDialog
from laser_nesting.sheets import nest_sheets, export_sheets, conflicts
import main

BOX = np.ones((100, 100), bool)                      # 26.5 mm at 96 DPI
SIZE = dict(width_mm=40, height_mm=40)               # holds one BOX

@pytest.mark.parametrize("n", [1, 2, 4])
def test_sheet_count_unsplit_and_export(n, tmp_path):
    masks = {f"t{i}": BOX for i in range(n)}
    sheets, missed = nest_sheets(masks, {c: 1 for c in masks}, seconds=0, **SIZE)
    assert len(sheets) == n and not missed
    assert sorted(p.code for s in sheets for p in s["placements"]) == sorted(masks)
    res = export_sheets(masks, sheets, tmp_path, **SIZE)
    assert res == [(f"Laser_Sheet_{i+1:02d}.png", None) for i in range(n)] and len(list(tmp_path.iterdir())) == n
    for f in tmp_path.iterdir():
        with Image.open(f) as im: assert im.size == (151, 151) and im.info["dpi"][0] == pytest.approx(96, abs=.02)

def test_unfit_group_reported_others_kept_and_stop_is_safe():
    masks = {"big": np.ones((300, 300), bool), "a": BOX, "b": BOX}
    sheets, missed = nest_sheets(masks, {c: 1 for c in masks}, seconds=5, stop=lambda: True, **SIZE)
    assert list(missed) == ["big"] and len(sheets) == 2

def test_ui_tabs_edit_delete_project_resize(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    files = []
    for name in "ab":
        a = np.zeros((100, 100, 4), np.uint8); a[..., 3] = 255
        Image.fromarray(a).save(tmp_path/f"{name}.png"); files.append(tmp_path/f"{name}.png")
    w = main.Main(); w.add(files)
    for k, v in dict(width=40, height=40, seconds=1).items(): w.spin[k].setValue(v)
    def arrange(): w.start(); w.worker.wait(); app.processEvents(); app.processEvents()
    arrange()
    assert w.tabs.count() == 2
    w.tabs.setCurrentIndex(1); assert w.cur == 1 and [p.code for p in w.placed] == [w.sheets[1]["placements"][0].code]
    first = list(w.sheets[0]["placements"])
    item = next(i for i in w.scene.items() if isinstance(i, main.Item)); item.setPos(20, 20); w.moved()
    assert w.sheets[0]["placements"] == first
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(tmp_path/"p.json"), ""))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(tmp_path/"p.json"), ""))
    w.sheets[1]["name"] = "دوم"; before = w.snap()[0]; w.save(); w.new(); w.open()
    assert w.sheets == before and w.tabs.count() == 2
    w.add_sheet(); w.delete_sheet(); assert w.tabs.count() == 2            # empty: no question
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a: asked.append(1) or QMessageBox.No)
    w.delete_sheet(); assert asked and w.tabs.count() == 2
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.Yes)
    w.delete_sheet(); assert w.tabs.count() == 1
    w.spin["width"].setValue(80); assert w.again.isActive(); arrange()
    assert len(w.sheets) == 1 and len(w.placed) == 2 and w.image().shape == (151, 302)
    w.close()

def test_one_failed_sheet_does_not_stop_others(tmp_path):
    from laser_nesting.nest import Placement
    size = dict(width_mm=80, height_mm=40)
    bad = [Placement("a", 0, 0, 0), Placement("a", 0, 0, 0)]
    res = export_sheets({"a": BOX}, [{"placements": bad}, {"placements": bad[:1]}], tmp_path, **size)
    assert res[0][1] and res[1][1] is None and [f.name for f in tmp_path.iterdir()] == ["Laser_Sheet_02.png"]
