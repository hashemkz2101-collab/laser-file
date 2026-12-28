import sys, math, pathlib, logging, threading
import numpy as np
from PySide6.QtCore import Qt, QThread, QPointF
from PySide6.QtGui import QImage, QPixmap, QColor, QKeySequence, QPainter
from PySide6.QtWidgets import *
from laser_nesting.image import load_mask, mm_to_px, px_to_mm
from laser_nesting.group import build_group, keepout
from laser_nesting.nest import nest, Placement
from laser_nesting.output import render, save_png, save_project, load_project

def pix(gray, alpha=None):
    h, w = gray.shape
    a = np.full((h, w), 255, np.uint8) if alpha is None else alpha
    rgba = np.ascontiguousarray(np.dstack([gray, gray, gray, a]))
    return QPixmap.fromImage(QImage(rgba.data, w, h, 4*w, QImage.Format_RGBA8888).copy())

class Item(QGraphicsPixmapItem):
    def __init__(self, win, i, mask):
        super().__init__(pix(np.full(mask.shape, 0 if win.invert.isChecked() else 255, np.uint8), mask.astype(np.uint8)*255))
        self.setShapeMode(QGraphicsPixmapItem.BoundingRectShape)
        self.win, self.i = win, i
        self.setFlags(QGraphicsItem.ItemIsMovable | QGraphicsItem.ItemIsSelectable)
    def mouseReleaseEvent(self, e):
        super().mouseReleaseEvent(e); self.win.moved()

class View(QGraphicsView):
    def wheelEvent(self, e):
        f = 1.15 if e.angleDelta().y() > 0 else 1/1.15; self.scale(f, f)

class Worker(QThread):
    def __init__(self, kw):
        super().__init__(); self.kw, self.event, self.result, self.error = kw, threading.Event(), None, None
    def run(self):
        try: self.result = nest(stop=self.event.is_set, **self.kw)
        except Exception as e: logging.exception("nest"); self.error = str(e)

class Main(QMainWindow):
    def __init__(self):
        super().__init__(); self.setWindowTitle("چیدمان لیزر"); self.resize(1200, 750)
        self.files, self.masks, self.placed, self.undo_, self.redo_, self.worker = {}, {}, [], [], [], None
        bar = self.addToolBar("اصلی")
        for text, fn, key in (("پروژه جدید", self.new, "Ctrl+N"), ("بازکردن", self.open, "Ctrl+O"), ("ذخیره", self.save, "Ctrl+S"),
                ("Undo", lambda: self.history(self.undo_, self.redo_), "Ctrl+Z"), ("Redo", lambda: self.history(self.redo_, self.undo_), "Ctrl+Y"),
                ("چرخش", self.turn, "R"), ("نمایش کامل", self.fit, "F"), ("خروجی PNG", self.export, "Ctrl+E")):
            a = bar.addAction(text, fn); a.setShortcut(QKeySequence(key))
        side = QWidget(); v = QVBoxLayout(side)
        for text, fn in (("افزودن فایل‌ها", self.add_files), ("افزودن پوشه", self.add_folder), ("حذف ابزار", self.remove)):
            b = QPushButton(text); b.clicked.connect(fn); v.addWidget(b)
        self.table = QTableWidget(0, 3); self.table.setHorizontalHeaderLabels(["ابزار", "اندازه mm", "تعداد"])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers); self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch); v.addWidget(self.table)
        form = QFormLayout(); v.addLayout(form); self.spin = {}
        for k, label, val, lo, hi in (("dpi","DPI",96,30,1200), ("width","عرض بوم mm",300,20,2000), ("height","ارتفاع بوم mm",300,20,2000),
                ("repeat","فاصله تکرارها mm",0,0,100), ("group","فاصله بین مجموعه‌ها mm",0,0,100),
                ("offset","حاشیه امن هندسی mm",5,0,50), ("margin","حاشیه لبه بوم mm",5,5,100), ("seconds","زمان محاسبه (ثانیه)",20,1,600)):
            s = self.spin[k] = QDoubleSpinBox(); s.setRange(lo, hi); s.setValue(val); form.addRow(label, s)
        for k in ("dpi","width","height","repeat","group","offset","margin"): self.spin[k].valueChanged.connect(self.changed)
        self.step90 = QCheckBox("فقط چرخش ۹۰ درجه"); self.invert = QCheckBox("معکوس‌کردن خروجی")
        self.run = QPushButton("چیدمان خودکار"); self.run.clicked.connect(self.start)
        self.join = QComboBox(); self.join.addItem("گوشه گرد", "round"); self.join.addItem("گوشه تیز", "square")
        self.join.currentIndexChanged.connect(self.changed); self.step90.toggled.connect(self.changed)
        for w in (self.join, self.step90, self.invert, self.run): v.addWidget(w)
        dock = QDockWidget("ابزارها"); dock.setWidget(side); self.addDockWidget(Qt.RightDockWidgetArea, dock)
        self.scene = QGraphicsScene(); self.view = View(self.scene); self.setCentralWidget(self.view)
        self.view.setLayoutDirection(Qt.LeftToRight)
        self.draw()
    def val(self, k): return self.spin[k].value()
    def error(self, text): QMessageBox.warning(self, "خطا", text)
    def add(self, paths, codes=()):
        for j, p in enumerate(map(pathlib.Path, paths)):
            code, n = codes[j] if codes else p.stem, 2
            while code in self.files: code, n = f"{p.stem}_{n}", n+1
            try: self.masks[code] = load_mask(p)
            except Exception as e: logging.exception("load"); self.error(f"{p.name}: {e}"); continue
            self.files[code] = str(p); r = self.table.rowCount(); self.table.insertRow(r)
            self.table.setItem(r, 0, QTableWidgetItem(code)); self.table.setItem(r, 1, QTableWidgetItem())
            c = QSpinBox(); c.setRange(0, 500); c.setValue(1); c.valueChanged.connect(self.changed); self.table.setCellWidget(r, 2, c)
        self.sizes()
    def add_files(self): self.add(QFileDialog.getOpenFileNames(self, "PNG", "", "PNG (*.png)")[0])
    def add_folder(self):
        d = QFileDialog.getExistingDirectory(self, "پوشه")
        if d: self.add(sorted(pathlib.Path(d).glob("*.png")))
    def code(self, r): return self.table.item(r, 0).text()
    def sizes(self):
        for r in range(self.table.rowCount()):
            h, w = self.masks[self.code(r)].shape
            self.table.item(r, 1).setText(f"{px_to_mm(w, self.val('dpi')):.2f} × {px_to_mm(h, self.val('dpi')):.2f}")
    def remove(self):
        r = self.table.currentRow()
        if r < 0: return
        code = self.code(r); self.table.removeRow(r); del self.files[code], self.masks[code]
        self.placed = [p for p in self.placed if p.code != code]; self.undo_.clear(); self.redo_.clear(); self.draw()
    def changed(self):
        if self.placed: self.commit([]); self.statusBar().showMessage("تنظیمات تغییر کرد؛ دوباره چیدمان کنید.")
        self.undo_.clear(); self.redo_.clear(); self.sizes(); self.draw()
    def commit(self, new):
        self.undo_.append(self.placed); self.redo_.clear(); self.placed = new; self.draw()
    def history(self, src, dst):
        if src: dst.append(self.placed); self.placed = src.pop(); self.draw()
    def group(self, code, angle, count):
        return build_group(self.masks[code], count, angle, self.val("repeat"), self.val("offset"), self.val("dpi"), self.join.currentData())[0]
    def bad(self):
        """Indexes of parts that violate spacing / black overlap."""
        gap = round(mm_to_px(self.val("group"), self.val("dpi")))
        W, H = (round(mm_to_px(self.val(k), self.val("dpi"))) for k in ("width", "height"))
        occ, bad = np.full((H, W), -1, np.int32), set()
        for i, p in enumerate(self.placed):
            m = self.group(p.code, p.angle, p.count); h, w = m.shape
            g = keepout(m, gap)
            ys, xs = np.nonzero(g); ys, xs = ys+p.y-gap, xs+p.x-gap
            ok = (ys >= 0) & (ys < H) & (xs >= 0) & (xs < W)
            hit = set(occ[ys[ok], xs[ok]].tolist()) - {-1}
            if hit: bad |= hit | {i}
            yy, xx = np.nonzero(m); occ[yy+p.y, xx+p.x] = i
        return bad
    def image(self):
        return render(self.masks, self.placed, self.val("width"), self.val("height"), self.val("dpi"), offset_mm=self.val("offset"), repeat_mm=self.val("repeat"), invert=self.invert.isChecked(), join=self.join.currentData())
    def draw(self, select=()):
        self.scene.clear(); img = self.image(); self.scene.addPixmap(pix(img)); bad = self.bad()
        for i, p in enumerate(self.placed):
            m = self.group(p.code, p.angle, p.count); it = Item(self, i, m); it.setPos(p.x, p.y); self.scene.addItem(it)
            it.setSelected(i in select)
            if i in bad:
                red = self.scene.addRect(0, 0, m.shape[1], m.shape[0], QColor("red")); red.setPos(p.x, p.y)
        self.scene.setSceneRect(0, 0, img.shape[1], img.shape[0])
        if bad: self.statusBar().showMessage(f"هشدار: تداخل {len(bad)} قطعه")
        elif self.placed:
            used = sum(self.masks[p.code].sum()*p.count for p in self.placed)
            self.statusBar().showMessage(f"{len(self.placed)} مجموعه، {sum(p.count for p in self.placed)} قطعه | بهره‌وری {100*used/img.size:.1f}٪")
    def clamp(self, code, angle, x, y, count):
        f = math.ceil(mm_to_px(self.val("margin"), self.val("dpi")) - 1e-9)
        f = max(0, f - round(mm_to_px(self.val("offset"), self.val("dpi"))))
        h, w = self.group(code, angle, count).shape
        W, H = (round(mm_to_px(self.val(k), self.val("dpi"))) for k in ("width", "height"))
        if w+2*f > W or h+2*f > H: return None
        return Placement(code, angle, min(max(x, f), W-f-w), min(max(y, f), H-f-h), count)
    def moved(self):
        new, sel = list(self.placed), []
        for it in self.scene.items():
            if isinstance(it, Item):
                p = self.placed[it.i]
                if it.isSelected(): sel.append(it.i)
                new[it.i] = self.clamp(p.code, p.angle, round(it.pos().x()), round(it.pos().y()), p.count)
        if new != self.placed:
            self.undo_.append(self.placed); self.redo_.clear(); self.placed = new
        from PySide6.QtCore import QTimer
        QTimer.singleShot(0, lambda: self.draw(sel))   # not while the item is handling the event
    def turn(self):
        sel = [it.i for it in self.scene.selectedItems() if isinstance(it, Item)]
        new = list(self.placed); step = 90 if self.step90.isChecked() else 45
        for i in sel:
            p = new[i]; new[i] = self.clamp(p.code, (p.angle+step) % 360, p.x, p.y, p.count) or p
        if sel: self.commit(new); self.draw(sel)
    def fit(self): self.view.fitInView(self.scene.sceneRect(), Qt.KeepAspectRatio)
    def counts(self):
        return {self.code(r): self.table.cellWidget(r, 2).value() for r in range(self.table.rowCount())}
    def start(self):
        if self.worker: self.worker.event.set(); return
        counts = {c: n for c, n in self.counts().items() if n}
        if not counts: return self.error("ابزاری انتخاب نشده است.")
        self.worker = Worker(dict(masks=dict(self.masks), counts=counts, width_mm=self.val("width"), height_mm=self.val("height"),
            dpi=self.val("dpi"), repeat_mm=self.val("repeat"), group_mm=self.val("group"), offset_mm=self.val("offset"), join=self.join.currentData(), margin_mm=self.val("margin"), seconds=self.val("seconds"),
            angles=tuple(range(0, 360, 90 if self.step90.isChecked() else 45))))
        self.worker.finished.connect(self.done); self.run.setText("توقف")
        self.centralWidget().setEnabled(False)
        for w in self.spin.values(): w.setEnabled(False)
        self.table.setEnabled(False); self.worker.start()
    def done(self):
        w, self.worker = self.worker, None; self.run.setText("چیدمان خودکار")
        for x in (self.centralWidget(), self.table, *self.spin.values()): x.setEnabled(True)
        if w.error: return self.error(w.error)
        placed, missed = w.result; self.commit(placed); self.fit()
        if missed: self.error("جا نشد (فضای کافی پیدا نشد یا محاسبه متوقف شد):\n" + "\n".join(f"{c}: کل مجموعهٔ {self.counts()[c]} تایی" for c in missed))
    def export(self):
        if not self.placed or self.bad(): return self.error("چیدمان خالی است یا تداخل دارد.")
        img = self.image(); dpi = self.val("dpi"); h, w = img.shape
        path = QFileDialog.getSaveFileName(self, f"خروجی {w}×{h} پیکسل", "scan.png", "PNG (*.png)")[0]
        if not path: return
        if pathlib.Path(path).resolve() in [pathlib.Path(f).resolve() for f in self.files.values()]: return self.error("روی فایل منبع ذخیره نمی‌شود.")
        try: save_png(img, path, dpi)
        except Exception as e: logging.exception("export"); self.error(str(e))
    def save(self):
        path = QFileDialog.getSaveFileName(self, "ذخیره", "", "Project (*.json)")[0]
        if not path: return
        s = {k: x.value() for k, x in self.spin.items()} | dict(step90=self.step90.isChecked(), invert=self.invert.isChecked(), join=self.join.currentData())
        save_project(path, s, {c: dict(file=self.files[c], count=n) for c, n in self.counts().items()}, self.placed)
    def new(self):
        self.placed = []; self.files.clear(); self.masks.clear(); self.undo_.clear(); self.redo_.clear(); self.table.setRowCount(0); self.draw()
    def open(self):
        path = QFileDialog.getOpenFileName(self, "بازکردن", "", "Project (*.json)")[0]
        if not path: return
        try:
            s, tools, placed = load_project(path)
            masks = {c: load_mask(t["file"]) for c, t in tools.items()}
        except Exception as e: logging.exception("open"); return self.error(str(e))
        self.new()
        for k, x in self.spin.items(): x.setValue(s.get(k, x.value()))
        self.join.setCurrentIndex(max(0, self.join.findData(s.get("join", "round"))))
        self.step90.setChecked(s["step90"]); self.invert.setChecked(s["invert"] and bool(placed))
        for r, (c, t) in enumerate(tools.items()):
            self.add([t["file"]], [c]); self.table.cellWidget(r, 2).setValue(t["count"])
        self.files = {c: t["file"] for c, t in tools.items()}; self.masks = masks; self.placed = placed; self.draw(); self.fit()

if __name__ == "__main__":
    logging.basicConfig(filename=pathlib.Path.home()/"laser_nesting.log", level=logging.INFO)
    app = QApplication(sys.argv); app.setLayoutDirection(Qt.RightToLeft)
    w = Main(); w.invert.toggled.connect(lambda _: w.draw()); w.show(); sys.exit(app.exec())
