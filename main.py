import sys, math, pathlib, logging, threading
import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer
from PySide6.QtGui import QImage, QPixmap, QColor, QPen, QKeySequence, QPainter
from PySide6.QtWidgets import *
from laser_nesting.image import load_mask, mm_to_px, px_to_mm
from laser_nesting.group import build_group
from laser_nesting.nest import Placement
from laser_nesting.sheets import nest_sheets, new_sheet, conflicts, stats, export_sheets
from laser_nesting.output import render, save_project, load_project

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
        try: self.result = nest_sheets(stop=self.event.is_set, **self.kw)
        except Exception as e: logging.exception("nest"); self.error = str(e)

class Main(QMainWindow):
    def __init__(self):
        super().__init__(); self.setWindowTitle("چیدمان لیزر"); self.resize(1200, 750)
        self.files, self.masks, self.undo_, self.redo_, self.worker = {}, {}, [], [], None
        self.sheets, self.cur, self.missed, self.seed = [new_sheet(1)], 0, {}, 0
        self.again = QTimer(self); self.again.setSingleShot(True); self.again.timeout.connect(self.start)
        bar = self.addToolBar("اصلی")
        for text, fn, key in (("پروژه جدید", self.new, "Ctrl+N"), ("بازکردن", self.open, "Ctrl+O"), ("ذخیره", self.save, "Ctrl+S"),
                ("Undo", lambda: self.history(self.undo_, self.redo_), "Ctrl+Z"), ("Redo", lambda: self.history(self.redo_, self.undo_), "Ctrl+Y"),
                ("چرخش", self.turn, "R"), ("نمایش کامل", self.fit, "F"), ("خروجی بوم فعال", self.export_one, "Ctrl+E"), ("خروجی همه بوم‌ها", self.export_all, "Ctrl+Shift+E"),
                ("انتقال به بوم…", self.transfer, "M")):
            a = bar.addAction(text, fn); a.setShortcut(QKeySequence(key))
        side = QWidget(); v = QVBoxLayout(side)
        for text, fn in (("افزودن فایل‌ها", self.add_files), ("افزودن پوشه", self.add_folder), ("حذف ابزار", self.remove)):
            b = QPushButton(text); b.clicked.connect(fn); v.addWidget(b)
        self.table = QTableWidget(0, 3); self.table.setHorizontalHeaderLabels(["ابزار", "اندازه mm", "تعداد"])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers); self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch); v.addWidget(self.table)
        form = QFormLayout(); v.addLayout(form); self.spin = {}
        for k, label, val, lo, hi in (("dpi","DPI",96,30,1200), ("width","عرض بوم mm",300,20,2000), ("height","ارتفاع بوم mm",300,20,2000),
                ("repeat","فاصله تکرارها mm",0,0,100), ("group","فاصله بین مجموعه‌ها mm",0,0,100),
                ("offset","حاشیه امن هندسی mm",5,0,50), ("margin","حاشیه لبه بوم mm",5,5,100), ("seconds","زمان هر بوم (ثانیه)",20,1,600)):
            s = self.spin[k] = QDoubleSpinBox(); s.setRange(lo, hi); s.setValue(val); form.addRow(label, s)
        for k in ("dpi","width","height","repeat","group","offset","margin"): self.spin[k].valueChanged.connect(self.changed)
        self.step90 = QCheckBox("فقط چرخش ۹۰ درجه"); self.invert = QCheckBox("معکوس‌کردن خروجی")
        self.run = QPushButton("چیدمان خودکار"); self.run.clicked.connect(self.start)
        self.join = QComboBox(); self.join.addItem("گوشه گرد", "round"); self.join.addItem("گوشه تیز", "square")
        self.join.currentIndexChanged.connect(self.changed); self.step90.toggled.connect(self.changed)
        for w in (self.join, self.step90, self.invert, self.run): v.addWidget(w)
        dock = QDockWidget("ابزارها"); dock.setWidget(side); side.setMinimumWidth(360); self.addDockWidget(Qt.RightDockWidgetArea, dock)
        self.scene = QGraphicsScene(); self.view = View(self.scene); self.tabs = QTabBar(); self.tabs.setExpanding(False); self.tabs.setUsesScrollButtons(True)
        self.tabs.currentChanged.connect(self.select_sheet); self.tabs.tabBarDoubleClicked.connect(self.rename)
        head = QHBoxLayout(); head.addWidget(self.tabs, 1)
        for text, fn in (("+", self.add_sheet), ("حذف بوم", self.delete_sheet)):
            b = QPushButton(text); b.clicked.connect(fn); head.addWidget(b)
        self.info = QLabel(); self.info.setWordWrap(True)
        central = QWidget(); box = QVBoxLayout(central); box.addLayout(head); box.addWidget(self.view, 1); box.addWidget(self.info)
        self.view.setBackgroundBrush(QColor("#808890")); self.setCentralWidget(central)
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
        for s in self.sheets: s["placements"] = [p for p in s["placements"] if p.code != code]
        self.missed.pop(code, None); self.undo_.clear(); self.redo_.clear(); self.draw()
    @property
    def placed(self): return self.sheets[self.cur]["placements"]
    @placed.setter
    def placed(self, value): self.sheets[self.cur]["placements"] = value
    def has_layout(self): return any(s["placements"] for s in self.sheets)
    def snap(self): return [dict(name=s["name"], placements=list(s["placements"])) for s in self.sheets], self.cur
    def restore(self, state): self.sheets, self.cur = state; self.draw()
    def remember(self): self.undo_.append(self.snap()); self.redo_.clear()
    def changed(self):
        redo = self.has_layout() or self.again.isActive()
        for s in self.sheets: s["placements"] = []
        self.undo_.clear(); self.redo_.clear(); self.missed = {}; self.sizes(); self.draw()
        if redo: self.again.start(1200)       # recompute every sheet once typing stops
    def commit(self, new):
        self.remember(); self.placed = new; self.draw()
    def history(self, src, dst):
        if src: dst.append(self.snap()); self.restore(src.pop())
    def select_sheet(self, i):
        if 0 <= i < len(self.sheets): self.cur = i; self.draw(); self.fit()
    def add_sheet(self):
        self.remember(); self.sheets.append(new_sheet(len(self.sheets)+1)); self.cur = len(self.sheets)-1; self.draw()
    def delete_sheet(self):
        if len(self.sheets) == 1: return self.error("حداقل یک بوم لازم است.")
        if self.placed and QMessageBox.question(self, "حذف بوم", f"{len(self.placed)} مجموعه از چیدمان حذف می‌شود (با Undo برمی‌گردد). ادامه؟") != QMessageBox.Yes: return
        self.remember(); del self.sheets[self.cur]; self.cur = min(self.cur, len(self.sheets)-1); self.draw()
    def rename(self, i):
        if i < 0: return
        name, ok = QInputDialog.getText(self, "نام بوم", "نام:", text=self.sheets[i]["name"])
        if ok and name.strip(): self.remember(); self.sheets[i]["name"] = name.strip(); self.draw()
    def transfer(self):
        sel = [it.i for it in self.scene.selectedItems() if isinstance(it, Item)]
        others = [f"{i+1}: {s['name']}" for i, s in enumerate(self.sheets) if i != self.cur]
        if not sel or not others: return self.error("یک مجموعه را انتخاب کنید و حداقل دو بوم داشته باشید.")
        name, ok = QInputDialog.getItem(self, "انتقال", "بوم مقصد:", others, 0, False)
        if not ok: return
        self.remember(); target = int(name.split(":")[0]) - 1
        self.sheets[target]["placements"] = self.sheets[target]["placements"] + [self.placed[i] for i in sel]
        self.placed = [p for i, p in enumerate(self.placed) if i not in sel]; self.draw()
    def group(self, code, angle, count):
        return build_group(self.masks[code], count, angle, self.val("repeat"), self.val("offset"), self.val("dpi"), self.join.currentData())[0]
    def options(self):
        return dict(width_mm=self.val("width"), height_mm=self.val("height"), dpi=self.val("dpi"), repeat_mm=self.val("repeat"),
                    group_mm=self.val("group"), offset_mm=self.val("offset"), join=self.join.currentData())
    def bad(self): return conflicts(self.masks, self.placed, **self.options())
    def image(self):
        return render(self.masks, self.placed, self.val("width"), self.val("height"), self.val("dpi"), offset_mm=self.val("offset"), repeat_mm=self.val("repeat"), invert=self.invert.isChecked(), join=self.join.currentData())
    def draw(self, select=()):
        self.scene.clear(); img = self.image(); self.scene.addPixmap(pix(img)); bad = self.bad()
        for i, p in enumerate(self.placed):
            m = self.group(p.code, p.angle, p.count); it = Item(self, i, m); it.setPos(p.x, p.y); self.scene.addItem(it)
            it.setSelected(i in select)
            if i in bad:
                red = self.scene.addRect(0, 0, m.shape[1], m.shape[0], QColor("red")); red.setPos(p.x, p.y)
        h, w = img.shape; pen = QPen(QColor("#d00000"), 2); pen.setCosmetic(True)
        self.scene.addRect(0, 0, w, h, pen).setZValue(10)
        dash = QPen(QColor("#1e78ff"), 1, Qt.DashLine); dash.setCosmetic(True)
        f = mm_to_px(self.val("margin"), self.val("dpi")); self.scene.addRect(f, f, w-2*f, h-2*f, dash).setZValue(10)
        self.scene.setSceneRect(-30, -30, w+60, h+60)
        self.tabs.blockSignals(True)
        while self.tabs.count(): self.tabs.removeTab(0)
        for s in self.sheets: self.tabs.addTab(f"{s['name']} ({len(s['placements'])})")
        self.tabs.setCurrentIndex(self.cur); self.tabs.blockSignals(False)
        st = stats(img, self.placed, self.val("width"), self.val("height"), self.val("dpi"), self.invert.isChecked())
        used = st["scan_mm2"] + sum(self.masks[p.code].sum()*p.count for p in self.placed) * (25.4/self.val("dpi"))**2
        pct = 100*used/st["area_mm2"]
        state = "تداخل دارد" if bad else "خالی" if not self.placed else "معتبر"
        total = [p for s in self.sheets for p in s["placements"]]
        cm = "سانتی‌متر مربع"
        text = (f"بوم {self.cur+1} از {len(self.sheets)}: {self.sheets[self.cur]['name']} — وضعیت: {state}\n"
                f"مجموعه‌ها: {st['groups']}، قطعات: {st['parts']}، ابعاد (عرض در ارتفاع، میلی‌متر): {self.val('width'):g} در {self.val('height'):g}\n"
                f"مصرف‌شده: {used/100:.1f} {cm}، بهره‌وری: {pct:.1f}٪، پرت: {(st['area_mm2']-used)/100:.1f} {cm}\n"
                f"کل پروژه: {len(self.sheets)} بوم، {len(total)} مجموعه، {sum(p.count for p in total)} قطعه")
        if self.missed: text += " | جانشده: " + "، ".join(f"{c} ({why})" for c, why in self.missed.items())
        self.info.setText(text)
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
            self.remember(); self.placed = new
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
        self.again.stop()
        if self.worker: self.worker.event.set(); return
        counts = {c: n for c, n in self.counts().items() if n}
        if not counts: return self.error("ابزاری انتخاب نشده است.")
        self.seed += 1
        self.worker = Worker(dict(masks=dict(self.masks), counts=counts, margin_mm=self.val("margin"), seconds=self.val("seconds"),
            seed=self.seed, angles=tuple(range(0, 360, 90 if self.step90.isChecked() else 45)), **self.options()))
        self.worker.finished.connect(self.done); self.run.setText("توقف"); self.lock(False); self.worker.start()
    def lock(self, on):
        for x in (self.centralWidget(), self.table, self.join, self.step90, *self.spin.values(), *self.findChildren(QToolBar)): x.setEnabled(on)
    def done(self):
        w, self.worker = self.worker, None; self.run.setText("چیدمان خودکار"); self.lock(True)
        if w.error: return self.error(w.error)
        sheets, missed = w.result; self.remember()
        for new, old in zip(sheets, self.sheets): new["name"] = old["name"]
        self.sheets, self.cur, self.missed = sheets, 0, missed; self.draw(); self.fit()
        if missed: self.error("جا نشد:\n" + "\n".join(f"{c} ({self.counts()[c]} تایی): {why}" for c, why in missed.items()))
    def export_one(self): self.export([self.cur])
    def export_all(self): self.export(list(range(len(self.sheets))))
    def export(self, indexes):
        if not self.has_layout(): return self.error("چیدمانی وجود ندارد.")
        folder = QFileDialog.getExistingDirectory(self, "پوشه خروجی")
        if not folder: return
        names = [f"Laser_Sheet_{i+1:02d}.png" for i in indexes]
        targets = {(pathlib.Path(folder)/n).resolve() for n in names}
        if targets & {pathlib.Path(f).resolve() for f in self.files.values()}: return self.error("روی فایل منبع ذخیره نمی‌شود.")
        msg = f"{len(self.sheets)} بوم؛ {len(names)} فایل PNG ساخته می‌شود."
        if any(t.exists() for t in targets): msg += " فایل‌های هم‌نام بازنویسی می‌شوند."
        if self.missed: msg += f" توجه: {len(self.missed)} مجموعه جا نشده است."
        if QMessageBox.question(self, "خروجی", msg + " ادامه؟") != QMessageBox.Yes: return
        res = export_sheets(self.masks, self.sheets, folder, indexes, invert=self.invert.isChecked(), **self.options())
        QMessageBox.information(self, "نتیجه", "\n".join(f"{n}: {'خطا: '+e if e else 'ذخیره شد'}" for n, e in res))
    def save(self):
        path = QFileDialog.getSaveFileName(self, "ذخیره", "", "Project (*.json)")[0]
        if not path: return
        s = {k: x.value() for k, x in self.spin.items()} | dict(step90=self.step90.isChecked(), invert=self.invert.isChecked(), join=self.join.currentData(), missed=self.missed)
        save_project(path, s, {c: dict(file=self.files[c], count=n) for c, n in self.counts().items()}, self.sheets)
    def new(self):
        self.again.stop(); self.sheets, self.cur, self.missed = [new_sheet(1)], 0, {}; self.files.clear(); self.masks.clear(); self.undo_.clear(); self.redo_.clear(); self.table.setRowCount(0); self.draw()
    def open(self):
        path = QFileDialog.getOpenFileName(self, "بازکردن", "", "Project (*.json)")[0]
        if not path: return
        try:
            s, tools, sheets = load_project(path)
            masks = {c: load_mask(t["file"]) for c, t in tools.items()}
        except Exception as e: logging.exception("open"); return self.error(str(e))
        self.new()
        for k, x in self.spin.items(): x.setValue(s.get(k, x.value()))
        self.join.setCurrentIndex(max(0, self.join.findData(s.get("join", "round"))))
        self.step90.setChecked(s["step90"]); self.invert.setChecked(s["invert"] and any(x["placements"] for x in sheets))
        for r, (c, t) in enumerate(tools.items()):
            self.add([t["file"]], [c]); self.table.cellWidget(r, 2).setValue(t["count"])
        self.files = {c: t["file"] for c, t in tools.items()}; self.masks = masks; self.sheets, self.cur, self.missed = sheets, 0, s.get("missed", {})
        self.again.stop(); self.undo_.clear(); self.redo_.clear(); self.draw(); self.fit()

if __name__ == "__main__":
    logging.basicConfig(filename=pathlib.Path.home()/"laser_nesting.log", level=logging.INFO)
    app = QApplication(sys.argv); app.setLayoutDirection(Qt.RightToLeft)
    w = Main(); w.invert.toggled.connect(lambda _: w.draw()); w.show(); sys.exit(app.exec())
