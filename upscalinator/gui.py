"""Hauptfenster von Upscalinator."""
import copy
import glob
import json
import os
import sys
import time

import numpy as np
from PySide6.QtCore import QEvent, QObject, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QActionGroup, QDesktopServices, QIcon, QImage, QKeySequence, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog,
                               QFrame, QHBoxLayout, QInputDialog, QLabel, QListWidget, QListWidgetItem, QMainWindow, QMenu, QMessageBox,
                               QProgressBar, QPlainTextEdit, QPushButton, QScrollArea, QSlider, QSpinBox, QSplitter, QToolButton, QVBoxLayout, QWidget)

from . import APP, __version__, i18n, imgio
from .canvas import Canvas
from .i18n import tr
from .link import Link
from .settings import DEFAULTS, EXPORT, clean, clean_export, target_size

PROJECT = "https://github.com/NatorWorks/Upscalinator"
DONATE = "https://www.paypal.me/saschapape"
HERE = os.path.dirname(os.path.abspath(__file__))
CFG = os.path.join((os.environ.get("APPDATA") if sys.platform == "win32" else os.environ.get("XDG_CONFIG_HOME")) or os.path.expanduser("~/.config"), "upscalinator")
AI_KEYS = [k for k in DEFAULTS if k.startswith(("nr_", "sh_", "up_", "face_"))]
COLOR = ("exposure", "contrast", "highlights", "shadows", "whites", "blacks", "temp", "tint", "saturation", "vibrance",
         "clarity", "gamma", "grain", "grain_size")

QSS = """
* { font-size: 13px; color: #e4e7ec; }
QMainWindow, QDialog, QMessageBox { background: #171a1f; }
QWidget#panel, QWidget#panelbody, QScrollArea { background: #1b1e24; border: none; }
QWidget#bar { background: #1b1e24; border-bottom: 1px solid #0d0f12; }
QFrame#card { background: #23272f; border-radius: 8px; }
QFrame#card QLabel, QFrame#card QCheckBox { background: transparent; }
QLabel#head { font-weight: 600; font-size: 14px; }
QLabel#dim { color: #98a1af; font-size: 12px; }
QLabel#auto { color: #ff9a3c; font-size: 12px; }
QPushButton, QToolButton { background: #2d323c; border: 1px solid #39404c; border-radius: 6px; padding: 6px 12px; }
QPushButton:hover, QToolButton:hover { background: #38404c; }
QPushButton:checked, QToolButton:checked { background: #4a3520; border-color: #ff9a3c; color: #ffc48d; }
QPushButton:disabled, QToolButton:disabled { color: #636b78; background: #242831; border-color: #2b303a; }
QPushButton:focus, QToolButton:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus { border-color: #ff9a3c; }
QPushButton#go { background: #ff9a3c; color: #1d1206; font-weight: 700; border: none; padding: 10px; }
QPushButton#go * { color: #1d1206; }
QPushButton#go:hover { background: #ffb066; }
QPushButton#go:disabled { background: #57432e; color: #a08a74; }
QToolButton#fold { background: transparent; border: none; padding: 2px; }
QToolButton::menu-indicator { image: none; }
QComboBox, QSpinBox, QDoubleSpinBox { background: #15181d; border: 1px solid #39404c; border-radius: 5px; padding: 4px 7px; min-height: 20px; }
QComboBox QAbstractItemView, QMenu { background: #23272f; border: 1px solid #39404c; selection-background-color: #4a3520; }
QMenu::item { padding: 6px 24px 6px 14px; } QMenu::item:selected { background: #4a3520; }
QMenuBar { background: #171a1f; } QWidget#appname, QWidget#appname QLabel { background: transparent; font-weight: 600; } QMenuBar::item { padding: 5px 10px; } QMenuBar::item:selected { background: #2d323c; }
QSlider { min-height: 20px; background: transparent; }
QSlider::groove:horizontal { height: 4px; background: #3a414d; border-radius: 2px; }
QSlider::handle:horizontal { width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; background: #dfe3ea; }
QSlider::handle:horizontal:hover, QSlider::handle:horizontal:focus { background: #ff9a3c; }
QSlider::handle:horizontal:disabled { background: #555d6a; }
QPlainTextEdit { background: #14161a; border: none; }
QListWidget { background: #14161a; border: none; border-top: 1px solid #0d0f12; }
QListWidget::item { border-radius: 6px; padding: 3px; } QListWidget::item:selected { background: #4a3520; }
QProgressBar { background: #15181d; border: none; border-radius: 4px; height: 8px; text-align: center; }
QProgressBar::chunk { background: #ff9a3c; border-radius: 4px; }
QScrollBar:vertical { background: transparent; width: 10px; } QScrollBar:horizontal { background: transparent; height: 10px; }
QScrollBar::handle { background: #3d4450; border-radius: 4px; min-height: 30px; min-width: 30px; }
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page { background: none; border: none; width: 0; height: 0; }
QToolTip { background: #2d323c; color: #e4e7ec; border: 1px solid #4a5260; padding: 4px; }
QSplitter::handle { background: #0d0f12; }
QCheckBox::indicator { width: 34px; height: 18px; image: url("%s/toggle-off.svg"); }
QCheckBox::indicator:checked { image: url("%s/toggle-on.svg"); }
QCheckBox:disabled, QFrame#card QLabel:disabled { color: #636b78; }
QCheckBox::indicator:disabled { image: url("%s/toggle-disabled.svg"); }
"""


class NoWheel(QObject):
    """Mausrad scrollt die Leiste und verstellt keine Regler."""

    def eventFilter(self, o, e):
        if e.type() == QEvent.Wheel and not o.hasFocus():
            e.ignore()
            return True
        return False


class Row(QWidget):
    """Beschrifteter Regler mit Zahlenfeld. Doppelklick auf den Namen setzt zurueck."""
    changed = Signal(float)

    def __init__(self, name, lo, hi, default, scale=100, dec=0, suffix="", tip=""):
        super().__init__()
        self.default, self.k = default, scale
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 2, 0, 2)
        v.setSpacing(1)
        h = QHBoxLayout()
        self.lab = QLabel(name)
        self.lab.setToolTip((tip + "\n" if tip else "") + tr("Doppelklick: zurücksetzen", "Double-click: reset"))
        self.lab.mouseDoubleClickEvent = lambda e: self._user(self.default)
        self.box = QDoubleSpinBox(decimals=dec, minimum=lo * scale, maximum=hi * scale, suffix=suffix, singleStep=10 ** -dec if dec else 1)
        self.box.setButtonSymbols(QDoubleSpinBox.NoButtons)
        self.box.setFixedWidth(68)
        self.box.setAlignment(Qt.AlignRight)
        self.box.setKeyboardTracking(False)
        self.box.setAccessibleName(name)
        h.addWidget(self.lab, 1)
        h.addWidget(self.box)
        self.sl = QSlider(Qt.Horizontal, minimum=round(lo * 1000), maximum=round(hi * 1000), singleStep=max(1, round((hi - lo) * 10)),
                          pageStep=max(1, round((hi - lo) * 100)))
        self.sl.setAccessibleName(name)
        self.sl.installEventFilter(FILTER)
        self.box.installEventFilter(FILTER)
        v.addLayout(h)
        v.addWidget(self.sl)
        self.sl.valueChanged.connect(lambda x: self._user(x / 1000))
        self.box.valueChanged.connect(lambda x: self._user(x / self.k))
        self.set(default)

    def _user(self, v):
        self.set(v)
        self.changed.emit(v)

    def set(self, v):
        for w, x in ((self.sl, round(v * 1000)), (self.box, v * self.k)):
            w.blockSignals(True)
            w.setValue(x)
            w.blockSignals(False)


class Card(QFrame):
    """Einklappbarer Abschnitt, optional mit Schalter."""
    toggled = Signal(bool)

    def __init__(self, title, switch=False, opened=False):
        super().__init__(objectName="card")
        v = QVBoxLayout(self)
        v.setContentsMargins(12, 9, 12, 10)
        h = QHBoxLayout()
        self.arrow = QToolButton(objectName="fold", arrowType=Qt.DownArrow)
        self.arrow.setAccessibleName(title)
        t = QLabel(title, objectName="head")
        t.mousePressEvent = lambda e: self.open(not self.body.isVisibleTo(self))
        self.note = QLabel("", objectName="auto")
        h.addWidget(self.arrow)
        h.addWidget(t)
        h.addWidget(self.note)
        h.addStretch(1)
        self.sw = None
        if switch:
            self.sw = QCheckBox()
            self.sw.setAccessibleName(title)
            self.sw.toggled.connect(self._sw)
            h.addWidget(self.sw)
        self.body = QWidget()
        self.body.setStyleSheet("QWidget#cb{background:transparent}")
        self.body.setObjectName("cb")
        self.lay = QVBoxLayout(self.body)
        self.lay.setContentsMargins(4, 4, 4, 0)
        self.lay.setSpacing(5)
        v.addLayout(h)
        v.addWidget(self.body)
        self.arrow.clicked.connect(lambda: self.open(not self.body.isVisibleTo(self)))
        self.open(opened)

    def _sw(self, on):
        if on:
            self.open(True)
        self.toggled.emit(on)

    def open(self, on):
        self.body.setVisible(on)
        self.arrow.setArrowType(Qt.DownArrow if on else Qt.RightArrow)

    def add(self, w):
        self.lay.addWidget(w) if isinstance(w, QWidget) else self.lay.addLayout(w)
        return w


class Item:
    def __init__(self, path, settings):
        self.path, self.s = path, settings
        self.rot, self.flip = 0, False
        self.patches, self.info, self.faces = [], None, []
        self.mask = self.note = self.light = None
        self.touched = False   # vom Benutzer eingestellt
        self.state = ""
        self.row = None


FILTER = None


class Main(QMainWindow):
    def __init__(self, cfg):
        super().__init__()
        global FILTER
        FILTER = NoWheel(self)
        self.cfg = cfg
        self.items, self.cur, self.img = [], None, None
        self.focus = None
        self.speed = {}        # Pixel je Sekunde je Modell, bestimmt die Vorschaugroesse
        self.batch, self.batch_total, self.export_id = [], 0, None
        self.req = {}
        self.reserved = set()
        self.presets = cfg.get("presets", {})
        self.ex = clean_export(cfg.get("export"))
        self.building = True
        self.setWindowTitle(APP)
        self.resize(1440, 900)
        if cfg.get("cpu_only_v") != __version__:  # nach einem Update neu versuchen
            cfg.update(cpu_only=[], cpu_only_v=__version__)
        self.link = Link(cfg.get("device", "auto"), cfg.get("tile", 0), [n for n in cfg.get("cpu_only", []) if n in self.NETS])
        self.link.message.connect(self.on_msg)
        self.link.crashed.connect(self.on_crash)
        self.build()
        self.building = False
        self.preview_timer = QTimer(self, singleShot=True, interval=350)
        self.preview_timer.timeout.connect(self.ask_preview)
        self.sync()
        self.req[self.link.ask("info")] = None

    # ---- Aufbau ---------------------------------------------------------------
    def build(self):
        self.canvas = Canvas()
        c = self.canvas
        c.viewChanged.connect(self.view_changed)
        c.dropped.connect(self.add)
        c.maskPainted.connect(self.mask_painted)
        c.faceToggled.connect(self.toggle_face)
        c.focusAt.connect(self.set_focus)
        c.cropChanged.connect(lambda _: self.crop_changed())

        bar = QWidget(objectName="bar")
        b = QHBoxLayout(bar)
        b.setContentsMargins(10, 7, 10, 7)
        b.setSpacing(6)

        def btn(text, slot, tip="", check=False):
            w = QPushButton(text)
            w.setToolTip(tip or text)
            w.setCheckable(check)
            w.clicked.connect(slot)
            b.addWidget(w)
            return w
        btn(tr("Öffnen", "Open"), self.open_files, tr("Bilder öffnen (Strg+O)", "Open images (Ctrl+O)"))
        btn(tr("Ordner", "Folder"), self.open_folder, tr("Ganzen Ordner für die Stapelverarbeitung laden", "Load a whole folder for batch processing"))
        b.addSpacing(14)
        self.modes = QButtonGroup(self)
        for m, t, k in (("split", tr("Vergleich", "Compare"), "V"), ("after", tr("Nachher", "After"), "N"), ("before", tr("Vorher", "Before"), "O")):
            w = btn(t, lambda _=0, m=m: self.set_mode(m), f"{t} ({k})", True)
            w.setShortcut(k)
            w.setProperty("mode", m)
            self.modes.addButton(w)
        self.modes.buttons()[0].setChecked(True)
        b.addSpacing(14)
        self.b_erase = btn(tr("Objekt entfernen", "Remove object"), lambda: self.set_tool("erase"), tr("Störendes übermalen, die KI füllt die Stelle", "Paint over distractions, AI fills the area"), True)
        self.b_crop = btn(tr("Zuschneiden", "Crop"), lambda: self.set_tool("crop"), "", True)
        w = btn("⟲", lambda: self.rotate(-1), tr("Nach links drehen", "Rotate left"))
        w.setAccessibleName(tr("Nach links drehen", "Rotate left"))
        w = btn("⟳", lambda: self.rotate(1), tr("Nach rechts drehen", "Rotate right"))
        w.setAccessibleName(tr("Nach rechts drehen", "Rotate right"))
        w = btn("⇋", self.mirror, tr("Spiegeln", "Mirror"))
        w.setAccessibleName(tr("Spiegeln", "Mirror"))
        b.addStretch(1)
        self.zl = QLabel("", objectName="dim")
        b.addWidget(self.zl)
        btn(tr("Einpassen", "Fit"), self.canvas.fit_view, tr("Ganzes Bild zeigen (F)", "Show whole image (F)")).setShortcut("F")
        btn("100 %", lambda: self.canvas.set_zoom(1 / self.canvas.devicePixelRatioF()), tr("Originalgröße (1)", "Actual size (1)")).setShortcut("1")
        cup = QToolButton()
        cup.setIcon(QIcon(os.path.join(HERE, "assets", "coffee.svg")))
        cup.setIconSize(QSize(20, 20))
        cup.setToolTip(tr("Kaffee spendieren (PayPal)", "Buy me a coffee (PayPal)"))
        cup.setAccessibleName(cup.toolTip())
        cup.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(DONATE)))
        b.addWidget(cup)

        # Werkzeugleiste (nur bei aktivem Werkzeug)
        self.tb = QWidget(objectName="bar")
        self.tl = QHBoxLayout(self.tb)
        self.tl.setContentsMargins(10, 6, 10, 6)
        self.tb.hide()

        self.film = QListWidget(viewMode=QListWidget.IconMode, flow=QListWidget.LeftToRight, movement=QListWidget.Static, wrapping=False)
        self.film.setIconSize(QSize(104, 74))
        self.film.setGridSize(QSize(122, 108))
        self.film.setFixedHeight(126)
        self.film.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.film.setTextElideMode(Qt.ElideMiddle)
        self.film.currentRowChanged.connect(self.select)
        self.film.setContextMenuPolicy(Qt.CustomContextMenu)
        self.film.customContextMenuRequested.connect(self.film_menu)
        self.film.hide()

        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(0)
        for w in (bar, self.tb):
            lv.addWidget(w)
        lv.addWidget(self.canvas, 1)
        lv.addWidget(self.film)

        sp = QSplitter()
        sp.addWidget(left)
        sp.addWidget(self.panel())
        sp.setStretchFactor(0, 1)
        sp.setCollapsible(0, False)
        sp.setCollapsible(1, False)
        sp.setHandleWidth(1)
        sp.setSizes([1060, 380])
        self.setCentralWidget(sp)
        self.menus()

    def menus(self):
        m = self.menuBar()
        # Symbol und Name links neben dem Menü
        w = QWidget(m)
        w.setObjectName("appname")
        row = QHBoxLayout(w)
        row.setContentsMargins(8, 0, 8, 0)
        row.setSpacing(7)
        logo = QLabel()
        logo.setPixmap(QIcon(os.path.join(HERE, "assets", "upscalinator.svg")).pixmap(QSize(20, 20), self.devicePixelRatioF()))
        row.addWidget(logo)
        row.addWidget(QLabel(APP))
        m.setCornerWidget(w, Qt.TopLeftCorner)

        def act(menu, text, slot, key=None, check=None):
            a = QAction(text, self)
            if key:
                a.setShortcut(QKeySequence(key))
            if check is not None:
                a.setCheckable(True)
                a.setChecked(check)
            a.triggered.connect(slot)
            menu.addAction(a)
            return a
        f = m.addMenu(tr("&Datei", "&File"))
        act(f, tr("Bilder öffnen …", "Open images …"), self.open_files, "Ctrl+O")
        act(f, tr("Ordner öffnen …", "Open folder …"), self.open_folder, "Ctrl+Shift+O")
        f.addSeparator()
        act(f, tr("Dieses Bild exportieren", "Export this image"), lambda: self.export(False), "Ctrl+E")
        act(f, tr("Alle Bilder exportieren", "Export all images"), lambda: self.export(True), "Ctrl+Shift+E")
        f.addSeparator()
        act(f, tr("Aus der Liste entfernen", "Remove from list"), self.remove, "Del")
        act(f, tr("Beenden", "Quit"), self.close, "Ctrl+Q")
        e = m.addMenu(tr("&Bearbeiten", "&Edit"))
        act(e, tr("Letzte Retusche rückgängig", "Undo last retouch"), self.undo, "Ctrl+Z")
        act(e, tr("Alle Einstellungen zurücksetzen", "Reset all settings"), self.reset, "Ctrl+R")
        act(e, tr("Einstellungen auf alle Bilder übertragen", "Apply settings to all images"), self.apply_all, "Ctrl+Shift+A")
        act(e, tr("Staub und Kratzer suchen", "Find dust and scratches"), self.dust, "Ctrl+D")
        p = self.pmenu = m.addMenu(tr("&Presets", "&Presets"))
        p.aboutToShow.connect(self.fill_presets)
        o = m.addMenu(tr("&Optionen", "&Options"))
        self.gpu_menu = o.addMenu(tr("Rechnen auf", "Compute on"))
        self.fill_gpus([])
        t = o.addMenu(tr("Kachelgröße (Grafikspeicher)", "Tile size (video memory)"))
        g = QActionGroup(self)
        for v, n in ((0, tr("Automatisch", "Automatic")), (64, "64"), (128, "128"), (192, "192"), (256, "256"), (384, "384"), (512, "512")):
            g.addAction(act(t, n, lambda _=0, v=v: self.set_engine(tile=v), check=self.cfg.get("tile", 0) == v))
        act(o, tr("Autopilot beim Öffnen anwenden", "Run Autopilot on open"), lambda on: self.cfg.update(auto_open=on), check=self.cfg.get("auto_open", True))
        s = o.addMenu(tr("Sprache", "Language"))
        g2 = QActionGroup(self)
        for v, n in (("de", "Deutsch"), ("en", "English")):
            g2.addAction(act(s, n, lambda _=0, v=v: self.set_lang(v), check=i18n.LANG == v))
        h = m.addMenu(tr("&Hilfe", "&Help"))
        act(h, tr("Kurzanleitung", "Quick guide"), self.help, "F1")
        act(h, tr("Kaffee spendieren …", "Buy me a coffee …"), lambda: QDesktopServices.openUrl(QUrl(DONATE)))
        act(h, tr("Projektseite und neue Versionen …", "Project page and new versions …"), lambda: QDesktopServices.openUrl(QUrl(PROJECT)))
        act(h, tr("Lizenzen", "Licences"), self.licences)
        act(h, tr("Über Upscalinator", "About Upscalinator"), self.about)

    def combo(self, key, opts, card, label=None):
        h = QHBoxLayout()
        if label:
            h.addWidget(QLabel(label))
        w = QComboBox(sizeAdjustPolicy=QComboBox.AdjustToMinimumContentsLengthWithIcon, minimumContentsLength=8)
        w.setAccessibleName(label or key)
        w.installEventFilter(FILTER)
        for v, n in opts:
            w.addItem(n, v)
        w.currentIndexChanged.connect(lambda _: self.change(key, w.currentData()))
        h.addWidget(w, 1)
        card.add(h)
        self.w[key] = w
        return w

    def row(self, key, name, lo, hi, card, scale=100, dec=0, suffix="", tip=""):
        w = Row(name, lo, hi, float(DEFAULTS[key]), scale, dec, suffix, tip)
        w.changed.connect(lambda v: self.change(key, type(DEFAULTS[key])(v)))
        card.add(w)
        self.w[key] = w
        return w

    def check(self, key, name, card):
        w = QCheckBox(name)
        w.toggled.connect(lambda v: self.change(key, v))
        card.add(w)
        self.w[key] = w
        return w

    def panel(self):
        self.w, self.cards = {}, {}
        side = QWidget(objectName="panel")
        side.setMinimumWidth(372)
        side.setMaximumWidth(460)
        out = QVBoxLayout(side)
        out.setContentsMargins(0, 0, 0, 0)
        out.setSpacing(0)
        sc = QScrollArea(widgetResizable=True)
        sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        body = QWidget(objectName="panelbody")
        L = QVBoxLayout(body)
        L.setContentsMargins(10, 10, 10, 10)
        L.setSpacing(8)
        sc.setWidget(body)
        out.addWidget(sc, 1)

        # Autopilot
        c = Card(tr("Autopilot", "Autopilot"), opened=True)
        self.find = QLabel(tr("Öffne ein Bild – die KI misst Rauschen, Schärfe und Gesichter.", "Open an image – AI measures noise, sharpness and faces."), objectName="dim")
        self.find.setWordWrap(True)
        c.add(self.find)
        self.b_auto = QPushButton(tr("Autopilot anwenden", "Apply Autopilot"))
        self.b_auto.clicked.connect(lambda: self.apply_auto(True))
        c.add(self.b_auto)
        L.addWidget(c)

        # Hochskalieren
        c = self.cards["up"] = Card(tr("Hochskalieren", "Upscale"), opened=True)
        self.combo("up_model", [("foto", tr("Echtfoto – natürlich, detailtreu", "Real photo – natural, faithful")),
                                ("detail", tr("Mehr Details – Haut, Haare, Muster", "More detail – skin, hair, patterns")),
                                ("kunst", tr("Kunst & Anime – glatte Linien", "Art & anime – smooth lines")),
                                ("schnell", tr("Schnell – für große Mengen", "Fast – for large batches")),
                                ("none", tr("Ohne KI – nur Größe ändern", "No AI – resize only"))], c)
        self.combo("up_mode", [("x1", tr("1× – nur verbessern", "1× – enhance only")), ("x2", "2×"), ("x4", "4×"), ("x8", "8×"),
                               ("custom", tr("Eigener Faktor", "Custom factor")), ("1k", "1K (1024 px)"), ("2k", "2K (2048 px)"), ("4k", "4K (4096 px)"), ("8k", "8K (8192 px)")],
                   c, tr("Größe", "Size"))
        self.row("up_factor", tr("Faktor", "Factor"), 1, 8, c, 1, 2, "×")
        self.row("up_strength", tr("KI-Stärke", "AI strength"), 0, 1, c)
        self.check("up_two_pass", tr("Doppelter Durchgang", "2-pass processing"), c)
        self.l_size = c.add(QLabel("", objectName="dim"))
        L.addWidget(c)

        # Entrauschen
        c = self.cards["nr"] = Card(tr("Entrauschen", "Denoise"), True)
        c.toggled.connect(lambda v: self.change("nr_on", v))
        self.combo("nr_mode", [("normal", tr("Normal", "Normal")), ("strong", tr("Stark", "Strong")), ("extreme", tr("Extrem", "Extreme"))], c, tr("Modell", "Model"))
        self.row("nr_strength", tr("Stärke", "Strength"), 0, 1, c)
        self.row("nr_detail", tr("Feinstruktur zurückholen", "Recover original detail"), 0, 1, c)
        self.combo("nr_target", self.targets(), c, tr("Bereich", "Area"))
        L.addWidget(c)

        # Schaerfen
        c = self.cards["sh"] = Card(tr("Unschärfe entfernen", "Remove blur"), True)
        c.toggled.connect(lambda v: self.change("sh_on", v))
        self.combo("sh_mode", [("lens", tr("Linse / Fehlfokus", "Lens / missed focus")), ("motion", tr("Verwackelt / Bewegung", "Shake / motion")), ("strong", tr("Stark (beides)", "Strong (both)"))], c, tr("Modell", "Model"))
        self.row("sh_amount", tr("Grad der Unschärfe", "Amount of blur"), 0, 1, c, tip=tr("Wie unscharf ist das Original?", "How blurry is the original?"))
        self.row("sh_strength", tr("Stärke", "Strength"), 0, 1, c)
        self.combo("sh_target", self.targets(), c, tr("Bereich", "Area"))
        self.b_subj = QPushButton(tr("Motivmaske ansehen und bearbeiten", "View and edit subject mask"))
        self.b_subj.setCheckable(True)
        self.b_subj.clicked.connect(lambda: self.set_tool("subject"))
        c.add(self.b_subj)
        L.addWidget(c)

        # Gesichter
        c = self.cards["face"] = Card(tr("Gesichter wiederherstellen", "Recover faces"), True)
        c.toggled.connect(lambda v: self.change("face_on", v))
        self.combo("face_mode", [("fidelity", tr("Originaltreu", "Fidelity")), ("rebuild", tr("Neu aufbauen", "Rebuild"))], c, tr("Modus", "Mode"))
        self.combo("face_blend", [("gradient", tr("Weicher Verlauf", "Gradient overlay")), ("alpha", tr("Ganzes Gesichtsfeld", "Alpha overlay"))], c, tr("Übergang", "Blend"))
        self.row("face_strength", tr("Stärke", "Strength"), 0, 1, c)
        self.b_faces = QPushButton(tr("Gesichter auswählen", "Select faces"))
        self.b_faces.setCheckable(True)
        self.b_faces.toggled.connect(self.show_faces)
        c.add(self.b_faces)
        q = QLabel(tr("KI-Modell GFPGAN: Teile davon sind nur für nicht-kommerzielle Nutzung freigegeben (Hilfe → Lizenzen).",
                      "AI model GFPGAN: parts of it are licensed for non-commercial use only (Help → Licences)."), objectName="dim")
        q.setWordWrap(True)
        c.add(q)
        L.addWidget(c)
        self.has_faces = os.path.exists(os.path.join(HERE, "models", "gesicht.bin"))
        c.setVisible(self.has_faces)  # Modell ist aus Lizenzgruenden abtrennbar

        # Licht und Farbe
        c = self.cards["color"] = Card(tr("Licht und Farbe", "Light and colour"))
        h = QHBoxLayout()
        for t, f in ((tr("Automatisch", "Auto"), self.auto_color), (tr("Zurücksetzen", "Reset"), self.reset_color)):
            w = QPushButton(t)
            w.clicked.connect(f)
            h.addWidget(w)
        c.add(h)
        self.row("exposure", tr("Belichtung", "Exposure"), -3, 3, c, 1, 2, " EV")
        for k, n in (("contrast", tr("Kontrast", "Contrast")), ("highlights", tr("Lichter", "Highlights")), ("shadows", tr("Tiefen", "Shadows")),
                     ("whites", tr("Weiß", "Whites")), ("blacks", tr("Schwarz", "Blacks")), ("gamma", tr("Mitteltöne", "Midtones")),
                     ("temp", tr("Farbtemperatur", "Temperature")), ("tint", tr("Farbstich (Grün–Magenta)", "Tint (green–magenta)")),
                     ("saturation", tr("Sättigung", "Saturation")), ("vibrance", tr("Dynamik", "Vibrance")), ("clarity", tr("Klarheit", "Clarity"))):
            self.row(k, n, -1, 1, c)
        self.row("grain", tr("Filmkorn", "Film grain"), 0, 1, c)
        self.row("grain_size", tr("Korngröße", "Grain size"), .5, 4, c, 1, 1)
        L.addWidget(c)

        # HDR
        c = self.cards["hdr"] = Card(tr("SDR zu HDR (10 Bit)", "SDR to HDR (10-bit)"), True)
        c.toggled.connect(lambda v: self.change("hdr_on", v))
        self.row("hdr_peak", tr("Spitzenhelligkeit", "Peak brightness"), 400, 4000, c, 1, 0, " nit")
        self.row("hdr_strength", tr("Stärke", "Strength"), 0, 1, c)
        q = QLabel(tr("Wird als AVIF (10 Bit) oder PNG (16 Bit) in BT.2020/PQ gespeichert. Die HDR-Wirkung ist nur auf einem HDR-Bildschirm sichtbar.",
                      "Saved as AVIF (10-bit) or PNG (16-bit) in BT.2020/PQ. The HDR effect is only visible on an HDR display."), objectName="dim")
        q.setWordWrap(True)
        c.add(q)
        L.addWidget(c)

        # Export
        c = self.cards["ex"] = Card(tr("Ausgabe", "Output"), opened=True)
        self.e = {}

        def ecombo(key, label, opts):
            h = QHBoxLayout()
            h.addWidget(QLabel(label))
            w = QComboBox(sizeAdjustPolicy=QComboBox.AdjustToMinimumContentsLengthWithIcon, minimumContentsLength=8)
            w.setAccessibleName(label)
            w.installEventFilter(FILTER)
            for v, n in opts:
                w.addItem(n, v)
            w.setCurrentIndex(max(0, w.findData(self.ex[key])))
            w.currentIndexChanged.connect(lambda _: self.ex_change(key, w.currentData()))
            h.addWidget(w, 1)
            c.add(h)
            self.e[key] = w
        ecombo("format", tr("Format", "Format"), [("jpg", "JPEG"), ("png", "PNG"), ("tif", "TIFF"), ("webp", "WebP"), ("avif", "AVIF")])
        ecombo("bits", tr("Farbtiefe", "Bit depth"), [(8, "8 Bit"), (16, "16 Bit (PNG, TIFF)")])
        ecombo("space", tr("Farbraum", "Colour space"), [("srgb", "sRGB"), ("p3", "Display P3"), ("adobe", "Adobe RGB"), ("prophoto", "ProPhoto RGB")])
        h = QHBoxLayout()
        for k, n, lo, hi in (("quality", tr("Qualität", "Quality"), 1, 100), ("dpi", "DPI", 1, 2400)):
            h.addWidget(QLabel(n))
            w = QSpinBox(minimum=lo, maximum=hi, value=self.ex[k])
            w.setAccessibleName(n)
            w.installEventFilter(FILTER)
            w.valueChanged.connect(lambda v, k=k: self.ex_change(k, v))
            h.addWidget(w, 1)
            self.e[k] = w
        c.add(h)
        w = QCheckBox(tr("Aufnahmedaten (EXIF) übernehmen", "Keep photo data (EXIF)"))
        w.setChecked(self.ex["keep_exif"])
        w.toggled.connect(lambda v: self.ex_change("keep_exif", v))
        c.add(w)
        self.b_dir = QPushButton()
        self.b_dir.clicked.connect(self.pick_dir)
        c.add(self.b_dir)
        L.addWidget(c)
        L.addStretch(1)

        foot = QWidget(objectName="panel")
        F = QVBoxLayout(foot)
        F.setContentsMargins(12, 8, 12, 12)
        self.status = QLabel("", objectName="dim")
        self.status.setWordWrap(True)
        self.bar = QProgressBar(maximum=1000, textVisible=False)
        self.bar.hide()
        self.b_stop = QPushButton(tr("Abbrechen", "Cancel"))
        self.b_stop.clicked.connect(self.stop)
        self.b_stop.hide()
        h = QHBoxLayout()
        self.b_go = QPushButton(tr("Exportieren", "Export"), objectName="go")
        self.b_go.clicked.connect(lambda: self.export(False))
        self.b_all = QPushButton(tr("Alle exportieren", "Export all"))
        self.b_all.clicked.connect(lambda: self.export(True))
        h.addWidget(self.b_go, 2)
        h.addWidget(self.b_all, 1)
        self.dev = QLabel(tr("Grafikkarte wird geprüft …", "Checking graphics card …"), objectName="dim")
        for x in (self.status, self.bar, self.b_stop):
            F.addWidget(x)
        F.addLayout(h)
        F.addWidget(self.dev)
        out.addWidget(foot)
        self.dir_label()
        return side

    @staticmethod
    def targets():
        return [("all", tr("Ganzes Bild", "Whole image")), ("subject", tr("Nur Motiv", "Subject only")), ("background", tr("Nur Hintergrund", "Background only"))]

    # ---- Einstellungen ----------------------------------------------------------
    def change(self, key, v):
        if self.building or not self.cur:
            return
        if self.cur.s[key] == v:
            return
        self.cur.s[key] = v
        self.cur.touched = True
        self.mark_auto()
        self.after_change(key)

    def after_change(self, key=None):
        s = self.cur.s
        self.w["up_factor"].setVisible(s["up_mode"] == "custom")
        self.two_pass_state()
        self.w["up_strength"].setEnabled(s["up_model"] != "none")
        self.size_label()
        self.canvas.refresh()
        if key is None or key in AI_KEYS:
            self.schedule(True)
        if key == "hdr_on" and s["hdr_on"] and self.ex["format"] not in ("avif", "png"):
            self.e["format"].setCurrentIndex(self.e["format"].findData("avif"))

    def sync(self):
        """Regler auf das aktuelle Bild stellen."""
        self.building = True
        s = self.cur.s if self.cur else clean()
        for k, w in self.w.items():
            if isinstance(w, Row):
                w.set(float(s[k]))
            elif isinstance(w, QComboBox):
                w.setCurrentIndex(max(0, w.findData(s[k])))
            else:
                w.setChecked(s[k])
        for c, k in (("nr", "nr_on"), ("sh", "sh_on"), ("face", "face_on"), ("hdr", "hdr_on")):
            self.cards[c].sw.setChecked(s[k])
        self.building = False
        self.canvas.settings = s
        on = self.img is not None
        for w in (self.b_go, self.b_auto, self.b_erase, self.b_crop):
            w.setEnabled(on)
        for c in self.cards.values():
            c.setEnabled(on or c is self.cards["ex"])
        self.b_all.setEnabled(len(self.items) > 1)
        self.b_go.setEnabled(on and self.export_id is None)
        self.b_all.setText(tr("Alle", "All") + f" ({len(self.items)})" if len(self.items) > 1 else tr("Alle exportieren", "Export all"))
        self.w["up_factor"].setVisible(s["up_mode"] == "custom")
        self.two_pass_state()
        self.w["up_strength"].setEnabled(s["up_model"] != "none")
        self.size_label()
        self.mark_auto()

    def mark_auto(self):
        a = self.cur.info and self.cur.info.get("auto") if self.cur else None
        for c, ks in (("up", ("up_model", "up_mode")), ("nr", ("nr_on", "nr_mode", "nr_strength")), ("sh", ("sh_on", "sh_mode", "sh_amount")), ("face", ("face_on",))):
            hit = bool(a) and all(self.cur.s[k] == a[k] for k in ks if k in a) and (c == "up" or a.get(c + "_on"))
            self.cards[c].note.setText("Autopilot" if hit else "")

    def two_pass_state(self):
        on = self.img is not None and self.cur.s["up_model"] != "none" and self.cur.s["up_strength"] > 0
        w = self.w["up_two_pass"]
        w.setEnabled(on)
        w.setToolTip(tr("Die KI bearbeitet das Bild erst in Originalgröße und vergrößert es dann. Gründlicher, dauert etwa doppelt so lange.",
                        "AI first processes the image at original size, then upscales it. More thorough, takes about twice as long.") if on
                     else tr("Nur mit einem KI-Modell möglich.", "Requires an AI model."))

    def size_label(self):
        if not self.cur or self.img is None:
            self.l_size.setText("")
            return
        H, W = self.img.shape[:2]
        from .pipeline import crop_px
        _, _, w, h = crop_px(self.cur.s["crop"], W, H)
        tw, th, f = target_size(w, h, self.cur.s)
        self.l_size.setText(f"{w} × {h}  →  {tw} × {th} px  ·  {tw * th / 1e6:.1f} MP".replace(".", "," if i18n.LANG == "de" else "."))

    def ex_change(self, k, v):
        self.ex[k] = v
        if k == "format" and v not in ("avif", "png") and self.cur and self.cur.s["hdr_on"]:
            self.say(tr("HDR braucht AVIF oder PNG – es wird als AVIF gespeichert.", "HDR needs AVIF or PNG – it will be saved as AVIF."))

    def dir_label(self):
        d = self.ex["folder"]
        self.b_dir.setText(tr("Ziel: ", "To: ") + (self.fontMetrics().elidedText(d, Qt.ElideMiddle, 250) if d else tr("neben dem Original", "next to the original")))
        self.b_dir.setToolTip(d or tr("Zielordner wählen", "Choose destination"))

    def pick_dir(self):
        m = QMenu(self)
        a = m.addAction(tr("Neben dem Original speichern", "Save next to the original"))
        b = m.addAction(tr("Ordner wählen …", "Choose folder …"))
        r = m.exec(self.b_dir.mapToGlobal(self.b_dir.rect().bottomLeft()))
        if r is a:
            self.ex["folder"] = ""
        elif r is b:
            d = QFileDialog.getExistingDirectory(self, tr("Zielordner", "Destination"), self.ex["folder"] or os.path.expanduser("~"))
            if d:
                self.ex["folder"] = d
        self.dir_label()

    # ---- Bilder ---------------------------------------------------------------------
    def open_files(self):
        pat = " ".join("*" + e + " *" + e.upper() for e in imgio.EXTS)
        f, _ = QFileDialog.getOpenFileNames(self, tr("Bilder öffnen", "Open images"), self.cfg.get("last", os.path.expanduser("~")),
                                            tr("Bilder", "Images") + f" ({pat});;" + tr("Alle Dateien", "All files") + " (*)")
        if f:
            self.cfg["last"] = os.path.dirname(f[0])
            self.add(f)

    def open_folder(self):
        d = QFileDialog.getExistingDirectory(self, tr("Ordner öffnen", "Open folder"), self.cfg.get("last", os.path.expanduser("~")))
        if d:
            self.cfg["last"] = d
            self.add([d])

    def add(self, paths):
        new = []
        for p in paths:
            if os.path.isdir(p):
                new += [os.path.join(p, f) for f in sorted(os.listdir(p)) if f.lower().endswith(imgio.EXTS) and not f.startswith(".")]
            elif os.path.isfile(p):
                new.append(p)
        have = {i.path for i in self.items}
        new = [os.path.abspath(p) for p in new]
        new = [p for p in dict.fromkeys(new) if p not in have]
        if not new:
            if paths:
                self.say(tr("Keine neuen Bilder gefunden.", "No new images found."))
            return
        first = len(self.items)
        blank = QPixmap(104, 74)
        blank.fill(Qt.transparent)
        for p in new:
            it = Item(p, clean(self.cfg.get("start")))
            it.row = QListWidgetItem(QIcon(blank), os.path.basename(p))
            it.row.setToolTip(p)
            self.items.append(it)
            self.film.addItem(it.row)
        self.film.setVisible(True)
        self.film.setCurrentRow(first)
        for it in self.items[first:]:
            self.req[self.link.ask("thumb", path=it.path)] = it
        self.sync()

    def select(self, i):
        self.set_tool(None)
        self.preview_timer.stop()
        self.cur = self.items[i] if 0 <= i < len(self.items) else None
        self.img = None
        self.focus = None
        self.canvas.set_image(None)
        self.b_faces.setChecked(False)
        if self.cur:
            self.say(tr("Bild wird geladen …", "Loading image …"))
            self.req[self.link.ask("load", **self.key())] = self.tag()
            self.setWindowTitle(f"{os.path.basename(self.cur.path)} – {APP}")
        else:
            self.setWindowTitle(APP)
        self.findings()
        self.sync()

    def key(self, it=None):
        it = it or self.cur
        return dict(path=it.path, rot=it.rot, flip=it.flip, patches=it.patches)

    def tag(self):
        return self.cur, self.cur.rot, self.cur.flip

    @staticmethod
    def fresh(tag):
        """Bild der Anfrage - oder None, wenn es inzwischen gedreht wurde."""
        return tag[0] if tag and (tag[0].rot, tag[0].flip) == tag[1:] else None

    def remove(self):
        rows = sorted({self.film.row(x) for x in self.film.selectedItems()}, reverse=True)
        if not rows:
            return
        self.film.blockSignals(True)
        for r in rows:
            it = self.items.pop(r)
            self.batch = [b for b in self.batch if b is not it]
            self.film.takeItem(r)
        self.film.blockSignals(False)
        n = min(rows[-1], len(self.items) - 1)
        self.film.setCurrentRow(n)
        self.select(n)
        self.film.setVisible(bool(self.items))

    def film_menu(self, pos):
        if not self.film.selectedItems():
            return
        m = QMenu(self)
        m.addAction(tr("Einstellungen auf alle übertragen", "Apply settings to all"), self.apply_all)
        m.addAction(tr("Aus der Liste entfernen", "Remove from list"), self.remove)
        m.exec(self.film.mapToGlobal(pos))

    def rotate(self, d):
        if self.img is None or self.busy_export():
            return
        it = self.cur
        self.set_tool(None)
        H, W = self.img.shape[:2]

        def turn(a):
            return np.ascontiguousarray(np.rot90(a, -d))
        # Zuschnitt und Retuschen mitdrehen
        it.patches = [(H - y - p.shape[0], x, turn(p)) if d > 0 else (y, W - x - p.shape[1], turn(p)) for x, y, p in it.patches]
        if it.s["crop"]:
            x, y, w, h = it.s["crop"]
            it.s["crop"] = [1 - y - h, x, h, w] if d > 0 else [y, 1 - x - w, h, w]
        if it.flip:
            d = d  # Spiegelung wird zuerst angewandt, Drehung danach
        it.rot = (it.rot + d) % 4
        self.reload()

    def mirror(self):
        if self.img is None or self.busy_export():
            return
        it = self.cur
        self.set_tool(None)
        W = self.img.shape[1]
        it.patches = [(W - x - p.shape[1], y, np.ascontiguousarray(p[:, ::-1])) for x, y, p in it.patches]
        if it.s["crop"]:
            x, y, w, h = it.s["crop"]
            it.s["crop"] = [1 - x - w, y, w, h]
        it.flip = not it.flip
        it.rot = (-it.rot) % 4
        self.reload()

    def reload(self):
        it = self.cur
        it.faces, it.mask, it.s["face_skip"] = [], None, []
        self.link.cancel()
        self.req[self.link.ask("load", **self.key())] = self.tag()

    # ---- Autopilot --------------------------------------------------------------------
    def findings(self):
        n = self.cur.note if self.cur else None
        self.b_auto.setEnabled(bool(n))
        if not self.cur:
            self.find.setText(tr("Öffne ein Bild – die KI misst Rauschen, Schärfe und Gesichter.", "Open an image – AI measures noise, sharpness and faces."))
            return
        if not n:
            self.find.setText(tr("Bild wird untersucht …", "Analysing image …"))
            return
        lv = lambda v, a, b: tr("gering", "low") if v < a else tr("mittel", "medium") if v < b else tr("stark", "strong")
        t = [tr("Rauschen", "Noise") + ": " + lv(n["noise"], 4, 12)]
        if n["motion"] > 4.3 and n["motion"] / 18 > n["lens"] / 5:
            t.append(tr("Schärfe: verwackelt", "Sharpness: motion blur"))
        else:
            t.append(tr("Schärfe: gut", "Sharpness: good") if n["lens"] < 1.1 else tr("Schärfe: unscharf", "Sharpness: soft"))
        t.append(tr("JPEG-Artefakte", "JPEG artefacts") + ": " + lv(n["jpeg"], .35, .65))
        t.append(tr("Gesichter", "Faces") + f": {n['faces']}")
        if n["drawing"]:
            t.append(tr("Zeichnung/Grafik erkannt", "Drawing/graphic detected"))
        self.find.setText("  ·  ".join(t))

    def apply_auto(self, user=False):
        a = self.cur and self.cur.info and self.cur.info.get("auto")
        if not a:
            return
        self.cur.s.update(copy.deepcopy(a))
        if user:
            self.cur.touched = True
        self.sync()
        self.after_change()

    def auto_color(self):
        if self.cur and self.cur.light:
            self.cur.s.update(self.cur.light)
            self.cur.touched = True
            self.sync()
            self.canvas.refresh()

    def reset_color(self):
        if self.cur:
            self.cur.s.update({k: DEFAULTS[k] for k in COLOR})
            self.sync()
            self.canvas.refresh()

    def reset(self):
        if self.cur and self.img is not None:
            self.set_tool(None)
            self.cur.s = clean()
            self.sync()
            self.after_change()
            self.canvas.fit_view()

    def apply_all(self):
        if not self.cur:
            return
        for it in self.items:
            if it is not self.cur:
                keep = {k: it.s[k] for k in ("crop", "face_skip")}
                it.s = clean({**self.cur.s, **keep})
                it.touched = True
        self.say(tr(f"Einstellungen auf {len(self.items)} Bilder übertragen.", f"Settings applied to {len(self.items)} images."))

    # ---- Presets ------------------------------------------------------------------------
    def fill_presets(self):
        m = self.pmenu
        m.clear()
        m.addAction(tr("Aktuelle Einstellungen speichern …", "Save current settings …"), self.save_preset)
        m.addSeparator()
        built = {tr("Altes Foto restaurieren", "Restore old photo"): dict(nr_on=True, nr_mode="strong", nr_strength=.6, face_on=True, face_strength=.85, up_model="foto", up_mode="x4", contrast=.12, blacks=-.2),
                 tr("Hohe ISO / Nachtaufnahme", "High ISO / night shot"): dict(nr_on=True, nr_mode="extreme", nr_strength=.6, nr_detail=.1, up_model="none", up_mode="x1"),
                 tr("Porträt fein", "Fine portrait"): dict(face_on=True, face_strength=.5, up_model="foto", up_mode="x2"),
                 tr("KI-Kunst für den Druck", "AI art for print"): dict(up_model="kunst", up_mode="x4", up_two_pass=True),
                 tr("Großdruck 8×", "Large print 8×"): dict(up_model="foto", up_mode="x8", grain=.08)}
        for n, d in built.items():
            m.addAction(n, lambda d=d: self.use_preset({**clean(), **d}))
        if self.presets:
            m.addSeparator()
            for n, d in self.presets.items():
                m.addAction(n, lambda d=d: self.use_preset(d))
            k = m.addMenu(tr("Löschen", "Delete"))
            for n in list(self.presets):
                k.addAction(n, lambda n=n: (self.presets.pop(n), self.save_cfg()))

    def save_preset(self):
        if not self.cur:
            return
        n, ok = QInputDialog.getText(self, "Preset", tr("Name:", "Name:"))
        if ok and n.strip():
            self.presets[n.strip()] = {k: v for k, v in self.cur.s.items() if k not in ("crop", "face_skip")}
            self.save_cfg()

    def use_preset(self, d):
        if self.cur and self.img is not None:
            keep = {k: self.cur.s[k] for k in ("crop", "face_skip")}
            self.cur.s = clean({**d, **keep})
            self.cur.touched = True
            self.sync()
            self.after_change()

    # ---- Werkzeuge ----------------------------------------------------------------------------
    def set_mode(self, m):
        self.canvas.mode = m
        self.canvas.update()

    def set_tool(self, t):
        c = self.canvas
        if t and (self.img is None or c.tool == t):
            t = None
        c.tool = t
        if t in ("erase", "crop"):
            c.busy_rect, self.last_sig = None, None
        c.show_subject = t == "subject"
        if t != "erase":
            c.mask = None
        for w, n in ((self.b_erase, "erase"), (self.b_crop, "crop"), (self.b_subj, "subject")):
            w.setChecked(t == n)
        while self.tl.count():
            i = self.tl.takeAt(0)
            if i.widget():
                i.widget().hide()  # deleteLater greift erst spaeter
                i.widget().deleteLater()
        self.tb.setVisible(bool(t))
        if t:
            getattr(self, "tool_" + t)()
        if self.cur:
            c.fit_view() if c.fit or t == "crop" else c.refresh()
        self.schedule()

    def _tbtn(self, text, slot, go=False):
        w = QPushButton(text)
        if go:
            w.setObjectName("go")
            w.setStyleSheet("padding: 6px 16px")
        w.clicked.connect(slot)
        self.tl.addWidget(w)
        return w

    def _brush(self):
        self.tl.addWidget(QLabel(tr("Pinsel", "Brush")))
        sl = QSlider(Qt.Horizontal, minimum=4, maximum=300, value=int(self.canvas.brush))
        sl.setFixedWidth(150)
        sl.setAccessibleName(tr("Pinselgröße", "Brush size"))
        sl.valueChanged.connect(lambda v: setattr(self.canvas, "brush", v))
        self.tl.addWidget(sl)

    def tool_erase(self):
        self._brush()
        e = self._tbtn(tr("Radierer", "Eraser"), lambda on: setattr(self.canvas, "erasing", on))
        e.setCheckable(True)
        self.canvas.erasing = False
        self._tbtn(tr("Staub && Kratzer suchen", "Find dust && scratches"), self.dust)
        self.b_do = self._tbtn(tr("Entfernen", "Remove"), self.do_erase, True)
        self.b_do.setEnabled(False)
        self._tbtn(tr("Rückgängig", "Undo"), self.undo).setEnabled(bool(self.cur.patches))
        self.tl.addStretch(1)
        self._tbtn(tr("Fertig", "Done"), lambda: self.set_tool(None))

    def tool_subject(self):
        if self.canvas.subj is None:
            self.say(tr("Die Motivmaske wird noch berechnet.", "The subject mask is still being computed."))
        self.tl.addWidget(QLabel(tr("Rot = Hintergrund. Malen fügt Motiv hinzu, Umschalt + Malen nimmt weg.", "Red = background. Paint to add subject, Shift + paint to remove.")))
        self._brush()
        self.canvas.erasing = False
        self.tl.addStretch(1)
        self._tbtn(tr("Fertig", "Done"), lambda: self.set_tool(None))

    def tool_crop(self):
        self.tl.addWidget(QLabel(tr("Seitenverhältnis", "Aspect ratio")))
        w = QComboBox()
        w.setAccessibleName(tr("Seitenverhältnis", "Aspect ratio"))
        W, H = self.canvas.size_px
        for n, r in ((tr("Frei", "Free"), None), (tr("Original", "Original"), W / H), ("1:1", 1), ("3:2", 1.5), ("2:3", 2 / 3), ("4:3", 4 / 3), ("3:4", .75),
                     ("16:9", 16 / 9), ("9:16", 9 / 16), ("5:4", 1.25), ("4:5", .8)):
            w.addItem(n, r)
        self.canvas.ratio = None
        w.currentIndexChanged.connect(lambda _: self.canvas.set_ratio(w.currentData()))
        self.tl.addWidget(w)
        self._tbtn(tr("Ganzes Bild", "Whole image"), lambda: (w.setCurrentIndex(0), self.cur.s.update(crop=None), self.crop_changed(), self.canvas.update()))
        self.tl.addStretch(1)
        self._tbtn(tr("Fertig", "Done"), lambda: self.set_tool(None), True)

    def crop_changed(self):
        self.canvas.patch = None
        self.size_label()

    def mask_painted(self):
        if self.canvas.tool == "erase":
            self.b_do.setEnabled(bool(self.canvas.mask is not None and self.canvas.mask.any()))
        else:
            self.cur.mask = self.canvas.subj
            self.schedule(True)

    def do_erase(self):
        m = self.canvas.mask
        if m is None or not m.any() or self.busy_export():
            return
        self.link.cancel()
        self.b_do.setEnabled(False)
        self.say(tr("KI füllt die Stelle …", "AI is filling the area …"))
        self.req[self.link.ask("erase", mask=np.packbits(m > 127), **self.key())] = self.tag()

    def dust(self):
        if self.img is None or self.busy_export():
            return
        if self.canvas.tool != "erase":
            self.set_tool("erase")
        self.link.cancel()
        self.say(tr("Staub und Kratzer werden gesucht …", "Looking for dust and scratches …"))
        self.req[self.link.ask("dust", sens=.5, **self.key())] = self.tag()

    def undo(self):
        it = self.cur
        if it and it.patches and self.img is not None and not self.busy_export():
            n = it.groups.pop() if getattr(it, "groups", None) else 1
            it.patches = it.patches[:-n]
            self.rebuild()

    def rebuild(self):
        from .pipeline import apply_patches
        self.img = apply_patches(np.array(self.raw), self.cur.patches) if self.cur.patches else self.raw
        self.canvas.patch = None
        self.canvas.replace_image(self.img)
        self.schedule(True)

    def show_faces(self, on):
        self.canvas.show_faces = on
        if on:
            self.say(tr("Klicke ein Gesicht an, um es auszulassen oder wieder aufzunehmen.", "Click a face to skip or include it.") if self.canvas.faces
                     else tr("Kein Gesicht gefunden.", "No face found."))
        self.canvas.update()

    def toggle_face(self, i):
        s = self.cur.s["face_skip"]
        self.cur.s["face_skip"] = [x for x in s if x != i] if i in s else s + [i]
        self.canvas.skip = self.cur.s["face_skip"]
        self.canvas.update()
        self.schedule(True)

    # ---- Vorschau -------------------------------------------------------------------------------
    def view_changed(self):
        self.zl.setText(f"{self.canvas.zoom * self.canvas.devicePixelRatioF() * 100:.0f} %" if self.img is not None else "")
        self.schedule()

    def set_focus(self, x, y):
        self.focus = (x, y)
        self.schedule(True)

    def ai_active(self, s):
        return s["nr_on"] or s["sh_on"] or (s["up_model"] != "none" and s["up_strength"] > 0) or (s["face_on"] and self.cur.faces)

    def schedule(self, stale=False):
        if self.building or not self.cur or self.img is None:
            return
        if stale:
            self.link.cancel() if self.export_id is None and not self.waiting("erase", "dust", "analyse", "load") else None
            if not self.ai_active(self.cur.s):
                self.canvas.patch = self.canvas.busy_rect = None
                self.canvas.refresh()
        self.preview_timer.start()

    def waiting(self, *ops):
        return any(o in ops for o in self.link.pending.values())

    def preview_rect(self):
        """Ausschnitt so waehlen, dass die Vorschau in etwa 3 Sekunden fertig ist."""
        s = self.cur.s
        v = self.canvas.visible()
        mod = (s["up_model"] + "2" * s["up_two_pass"]) if s["up_strength"] > 0 else "none"
        px = min(1.6e6, max(128 * 96, self.speed.get(mod, 20000) * 3.0))
        w, h = v.width(), v.height()
        k = min(1.0, (px / max(1.0, w * h)) ** .5)
        w, h = max(min(64, v.width()), w * k), max(min(64, v.height()), h * k)
        cx, cy = self.focus if self.focus and v.contains(*self.focus) else (v.center().x(), v.center().y())
        x = min(max(v.left(), cx - w / 2), v.right() - w)
        y = min(max(v.top(), cy - h / 2), v.bottom() - h)
        W, H = self.canvas.size_px
        x, y = int(max(0, x)), int(max(0, y))
        return x, y, max(1, min(W - x, int(np.ceil(w)))), max(1, min(H - y, int(np.ceil(h))))

    def ask_preview(self):
        c = self.canvas
        if not self.cur or self.img is None or c.tool in ("crop", "erase") or self.export_id is not None:
            return
        if not self.ai_active(self.cur.s) or c.visible().isEmpty():
            return
        if self.waiting("load", "analyse"):
            self.preview_timer.start()
            return
        r = self.preview_rect()
        s = self.cur.s
        sig = (self.cur.path, self.cur.rot, self.cur.flip, len(self.cur.patches), r, json.dumps({k: s[k] for k in AI_KEYS + ["crop"]}), id(self.cur.mask) if self.cur.mask is None else float(self.cur.mask.sum()))
        if sig == getattr(self, "last_sig", None) and c.patch:
            return
        # vorhandene Vorschau weiterverwenden, wenn sie den Ausschnitt schon abdeckt
        if c.patch and getattr(self, "last_sig", None) and sig[:4] + sig[5:] == self.last_sig[:4] + self.last_sig[5:]:
            a, b = c.patch[0], r
            if a[0] <= b[0] and a[1] <= b[1] and a[0] + a[2] >= b[0] + b[2] and a[1] + a[3] >= b[1] + b[3]:
                return
        self.link.cancel()
        self.last_sig = sig
        c.busy_rect = r
        c.busy = tr("KI-Vorschau …", "AI preview …")
        c.update()
        self.t_prev = time.time()
        self.req[self.link.ask("preview", rect=r, settings=copy.deepcopy(s), faces=self.cur.faces if s["face_on"] else [], mask=self.cur.mask,
                               noise=self.cur.note and self.cur.note["noise"], **self.key())] = (self.cur, r, sig)

    # ---- Export --------------------------------------------------------------------------------------
    def busy_export(self):
        if self.export_id is not None:
            self.say(tr("Bitte warten, bis der Export fertig ist.", "Please wait until the export has finished."))
            return True
        return False

    def export(self, every):
        if self.export_id is not None or not self.items or (not every and self.img is None):
            return
        d = self.ex["folder"]
        if d and not os.access(d, os.W_OK):
            QMessageBox.warning(self, APP, tr(f"In den Zielordner kann nicht geschrieben werden:\n{d}", f"Cannot write to the destination folder:\n{d}"))
            return
        self.set_tool(None)
        self.preview_timer.stop()
        self.link.cancel()
        self.canvas.busy_rect = None
        self.batch = list(self.items) if every else [self.cur]
        self.batch_total, self.batch_ok, self.batch_bad, self.last_out = len(self.batch), 0, [], None
        self.t0 = time.time()
        self.next_export()

    def next_export(self):
        self.b_go.setEnabled(False)
        self.b_all.setEnabled(False)
        if not self.batch:
            self.finish_export()
            return
        it = self.batch.pop(0)
        self.exporting = it
        self.ex_step = ""
        auto = not it.touched and it.info is None and self.cfg.get("auto_open", True)
        self.set_state(it, "…")
        self.bar.show()
        self.b_stop.show()
        k = self.key(it)
        self.export_id = self.link.ask("export", settings=copy.deepcopy(it.s), export=dict(self.ex), auto=auto, **k)
        self.req[self.export_id] = it

    def finish_export(self, cancelled=False):
        self.export_id = None
        self.bar.hide()
        self.b_stop.hide()
        n = self.batch_ok
        t = time.time() - self.t0
        if cancelled:
            self.say(tr("Export abgebrochen.", "Export cancelled."))
        elif self.batch_bad:
            self.say(tr(f"{n} gespeichert, {len(self.batch_bad)} fehlgeschlagen.", f"{n} saved, {len(self.batch_bad)} failed."))
            QMessageBox.warning(self, APP, "\n".join(self.batch_bad[:12]))
        elif self.last_out:
            nm = os.path.basename(self.last_out) if n == 1 else tr(f"{n} Bilder", f"{n} images")
            self.say(tr(f"Gespeichert: {nm} ({t:.0f} s)", f"Saved: {nm} ({t:.0f} s)"))
        self.sync()
        self.schedule()

    def stop(self):
        self.batch = []
        self.link.cancel()
        self.say(tr("Wird abgebrochen …", "Cancelling …"))
        rid = self.export_id
        # haengt die Berechnung in einer grossen Kachel, den Prozess hart beenden
        QTimer.singleShot(8000, lambda: self.link.restart(self.link.device, self.link.tile) if self.export_id == rid and rid is not None else None)

    def set_state(self, it, t):
        if it.row and it in self.items:
            it.row.setText((t + " " if t else "") + os.path.basename(it.path))

    # ---- Nachrichten vom KI-Prozess ----------------------------------------------------------------------
    STEPS = {"load": ("Laden", "Loading"), "analyse": ("Untersuchen", "Analysing"), "denoise": ("Entrauschen", "Denoising"), "sharpen": ("Unschärfe entfernen", "Removing blur"),
             "pass1": ("Erster Durchgang", "First pass"), "upscale": ("Hochskalieren", "Upscaling"), "upscale2": ("Hochskalieren, Stufe 2", "Upscaling, stage 2"),
             "faces": ("Gesichter", "Faces"), "save": ("Speichern", "Saving"), "done": ("Fertig", "Done"), "erase": ("Entfernen", "Removing"), "dust": ("Suchen", "Searching")}

    def on_msg(self, m):
        t = m["type"]
        if t == "log":
            print(m["text"], file=sys.stderr)
            return
        if t == "device":
            self.dev.setText(tr("Rechnet auf: ", "Running on: ") + m["name"])
            self.dev.setToolTip("" if m["gpu"] else tr("Keine nutzbare Vulkan-Grafikkarte gefunden – die CPU rechnet, das dauert deutlich länger.",
                                                       "No usable Vulkan graphics card found – the CPU is used, which is much slower."))
            return
        rid = m["id"]
        if t == "progress":
            if rid == self.export_id:
                self.bar.setValue(round(m["p"] * 1000))
                n = self.batch_total - len(self.batch)
                pre = f"{n}/{self.batch_total} · " if self.batch_total > 1 else ""
                self.say(pre + tr(*self.STEPS.get(m["step"], (m["step"],) * 2)) + f" … {m['p'] * 100:.0f} %")
            return
        self.link.pending.pop(rid, None)
        ctx = self.req.pop(rid, None)
        if m["op"] in ("load", "analyse", "erase", "dust"):
            ctx = self.fresh(ctx)
        if t == "done":
            getattr(self, "got_" + m["op"])(ctx, m["result"], rid)
        else:
            self.failed(m, ctx, rid)

    def failed(self, m, ctx, rid):
        op = m["op"]
        if op == "preview":
            if ctx and getattr(self, "last_sig", None) == ctx[2]:
                self.canvas.busy_rect = None
                self.last_sig = None
                self.canvas.update()
            if m["type"] == "error" and m["text"] != "crash":
                self.say(tr("Vorschau: ", "Preview: ") + m["text"])
            elif m["type"] == "error":
                self.schedule()
        elif op == "export" and rid == self.export_id:
            it = ctx
            if m["type"] == "cancelled":
                self.set_state(it, "")
                self.batch = []
                self.finish_export(True)
                return
            if m["text"] == "crash" and not getattr(it, "retried", False):
                it.retried = True
                self.batch.insert(0, it)
                self.next_export()
                return
            self.set_state(it, "✕")
            self.batch_bad.append(f"{os.path.basename(it.path)}: " + (tr("KI-Prozess abgestürzt", "AI process crashed") if m["text"] == "crash" else m["text"]))
            self.next_export()
        elif op == "load" and ctx is self.cur:
            if m["text"] == "crash" and not getattr(ctx, "reloaded", False):
                ctx.reloaded = True
                self.reload()
                return
            self.say(m["text"])
            self.find.setText(m["text"])
        elif op in ("analyse", "erase", "dust") and m["type"] == "error":
            self.say(m["text"] if m["text"] != "crash" else tr("Der KI-Prozess wurde neu gestartet. Bitte noch einmal versuchen.", "The AI process was restarted. Please try again."))

    NETS = {"gesicht": ("Gesichter wiederherstellen", "Recover faces"), "loeschen": ("Objekt entfernen", "Remove object"), "rauschen": ("Entrauschen", "Denoise"),
            "schaerfe": ("Unschärfe entfernen", "Remove blur"), "foto": ("Echtfoto", "Real photo"), "detail": ("Mehr Details", "More detail"),
            "kunst": ("Kunst & Anime", "Art & anime"), "schnell": ("Schnell", "Fast"), "pruefer": ("Gesichter prüfen", "Check faces")}

    def on_crash(self, what):
        if what in self.NETS:
            n = tr(*self.NETS[what])
            self.say(tr(f"„{n}“ läuft nicht stabil auf der Grafikkarte und rechnet ab jetzt auf der CPU. Alles andere bleibt auf der Grafikkarte.",
                        f"“{n}” is not stable on the graphics card and now runs on the CPU. Everything else stays on the graphics card."))
            self.cfg["cpu_only"] = sorted(self.link.cpu_only)
        elif what == "cpu":
            self.say(tr("Der Grafiktreiber hat die KI beendet – es geht auf der CPU weiter.", "The graphics driver ended the AI – continuing on the CPU."))
        else:
            self.say(tr("KI-Prozess neu gestartet.", "AI process restarted."))

    def got_info(self, _, r, rid):
        self.fill_gpus(r["gpus"])

    def got_thumb(self, it, a, rid):
        if it in self.items:
            im = QImage(np.ascontiguousarray(a).data, a.shape[1], a.shape[0], a.shape[1] * 3, QImage.Format_RGB888).copy()
            it.row.setIcon(QIcon(QPixmap.fromImage(im)))

    def got_load(self, it, r, rid):
        try:
            if it is not self.cur or it is None:
                return
            a = np.load(r["file"], mmap_mode=None if sys.platform == "win32" else "r")  # Windows loescht keine zugeordnete Datei
        finally:
            try:
                os.unlink(r["file"])  # Zuordnung bleibt gueltig, Datei verschwindet beim Schliessen
            except OSError:
                pass
        self.raw = self.img = a
        it.info = {**(it.info or {}), **r}
        if it.patches:
            from .pipeline import apply_patches
            self.img = apply_patches(np.array(a), it.patches)
        self.canvas.settings = it.s
        self.canvas.set_image(self.img)
        self.canvas.skip = it.s["face_skip"]
        self.say(f"{a.shape[1]} × {a.shape[0]} px · {tr('RAW', 'RAW') if r['raw'] else str(r['bits']) + ' Bit'}")
        self.sync()
        if it.mask is None or not it.note:
            self.req[self.link.ask("analyse", **self.key())] = self.tag()
        else:
            self.canvas.faces, self.canvas.subj = it.faces, it.mask
        self.findings()
        self.schedule(False)

    def got_analyse(self, it, r, rid):
        if it is None:
            return
        first = not it.note
        it.note, it.faces, it.mask, it.light = r["note"], r["faces"], r["mask"], r["light"]
        it.info = {**(it.info or {}), "auto": r["settings"]}
        if it is not self.cur:
            return
        self.canvas.faces, self.canvas.subj = it.faces, it.mask
        self.findings()
        if first and not it.touched and self.cfg.get("auto_open", True):
            self.apply_auto()
        else:
            self.mark_auto()
            self.schedule()
        self.canvas.update()

    def got_preview(self, ctx, r, rid):
        it, rect, sig = ctx
        if it is not self.cur or sig != getattr(self, "last_sig", None):
            return
        dt = max(.02, time.time() - self.t_prev)
        s = it.s
        mod = (s["up_model"] + "2" * s["up_two_pass"]) if s["up_strength"] > 0 else "none"
        new = rect[2] * rect[3] / dt
        self.speed[mod] = new if mod not in self.speed else self.speed[mod] * .5 + new * .5
        self.canvas.busy_rect, self.canvas.busy = None, ""
        self.canvas.patch = (rect, r["image"])
        self.canvas.refresh()

    def got_erase(self, it, r, rid):
        if it is None or not r:
            return
        it.patches = it.patches + r
        it.groups = getattr(it, "groups", []) + [len(r)]
        if it is self.cur:
            self.canvas.mask = None
            self.rebuild()
            self.say(tr("Entfernt. Strg+Z macht es rückgängig.", "Removed. Ctrl+Z to undo."))
            if self.canvas.tool == "erase":
                self.canvas.tool = None
                self.set_tool("erase")

    def got_dust(self, it, r, rid):
        if it is not self.cur or self.canvas.tool != "erase":
            return
        bits, sh = r
        m = np.unpackbits(bits, count=sh[0] * sh[1]).reshape(sh) * np.uint8(255)
        if not m.any():
            self.say(tr("Keine Staubkörner oder Kratzer gefunden.", "No dust or scratches found."))
            return
        self.canvas.mask = m if self.canvas.mask is None else np.maximum(self.canvas.mask, m)
        self.canvas.refresh()
        self.b_do.setEnabled(True)
        self.say(tr("Markierung prüfen, mit dem Radierer korrigieren, dann „Entfernen“.", "Check the marks, fix them with the eraser, then “Remove”."))

    def got_export(self, it, r, rid):
        self.batch_ok += 1
        self.last_out = r[0]
        self.set_state(it, "✓")
        self.next_export()

    # ---- Optionen ---------------------------------------------------------------------------------------
    def fill_gpus(self, g):
        m = self.gpu_menu
        m.clear()
        grp = QActionGroup(self)
        cur = str(self.cfg.get("device", "auto"))
        for v, n in [("auto", tr("Automatisch (schnellste Grafikkarte)", "Automatic (fastest graphics card)"))] + [(str(i), n) for i, n, _ in g] + [("cpu", tr("Nur CPU", "CPU only"))]:
            a = m.addAction(n)
            a.setCheckable(True)
            a.setChecked(v == cur)
            grp.addAction(a)
            a.triggered.connect(lambda _=0, v=v: self.set_engine(device=v))

    def set_engine(self, device=None, tile=None):
        if self.busy_export():
            return
        if device is not None:
            self.cfg["device"] = device
        if tile is not None:
            self.cfg["tile"] = tile
        self.speed.clear()
        self.cfg["cpu_only"] = []
        self.last_sig = None
        self.link.restart(self.cfg.get("device", "auto"), self.cfg.get("tile", 0))
        self.req[self.link.ask("info")] = None
        if self.cur:
            self.reload()

    def set_lang(self, v):
        self.cfg["lang"] = v
        QMessageBox.information(self, APP, "Die Sprache wechselt beim nächsten Start.\nThe language changes on next start.")

    def say(self, t):
        self.status.setText(t)

    def help(self):
        QMessageBox.information(self, tr("Kurzanleitung", "Quick guide"), tr(
            "1. Bilder oder Ordner ins Fenster ziehen.\n2. Der Autopilot untersucht das Bild und stellt alles ein.\n3. Ein Klick ins Bild berechnet die KI-Vorschau an dieser Stelle.\n"
            "4. Regler anpassen, dann „Exportieren“ oder „Alle“.\n\nMausrad: Zoom · Doppelklick: 100 % · Rechte Maustaste: verschieben\nV Vergleich · N Nachher · O Vorher · F Einpassen\nPinsel: Strg + Mausrad ändert die Größe",
            "1. Drop images or a folder into the window.\n2. Autopilot analyses the image and sets everything up.\n3. Click in the image to compute the AI preview there.\n"
            "4. Adjust sliders, then “Export” or “All”.\n\nWheel: zoom · Double-click: 100 % · Right button: pan\nV compare · N after · O before · F fit\nBrush: Ctrl + wheel changes size"))

    def licences(self):
        d = QDialog(self)
        d.setWindowTitle(tr("Lizenzen", "Licences"))
        d.resize(860, 620)
        h = QHBoxLayout(d)
        li, tx = QListWidget(), QPlainTextEdit(readOnly=True)
        li.setFixedWidth(250)
        base = os.path.join(HERE, "lizenzen")
        names = sorted(os.listdir(base), key=lambda n: (n != "UEBERSICHT.txt", not n.startswith("Modell"), n.lower()))
        for n in names:
            li.addItem(os.path.splitext(n)[0])

        def show(i):
            with open(os.path.join(base, names[i]), encoding="utf-8", errors="replace") as f:
                tx.setPlainText(f.read())
        li.currentRowChanged.connect(show)
        h.addWidget(li)
        h.addWidget(tx, 1)
        li.setCurrentRow(0)
        self.lic = d
        d.setAttribute(Qt.WA_DeleteOnClose)
        d.open()

    def about(self):
        d = QMessageBox(self)
        d.setWindowTitle(tr("Über Upscalinator", "About Upscalinator"))
        d.setIconPixmap(QIcon(os.path.join(HERE, "assets", "upscalinator.svg")).pixmap(72, 72))
        d.setTextFormat(Qt.RichText)
        d.setText(f"<b style='font-size:16px'>{APP} {__version__}</b><br>" + tr("Ein Projekt von Sascha Pape", "A project by Sascha Pape") + "<br>© 2026 Sascha Pape · GPL-3.0-or-later")
        d.setInformativeText(tr("Alle Bilder bleiben auf diesem Rechner.\n\nEigene KI: Entrauschen, Unschärfe entfernen, Autopilot.\nFreie KI-Modelle: Real-ESRGAN (BSD), GFPGAN (Apache 2.0, Teile nicht-kommerziell), RetinaFace (MIT), MI-GAN (MIT), U²-Net (Apache 2.0). Rechenkern: ncnn/Vulkan (BSD).",
                                "All images stay on this computer.\n\nOwn AI: denoise, remove blur, Autopilot.\nFree AI models: Real-ESRGAN (BSD), GFPGAN (Apache 2.0, parts non-commercial), RetinaFace (MIT), MI-GAN (MIT), U²-Net (Apache 2.0). Compute core: ncnn/Vulkan (BSD)."))
        d.exec()

    def save_cfg(self):
        self.cfg.update(presets=self.presets, export=self.ex)
        try:
            os.makedirs(CFG, exist_ok=True)
            p = os.path.join(CFG, "config.json")
            with open(p + ".tmp", "w", encoding="utf-8") as f:
                json.dump(self.cfg, f, ensure_ascii=False, indent=1)
            os.replace(p + ".tmp", p)
        except OSError as e:
            print(e, file=sys.stderr)

    def closeEvent(self, e):
        if self.export_id is not None and not getattr(self, "force", False):
            r = QMessageBox.question(self, APP, tr("Ein Export läuft noch. Trotzdem beenden?", "An export is still running. Quit anyway?"))
            if r != QMessageBox.Yes:
                e.ignore()
                return
        self.save_cfg()
        self.link.stop()
        e.accept()


def load_cfg():
    try:
        with open(os.path.join(CFG, "config.json"), encoding="utf-8") as f:
            c = json.load(f)
            return c if isinstance(c, dict) else {}
    except (OSError, ValueError):
        return {}


def clean_cache():
    """Reste abgestuerzter Laeufe (aelter als ein Tag) entfernen."""
    import shutil
    from .pipeline import cache_dir
    for p in glob.glob(os.path.join(cache_dir(), "job-*")) + glob.glob(os.path.join(cache_dir(), "view-*")):
        try:
            if time.time() - os.path.getmtime(p) > 86400:
                shutil.rmtree(p) if os.path.isdir(p) else os.unlink(p)
        except OSError:
            pass


def run(argv):
    from PySide6.QtCore import QLibraryInfo, QLocale, QTranslator
    QApplication.setApplicationName(APP)
    QApplication.setApplicationVersion(__version__)
    QApplication.setDesktopFileName("upscalinator")
    app = QApplication(argv[:1])
    cfg = load_cfg()
    i18n.LANG = cfg.get("lang") if cfg.get("lang") in ("de", "en") else ("de" if QLocale.system().name().startswith("de") else "en")
    t = QTranslator(app)
    if i18n.LANG == "de" and t.load("qtbase_de", QLibraryInfo.path(QLibraryInfo.TranslationsPath)):
        app.installTranslator(t)
    app.setStyle("Fusion")
    a = os.path.join(HERE, "assets")
    app.setStyleSheet(QSS.replace("%s", a.replace("\\", "/")))
    app.setWindowIcon(QIcon(os.path.join(a, "upscalinator.svg")))
    clean_cache()
    w = Main(cfg)
    w.showMaximized()
    files = [p for p in argv[1:] if not p.startswith("-")]
    if files:
        w.add(files)
    return app, w
