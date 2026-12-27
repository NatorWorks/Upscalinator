"""Bildflaeche: Zoom, Vorher/Nachher-Regler, Pinsel, Zuschnitt, Gesichterauswahl."""
import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from . import color
from .i18n import tr

ACC = QColor("#ff9a3c")


def qimg(a):
    a = np.ascontiguousarray(a)
    return QImage(a.data, a.shape[1], a.shape[0], a.shape[1] * 3, QImage.Format_RGB888).copy()


class Canvas(QWidget):
    viewChanged = Signal()
    cropChanged = Signal(object)
    maskPainted = Signal()
    faceToggled = Signal(int)
    dropped = Signal(list)
    focusAt = Signal(float, float)

    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAcceptDrops(True)
        self.setMinimumSize(360, 260)
        self.mips, self.base, self.mask, self.subj = [], None, None, None
        self.settings = None
        self.patch = None
        self.busy_rect = None
        self.split, self.mode, self.tool = .5, "split", None
        self.brush, self.erasing = 40, False
        self.faces, self.skip, self.show_faces, self.show_subject = [], [], False, False
        self.zoom, self.cx, self.cy, self.fit = 1.0, 0.0, 0.0, True
        self.drag = None
        self.hover = None
        self.ratio = None
        self.imgs = None
        self.busy = ""
        self.timer = QTimer(self, singleShot=True, interval=12)
        self.timer.timeout.connect(self._render)

    # ---- Bild ----
    def set_image(self, a):
        self.mips = []
        self.patch = self.mask = self.subj = self.busy_rect = None
        self.faces = []
        if a is None:
            self.base = self.imgs = None
            self.update()
            return
        self._mips(a)
        self.fit = True
        self.fit_view()

    def _mips(self, a):
        self.mips = [a]
        while max(self.mips[-1].shape[:2]) > 1400:
            m = self.mips[-1]
            self.mips.append(cv2.resize(np.asarray(m), (max(1, m.shape[1] // 2), max(1, m.shape[0] // 2)), interpolation=cv2.INTER_AREA))
        self.base = color.base_map(self.mips[-1])

    def replace_image(self, a):
        self._mips(a)
        self.refresh()

    @property
    def size_px(self):
        return (self.mips[0].shape[1], self.mips[0].shape[0]) if self.mips else (0, 0)

    def frame(self):
        W, H = self.size_px
        c = self.settings and self.settings["crop"]
        if c and self.tool != "crop":
            return QRectF(c[0] * W, c[1] * H, c[2] * W, c[3] * H)
        return QRectF(0, 0, W, H)

    def fit_view(self):
        if not self.mips:
            return
        f = self.frame()
        m = 24
        self.zoom = max(1e-4, min((self.width() - m) / f.width(), (self.height() - m) / f.height(), 8))
        self.cx, self.cy = f.center().x(), f.center().y()
        self.fit = True
        self.refresh()
        self.viewChanged.emit()

    def set_zoom(self, z, at=None):
        if not self.mips:
            return
        z = min(32.0, max(z, 20 / max(self.size_px)))
        at = at or QPointF(self.width() / 2, self.height() / 2)
        p = self.to_img(at)
        self.zoom, self.fit = z, False
        self.cx = p.x() - (at.x() - self.width() / 2) / z
        self.cy = p.y() - (at.y() - self.height() / 2) / z
        self._clamp()
        self.refresh()
        self.viewChanged.emit()

    def _clamp(self):
        f = self.frame()
        self.cx = min(max(self.cx, f.left()), f.right())
        self.cy = min(max(self.cy, f.top()), f.bottom())

    def to_img(self, p):
        return QPointF((p.x() - self.width() / 2) / self.zoom + self.cx, (p.y() - self.height() / 2) / self.zoom + self.cy)

    def to_view(self, x, y):
        return QPointF((x - self.cx) * self.zoom + self.width() / 2, (y - self.cy) * self.zoom + self.height() / 2)

    def rect_view(self, r):
        return QRectF(self.to_view(r.left(), r.top()), self.to_view(r.right(), r.bottom()))

    def visible(self):
        """Sichtbarer Bildausschnitt in Bildpixeln."""
        r = QRectF(self.to_img(QPointF(0, 0)), self.to_img(QPointF(self.width(), self.height())))
        return r.intersected(self.frame())

    # ---- Darstellung ----
    def refresh(self):
        if not self.timer.isActive():
            self.timer.start()

    def _sample(self, img, scale, rect, n):
        """img (Aufloesung scale x Bild) im Ausschnitt rect auf n=(w,h) Pixel."""
        x0, y0 = int(max(0, np.floor(rect[0] * scale) - 2)), int(max(0, np.floor(rect[1] * scale) - 2))
        x1 = int(min(img.shape[1], np.ceil((rect[0] + rect[2]) * scale) + 3))
        y1 = int(min(img.shape[0], np.ceil((rect[1] + rect[3]) * scale) + 3))
        sub = np.asarray(img[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)])
        sx, sy = rect[2] * scale / n[0], rect[3] * scale / n[1]
        while min(sx, sy) >= 2 and min(sub.shape[:2]) > 4:
            h, w = sub.shape[0] // 2 * 2, sub.shape[1] // 2 * 2
            sub = cv2.resize(sub[:h, :w], (w // 2, h // 2), interpolation=cv2.INTER_AREA)
            scale, x0, y0, sx, sy = scale / 2, x0 / 2, y0 / 2, sx / 2, sy / 2
        M = np.array([[sx, 0, rect[0] * scale - x0 + .5 * sx - .5], [0, sy, rect[1] * scale - y0 + .5 * sy - .5]])
        fl = cv2.INTER_NEAREST if sx < .2 and self.zoom >= 6 else cv2.INTER_LINEAR
        return cv2.warpAffine(sub, M, n, flags=fl | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)

    def _render(self):
        if not self.mips or self.settings is None:
            return
        v = self.visible()
        if v.width() <= 0 or v.height() <= 0:
            self.imgs = None
            self.update()
            return
        dpr = self.devicePixelRatioF()
        n = (max(1, round(v.width() * self.zoom * dpr)), max(1, round(v.height() * self.zoom * dpr)))
        rect = (v.left(), v.top(), v.width(), v.height())
        lvl = 0
        while lvl + 1 < len(self.mips) and self.zoom * dpr <= .5 ** (lvl + 1):
            lvl += 1
        m = self.mips[lvl]
        before = self._sample(m, m.shape[1] / self.size_px[0], rect, n)
        after = before
        if self.patch:
            (px, py, pw, ph), im = self.patch
            f = im.shape[1] / pw
            r = QRectF(px, py, pw, ph).intersected(v)
            if r.width() > 1 and r.height() > 1:
                a = round((r.left() - v.left()) * n[0] / v.width()), round((r.top() - v.top()) * n[1] / v.height())
                b = round((r.right() - v.left()) * n[0] / v.width()), round((r.bottom() - v.top()) * n[1] / v.height())
                k = (max(1, b[0] - a[0]), max(1, b[1] - a[1]))
                q = self._sample(im, f, (r.left() - px, r.top() - py, r.width(), r.height()), k)
                after = before.copy()
                t = after[a[1]:a[1] + k[1], a[0]:a[0] + k[0]]
                t[:] = q[:t.shape[0], :t.shape[1]]
        s = self.settings
        if color.active(s) or s["grain"] > 0:
            x = after.astype(np.float32) / 65535
            if color.active(s):
                x = color.apply(x, s, color.base_at(self.base, self.size_px, rect, n))
            if s["grain"] > 0:
                x = color.grain(x, dict(s, grain_size=max(.5, s["grain_size"] * self.zoom)), 0)
            a8 = (x * 255 + .5).astype(np.uint8)
        else:
            a8 = (after >> 8).astype(np.uint8)
        ov = None
        if self.show_subject and self.subj is not None:
            sm = color.base_at(self.subj, self.size_px, rect, n)[..., None]
            a8 = (a8 * (1 - .55 * (1 - sm)) + np.array([200, 40, 60]) * .3 * (1 - sm)).clip(0, 255).astype(np.uint8)
        if self.mask is not None:
            x0, y0 = int(v.left()), int(v.top())
            sub = self.mask[y0:int(np.ceil(v.bottom())), x0:int(np.ceil(v.right()))]
            if sub.size and sub.any():
                mm = cv2.resize(sub, n, interpolation=cv2.INTER_AREA if n[0] < sub.shape[1] else cv2.INTER_NEAREST)
                ov = np.zeros((n[1], n[0], 4), np.uint8)
                ov[..., 0], ov[..., 1], ov[..., 3] = 255, 70, (mm > 20) * np.uint8(150)
                ov[..., :3] = (ov[..., :3].astype(np.uint16) * ov[..., 3:] // 255).astype(np.uint8)
                ov = QImage(np.ascontiguousarray(ov).data, n[0], n[1], n[0] * 4, QImage.Format_RGBA8888_Premultiplied).copy()
        self.imgs = (v, qimg((before >> 8).astype(np.uint8)), qimg(a8), ov)
        self.update()

    def split_x(self):
        r = self.rect_view(self.visible())
        return r.left() + r.width() * self.split

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#101216"))
        if not self.mips:
            p.setPen(QColor("#dfe3ea"))
            f = QFont(self.font())
            f.setPointSize(17)
            p.setFont(f)
            r = self.rect()
            p.drawText(r.adjusted(0, -30, 0, -30), Qt.AlignCenter, tr("Bilder hierher ziehen", "Drop images here"))
            f.setPointSize(10)
            p.setFont(f)
            p.setPen(QColor("#8b93a1"))
            p.drawText(r.adjusted(0, 26, 0, 26), Qt.AlignCenter, tr("oder oben „Öffnen“ wählen · JPG, PNG, TIFF, HEIC, AVIF, WebP und Kamera-RAW",
                                                               "or choose “Open” above · JPG, PNG, TIFF, HEIC, AVIF, WebP and camera RAW"))
            return
        if self.imgs:
            v, b, a, ov = self.imgs
            r = self.rect_view(v)
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            mode = "after" if self.tool else self.mode
            if mode == "before":
                p.drawImage(r, b)
            elif mode == "after":
                p.drawImage(r, a)
            else:
                x = self.split_x()
                p.save()
                p.setClipRect(QRectF(r.left(), r.top(), x - r.left(), r.height()))
                p.drawImage(r, b)
                p.setClipRect(QRectF(x, r.top(), r.right() - x, r.height()))
                p.drawImage(r, a)
                p.restore()
                p.setRenderHint(QPainter.Antialiasing)
                p.setPen(QPen(QColor(255, 255, 255, 230), 1.6))
                p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
                c = QPointF(x, r.center().y())
                p.setBrush(QColor(20, 22, 27, 220))
                p.drawEllipse(c, 15, 15)
                for d in (-1, 1):
                    q = QPainterPath(QPointF(x + d * 4, c.y() - 4.5))
                    q.lineTo(x + d * 9, c.y())
                    q.lineTo(x + d * 4, c.y() + 4.5)
                    p.setBrush(Qt.NoBrush)
                    p.drawPath(q)
                self._tag(p, r.left() + 10, r.top() + 10, tr("Vorher", "Before"), False)
                self._tag(p, r.right() - 10, r.top() + 10, tr("Nachher", "After"), True)
            if ov:
                p.drawImage(r, ov)
        p.setRenderHint(QPainter.Antialiasing)
        br = self.busy_rect or (self.patch and self.patch[0])
        if br and self.tool != "crop":
            q = self.rect_view(QRectF(*br).intersected(self.frame()))
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(ACC if self.busy_rect else QColor(255, 255, 255, 110), 1.4, Qt.DashLine if self.busy_rect else Qt.SolidLine))
            full = self.patch and not self.busy_rect and q.contains(self.rect_view(self.visible()).adjusted(3, 3, -3, -3))
            if not full:
                p.drawRect(q)
            if self.busy:
                self._tag(p, q.center().x(), q.bottom() - 34, self.busy, None)
        if self.show_faces:
            for i, f in enumerate(self.faces):
                q = self.rect_view(QRectF(*f["box"]))
                off = i in self.skip
                p.setPen(QPen(QColor("#7c8492") if off else ACC, 2, Qt.DashLine if off else Qt.SolidLine))
                p.setBrush(QColor(0, 0, 0, 90) if off else Qt.NoBrush)
                p.drawRoundedRect(q, 5, 5)
        if self.tool == "crop":
            q = self.rect_view(self.crop_rect())
            path = QPainterPath()
            path.addRect(QRectF(self.rect()))
            hole = QPainterPath()
            hole.addRect(q)
            p.fillPath(path - hole, QColor(8, 9, 12, 165))
            p.setPen(QPen(QColor(255, 255, 255, 70), 1))
            for i in (1, 2):
                p.drawLine(QPointF(q.left() + q.width() * i / 3, q.top()), QPointF(q.left() + q.width() * i / 3, q.bottom()))
                p.drawLine(QPointF(q.left(), q.top() + q.height() * i / 3), QPointF(q.right(), q.top() + q.height() * i / 3))
            p.setPen(QPen(ACC, 1.6))
            p.setBrush(Qt.NoBrush)
            p.drawRect(q)
            p.setBrush(ACC)
            for hx in (0, .5, 1):
                for hy in (0, .5, 1):
                    if (hx, hy) != (.5, .5):
                        p.drawRect(QRectF(q.left() + q.width() * hx - 4, q.top() + q.height() * hy - 4, 8, 8))
            c = self.crop_rect()
            self._tag(p, q.center().x(), q.bottom() - 34, f"{round(c.width())} × {round(c.height())}", None)
        if self.tool in ("erase", "subject") and self.hover is not None:
            p.setBrush(Qt.NoBrush)
            rr = self.brush / 2
            p.setPen(QPen(QColor(0, 0, 0, 160), 3))
            p.drawEllipse(self.hover, rr, rr)
            p.setPen(QPen(QColor("#ffffff"), 1.4))
            p.drawEllipse(self.hover, rr, rr)

    def _tag(self, p, x, y, t, right):
        w = p.fontMetrics().horizontalAdvance(t) + 18
        x = x - w if right else x - w / 2 if right is None else x
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(16, 18, 22, 205))
        p.drawRoundedRect(QRectF(x, y, w, 24), 6, 6)
        p.setPen(QColor("#f1f3f6"))
        p.drawText(QRectF(x, y, w, 24), Qt.AlignCenter, t)

    # ---- Zuschnitt ----
    def crop_rect(self):
        W, H = self.size_px
        c = self.settings["crop"] or [0, 0, 1, 1]
        return QRectF(c[0] * W, c[1] * H, c[2] * W, c[3] * H)

    def _set_crop(self, r):
        W, H = self.size_px
        r = r.normalized()
        x0, y0, x1, y1 = max(0, r.left()), max(0, r.top()), min(W, r.right()), min(H, r.bottom())
        if x1 - x0 < 8 or y1 - y0 < 8:
            return
        c = [x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H]
        self.settings["crop"] = None if c[2] > .9995 and c[3] > .9995 else c
        self.cropChanged.emit(self.settings["crop"])
        self.update()

    def set_ratio(self, r):
        self.ratio = r
        if r:
            W, H = self.size_px
            c = self.crop_rect()
            w, h = c.width(), c.width() / r
            if h > H:
                h, w = H, H * r
            if w > W:
                w, h = W, W / r
            x = min(max(0, c.center().x() - w / 2), W - w)
            y = min(max(0, c.center().y() - h / 2), H - h)
            self._set_crop(QRectF(x, y, w, h))

    def _handle(self, pos):
        q = self.rect_view(self.crop_rect())
        for hx in (0, .5, 1):
            for hy in (0, .5, 1):
                if (hx, hy) != (.5, .5) and (QPointF(q.left() + q.width() * hx, q.top() + q.height() * hy) - pos).manhattanLength() < 16:
                    return hx, hy
        return "move" if q.contains(pos) else None

    # ---- Maus ----
    def mousePressEvent(self, e):
        if not self.mips:
            return
        pos = e.position()
        if e.button() in (Qt.MiddleButton, Qt.RightButton):
            self.drag = ("pan", pos, self.cx, self.cy)
            return
        if e.button() != Qt.LeftButton:
            return
        if self.tool == "crop":
            h = self._handle(pos)
            if h:
                self.drag = ("crop", pos, h, QRectF(self.crop_rect()))
            return
        if self.tool in ("erase", "subject"):
            self.drag = ("paint", pos, bool(e.modifiers() & Qt.ShiftModifier) or self.erasing)
            self._paint(pos, pos)
            return
        if self.show_faces:
            q = self.to_img(pos)
            for i, f in enumerate(self.faces):
                if QRectF(*f["box"]).contains(q):
                    self.faceToggled.emit(i)
                    return
        if self.mode == "split" and abs(pos.x() - self.split_x()) < 16:
            self.drag = ("split",)
        else:
            self.drag = ("pan", pos, self.cx, self.cy)

    def mouseMoveEvent(self, e):
        pos = e.position()
        self.hover = pos
        d = self.drag
        if d is None:
            if self.mips:
                near = self.mode == "split" and not self.tool and abs(pos.x() - self.split_x()) < 16
                self.setCursor(Qt.SplitHCursor if near else Qt.CrossCursor if self.tool else Qt.ArrowCursor)
            if self.tool:
                self.update()
            return
        if d[0] == "split":
            r = self.rect_view(self.visible())
            self.split = min(1.0, max(0.0, (pos.x() - r.left()) / max(1.0, r.width())))
            self.update()
        elif d[0] == "pan":
            self.cx, self.cy = d[2] - (pos.x() - d[1].x()) / self.zoom, d[3] - (pos.y() - d[1].y()) / self.zoom
            self.fit = False
            self._clamp()
            self.refresh()
        elif d[0] == "paint":
            self._paint(d[1], pos)
            self.drag = ("paint", pos, d[2])
        elif d[0] == "crop":
            self._crop_drag(pos)

    def _crop_drag(self, pos):
        _, start, h, r0 = self.drag
        W, H = self.size_px
        dx, dy = (pos.x() - start.x()) / self.zoom, (pos.y() - start.y()) / self.zoom
        if h == "move":
            x = min(max(0, r0.left() + dx), W - r0.width())
            y = min(max(0, r0.top() + dy), H - r0.height())
            self._set_crop(QRectF(x, y, r0.width(), r0.height()))
            return
        x0, y0, x1, y1 = r0.left(), r0.top(), r0.right(), r0.bottom()
        if h[0] == 0:
            x0 = min(max(0, x0 + dx), x1 - 8)
        elif h[0] == 1:
            x1 = max(min(W, x1 + dx), x0 + 8)
        if h[1] == 0:
            y0 = min(max(0, y0 + dy), y1 - 8)
        elif h[1] == 1:
            y1 = max(min(H, y1 + dy), y0 + 8)
        if self.ratio:
            w, hh = x1 - x0, y1 - y0
            if h[0] == .5:
                w = hh * self.ratio
            else:
                hh = w / self.ratio
            # Verankerung an der gegenueberliegenden Seite, im Bild bleiben
            mw = x1 if h[0] == 0 else W - x0
            mh = y1 if h[1] == 0 else H - y0
            k = min(1.0, mw / w, mh / hh)
            w, hh = w * k, hh * k
            x0, x1 = (x1 - w, x1) if h[0] == 0 else (x0, x0 + w)
            y0, y1 = (y1 - hh, y1) if h[1] == 0 else (y0, y0 + hh)
        self._set_crop(QRectF(x0, y0, x1 - x0, y1 - y0))

    def _paint(self, a, b):
        t = 1.0 if self.tool == "subject" else None
        a, b = self.to_img(a), self.to_img(b)
        r = max(1, round(self.brush / self.zoom))
        if self.tool == "erase":
            if self.mask is None:
                self.mask = np.zeros(self.size_px[::-1], np.uint8)
            cv2.line(self.mask, (round(a.x()), round(a.y())), (round(b.x()), round(b.y())), 0 if self.drag[2] else 255, r)
        elif self.subj is not None:
            k = self.subj.shape[1] / self.size_px[0]
            q = lambda p: (round(p.x() * k), round(p.y() * k))
            cv2.line(self.subj, q(a), q(b), 0.0 if self.drag[2] else t, max(1, round(r * k)))
        self.refresh()

    def mouseReleaseEvent(self, e):
        d, self.drag = self.drag, None
        if d is None:
            return
        if d[0] == "pan":
            if (e.position() - d[1]).manhattanLength() < 4 and e.button() == Qt.LeftButton:
                q = self.to_img(e.position())
                if self.frame().contains(q):
                    self.focusAt.emit(q.x(), q.y())
            else:
                self.viewChanged.emit()
        elif d[0] == "paint":
            self.maskPainted.emit()

    def mouseDoubleClickEvent(self, e):
        if self.mips and not self.tool and e.button() == Qt.LeftButton:
            self.set_zoom(1.0 / self.devicePixelRatioF(), e.position()) if self.fit else self.fit_view()

    def leaveEvent(self, _):
        self.hover = None
        self.update()

    def wheelEvent(self, e):
        if e.modifiers() & Qt.ControlModifier and self.tool in ("erase", "subject"):
            self.brush = min(400, max(4, self.brush * (1.15 if e.angleDelta().y() > 0 else 1 / 1.15)))
            self.update()
            return
        d = e.angleDelta().y() or e.pixelDelta().y()
        if d:
            self.set_zoom(self.zoom * 1.0015 ** d, e.position())

    def resizeEvent(self, _):
        if self.fit:
            self.fit_view()
        else:
            self.refresh()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    dragMoveEvent = dragEnterEvent

    def dropEvent(self, e):
        f = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if f:
            e.acceptProposedAction()
            self.dropped.emit(f)
