"""Eigener Prozess fuer Laden, KI und Export. Stuerzt ein Grafiktreiber ab, lebt die Oberflaeche weiter."""
import os
import sys
import tempfile
import traceback

import numpy as np


class Worker:
    def __init__(self, conn, cancel, device, tile, cpu_only=()):
        self.c, self.ev = conn, cancel
        self.device, self.tile, self.cpu_only = device, tile, cpu_only
        self.eng = None
        self.cur = None  # (key, dict)

    def send(self, **k):
        self.c.send(k)

    def engine(self):
        if self.eng is None:
            from .engine import Engine
            self.eng = Engine(self.device, self.tile, lambda m: self.send(type="log", text=m), self.cpu_only,
                              lambda n: self.send(type="using", net=n))
            self.send(type="device", name=self.eng.name, gpu=self.eng.gpu is not None)
        return self.eng

    def loop(self):
        while True:
            try:
                m = self.c.recv()
            except (EOFError, OSError):
                return
            if m["op"] == "quit":
                return
            rid = m["id"]
            if self.eng:
                self.eng.told = None
            from .engine import Cancelled
            last = [None, -1]

            def prog(name, p, rid=rid):
                q = int(p * 200)
                if (name, q) != tuple(last):
                    last[:] = [name, q]
                    self.send(type="progress", id=rid, step=name, p=p)
            try:
                r = getattr(self, "op_" + m["op"])(m, prog, lambda gen=m["gen"]: self.ev.value >= gen)
                self.send(type="done", id=rid, op=m["op"], result=r)
            except Cancelled:
                self.send(type="cancelled", id=rid, op=m["op"])
            except Exception as e:
                from .imgio import ImageError
                if not isinstance(e, ImageError):
                    traceback.print_exc()
                self.send(type="error", id=rid, op=m["op"], text=str(e) or type(e).__name__)

    # ---- Aufgaben ----
    def _img(self, m):
        from . import imgio, pipeline
        key = (m["path"], m["rot"], m["flip"])
        if self.cur is None or self.cur[0] != key:
            self.cur = None
            d = imgio.load(m["path"])
            d["orig"] = pipeline.rotate(d.pop("rgb"), m["rot"], m["flip"])
            d["alpha"] = pipeline.rotate(d["alpha"], m["rot"], m["flip"])
            self.cur = (key, d)
        d = self.cur[1]
        pt = m.get("patches") or []
        return d, (pipeline.apply_patches(d["orig"].copy(), pt) if pt else d["orig"])

    def op_info(self, m, prog, cancel):
        from .engine import gpus
        g = gpus()
        self.engine()
        return dict(gpus=g, name=self.eng.name, gpu=self.eng.gpu is not None)

    def op_thumb(self, m, prog, cancel):
        from . import imgio
        return imgio.thumb(m["path"], 168)

    def op_load(self, m, prog, cancel):
        """Bild fuer die Oberflaeche als Datei ablegen (kein doppeltes Dekodieren)."""
        from .pipeline import cache_dir
        prog("load", .1)
        d, img = self._img(m)
        fd, p = tempfile.mkstemp(prefix="view-", suffix=".npy", dir=cache_dir())
        with os.fdopen(fd, "wb") as f:
            np.save(f, d["orig"])
        return dict(file=p, bits=d["bits"], raw=d["raw"], iso=d["iso"], alpha=d["alpha"] is not None)

    def op_analyse(self, m, prog, cancel):
        from . import color, vision
        d, img = self._img(m)
        prog("analyse", .1)
        faces = vision.find_faces(self.engine(), img)
        prog("analyse", .5)
        s, note = vision.autopilot(img, d, faces)
        prog("analyse", .7)
        mask = vision.subject_mask(self.engine(), img)
        return dict(settings=s, note=note, faces=faces, mask=mask, light=color.auto_light(img))

    def op_preview(self, m, prog, cancel):
        from . import pipeline
        d, img = self._img(m)
        x, y, w, h = m["rect"]
        H, W = img.shape[:2]
        P = 24  # Rand mitrechnen, damit die Vorschau dem Export gleicht
        x0, y0, x1, y1 = max(0, x - P), max(0, y - P), min(W, x + w + P), min(H, y + h + P)
        s = m["settings"]
        cx, cy, cw, ch = pipeline.crop_px(s["crop"], W, H)
        f = pipeline.target_size(cw, ch, s)[2]
        src = np.ascontiguousarray(img[y0:y1, x0:x1])
        plan = (max(1, round(src.shape[1] * f)), max(1, round(src.shape[0] * f)), f)
        sc = pipeline.Scratch()
        try:
            r = pipeline.enhance(self.engine(), src, s, sc, full=(W, H), off=(x0, y0), mask=m.get("mask"), faces=m.get("faces") or (),
                                 noise=m.get("noise"), progress=prog, cancel=cancel, plan=plan)
            a, b = round((x - x0) * f), round((y - y0) * f)
            return dict(rect=(x, y, w, h), image=np.array(r[b:b + max(1, round(h * f)), a:a + max(1, round(w * f))]), factor=f)
        finally:
            sc.close()

    def op_erase(self, m, prog, cancel):
        from . import vision
        d, img = self._img(m)
        mask = np.unpackbits(m["mask"], count=img.shape[0] * img.shape[1]).reshape(img.shape[:2]) * 255
        return vision.erase(self.engine(), img, mask, lambda p: prog("erase", p), cancel)

    def op_dust(self, m, prog, cancel):
        from . import vision
        d, img = self._img(m)
        prog("dust", .2)
        k = vision.dust_mask(img, m["sens"], vision.find_faces(self.engine(), img, verify=False))  # auch Tieraugen schonen
        return np.packbits(k > 0), k.shape

    def op_export(self, m, prog, cancel):
        from . import pipeline
        key = (m["path"], m["rot"], m["flip"])
        loaded = None
        if self.cur and self.cur[0] == key:
            d, img = self._img(m)
            loaded = dict(d, rgb=img)
        else:
            self.cur = None  # Speicher fuer den Stapel freigeben
        pt = () if loaded else m["patches"]
        return pipeline.export(self.engine(), m["path"], m["settings"], m["export"], rot=m["rot"], flip=m["flip"], patches=pt,
                               auto=m["auto"], progress=prog, cancel=cancel, loaded=loaded)


def crash_log():
    """Bei einem Treiberabsturz die Stelle protokollieren. Die Oberflaeche faengt den Absturz selbst ab."""
    import ctypes
    import faulthandler
    from . import __version__
    from .pipeline import cache_dir
    try:
        p = os.path.join(cache_dir(), "absturz.log")
        f = open(p, "a" if os.path.exists(p) and os.path.getsize(p) < 200000 else "w")
        f.write(f"Upscalinator {__version__}, KI-Prozess {os.getpid()}\n")
        f.flush()
        faulthandler.enable(f)
        if sys.platform == "win32":
            ctypes.windll.kernel32.SetErrorMode(3)
        else:
            ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # kein Systemdialog fuer den ersetzbaren Hilfsprozess
        return f
    except Exception:
        return None


def main(conn, cancel, device, tile, cpu_only=()):
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    log = crash_log()  # noqa: F841 - Datei muss offen bleiben
    try:  # Oberflaeche hat Vorrang
        if sys.platform == "win32":
            import ctypes
            k = ctypes.windll.kernel32
            k.GetCurrentProcess.restype = ctypes.c_void_p
            k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)  # niedriger als normal
        else:
            os.nice(5)
    except OSError:
        pass
    try:
        Worker(conn, cancel, device, tile, cpu_only).loop()
    except (BrokenPipeError, ConnectionResetError):
        pass
    sys.stdout.flush()
    os._exit(0)  # Treiber-Abbau ueberspringen, der bei manchen Vulkan-Treibern haengt
