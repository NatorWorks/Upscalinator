"""Verbindung zum KI-Prozess mit automatischem Neustart."""
import multiprocessing as mp
import threading

from PySide6.QtCore import QObject, Signal


class Link(QObject):
    message = Signal(dict)
    crashed = Signal(str)  # "": Neustart, "cpu": ab jetzt CPU, sonst Name des Netzes, das auf die CPU wechselt

    def __init__(self, device="auto", tile=0, cpu_only=()):
        super().__init__()
        self.ctx = mp.get_context("spawn")
        self.device, self.tile = device, tile
        self.cpu_only = set(cpu_only)
        self.net = ""
        self.gen = 0
        self.rid = 0
        self.crashes = 0
        self.pending = {}
        self._epoch = 0
        self._crash.connect(self._on_crash)
        self.start()

    _crash = Signal(int)

    def start(self):
        from .worker import main
        self._epoch += 1
        a, b = self.ctx.Pipe()
        self.ev = self.ctx.Value("q", self.gen)
        self.p = self.ctx.Process(target=main, args=(b, self.ev, self.device, self.tile, tuple(self.cpu_only)), daemon=True)
        self.p.start()
        b.close()
        self.conn = a
        threading.Thread(target=self._read, args=(a, self._epoch), daemon=True).start()

    def _read(self, conn, ep):
        while True:
            try:
                m = conn.recv()
            except (EOFError, OSError):
                break
            except Exception as e:  # beschaedigte Nachricht
                print("Verbindung:", e)
                break
            if m["type"] == "using":
                self.net = m["net"]
                continue
            if m["type"] in ("done", "error", "cancelled"):
                self.net = ""
            try:
                self.message.emit(m)
            except RuntimeError:
                return
        try:
            self._crash.emit(ep)
        except RuntimeError:
            pass

    def _on_crash(self, ep):
        if ep != self._epoch:
            return
        what, self.net = self.net, ""
        if what and what not in self.cpu_only and self.device != "cpu":
            self.cpu_only.add(what)  # nur diesen KI-Schritt auf die CPU verlegen
        else:
            self.crashes += 1
            what = "cpu" if self.crashes >= 2 and self.device != "cpu" else ""
            if what:
                self.device = "cpu"
        lost, self.pending = list(self.pending.items()), {}
        self.start()
        self.crashed.emit(what)
        for rid, op in lost:
            self.message.emit(dict(type="error", id=rid, op=op, text="crash"))

    def ask(self, op, **k):
        self.gen += 1
        self.rid += 1
        self.pending[self.rid] = op
        try:
            self.conn.send(dict(op=op, id=self.rid, gen=self.gen, **k))
        except (BrokenPipeError, OSError):
            pass  # Neustart ist bereits unterwegs, _on_crash meldet den Verlust
        return self.rid

    def cancel(self):
        """Alles bisher Angefragte abbrechen."""
        self.ev.value = self.gen

    def restart(self, device, tile):
        self.device, self.tile, self.crashes = device, tile, 0
        self.cpu_only, self.net = set(), ""
        old, lost = self.p, list(self.pending.items())
        self.pending = {}
        self._epoch += 1
        old.kill()
        self.start()
        for rid, op in lost:
            self.message.emit(dict(type="cancelled", id=rid, op=op))

    def stop(self):
        self._epoch += 1
        try:
            self.cancel()
            self.conn.send(dict(op="quit"))
        except Exception:
            pass
        self.p.join(1.0)
        if self.p.is_alive():
            self.p.kill()
