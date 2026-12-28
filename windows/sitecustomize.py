"""Anpassungen fuer Windows, laufen vor jedem Programmteil:
- Fensterprogramme haben keine Ausgabe; Meldungen gehen ins Leere statt einen Fehler auszuloesen.
- Hilfsprozesse pruefen Grafiktreiber und duerfen abstuerzen. Windows soll dafuer kein Fenster zeigen.
- Beim Beenden wird der Abbau der Grafiktreiber uebersprungen, der bei manchen Treibern abstuerzt.
- Abstuerze stehen mit Programmstelle in %LOCALAPPDATA%\\NatorWorks\\<Programm>-absturz.txt."""
import atexit, ctypes, os, sys
for _n in ("stdout", "stderr"):
    if getattr(sys, _n) is None: setattr(sys, _n, open(os.devnull, "w", encoding="utf-8"))
_k = ctypes.WinDLL("kernel32"); _k.GetCurrentProcess.restype = ctypes.c_void_p; _k.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
_a = sys.orig_argv[1:]
if _a[:2] == ["-X", "utf8"]: _a = _a[2:]
_eigen = os.path.splitext(os.path.basename(sys.executable))[0]
_helfer = not (_a[:1] == ["-m"] and _a[1:2] == [_eigen.lower()]) or any(x in ("--gpu-test", "--ki-test", "--gpu-probe", "--gpu-worker", "--probe-gpu", "--worker") for x in _a[2:3])
if _helfer: _k.SetErrorMode(3)


def _protokoll():
    import faulthandler, platform, time
    d = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "NatorWorks"); os.makedirs(d, exist_ok=True); p = os.path.join(d, _eigen + "-absturz.txt")
    f = open(p, "a" if os.path.exists(p) and os.path.getsize(p) < 200000 else "w", encoding="utf-8")
    f.write(f"\n{time.strftime('%d.%m.%Y %H:%M:%S')} {_eigen} {'Hilfsprozess ' + ' '.join(_a)[:120] if _helfer else 'Start'}, Windows {platform.version()}, {os.environ.get('PROCESSOR_IDENTIFIER', '')}\n"); f.flush()
    faulthandler.enable(f); return f


try: _f = _protokoll()
except Exception: _f = None


def _ende(code=0):
    for s in (sys.stdout, sys.stderr):
        try: s.flush()
        except Exception: pass
    _k.TerminateProcess(_k.GetCurrentProcess(), int(code) & 0xffffffff)


def _schluss():     # laeuft als Letztes, nach allen Aufraeumarbeiten des Programms
    q = sys.modules.get("PySide6.QtCore")
    if q:
        import gc
        for o in gc.get_objects():
            try:
                if type(o) is q.QSettings: o.sync()
            except Exception: pass
    _ende(1 if getattr(sys, "last_exc", None) else _code[0])


_code, _exit = [0], sys.exit


def _merken(c=None, /):     # Rueckgabewert behalten, z. B. fuer die Befehlszeile
    _code[0] = 0 if c is None else c if isinstance(c, int) else 1
    _exit(c)


sys.exit = _merken
os._exit = _ende
atexit.register(_schluss)
