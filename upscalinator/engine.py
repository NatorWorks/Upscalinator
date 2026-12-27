"""KI-Engine: ncnn/Vulkan auf Intel-, AMD- und NVIDIA-GPUs, mit CPU-Ausweichpfad."""
import math
import os
import sys
import threading

import cv2
import numpy as np

MODELS = os.environ.get("UPSCALINATOR_MODELS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
THREADS = max(1, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)


class Cancelled(Exception):
    pass


class EngineError(RuntimeError):
    pass


def gpus():
    """Liste (Index, Name, Typ). Typ: 0 dediziert, 1 integriert, 2 virtuell, 3 CPU (llvmpipe)."""
    try:
        import ncnn
        n = ncnn.get_gpu_count()
        return [(i, ncnn.get_gpu_info(i).device_name(), ncnn.get_gpu_info(i).type()) for i in range(n)]
    except Exception as e:  # kein Vulkan
        print("Vulkan nicht verfuegbar:", e, file=sys.stderr)
        return []


class Engine:
    """device: 'auto', 'cpu' oder GPU-Index (int/str)."""

    def __init__(self, device="auto", tile=0, log=None, cpu_only=(), using=None):
        """cpu_only: Netze, die auf dieser GPU schon abgestuerzt sind. using(name): Meldung vor jedem GPU-Netzwechsel."""
        import ncnn
        self.cpu_only = set(cpu_only)
        self.using = using or (lambda *_: None)
        self.active = None
        self.told = None
        self.alloc = None
        self.ncnn = ncnn
        self.log = log or (lambda *_: None)
        self.nets = {}
        self.cpu_nets = {}
        self.tile = int(tile or 0)
        self.gpu = None
        self.name = "CPU"
        self.fallbacks = 0
        soft = os.environ.get("UPSCALINATOR_ALLOW_SOFTWARE_GPU") == "1"
        if device != "cpu":
            g = gpus()
            if device == "auto":
                real = [d for d in g if d[2] != 3 or soft]
                real.sort(key=lambda d: {0: 0, 1: 1, 2: 2}.get(d[2], 3))
                for d in real:
                    if self._try(d):
                        break
            else:
                hit = [d for d in g if str(d[0]) == str(device)]
                if hit:
                    self._try(hit[0])

    def _try(self, d):
        self.gpu, self.name, self.kind = d
        self.alloc = self.active = None
        if self.self_test():
            try:
                if self.ncnn.get_gpu_device(self.gpu).get_heap_budget() < 1700:
                    self.cpu_only.add("gesicht")  # braucht rund 1,3 GB
            except Exception:
                pass
            return True
        self.log(f"GPU {self.name}: Selbsttest fehlgeschlagen, wird nicht verwendet")
        self.gpu, self.name = None, "CPU"
        self.nets.clear()
        return False

    def self_test(self):
        x = cv2.resize(np.random.default_rng(3).random((8, 8, 3), np.float32), (48, 48), interpolation=cv2.INTER_CUBIC)
        try:
            a = self._run("schnell", [x], gpu=True)
            b = self._run("schnell", [x], gpu=False)
            return a is not None and np.isfinite(a).all() and float(np.abs(a - b).mean()) < 0.02
        except Exception as e:
            self.log(f"GPU-Selbsttest: {e}")
            return False

    # ---- Netze -----------------------------------------------------------
    def _net(self, name, gpu):
        cache = self.nets if gpu else self.cpu_nets
        if gpu and self.active != name:
            self.release()  # Arbeitsspeicher des vorigen Netzes auf der Karte freigeben
            self.active = name
        if name in cache:
            return cache[name]
        heavy = {"detail", "foto", "kunst", "schnell", "gesicht", "loeschen"}
        if name in heavy:  # nur ein grosses Netz gleichzeitig im Grafikspeicher
            for k in [k for k in cache if k in heavy and k != name]:
                cache.pop(k).clear()
        n = self.ncnn.Net()
        n.opt.use_vulkan_compute = bool(gpu)
        n.opt.num_threads = THREADS
        n.opt.use_fp16_arithmetic = False
        n.opt.use_bf16_storage = False
        if name == "gesicht":  # Zwischenwerte > 65504 laufen in fp16 ueber
            n.opt.use_fp16_storage = n.opt.use_fp16_packed = False
            if gpu:  # Winograd wuerde 1,2 GB Grafikspeicher zusaetzlich belegen
                n.opt.use_winograd_convolution = False
        if gpu:
            n.set_vulkan_device(self.gpu)
            if self.alloc is None:
                dev = self.ncnn.get_gpu_device(self.gpu)
                self.alloc = (self.ncnn.VkBlobAllocator(dev), self.ncnn.VkStagingAllocator(dev))
            n.opt.blob_vkallocator = n.opt.workspace_vkallocator = self.alloc[0]
            n.opt.staging_vkallocator = self.alloc[1]
        base = os.path.join(MODELS, name)
        if not os.path.exists(base + ".bin"):
            raise EngineError(f"KI-Modell fehlt: {base}.bin")
        if n.load_param(base + ".param") or n.load_model(base + ".bin"):
            raise EngineError(f"KI-Modell konnte nicht geladen werden: {name}")
        cache[name] = n
        return n

    def release(self):
        """Zwischenspeicher auf der Grafikkarte leeren (ncnn behaelt ihn sonst dauerhaft)."""
        for a in self.alloc or ():
            a.clear()

    def _run(self, name, inputs, outs=("out0",), gpu=None):
        """inputs: HWC-float32-Arrays. Rueckgabe HWC (oder Liste)."""
        gpu = self.gpu is not None if gpu is None else gpu
        net = self._net(name, gpu)
        ex = net.create_extractor()
        keep = []
        for i, a in enumerate(inputs):
            a = np.ascontiguousarray(a.transpose(2, 0, 1), dtype=np.float32)
            keep.append(a)
            if ex.input(f"in{i}", self.ncnn.Mat(a).clone()):
                raise EngineError(f"{name}: Eingabe abgelehnt")
        res = []
        for o in outs:
            r, m = ex.extract(o)
            if r:
                raise EngineError(f"{name}: Berechnung fehlgeschlagen (Code {r})")
            y = np.array(m)
            res.append(y.transpose(1, 2, 0).copy() if y.ndim == 3 else y.copy())
            del m
        del ex
        return res[0] if len(outs) == 1 else res

    def run(self, name, inputs, outs=("out0",)):
        """Mit Pruefung: liefert die GPU Unsinn oder faellt aus, rechnet die CPU nach."""
        on_gpu = self.gpu is not None and name not in self.cpu_only
        if self.told != (name if on_gpu else ""):
            self.told = name if on_gpu else ""
            self.using(self.told)
        if not on_gpu:
            return self._run(name, inputs, outs, False)
        if os.environ.get("UPSCALINATOR_TEST_CRASH") == name:  # nur fuer den automatischen Test
            os.kill(os.getpid(), 11)
        try:
            r = self._run(name, inputs, outs, True)
            chk = r if isinstance(r, list) else [r]
            if all(np.isfinite(c).all() and c.size for c in chk):
                return r
            why = "ungueltige Werte"
        except EngineError as e:
            why = str(e)
        self.fallbacks += 1
        self.log(f"GPU-Problem ({why}) - Kachel wird auf der CPU berechnet")
        if self.fallbacks >= 3:
            self.log("GPU wird fuer diese Sitzung abgeschaltet")
            self.gpu = None
            self.nets.clear()
            self.release()
            self.name = "CPU"
        return self._run(name, inputs, outs, False)

    def tile_size(self, name):
        light = name in ("rauschen", "schaerfe")
        if self.tile:
            return max(64, min(1024, self.tile)) * (2 if light else 1)
        if self.gpu is None or name in self.cpu_only:
            return 384 if light else 192
        try:
            mb = self.ncnn.get_gpu_device(self.gpu).get_heap_budget()
        except Exception:
            mb = 2000
        if self.kind == 1:
            mb = min(mb, 4000)
        t = 384 if mb > 11000 else 256 if mb > 5500 else 192 if mb > 2400 else 128 if mb > 900 else 64
        return min(1024, t * 3) if light else t

    # ---- Kacheln -----------------------------------------------------------
    def tiled(self, name, src, dst, scale=1, out_scale=None, cond=None, strength=None, progress=None, cancel=None):
        """src/dst: HxWx3 uint16. scale: Netzfaktor, out_scale: gewuenschter ganzzahliger Teiler-Faktor.
        cond: Liste konstanter Zusatzkarten (halbe Aufloesung). strength: 0..1 oder HxW-Maske (float32)."""
        H, W = src.shape[:2]
        out_scale = out_scale or scale
        red = scale // out_scale
        T = self.tile_size(name)
        P = 40 if cond is not None else 16
        T += T % 2
        nx, ny = math.ceil(W / T), math.ceil(H / T)
        k = 0
        for iy in range(ny):
            for ix in range(nx):
                if cancel and cancel():
                    raise Cancelled()
                x0, y0 = ix * T, iy * T
                x1, y1 = min(W, x0 + T), min(H, y0 + T)
                a, b, c, d = max(0, x0 - P), max(0, y0 - P), min(W, x1 + P), min(H, y1 + P)
                t = np.asarray(src[b:d, a:c]).astype(np.float32) / 65535.0
                # einheitliche Kachelgroesse: am Bildrand spiegeln
                want_w, want_h = (T if nx > 1 else (W + 3) // 4 * 4) + 2 * P, (T if ny > 1 else (H + 3) // 4 * 4) + 2 * P
                L, O = P - (x0 - a), P - (y0 - b)
                big = _pad(t, O, want_h - O - t.shape[0], L, want_w - L - t.shape[1])
                ins = [big]
                if cond is not None:
                    ins.append(np.broadcast_to(np.asarray(cond, np.float32), (want_h // 2, want_w // 2, len(cond))).copy())
                y = self.run(name, ins)
                if scale > 1:
                    y = keep_color(y, big, scale)
                y = y[P * scale:(P + y1 - y0) * scale, P * scale:(P + x1 - x0) * scale]
                w, h = (x1 - x0) * out_scale, (y1 - y0) * out_scale
                if red > 1:
                    y = cv2.resize(y, (w, h), interpolation=cv2.INTER_AREA)
                if strength is not None:
                    ref = big
                    if out_scale > 1:
                        ref = cv2.resize(big, None, fx=out_scale, fy=out_scale, interpolation=cv2.INTER_CUBIC)
                    ref = ref[P * out_scale:P * out_scale + h, P * out_scale:P * out_scale + w]
                    m = strength if np.isscalar(strength) else strength(x0, y0, x1, y1)[..., None]
                    y = ref + (y - ref) * m
                dst[y0 * out_scale:y0 * out_scale + h, x0 * out_scale:x0 * out_scale + w] = to16(y)
                k += 1
                if progress:
                    progress(k / (nx * ny))
        return dst

    def close(self):
        self.release()
        for c in (self.nets, self.cpu_nets):
            for n in c.values():
                n.clear()
            c.clear()


def keep_color(y, src, scale):
    """Farbe und Grundhelligkeit des Originals erhalten: grossflaechige Abweichung der KI abziehen."""
    small = cv2.resize(y, (src.shape[1], src.shape[0]), interpolation=cv2.INTER_AREA)
    d = cv2.GaussianBlur(src - small, (31, 31), 5)
    return y + cv2.resize(d, (y.shape[1], y.shape[0]), interpolation=cv2.INTER_LINEAR)


def _pad(t, top, bot, left, right):
    """Spiegeln, auch wenn der Rand groesser als das Bild ist."""
    h, w = t.shape[:2]
    if min(h, w) > max(top, bot, left, right) + 1:
        return cv2.copyMakeBorder(t, top, bot, left, right, cv2.BORDER_REFLECT_101)
    return np.pad(t, ((top, bot), (left, right), (0, 0)), "symmetric")


def to16(y):
    return (np.clip(y, 0, 1) * 65535.0 + 0.5).astype(np.uint16)
