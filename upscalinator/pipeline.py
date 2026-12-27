"""Verarbeitungskette: Laden -> Retusche -> Zuschnitt -> Entrauschen -> Schaerfen -> Hochskalieren -> Gesichter -> Farbe -> Export"""
import os
import shutil
import sys
import tempfile

import cv2
import numpy as np

from . import color, imgio, vision
from .engine import MODELS, Cancelled, to16
from .settings import target_size

NR_GAIN = {"normal": 1.0, "strong": 1.35, "extreme": 1.8}


def cache_dir():
    d = os.path.join((os.environ.get("LOCALAPPDATA") if sys.platform == "win32" else os.environ.get("XDG_CACHE_HOME")) or os.path.expanduser("~/.cache"), "upscalinator")
    os.makedirs(d, exist_ok=True)
    return d


def free_ram():
    if sys.platform == "win32":
        import ctypes
        m = (ctypes.c_ulonglong * 8)()
        m[0] = 64  # MEMORYSTATUSEX, ullAvailPhys an Stelle 2
        return int(m[2]) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)) else 2 << 30
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError):
        return 2 << 30


class Scratch:
    """Zwischenbilder: klein im RAM, gross als Datei auf der Platte."""

    def __init__(self):
        self.dir = None

    def new(self, h, w):
        n = h * w * 6
        free = free_ram()
        if n < min(1 << 30, free // 4):
            return np.empty((h, w, 3), np.uint16)
        if self.dir is None:
            self.dir = tempfile.mkdtemp(prefix="job-", dir=cache_dir())
        need = n + (256 << 20)
        if shutil.disk_usage(self.dir).free < need:
            raise imgio.ImageError(f"Zu wenig freier Speicherplatz: {need >> 20} MB werden zwischengespeichert")
        fd, p = tempfile.mkstemp(dir=self.dir)
        os.close(fd)
        return np.memmap(p, np.uint16, "w+", shape=(h, w, 3))

    def close(self):
        if self.dir:
            shutil.rmtree(self.dir, ignore_errors=True)
            self.dir = None


def resize16(src, w, h):
    s = min(src.shape[1] / w, src.shape[0] / h)
    if (w, h) == (src.shape[1], src.shape[0]):
        return src
    return cv2.resize(np.asarray(src), (w, h), interpolation=cv2.INTER_AREA if s > 1 else cv2.INTER_LANCZOS4)


def _target(kind, mask, full, off):
    """Funktion (x0,y0,x1,y1)->Gewicht 0..1 aus kleiner Motivmaske, oder None fuer 'alles'."""
    if kind == "all" or mask is None:
        return None

    def f(x0, y0, x1, y1):
        m = color.base_at(mask, full, (off[0] + x0, off[1] + y0, x1 - x0, y1 - y0), (x1 - x0, y1 - y0))
        return m if kind == "subject" else 1 - m
    return f


def _weight(strength, tgt):
    if tgt is None:
        return None if strength >= .999 else float(strength)
    return lambda *r: tgt(*r) * float(strength)


def enhance(engine, src, s, scratch, *, full=None, off=(0, 0), mask=None, faces=(), noise=None, progress=None, cancel=None, plan=None):
    """KI-Teil auf src (uint16, bereits zugeschnitten). full/off: Lage im ganzen Bild (fuer Motivmaske, Gesichter)."""
    H, W = src.shape[:2]
    full = full or (W, H)
    tw, th, f = plan or target_size(W, H, s)
    prog = progress or (lambda *_: None)
    steps = []
    if s["nr_on"] and s["nr_strength"] > 0:
        steps.append(("denoise", 1.0))
    if s["sh_on"] and s["sh_strength"] > 0:
        steps.append(("sharpen", 1.4))
    ai = s["up_model"] != "none" and s["up_strength"] > 0
    if ai:
        k = {"schnell": 3, "kunst": 9}.get(s["up_model"], 30)
        if s["up_two_pass"]:
            steps.append(("pass1", k))
        steps.append(("upscale", k))
        if f > 4:
            steps.append(("upscale2", k * 16))
    if s["face_on"] and faces and os.path.exists(os.path.join(MODELS, "gesicht.bin")):  # Modell darf fehlen
        steps.append(("faces", 4))
    total = sum(w for _, w in steps) or 1
    done = 0.0
    cur = src

    def sub(name, w):
        return lambda p: prog(name, (done + w * p) / total)
    for name, w in steps:
        p = sub(name, w)
        p(0)
        if name == "denoise":
            # Stufe des Reglers = vermutete Rauschstaerke; bei bekannter Messung daran ausgerichtet
            base = max(4.0, noise) if noise else 14.0
            sig = np.clip(base * 2 * s["nr_strength"] * NR_GAIN[s["nr_mode"]], 0, 75) / 50
            st = 1.0 - .6 * s["nr_detail"]
            cur = engine.tiled("rauschen", cur, scratch.new(H, W), cond=[sig], strength=_weight(st, _target(s["nr_target"], mask, full, off)),
                               progress=p, cancel=cancel)
        elif name == "sharpen":
            a = s["sh_amount"]
            c = {"lens": [a, 0.0], "motion": [0.0, a], "strong": [min(1.0, a * 1.25), a * .35]}[s["sh_mode"]]
            cur = engine.tiled("schaerfe", cur, scratch.new(H, W), cond=c, strength=_weight(s["sh_strength"], _target(s["sh_target"], mask, full, off)),
                               progress=p, cancel=cancel)
        elif name == "pass1":
            cur = engine.tiled(s["up_model"], cur, scratch.new(H, W), 4, 1, strength=.7 * s["up_strength"], progress=p, cancel=cancel)
        elif name in ("upscale", "upscale2"):
            if name == "upscale":
                before, g = cur, min(f, 4.0)
            else:
                g = f / 4
            step = 1 if g <= 1 else 2 if g <= 2 else 4
            h, ww = cur.shape[:2]
            cur = engine.tiled(s["up_model"], cur, scratch.new(h * step, ww * step), 4, step,
                               strength=None if s["up_strength"] >= .999 else s["up_strength"], progress=p, cancel=cancel)
        elif name == "faces":
            if (cur.shape[1], cur.shape[0]) != (tw, th):
                cur = resize16(cur, tw, th)
            if cur is src or not cur.flags.writeable:
                cur = np.array(cur)
            ref = before if ai else (src if cur is src else cur)
            local = [x for x in faces]
            if ref.shape[:2] != (H, W):
                ref = src
            vision.restore_faces(engine, ref if ref is not cur else np.array(cur), cur, local, s, off, p, cancel)
        done += w
    if (cur.shape[1], cur.shape[0]) != (tw, th):
        cur = resize16(cur, tw, th)
    return cur


def apply_patches(img, patches):
    if not patches:
        return img
    if not img.flags.writeable:
        img = np.array(img)
    for x, y, p in patches:
        img[y:y + p.shape[0], x:x + p.shape[1]] = p
    return img


def rotate(a, rot, flip):
    if a is None:
        return None
    if flip:
        a = a[:, ::-1]
    if rot % 4:
        a = np.rot90(a, -(rot % 4))
    return np.ascontiguousarray(a)


def crop_px(crop, W, H):
    if not crop:
        return 0, 0, W, H
    x, y = min(W - 1, round(crop[0] * W)), min(H - 1, round(crop[1] * H))
    return x, y, max(1, min(W - x, round(crop[2] * W))), max(1, min(H - y, round(crop[3] * H)))


def color_rows(img, s, ex, hdr):
    """Zeilenweise Farbausgabe fuer den Export."""
    H, W = img.shape[:2]
    act = color.active(s)
    base = color.base_map(img) if act else None
    BL = 256
    memo = {}

    def block(i):
        if i in memo:
            return memo[i]
        y0, y1 = i * BL, min(H, (i + 1) * BL)
        a = np.asarray(img[y0:y1]).astype(np.float32) / 65535
        if act:
            a = color.apply(a, s, color.base_at(base, (W, H), (0, y0, W, y1 - y0), (W, y1 - y0)))
        a = color.grain(a, s, i)
        a = color.sdr_to_hdr(a, s["hdr_peak"], s["hdr_strength"]) if hdr else color.convert(a, ex["space"])
        memo.clear()
        memo[i] = a
        return a

    def rows(y0, y1):
        out = []
        y = y0
        while y < y1:
            i = y // BL
            b = block(i)
            e = min(y1, (i + 1) * BL)
            out.append(b[y - i * BL:e - i * BL])
            y = e
        return out[0] if len(out) == 1 else np.concatenate(out)
    return rows


def out_path(src, ex, reserved=()):
    folder = ex["folder"] or os.path.dirname(os.path.abspath(src))
    os.makedirs(folder, exist_ok=True)
    stem = os.path.splitext(os.path.basename(src))[0] + ex["suffix"].replace("/", "_")
    p = os.path.join(folder, stem + "." + ex["format"])
    same = os.path.exists(p) and os.path.exists(src) and os.path.samefile(p, src)
    n = 2
    while p in reserved or ((os.path.exists(p) and not ex["overwrite"]) or same):
        p = os.path.join(folder, f"{stem}-{n}.{ex['format']}")
        same = False
        n += 1
    return p


def export(engine, path, s, ex, *, rot=0, flip=False, patches=(), auto=False, fixed=(), out=None, progress=None, cancel=None, loaded=None):
    """Ein Bild komplett verarbeiten und speichern. -> (Pfad, Breite, Hoehe)"""
    prog = progress or (lambda *_: None)
    prog("load", 0)
    d = loaded or imgio.load(path)
    img = rotate(d["rgb"], rot, flip) if not loaded else d["rgb"]
    alpha = rotate(d["alpha"], rot, flip) if not loaded else d["alpha"]
    img = apply_patches(img, patches)
    H, W = img.shape[:2]
    scratch = Scratch()
    try:
        prog("analyse", 0)
        s = dict(s)
        faces, mask, noise = [], None, None
        if auto:
            faces = vision.find_faces(engine, img)
            a, note = vision.autopilot(img, d, faces)
            s.update({k: v for k, v in a.items() if k not in fixed})
            noise = note["noise"]
        if s["face_on"] and not faces:
            faces = vision.find_faces(engine, img)
        if s["nr_on"] and noise is None:
            noise = vision.measure(img, 24)["noise"]
        if (s["nr_on"] and s["nr_target"] != "all") or (s["sh_on"] and s["sh_target"] != "all"):
            mask = vision.subject_mask(engine, img)
        x, y, w, h = crop_px(s["crop"], W, H)
        if cancel and cancel():
            raise Cancelled()
        res = enhance(engine, img[y:y + h, x:x + w], s, scratch, full=(W, H), off=(x, y), mask=mask, faces=faces, noise=noise,
                      progress=lambda n, p: prog(n, p * .92), cancel=cancel)
        th, tw = res.shape[:2]
        if alpha is not None:
            alpha = cv2.resize(alpha[y:y + h, x:x + w], (tw, th), interpolation=cv2.INTER_CUBIC if tw >= w else cv2.INTER_AREA)
        prog("save", .93)
        hdr = bool(s["hdr_on"])
        ex = dict(ex)
        if hdr and ex["format"] not in ("avif", "png"):
            ex["format"] = "avif"
            if out:
                out = os.path.splitext(out)[0] + ".avif"
        p = out or out_path(path, ex)
        imgio.save(p, color_rows(res, s, ex, hdr), tw, th, ex, d["exif"], alpha, hdr, cancel)
        prog("done", 1)
        return p, tw, th
    finally:
        scratch.close()
