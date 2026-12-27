"""Bilder laden und speichern: JPG, PNG, TIFF, WebP, AVIF, HEIC, JPEG XL, BMP und Kamera-RAW."""
import io
import os
import struct
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps

from . import color

Image.MAX_IMAGE_PIXELS = None
RAW = ("dng cr2 cr3 crw nef nrw arw srf sr2 raf orf rw2 rwl pef ptx srw x3f 3fr fff iiq mrw erf kdc dcr mos mef raw "
       "gpr cap bay").split()
STD = "jpg jpeg jpe jfif png tif tiff webp bmp avif heic heif jxl gif ppm pgm tga".split()
EXTS = tuple("." + e for e in STD + RAW)


class ImageError(RuntimeError):
    pass


def imread(path, flags):
    """cv2.imread, das unter Windows auch Umlaute im Pfad vertraegt"""
    if sys.platform != "win32": return cv2.imread(path, flags)
    a = np.fromfile(path, np.uint8)
    return cv2.imdecode(a, flags) if a.size else None


def is_raw(p):
    return os.path.splitext(p)[1].lower().lstrip(".") in RAW


def _u16(a):
    a = np.asarray(a)
    if a.dtype == np.uint8:
        return a.astype(np.uint16) * 257
    if a.dtype == np.uint16:
        return a
    if a.dtype == bool:
        return a.astype(np.uint16) * 65535
    if a.dtype.kind == "f":
        a = np.nan_to_num(a.astype(np.float32), nan=0, posinf=1, neginf=0)
        m = float(a.max()) if a.size else 1.0
        return (np.clip(a / (m if m > 1.0 else 1.0), 0, 1) * 65535 + .5).astype(np.uint16)
    if a.dtype.kind in "ui":
        lo, hi = int(a.min()), max(1, int(a.max()))
        return (np.clip(a.astype(np.float64), 0, None) / (hi if hi > 65535 else 65535) * 65535).astype(np.uint16)
    raise ImageError(f"Nicht unterstützter Datentyp {a.dtype}")


def _to_srgb(a16, profile):
    """Eingebettetes ICC-Profil nach sRGB umrechnen - in 16 Bit ueber lcms (imagecodecs) bzw. Pillow."""
    if not profile:
        return a16
    try:
        name = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(profile))).strip().lower()
        if name.startswith("srgb"):
            return a16
        import imagecodecs
        out = np.empty_like(a16)
        dst = imagecodecs.cms_profile("srgb")
        for y in range(0, a16.shape[0], 512):
            out[y:y + 512] = imagecodecs.cms_transform(np.ascontiguousarray(a16[y:y + 512]), profile, dst, colorspace="rgb",
                                                       outcolorspace="rgb", outdtype="uint16")
        return out
    except Exception as e:
        print("Farbprofil uebergangen:", e)
        return a16


def load(path):
    """-> dict(rgb uint16 HxWx3 in sRGB, alpha uint16|None, exif bytes|None, dpi, bits, iso, raw)"""
    if not os.path.isfile(path):
        raise ImageError("Datei nicht gefunden")
    info = dict(alpha=None, exif=None, dpi=None, bits=8, iso=None, raw=False)
    try:
        if is_raw(path):
            rgb = _load_raw(path, info)
        else:
            rgb = _load_std(path, info)
    except ImageError:
        raise
    except MemoryError:
        raise ImageError("Zu wenig Arbeitsspeicher für dieses Bild")
    except Exception as e:
        print(f"{path}: {type(e).__name__}: {e}", file=sys.stderr)
        raise ImageError("Datei ist beschädigt oder kein unterstütztes Bild")
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1:
        raise ImageError("Unbekannter Bildaufbau")
    info["rgb"] = np.ascontiguousarray(rgb)
    return info


def _load_raw(path, info):
    import rawpy
    with rawpy.imread(path) as r:
        a = r.postprocess(use_camera_wb=True, output_bps=16, no_auto_bright=False, auto_bright_thr=0.002,
                          output_color=rawpy.ColorSpace.sRGB, gamma=(2.4, 12.92))
    info.update(bits=16, raw=True)
    try:
        with Image.open(path) as im:
            ex = im.getexif()
            info["iso"] = _iso(ex)
            keep = Image.Exif()
            for k in (271, 272, 306, 315, 33432):
                if k in ex:
                    keep[k] = ex[k]
            info["exif"] = keep.tobytes()
    except Exception:
        pass
    return a


def _iso(ex):
    try:
        v = ex.get_ifd(0x8769).get(34855)
        return int(v[0] if isinstance(v, (tuple, list)) else v)
    except Exception:
        return None


def _load_std(path, info):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".heic", ".heif"):
        import pillow_heif
        pillow_heif.register_heif_opener()
    if ext == ".jxl":
        import imagecodecs
        with open(path, "rb") as f:
            a = imagecodecs.jpegxl_decode(f.read())
        info["bits"] = 8 if a.dtype == np.uint8 else 16
        return _split(_u16(a), info)
    if ext in (".tif", ".tiff"):
        r = _load_tiff(path, info)
        if r is not None:
            return r
    with Image.open(path) as im:
        info["dpi"] = _dpi(im.info.get("dpi"))
        ex = im.getexif()
        orient = ex.get(274, 1)
        info["iso"] = _iso(ex)
        if len(ex):
            info["exif"] = im.info.get("exif") or ex.tobytes()
        prof = im.info.get("icc_profile")
        deep = im.format == "PNG" and _png_depth(path) == 16
        if deep:
            a = imread(path, cv2.IMREAD_UNCHANGED | cv2.IMREAD_IGNORE_ORIENTATION)
            if a is None:
                raise ImageError("PNG beschädigt")
            if a.ndim == 3:
                a = cv2.cvtColor(a, cv2.COLOR_BGRA2RGBA if a.shape[2] == 4 else cv2.COLOR_BGR2RGB)
            info["bits"] = 16
        else:
            im.load()
            if im.mode in ("CMYK", "YCCK", "LAB"):
                try:
                    if not prof:
                        raise ValueError
                    im = ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(prof)), ImageCms.createProfile("sRGB"),
                                                   outputMode="RGB")
                except Exception:
                    im = im.convert("RGB")
                prof = None
            elif im.mode.startswith("I;16") or im.mode in ("I", "F"):
                info["bits"] = 16
            elif im.mode == "P" or im.mode == "PA" or "transparency" in im.info:
                im = im.convert("RGBA")
            elif im.mode not in ("RGB", "RGBA", "L", "LA"):
                im = im.convert("RGB")
            a = np.asarray(im)
    a = _split(_u16(a), info)
    a = _to_srgb(a, prof)
    a = _orient(a, orient)
    if info["alpha"] is not None:
        info["alpha"] = _orient(info["alpha"], orient)
    return a


def _load_tiff(path, info):
    import tifffile
    try:
        with tifffile.TiffFile(path) as t:
            p = t.pages[0]
            if p.photometric.name not in ("RGB", "MINISBLACK", "MINISWHITE") or p.dtype is None:
                return None
            a = p.asarray()
            if p.planarconfig == 2 and a.ndim == 3 and a.shape[0] in (3, 4):
                a = a.transpose(1, 2, 0)
            if p.photometric.name == "MINISWHITE" and a.dtype.kind == "u":
                a = np.iinfo(a.dtype).max - a
            tg = p.tags
            prof = tg[34675].value if 34675 in tg else None
            orient = int(tg[274].value) if 274 in tg else 1
            info["bits"] = 8 if a.dtype == np.uint8 else 16
            if 282 in tg:
                n, d = tg[282].value
                u = int(tg[296].value) if 296 in tg else 2
                info["dpi"] = _dpi((n / d * (2.54 if u == 3 else 1),) * 2) if d else None
    except Exception:
        return None
    a = _split(_u16(a), info)
    a = _to_srgb(a, bytes(prof) if prof else None)
    if info["alpha"] is not None:
        info["alpha"] = _orient(info["alpha"], orient)
    return _orient(a, orient)


def _split(a, info):
    if a.ndim == 2:
        return np.repeat(a[..., None], 3, 2)
    c = a.shape[2]
    if c in (2, 4):
        al = a[..., -1]
        if al.min() < 65535:
            info["alpha"] = np.ascontiguousarray(al)
    if c <= 2:
        return np.repeat(a[..., :1], 3, 2)
    return a[..., :3]


def _orient(a, o):
    f = {2: lambda a: a[:, ::-1], 3: lambda a: a[::-1, ::-1], 4: lambda a: a[::-1], 5: lambda a: a.swapaxes(0, 1),
         6: lambda a: np.rot90(a, -1), 7: lambda a: np.rot90(a.swapaxes(0, 1), 2),
         8: lambda a: np.rot90(a, 1)}.get(o)
    return np.ascontiguousarray(f(a)) if f else a


def _dpi(d):
    try:
        v = float(d[0])
        return round(v) if 1 < v < 5000 else None
    except Exception:
        return None


def _png_depth(p):
    with open(p, "rb") as f:
        h = f.read(26)
    return h[24] if h[:4] == b"\x89PNG" else 8


def thumb(path, size=160):
    """Schnelle Vorschau (uint8 RGB)."""
    if is_raw(path):
        import rawpy
        with rawpy.imread(path) as r:
            try:
                t = r.extract_thumb()
                if t.format == rawpy.ThumbFormat.JPEG:
                    im = Image.open(io.BytesIO(t.data))
                    im.draft("RGB", (size * 2, size * 2))
                    im = ImageOps.exif_transpose(im)
                else:
                    im = Image.fromarray(t.data)
            except Exception:
                im = Image.fromarray(r.postprocess(half_size=True, use_camera_wb=True))
    elif os.path.splitext(path)[1].lower() == ".jxl":
        im = Image.fromarray((load(path)["rgb"] >> 8).astype(np.uint8))
    else:
        if path.lower().endswith((".heic", ".heif")):
            import pillow_heif
            pillow_heif.register_heif_opener()
        try:
            im = Image.open(path)
            if im.mode.startswith("I") or im.mode == "F":
                raise ValueError
            im.draft("RGB", (size * 2, size * 2))
            im = ImageOps.exif_transpose(im)
        except Exception:
            im = Image.fromarray((load(path)["rgb"] >> 8).astype(np.uint8))
    im = im.convert("RGB")
    im.thumbnail((size, size), Image.LANCZOS)
    return np.asarray(im)


# ---- Speichern --------------------------------------------------------------
def _exif_for(exif, w, h, dpi):
    e = Image.Exif()
    if exif:
        try:
            e.load(exif)
        except Exception:
            e = Image.Exif()
    for k in (274, 256, 257, 273, 279, 330, 700, 34377, 513, 514, 50341):
        if k in e:
            del e[k]
    e[274] = 1
    e[305] = "Upscalinator"
    e[282], e[283], e[296] = float(dpi), float(dpi), 2
    try:
        sub = e.get_ifd(0x8769)
        sub.pop(37500, None)  # MakerNote
        sub[40962], sub[40963], sub[40961] = w, h, 1
    except Exception:
        pass
    try:
        b = e.tobytes()
        return b if len(b) < 60000 else None
    except Exception:
        return None


def png_write(path, rows, w, h, bits, channels, icc=None, dpi=300, exif=None, cicp=None, cancel=None):
    """Speichersparender PNG-Schreiber: rows(y0,y1) liefert uint8/uint16-Zeilen. Fuer sehr grosse Bilder."""
    def chunk(f, t, d):
        f.write(struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(d, zlib.crc32(t))))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        chunk(f, b"IHDR", struct.pack(">IIBBBBB", w, h, bits, {3: 2, 4: 6, 1: 0}[channels], 0, 0, 0))
        if cicp:
            chunk(f, b"cICP", bytes(cicp))
        elif icc:
            chunk(f, b"iCCP", b"ICC\0\0" + zlib.compress(icc, 9))
        ppm = round(dpi / .0254)
        chunk(f, b"pHYs", struct.pack(">IIB", ppm, ppm, 1))
        if exif:
            chunk(f, b"eXIf", exif[6:] if exif[:6] == b"Exif\0\0" else exif)
        step = max(1, min(h, (4 << 20) // max(1, w * channels * bits // 8)))
        prev = np.zeros((1, w * channels * bits // 8), np.uint8)
        adler = 1

        def enc(raw, last):
            c = zlib.compressobj(4, zlib.DEFLATED, -15, 9)
            return c.compress(raw) + c.flush(zlib.Z_FINISH if last else zlib.Z_FULL_FLUSH)
        first, pend = True, []
        with ThreadPoolExecutor(max(1, min(8, os.cpu_count() or 1))) as ex:
            def drain(n):
                nonlocal first
                while len(pend) > n:
                    d = pend.pop(0).result()
                    chunk(f, b"IDAT", (b"\x78\x5e" if first else b"") + d)
                    first = False
            for y in range(0, h, step):
                if cancel and cancel():
                    from .engine import Cancelled
                    raise Cancelled()
                a = rows(y, min(h, y + step))
                a = np.ascontiguousarray(a.astype(">u2") if bits == 16 else a).view(np.uint8).reshape(a.shape[0], -1)
                up = np.concatenate([prev, a[:-1]])
                prev = a[-1:].copy()
                raw = np.empty((a.shape[0], a.shape[1] + 1), np.uint8)
                raw[:, 0] = 2
                raw[:, 1:] = a - up
                raw = raw.tobytes()
                adler = zlib.adler32(raw, adler)
                pend.append(ex.submit(enc, raw, y + step >= h))
                drain(6)
            drain(0)
        chunk(f, b"IDAT", struct.pack(">I", adler))
        chunk(f, b"IEND", b"")


LIMITS = {"jpg": 65500, "webp": 16383, "avif": 65535, "png": 2 ** 31 - 1, "tif": 2 ** 31 - 1}


def save(path, rows, w, h, ex, exif=None, alpha=None, hdr=False, cancel=None):
    """rows(y0,y1) -> float32-RGB 0..1, bereits im Zielfarbraum bzw. als HDR-Signal kodiert."""
    fmt = ex["format"]
    if max(w, h) > LIMITS[fmt]:
        raise ImageError(f"{fmt.upper()} erlaubt höchstens {LIMITS[fmt]} Pixel je Seite - bitte PNG oder TIFF wählen")
    if hdr and fmt not in ("png", "avif"):
        raise ImageError("HDR wird nur als AVIF (10 Bit) oder PNG (16 Bit) gespeichert")
    bits = 16 if hdr or (ex["bits"] == 16 and fmt in ("png", "tif")) else 8
    q, dpi = int(ex["quality"]), int(ex["dpi"])
    prof = None if hdr else color.icc(ex["space"])
    ebytes = _exif_for(exif if ex["keep_exif"] else None, w, h, dpi)
    use_a = alpha is not None and fmt in ("png", "tif", "webp", "avif")
    noise = np.random.default_rng(1)
    mx = 65535 if bits == 16 else 255

    def out(y0, y1, mx=mx, dt=np.uint16 if bits == 16 else np.uint8):
        a = rows(y0, y1)
        d = .5 if mx > 255 else .5 + (noise.random(a.shape[:2] + (1,), np.float32) - .5) * .6  # Dithering gegen Streifen
        a = np.clip(a * mx + d, 0, mx).astype(dt)
        if use_a:
            al = np.asarray(alpha[y0:y1]).astype(np.float32) / 65535
            a = np.dstack([a, np.clip(al * mx + .5, 0, mx).astype(dt)])
        return a

    def full(**k):
        first = out(0, min(h, 256), **k)
        r = np.empty((h, w, first.shape[2]), first.dtype)
        r[:first.shape[0]] = first
        for y in range(256, h, 256):
            if cancel and cancel():
                from .engine import Cancelled
                raise Cancelled()
            r[y:y + 256] = out(y, min(h, y + 256), **k)
        return r
    tmp = os.path.join(os.path.dirname(path) or ".", f".{os.path.basename(path)}.{os.getpid()}.part")
    try:
        if fmt == "png":
            png_write(tmp, out, w, h, bits, 4 if use_a else 3, prof, dpi, ebytes, (9, 16, 0, 1) if hdr else None, cancel)
        elif fmt == "tif":
            import tifffile
            n = 4 if use_a else 3
            raw = w * h * n * bits // 8
            dt = np.uint16 if bits == 16 else np.uint8
            if raw > 1 << 30:  # sehr gross: ueber eine Datei statt im Arbeitsspeicher
                side = tmp + ".raw"
                img = np.memmap(side, dt, "w+", shape=(h, w, n))
                for y in range(0, h, 256):
                    if cancel and cancel():
                        from .engine import Cancelled
                        raise Cancelled()
                    img[y:y + 256] = out(y, min(h, y + 256))
            else:
                img = full()
            tifffile.imwrite(tmp, img, photometric="rgb", rowsperstrip=min(h, 256), compression="deflate", predictor=True,
                             bigtiff=raw > 3.9e9, extrasamples=["unassalpha"] if use_a else None, resolution=(dpi, dpi),
                             resolutionunit="INCH", software="Upscalinator", extratags=[(34675, 7, len(prof), prof, True)], metadata=None)
        elif fmt == "avif":
            import imagecodecs
            if hdr:
                a = full(mx=1023, dt=np.uint16)
                d = imagecodecs.avif_encode(a, level=q, speed=6, bitspersample=10, primaries=9, transfer=16, matrix=9, numthreads=os.cpu_count())
            else:
                a = full()
                d = imagecodecs.avif_encode(a, level=q, speed=6, bitspersample=8, primaries=12 if ex["space"] == "p3" else 1,
                                            transfer=13, matrix=1, numthreads=os.cpu_count())
            with open(tmp, "wb") as f:
                f.write(d)
        else:
            im = Image.fromarray(full())
            kw = dict(quality=q, icc_profile=prof)
            if ebytes:
                kw["exif"] = ebytes
            if fmt == "jpg":
                im.save(tmp, "JPEG", subsampling=0 if q >= 90 else 2, dpi=(dpi, dpi), optimize=max(w, h) < 12000, **kw)
            else:
                im.save(tmp, "WEBP", method=4, lossless=q >= 100, **kw)
        with open(tmp, "rb+") as f:  # Windows verlangt dafuer Schreibrecht
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        for t in (tmp, tmp + ".raw"):
            if os.path.exists(t):
                os.unlink(t)
