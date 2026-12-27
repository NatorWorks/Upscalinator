"""Licht, Farbe, Korn, HDR und Farbraeume."""
import struct

import cv2
import numpy as np

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
KEYS = ("exposure", "contrast", "highlights", "shadows", "whites", "blacks", "temp", "tint", "saturation",
        "vibrance", "clarity", "gamma")


def active(s):
    return any(abs(s[k]) > 1e-4 for k in KEYS)


def base_map(img16):
    """Kleine, kantenerhaltende Helligkeitskarte - Grundlage fuer Lichter/Tiefen/Klarheit."""
    h, w = img16.shape[:2]
    f = min(1.0, 512 / max(h, w))
    small = cv2.resize(np.asarray(img16), (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
    y = (small.astype(np.float32) / 65535.0) @ LUMA
    y = cv2.bilateralFilter(y.astype(np.float32), 0, 0.15, max(3.0, max(y.shape) / 60))
    return y


def base_at(base, full, rect, out):
    """Ausschnitt rect=(x,y,w,h) in Vollbildkoordinaten full=(W,H) auf out=(w,h) Pixel abtasten."""
    bh, bw = base.shape
    x, y, w, h = rect
    sx, sy = bw / full[0], bh / full[1]
    mx = ((np.arange(out[0], dtype=np.float32) + .5) * (w / out[0]) + x) * sx - .5
    my = ((np.arange(out[1], dtype=np.float32) + .5) * (h / out[1]) + y) * sy - .5
    return cv2.remap(base, np.repeat(mx[None], out[1], 0), np.repeat(my[:, None], out[0], 1), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def _smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def apply(rgb, s, base):
    """rgb: float32 0..1 (sRGB-Gamma), base: Helligkeitskarte gleicher Groesse."""
    x = rgb
    if s["temp"] or s["tint"] or s["exposure"]:
        lin = np.power(np.maximum(x, 0), 2.2)
        t, g = s["temp"], s["tint"]
        gain = np.array([1 + .35 * t + .1 * g, 1 - .22 * g, 1 - .35 * t + .1 * g], np.float32)
        gain /= float(gain @ LUMA)
        gain *= 2.0 ** s["exposure"]
        lin = lin * gain
        # weiches Abrollen statt harter Kappung beim Aufhellen
        if s["exposure"] > 0:
            hi = lin > .8
            lin[hi] = .8 + .2 * (1 - np.exp(-(lin[hi] - .8) / .2))
        x = np.power(lin, 1 / 2.2)
        base = np.clip(np.power(np.maximum(base, 0), 2.2) * 2.0 ** s["exposure"], 0, 1) ** (1 / 2.2)
    if s["highlights"] or s["shadows"]:
        d = s["highlights"] * .55 * _smooth(base, .45, .95) * (1 - .35 * base) + s["shadows"] * .75 * (1 - _smooth(base, .05, .55))
        x = x * np.exp2(d)[..., None]
    if s["clarity"]:
        L = x @ LUMA
        x = x + (np.clip(L - base, -.35, .35) * s["clarity"] * .55 * (4 * base * (1 - base)))[..., None]
    if s["whites"] or s["blacks"]:
        lo, hi = -s["blacks"] * .12, 1 - s["whites"] * .18
        x = (x - lo) / max(.2, hi - lo)
    if s["gamma"]:
        x = np.power(np.clip(x, 0, None), 2.0 ** (-s["gamma"]))
    if s["contrast"]:
        c = s["contrast"]
        x = np.clip(x, 0, 1)
        sc = x * x * (3 - 2 * x)
        x = x + (sc - x) * c if c >= 0 else x + (.5 + (x - .5) * .5 - x) * -c
    if s["saturation"] or s["vibrance"]:
        L = (x @ LUMA)[..., None]
        k = 1 + s["saturation"]
        if s["vibrance"]:
            sat = (x.max(2) - x.min(2)) / (np.maximum(x.max(2), 1e-4))
            k = k * (1 + s["vibrance"] * (1 - np.clip(sat, 0, 1)))[..., None]
        x = L + (x - L) * k
    return np.clip(x, 0, 1)


def grain(rgb, s, y0, seed=7):
    """Filmkorn in 64er-Zeilenbloecken mit fester Zufallsfolge - nahtlos ueber Streifen."""
    if s["grain"] <= 0:
        return rgb
    h, w = rgb.shape[:2]
    g = np.random.default_rng((seed, y0)).standard_normal((h, w), np.float32)
    if s["grain_size"] > .6:
        g = cv2.GaussianBlur(g, (0, 0), s["grain_size"] * .6)
        g /= g.std() + 1e-6
    L = rgb @ LUMA
    return np.clip(rgb + (g * s["grain"] * .09 * (.35 + 2.6 * L * (1 - L)))[..., None], 0, 1)


def auto_light(img16):
    """Automatische Licht- und Farbwerte (vorsichtig dosiert)."""
    h, w = img16.shape[:2]
    f = min(1.0, 400 / max(h, w))
    a = cv2.resize(np.asarray(img16), (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA).astype(np.float32) / 65535
    L = a @ LUMA
    p1, p50, p99 = np.percentile(L, (1, 50, 99))
    out = {k: 0.0 for k in KEYS}
    # Nachtaufnahmen dunkel lassen: nur maessig anheben
    if p99 > .04:
        ev = np.log2(max(.3, .43 / max(p50, .02)) ** 2.2) if p50 < .33 else (np.log2((.58 / p50) ** 2.2) if p50 > .62 else 0)
        room = np.log2((.97 / max(p99, .1)) ** 2.2)
        out["exposure"] = round(float(np.clip(ev * .45, -.8, min(1.2, max(.0, room) + .25))), 2)
    out["shadows"] = round(float(np.clip((.16 - np.percentile(L, 20)) * 2.2, 0, .45)), 2)
    out["highlights"] = -round(float(np.clip((np.percentile(L, 97) - .9) * 5, 0, .5)), 2)
    out["blacks"] = -round(float(np.clip((p1 - .02) * 5, 0, .6)), 2)
    if p99 - p1 < .75:
        out["contrast"] = round(float(np.clip((.75 - (p99 - p1)) * .9, 0, .35)), 2)
    sat = (a.max(2) - a.min(2)).mean()
    out["vibrance"] = 0.0 if sat < .01 else round(float(np.clip((.22 - sat) * 1.2, 0, .3)), 2)
    # Weissabgleich ueber fast neutrale, mittelhelle Pixel
    mx, mn = a.max(2), a.min(2)
    m = (L > .2) & (L < .93) & ((mx - mn) / (mx + 1e-4) < .22)
    if m.mean() > .04 and sat > .01:
        r, g, b = np.power(a[m], 2.2).mean(0)
        out["temp"] = round(float(np.clip((b - r) / (b + r) / .35 * .5, -.3, .3)), 2)
        out["tint"] = round(float(np.clip((g / ((r + b) / 2) - 1) / .33 * .5, -.2, .2)), 2)
    return out


# ---- Farbraeume -----------------------------------------------------------
_D65 = (.3127, .3290)
SPACES = {
    "srgb": ("sRGB", ((.64, .33), (.30, .60), (.15, .06)), _D65, None),
    "p3": ("Display P3", ((.68, .32), (.265, .69), (.15, .06)), _D65, None),
    "adobe": ("Adobe RGB compatible", ((.64, .33), (.21, .71), (.15, .06)), _D65, 563 / 256),
    "prophoto": ("ProPhoto RGB compatible", ((.7347, .2653), (.1596, .8404), (.0366, .0001)), (.3457, .3585), 1.8),
    "bt2020": ("BT.2020", ((.708, .292), (.170, .797), (.131, .046)), _D65, None),
}
_BRAD = np.array([[.8951, .2664, -.1614], [-.7502, 1.7135, .0367], [.0389, -.0685, 1.0296]])


def _xyz(p):
    return np.array([p[0] / p[1], 1, (1 - p[0] - p[1]) / p[1]])


def _to_xyz50(space):
    _, prim, wp, _ = SPACES[space]
    P = np.stack([_xyz(p) for p in prim], 1)
    M = P * np.linalg.solve(P, _xyz(wp))
    a, b = _BRAD @ _xyz(wp), _BRAD @ np.array([.9642, 1, .8249])
    return np.linalg.inv(_BRAD) @ np.diag(b / a) @ _BRAD @ M


def matrix(src, dst):
    return (np.linalg.inv(_to_xyz50(dst)) @ _to_xyz50(src)).astype(np.float32)


def srgb_decode(x):
    return np.where(x <= .04045, x / 12.92, np.power((np.maximum(x, .04045) + .055) / 1.055, 2.4)).astype(np.float32)


def srgb_encode(x):
    return np.where(x <= .0031308, x * 12.92, 1.055 * np.power(np.maximum(x, .0031308), 1 / 2.4) - .055).astype(np.float32)


def convert(rgb, space):
    """sRGB-kodiert -> Zielraum-kodiert."""
    if space == "srgb":
        return rgb
    lin = np.clip(srgb_decode(rgb) @ matrix("srgb", space).T, 0, 1)
    g = SPACES[space][3]
    return srgb_encode(lin) if g is None else np.power(lin, 1 / g)


def icc(space):
    """Kompaktes ICC-v2-Matrixprofil erzeugen."""
    name, _, _, g = SPACES[space]
    s15 = lambda v: struct.pack(">i", int(round(float(v) * 65536)))
    M = _to_xyz50(space)
    xyz = lambda v: b"XYZ \0\0\0\0" + b"".join(s15(a) for a in v)
    txt = name.encode()
    desc = b"desc\0\0\0\0" + struct.pack(">I", len(txt) + 1) + txt + b"\0" + b"\0" * 78
    if g is None:
        tab = np.round(srgb_decode(np.linspace(0, 1, 1024, dtype=np.float32)) * 65535).astype(">u2")
        trc = b"curv\0\0\0\0" + struct.pack(">I", 1024) + tab.tobytes()
    else:
        trc = b"curv\0\0\0\0" + struct.pack(">IH", 1, int(round(g * 256)))
    cprt = b"text\0\0\0\0Public Domain\0"
    tags = [(b"desc", desc), (b"cprt", cprt), (b"wtpt", xyz((.9642, 1, .8249))), (b"rXYZ", xyz(M[:, 0])),
            (b"gXYZ", xyz(M[:, 1])), (b"bXYZ", xyz(M[:, 2])), (b"rTRC", trc), (b"gTRC", None), (b"bTRC", None)]
    off = 128 + 4 + 12 * len(tags)
    head, body, last = b"", b"", (0, 0)
    for sig, data in tags:
        if data is not None:
            last = (off + len(body), len(data))
            body += data + b"\0" * (-len(data) % 4)
        head += sig + struct.pack(">II", *last)
    size = off + len(body)
    h = struct.pack(">I4sI4s4s4s", size, b"\0\0\0\0", 0x02100000, b"mntr", b"RGB ", b"XYZ ")
    h += struct.pack(">6H", 2026, 1, 1, 0, 0, 0) + b"acsp" + b"\0" * 28 + b"".join(s15(a) for a in (.9642, 1, .8249))
    return h.ljust(128, b"\0") + struct.pack(">I", len(tags)) + head + body


# ---- HDR --------------------------------------------------------------------
def pq_encode(nits):
    y = np.power(np.clip(nits, 0, 10000) / 10000.0, .1593017578125)
    return np.power((.8359375 + 18.8515625 * y) / (1 + 18.6875 * y), 78.84375).astype(np.float32)


def sdr_to_hdr(rgb, peak=1000, strength=.6):
    """SDR -> HDR10-Signal (PQ, BT.2020). Weiss 203 nits, Lichter werden bis 'peak' gedehnt."""
    lin = srgb_decode(rgb)
    y = (lin @ LUMA) * .5 + lin.max(2) * .5
    t = _smooth(y, .35, 1.0)
    gain = np.power(peak / 203.0, t ** 1.6 * strength)
    nits = lin * 203.0 * gain[..., None]
    return pq_encode(np.maximum(nits @ matrix("srgb", "bt2020").T, 0))
