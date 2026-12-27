"""Bildanalyse: Autopilot, Gesichter, Motivmaske, Objekt entfernen, Staub und Kratzer."""
import os

import cv2
import numpy as np

from .engine import MODELS, THREADS, Cancelled, to16
from .features import features

_AP = None


def u8(a):
    return (np.asarray(a) >> 8).astype(np.uint8)


# ---- Autopilot ----------------------------------------------------------------
def measure(img16, tiles=48):
    """Rauschen (Sigma 0..255), Linsenunschaerfe (px), Verwacklung (px), JPEG-Artefakte (0..1)."""
    global _AP
    if _AP is None:
        _AP = dict(np.load(os.path.join(MODELS, "autopilot.npz")))
    h, w = img16.shape[:2]
    S = 128
    if min(h, w) < S:
        img16 = cv2.copyMakeBorder(np.asarray(img16), 0, max(0, S - h), 0, max(0, S - w), cv2.BORDER_REFLECT)
        h, w = img16.shape[:2]
    ys, xs = np.arange(0, h - S + 1, S), np.arange(0, w - S + 1, S)
    pos = [(y, x) for y in ys for x in xs]
    if len(pos) > 400:
        pos = [pos[i] for i in np.random.default_rng(0).choice(len(pos), 400, replace=False)]
    det = []
    for y, x in pos:
        t = u8(img16[y:y + S:4, x:x + S:4])
        det.append(float(t.std()) if t.mean() < 250 else 0.0)
    order = np.argsort(det)[::-1]
    n = min(tiles, len(pos))
    # detailreiche Kacheln fuer Schaerfe, glatte fuer Rauschen
    pick = list(order[:n * 2 // 3 + 1]) + list(order[len(order) // 2:][:n // 3])
    P = []
    for i in dict.fromkeys(pick):
        y, x = pos[i]
        P.append(features(u8(img16[y:y + S, x:x + S])))
    z = np.clip((np.stack(P) - _AP["mu"]) / _AP["sd"], -6, 6)
    for i in range(3):
        z = z @ _AP[f"w{i}"].T + _AP[f"b{i}"]
        if i < 2:
            z = np.maximum(z, 0)
    k = min(len(z), n * 2 // 3 + 1)
    noise = float(np.expm1(np.clip(np.median(z[:, 0]), 0, 1.1) * 4))
    # der schaerfste Bereich zaehlt - unscharfer Hintergrund (Bokeh) ist gewollt
    lens = float(np.clip(np.quantile(z[:k, 1], .25), 0, 1) * 5)
    motion = float(np.clip(np.quantile(z[:k, 2], .3), 0, 1) * 18)
    return dict(noise=noise, lens=lens, motion=motion, jpeg=float(np.clip(np.median(z[:, 3]), 0, 1)))


def is_drawing(img16):
    """Zeichnung/Grafik: viele voellig glatte Flaechen und harte Kanten."""
    h, w = img16.shape[:2]
    y0, x0 = max(0, h // 2 - 400), max(0, w // 2 - 400)
    g = cv2.cvtColor(u8(img16[y0:y0 + 800, x0:x0 + 800]), cv2.COLOR_RGB2GRAY).astype(np.int16)
    d = np.abs(np.diff(g, axis=1))
    return bool((d <= 1).mean() > .82 and (d > 40).mean() > .008)


def autopilot(img16, info, faces, m=None):
    """Messwerte -> Einstellungen + Klartext-Befund."""
    m = m or measure(img16)
    h, w = img16.shape[:2]
    s, note = {}, []
    iso = info.get("iso") or 0
    n = m["noise"]
    s["nr_on"] = n > 3.5 or m["jpeg"] > .45 or iso >= 3200
    if s["nr_on"]:
        s["nr_mode"] = "extreme" if n > 22 else "strong" if n > 10 else "normal"
        s["nr_strength"] = round(float(np.clip(.45 + n / 60, .45, .85)), 2)
        s["nr_detail"] = .1 if n > 10 else .15
    s["sh_on"] = (m["lens"] > 1.1 or m["motion"] > 4.3) and n < 25
    if s["sh_on"]:
        mo = m["motion"] / 18 > m["lens"] / 5
        s["sh_mode"] = "motion" if mo else "lens"
        s["sh_amount"] = round(float(np.clip(m["motion"] / 18 if mo else m["lens"] / 5, .12, .9)), 2)
        s["sh_strength"] = .85
    draw = is_drawing(img16)
    long = max(h, w)
    s["up_mode"] = "x4" if long < 1000 else "x2" if long < 2600 else "x1"
    s["up_model"] = "kunst" if draw else "none" if s["up_mode"] == "x1" else ("detail" if n < 6 and m["lens"] < 1.2 and m["jpeg"] < .5 else "foto")
    small = [f for f in faces if 24 < min(f["box"][2], f["box"][3]) < 320]
    s["face_on"] = bool(small) and not draw and os.path.exists(os.path.join(MODELS, "gesicht.bin"))
    s["face_strength"] = .7
    note = dict(m, drawing=draw, faces=len(faces), iso=iso)
    return s, note


# ---- Gesichter ------------------------------------------------------------------
_TPL = np.array([[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935], [201.26117, 371.41043],
                 [313.08905, 371.15118]], np.float32)


def _is_human(engine, img8, box):
    """Zweite, gruendlichere Pruefung: sortiert Hunde, Katzen, Affen und Fehlalarme aus."""
    x, y, w, h = box
    cx, cy, L, v = x + w / 2, y + h / 2, max(w, h), []
    for m, S in ((1.8, 256), (2.6, 256), (1.8, 160)):
        a = L * m / S
        x0, y0 = max(0, int(cx - L * m / 2 - 8)), max(0, int(cy - L * m / 2 - 8))
        src = img8[y0:int(cy + L * m / 2 + 8), x0:int(cx + L * m / 2 + 8)]
        if a > 1.3:
            src = cv2.GaussianBlur(src, (0, 0), a * .45)
        M = np.array([[a, 0, cx - x0 - a * S / 2], [0, a, cy - y0 - a * S / 2]])
        p = cv2.warpAffine(src, M, (S, S), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)[..., ::-1].astype(np.float32)
        s = 0.0
        for c in engine.run("pruefer", [p - np.array((104, 117, 123), np.float32)], ("out0", "out1", "out2")):
            c = c.reshape(c.shape[0], c.shape[1], -1, 2)
            s = max(s, float((1 / (1 + np.exp(np.clip(c[..., 0] - c[..., 1], -50, 50)))).max()))
        v.append(s)
        if len(v) == 1 and (s > .9985 or s < .03):  # eindeutig
            return s > .5
    return sum(v) / 3 > .72


def find_faces(engine, img16, thr=.8, verify=True):
    """-> Liste {box:[x,y,w,h], pts:5x2, score} in Bildkoordinaten."""
    H, W = img16.shape[:2]
    res = []
    for size in (1280, 640):  # zwei Groessen: kleine Gesichter in Gruppen und formatfuellende Portraets
        f = min(size / max(H, W), 2.0)
        w, h = max(1, round(W * f)), max(1, round(H * f))
        if size == 640 and max(H, W) * 2 <= 640:
            break
        im = cv2.resize(u8(img16[::1]), (w, h), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
        pw, ph = -w % 32, -h % 32
        im = cv2.copyMakeBorder(im, 0, ph, 0, pw, cv2.BORDER_CONSTANT)[..., ::-1].astype(np.float32) - (104, 117, 123)
        outs = engine._run("finder", [im.astype(np.float32)], [f"out{i}" for i in range(9)], gpu=False)
        for i, (st, mins) in enumerate(((8, (16, 32)), (16, (64, 128)), (32, (256, 512)))):
            c, b, l = outs[3 * i:3 * i + 3]
            gh, gw = c.shape[:2]
            c, b, l = c.reshape(gh, gw, 2, 2), b.reshape(gh, gw, 2, 4), l.reshape(gh, gw, 2, 5, 2)
            p = 1 / (1 + np.exp(np.clip(c[..., 0] - c[..., 1], -50, 50)))
            for y, x, a in zip(*np.nonzero(p > thr)):
                m = mins[a]
                cx, cy = (x + .5) * st, (y + .5) * st
                bx, by = cx + b[y, x, a, 0] * .1 * m, cy + b[y, x, a, 1] * .1 * m
                bw, bh = m * np.exp(b[y, x, a, 2] * .2), m * np.exp(b[y, x, a, 3] * .2)
                pts = np.array([cx, cy]) + l[y, x, a] * .1 * m
                res.append((float(p[y, x, a]), np.array([bx - bw / 2, by - bh / 2, bx + bw / 2, by + bh / 2]) / f, pts / f))
    res.sort(key=lambda r: -r[0])
    keep = []
    for r in res:
        a = r[1]
        ok = True
        for k in keep:
            b = k[1]
            iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
            if iw > 0 and ih > 0:
                inter = iw * ih
                sa, sb = (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
                if inter / (sa + sb - inter) > .4 or inter / min(sa, sb) > .7:
                    ok = False
                    break
        if ok and min(a[2] - a[0], a[3] - a[1]) >= 12:
            # Plausibilitaet: Augen ueber Mund (auch gedreht), Punkte innerhalb des Kastens
            e, m = r[2][:2].mean(0), r[2][3:].mean(0)
            if np.linalg.norm(e - m) > .2 * (a[2] - a[0]) and np.linalg.norm(r[2][0] - r[2][1]) > .1 * (a[2] - a[0]):
                keep.append(r)
    keep = keep[:200]
    if verify and keep and os.path.exists(os.path.join(MODELS, "pruefer.bin")):
        im = u8(img16)
        keep = [r for r in keep if _is_human(engine, im, (r[1][0], r[1][1], r[1][2] - r[1][0], r[1][3] - r[1][1]))]
    keep.sort(key=lambda r: (round(r[1][0]), round(r[1][1])))
    return [dict(box=[float(r[1][0]), float(r[1][1]), float(r[1][2] - r[1][0]), float(r[1][3] - r[1][1])],
                 pts=[[float(q) for q in p] for p in r[2]], score=r[0]) for r in keep]


def restore_faces(engine, src, dst, faces, s, off=(0, 0), progress=None, cancel=None):
    """src: Bild vor dem Hochskalieren, dst: Ergebnis (uint16, wird veraendert). off: Lage des Ausschnitts."""
    H, W = dst.shape[:2]
    fx, fy = W / src.shape[1], H / src.shape[0]
    todo = [f for i, f in enumerate(faces) if i not in s["face_skip"]]
    done = 0
    for i, f in enumerate(todo):
        if cancel and cancel():
            raise Cancelled()
        pts = np.array(f["pts"], np.float32) - np.array(off, np.float32)
        M, _ = cv2.estimateAffinePartial2D(pts, _TPL, method=cv2.LMEDS)
        if M is None or not np.isfinite(M).all():
            continue
        scale = float(np.hypot(M[0, 0], M[0, 1]))
        if not 1e-3 < scale < 200:
            continue
        inv = cv2.invertAffineTransform(M)
        c = np.array([[0, 0, 1], [512, 0, 1], [512, 512, 1], [0, 512, 1]], np.float32) @ inv.T
        # Quellausschnitt (nur benoetigter Bereich, gegen Aliasing vorverkleinert)
        a0, b0 = np.floor(c.min(0)).astype(int) - 4, np.ceil(c.max(0)).astype(int) + 4
        x0, y0 = max(0, a0[0]), max(0, a0[1])
        x1, y1 = min(src.shape[1], b0[0]), min(src.shape[0], b0[1])
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        part = np.asarray(src[y0:y1, x0:x1]).astype(np.float32) / 65535
        if scale < .7:
            part = cv2.GaussianBlur(part, (0, 0), .45 / scale)
        Mp = M.copy()
        Mp[:, 2] += M[:, :2] @ np.array([x0, y0])
        face = np.clip(cv2.warpAffine(part, Mp, (512, 512), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), 0, 1)
        new = np.clip(engine.run("gesicht", [face * 2 - 1]) * .5 + .5, 0, 1)
        # Farbe und Grundhelligkeit des Originals erhalten
        sg = 24
        new = np.clip(new + (cv2.GaussianBlur(face, (0, 0), sg) - cv2.GaussianBlur(new, (0, 0), sg)) * .9, 0, 1)
        k = s["face_strength"]
        if s["face_mode"] == "fidelity":  # Struktur des Originals staerker einbinden
            sg = float(np.clip(1.2 * scale, 2.0, 9.0))
            new = new + (cv2.GaussianBlur(face, (0, 0), sg) - cv2.GaussianBlur(new, (0, 0), sg)) * .55
            k *= .92
        # Maske
        if s["face_blend"] == "alpha":
            m = np.zeros((512, 512), np.float32)
            m[36:-36, 36:-36] = 1
            m = cv2.GaussianBlur(m, (0, 0), 11)
        else:
            m = np.zeros((512, 512), np.float32)
            cv2.ellipse(m, (256, 268), (168, 222), 0, 0, 360, 1.0, -1)
            m = cv2.GaussianBlur(m, (0, 0), 26)
        # in die Zielaufloesung zurueck
        S = np.array([[fx, 0], [0, fy]], np.float64)
        back = np.hstack([S @ inv[:, :2], (S @ inv[:, 2] + (np.array([fx, fy]) - 1) / 2)[:, None]])
        cc = np.array([[0, 0, 1], [512, 0, 1], [512, 512, 1], [0, 512, 1]], np.float64) @ back.T
        ax, ay = np.floor(cc.min(0)).astype(int) - 1
        bx, by = np.ceil(cc.max(0)).astype(int) + 1
        ax, ay, bx, by = max(0, ax), max(0, ay), min(W, bx), min(H, by)
        if bx - ax < 2 or by - ay < 2:
            continue
        up = float(np.hypot(back[0, 0], back[0, 1]))
        if up < .7:
            new = cv2.GaussianBlur(new, (0, 0), .45 / up)
        for yy in range(ay, by, 1024):
            for xx in range(ax, bx, 1024):
                ex, ey = min(bx, xx + 1024), min(by, yy + 1024)
                B = back.copy()
                B[:, 2] -= (xx, yy)
                n = cv2.warpAffine(new.astype(np.float32), B, (ex - xx, ey - yy), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                mm = cv2.warpAffine(m, B, (ex - xx, ey - yy), flags=cv2.INTER_LINEAR)[..., None] * k
                d = np.asarray(dst[yy:ey, xx:ex]).astype(np.float32) / 65535
                dst[yy:ey, xx:ex] = to16(d + (n - d) * mm)
        done += 1
        if progress:
            progress((i + 1) / len(todo))
    return done


# ---- Motivmaske -----------------------------------------------------------------
def subject_mask(engine, img16):
    """Kleine Maske (float32 0..1, max. 640 px) - kantengenau per Guided Filter verfeinert."""
    h, w = img16.shape[:2]
    x = cv2.resize(u8(img16), (320, 320), interpolation=cv2.INTER_AREA).astype(np.float32)
    x = (x / max(1.0, x.max()) - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
    m = engine._run("motiv", [x], gpu=False)
    m = m[..., 0] if m.ndim == 3 else m
    m = (m - m.min()) / max(1e-6, float(m.max() - m.min()))
    f = min(1.0, 640 / max(h, w))
    sz = (max(1, round(w * f)), max(1, round(h * f)))
    g = cv2.cvtColor(cv2.resize(u8(img16), sz, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    m = cv2.resize(m.astype(np.float32), sz, interpolation=cv2.INTER_LINEAR)
    r = (2 * max(2, max(sz) // 80) + 1,) * 2
    B = lambda a: cv2.boxFilter(a, -1, r)
    mg, mm = B(g), B(m)
    a = (B(g * m) - mg * mm) / (B(g * g) - mg * mg + 1e-3)
    b = mm - a * mg
    m = np.clip(B(a) * g + B(b), 0, 1)
    return np.clip((m - .15) / .7, 0, 1).astype(np.float32)


# ---- Objekt entfernen -------------------------------------------------------------
def erase(engine, img16, mask, progress=None, cancel=None):
    """mask: uint8 HxW. -> Liste (x, y, Patch uint16). img16 bleibt unveraendert."""
    H, W = mask.shape
    m = (mask > 127).astype(np.uint8)
    if not m.any():
        return []
    r = max(2, round(max(H, W) / 700))
    m = cv2.dilate(m, np.ones((2 * r + 1,) * 2, np.uint8))
    # nahe Teile zusammenfassen
    join = cv2.dilate(m, np.ones((8 * r + 1,) * 2, np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(join)
    out = []
    img = img16
    boxes = {i: tuple(int(v) for v in st[i][:4]) for i in range(1, n)}
    # Kleine Stellen (Staub) zu gemeinsamen 512er-Fenstern zusammenfassen - ein KI-Lauf fuer viele Flecken
    small = sorted((i for i, b in boxes.items() if max(b[2:]) <= 220), key=lambda i: (boxes[i][1] // 256, boxes[i][0]))
    jobs = [((i,), *boxes[i]) for i in boxes if max(boxes[i][2:]) > 220]
    while small:
        x, y, w, h = boxes[small[0]]
        group = []
        for i in list(small):
            bx, by, bw, bh = boxes[i]
            nx, ny = min(x, bx), min(y, by)
            nw, nh = max(x + w, bx + bw) - nx, max(y + h, by + bh) - ny
            if max(nw, nh) <= 400:
                x, y, w, h = nx, ny, nw, nh
                group.append(i)
                small.remove(i)
        jobs.append((tuple(group), x, y, w, h))
    for j, (i, x, y, w, h) in enumerate(jobs):
        if cancel and cancel():
            raise Cancelled()
        ctx = int(max(56, max(w, h) * .6)) if len(i) == 1 else 56
        side = max(w, h) + 2 * ctx
        side = min(max(side, 256), max(H, W))
        cx, cy = x + w / 2, y + h / 2
        x0 = int(np.clip(cx - side / 2, 0, max(0, W - side)))
        y0 = int(np.clip(cy - side / 2, 0, max(0, H - side)))
        x1, y1 = min(W, x0 + side), min(H, y0 + side)
        reg = np.array(img[y0:y1, x0:x1])
        for px, py, p in out:  # vorherige Ergebnisse beruecksichtigen
            ix0, iy0, ix1, iy1 = max(px, x0), max(py, y0), min(px + p.shape[1], x1), min(py + p.shape[0], y1)
            if ix1 > ix0 and iy1 > iy0:
                reg[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = p[iy0 - py:iy1 - py, ix0 - px:ix1 - px]
        allm = m[y0:y1, x0:x1]
        own = allm * np.isin(lab[y0:y1, x0:x1], i).astype(np.uint8)
        f = reg.astype(np.float32) / 65535
        fill = _inpaint(engine, f, allm)
        soft = cv2.GaussianBlur(own.astype(np.float32), (0, 0), max(1.0, r * .6))
        soft = np.clip(np.maximum(soft, own.astype(np.float32)), 0, 1)[..., None]
        res = to16(f + (fill - f) * soft)
        bx0, by0 = max(x0, x - 4 * r), max(y0, y - 4 * r)
        bx1, by1 = min(x1, x + w + 4 * r), min(y1, y + h + 4 * r)
        out.append((int(bx0), int(by0), res[by0 - y0:by1 - y0, bx0 - x0:bx1 - x0].copy()))
        if progress:
            progress((j + 1) / len(jobs))
    return out


def _inpaint(engine, f, m):
    """f HxWx3 float, m uint8 -> gefuelltes Bild gleicher Groesse. Grob bei 512, dann Feinschliff in Kacheln."""
    H, W = m.shape
    S = 512
    small = cv2.resize(f, (S, S), interpolation=cv2.INTER_AREA if max(H, W) > S else cv2.INTER_CUBIC)
    sm = (cv2.resize(m.astype(np.float32), (S, S), interpolation=cv2.INTER_AREA if max(H, W) > S else cv2.INTER_LINEAR) > .02).astype(np.float32)
    y = _migan(engine, small, sm)
    y = cv2.resize(y, (W, H), interpolation=cv2.INTER_CUBIC)
    out = np.where(m[..., None] > 0, np.clip(y, 0, 1), f)
    if max(H, W) > 1.4 * S:
        # Textur des Umfelds (Korn/Rauschen) nachbilden, damit die Stelle nicht glatt wirkt
        hp = f - cv2.GaussianBlur(f, (0, 0), 1.5)
        ring = cv2.dilate(m, np.ones((31, 31), np.uint8)) - m
        if ring.any():
            a = hp[ring > 0]
            sd = np.median(np.abs(a), 0) * 1.4826
            g = np.random.default_rng(5).standard_normal(f.shape, np.float32)
            g -= cv2.GaussianBlur(g, (0, 0), 1.5)
            out = np.where(m[..., None] > 0, out + g * sd / max(1e-6, float(g.std())), out)
    return np.clip(out, 0, 1).astype(np.float32)


def _migan(engine, rgb, m):
    x = rgb * 2 - 1
    inp = np.dstack([.5 - m, x * (1 - m[..., None])])
    y = engine.run("loeschen", [inp.astype(np.float32)]) * .5 + .5
    return np.where(m[..., None] > 0, y, rgb).astype(np.float32)


# ---- Staub und Kratzer ---------------------------------------------------------------
def dust_mask(img16, sens=.5, faces=()):
    """Findet kleine helle/dunkle Flecken und duenne Linien, die nicht zur Umgebung passen."""
    H, W = img16.shape[:2]
    f = min(1.0, 3000 / max(H, W))
    im = u8(img16)
    if f < 1:
        im = cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    y = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    k = max(5, round(max(y.shape) / 220) | 1)
    med = cv2.medianBlur(y, min(255, 2 * k + 1)) if k > 1 else y
    d = y.astype(np.float32) - med
    loc = cv2.blur(np.abs(d), (6 * k + 1,) * 2)  # in unruhigen Bereichen strenger sein
    t = 9 + (1 - sens) * 30
    hit = np.abs(d) > np.maximum(t, loc * (3.2 + (1 - sens) * 3))
    hit = hit.astype(np.uint8)
    # unterbrochene Kratzer verbinden
    for a in range(0, 180, 30):
        L = 4 * k + 1
        ker = np.zeros((L, L), np.uint8)
        c = L // 2
        dx, dy = np.cos(np.radians(a)) * c, np.sin(np.radians(a)) * c
        cv2.line(ker, (round(c - dx), round(c - dy)), (round(c + dx), round(c + dy)), 1)
        o = cv2.filter2D(hit.astype(np.float32), -1, ker.astype(np.float32) / ker.sum())
        hit |= ((o > .62) & (np.abs(d) > t * .5)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(hit, connectivity=8)
    keep = np.zeros(n, np.uint8)
    for i in range(1, n):
        x, yy, w, h, ar = st[i]
        long, fillr = max(w, h), ar / max(1, w * h)
        spot = 3 <= ar and long <= 2.2 * k
        line = long > 3 * k and ar / long < k * .8 and (fillr < .35 or min(w, h) < k)
        around = loc[yy:yy + h, x:x + w].mean()
        keep[i] = spot and around < 6 + 6 * sens or line and around < 14
    out = keep[lab] * 255
    out = cv2.dilate(out, np.ones((3, 3), np.uint8), iterations=max(1, k // 5))
    if f < 1:
        out = cv2.resize(out, (W, H), interpolation=cv2.INTER_NEAREST)
    for q in faces:  # Augen, Zaehne und Schmuck nie automatisch markieren
        x, yy, w, h = q["box"]
        a, b = max(0, int(x - w * .15)), max(0, int(yy - h * .15))
        out[b:int(yy + h * 1.1), a:int(x + w * 1.15)] = 0
    return out
