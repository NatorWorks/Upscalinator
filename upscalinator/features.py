"""Bildstatistik fuer den Autopilot (identisch in Training und Programm)."""
import cv2
import numpy as np

Q = (.1, .3, .5, .7, .9, .99)
LAGS = ((0, 1), (1, 0), (1, 1), (1, -1), (0, 2), (2, 0), (2, 2), (2, -2), (0, 4), (4, 0), (3, 3), (3, -3),
        (0, 8), (8, 0), (6, 6), (6, -6))


def _q(a):
    return np.log(np.quantile(a, Q) + .15)


def features(rgb):
    """rgb: 128x128x3 uint8 -> Merkmalsvektor."""
    f = rgb.astype(np.float32)
    y = f @ np.array([.299, .587, .114], np.float32)
    out = [y.mean() / 128, np.log(y.std() + .5)]
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32) / 6
    for c in (y, f[..., 0] - f[..., 1], f[..., 2] - f[..., 1]):
        out += list(_q(np.abs(cv2.filter2D(c, -1, k))))
    p = y
    for s in (1.0, 2.0, 4.0):  # Bandpass-Pyramide
        g = cv2.GaussianBlur(y, (0, 0), s)
        out += list(_q(np.abs(p - g)))
        p = g
    h = y.shape[0]
    d = []
    for a, b in LAGS:  # Strukturfunktion je Richtung (erkennt Bewegungsunschaerfe)
        v = y[a:, max(b, 0):h + min(b, 0)] - y[:h - a, max(-b, 0):h - max(b, 0)]
        d.append(np.log((v * v).mean() + .1))
        out.append(np.log(np.quantile(np.abs(v), .95) + .15))
    out += d
    for i in range(0, 16, 4):
        t = np.sort(d[i:i + 4])
        out += [t[3] - t[0], t[1] - t[0]]
    for ax in (0, 1):  # JPEG-Blockraster
        v = np.abs(np.diff(y, 2, axis=ax)).mean(1 - ax)[:120]
        g = np.log(v.reshape(-1, 8).mean(0) + .05)
        o = np.sort(g)
        out += [o[-1] - np.median(g), o[-2] - np.median(g)]
    return np.asarray(out, np.float32)
