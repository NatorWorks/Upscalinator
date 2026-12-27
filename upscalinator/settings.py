"""Alle Bearbeitungs-Einstellungen eines Bildes (rein datenbasiert, JSON-faehig)."""
import copy

MAX_SIDE = 32000

DEFAULTS = {
    # Entrauschen (eigene KI)
    "nr_on": False, "nr_mode": "normal", "nr_strength": 0.5, "nr_detail": 0.15, "nr_target": "all",
    # Schaerfen / Unschaerfe entfernen (eigene KI)
    "sh_on": False, "sh_mode": "lens", "sh_amount": 0.4, "sh_strength": 1.0, "sh_target": "all",
    # Hochskalieren
    "up_model": "foto", "up_mode": "x2", "up_factor": 1.5, "up_strength": 1.0, "up_two_pass": False,
    # Gesichter
    "face_on": False, "face_mode": "fidelity", "face_strength": 0.8, "face_blend": "gradient", "face_skip": [],
    # Licht und Farbe
    "exposure": 0.0, "contrast": 0.0, "highlights": 0.0, "shadows": 0.0, "whites": 0.0, "blacks": 0.0,
    "temp": 0.0, "tint": 0.0, "saturation": 0.0, "vibrance": 0.0, "clarity": 0.0, "gamma": 0.0,
    "grain": 0.0, "grain_size": 1.0,
    # HDR
    "hdr_on": False, "hdr_peak": 1000, "hdr_strength": 0.6,
    # Zuschnitt (relativ, nach Drehung)
    "crop": None,
}
EXPORT = {"format": "jpg", "quality": 95, "space": "srgb", "bits": 8, "dpi": 300, "keep_exif": True,
          "suffix": "_upscalinator", "folder": "", "overwrite": False}

RANGES = {
    "nr_strength": (0, 1), "nr_detail": (0, 1), "sh_amount": (0, 1), "sh_strength": (0, 1), "up_factor": (1, 8),
    "up_strength": (0, 1), "face_strength": (0, 1), "exposure": (-3, 3), "grain": (0, 1), "grain_size": (0.5, 4),
    "hdr_peak": (400, 4000), "hdr_strength": (0, 1), "quality": (1, 100), "dpi": (1, 2400), "bits": None,
}
for _k in ("contrast", "highlights", "shadows", "whites", "blacks", "temp", "tint", "saturation", "vibrance", "clarity", "gamma"):
    RANGES[_k] = (-1, 1)
CHOICES = {
    "nr_mode": ("normal", "strong", "extreme"), "nr_target": ("all", "subject", "background"),
    "sh_mode": ("lens", "motion", "strong"), "sh_target": ("all", "subject", "background"),
    "up_model": ("detail", "kunst", "foto", "schnell", "none"),
    "up_mode": ("x1", "x2", "x4", "x8", "custom", "1k", "2k", "4k", "8k"),
    "face_mode": ("fidelity", "rebuild"), "face_blend": ("gradient", "alpha"),
    "format": ("jpg", "png", "tif", "webp", "avif"), "space": ("srgb", "p3", "adobe", "prophoto"), "bits": (8, 16),
}


def _clean(base, d):
    out = copy.deepcopy(base)
    for k, v in (d or {}).items():
        if k not in base:
            continue
        try:
            if k in CHOICES:
                if v in CHOICES[k]:
                    out[k] = v
            elif isinstance(base[k], bool):
                out[k] = bool(v)
            elif RANGES.get(k):
                lo, hi = RANGES[k]
                v = float(v)
                if v == v:
                    out[k] = type(base[k])(min(hi, max(lo, v)))
            elif k == "crop":
                if v is not None:
                    x, y, w, h = (float(a) for a in v)
                    x, y = min(max(x, 0), .99), min(max(y, 0), .99)
                    w, h = min(max(w, .001), 1 - x), min(max(h, .001), 1 - y)
                    out[k] = None if (x, y, w, h) == (0, 0, 1, 1) else [x, y, w, h]
                else:
                    out[k] = None
            elif k == "face_skip":
                out[k] = [int(a) for a in v]
            else:
                out[k] = str(v)
        except (TypeError, ValueError):
            pass
    return out


def clean(d=None):
    return _clean(DEFAULTS, d)


def clean_export(d=None):
    return _clean(EXPORT, d)


def target_size(w, h, s):
    """Zielgroesse (b, h) und tatsaechlicher Faktor."""
    m = s["up_mode"]
    if m in ("1k", "2k", "4k", "8k"):
        f = {"1k": 1024, "2k": 2048, "4k": 4096, "8k": 8192}[m] / max(w, h)
        f = min(8.0, max(f, 1.0))
    else:
        f = {"x1": 1, "x2": 2, "x4": 4, "x8": 8}.get(m) or float(s["up_factor"])
    f = max(min(f, MAX_SIDE / max(w, h)), min(1.0, MAX_SIDE / max(w, h)))
    return max(1, round(w * f)), max(1, round(h * f)), f
