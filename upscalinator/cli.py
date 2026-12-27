"""Kommandozeile: upscalinator-cli bild.jpg -s 2 -m foto --gesichter --auto"""
import argparse
import json
import os
import sys

from . import __version__
from .settings import clean, clean_export


def main(argv=None):
    p = argparse.ArgumentParser(prog="upscalinator-cli", description="Upscalinator - KI-Bildverbesserung ohne Oberflaeche")
    p.add_argument("bilder", nargs="*", help="Bilder oder Ordner")
    p.add_argument("-o", "--ordner", default="", help="Zielordner (sonst neben dem Original)")
    p.add_argument("-s", "--skalierung", help="Vorgabe 2; 1, 2, 4, 8, Kommazahl (1.5) oder 1k/2k/4k/8k")
    p.add_argument("-m", "--modell", help="Vorgabe foto", choices=["foto", "detail", "kunst", "schnell", "none"])
    p.add_argument("--auto", action="store_true", help="Autopilot entscheidet je Bild")
    p.add_argument("--gesichter", action="store_true")
    p.add_argument("--entrauschen", type=float, metavar="0-1")
    p.add_argument("--schaerfen", type=float, metavar="0-1")
    p.add_argument("--hdr", action="store_true", help="HDR10 (AVIF 10 Bit)")
    p.add_argument("-f", "--format", default="jpg", choices=["jpg", "png", "tif", "webp", "avif"])
    p.add_argument("-q", "--qualitaet", type=int, default=95)
    p.add_argument("--bits", type=int, default=8, choices=[8, 16])
    p.add_argument("--farbraum", default="srgb", choices=["srgb", "p3", "adobe", "prophoto"])
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("-g", "--geraet", default="auto", help="auto, cpu oder GPU-Nummer")
    p.add_argument("--kachel", type=int, default=0)
    p.add_argument("--geraete", action="store_true", help="GPUs auflisten")
    p.add_argument("--einstellungen", help="JSON mit weiteren Einstellungen")
    p.add_argument("--version", action="version", version="Upscalinator " + __version__)
    a = p.parse_args(argv)
    from . import engine as E, imgio, pipeline
    if a.geraete:
        for i, n, t in E.gpus():
            print(f"{i}: {n} ({['dediziert', 'integriert', 'virtuell', 'Software', 'andere'][min(t, 4)]})")
        return 0
    if not a.bilder:
        p.print_help()
        return 2
    s = {"hdr_on": a.hdr}
    if a.modell:
        s["up_model"] = a.modell
    if a.gesichter:
        s["face_on"] = True
    k = (a.skalierung or "2").lower().lstrip("x")
    if k in ("1", "2", "4", "8"):
        s["up_mode"] = "x" + k
    elif k in ("1k", "2k", "4k", "8k"):
        s["up_mode"] = k
    else:
        try:
            s.update(up_mode="custom", up_factor=float(k.replace(",", ".")))
        except ValueError:
            p.error("ungueltige Skalierung")
    if a.entrauschen is not None:
        s.update(nr_on=True, nr_strength=a.entrauschen)
    if a.schaerfen is not None:
        s.update(sh_on=True, sh_amount=a.schaerfen)
    if a.einstellungen:
        s.update(json.loads(a.einstellungen))
    fixed = set(s) - {"hdr_on"} - (set() if a.skalierung else {"up_mode"})  # Ausdrueckliches hat Vorrang vor dem Autopilot
    s = clean(s)
    x = clean_export(dict(folder=os.path.abspath(a.ordner) if a.ordner else "", format=a.format, quality=a.qualitaet, bits=a.bits,
                          space=a.farbraum, dpi=a.dpi))
    files = []
    for b in a.bilder:
        if os.path.isdir(b):
            files += [os.path.join(b, f) for f in sorted(os.listdir(b)) if f.lower().endswith(imgio.EXTS)]
        else:
            files.append(b)
    eng = E.Engine(a.geraet, a.kachel, lambda m: print(m, file=sys.stderr))
    print("Rechnet auf:", eng.name)
    bad = 0
    for f in files:
        def pr(n, q):
            if sys.stderr.isatty():
                print(f"\r  {n:10s} {q * 100:5.1f} %", end="", file=sys.stderr)
        try:
            o, w, h = pipeline.export(eng, f, s, x, auto=a.auto, fixed=fixed, progress=pr)
            print(f"\r{f} -> {o} ({w} x {h})")
        except Exception as e:
            bad += 1
            print(f"\r{f}: Fehler: {e}", file=sys.stderr)
    sys.stdout.flush()
    os._exit(1 if bad else 0)


if __name__ == "__main__":
    sys.exit(main())
