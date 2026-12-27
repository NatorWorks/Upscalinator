"""Fensterprogramme haben unter Windows keine Ausgabe; Meldungen gehen dann ins Leere statt einen Fehler auszuloesen."""
import os, sys
for _n in ("stdout", "stderr"):
    if getattr(sys, _n) is None: setattr(sys, _n, open(os.devnull, "w", encoding="utf-8"))
