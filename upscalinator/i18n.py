"""Deutsch/Englisch."""
LANG = "de"


def tr(de, en):
    return de if LANG == "de" else en
