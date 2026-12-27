#!/bin/bash
# Baut das Windows-Setup unter Linux. Braucht: nsis, gcc-mingw-w64-x86-64, python3.12 mit pip, PySide6 und Pillow, Internet fuer die Windows-Teile.
# Aufruf: windows/bauen.sh    WINCACHE = Ordner fuer geladene Teile, AUS = Zielordner
set -euo pipefail
W=$(cd "$(dirname "$0")" && pwd); cd "$W/.."; mkdir -p build; . "$W/programm.conf"; C=${WINCACHE:-$PWD/build/wincache}; AUS=${AUS:-$PWD/out}; mkdir -p "$C/whl" "$AUS" build
PYT=20261215; PYV=3.12.16; PYS=51ce1061f62891598a63d3adefd55d4e6381ac82f2d2dbc7fe352511789831da
[ -f "$C/py.tgz" ] || curl -fL -o "$C/py.tgz" "https://github.com/astral-sh/python-build-standalone/releases/download/$PYT/cpython-$PYV%2B$PYT-x86_64-pc-windows-msvc-install_only_stripped.tar.gz"
echo "$PYS  $C/py.tgz" | sha256sum -c --quiet
S=$(mktemp -d "$PWD/build/win.XXXXXX"); R=$S/root; mkdir "$S/whl"; tar xzf "$C/py.tgz" -C "$S"; mv "$S/python" "$R"
python3.12 -m pip download -q --no-deps --only-binary=:all: --platform win_amd64 --python-version 312 --implementation cp --abi cp312 --abi abi3 --abi none --find-links "$C/whl" -d "$S/whl" PySide6-Essentials==6.9.3 shiboken6==6.9.3 $PAKETE
for w in "$S"/whl/*.whl; do [ -f "$C/whl/${w##*/}" ] || cp "$w" "$C/whl/"; done
python3.12 - "$S" "$R" $IMAGECODECS <<'P'
import sys, glob, zipfile, os, shutil
s, r, *codecs = sys.argv[1:]; L = r + "/Lib"; sp = L + "/site-packages"
def rm(*ps):
    for p in ps:
        for f in glob.glob(p): shutil.rmtree(f) if os.path.isdir(f) else os.remove(f)
# Python: alles weg, was das Programm nicht braucht
rm(r + "/Scripts", r + "/include", r + "/libs", r + "/tcl", r + "/python.exe", r + "/pythonw.exe", sp + "/*", r + "/DLLs/_tkinter.pyd", r + "/DLLs/t*8*.dll", r + "/DLLs/_ssl.pyd", r + "/DLLs/libssl*", r + "/DLLs/_test*.pyd", r + "/DLLs/sqlite3.dll", r + "/DLLs/_sqlite3.pyd", r + "/DLLs/*.ico", r + "/DLLs/py.*")
rm(*(L + "/" + d for d in ("test", "idlelib", "tkinter", "turtledemo", "ensurepip", "lib2to3", "venv", "sqlite3")))
for w in sorted(glob.glob(s + "/whl/*.whl")):
    with zipfile.ZipFile(w) as z:
        for n in z.namelist():
            p = n.split("/"); q = n
            if p[0].endswith(".data"):
                if p[1] not in ("purelib", "platlib"): continue
                q = "/".join(p[2:])
            if n.endswith("/") or not q: continue
            t = os.path.join(sp, q); os.makedirs(os.path.dirname(t), exist_ok=True); open(t, "wb").write(z.read(n))
Q = sp + "/PySide6/"
keep = {"Core", "Gui", "Widgets", "Svg", "PrintSupport"}
for f in glob.glob(Q + "*"):
    b = os.path.basename(f)
    if b.endswith((".exe", ".pyi", ".lib", ".pdb")) or b.startswith("pyside6qml") or (b.startswith("Qt6") and b[3:].split(".")[0] not in keep) or (b.startswith("Qt") and not b.startswith("Qt6") and b.endswith(".pyd") and b[2:].split(".")[0] not in keep): os.remove(f)
rm(*(Q + d for d in ("qml", "include", "typesystems", "resources", "scripts", "support", "doc", "metatypes", "glue")))
for d in glob.glob(Q + "plugins/*"):
    if os.path.basename(d) not in ("platforms", "imageformats", "iconengines", "styles", "printsupport"): shutil.rmtree(d)
rm(Q + "plugins/imageformats/qpdf.dll", Q + "plugins/platforms/qdirect2d.dll", Q + "plugins/platforms/qminimal.dll")
for f in glob.glob(Q + "translations/*"):
    if os.path.basename(f) not in ("qtbase_de.qm", "qt_de.qm", "qtbase_en.qm"): shutil.rmtree(f) if os.path.isdir(f) else os.remove(f)
rm(sp + "/numpy/_core/include", sp + "/numpy/_core/lib", sp + "/numpy/f2py/tests", sp + "/numpy/random/lib", sp + "/ncnn/model_zoo", sp + "/cv2/data", sp + "/cv2/opencv_videoio_ffmpeg*", sp + "/wgpu/__pyinstaller")
if codecs:      # imagecodecs: nur die benutzten Verfahren
    for f in glob.glob(sp + "/imagecodecs/_*.pyd"):
        if os.path.basename(f).split(".")[0] not in codecs: os.remove(f)
for d, ds, fs in os.walk(r):
    if os.path.basename(d) in ("tests", "__pycache__"): shutil.rmtree(d); ds[:] = []; continue
    for f in fs:
        if f.endswith((".pyi", ".lib", ".pdb")): os.remove(os.path.join(d, f))
for m in glob.glob(Q + "msvcp140*.dll") + glob.glob(Q + "concrt140.dll"): shutil.copy(m, r)
P
cp "$W/sitecustomize.py" "$R/Lib/site-packages/"; printf '../../app\n' > "$R/Lib/site-packages/programm.pth"
mkdir -p "$R/app" "$R/lizenzen"; cp -r "$QUELLE" "$R/app/$PAKET"; find "$R/app" -name __pycache__ -prune -exec rm -r {} +; [ -z "${MODELLE:-}" ] || { mkdir -p "$R/app/$PAKET/models"; cp "$MODELLE"/* "$R/app/$PAKET/models/"; }
cp LICENSE "$R/LICENSE.txt"; for l in $LIZENZEN; do cp -r "$l" "$R/lizenzen/"; done
[ -f "$R/lizenzen/Python.txt" ] || tar xzOf "$C/py.tgz" python/LICENSE.txt > "$R/lizenzen/Python.txt"
export S R; if declare -F zusatz >/dev/null; then zusatz; fi
QT_QPA_PLATFORM=offscreen python3 - "$SYMBOL" "$S/app.ico" <<'P'
import sys
from PySide6.QtGui import QGuiApplication, QImage, QPainter; from PySide6.QtSvg import QSvgRenderer; from PIL import Image
a = QGuiApplication([]); L = []
for s in (256, 128, 64, 48, 32, 24, 16):
    i = QImage(s, s, QImage.Format_RGBA8888); i.fill(0); p = QPainter(i); QSvgRenderer(sys.argv[1]).render(p); p.end(); L.append(Image.frombytes("RGBA", (s, s), bytes(i.constBits()), "raw", "RGBA", i.bytesPerLine()))
L[0].save(sys.argv[2], sizes=[x.size for x in L], append_images=L[1:])
P
cat > "$S/app.rc" <<X
1 ICON "app.ico"
1 VERSIONINFO
FILEVERSION ${VERSION//./,},0
PRODUCTVERSION ${VERSION//./,},0
{ BLOCK "StringFileInfo" { BLOCK "040704B0" { VALUE "CompanyName", "Sascha Pape" VALUE "FileDescription", "$NAME" VALUE "FileVersion", "$VERSION" VALUE "ProductName", "$NAME" VALUE "ProductVersion", "$VERSION" VALUE "LegalCopyright", "(c) 2026 Sascha Pape, GPL 3" } } BLOCK "VarFileInfo" { VALUE "Translation", 0x407, 1200 } }
X
(cd "$S"; x86_64-w64-mingw32-windres app.rc app.o); x86_64-w64-mingw32-gcc -O2 -s -static -mwindows -DUNICODE -DNAME="\"$NAME\"" -DPAKET="\"$PAKET\"" "$W/start.c" "$S/app.o" -lshell32 -o "$R/$NAME.exe"
python3.12 -m compileall -q -j2 --invalidation-mode unchecked-hash -s "$R" "$R/Lib" "$R/app" >/dev/null || true
if [ -n "${NURORDNER:-}" ]; then echo "$R"; exit; fi
makensis -V2 -INPUTCHARSET UTF8 -DNAME="$NAME" -DVERSION="$VERSION" -DSRC="$R" -DICO="$S/app.ico" -DOUT="$AUS/$NAME-$VERSION-Setup.exe" -DKB=$(du -sk "$R" | cut -f1) "$W/setup.nsi"
du -sh "$R"; ls -la "$AUS/$NAME-$VERSION-Setup.exe"; [ -n "${BEHALTEN:-}" ] || rm -r "$S"
