#!/bin/bash
# Baut /opt/upscalinator als eigenstaendigen Baum (Python + Bibliotheken + KI-Modelle)
set -e
G=$(cd "$(dirname "$0")/.." && pwd); B=$G/bau; R=$B/root; O=$R/opt/upscalinator
rm -rf $R; mkdir -p $O $R/usr/bin $R/usr/share/{applications,metainfo,icons/hicolor/scalable/apps,icons/hicolor/256x256/apps,doc/upscalinator,man/man1}
cp -a $B/python $O/python; P=$O/python; S=$P/lib/python3.12
# --- Python abspecken
rm -rf $P/include $P/share $P/lib/{pkgconfig,itcl*,tcl*,tk*,thread*} $S/{test,idlelib,tkinter,turtledemo,ensurepip,lib2to3,pydoc_data,config-3.12*} $S/site-packages/{pip,pip-*}
find $P/bin -mindepth 1 ! -name 'python3*' -delete; rm -f $P/bin/python3*-config
rm -rf $P/lib/Tix*
rm -f $P/lib/libpython3*.so*
rm -f $S/lib-dynload/_tkinter* $P/lib/libtcl* $P/lib/libtk*
SP=$S/site-packages; Q=$SP/PySide6
# --- Qt: nur Core, Gui, Widgets, Svg, DBus, XcbQpa, WaylandClient
cd $Q
keep="QtCore QtGui QtWidgets QtSvg QtDBus"
for f in Qt*.abi3.so; do n=${f%.abi3.so}; [[ " $keep " == *" $n "* ]] || rm -f $f; done
rm -rf *.pyi *.pyx typesystems glue include doc scripts support/generate_pyi* Qt/qml Qt/metatypes Qt/libexec Qt/resources assistant designer linguist lrelease lupdate qmllint qmlls qmlformat balsam* svgtoqml qsb rcc uic lconvert qmlcachegen qmltyperegistrar qmlimportscanner 2>/dev/null || true
find . -maxdepth 1 -type f -perm -u+x ! -name '*.so*' -delete
cd Qt/plugins; for d in *; do case $d in platforms|imageformats|iconengines|xcbglintegrations|platformthemes|platforminputcontexts|wayland-*|egldeviceintegrations) ;; *) rm -rf $d;; esac; done
rm -rf wayland-graphics-integration-server; rm -f platforms/{libqeglfs,libqlinuxfb,libqminimal,libqminimalegl,libqvkkhrdisplay,libqvnc}.so; rm -rf egldeviceintegrations; rm -f imageformats/libq{pdf,tga,wbmp,icns}.so platforminputcontexts/libqtvirtual*
rm -f ../translations/{qt_help,designer,assistant,linguist,qtquick,qtdeclarative,qtmulti,qtweb,qtserial,qtconn,qtloc}* 2>/dev/null || true
cd ../translations && ls | grep -vE '^qt(base)?_(de|en)\.qm$' | xargs -r rm -f
# --- Bibliotheken behalten, die wirklich gebraucht werden
cd $G/paketbau; $B/python/bin/python3 prune.py $O
# --- imagecodecs: nur AVIF, JPEG XL, CMS
cd $SP/imagecodecs; for f in _*.so; do case $f in _avif.*|_jpegxl.*|_cms.*|_shared*|_imcd.*) ;; *) rm -f $f;; esac; done
cd $G/paketbau; $B/python/bin/python3 prune.py $O
rm -rf $SP/ncnn/model_zoo; find $O -name tests -type d -prune -exec rm -rf {} +; find $O -name '__pycache__' -prune -exec rm -rf {} +; rm -rf $SP/numpy/f2py $SP/numpy/_core/include $SP/numpy/_core/lib $SP/cv2/data $SP/shiboken6/*.pyi
find $O -name '*.pyi' -delete; find $O -name '*.a' -delete
# --- Programm und Modelle
mkdir -p $O/app/upscalinator; cp -r $G/upscalinator/*.py $G/upscalinator/assets $G/upscalinator/lizenzen $O/app/upscalinator/; mkdir $O/app/upscalinator/models; cp $B/modelle/*.{bin,param,npz} $O/app/upscalinator/models/
# --- XCB-Hilfsbibliotheken und Vulkan-Lader mitliefern (nichts muss nachinstalliert werden)
mkdir -p $O/lib; for l in libxcb-cursor.so.0 libxcb-icccm.so.4 libxcb-image.so.0 libxcb-keysyms.so.1 libxcb-render-util.so.0 libxcb-util.so.1 libxcb-xkb.so.1 libxkbcommon-x11.so.0 libxkbcommon.so.0 libxcb-xinerama.so.0 libxcb-randr.so.0 libxcb-shape.so.0 libxcb-sync.so.1 libxcb-xfixes.so.0 libxcb-shm.so.0 libxcb-render.so.0; do cp -L $B/xlibs/$l $O/lib/ 2>/dev/null || cp -L $B/xlibs/$l.* $O/lib/$l; done
$O/python/bin/python3 -m compileall -q -j2 --invalidation-mode unchecked-hash $O/python/lib/python3.12 $O/app || true
install -m755 $G/paketbau/launcher $R/usr/bin/upscalinator; install -m755 $G/paketbau/launcher-cli $R/usr/bin/upscalinator-cli
install -m644 $G/paketbau/upscalinator.desktop $R/usr/share/applications/; install -m644 $G/paketbau/io.github.NatorWorks.Upscalinator.metainfo.xml $R/usr/share/metainfo/
install -m644 $G/upscalinator/assets/upscalinator.svg $R/usr/share/icons/hicolor/scalable/apps/; install -m644 $G/paketbau/icon256.png $R/usr/share/icons/hicolor/256x256/apps/upscalinator.png
install -m644 $G/paketbau/copyright $G/README.md $G/AENDERUNGEN.txt $R/usr/share/doc/upscalinator/; cp -r $G/upscalinator/lizenzen $R/usr/share/doc/upscalinator/; gzip -9nc $G/paketbau/upscalinator.1 > $R/usr/share/man/man1/upscalinator.1.gz
chmod -R u+rwX,go+rX,go-w $R; find $O -name '*.so*' -exec chmod 755 {} +; du -sh $O $O/python $O/app
