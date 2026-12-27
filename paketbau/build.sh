#!/bin/bash
# Erzeugt .deb (Mint/Ubuntu/Debian) und .rpm (Fedora) aus root/
set -e; G=$(cd "$(dirname "$0")/.." && pwd); W=$G/bau; V=$(sed -n 's/^__version__ = "\(.*\)"/\1/p' $G/upscalinator/__init__.py); cd $W; OUT=$W/out; rm -rf $OUT deb rpm; mkdir -p $OUT
SZ=$(du -sk root | cut -f1)
mkdir -p deb/DEBIAN; cp -al root/. deb/
cat > deb/DEBIAN/control <<E2
Package: upscalinator
Version: $V
Section: graphics
Homepage: https://github.com/NatorWorks/Upscalinator
Priority: optional
Architecture: amd64
Installed-Size: $SZ
Maintainer: Sascha Pape <NatorWorks@users.noreply.github.com>
Depends: libc6 (>= 2.35), libstdc++6, libgl1, libegl1, libfontconfig1, libdbus-1-3, libx11-6, libx11-xcb1, libxcb1, libglib2.0-0 | libglib2.0-0t64, libvulkan1
Recommends: mesa-vulkan-drivers | vulkan-driver
Description: KI-Bildverbesserung mit GPU-Beschleunigung
 Vergroessert, entrauscht, schaerft und restauriert Fotos vollstaendig lokal.
 Enthaelt Gesichtswiederherstellung, Objekt-Entfernung, Licht- und Farbregler,
 HDR-Ausgabe und Stapelverarbeitung fuer JPG, PNG, TIFF, HEIC, AVIF und RAW.
 .
 Laeuft auf Intel-, AMD- und NVIDIA-Grafikkarten (Vulkan) oder auf der CPU.
 Alle Bibliotheken und KI-Modelle sind enthalten. Projekt von Sascha Pape.
E2
cat > deb/DEBIAN/postinst <<'E2'
#!/bin/sh
set -e
if [ "$1" = configure ]; then
  command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database -q /usr/share/applications || true
  command -v gtk-update-icon-cache >/dev/null 2>&1 && gtk-update-icon-cache -qtf /usr/share/icons/hicolor || true
fi
E2
sed 's/"\$1" = configure/"$1" = remove/' deb/DEBIAN/postinst > deb/DEBIAN/postrm
sed -i "1r $G/paketbau/schreibtisch.sh" deb/DEBIAN/postinst deb/DEBIAN/postrm  # Symbol auf dem Schreibtisch
chmod 755 deb/DEBIAN/post*
(cd deb && find . -type f ! -path './DEBIAN/*' -printf '%P\0' | xargs -0 md5sum > DEBIAN/md5sums)
dpkg-deb --root-owner-group -Zxz -z6 -b deb $OUT/upscalinator_${V}_amd64.deb
mkdir -p rpm/SPECS
cat > rpm/SPECS/u.spec <<E2
%global __os_install_post %{nil}
%global debug_package %{nil}
%global _build_id_links none
%global _binary_payload w6.xzdio
Name: upscalinator
Version: $V
Release: 1
Summary: AI image enhancer with GPU acceleration
Summary(de): KI-Bildverbesserung mit GPU-Beschleunigung
License: GPL-3.0-or-later AND BSD-3-Clause AND MIT AND Apache-2.0 AND LicenseRef-GFPGAN
URL: https://github.com/NatorWorks/Upscalinator
Packager: Sascha Pape
Vendor: Sascha Pape
AutoReqProv: no
Requires: glibc >= 2.35
Requires: libstdc++, mesa-libGL, mesa-libEGL, fontconfig, dbus-libs, libX11, libX11-xcb, libxcb, glib2, vulkan-loader
Recommends: mesa-vulkan-drivers
%description
Upscales, denoises, sharpens and restores photos entirely on your own computer.
Works on Intel, AMD and NVIDIA graphics cards (Vulkan) or on the CPU.
All libraries and AI models are included. A project by Sascha Pape.
%description -l de
Vergroessert, entrauscht, schaerft und restauriert Fotos vollstaendig lokal.
Alle Bibliotheken und KI-Modelle sind enthalten. Projekt von Sascha Pape.
%install
mkdir -p %{buildroot}; cp -al $W/root/. %{buildroot}/
%post
update-desktop-database -q %{_datadir}/applications >/dev/null 2>&1 || :
gtk-update-icon-cache -qtf %{_datadir}/icons/hicolor >/dev/null 2>&1 || :
%postun
update-desktop-database -q %{_datadir}/applications >/dev/null 2>&1 || :
%files
%defattr(-,root,root,-)
/opt/upscalinator
/usr/bin/upscalinator
/usr/bin/upscalinator-cli
/usr/share/applications/upscalinator.desktop
/usr/share/metainfo/io.github.NatorWorks.Upscalinator.metainfo.xml
/usr/share/icons/hicolor/scalable/apps/upscalinator.svg
/usr/share/icons/hicolor/256x256/apps/upscalinator.png
%doc /usr/share/doc/upscalinator
%doc /usr/share/man/man1/upscalinator.1.gz
%changelog
* Sun Dec 27 2026 Sascha Pape - $V-1
- Erste Veroeffentlichung
E2
sed -i -e "/^%post$/r $G/paketbau/schreibtisch.sh" -e "/^%postun$/r $G/paketbau/schreibtisch.sh" rpm/SPECS/u.spec
rpmbuild --define "_topdir $W/rpm" --target x86_64 -bb rpm/SPECS/u.spec > rpm/log 2>&1 || { tail -20 rpm/log; exit 1; }
cp rpm/RPMS/x86_64/*.rpm $OUT/; ls -la $OUT
