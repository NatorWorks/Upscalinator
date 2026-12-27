#!/bin/bash
# Holt Python, Bibliotheken und Modelle fuer den Paketbau (einmalig, braucht Internet).
# Vorher upscalinator-modelle-*.tar.gz von der Release-Seite nach modelle/ legen.
# Benoetigt: curl, tar, dpkg-deb, rpmbuild, binutils
set -e
G=$(cd "$(dirname "$0")/.." && pwd); B=$G/bau; mkdir -p $B/modelle $B/xlibs; cd $B
if [ ! -x python/bin/python3 ]; then
  curl -fL -o py.tgz "https://github.com/astral-sh/python-build-standalone/releases/download/20250612/cpython-3.12.11+20250612-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz"
  echo "15a3c9964e485f04d3c92739aca190616e09b2c4fac29b263432f6f29f00c6cf  py.tgz" | sha256sum -c -
  tar xzf py.tgz; python/bin/python3 -m pip install --only-binary :all: --no-deps -r $G/paketbau/requirements.txt
fi
while read -r url file sum; do
  [ -f "$file" ] || curl -fL -o "$file" "$url"
  echo "${sum#SHA512:}  $file" | sha512sum -c -
  rm -rf x; mkdir x; dpkg-deb --fsys-tarfile "$file" | tar x -C x
  for f in x/usr/lib/x86_64-linux-gnu/*.so.*; do [ -L "$f" ] || cp "$f" "xlibs/$(readelf -d "$f" | sed -n 's/.*SONAME.*\[\(.*\)\]/\1/p')"; done
done < $G/paketbau/xcb-pakete.txt; rm -rf x
for t in $G/modelle/upscalinator-modelle-*.tar.gz; do [ -f "$t" ] && tar xzf "$t" -C modelle --strip-components=1 --wildcards '*.bin' '*.param' '*.npz'; done
cp $G/modelle/*.{bin,param,npz} modelle/
[ -f modelle/detail.bin ] || { echo "Modelle fehlen: upscalinator-modelle-*.tar.gz nach modelle/ legen"; exit 1; }
echo "Fertig. Weiter mit: paketbau/stage.sh && paketbau/build.sh"
