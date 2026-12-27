<p align="center"><img src="upscalinator/assets/upscalinator.svg" width="96" alt=""></p>
<h1 align="center">Upscalinator</h1>
<p align="center">KI-Bildverbesserung für Linux und Windows – vergrößern, entrauschen, schärfen, restaurieren.<br>Alles läuft lokal, kein Bild verlässt den Rechner.</p>

![Upscalinator](bilder/01-hochskalieren.jpg)

## Funktionen
- **Hochskalieren** bis 8× und 32.000 Pixel, vier KI-Modelle für Fotos, Details, Kunst/Anime und schnelle Stapel
- **Entrauschen** und **Unschärfe entfernen** mit eigens trainierter KI (Linsenunschärfe und Verwacklung)
- **Autopilot**: misst Rauschen, Schärfe, JPEG-Artefakte und Gesichter und stellt alles passend ein
- **Gesichter wiederherstellen**, einzeln auswählbar
- **Objekte entfernen**, Staub- und Kratzersuche, Motivmaske, Zuschneiden, Drehen
- **Licht, Farbe, Filmkorn** und Umwandlung von SDR zu **HDR** (10 Bit)
- **Stapelverarbeitung**, Presets, Vorher-Nachher-Vergleich, Kommandozeile
- Öffnet JPG, PNG, TIFF, WebP, AVIF, HEIC, JPEG XL, BMP und Kamera-RAW; speichert JPG, PNG, TIFF, WebP, AVIF
- Deutsch und Englisch

![Vorher und nachher](bilder/vergleich.jpg)

## Bildschirmfotos
| | |
|---|---|
| ![Entrauschen](bilder/02-entrauschen.jpg)<br>Entrauschen | ![Licht und Farbe](bilder/06-licht-und-farbe.jpg)<br>Licht und Farbe |
| ![Objekt markieren](bilder/03-objekt-markieren.jpg)<br>Objekt markieren … | ![Objekt entfernt](bilder/04-objekt-entfernt.jpg)<br>… und entfernen |
| ![Zuschneiden](bilder/05-zuschneiden.jpg)<br>Zuschneiden | ![Stapelverarbeitung](bilder/07-stapelverarbeitung.jpg)<br>Stapelverarbeitung |

## Installieren
Pakete unter [Releases](https://github.com/NatorWorks/Upscalinator/releases) herunterladen.

| System | Befehl |
|---|---|
| Windows 10 und 11 (64 Bit) | `Upscalinator-1.0.1-Setup.exe` starten |
| Linux Mint, Ubuntu, Debian | `sudo apt install ./upscalinator_1.0.1_amd64.deb` |
| Fedora | `sudo dnf install ./upscalinator-1.0.1-1.x86_64.rpm` |

Meldet sich Windows mit „Der Computer wurde durch Windows geschützt“, auf „Weitere Informationen“ und dann „Trotzdem ausführen“ klicken. Das Setup ist nicht signiert.

Gebaut für 64-Bit-PCs (x86-64) ab Ubuntu 22.04, Mint 21, Debian 12 und Fedora 38. Python, Bibliotheken und KI-Modelle sind enthalten.
Entfernen: `sudo apt remove upscalinator` bzw. `sudo dnf remove upscalinator`.

### Grafikkarte
Gerechnet wird über Vulkan, ausgelegt für Intel, AMD Radeon und NVIDIA. Intel und AMD brauchen das Paket `mesa-vulkan-drivers` (meist vorhanden), NVIDIA den normalen Treiber. `upscalinator-cli --geraete` zeigt, was erkannt wurde. Ohne passende Karte rechnet die CPU, deutlich langsamer.

## Kommandozeile
```
upscalinator-cli --auto -s 4 -f png -o ~/fertig ~/Bilder/alt
upscalinator-cli bild.jpg --entrauschen 0.6 --schaerfen 0.4 -m foto -s 2
```

## Selbst bauen
Benötigt `curl`, `dpkg-deb`, `rpmbuild` und `binutils`. `upscalinator-modelle-1.0.tar.gz` von der Release-Seite nach `modelle/` legen, dann:
```
paketbau/vorbereiten.sh && paketbau/stage.sh && paketbau/build.sh
```
Die Pakete liegen danach in `bau/out`. Wie die eigenen Modelle trainiert wurden, steht in [training](training/README.md).

## Lizenz
Programm und eigene KI-Modelle: © 2026 Sascha Pape, [GPL-3.0-or-later](LICENSE).

Die fremden KI-Modelle sind eigenständige Dateien mit eigener Lizenz: Real-ESRGAN (BSD-3-Clause), RetinaFace/facexlib (MIT), MI-GAN (MIT), U²-Net (Apache-2.0), GFPGAN (siehe unten). Alle Texte und Quellen stehen in der [Übersicht](upscalinator/lizenzen/UEBERSICHT.txt).

> **Hinweis zur Gesichtswiederherstellung:** Das Modell GFPGAN steht unter Apache-2.0, enthält laut [seiner Lizenzdatei](upscalinator/lizenzen/Modell-GFPGAN-NICHT-KOMMERZIELL.txt) aber Anteile, die nur nicht-kommerziell genutzt werden dürfen (NVIDIA StyleGAN2: Forschung und Bewertung; DFDNet: CC BY-NC-SA 4.0). Für gewerbliche Nutzung oder Weitergabe bitte `gesicht.bin` und `gesicht.param` aus `/opt/upscalinator/app/upscalinator/models/` löschen – der Rest läuft ohne sie weiter.

Beispielfotos (alle CC0): Thomas Jarrand (Katze), David Clode (Hummer), Michal Kulesza (Fahrrad), Joshua Peisach (Steg am See), Sven Scheuermeier (Matterhorn), Monika Murren (Waldweg), Atlantios (Möwe), Erwan Hesry (Mandarinen), Troy Jarrell (Blüte), Free-Photos (Espresso), Rosan Harmens (Gebirge). Für die Vorher-Bilder beim Hochskalieren und Entrauschen wurden die Fotos künstlich verkleinert und verrauscht.

## Unterstützen
Ein Projekt von Sascha Pape. [Kaffee spendieren ☕](https://www.paypal.me/saschapape)

---
**English:**

![English interface](bilder/08-english.jpg)

Upscalinator upscales, denoises, sharpens and restores photos entirely on your own Linux or Windows PC, using Vulkan on Intel, AMD and NVIDIA graphics cards or the CPU. The interface is available in German and English. Packages are under Releases. Code and own models: GPL-3.0-or-later. The bundled face model GFPGAN contains parts licensed for non-commercial use only; delete `gesicht.*` for commercial use.
