# Training der eigenen Modelle
1. Bilder holen (auf Ubuntu 24.04): `apt-get download $(apt-cache search -n 'wallpaper|backgrounds' | awk '{print $1}')`, jedes Paket mit `dpkg-deb -x` nach `photos_raw/<paketname>/` entpacken. Urheber und Lizenz jedes Bildes: `usr/share/doc/<paket>/copyright`.
2. `prep.py` schneidet Kacheln, `train.py noise 6500 16` und `train.py blur 5000 16` trainieren Entrauschen und Schärfen.
3. `pilot_data.py 1 24000`, `pilot_data.py 2 24000`, `pilot_train.py` trainieren den Autopiloten.
4. `evalu.py noise|blur` vergleicht mit herkömmlichen Verfahren, `umwandlung/convert.py own` erzeugt die ncnn-Dateien.

Die Skripte erwarten die Ordner `data/`, `photos_raw/`, `models/`, `app/` neben sich.
