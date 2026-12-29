# BonnBahn YOLO Sensor

**Testsystem.** Der Sensor wertet Kamerabilder lokal aus. Er verfolgt Züge über mehrere Bilder und fasst zusammenhängende Sichtungen zu einer Durchfahrt mit Zeitstempel zusammen. Die Fahrtrichtung im Bild lässt sich einer Streckenrichtung zuordnen.

Die Ergebnisse dürfen weder eine Überquerung freigeben noch eine Anlage steuern.

## Was erkennt der Sensor?

| Funktion | `track` (Standard) | `fixed` |
|---|---|---|
| Durchfahrt und Richtung | Ja | Ja |
| Zugart | Unbekannt | Personen- oder Güterzug |
| Schranke | Keine Auswertung | Offen, schließt, geschlossen oder öffnet |
| Lichtsignale | Keine Auswertung | Warnlicht und Straßenampel getrennt |

Bei unsicheren Beobachtungen kann der Sensor `unknown` melden. Ein Warnlicht allein belegt keine Schrankenstellung. Dunkelheit, Reflexionen und verdeckte Züge können die Erkennung beeinträchtigen.

Für neue Kameras eignet sich zunächst `track`. Das Profil `fixed` setzt einen passenden, kalibrierten Bildausschnitt voraus. Mit `--trains-only` entfällt dort die Schrankenlogik.

## Lokal testen

Mit Python in einer virtuellen Umgebung ausführen. Beim ersten Start ist eine Internetverbindung erforderlich.

```sh
python -m pip install -r requirements.txt
cp -n sensor.example.toml sensor.toml
python sensor.py --check-model
```

Für das kalibrierte Profil zusätzlich `--profile fixed` angeben. Der Nachtmodus nutzt standardmäßig die lokale Uhrzeit. Für die Sonnenstandsberechnung lassen sich optional `SENSOR_LATITUDE`, `SENSOR_LONGITUDE` und die Zeitzone `SENSOR_TIMEZONE` lokal setzen.

Mit `--stream` (RTSP) oder `--snapshot` (HTTPS) liest der Sensor die lokale Umgebungsvariable `CAMERA_URL`. Nur mit `--send` übermittelt er Ereignisse an die Sensor-API. Dafür sind eine freigeschaltete ID in `sensor.toml`, `SENSOR_ENDPOINT` und `SENSOR_API_KEY` erforderlich. Bilder bleiben lokal.

Im Onlinebetrieb prüft der Client beim Start und danach stündlich auf signierte Modellupdates. Programmupdates erfolgen separat.

## Testgewichte ab v0.2.3

Das Profil `fixed` nutzt weiterhin die bewährten Gewichte. Mit `--preview` lässt sich ein separat signierter Kandidat für die nächtliche Schrankenstellung lokal vergleichen. Er kann bei offener Schranke häufiger `unknown` melden. Der Testmodus blockiert `--send` und benötigt die Schrankenlogik.

```sh
python sensor.py --profile fixed --preview --check-model
python sensor.py --profile fixed --preview --snapshot
```

Für einen Vergleich dieselbe Videoaufnahme mit und ohne `--preview` auswerten. Dazu `--snapshot` durch `--video FILE --start 2026-01-01T00:00:00Z` ersetzen und die tatsächliche Startzeit einsetzen. Beide Varianten haben einen eigenen Modellindex und prüfen im Livebetrieb stündlich auf Updates. Für den erstmaligen Wechsel auf diese Programmversion den Client separat aktualisieren.

Beide Varianten von `fixed` prüfen die Bildrichtung zusätzlich bei Ein- und Ausfahrt. Kurze Sichtlücken bei Güterzügen können zu einer Durchfahrt zusammengefasst werden. Die Ausgabe kann sich dadurch um mehrere Bilder verzögern. Der Zeitstempel bleibt der Zeitpunkt der letzten Sichtung. Nur bei Videodateien nutzt die Schrankenanalyse auch nachfolgende Bilder. Die Streckenrichtung für Fahrten nach rechts wird lokal über `right` in `sensor.toml` festgelegt.

## Lizenz

Der Sensor steht unter der [AGPL-3.0](LICENSE). Er lädt die [Originalgewichte von Ultralytics YOLO26n](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt) separat. Es gilt die [Ultralytics-Lizenz](https://www.ultralytics.com/license).
