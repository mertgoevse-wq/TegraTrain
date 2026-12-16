# SwitchTrain NX – Benutzerhandbuch

[English](README.md) · [Build-Anleitung](BUILD.md) · [Testbericht](TEST_REPORT.md)

SwitchTrain NX trainiert ein kleines Sprachmodell direkt auf der Nintendo Switch. Beispieldaten, Training und Textgenerierung funktionieren offline. Die bisherige Prüfung umfasst Host-Tests, ARM64-Cross-Compile und NRO-Struktur. Der Start auf physischer Hardware steht aus.

## Installation und erste Schritte

1. Entpacke `SwitchTrainNX-SD-Package.zip` in das Stammverzeichnis der microSD-Karte. Alternativ kopiere `SwitchTrainNX.nro` nach `switch/SwitchTrainNX/`.
2. Öffne **SwitchTrain NX** im Homebrew Menu. Wähle **Deutsch**. Steuere das Menü mit dem Steuerkreuz und **A** oder per Touch.
3. Wähle **CPU-Selbsttest**, um ein kurzes Training mit bekannten Testdaten auszuführen. **Start / Weiter** beginnt das Demo-Training. Die Kurve zeigt den gemessenen Trainingsverlust.
4. Wähle **Speichern**, um den Stand zu sichern, und **Laden**, um ihn fortzusetzen. **B** stoppt das Training und speichert. **+** speichert beim regulären Beenden.
5. Gib unter **Text erzeugen** einen kurzen Anfang ein. Für die Demo eignen sich beispielsweise `The blue train` oder `The night train`.

## Modell und LoRA

Öffne **Modelldetails**. **Y** erstellt das Nano-Modell mit ungefähr 100.000 Parametern. Mit **X** kannst du Kontext, Breite, Anzahl der Köpfe, FFN-Breite, Schichten und Seed als sechs ganze Zahlen eingeben. Die Studio-Grenzen liegen bei 64 Kontext-Bytes, Breite 128, acht Köpfen, FFN-Breite 512 und vier Schichten. Die mögliche Konfiguration hängt auch vom Datensatz und Speicherbudget ab.

Trainiere oder lade ein natives Basismodell und wähle **LoRA starten**. Der Modus trainiert einen Rang-4-Adapter für den Ausgabekopf. **Speichern** und **Laden** beziehen sich im LoRA-Modus auf den Adapter. Bewahre den dazugehörigen Stand des Basismodells auf. Die App prüft beim Laden, ob dessen Gewichte zum Adapter passen.

## Eigene Daten

Speichere Text als UTF-8 unter `switch/SwitchTrainNX/datasets/train.txt`. Die Datei darf bis zu 2 MiB groß sein. Wähle **TXT importieren**. Die App verwendet einen abgetrennten Teil des Dateiendes für die Validierung. Eine Fortsetzung erfordert die Datei mit dem ursprünglichen Inhalt. Für Demo und eigene Daten gibt es getrennte Speicherstände unter `checkpoints/`.

## GPU und Ressourcen

Die CPU ist voreingestellt. Der optionale GPU-Modus prüft zuerst die deko3d-Ergebnisse gegen eine CPU-Referenz. Wenn der Test fehlschlägt oder einzelne Operationen nicht ausgeführt werden können, rechnet die CPU weiter. Die Verfügbarkeit von Akku-, Temperatur- und Speicherdaten hängt von den Horizon-Diensten ab. Die Oberfläche zeigt fehlende Werte als `--`.

Wenn der Applet-Modus zu wenig Prozessspeicher bereitstellt, halte **R** beim Start eines installierten Titels gedrückt, um hbmenu im Application Mode zu öffnen. Der GPU-Modus benötigt Application Mode. Die NRO verwendet die normalen Systemtaktraten.
