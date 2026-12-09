# SwitchTrain NX – Benutzerhandbuch

[English](README.md) · [Build-Anleitung](BUILD.md) · [Testbericht](TEST_REPORT.md)

SwitchTrain NX trainiert ein kleines Sprachmodell direkt auf der Nintendo Switch. Beispieldaten, Training und Textgenerierung funktionieren offline. Die bisherige Prüfung umfasst Host-Tests, ARM64-Cross-Compile und NRO-Struktur. Der Start auf physischer Hardware steht aus.

## Installation und erste Schritte

1. Entpacke `SwitchTrainNX-SD-Package.zip` in das Stammverzeichnis der microSD-Karte. Alternativ kopiere `SwitchTrainNX.nro` nach `switch/SwitchTrainNX/`.
2. Öffne **SwitchTrain NX** im Homebrew Menu. Wähle **Deutsch** (Taste in der Aktionsliste). Steuere das Menü mit dem Steuerkreuz und **A** oder per Touch.
3. Wähle **CPU-Selbsttest**, um ein kurzes Training mit bekannten Testdaten auszuführen. **Start / Weiter** beginnt das Demo-Training. Die Kurve zeigt den gemessenen Trainingsverlust und – wenn aktiviert – die Validierungskurve als hellere Linie mit Punkten.
4. Wähle **Speichern**, um den Stand zu sichern, und **Laden**, um ihn fortzusetzen. **B** stoppt das Training und speichert. **+** speichert beim regulären Beenden.
5. Gib unter **Text generieren** einen kurzen Anfang ein. Für die Demo eignen sich beispielsweise `The blue train` oder `The night train`.

Beim Start fragt die App, ob die letzte Sitzung fortgesetzt werden soll (**A** = fortsetzen, **B** = überspringen). Über **[-]** erreichst du die Projektliste: **A** öffnet das gewählte Projekt, **X** legt ein neues an, **Y** beginnt ein Continued-Pretraining mit neuen Gewichten und frischem Optimizer.

## Dialoge und Tasten

| Dialog | Tasten |
| --- | --- |
| Modelldetails | **A** eigenes Modell, **X** Quick-Preset, **Y** Positionscodierung RoPE/absolut, **B** schließen |
| Einstellungen | **A** Trainingsziel (Schritte/Epochen/Tokens), **X** Expertenwerte (Optimizer, Lernrate, Clipping, Weight Decay, Batch, Warmup, Kosinus, Frühstopp), **Y** Sampling (Temperatur, Top-k, Top-p, Strafe, Seed, Länge), **B** schließen |
| Text-Playground | **A** generieren, **X** mit Vergleich generieren, **Y** Chat-Modus, **R** Export als TXT, **Hoch/Runter** gespeicherte Prompts, **B** schließen/abbrechen |
| Projekte | **Hoch/Runter** wählen, **A** öffnen, **X** neues Projekt, **Y** Gewichte fortsetzen, **B** schließen |
| Datensätze | **Hoch/Runter** wählen, **A** öffnen, **X** erweitert (eigene Pfade, Format, Feld, Seed, Deduplikate), **Y** Vorschau und Statistik, **B** schließen |
| Diagnose | **A** Selbsttest, **X** Geraetebericht nach `logs/diagnostics.txt`, **Y** Benchmarks nach `benchmarks/`, **B** schließen |
| LoRA | **A** Standardadapter (Ausgabekopf, Rang 4, Alpha 8), **X** eigener Adapter (Rang, Alpha, Zielflags, Schicht), **B** schließen |

## Modell und LoRA

Öffne **Modelldetails**. **Y** erstellt das Nano-Modell mit ungefähr 100.000 Parametern. Mit **X** kannst du Kontext, Breite, Anzahl der Köpfe, FFN-Breite, Schichten und Seed als sechs ganze Zahlen eingeben. Die Studio-Grenzen liegen bei 64 Kontext-Bytes, Breite 128, acht Köpfen, FFN-Breite 512 und vier Schichten. Die mögliche Konfiguration hängt auch vom Datensatz und Speicherbudget ab.

Trainiere oder lade ein natives Basismodell und wähle **LoRA starten**. Standardmäßig trainiert der Modus einen Rang-4-Adapter für den Ausgabekopf; mit **X** wählst du Rang, Alpha, Zielflags (1 QKV, 2 Attention-Ausgabe, 4 FF auf, 8 FF ab, 16 Ausgabekopf) und Schicht. **Speichern** und **Laden** beziehen sich im LoRA-Modus auf den Adapter. Bewahre den dazugehörigen Stand des Basismodells auf. Die App prüft beim Laden, ob dessen Gewichte zum Adapter passen.

## Eigene Daten

Speichere Text als UTF-8 unter `switch/SwitchTrainNX/datasets/` (`.txt` oder `.jsonl`). Wähle **Datensätze**, um eine Datei frei auszuwählen. **X** erlaubt eigene Trainings- und Validierungspfade, das Format (0 TXT, 1 JSONL, 2 Frage-Antwort, 3 Chat), das JSONL-Textfeld, einen Shuffling-Seed und die Duplikaterkennung. **Y** zeigt Vorschau, Dateigröße, Textlänge, ungewöhnliche Zeichen, Duplikate und verworfene Zeilen. Die App verwendet andernfalls einen abgetrennten Teil des Dateiendes für die Validierung. Für Demo und eigene Daten gibt es getrennte Speicherstände unter `checkpoints/`.

## GPU und Ressourcen

Die CPU ist voreingestellt. Der optionale GPU-Modus prüft zuerst die deko3d-Ergebnisse gegen eine CPU-Referenz. Wenn der Test fehlschlägt oder einzelne Operationen nicht ausgeführt werden können, rechnet die CPU weiter. Die Verfügbarkeit von Akku-, Temperatur- und Speicherdaten hängt von den Horizon-Diensten ab. Die Oberfläche zeigt fehlende Werte als `--`.

Bei niedrigem Akkustand, hoher Temperatur oder beim Verlassen des Studios pausiert das Training automatisch und sichert den Stand. Der Diagnosebericht enthält Startmodus, Backend, Speicher, Akku, Temperatur und das Selbsttest-Ergebnis; die Benchmarks messen Skalar, NEON, optional GPU sowie microSD Lesen/Schreiben.

Wenn der Applet-Modus zu wenig Prozessspeicher bereitstellt, halte **R** beim Start eines installierten Titels gedrückt, um hbmenu im Application Mode zu öffnen. Der GPU-Modus benötigt Application Mode. Die NRO verwendet die normalen Systemtaktraten.
