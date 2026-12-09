# 100 Ideen für SwitchTrain NX, nach Wichtigkeit sortiert

Ich würde zuerst **Start, Training und Wiederherstellung auf einer echten Switch V1 absichern**. Danach lässt sich messen, welche Optimierungen längere oder größere Trainingsläufe tatsächlich praktikabel machen. Die Reihenfolge gewichtet Zuverlässigkeit, Nutzen im Alltag und technische Abhängigkeiten.

## 1–10 · Die erste stabile Version absichern

1. **Start auf einer echten Switch V1 prüfen.** Die NRO aus hbmenu starten und Applet Mode sowie Application Mode separat testen.
2. **Den kompletten CPU-Workflow auf der Konsole testen.** Demo trainieren, speichern, die App neu starten, fortsetzen und anschließend Text generieren.
3. **GPU-Vorwärts- und Rückwärtsrechnung auf Hardware validieren.** Den integrierten Paritätstest ausführen und einen ganzen Trainingslauf mit dem CPU-Ergebnis vergleichen.
4. **CPU, NEON und GPU für dieselbe Aufgabe messen.** Schrittzeit, Durchsatz und RAM-Spitze mit gleichem Modell, Kontext und Trainingsstand erfassen.
5. **Checkpoint-Wiederherstellung auf microSD prüfen.** Eine unterbrochene Speicherung simulieren und kontrollieren, ob sich der vorherige Stand aus `.prev` laden lässt.
6. **HOME, Standby und Aufwachen testen.** Prüfen, ob ein Training sauber pausiert und sein Fortschritt erhalten bleibt.
7. **Überlange Trainingsläufe testen.** Temperatur, Akkustand, Speicherentwicklung und wiederholte Checkpoints über eine längere Sitzung beobachten.
8. **Zu wenig RAM vor der Allokation erkennen.** Modell, temporäre Puffer und optionalen GPU-Speicher gemeinsam gegen das Prozessbudget prüfen.
9. **Operationen mit zu wenig freiem SD-Speicher abfangen.** Vor dem Speichern den Platzbedarf berechnen und den vorhandenen Checkpoint bei einem Fehler erhalten.
10. **Einen Diagnosebericht auf SD schreiben.** Build-Version, Startmodus, Backend, Speicherwerte und das Ergebnis der Selbsttests erfassen, damit sich Hardwarefehler nachvollziehen lassen.

## 11–20 · Das Training im Alltag besser steuern

11. **Einen Projektassistenten einbauen.** Datensatz, Modell, geschätzten RAM-Bedarf und Trainingsziel auf einem geführten Weg auswählen.
12. **Trainingsziele festlegen.** Nach einer bestimmten Zahl an Schritten, Epochen oder verarbeiteten Tokens automatisch stoppen und speichern.
13. **Den letzten Stand beim Start anbieten.** Datensatz, Modell, Schritt und letzte Validierung anzeigen und die Sitzung auf Wunsch wieder öffnen.
14. **Mehrere Projekte und Checkpoints pro Datensatz verwalten.** Experimente mit anderen Seeds und Modellgrößen parallel behalten.
15. **Die beste Version automatisch sichern.** Den Stand mit dem niedrigsten Validierungsverlust zusätzlich zum letzten Stand behalten.
16. **Trainings- und Validierungsverlust gemeinsam darstellen.** So wird sichtbar, wann das Modell den Trainingssatz weiter lernt, während die Validierung schlechter wird.
17. **Fortschritt und Restzeit anzeigen.** Die Schätzung aus der tatsächlichen Schrittzeit und dem gesetzten Trainingsziel berechnen.
18. **Modell- und Trainingsvorgaben übersichtlich machen.** Parameteranzahl, Kontext, Batch-Größe und effektive Lernrate vor dem Start anzeigen.
19. **Fehlermeldungen mit konkreten Alternativen versehen.** Bei RAM-Mangel beispielsweise die größte passende Kontextlänge oder ein passendes Preset anbieten.
20. **Sprache, Eingabe- und Anzeigeeinstellungen speichern.** Deutsch sowie zuletzt verwendete Studio-Einstellungen über Neustarts beibehalten.

## 21–30 · Geschwindigkeit und Speicher optimieren

21. **Profiling pro Trainingsphase einbauen.** Forward, Backward, Optimizer, Validierung und SD-Schreibvorgänge separat messen.
22. **CPU und GPU je nach Matrixgröße auswählen.** Die Umschaltschwelle aus Messungen auf dem Gerät ableiten und kleine Aufgaben bei Bedarf auf der CPU lassen.
23. **Temporäre Trainingspuffer wiederverwenden.** Allokationen pro Schritt reduzieren und die beobachtete Speicherspitze senken.
24. **NEON-Matrixmultiplikation nach Profiling optimieren.** Cache Blocking und gepackte Gewichte dort einsetzen, wo sie auf dem Cortex-A57 messbar helfen.
25. **CPU-Parallelisierung kontrolliert einführen.** Einen wiederverwendbaren Thread-Pool für große Operatoren einsetzen und Reaktionsfähigkeit sowie Temperatur mitmessen.
26. **GPU-Puffer über mehrere Operationen hinweg behalten.** Gewichte und Zwischenwerte möglichst selten zwischen CPU-Puffern und GPU-Speicher umkopieren.
27. **GPU-Kommandos bündeln.** Mehrere zusammengehörige Berechnungen einreichen, bevor die CPU auf deren Abschluss wartet.
28. **Tile-Größen und Workgroups systematisch vergleichen.** Die Varianten anhand echter Trainingsformen statt ausschließlich anhand quadratischer Matrizen auswählen.
29. **Aktivierungen auf Wunsch neu berechnen.** Größere Kontexte durch Gradient Checkpointing ermöglichen und den zusätzlichen Rechenaufwand anzeigen.
30. **FP16 gezielt anhand von Messungen evaluieren.** Geeignete Puffer komprimieren und FP32 für empfindliche Akkumulationen und Optimizer-Zustände beibehalten.

## 31–40 · Datensätze komfortabler und aussagekräftiger machen

31. **Einen SD-Dateibrowser für Datensätze anbieten.** Die feste `train.txt`-Position durch freie Dateiauswahl ergänzen.
32. **Datensatzvorschau und Statistik anzeigen.** Vorschau, Dateigröße, Textlänge, geschätzte Tokenanzahl und auffällige Zeichen sichtbar machen.
33. **Validierung über mehrere Fenster berechnen.** Das Ergebnis über einen reproduzierbaren Ausschnitt oder den gesamten Validierungssatz mitteln.
34. **Feste Trainings- und Validierungsdateien unterstützen.** Zusätzlich zur automatischen Aufteilung zwei ausdrücklich gewählte Dateien zulassen.
35. **Große Textdateien streamen.** Nur die benötigten Abschnitte puffern, damit die Datensatzgröße weniger stark vom RAM abhängt.
36. **JSONL mit auswählbarem Textfeld importieren.** Ungültige Zeilen mit Zeilennummer ausweisen und gültige Datensätze in der Vorschau zeigen.
37. **Prompt-Antwort- und Chat-Daten importieren.** Rollen, Nachrichten und Trennzeichen beim Import sichtbar machen.
38. **Antwortbezogenen Trainingsverlust unterstützen.** Beim Supervised Fine-Tuning nur ausgewählte Antwort-Tokens in den Loss einrechnen.
39. **Reproduzierbares Shuffling und Duplikaterkennung ergänzen.** Reihenfolgen mit einem Seed festlegen und identische Beispiele vor dem Split erkennen.
40. **Tokenisierte Datensätze zwischenspeichern.** Einen kompakten Cache mit Prüfsumme erstellen und bei Text- oder Tokenizer-Änderungen neu aufbauen.

## 41–50 · Mehr Kontrolle über das Training geben

41. **Warmup und Cosine Decay ins Studio übernehmen.** Die vorhandene Engine-Logik über das UI konfigurieren und die Einstellungen im Checkpoint sichern.
42. **Gradient Accumulation im Studio einstellbar machen.** Mehrere kleine Sequenzen pro Update nutzen und die effektive Batch-Größe anzeigen.
43. **Optimizer und Hyperparameter im Expertenmodus freigeben.** AdamW, Adam, SGD und Momentum zusammen mit Lernrate, Clipping und Weight Decay auswählbar machen.
44. **LoRA-Ziele und Rang auf der Konsole auswählbar machen.** Die in der Engine vorhandenen Projektionen zugänglich machen und Kosten sowie trainierbare Parameter anzeigen.
45. **Mehrere LoRA-Zielschichten gemeinsam trainieren.** Beispielsweise Aufmerksamkeitsprojektionen und Ausgabekopf in einem Adapterlauf kombinieren.
46. **Ein vorhandenes Modell mit einem neuen Korpus weitertrainieren.** Einen neuen Lauf mit übernommenen Gewichten und frisch initialisiertem Optimizer anlegen.
47. **Frühstopp anhand des Validierungsverlusts anbieten.** Eine Mindestverbesserung und Geduld in Validierungsschritten einstellen lassen.
48. **Numerische Probleme sichtbar machen.** Gradientennorm, Clipping, nicht endliche Werte und den betroffenen Trainingsschritt protokollieren.
49. **Größere Presets aus realen Messungen ableiten.** Micro und Small erst anbieten, wenn Durchsatz und RAM-Verhalten auf der Zielhardware bekannt sind.
50. **Experimentkonfigurationen wiederverwenden.** Modell, Datensatzkennung, Seed und Trainingsoptionen als Vorlage speichern und erneut starten.

## 51–60 · Textgenerierung und Modellvergleich verbessern

51. **Vorher-nachher-Vergleiche ermöglichen.** Den gleichen Prompt mit der Ausgangsversion und einem späteren Checkpoint nebeneinander ausführen.
52. **Text während der Generierung anzeigen.** Ausgaben schrittweise rendern und die Generierung mit einer Taste abbrechen.
53. **Sampling im Studio konfigurierbar machen.** Temperatur, Top-k, Top-p, Wiederholungsstrafe, Seed und maximale Länge einstellen lassen.
54. **Einen KV-Cache implementieren.** Bereits berechnete Schlüssel und Werte bei der Generierung mit unverändertem Kontext wiederverwenden.
55. **Umlaute und mehr UTF-8-Zeichen direkt darstellen.** Deutschsprachige Prompts und generierten Text mit `ä`, `ö`, `ü` und `ß` korrekt rendern.
56. **Eine Prompt-Bibliothek anlegen.** Häufig genutzte Eingaben speichern und beim Modellwechsel für vergleichbare Ergebnisse wiederverwenden.
57. **Einen kleinen Chat-Playground ergänzen.** Gesprächsverlauf für passende Modelle führen und die verbleibende Kontextlänge sichtbar machen.
58. **Basis und Adapter im Playground umschalten.** Dieselbe Eingabe mit und ohne LoRA testen, ohne den Trainingsstand zu verändern.
59. **Generierte Beispiele als TXT exportieren.** Prompt, Ausgabedaten und Modellstand mit ablegen, damit der Versuch reproduzierbar bleibt.
60. **Tests für Modellqualität definieren.** Feste Prompts und Referenzdaten verwenden und Validierungsverlust sowie Ergebnisbeispiele pro Checkpoint vergleichen.

## 61–70 · Modelle austauschen und importieren

61. **Die nativen Formate mit einem Host-Werkzeug inspizieren.** Architektur, Trainingsschritt, Datenkennung und Integrität von `.stnx` und `.stna` anzeigen.
62. **SafeTensors für die eigene Architektur exportieren und importieren.** Tensor-Namen, Layouts und Architekturmetadaten dokumentieren und den Rundlauf numerisch testen.
63. **Native LoRA-Adapter in Modellgewichte zurückführen.** Eine zusammengeführte Kopie exportieren und ihre Logits mit dem aktiven Adapter vergleichen.
64. **Einen robusten BPE-Tokenizer portieren.** Token-IDs für feste Texte gegen die jeweilige Referenzimplementierung testen.
65. **Einen kleinen GPT-2-artigen Decoder als erste externe Architektur unterstützen.** Zuerst Tokenizer und Inferenz abgleichen, anschließend das Training validieren.
66. **GGUF zunächst für eine unterstützte Architektur lesen.** Metadaten, Tensorformen und Tokenizer prüfen und ein kleines Referenzmodell laden.
67. **GGUF-Export mit Referenzprüfung ergänzen.** Ein exportiertes Modell in einem unabhängigen Host-Tool laden und seine Vorhersagen vergleichen.
68. **PEFT-Adapter für verifizierte Modellarchitekturen exportieren.** Zielnamen, Layouts und Skalierung so abgleichen, dass sich der Adapter im Referenztool laden lässt.
69. **Ein kleines externes Modell auf der Switch mit LoRA feinabstimmen.** Eine konkret getestete Architektur- und Größenkombination dokumentieren.
70. **Quantisierte Basismodelle für LoRA untersuchen.** Speichergewinn, Gradientenqualität und Trainingsgeschwindigkeit gegen die FP32-Variante prüfen.

## 71–80 · GPU und Hardware gezielter nutzen

71. **GPU-Zeit je Kernel messen.** Ausführungszeit von Wartezeit und CPU-GPU-Synchronisation unterscheiden.
72. **Batched GEMM auf der GPU implementieren.** Gleichartige Produkte aus Köpfen oder Micro-Batches gemeinsam ausführen.
73. **GPU-Reduktionen und Softmax bauen.** Numerische Stabilität mit unterschiedlichen Kontextlängen und extremen Eingabewerten prüfen.
74. **RMSNorm und Aktivierungen mit ihren Rückwärtsoperationen auf die GPU bringen.** Möglichst zusammenhängende Teile des Trainingsschritts auf dem Gerät belassen.
75. **Kausale Attention mit Rückwärtsrechnung portieren.** Zuerst kleine reproduzierbare Formen vergleichen und anschließend größere Kontexte messen.
76. **Optimizer-Updates auf der GPU testen.** AdamW-Zustände dort belassen, wenn die Gewichte bereits GPU-resident sind und sich ein Vorteil messen lässt.
77. **Asynchrones Puffern untersuchen.** Die CPU den nächsten Batch vorbereiten lassen, während die GPU den aktuellen verarbeitet.
78. **Ein Benchmark Center mit eigenen Ergebnisdateien integrieren.** CPU, GPU, SD und Ende-zu-Ende-Training mit dokumentierten Einstellungen vergleichen.
79. **Gemessene Backend-Profile lokal speichern.** Geeignete Thread-Zahl, Workgroups und Umschaltschwellen pro Gerät und Build wiederverwenden.
80. **Einen Modus für längere Sitzungen anbieten.** Durchsatz begrenzen, wenn Akku, Temperatur oder Bedienbarkeit es erfordern, und Pausengründe anzeigen.

## 81–90 · Modellbibliothek und Bedienung ausbauen

81. **Eine lokale Modellbibliothek erstellen.** Modelle, Adapter, Checkpoints, Datensätze und Speicherbelegung in einer Ansicht zusammenführen.
82. **Hugging-Face-Links als gezielten Import unterstützen.** Dateigröße, Format, Lizenz und Kompatibilität vor dem Download anzeigen.
83. **Downloads sicher fortsetzen.** HTTPS-Zertifikate prüfen, Teildateien getrennt halten und verfügbare Prüfsummen vor dem Import abgleichen.
84. **Online-Suche nach kompatiblen Modellen und Datensätzen ergänzen.** Ergebnisse anhand der tatsächlich unterstützten Architektur und des erwarteten RAM-Bedarfs filtern.
85. **Modellkarten offline verfügbar machen.** Herkunft, Lizenz, Tokenizer und lokale Testergebnisse zu heruntergeladenen Modellen behalten.
86. **Das Dashboard für Handheld und TV separat abstimmen.** Schriftgröße, Zeilenlänge und Abstände für beide Betrachtungsdistanzen testen.
87. **Controller- und Touch-Interaktionen vereinheitlichen.** Sichtbaren Fokus, Touch-Ziele, Zurück-Navigation und Dialogbestätigung über alle Ansichten konsistent machen.
88. **Kontrast und Textgröße einstellbar machen.** Trainingskurven zusätzlich mit Linienmustern oder Markierungen unterscheiden.
89. **Ein geführtes Offline-Tutorial integrieren.** Am Beispielkorpus den Ablauf von Training über Checkpoint bis zur Textprobe zeigen.
90. **Eigene Tokenizer als Experiment ermöglichen.** Kleine BPE-Vokabulare aus persönlichen Textsammlungen trainieren und mit dem Byte-Tokenizer vergleichen.

## 91–100 · Langfristige Forschungs- und Komfortfunktionen

91. **Kontextfenster dynamisch planen.** Kurze Sequenzen gemeinsam verarbeiten, ohne beim Padding unnötig Rechenzeit zu verbrauchen.
92. **RoPE als zusätzliche Positionskodierung implementieren.** Forward und Backward testen und gegen die vorhandenen absoluten Positions-Embeddings vergleichen.
93. **Gewichtete Datensatzmischungen ermöglichen.** Mehrere Korpora kontrolliert kombinieren und ihre Anteile sowie getrennte Validierungswerte protokollieren.
94. **Parametergruppen konfigurieren.** Bestimmte Schichten einfrieren oder Embeddings, Normierung und Ausgabekopf mit eigenen Lernraten trainieren.
95. **Speichersparende Optimizer experimentell evaluieren.** Zustandsbedarf und Konvergenz auf den gleichen Fixtures wie AdamW vergleichen.
96. **Checkpoint-Speicher auf SD besser verwalten.** Auf Wunsch nur die letzten Stände und den besten Stand behalten und den Platzbedarf vorab anzeigen.
97. **Experimente als Bericht exportieren.** Konfiguration, Datensatzkennung, Verlauf, Benchmarks und Prüfsummen in einem Ordner sammeln.
98. **ARM64- und Shader-Build in CI prüfen.** Pull Requests automatisch auf Host-Tests, DKSH-Erzeugung und NRO-Struktur prüfen lassen.
99. **Training gezielt per Skript auf dem Host reproduzieren.** Dieselben nativen Einstellungen, Daten und Checkpoints für Vergleichstests verwenden.
100. **Alternative Compute-Backends als Forschungszweig untersuchen.** Einen experimentellen Horizon-Backend-Prototyp erst dann weiterführen, wenn er einen Vorteil gegenüber deko3d zeigt.