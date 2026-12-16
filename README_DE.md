# SwitchTrain NX

![SwitchTrain NX Banner mit Nintendo Switch und Trainingskurve](assets/brand/readme-banner.png)

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](licenses/gpl-3.0.txt)
[![C++17](https://img.shields.io/badge/C++-17-blue.svg)](CMakeLists.txt)
[![Platform: Nintendo Switch](https://img.shields.io/badge/Platform-Nintendo%20Switch-red.svg)](HARDWARE_SUPPORT.md)

[English (README.md)](README.md) · [Benutzerhandbuch](USER_GUIDE_DE.md) · [Build-Anleitung](BUILD.md) · [Testbericht](TEST_REPORT.md) · [Trainings-Support](TRAINING_SUPPORT.md)

**SwitchTrain NX** ist ein hochperformantes, natives Offline-Trainings- und Inferenzstudio für neuronale Netze, entwickelt speziell für die Nintendo Switch V1 unter Atmosphère und Horizon OS. Es bringt lokales Machine Learning direkt auf Handheld-Hardware: Trainieren Sie kausale Sprachmodelle, optimieren Sie Adapter mit LoRA, verwalten Sie Datensätze und generieren Sie Text direkt auf der Konsole – komplett ohne Internetverbindung.

---

## Hauptmerkmale

- **Natives C++17-Runtime:** Optimierte CPU-Trainingspipeline mit NEON-Unterstützung, portabler FP32-Decoder und robuster Gradientenberechnung.
- **Hardware-Beschleunigung (deko3d):** Optionaler GPU-Pfad mit Scalar-vs-Shader-Paritätstests für den Tegra X1.
- **LoRA Fine-Tuning:** Unterstützung für Low-Rank-Adaption (Rank-4 Output-Adapter) auf Basis eingefrorener vortrainierter Modelle.
- **Interaktives Studio-UI:** Zehn integrierte Studiomenüs, Echtzeit-Loss-Charts (Trainings- und Validierungskurven), Gerätediagnose und Benchmarks.
- **Robutes Checkpoint-Management:** Atomare Speicherung mit `.prev`-Backup-Schutz, Speicher-Preflight-Prüfungen (`statvfs`) und Best-Loss-Sidecars.
- **Flexible Datensatz-Importe:** Integriertes Demokorpus oder Import eigener UTF-8-Textdateien von der microSD-Karte.

---

## Installation & Schnellstart

1. Laden Sie das neueste Release-Paket (`SwitchTrainNX-SD-Package.zip`) aus dem [Release-Verzeichnis](dist/) herunter oder bauen Sie das Projekt gemäß der [Build-Anleitung](BUILD.md).
2. Entpacken Sie das Archiv in das Stammverzeichnis Ihrer microSD-Karte (`/switch/SwitchTrainNX/`).
3. Starten Sie **SwitchTrain NX** über das hbmenu auf Ihrer Nintendo Switch.
4. Verwenden Sie die Studiouberfläche, um einen CPU-Selbsttest durchzuführen, Datensätze zu wählen oder zu importieren, Modellparameter anzupassen und das Training zu starten.

---

## Architektur & Dokumentation

- [Architekturübersicht](ARCHITECTURE.md) — Detaillierte Beschreibung von Speicherverwaltung, Layerschichten und Rechenpipelines.
- [Trainings-Support-Matrix](TRAINING_SUPPORT.md) — Unterstützte Modellgrößen, LoRA-Einschränkungen und Quantisierungsrichtlinien.
- [Hardware-Support & Sicherheit](HARDWARE_SUPPORT.md) — Temperaturmanagement, Akkuschutz und Sicherheitslimits für längere Handheld-Trainings.
- [Testbericht](TEST_REPORT.md) — Host-Testsuites, CTest-Abdeckung und NRO-Strukturvalidierungsergebnisse.
- [Deutsches Benutzerhandbuch](USER_GUIDE_DE.md) — Ausführliche Anleitung zur Bedienung der Studio-Oberfläche.

---

## Lizenz

Dieses Projekt ist unter den Bedingungen der **GNU General Public License v3.0** lizenziert. Siehe [licenses/](licenses/) für Drittanbieter-Hinweise (einschließlich newlib, libnx, deko3d und gcc-Runtime-Ausnahmen).

---
*Inspiriert von TegraNova · Entwickelt für mobiles KI-Experimentieren.*
