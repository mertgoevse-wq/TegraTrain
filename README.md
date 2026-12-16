# SwitchTrain NX

![SwitchTrain NX banner showing a Switch and an illustrated training curve](assets/brand/readme-banner.png)

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](licenses/gpl-3.0.txt)
[![C++17](https://img.shields.io/badge/C++-17-blue.svg)](CMakeLists.txt)
[![Platform: Nintendo Switch](https://img.shields.io/badge/Platform-Nintendo%20Switch-red.svg)](HARDWARE_SUPPORT.md)

[Deutsch (README_DE.md)](README_DE.md) · [User Guide (DE)](USER_GUIDE_DE.md) · [Build Guide](BUILD.md) · [Test Report](TEST_REPORT.md) · [Training Support](TRAINING_SUPPORT.md)

**SwitchTrain NX** is a high-performance, native offline neural network training and inference studio designed specifically for the Nintendo Switch V1 running Atmosphère and Horizon OS. It brings local machine learning training directly to handheld hardware, enabling users to train causal language models, fine-tune adapters with LoRA, manage datasets, and generate text entirely offline on console.

---

## Key Features

- **Native C++17 Runtime:** Optimized CPU training pipeline with AVX/NEON support, portable FP32 decoder, and robust gradient accumulation.
- **Hardware Acceleration (deko3d):** Optional GPU compute path featuring scalar-vs-shader forward/backward parity gates for hardware acceleration on Tegra X1.
- **LoRA Fine-Tuning:** Support for low-rank adaptation (Rank-4 output adapters) on top of frozen pretrained base models.
- **Interactive Studio UI:** Ten integrated studio dialogs, real-time loss charts (training & validation curves), device diagnostics, and benchmark integration.
- **Robust Checkpoint Management:** Atomic saves with `.prev` backup protection, memory preflight checks (`statvfs`), and best-loss sidecars.
- **Flexible Dataset Import:** Built-in demo corpus or external UTF-8 text ingestion directly from the microSD card.

---

## Installation & Quick Start

1. Download the latest release package (`SwitchTrainNX-SD-Package.zip`) from the [releases](dist/) or build from source following the [Build Guide](BUILD.md).
2. Extract the archive to the root of your microSD card (`/switch/SwitchTrainNX/`).
3. Launch **SwitchTrain NX** via the hbmenu on your Nintendo Switch.
4. Use the studio interface to run a CPU self-test, select or import a dataset, configure model parameters, and start training.

---

## Architecture & Documentation

- [Architecture Overview](ARCHITECTURE.md) — Detailed breakdown of memory management, tensor layers, and compute pipelines.
- [Training Support Matrix](TRAINING_SUPPORT.md) — Supported model sizes, LoRA constraints, and quantization guidelines.
- [Hardware Support & Safety](HARDWARE_SUPPORT.md) — Thermal management, battery guards, and safety limits for sustained handheld training.
- [Test Report](TEST_REPORT.md) — Host test suites, CTest coverage, and NRO structure validation results.
- [User Guide (German)](USER_GUIDE_DE.md) — Detailed German user guide for the studio interface.

---

## License

This project is licensed under the terms of the **GNU General Public License v3.0**. See [licenses/](licenses/) for third-party notices (including newlib, libnx, deko3d, and gcc runtime exceptions).

---
*Inspired by TegraNova · Built for handheld AI experimentation.*
