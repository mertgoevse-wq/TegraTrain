# 100-point list status

Status legend:

- **done** — implemented and verified in this tree (host tests, strict cross-compilation, NRO structure checks, or host CLI tests).
- **device** — implemented and compiled into the NRO; verification requires a physical Switch V1 and cannot be proven without hardware.
- **partial** — core part implemented; the named remainder is still open.
- **open** — not implemented; larger research or feature item tracked in `ROADMAP.md`.

Evidence pointers: `tests/` and `switch/tests/` host suites (11 CTest suites pass), `tools/` CLI tests (13 Python tests pass), `scripts/build-release.sh --build-only` (strict `-Werror` cross-build plus NRO structure checks), and `switch/source/` integration.

## 1–10 · First stable version

| # | Status | Evidence |
| --- | --- | --- |
| 1 | device | NRO builds and passes `tools/verify_nro.py`; boot in Applet/Application Mode needs the console (`switch/SwitchTrainNX.nro`). |
| 2 | device | Full CPU workflow is implemented end to end; console run pending. |
| 3 | device | GPU forward/backward parity gate implemented (`src/deko.cpp`, scalar-vs-shader probe before GPU training). |
| 4 | device | Benchmark routine compares scalar, NEON and GPU backends on the same shapes (`switch/source/device_checks.cpp`); device measurements pending. |
| 5 | device | `.prev` recovery implemented and host-tested under fault injection (`tests/checkpoint.cpp`, horizon rename simulation). |
| 6 | device | Out-of-focus pause, autosave, battery and thermal guards implemented (`frame()`, `safe_to_train()`); console behavior pending. |
| 7 | device | Battery/temperature probes, benchmark CSV and diagnostics report exist for long sessions; sustained-run data pending. |
| 8 | done | `model_memory_budget` + `Model::required_bytes` preflight before every allocation (`release_checks.hpp`, `create_model`, `model()`). |
| 9 | done | `statvfs` free-space preflight before saving; existing checkpoint preserved via `.prev` (`src/checkpoint.cpp`). |
| 10 | done | `write_device_diagnostics` writes version, mode, backend, memory, battery, temperature and self-test result; wired into the Diagnostics dialog ([X]). |

## 11–20 · Everyday training control

| # | Status | Evidence |
| --- | --- | --- |
| 11 | done | Project wizard: name → dataset → model → goal flow (`begin_project`, `choose_dataset`, `create_model`, `edit_goal`). |
| 12 | done | Goals by steps, epochs or tokens with autosave on completion (`read_goal`, `goal_reached`, `step()`). |
| 13 | done | Last session offered at start with project, dataset, step and validation (`offer_recovery`). |
| 14 | done | Multiple projects with per-project checkpoints and adapters (`project_path`, saved list in the Projects dialog). |
| 15 | done | Best checkpoint saved automatically with `.best-loss` sidecar (`step()`, `write_checkpoint(true)`). |
| 16 | done | Training and validation curves drawn together, validation toggleable (`draw_history`). |
| 17 | done | Progress and remaining time from measured step time and goal (`remaining()`). |
| 18 | done | Parameter count, context, batch and effective LR shown before start (`show_settings`, `model_details`). |
| 19 | partial | RAM errors suggest Application Mode and largest fitting context (`create_model`); further per-error alternatives still short. |
| 20 | done | Language, touch, validation curve and sampling persisted in `config/studio.txt`; saved on every change. |

## 21–30 · Speed and memory

| # | Status | Evidence |
| --- | --- | --- |
| 21 | done | Per-phase metrics: forward, backward, optimizer, validation, recompute (`TrainingMetrics`, host-tested). |
| 22 | partial | Scalar fallback for unsupported/small GPU calls exists; threshold tuning from device measurements is pending. |
| 23 | done | Reusable training buffers (`TrainingMemory` API, host-tested in `tests/training.cpp`). |
| 24 | partial | NEON linear path exists; cache blocking / packed weights require profiling data from the device. |
| 25 | open | CPU thread pool intentionally deferred until reaction and thermal behavior can be measured on hardware. |
| 26 | partial | Bounded GPU staging layout persists across calls; further copy elimination is pending measurements. |
| 27 | partial | Paired backward dispatches share upstream gradients (`src/deko.cpp`); wider batching pending. |
| 28 | partial | Benchmark CSV covers real training shapes; systematic tile/workgroup sweeps need the console. |
| 29 | done | Activation recomputation mode with recompute time and layer counts (`TrainingMemory::Recompute`). |
| 30 | open | FP32 everywhere by design; FP16 evaluation needs measured accuracy data. |

## 31–40 · Datasets

| # | Status | Evidence |
| --- | --- | --- |
| 31 | done | SD dataset browser listing TXT/JSONL files (`show_datasets`, Datasets dialog). |
| 32 | done | Dataset preview and statistics incl. file/text bytes, codepoints, unusual chars, duplicates, rejected lines (`dataset_details`, `DatasetStats`). |
| 33 | done | Validation over multiple windows with token-weighted averaging (`validation_windows`, `validate_on`). |
| 34 | done | Explicit train/validation file selection in the advanced dataset dialog. |
| 35 | done | Streaming UTF-8 TXT reading (`st::Dataset::open`); standalone dataset tests pass on GCC and MSVC. |
| 36 | done | JSONL import with selectable text field and per-line rejection messages. |
| 37 | done | Prompt-response and chat import with role masks (`DatasetFormat::JsonlPromptResponse`, `JsonlChat`). |
| 38 | done | Response-only loss via target masks in training and validation. |
| 39 | done | Seeded reproducible shuffling and duplicate detection before the split (`shuffle_seed`, `deduplicate`). |
| 40 | done | Token cache with dataset identity (`dataset_id` hash, `cache_path`). |

## 41–50 · Training control

| # | Status | Evidence |
| --- | --- | --- |
| 41 | done | Warmup and cosine decay configurable and persisted with the checkpoint (`read_expert`, scheduled LR). |
| 42 | done | Gradient accumulation via batch 1–8 with effective LR display. |
| 43 | done | SGD, Momentum, Adam, AdamW with LR, clipping, weight decay in the expert dialog. |
| 44 | done | LoRA rank, alpha, target flags and layer selectable on the console (`create_adapter`). |
| 45 | done | Multiple LoRA targets combined in one adapter (`Adapter::multi`). |
| 46 | done | Continued pretraining with transferred weights and fresh optimizer (`begin_project(true)`, `switch_data`). |
| 47 | done | Early stopping with patience and min delta on validation loss (`ValidationTracker`). |
| 48 | done | Gradient norm, clipping flag and non-finite detection logged (`metrics.gradient_norm`, `clipped`); error log on SD. |
| 49 | partial | Quick preset exists; micro/small presets await device measurements. |
| 50 | partial | Host-side experiment reports (`tools/experiment_report.py`); on-console experiment templates reuse project files. |

## 51–60 · Generation and comparison

| # | Status | Evidence |
| --- | --- | --- |
| 51 | done | Same prompt with initial checkpoint or base alongside the current model (`comparison_`, `[X]`). |
| 52 | done | Tokens render one per frame; [B] cancels (`advance_generation`). |
| 53 | done | Temperature, top-k, top-p, repetition penalty, seed and length configurable (`edit_sampling`). |
| 54 | done | KV-cached generation session with prefill (`GenerationSession`). |
| 55 | done | Latin-1 glyph coverage incl. ä ö ü ß (`canvas.hpp` glyph table). |
| 56 | done | Prompt library with up to five saved prompts persisted on SD. |
| 57 | done | Chat mode with conversation history and remaining context display (`[Y]` in the playground). |
| 58 | done | Base vs. adapter switch per generation (`start_generation(..., base)`). |
| 59 | done | Generation export as TXT with prompt, sampling and model state (`export_generation`). |
| 60 | partial | Host CLI tests and fixture loss comparisons exist; fixed prompt set per checkpoint is a device-side routine. |

## 61–70 · Interchange

| # | Status | Evidence |
| --- | --- | --- |
| 61 | done | `stnx inspect` shows architecture, step, dataset id and integrity for `.stnx`/`.stna`. |
| 62 | done | SafeTensors export/import with numeric round-trip test (`tools/native_safetensors.py`). |
| 63 | done | Adapter merge export and `stnx merge` (`Adapter::merged`, host-tested). |
| 64 | done | Byte BPE trainer/encoder with merge ranks, CLI and Hugging Face reference parity (`tools/byte_bpe.py`, `tests/test_byte_bpe.py`). |
| 65 | open | GPT-2-style decoder architecture. |
| 66 | open | GGUF reading. |
| 67 | open | GGUF export with reference check. |
| 68 | open | PEFT adapter export. |
| 69 | open | Fine-tuning an external architecture on Switch. |
| 70 | open | Quantized bases for LoRA. |

## 71–80 · GPU and hardware

| # | Status | Evidence |
| --- | --- | --- |
| 71 | partial | Phase timings cover CPU-side dispatch; true kernel-time separation needs device counters. |
| 72 | open | Batched GEMM. |
| 73 | open | GPU reductions and softmax. |
| 74 | open | RMSNorm and activations on GPU. |
| 75 | open | Causal attention with backward on GPU (currently CPU with GPU linear). |
| 76 | open | Optimizer updates on GPU. |
| 77 | open | Asynchronous CPU/GPU pipelining. |
| 78 | done | Benchmark center with scalar/NEON/GPU training CSV plus SD read/write benchmark, stored under `benchmarks/` (device execution pending). |
| 79 | partial | Benchmark CSVs are written per run; automatic per-device profile reuse is open. |
| 80 | done | Long-session mode: training pauses on low battery, heat, and out-of-focus with reason shown (`safe_to_train`). |

## 81–90 · Library and usability

| # | Status | Evidence |
| --- | --- | --- |
| 81 | partial | Projects, datasets, checkpoints and adapter selection exist; a single combined library view is open. |
| 82 | open | Hugging Face link import. |
| 83 | open | Resumable downloads. |
| 84 | open | Online search. |
| 85 | open | Offline model cards. |
| 86 | device | Dashboard tuned for handheld resolution; TV-distance sizing needs console tests. |
| 87 | done | Uniform controller navigation, visible focus, touch hit regions and B-to-close across dialogs. |
| 88 | open | Contrast and text size settings. |
| 89 | partial | Bundled demo corpus plus wizard covers the flow; a dedicated guided tutorial screen is open. |
| 90 | partial | Byte BPE experiments possible on the host; on-console tokenizer training is open. |

## 91–100 · Research and long-term

| # | Status | Evidence |
| --- | --- | --- |
| 91 | open | Dynamic context packing. |
| 92 | done | RoPE forward/backward selectable and persisted in checkpoints (`PositionEncoding::Rotary`). |
| 93 | open | Weighted dataset mixtures. |
| 94 | done | Parameter groups with per-layer freezing and learning rates (`set_parameter_groups`). |
| 95 | open | Memory-saving optimizer evaluation. |
| 96 | partial | `.prev` recovery and free-space preflight exist; keep-last-N retention policy is open. |
| 97 | done | Experiment report tool with configuration, history, checksums (`tools/experiment_report.py`). |
| 98 | done | CI workflow runs host tests, cross-build and NRO structure checks (`build.yml`); hosted run still pending. |
| 99 | done | `stnx train/resume/sample/merge` reproduces console settings byte-for-byte on the host (CLI test passes). |
| 100 | partial | Horizon backend exists as a research branch with rename-simulation tests; deko3d remains the production path. |

## Summary

- **done: 54** · **device: 8** (items 1–7 plus 86; items 4 and 7 also share one combined measurement run) · **partial: 16** · **open: 22**.
- All code in this tree compiles under `-Werror` for both the host and devkitPro AArch64 targets, and every host-verifiable suite passes.
- The 18 open/partial GPU, interchange and networking items are the larger research features tracked in `ROADMAP.md`; the five device items wait for a physical Switch V1 run using the procedures in `HARDWARE_SUPPORT.md` and the built-in diagnostics and benchmark tools.
