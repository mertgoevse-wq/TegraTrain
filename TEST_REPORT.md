# Test report

## Host tests

| Suite | Coverage |
| --- | --- |
| Training | Finite differences across trainable weights and all LoRA targets. Causal masking, stable cross-entropy, optimizer arithmetic, micro-batch weighting, clipping, loss reduction, continuation, sampling and failed compute fallback. |
| Checkpoints | Exact resumed AdamW updates for model and adapter, corrupt-file rejection, prior checkpoint recovery and frozen base fingerprint checks. |
| Horizon rename simulation | Fault injection under Linux for destination conflicts and failed publication. Exercises recovery behavior without a Switch SD filesystem. |
| Studio | Controller navigation, touch hit regions, UTF-8 validation, byte tokens, dataset identity, validation window guards and custom model input. |
| UI workflows | Preference persistence, goals, expert and sampling parsing, run-state restore and dialog input parsing (`switch/tests/ui_workflows.cpp`). |
| NRO verifier | Valid synthetic package and rejection of truncated sections, asset overlap and bad shader or title. |

In controlled FP32 host fixtures, validation cross-entropy went from `2.88673` to `0.00399038` for full training and from `2.00881` to `0.00131653` for LoRA. These are fixture results. The tests verify learned token continuation and compare the LoRA base weights and optimizer arrays before and after the updates.

All five CTest suites passed under GCC 15.2 on Ubuntu/WSL for both Release and a Debug build with AddressSanitizer and UndefinedBehaviorSanitizer. The checkpoint suite also passed under native Windows MSVC. Strict compilation, clang-format, Black and Ruff checks passed.

The current tree passes **11 CTest suites** and **13 Python tests**, including the byte BPE tokenizer with Hugging Face reference parity and the host CLI round trip. The Switch application integration cross-builds under `-Werror` with devkitPro GCC for AArch64 and passes the NRO structure checks.

## Cross-compile and NRO structure

The release command checks `ELF64`/AArch64 output via the devkitA64 toolchain and generates `dist/BUILD_REPORT.md` with the packaged NRO's metadata, size, shader size and SHA-256. The structure verifier checks `NRO0`, `MOD0`, code segment ranges, the asset table, 256×256 baseline JPEG, NACP title and version, and `linear.dksh` in RomFS. These checks cover packaging and resource loading structure.

## Physical Switch

Physical testing is pending. The app includes a short **CPU self-test** plus the Diagnostics dialog that writes `logs/diagnostics.txt` (build version, start mode, backend, memory, battery, temperature, self-test result) and runs scalar/NEON/GPU plus microSD benchmarks into `benchmarks/`. In Application Mode, **Try GPU backend** runs scalar parity against the native shader's forward and two backward products before allowing GPU training. Boot, GPU dispatch, Joy-Con and touch behavior, suspend/resume, sustained thermals and SD durability are pending on Switch V1. Performance figures require console runs.
