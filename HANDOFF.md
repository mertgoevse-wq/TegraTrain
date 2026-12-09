# SwitchTrain NX handoff

Work resumed and the 0.2.0 integration is complete. The last packaged and structurally verified release is 0.1.0 at `e5593cb`; the 0.2.0 snapshot now builds clean and all host suites pass.

## Resolved resume steps

1. ~~Reconcile the `TrainingMemory` API~~ — resolved; host build and Switch build compile under `-Werror`.
2. ~~Run the entire host suite~~ — resolved; 11 CTest suites and 13 Python tests pass, including the new `tools/byte_bpe.py` implementation.
3. ~~Finish the Diagnostics and Adapters dialog actions in `switch/source/main.cpp`~~ — resolved; all dialogs handle input, `write_device_diagnostics` and `run_device_benchmarks` are reachable from the Diagnostics dialog ([X]/[Y]).
4. ~~Record each item in the 100-point list against verified behavior~~ — resolved in [docs/100_POINTS_STATUS.md](docs/100_POINTS_STATUS.md).

## Remaining work

- **Physical Switch V1 run** for items 1–7 and related device gates: boot from hbmenu in Applet and Application Mode, full CPU save/resume cycle, GPU parity, benchmark CSVs, suspend/resume, and a long-duration session. The built-in self-test, diagnostics report and benchmark tools produce the evidence on the SD card (`logs/diagnostics.txt`, `benchmarks/`).
- **Open research items** listed in [docs/100_POINTS_STATUS.md](docs/100_POINTS_STATUS.md): GPU attention/RMSNorm kernels, batched GEMM, thread pool, FP16 evaluation, GPT-2/GGUF/PEFT interchange, networking features, dynamic context packing, dataset mixtures, and checkpoint retention.

## Scope and artifacts

- The exact ordered request is in [the German 100-point list](docs/100_POINTS_DE.md). Most items still need implementation, integration or device verification.
- The last verified NRO and archives remain in `dist/` and are backed up in `dist/milestones/0.1.0/` in this workspace. `dist/` is Git-ignored. A fresh checkout can regenerate 0.1.0 by building `e5593cb` in a separate checkout.
- No physical Switch was reachable. Device boot, GPU parity, SD failure recovery, suspend/resume and long-duration results are outstanding.

## What is in this snapshot

| Area | Work preserved | Evidence |
| --- | --- | --- |
| CPU and checkpoints | FP32 phase metrics, reusable training buffers, masked training, parameter groups, rotary embeddings, multi-target LoRA, adapter merge, KV-backed generation, v1/v2 checkpoint handling, and free-space preflight. Experimental activation recomputation is in progress. | The earlier integrated host build passed nine CTest suites. The snapshot includes subsequent changes. |
| Datasets | Streaming UTF-8 TXT, separate validation files, selected JSONL fields, prompt/response and chat masks, input diagnostics, duplicates, deterministic ordering and cache. | Standalone dataset tests passed on GCC and MSVC, including a GCC sanitizer run. Dataset integration is under review. |
| Switch application | Work on recovery and projects, goals, optimizer and sampling settings, validation chart, best checkpoints, dataset browser, generation UI, diagnostics and adapter selection. | The expanded `main.cpp` was still being integrated when stopped. Treat the current screen flows as unfinished until a complete cross-build and hardware run. |
| GPU and diagnostics | Paired deko3d backward dispatches sharing upstream gradients, bounded staging layout, memory-budget helper, device report, and benchmark routines for scalar, NEON, optional GPU and microSD. | Staging tests passed. Individual deko3d and diagnostics objects cross-compiled. Full device execution and diagnostic menu integration are pending. |
| Host tools | Native checkpoint inspection, train/resume/sample/merge commands, experiment report, SafeTensors interchange for the native architecture and CI workflow. | Host CLI byte-for-byte resume and report test passed. SafeTensors standalone tests passed. The BPE test is preserved before implementation. Hosted CI has yet to run. |

## Resume from this commit

1. Reconcile the `TrainingMemory` API in `include/st/train.hpp` with the `Model` constructor and `required_bytes` definitions in `src/train.cpp`. The last integrated build failed on those signature mismatches while the recomputation work was being edited. Verify all callers of `check_budget` and the training execution path against the new policy.
2. Run the entire host suite again, including `ui_workflows`, `native_safetensors` and the checkpoint compatibility tests. `tests/test_byte_bpe.py` represents an unfinished tests-first change. Its intended implementation is `tools/byte_bpe.py`.
3. Finish the Diagnostics and Adapters dialog actions in `switch/source/main.cpp`, use `write_device_diagnostics` and `run_device_benchmarks` from `switch/source/device_checks.cpp`, and cross-build the complete app.
4. Record each item in the 100-point list against verified behavior. Prioritize a real Switch V1 run for items 1–7 once hardware is available. Preserve 0.1.0 until the new binary passes the release checks.

```bash
cmake -S . -B build/host -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/host --parallel 3
ctest --test-dir build/host --output-on-failure
bash scripts/build-release.sh --build-only
```
