# Roadmap

| Milestone | Delivered in this tree | Remaining gate |
| --- | --- | --- |
| M0 · Foundation | Local Git, upstream assessment, devkitPro and release scripts | Launch on Switch V1 in hbmenu |
| M1 · CPU training | FP32 causal decoder, four optimizers, bounded state, checkpoints and generation | Check on hardware through a full save and resume cycle |
| M2 · GPU compute | UAM-compiled 8×8 tiled FP32 GEMM, embedded DKSH, CPU/GPU parity gate | Console result for odd-size forward and transpose products |
| M3 · GPU training | Native linear forward and both backward products with CPU fallback for unsupported calls | End-to-end GPU loss and throughput comparison on Switch |
| M4 · Training Studio | Bilingual dashboard, TXT training, validation, prompt generation, Nano and bounded custom models, project wizard, goals, best checkpoints, dataset browser with JSONL/chat import, generation playground with comparison, chat mode, prompt library and exports, diagnostics report and benchmarks | Physical console verification of the studio flows |
| M5 · LoRA | Frozen native base, five target choices in the core, rank-4 vocabulary head in the studio, fingerprinted adapter persistence | External pretrained architecture, quantized bases, dropout and adapter merging |
| M6 · Hub and interchange | Versioned native checkpoint | HTTPS catalog, resume downloads and GGUF/SafeTensors/PEFT interchange |
| M7 · Optimization | ARM NEON linear CPU path, bounded GPU staging, periodic persistence, reusable training buffers, activation recomputation, per-phase metrics | Thread pool, asynchronous graph scheduling, mixed precision, hardware benchmark data, tuning and thermal qualification |
| M8 · Release | Reproducible local packaging, SHA-256 manifest and bilingual guides | Physical hardware test and completion of the remaining release gates |

The first hardware run should start on CPU, record the integrated training test, save and resume from SD, check suspend and battery behavior, then run GPU parity and compare CPU/GPU training on the same initial state. Preserve the tested output before changing backends.
