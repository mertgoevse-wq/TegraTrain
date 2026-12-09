# Progress

## Paused 0.2.0 work

The currently committed development snapshot is paused at the user's request. See [HANDOFF.md](HANDOFF.md) for the latest verification, build issue, repository paths and resume order. The earlier 0.1.0 release remains the packaged baseline.

## 2026-12-09

- Initialized a project-local Git repository and recorded the installed devkitPro toolchain and upstream platform research. Created TegraNova-inspired README art and a baseline JPEG app icon.
- Built a portable FP32 decoder and verified gradient accuracy, ordinary training, LoRA with a frozen base, deterministic sampling and bit-for-bit continuation through native checkpoint files on the host.
- Built the ARM64 NRO with native English and German studio, bundled demo corpus, TXT import, Nano and custom models, controller/touch, telemetry and generation. Preserved the first structurally valid CPU training milestone in `dist/milestones/M1/` before integrating LoRA.
- Cross-compiled the optional deko3d path and embedded the UAM shader in RomFS. The on-device parity gate covers linear forward, input gradients and weight gradients. Physical execution is pending.

`BUILD.md` gives the repeatable build commands. `TEST_REPORT.md` distinguishes the evidence tiers and `ROADMAP.md` records unimplemented scope and hardware release gates.
