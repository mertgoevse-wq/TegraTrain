# Hardware support

| Component | Target and implementation | Evidence |
| --- | --- | --- |
| Nintendo Switch V1 Erista | ARM64 native libnx NRO for Horizon OS and Atmosphère | Cross-build and NRO structure can be checked locally. Device boot is pending. |
| Cortex-A57 | FP32 scalar reference and AArch64 Advanced SIMD linear operations | Scalar path tested on x86-64. NEON code cross-compiled. |
| Maxwell GM20B | FP32, 8×8 shared-memory deko3d GEMM for forward, input gradients and weight gradients | UAM and AArch64 cross-build. The startup parity test must pass on hardware before GPU dispatch is used in training. |
| Shared LPDDR4 | The Switch V1 has 4 GB physical shared memory. The app budgets model allocations and GPU staging against a single process footprint. | Physical headroom and the GPU allocation budget are pending measurement. |
| SD card | Native checkpoint and optional UTF-8 dataset files | Host persistence and injected rename-failure tests. SD behavior is pending. |
| Input and display | Native framebuffer, controller focus and touch hit regions | Host navigation and coordinate tests. Handheld and docked behavior await hardware. |

The app uses normal system clocks. The FP32 implementation requires no tensor cores, BF16 or CUDA. This project has no validated Horizon Vulkan/NVK path. Native deko3d is the current device backend. CPU affinity, sustained temperature, kernel timings and memory bandwidth require hardware observations.

## Toolchain and upstream assessment

The development environment has devkitA64 r30 with GCC 16.1.0, libnx 4.12.0, deko3d 0.5.0, switch-tools 1.13.1 and UAM 1.1.0 installed. Git revisions below record independent upstream research. The build links the installed Switch libraries and compiles its own training and compute sources.

| Upstream | Reviewed revision | License identified | Relevance |
| --- | --- | --- | --- |
| [libnx](https://github.com/switchbrew/libnx) | `846b36ed45ee` | ISC | Applet lifecycle, input, framebuffer, RomFS and SD filesystem |
| [switch-examples](https://github.com/switchbrew/switch-examples) | `669786898205` | Check each example before reuse | Compute queue, storage buffers and DKSH loading in `Example09_SimpleCompute.cpp` |
| [deko3d](https://github.com/devkitPro/deko3d) | `373bfd43d8b2` | zlib | GPU memory blocks, compute queues and device synchronization |
| [pacman-packages](https://github.com/devkitPro/pacman-packages) | `efc2114e8a7d` | Per component | Device toolchain packaging |
| [Atmosphère](https://github.com/Atmosphere-NX/Atmosphere) | `7945d7ab5031` | GPL-2.0 | Target console homebrew environment |
| [ggml](https://github.com/ggml-org/ggml) | `4b326040f930` | MIT | Tensor graph and backend references. Operator-specific gradients require their own support checks. |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | `cb788dd96b9c` | MIT | GGUF and inference architecture reference |
| [llm.c](https://github.com/karpathy/llm.c) | `f1e2ace65149` | MIT | Reference C implementation of GPT-style forward, backward and parameter updates |
| [llama2.c](https://github.com/karpathy/llama2.c) | `350e04fe3543` | MIT | Compact C inference reference |
| [nanoGPT](https://github.com/karpathy/nanoGPT) | `3adf61e154c3` | MIT | Causal decoder and training-loop reference with PyTorch |
| [SafeTensors](https://github.com/huggingface/safetensors) | `5161af834225` | Apache-2.0 | Tensor interchange specification |
| [QVAC Fabric](https://github.com/tetherto/qvac-fabric-llm.cpp) | `755a3e14935a` | MIT | Provides LoRA training on desktop/mobile backends. Its Vulkan path does not establish a working Horizon backend. |
