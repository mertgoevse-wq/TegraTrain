# Mission

Build SwitchTrain NX, a native Nintendo Switch V1 training studio for Horizon OS and Atmosphère. Produce `dist/SwitchTrainNX.nro` and an SD installation archive. The console owns model training, validation, checkpointing and generation. A development host supplies the compiler and can optionally exchange model and dataset files.

## Release criteria

1. Cross-compile with devkitA64 and package a structurally valid ARM64 NRO with NACP, icon and required RomFS assets.
2. Train a small causal decoder from scratch, verify gradients numerically and demonstrate improved predictions on a controlled fixture.
3. Use ARM NEON where appropriate and offer deko3d forward and backward compute with a correct CPU fallback. Verify GPU parity on a real console before advertising the GPU path as hardware-tested.
4. Bound model memory, reject invalid inputs and support offline pause, checkpoint recovery, continuation and text generation.
5. Deliver controller-first English and German screens, build and test instructions, SD/source archives and verified hashes.

## Extended scope

The full brief also calls for a shared tensor operator API, full-model fine-tuning, LoRA and evaluated QLoRA, model presets and custom creation, advanced dataset preparation, Hugging Face model and dataset browsing, GGUF/SafeTensors/PEFT interchange, sampled chat, memory lifetime planning, performance tuning and long-running system safeguards. [ROADMAP.md](ROADMAP.md) tracks these against the release gates. [TEST_REPORT.md](TEST_REPORT.md) records evidence and outstanding hardware work.
