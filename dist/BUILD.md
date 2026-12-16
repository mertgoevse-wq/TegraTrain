# Build SwitchTrain NX

## WSL or Linux

Install GCC or another C++17 host compiler, CMake, Ninja, Git, Make and Python 3.12 or later. Install the devkitPro `switch-dev` group and ensure `deko3d`, `switch-tools` and `uam` are available. The tested SDK versions are listed in [HARDWARE_SUPPORT.md](HARDWARE_SUPPORT.md).

```bash
export DEVKITPRO=/opt/devkitpro
bash scripts/build-release.sh
```

The release command runs the host suite, builds and links the ARM64 executable, compiles the GLSL shader with UAM, packages the NRO, checks the ELF architecture and verifies the NRO sections and assets. It packages the committed source snapshot and writes `dist/SHA256SUMS.txt`. Use a clean Git checkout for release packaging. Add `--build-only` to stop after building and verifying `switch/SwitchTrainNX.nro` during development.

For builds from an extracted source archive, use `--build-only` or initialize and commit a local snapshot first if you need to generate a new source archive.

## Windows

With WSL and its toolchain configured, run from PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build-release.ps1
```

For host-only tests, a matching CMake/C++ toolchain can run:

```bash
cmake -S . -B build/host -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/host
ctest --test-dir build/host --output-on-failure
```

`-DSTNX_SANITIZERS=ON` enables address and undefined behavior checks on compatible host compilers. To inspect without building, run `python3 tools/verify_nro.py dist/SwitchTrainNX.nro`. Verify the packaged files with `cd dist && sha256sum -c SHA256SUMS.txt`.
