#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."

export DEVKITPRO="${DEVKITPRO:-/opt/devkitpro}"
export DEVKITA64="${DEVKITA64:-$DEVKITPRO/devkitA64}"
export PATH="$DEVKITPRO/tools/bin:$DEVKITA64/bin:$PATH"
jobs="${STNX_BUILD_JOBS:-2}"

cmake -S . -B build/host -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/host --parallel "$jobs"
ctest --test-dir build/host --output-on-failure
if [[ "${1:-}" != "--build-only" ]]; then
    make -C switch clean
fi
make -C switch -j "$jobs"
elf_header="$(LC_ALL=C "$DEVKITA64/bin/aarch64-none-elf-readelf" -h switch/build/SwitchTrainNX.elf)"
grep -E 'Class:.*ELF64' <<< "$elf_header"
grep -E 'Machine:.*AArch64' <<< "$elf_header"
python3 tools/verify_nro.py switch/SwitchTrainNX.nro

if [[ "${1:-}" == "--build-only" ]]; then
    exit 0
fi
python3 tools/package_release.py
