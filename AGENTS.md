# Project workflow

- Write regression tests before changing behavior. Run formatting, strict compilation and tests for each change.
- Use Conventional Commits and keep each commit scoped to a verified milestone or feature.
- Use C++17 for the runtime, CMake for the host, and devkitPro Makefiles for the Switch. Use clang-format for C++ and Black and Ruff for Python.
- Use English as the default application and documentation language. Maintain the German UI translation and user guide.
- Update `MISSION.md`, `ROADMAP.md`, `PROGRESS.md`, `ARCHITECTURE.md`, `HARDWARE_SUPPORT.md`, `TRAINING_SUPPORT.md`, `TEST_REPORT.md`, `BUILD.md`, `USER_GUIDE_DE.md` and `README.md` as relevant after each milestone.
- Record host tests, cross-compilation, NRO structure checks and physical console runs separately. Preserve the last verified installable milestone when changing the Switch runtime.

## Toolchain defaults

- Node.js LTS, Python 3.12 or later, Git and VS Code.
- Use pnpm when adding a JavaScript tool. npm is the fallback.
- Use Prettier and ESLint for JavaScript or TypeScript if those languages are introduced.
