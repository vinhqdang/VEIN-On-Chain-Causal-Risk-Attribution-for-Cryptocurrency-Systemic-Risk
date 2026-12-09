# Development notes

This public repository contains a single snapshot of the code, the offline data snapshot, the
result files and the manuscript. It is regenerated from the working repository; do not develop
here directly.

- Working repository (private, full history and working documents):
  `vinhqdang/VEIN-research-archive`. Continue all work there and push to its `main` branch.
- Updating this repository: in the working repository, regenerate the clean file selection with
  `manuscript/make_code_package.py` (plus the compiled manuscript, its figures, bibliography and
  class files), check it (tests pass, `manuscript/source/build_ms.py` reproduces the manuscript),
  and commit that tree here on top of the current `main`. Never push the working repository's
  history to this repository.
- Offline reruns: set `VEIN_SNAPSHOT=1` (see `README.md`).
