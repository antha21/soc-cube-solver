# Validation record

> Initial-release record. See [REVISION_3.md](REVISION_3.md) for current memory layout, benchmark controls, generation checks and validation.

## Verified in this environment

- Linux x86-64, Python 3.12.14, GNU C++ 13.3.0; installed dependency versions in `environment.json`.
- Native extension built through setuptools/pip and separately through CMake Release.
- **13 tests passed** (latest recorded run: 8.29 seconds; see `test_results.txt`).
- 500 random-walk states × all 18 actions: **9,000** native/Python child-state comparisons.
- 30 independent 20-move walks compared against the supplied geometric sticker simulator.
- Full-state exact distances and suffixes checked against independent Python BFS through radius 2.
- Center-only unsolved state handling and all inverse actions checked.
- Exact-only routing verified to skip a deliberately failing guide and an unavailable checkpoint path.
- Mixed exact/neural batches, negative value sign, invalid neural outputs, input shapes, permutation/parity/orientation errors checked.
- Guided solution replay, a depth-4 native optimal solution, depth exhaustion and node/time/record budgets checked.
- Partial/sentinel PDBs loaded through real native storage; checksums, file sizes, root values and fingerprints tested.
- A state with both projected coordinates solved but an untracked edge cycle unsolved is correctly rejected as a goal.
- Supplied checkpoint loaded, metadata verified (ENV_VERSION=2, iteration=50,000), and actual inference executed.
- CLI smoke command `--scramble "U R F D" --mode optimal` returned `D' F' R' U'` with `optimal=true`, independently replayed.

## Seeded CPU smoke measurements

Actual supplied 50,000-iteration checkpoint; one sample per K; seed 20261102; radius 4; batch size 16; one PyTorch CPU thread; soft three-second search budget; **no large PDBs enabled**, because the uploaded files are incompatible. GPU was unavailable. Model warmup was performed separately.

| Scramble K | Outcome | Solution length | Search seconds | Expanded | Neural states |
|---|---|---:|---:|---:|---:|
| 0 | solved | 0 | 0.000 | 0 | 0 |
| 4 | solved | 4 | 0.000 | 0 | 0 |
| 8 | solved | 8 | 0.211 | 49 | 691 |
| 14 | time_budget | — | 3.026 | 785 | 11224 |
| 16 | time_budget | — | 3.053 | 881 | 12563 |
| 18 | time_budget | — | 3.019 | 849 | 12078 |
| 20 | time_budget | — | 3.139 | 689 | 9860 |

- Exact-cache startup: 0.036 seconds for 46,741 states.
- Checkpoint/model warmup: 0.310 seconds.
- One native evaluation call for 10,000 repeated exact-hit states, including validation and input/output handling: 1.969 ms. This is a warm repetitive microbenchmark, not random-PDB throughput or end-to-end solver latency.
- Guided K=8 solution is feasible, not certified optimal. K=0 and K=4 starts were exact hits and used zero neural evaluations.
- K=14–20 samples did **not** solve within their budgets. This small sample provides no meaningful solve-rate estimate and is not evidence that the full hybrid deployment is faster than the supplied beam solver.
- Raw moves, timings and settings are preserved in `benchmark_cpu.json`; source and binary input provenance is in `input_audit.json`.

## Not verified here

- CUDA generator compilation or GPU execution: no nvcc/toolkit/device was available.
- Full regenerated ENV_VERSION=2 PDBs and their coverage/diameter. Their bytes are not included or claimed to exist.
- GPU neural throughput, CPU/GPU overlap, peak VRAM, long-running stability, Windows/macOS builds, or representative K=14–20 solve rates.
- Production service load tests, hard request cancellation, or multi-process memory sharing.

The source package is complete, but these remain deployment acceptance work. A failed deep search is reported as a budget outcome, never as an invalid solution or proof of unsolvability.

## Required deployment acceptance

1. Build the CUDA target from the delivered corrected headers; compare its signature using the regeneration script.
2. Generate into a new directory; retain log/coverage and manifest. Never attach a manifest to legacy files.
3. Validate sampled abstract edges against `|d(s)-d(s')| <= 1` wherever both entries are known, zero only at the abstract root, and a decreasing successor for every nonzero known sampled distance. Use exhaustive checks where runtime allows. Confirm full-state shallow BFS lower-bound admissibility.
4. Rerun the shipped tests with the real checkpoint, then seeded benchmark sets with `--pdb-dir` and the target inference device.
5. Compare beam, neural-only hybrid, full hybrid and native IDA* under matched budgets; record verified success, solution quality, median/p95 latency, memory, expansions and exact-hit fractions.
6. Pin the validated dependency/toolchain versions and keep PDB assets immutable. For a service, enforce a worker-level memory ceiling and hard wall-clock deadline in addition to the solver's soft budgets.
