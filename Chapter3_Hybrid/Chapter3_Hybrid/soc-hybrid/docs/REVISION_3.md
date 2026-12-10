# Revision 3: measurable budgets and validated PDB generation

This update is based on `SOC_Cube_Hybrid_Solver(2).zip`, including the actual benchmark JSON files, rather than the result summary alone. Python package version: 0.2.0. **Start with [NEXT_STEPS_WINDOWS.md](NEXT_STEPS_WINDOWS.md).**

## What the uploaded results establish

The 20-sample `benchmark.json` reports:

| Scramble length K | Solved | Hit record cap |
|---|---:|---:|
| 0 | 20/20 | 0 |
| 4 | 20/20 | 0 |
| 8 | 20/20 | 0 |
| 14 | 9/20 | 11 |
| 16 | 5/20 | 15 |
| 18 | 1/20 | 19 |
| 20 | 1/20 | 19 |

The three benchmark files all report `pdb_enabled=false`. The supplied benchmark code unconditionally passes `max_expansions=10000` and `max_records=100000`; increasing `--seconds` alone cannot raise either ceiling. The files called `benchmark_deep.json` and `benchmark_extended.json` contain the same scramble strings and outcomes (timings differ), so they do not demonstrate a more generous search budget.

A `memory_budget` result means the record-admission limit was reached. It does not mean CUDA ran out of VRAM, the operating system ran out of RAM, or the checkpoint has reached an intrinsic capability ceiling. Weak neural ordering may contribute to frontier growth, but a controlled PDB/budget comparison is needed to measure its impact. The K=18 and K=20 results are mostly failures under these limits, not universal failure: each includes one verified success in the 20-case file.

The 2.55-second one-off CLI result and warm benchmark timings are not directly comparable: the CLI lazily loads the model during the first neural evaluation, while the benchmark warms it before timing search.

The one-node native IDA* result for `U R F D` uses the radius-4 exact cache. It verifies integration and exact local completion, not deep optimal-search scalability. The checkpoint pytest is skipped unless `SOC_CHECKPOINT` is set.

## Implemented changes

### Budget controls and reproducible comparisons

`tools/benchmark.py` now exposes `--nodes`, `--records`, `--batch-size`, `--depths`, `--weight`, `--policy-weight`, `--anchor-every`, `--exact-cap`, and `--threads`. Defaults for node/record budgets now match the CLI (100,000 expansions / 1,000,000 records), but every limit is explicitly recorded in output. No memory limit is secretly disabled.

`--cases benchmark.json` replays the original scramble strings. New generated cases use independent seed/K/sample streams so changing sample count or selected depths does not change other cases. `--require-pdb` prevents accidentally running a purported PDB comparison without a PDB path. Checkpoint hashes and PDB manifests are included in reports. Each completed case is saved to the output JSON, reducing lost results after an interruption.

### Smaller search records and safer budget boundaries

Full state bytes are now shared between record storage and dictionary keys rather than keeping a separate small NumPy state array per record. Policy payloads use compact float32 bytes and are released once their node expands; ancestry/state data remain available for path reconstruction. Better-path reopening still creates a new ancestry record and invalidates the old open entry. Periodic heap compaction removes only stale entries; live alternatives are retained.

Search results include admitted `records`, `peak_open`, and `heap_compactions`. These are counts, not byte-accurate RAM/VRAM measurements. The record cap still bounds allocated historical records as well as live nodes. Raising it has a real memory cost.

The solver now checks a pending batch for exact-cache completion *before* returning `memory_budget`. Such a solution needs no newly admitted frontier records. A batch that cannot fit and has no exact hit is rejected without neural inference. This change preserves the cap and prevents a missed solution at the admission boundary.

A controlled 10,000-record test, with an identical scramble, radius-2 engine and no neural guide, measured traced Python/NumPy peak allocations of **8,189,263 bytes before** and **5,830,654 bytes after** (about **28.8% lower**). Both runs expanded 753 states and generated 10,065 candidates before hitting the cap. This is one allocation microbenchmark, not total process RAM, GPU VRAM, or evidence of a deep solve-rate improvement. Raw output: `revision3_memory.json`.

### PDB generation and validation

The offline CUDA target can now be built with `SOC_BUILD_PYTHON=OFF`. This removes Python/pybind11 discovery from the generator's CMake configuration; it does not remove the CUDA toolkit/compiler requirement. The inference extension is rebuilt separately through pip. `tools/build_pdb_windows.ps1` sequences preflight, CMake build, generation and validation, checking each command's exit status.

Generation output streams to the terminal and `generation.log`. The GPU BFS stops once all abstract states are reached instead of performing an unnecessary final scan. The transition rules and byte layout are unchanged from the corrected v2 implementation.

The new native `inspect_pdb` routine scans every entry to build a full distance histogram, counts unknowns, requires exactly one zero at the root, and checks the root, one-move states and seeded sampled coordinates. Every sampled known distance must differ by at most one from known neighbors and every positive known distance must have a decreasing successor. `--exhaustive` checks all abstract coordinates instead of random samples. Partial tables keep their safe sentinel semantics, but **generation refuses to publish them by default**.

A further independent Python BFS through depth 3 checks native full-state lower bounds against known shallow distances. The regeneration script writes `validation.json` and a `complete` manifest field only after validation succeeds, and then publishes the staging directory. Standalone validation checks the public version/fingerprint/hash contract first. Content hashes, sampling and shallow tests are meaningful checks; sampled validation is not a formal proof for every table entry.

## What stronger PDBs can and cannot do

The full-state exact cache remains the only immediate exact-distance/endgame lookup. Even a complete projected PDB is a lower bound for the full cube. The native IDA* uses these bounds for pruning. Guided search uses them in its anchor ordering and to raise underestimated neural distances; it does not automatically prune all states with a large PDB value. If a neural estimate already exceeds the PDB bound, adding PDBs may not change that state's guided priority. Improvements must be measured, not assumed.

All weights, budgets and queue semantics retain their prior guarantees: guided solutions are replay-verified but not generally optimal, resource exhaustion is explicit, and the algorithm does not promise polynomial search or guaranteed K=20 completion under fixed limits.

## Validation and remaining work

- Updated pip and CMake Release extension builds succeeded on Linux/GNU C++ 13.3.0.
- **17 tests passed**, including the real supplied checkpoint (no skip), native/Python move agreement, geometric reference, full-state routing, budget outcomes, malformed PDB rejection, complete/partial coverage enforcement, corruption detection, exact completion at the record cap, and configurable benchmark arguments.
- Existing CLI optimal completion was replay-verified. All 60 supplied K=0/4/8 benchmark cases (20 each) solved again with the updated code on CPU, using three-second budgets; see `revision3_cpu_replay.json`. This is a shallow regression result, not a new deep GPU benchmark.
- No NVIDIA GPU or `nvcc` exists in this execution environment. **CUDA compilation, Windows script execution, full PDB generation, and the GPU PDB-enabled K=14–20 comparison have not been performed here.** No generated full PDB binaries are claimed or included.

The updated archive preserves your checkpoint, benchmark files and original ancillary files. Rebuild the native extension before using the new validator; old compiled binaries inside the attachment do not contain the new API. Follow the Windows guide to complete generation and run matched comparisons on your CUDA machine.
