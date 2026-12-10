# Chapter I — Combinatorial Optimizer, env-v2 freeze candidate

This is the standalone Chapter I source archive derived from `Optimizer.zip`. It contains no neural model, PyTorch, hybrid search, HTML, or legacy PDB binaries. The original indexing/ranking is retained; corrected env-v2 transitions and CUDA host/device annotations are recorded in `provenance/*.diff`. The original archive and source SHA-256 values are in `provenance/origin.json`. This is a code freeze candidate pending your RTX 3070 generation logs, not a claim of newly verified GPU performance. The LaTeX is unchanged.

## One command on Windows

Prerequisites: Python 3.10+, CMake 3.24+, Visual Studio 2022 C++ build tools and Windows SDK, an NVIDIA driver and a CUDA Toolkit supporting your installed MSVC toolset. A CUDA-enabled PyTorch installation alone does not supply the required CUDA compiler/build integration. NVIDIA's compatibility guide: https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/

Extract the ZIP, open **Developer PowerShell for VS 2022**, enter the extracted `Chapter1_Optimizer` directory, then run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Run-Chapter1.ps1
```

That builds Release CPU/CUDA executables for compute capability 8.6, runs the independent physics test, verifies frozen source/move signatures, generates both PDBs sequentially, verifies their bytes/hashes/histograms/zeros/sentinels and all 18 single moves, then benchmarks standard and dual IDA* on identical cases. A timestamped run directory prevents overwriting your previous results. No third-party Python packages are required.

Defaults: 5 cases at each K=4,8,12,14,16,18,20; two modes per case (70 searches); 60 seconds and 10,000,000 DFS visits per search; maximum IDA* depth 24. Either budget can stop a case. K is scramble length, not certified distance. Execution order alternates standard/dual. Host PDB loading and its validation are excluded from the search timer in both modes; this is not a cold-start latency comparison.

For a shorter initial run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Run-Chapter1.ps1 -Samples 1 -Seconds 15 -Nodes 1000000
```

Exact expanded build commands (the script already runs these):

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DSOC_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
python tools/run.py --bin-dir build/Release --samples 5 --depths 4 8 12 14 16 18 20 --seconds 60 --nodes 10000000 --max-depth 24
```

## What to return

Send `logs/console_*.txt` and the small log/JSON files from the printed `runs/<timestamp>/` directory: `manifest.json`, `generation.log`, `single_moves.log`, `physics.log`, both `*.stats.json`, `gpu.json`, `cases.json`, `benchmark.json`, `run_status.json`, signatures and per-case logs. The two large `.pdb` files can stay on your workstation initially. To package only the evidence after a run:

```powershell
$run = Get-ChildItem .\runs -Directory | Sort-Object Name | Select-Object -Last 1
Compress-Archive -Path "$($run.FullName)\*.json","$($run.FullName)\*.log",'.\logs\*.txt' -DestinationPath .\Chapter1_Raw_Logs.zip
```

## Frozen physics and generator

State: corner permutation/twist, all 12 edge permutations/flips, and U-center residue modulo four. All 18 moves cost one (HTM). Env-v2 unprimed turns are **+90 degrees about the outward face normal**. For conventional clockwise face-view notation, swap quarter-turn primes on input/output; half turns are unchanged. The solver and generator use the same frozen 18-state signature. Independent integer sticker geometry checks actual rotation physics without using those transition tables.

`native/generate.cu` uses on-demand transitions and sequential uint32 wave arrays. Largest wave: 352,719,360 × 4 = **1,410,877,440 bytes**. The six-edge wave is 170,311,680 bytes and is allocated only after the first table's device arrays are freed. No huge precomputed transition matrix or explicit frontier array is used. Serialization packs two distances per byte. Exact files: 176,359,680 and 21,288,960 bytes, without legacy padding. Distance 15 is reserved for unknown; incomplete coverage or a depth outside 0..14 fails instead of producing a verified manifest.

The official generation entry point is `tools/run.py`: the native executable writes tables and measured timing/histogram sidecars; Python independently scans the serialized payloads, computes SHA-256, checks the sidecars, runs the native 18-move check, and atomically writes the final `manifest.json`. Calling the generator alone does not produce a verified manifest. Each single-move component must equal 1, including R/R'/B/B'.

Timing definitions: `generator_process_wall_seconds` covers the whole generator process (initialization, both tables, transfers and output). Each `generation_wall_seconds` covers its table's allocation, BFS, copy and PDB write, excluding later hashing. `bfs_wall_seconds` stops before serialization. `cuda_event_bfs_seconds` measures the event interval spanning allocation/setup/BFS; host submission gaps may be included, so it is not a sum of kernel execution durations. These are actual measured elapsed times to timer precision, not a theoretical or prefilled 103.5-second figure. GPU identity and device capacity accompany the result.

## IDA* and dual lookup

Direct native commands after a verified run (replace the timestamp):

```powershell
.\build\Release\soc_cube.exe --pdb-dir .\runs\TIMESTAMP --scramble "U R F D" --max-depth 24 --seconds 60 --nodes 10000000
.\build\Release\soc_cube.exe --pdb-dir .\runs\TIMESTAMP --scramble "U R F D" --max-depth 24 --seconds 60 --nodes 10000000 --dual
```

The full-state goal is checked explicitly. Completed searches print `STATUS: solved`, `OPTIMAL: true` and `INDEPENDENT_REPLAY: passed` only after a separate 54-sticker geometric replay restores every sticker and the U-center direction. Depth exhaustion prints `STATUS: unsolved`; time/node exhaustion prints `STATUS: timeout`, with the precise reason in `RESULT_JSON`. No failure prints Optimal. Exit codes: 0 success, 2 normal unsolved/budget termination, 1 validation/runtime error. The workflow treats 2 as a benchmark outcome and continues.

Standard bound: max(corner-center, six-edge). Dual bound: max(standard(s), standard(inverse(s))). Inversion includes cubie permutations, twists, flips, and center negation. It requires no additional PDB file or device allocation; the CPU pays extra inverse/ranking/lookups. No speedup is assumed. Full corner-center inverse lookup may be redundant; the edge abstraction can provide complementary bounds. No transposition table or neural ordering is introduced. IDA* keeps same-face pruning and canonical opposite-face ordering. Inconsistent dual bounds remain safe for this tree-based iterative-depth search; no closed-list consistency assumption is made.

`nodes` counts DFS visits, including bound-pruned visits and repeated iterations, not distinct expanded states. The native goal and independent replay certify feasibility. Optimality additionally relies on the correctly generated admissible tables and complete threshold search; a checksum alone is not a proof of admissibility. Use the verified run workflow, not arbitrary PDB files. Final GPU/PDB validation awaits your logs.

## Validation here

The native C++ solver and geometric self-test were compiled on CPU. The test covers 2,000 random-prefix/all-action geometry cases, inverse identities, coordinate round trips, abstraction/full-state transition agreement, and marked-center replay. Ten shallow standard/dual solver checks and depth/time/node failure checks used a deliberately weak synthetic admissible 0/1 table fixture; these are **not** generated GPU PDB results. See `tests/local_validation.json`. CUDA compilation/generation and Windows PowerShell execution require your workstation and are not claimed tested here.

To build just the CPU tests on Linux: `cmake -S . -B build-cpu -DSOC_CUDA=OFF`, then `cmake --build build-cpu` and `ctest --test-dir build-cpu --output-on-failure`.

To reproduce the CPU CLI regression checks without generated PDBs: `python tests/cli_smoke.py --bin-dir build/Release` (Windows), or use `--bin-dir build-cpu` on Linux. It creates and removes a temporary 198 MB synthetic fixture. Do not use that fixture for research benchmarks. `SOURCE_SHA256.json` freezes the delivered source and validation artifacts; the normal run does not modify them.
