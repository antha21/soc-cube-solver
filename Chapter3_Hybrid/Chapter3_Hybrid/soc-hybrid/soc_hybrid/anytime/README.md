# Chapter III HybridV4

Use the [Windows V4 guide](V4_WINDOWS.md) for the 39-state RTX 3070 benchmark. The [research report](Chapter3_Report_Final.pdf) contains the audited Windows V3 results, fiber and Superflip proofs, and the V4 comparison protocol.

## Earlier versions

# Chapter III · Anytime optimal search on the SOC Cube

Extract the complete archive to a new directory. The prior hybrid project is at the top level. The new state-only engine, its frozen assets, report sources and benchmark tools live under `soc_hybrid/anytime/`. The optional installed CLI entry is `soc-hybrid anytime --state-hex HEX`. The standalone PowerShell runner below requires no installation of the old extension. Use the existing Chapter II environment with CUDA PyTorch, NumPy and psutil, Python 3.11+, CMake, and an MSVC C++17 toolchain.

### Run the workstation experiment

From an x64 VS developer PowerShell, activate the same CUDA environment used for Chapter II, then run inside the extracted folder:

```powershell
cd soc_hybrid/anytime
.\Run-Chapter3.ps1 -EvidenceDir 'E:\soc_cube\final_benchmark_artifacts' -OutputDir 'runs\primary' -IncludeMatchedTTControl
python check_run.py runs/primary --pdb pdb-v2
```

The launcher compares the six locked results with the supplied copies, builds the native shared library, checks a radius-three BFS oracle, and runs all 39 states sequentially in isolated workers. Five conceptual configurations yield six measured settings because pure beam uses both widths. With the optional `dual_tt` control this is 273 trials. The unaugmented matrix is 234 trials. All primary caps are 60 seconds after model/PDB initialization, including beam, double replay, ordering and certification. Process and sweep times include initialization and failures. Use a fresh output directory per run. An `active.events` journal belongs to the current worker if a run is interrupted. Its completed-contour events permit inspection of progress. A killed process alone cannot certify its active contour. A CUDA call already in flight may finish after the deadline. Its late solution earns no credit. The native search checks time at every visit; timings record any overrun. Out-of-memory or worker crashes produce error rows, never proofs.

The matrix passes only a checked 41-byte state to each search algorithm. Offline `prepare.py` alone uses the scramble to construct each paired state. It also generates selected deeper candidates and a separate set of four constructive Superflip certificates. Those upper bounds, the Chapter I optima, and the Chapter II saved paths are excluded from the fresh matrix inputs. Solver defaults are width 1024, depth 28, 4,096 inference chunk, ordered root and 18 child prefixes, and 65,536 direct-mapped TT slots. The pure-beam arms disable MCTS. BWAS uses 256 parents/batch, priority 0.8g − v(s), best-g reopening, and exact state keys. This adapts the published algorithm to the same ADI state encoding and weights. Evaluation counts, DFS visits, and GPU memory have different meanings. Report per-arm process RSS and PyTorch allocated/reserved peaks in bytes or MiB. The executable's `--seconds` option uses the common search clock.

The dual arm reproduces Chapter I's fixed canonical order, original node cap, and ordinary dual PDB lookup. The full and fixed hybrids use the same TT and root-symmetry settings. The optional `dual_tt` arm runs fixed order with matching TT and root symmetry and no beam. Use this control when attributing an effect specifically to the incumbent. `--yaw-root` adds three conjugate root probes via rotations that preserve U; descendants use the frozen forward/inverse maximum. Existing offline CPU diagnostics state their own settings; the timing comparison of interest is the fresh workstation matrix.

```powershell
python matrix.py --out runs/wide --modes hybrid_fixed hybrid_ordered --width 8192 --yaw-root
python solve.py --state-hex HEX --mode hybrid_ordered --device cuda --output certificate.json --journal progress.jsonl
python check_certificate.py --pdb pdb-v2 certificate.json --second-traversal
```

### Why the lower endpoint is valid

The projections have exact abstract HTM distances. Each projected move costs at most one. Inversion preserves word length and a conjugation fixing the marked U axis permutes the 18 generators. Each lookup therefore bounds the full distance from below. After the initial root probes, the first unexcluded contour is L. A fully exhausted contour d advances L to d+1. An interruption leaves L at d. A verified path of length U bounds the distance from above. L=U certifies equality, including at the root with zero visits. Without an incumbent the upper endpoint is null until a verified path arrives. The finite cap is 34, the inherited global upper bound.

Equal-face consecutive moves reduce to at most one turn. Adjacent opposite faces commute, so a shortest canonical representative exists with the fixed ordering. Every neural order is checked as a permutation of all 18 actions. Neither its scores, a hash collision, nor a partial contour can exclude a path. TT keys contain all 41 state bytes and the previous face, which completely describes successor restrictions. Entries record the **fully exhausted** remaining depth. A reuse requires equal state and face and at least as much exhausted depth. Entries are fresh for each contour. Replacement only discards pruning information. No ancestor-dependent pruning is used. The C++ proof uses the original Chapter I state/rank code. The compatibility layer uses a plain C ABI from Python ctypes so the proof kernel builds independently of the Python/CUDA ABI. The original pybind11 core remains available for legacy invocations.

Proof receipts include the exact state and root probes, frozen table hashes, native binary hash, all shallow action orders, the incumbent, and per-contour outcome, visits, prunes, expansions, canonical skips, leaves, visit signature, and elapsed time. The verifier reruns the actual contour with its recorded visit cap. It compares counters, signature and solution, then checks endpoint arithmetic and both replay models. The signature is diagnostic. Re-execution and the proof rules establish the certificate. `--second-traversal` independently reruns the strongest exhausted bound with fixed order and TT disabled using the same verified move and lookup primitives. `--skip-partial` can omit re-executing interrupted prefixes, which carry no exclusion beyond the completed bounds. For a new diameter claim, retain raw artifacts, repeat the bound-20 exhaustion independently, and audit the shared move/pruning assumptions; a timeout cannot support it.

### Data and builds

The package includes the original frozen weights and both complete PDB files, rebuilt on CPU and confirmed byte-for-byte against the locked Chapter I hashes. Torch checks the checkpoint hash before loading. The C++ block reads are preceded by file hash checks. `native/regenerate.cpp` uses a serial level-synchronous BFS with factored coordinate transitions and a bottom-up scan for dense frontiers. `rebuild_pdb` writes to its current directory. For an independent rebuild, run it in an empty directory and compare against `evidence/frozen_manifest.json`. The CUDA benchmark metrics belong to Chapters I and II.

Linux build with CMake: `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release` then `cmake --build build --parallel`. Direct equivalent: `g++ -O3 -DNDEBUG -shared -fPIC -std=c++17 -Inative/include native/contour.cpp -o build/libsoc_contour.so` after creating `build`. Windows builds with CMake Release. `results/` holds completed CPU diagnostics and witnesses. CPU timings are illustrative, including some concurrently scheduled diagnostic processes. `seeded_study.py` and `order_study.py` explicitly consume archived neural answers for isolated proof-stage experiments. Their times exclude generating these answers. The ordered study's RSS is a worker lifetime high-water mark. CPU-only rows have zero CUDA allocator bytes. These rows are separate from the fresh RTX protocol. The projection-only bound-20 searches have a documented external lower bound and run as separate mathematical case studies.

The exact Superflip projection lower bound is documented at https://cube20.org/. For the DeepCubeA BWAS convention see https://github.com/forestagostinelli/DeepCubeA and doi:10.1038/s42256-019-0070-z. The ordinary cube diameter reference is doi:10.1137/120867366. No six-marked-center diameter assumption enters the proof.
