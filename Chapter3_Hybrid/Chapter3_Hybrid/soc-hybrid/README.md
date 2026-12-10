# Chapter III HybridV4

Use the [Windows V4 guide](soc_hybrid/anytime/V4_WINDOWS.md) for the 39-state RTX 3070 benchmark. The [research report](soc_hybrid/anytime/Chapter3_Report_Final.pdf) contains the audited Windows V3 results, fiber and Superflip proofs, and the V4 comparison protocol.

## Earlier versions

# SOC Chapter III release v2

The Windows launcher, solver, and test entry points are in [soc_hybrid/anytime/V2_WINDOWS.md](soc_hybrid/anytime/V2_WINDOWS.md). The single Chapter3_Hybrid.zip includes the frozen checkpoint and both pattern databases. Build the 2 GiB reverse ball locally using the launcher.

The [research note](soc_hybrid/anytime/validation/Research_Note.pdf) gives a constructive upper bound of 30 face turns for the single-oriented-center cube. Run the independent [sticker checker](soc_hybrid/anytime/verify_diameter30.py) from any directory with Python 3. The uploaded RTX 3070 benchmark and the new CPU reference results are preserved under [runs](soc_hybrid/anytime/runs). The matched v2 CUDA experiment is ready for workstation replication.

## Earlier Chapter III release

# Chapter III — Anytime optimal hybrid search

Start with [the Chapter III report](soc_hybrid/anytime/Chapter3_Report.pdf) and [the workstation instructions](soc_hybrid/anytime/README.md). The frozen weights and PDBs are included. Use the provided state-only entry point for the new experiments. The original engine is described below.

# SOC Cube — Hierarchical Hybrid Solver

**Revision 3 / package 0.2.0:** Start with [docs/NEXT_STEPS_WINDOWS.md](docs/NEXT_STEPS_WINDOWS.md) for your CUDA generation and matched benchmark commands. [docs/REVISION_3.md](docs/REVISION_3.md) explains the actual uploaded results, memory changes and current validation.

A native C++17 symbolic core, a Pybind11 batch bridge, and a Python/PyTorch search frontend integrated with the supplied `DeepCubeSOCNet` checkpoint format. Read **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** for the full engineering report and **[docs/VALIDATION.md](docs/VALIDATION.md)** for measured results and remaining deployment checks.

**Required correction:** the uploaded PDBs are abstraction distances, not full-state exact distances. Moreover, the uploaded C++ moves disagree with Python ENV_VERSION=2. The legacy corner PDB gives **5** for the corrected environment's one-move `R`, `R'`, `B`, and `B'` states. These files must not be used unchanged. The public loader rejects unversioned files.

The earlier validation documents below record the initial release; the Revision 3 report above records this update.

This implementation provides:

- A complete full-state reverse BFS cache (default radius 4, 46,741 states) with exact distances and solution suffixes. Hits never call or load the network.
- Native projected PDB lower bounds, combined with `max`, after version/hash validation.
- Batched neural evaluation only for exact-cache misses; values are converted from negative return to positive estimated distance.
- Weighted best-first search with periodic admissible-queue expansion, reopening, complete state keys and all 18 actions retained. Guided solutions are replay-verified but not labelled optimal.
- Bounded native IDA* for optimal solving, with explicit solved / depth-exhausted / budget-exhausted outcomes.
- Corrected CUDA offline PDB generator and a fingerprinted regeneration workflow. **CUDA generation is supplied but was not compiled or executed in the CPU-only validation environment.**

## Build

Use a separate virtual environment, Python 3.10+, a C++17 compiler, NumPy and PyTorch. No CUDA toolkit or LibTorch is required for the native extension. Choose the PyTorch wheel appropriate to your hardware using the official installer at https://pytorch.org/get-started/locally/.

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell alternative: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e '.[test]'
```

On Linux, if Python's configured compiler is unavailable:

```bash
CC=gcc CXX=g++ python -m pip install -e '.[test]'
```

Windows requires the Visual Studio C++ Build Tools. Windows/macOS builds were not tested here. Do not reuse the uploaded Windows `build/` directories or compiled `.pyc` files.

## Run immediately with your checkpoint

Keep `deepcube_soc_checkpoint.pt` from the original Machine Learning Model archive. This updated archive preserves the checkpoint from your uploaded archive. No regenerated full PDB binaries are included. The existing checkpoint is ENV_VERSION=2, iteration 50,000, K=20, and is compatible with this implementation.

```bash
python -m soc_hybrid.cli --scramble "F B U B U L' R U'" \
  --weights "/path/to/Machine Learning Model/deepcube_soc_checkpoint.pt" \
  --device cpu --seconds 30 --nodes 100000 --records 1000000
```

For CUDA inference, use `--device cuda` with a CUDA-enabled PyTorch installation. This is independent of the CUDA PDB build. Without `--pdb-dir`, the solver uses the exact local cache and neural guidance; it does not silently load the incompatible uploaded tables. Without `--weights`, it uses symbolic guidance only.

```bash
python -m soc_hybrid.cli --scramble "U R F D" --mode optimal --max-depth 8 --seconds 30
```

Exit code 0 means a replay-verified solution; code 2 means a search budget/depth/frontier outcome. Configuration/load errors raise exceptions and have nonzero exit status. `moves=[]` means solved already; `moves=null` means no solution returned.

## Regenerate the PDBs

The offline generator requires an NVIDIA GPU and CUDA toolkit. Its largest distance array is 1,410,877,440 bytes (~1.314 GiB), plus CUDA runtime/driver allocations. It computes transitions on the GPU rather than storing the original ~6.35 GB corner transition table. This reduces memory demand at the expense of extra ranking arithmetic; no speedup claim is made.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSOC_BUILD_CUDA=ON
cmake --build build --config Release --parallel
python tools/regenerate.py --generator build/soc_pdb_generate --output pdb-v2
# Windows multi-config generators: build/Release/soc_pdb_generate.exe
python -m soc_hybrid.cli --scramble "U R F D" --pdb-dir pdb-v2 \
  --weights "/path/to/deepcube_soc_checkpoint.pt" --device cuda
```

Use a new output directory. The script verifies native/generator move signatures, runs generation in a staging directory, hashes the outputs, writes the manifest, validates loading, then publishes the directory. Never add a manifest to the old files to bypass the guard. Missing entries remain sentinel 15 and contribute zero to the admissible bound; they never imply distance 15 or an exact solution.

For a CMake-only extension build, leave `SOC_BUILD_CUDA=OFF`, then `cmake --install build --prefix <python-site-packages>`. Prefer pip for installation of the Python packages; CMake installs only the extension.

## Python API

```python
from deepcube.soc_env import SOCCube
from soc_hybrid import Engine, pack, TorchGuide, HybridEvaluator, HybridSolver

engine = Engine(radius=4, exact_cap=1_000_000, pdb_dir=None)  # or "pdb-v2"
guide = TorchGuide("deepcube_soc_checkpoint.pt", device="cpu", microbatch=1024)
evaluator = HybridEvaluator(engine, guide)
solver = HybridSolver(evaluator, weight=1.5, policy_weight=0.2,
                      batch_size=64, anchor_every=8)
state = pack(SOCCube().apply_moves("U R F D".split()))

routing = evaluator.evaluate(state)  # exact, lower_bound, distance, policy
result = solver.solve(state, seconds=30, max_expansions=100_000,
                      max_records=1_000_000)
print(result.as_dict())

# Optional independent optimal solution search; has its own budget.
proof = solver.solve_optimal(state, max_depth=20, seconds=30,
                            max_nodes=1_000_000)
```

The raw native API `soc_hybrid._native.Core` is an internal interface; use `Engine` to enforce PDB hashes and environment compatibility. One `Engine` can be reused across solves. One evaluator/guide per concurrent worker is recommended because counters and lazy model loading are mutable.

## Tests and benchmark

```bash
# Linux/macOS optional checkpoint test:
export SOC_CHECKPOINT="/path/to/deepcube_soc_checkpoint.pt"
python -m pytest tests -q
python tools/benchmark.py --weights "$SOC_CHECKPOINT" --seconds 30 \
  --samples 20 --output benchmark.json
# Add --pdb-dir pdb-v2 --device cuda for the full deployment benchmark.
```

In PowerShell, use `$env:SOC_CHECKPOINT = 'C:\path\deepcube_soc_checkpoint.pt'`.

The small included CPU smoke sample is not a K=14–20 success-rate claim. Search time limits are soft: an in-progress native expansion, neural microbatch or checkpoint load finishes before the next deadline check. Use a worker-process deadline if a service needs hard cancellation.

## File map

| File | Responsibility |
|---|---|
| `native/core.hpp` | Full states, validity, moves, PDB lookup, exact BFS, bounded IDA* |
| `native/bindings.cpp` | Strict batch ABI, ownership, GIL release, exceptions |
| `native/include/*` | Supplied ranking/model code with documented move corrections |
| `native/generate.cu` | Corrected offline level-synchronous GPU BFS |
| `soc_hybrid/engine.py` | Versioned PDB loading, move agreement, public bridge |
| `soc_hybrid/neural.py` | Lazy safe checkpoint loading and batched inference |
| `soc_hybrid/solver.py` | Runtime routing, two search queues, replay validation |
| `soc_hybrid/cli.py` | CLI and machine-readable results |
| `deepcube/soc_env.py`, `deepcube/model.py` | Adapted supplied environment/model, retaining checkpoint compatibility |
| `tools/regenerate.py` | Safe PDB generation/publication |
| `tools/benchmark.py` | Seeded evaluation with explicit budgets |
| `tools/audit_legacy.py` | Reproduces the uploaded PDB incompatibility |
| `tests/` | Native/Python differential, geometric, routing, checkpoint and file tests |
| `docs/` | Technical report, input audit, measured validation |

Your original archives are unchanged. This is a standalone integration package, not a replacement training pipeline. Continue ADI in the original project using its ENV_VERSION=2 environment; supply resulting compatible checkpoints to this solver. Deploy from a pinned virtual-environment lock after completing the hardware acceptance checks in the report.
