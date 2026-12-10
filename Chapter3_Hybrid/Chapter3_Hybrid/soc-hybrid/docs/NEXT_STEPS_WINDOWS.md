# Run the validated PDB pipeline and compare the same scrambles

Use the updated project folder and the same Python interpreter that successfully ran your CUDA checkpoint. The archive preserves your checkpoint and existing files; source changes require rebuilding the extension. Old Windows build outputs are not a rebuilt v0.2.0 extension.

## 1. Rebuild and include the checkpoint test

In PowerShell, from `SOC_Cube_Hybrid_Solver\soc-hybrid`:

```powershell
python -m pip install -e ".[test]"
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
$env:SOC_CHECKPOINT = (Resolve-Path .\deepcube_soc_checkpoint.pt).Path
python -m pytest tests -q
```

Your earlier `12 passed, 1 skipped` result is consistent with `SOC_CHECKPOINT` not being set: that environment variable controls the real-checkpoint test. CUDA-enabled PyTorch and the CUDA toolkit compiler are separate requirements; successful `--device cuda` inference does not prove that `nvcc` is installed/configured.

## 2. Generate and validate complete v2 tables

Open a Visual Studio developer PowerShell with the CUDA toolkit on PATH. Run:

```powershell
nvcc --version
cmake --version
.\tools\build_pdb_windows.ps1
```

The script uses a new `build-pdb-v3` directory and defaults to publishing `pdb-v2`. It does not replace an existing PDB destination. To select another output:

```powershell
.\tools\build_pdb_windows.ps1 -BuildDir build-pdb-v3 -Output pdb-v2-new
```

Equivalent manual commands, if you prefer to run each stage directly:

```powershell
cmake -S . -B build-pdb-v3 -DSOC_BUILD_PYTHON=OFF -DSOC_BUILD_CUDA=ON
cmake --build build-pdb-v3 --config Release --target soc_pdb_generate --parallel
python tools/regenerate.py --generator .\build-pdb-v3\Release\soc_pdb_generate.exe --output .\pdb-v2
```

For single-configuration CMake generators, the executable may be directly under `build-pdb-v3`. If CMake reports that the toolkit does not support the selected MSVC compiler, use a toolkit/compiler pair supported by NVIDIA; bypassing the compiler-version check is not part of this workflow. The supplied CMake cache selected Visual Studio 18 2026, but the attachment does not contain enough diagnostic output to establish the cause of its incomplete configuration.

The CUDA target now builds independently of Python/pybind11 discovery. Native lookup/inference still require the rebuilt extension from step 1. The largest GPU distance array is about 1.314 GiB, plus CUDA runtime overhead. Generation time is not measured here. Keep the GPU free of concurrent inference during generation.

Expected successful output:

- `pdb-v2/corner_center.pdb`: 176,359,680 bytes.
- `pdb-v2/edge.pdb`: 21,288,960 bytes.
- `pdb-v2/manifest.json`: matching move fingerprint, content hashes and `complete: true`.
- `pdb-v2/validation.json`: full histograms, zero unknown entries, sampled transition checks, shallow full-state checks.
- `pdb-v2/generation.log`: live generation output retained for diagnosis.

The script refuses incomplete tables by default. `--allow-partial` exists only for deliberate experiments; do not use it to label an incomplete table complete. No neural inference runs during validation. Sampled transition validation is stronger than checksums but is not an exhaustive proof of every distance. `tools/validate_pdb.py --exhaustive` checks every abstract state's transitions and can be very slow.

To recheck already-published assets:

```powershell
python tools/validate_pdb.py --pdb-dir .\pdb-v2 --samples 10000 --output pdb_check.json
```

## 3. Verify explicit PDB integration

```powershell
python -m soc_hybrid.cli --scramble "F B U B U L' R U'" --weights .\deepcube_soc_checkpoint.pt --device cuda --pdb-dir .\pdb-v2 --require-pdb --seconds 30 --nodes 100000 --records 1000000
```

Check that the result contains `pdb_enabled: true`. `--require-pdb` makes an omitted path an error. Full PDB distances remain lower bounds; only the full-state local cache supplies exact solution suffixes. Complete PDB coverage does not guarantee all K=20 searches fit a chosen budget.

## 4. Compare exactly the same K=14–20 cases

The attached `benchmark.json` has 20 samples per K. Replay it so both conditions use identical scramble strings. The older RNG sequence depended on the requested sample count, so matching the seed alone was not enough to compare the 10- and 20-sample files.

First measure the updated solver without PDBs at the larger explicit budget:

```powershell
python tools/benchmark.py --weights .\deepcube_soc_checkpoint.pt --device cuda --cases benchmark.json --depths 14 16 18 20 --seconds 30 --nodes 100000 --records 1000000 --output benchmark_v3_no_pdb.json
```

Then use identical limits with the PDB pair enabled:

```powershell
python tools/benchmark.py --weights .\deepcube_soc_checkpoint.pt --device cuda --cases benchmark.json --depths 14 16 18 20 --pdb-dir .\pdb-v2 --require-pdb --seconds 30 --nodes 100000 --records 1000000 --output benchmark_v3_with_pdb.json
```

For a direct comparison with the old benchmark's admission limits, use `--nodes 10000 --records 100000` in both commands. To isolate the effect of a larger record limit, keep everything else fixed. A record cap is not an OS RAM limit; monitor memory on your system before raising it further.

The new output records every configured budget, actual admitted record count, peak live-open count, stale-heap compactions, checkpoint hash, and the loaded PDB manifest. Results are saved after each completed case. Inference warmup and engine startup are reported separately from timed search.

K is scramble length, not known optimal distance. Your radius-4 `U R F D` test is solved using the local cache inside IDA*, so its one expanded node verifies that path but is not a deep IDA* performance measurement.

## Toolchain references

- NVIDIA Windows CUDA installation/verification: https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/
- CMake host-compiler selection (Visual Studio generators have their own toolset rules): https://cmake.org/cmake/help/latest/variable/CMAKE_LANG_HOST_COMPILER.html
