# Run from the project folder in a Visual Studio developer PowerShell with nvcc available.
# Rebuild the Python extension first: python -m pip install -e ".[test]"
param(
    [string]$Python = "python",
    [string]$BuildDir = "build-pdb-v3",
    [string]$Output = "pdb-v2"
)
$ErrorActionPreference = "Stop"
if (Test-Path $Output) { throw "Output already exists. Select a new -Output directory." }
Get-Command nvcc -ErrorAction Stop | Out-Null
Get-Command cmake -ErrorAction Stop | Out-Null
& nvcc --version
if ($LASTEXITCODE -ne 0) { throw "CUDA compiler check failed." }
& $Python -c "from soc_hybrid import _native; assert hasattr(_native, 'inspect_pdb'), 'Rebuild the updated Python extension first'"
if ($LASTEXITCODE -ne 0) { throw "Python extension preflight failed." }
& cmake -S . -B $BuildDir -DSOC_BUILD_PYTHON=OFF -DSOC_BUILD_CUDA=ON
if ($LASTEXITCODE -ne 0) { throw "CUDA CMake configuration failed; inspect the compiler/toolkit diagnostic." }
& cmake --build $BuildDir --config Release --target soc_pdb_generate --parallel
if ($LASTEXITCODE -ne 0) { throw "CUDA generator build failed." }
$Generator = Join-Path $BuildDir "Release/soc_pdb_generate.exe"
if (-not (Test-Path $Generator)) { $Generator = Join-Path $BuildDir "soc_pdb_generate.exe" }
if (-not (Test-Path $Generator)) { throw "Built generator executable was not found." }
& $Python tools/regenerate.py --generator $Generator --output $Output
if ($LASTEXITCODE -ne 0) { throw "PDB generation or validation failed. See the retained generation.log." }
