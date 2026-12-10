[CmdletBinding()]
param([string]$EvidenceDir = 'E:\soc_cube\final_benchmark_artifacts', [string]$OutputDir = '', [switch]$IncludeMatchedTTControl)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $files = @('chapter1_60s_benchmark.json','chapter2_paired.json','chapter2_paired.cases.json','chapter2_full.json','chapter2_full.cases.json','superflip_witness.json')
    foreach ($file in $files) {
        $source = Join-Path $EvidenceDir $file
        $bundled = Join-Path 'evidence' $file
        if ((Get-FileHash -Algorithm SHA256 $source).Hash -ne (Get-FileHash -Algorithm SHA256 $bundled).Hash) { throw "Locked evidence differs: $file" }
    }
    python verify_inputs.py
    if ($LASTEXITCODE) {throw 'Frozen evidence or case encoding check failed.'}
    python -c "import torch,numpy,psutil; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.__version__, torch.cuda.get_device_name())"
    if ($LASTEXITCODE) { throw 'Select your CUDA-enabled Chapter II Python environment.' }
    cmake -S . -B build
    if ($LASTEXITCODE) {throw 'CMake configuration failed.'}
    cmake --build build --config Release --target soc_contour
    if ($LASTEXITCODE) {throw 'Native build failed.'}
    python test_proof.py --pdb pdb-v2
    if ($LASTEXITCODE) {throw 'Proof-engine validation failed.'}
    if (!$OutputDir) { $OutputDir = Join-Path 'runs' (Get-Date -Format 'yyyyMMdd-HHmmss') }
    $modes = @('dual','beam1024','beam8192','bwas','hybrid_fixed','hybrid_ordered')
    if ($IncludeMatchedTTControl) { $modes += 'dual_tt' }
    python matrix.py --out $OutputDir --device cuda --seconds 60 --yaw-root --modes @modes
    if ($LASTEXITCODE) {throw 'Benchmark failed. Completed rows are in the run directory.'}
    Write-Host "Results: $OutputDir"
} finally { Pop-Location }
