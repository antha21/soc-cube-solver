param([int]$Samples=5,[int[]]$Depths=@(4,8,12,14,16,18,20),[double]$Seconds=60,[long]$Nodes=10000000,[int]$MaxDepth=24)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force logs | Out-Null
$stamp=Get-Date -Format 'yyyyMMdd_HHmmss'
Start-Transcript -Path "logs\console_$stamp.txt"
try {
 cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DSOC_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
 if ($LASTEXITCODE -ne 0) {throw 'CMake configuration failed'}
 cmake --build build --config Release --parallel
 if ($LASTEXITCODE -ne 0) {throw 'Build failed'}
 ctest --test-dir build -C Release --output-on-failure
 if ($LASTEXITCODE -ne 0) {throw 'Physics test failed'}
 python tools/run.py --bin-dir build/Release --samples $Samples --depths $Depths --seconds $Seconds --nodes $Nodes --max-depth $MaxDepth
 if ($LASTEXITCODE -ne 0) {throw 'Generation/verification/benchmark failed; preserve the run logs'}
} finally {Stop-Transcript}
