[CmdletBinding()]
param([ValidateSet(6,7)][int]$Radius = 7, [string]$OutputDir = '')
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
function Checked([string]$Tool, [string[]]$Arguments) {
    & $Tool @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Tool failed with exit code $LASTEXITCODE" }
}
try {
    if (!$OutputDir) { $OutputDir = Join-Path 'runs' ("rtx3070_v2_" + (Get-Date -Format 'yyyyMMdd-HHmmss')) }
    if (Test-Path $OutputDir) { throw "Choose a fresh output directory: $OutputDir" }
    Checked 'python' @('verify_inputs.py')
    Checked 'python' @('-c','import torch,numpy,psutil; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), torch.__version__)')
    Checked 'cmake' @('-S','.','-B','build-v2')
    Checked 'cmake' @('--build','build-v2','--config','Release','--target','soc_contour','soc_contour_v2','build_ball','audit_ball')
    Checked 'python' @('perimeter.py','--radius',"$Radius")
    $audit = Get-ChildItem -Path build-v2 -Filter audit_ball.exe -Recurse | Where-Object { $_.DirectoryName -notmatch 'Debug' } | Select-Object -First 1
    if (!$audit) { throw 'audit_ball.exe missing' }
    Checked $audit.FullName @("$Radius","balls/B$Radius.bin")
    Checked 'python' @('test_proof.py','--v2','--cuda-v2')
    $ids = @('sf0','sf1','sf2','sf3') + @(20..34 | ForEach-Object { 'chapter1_{0:D3}' -f $_ })
    $params = @('matrix.py','--device','cuda','--seconds','60','--omp-threads','8','--ball-radius',"$Radius",
        '--bidir-width','16384','--bidir-depth','14','--beam-fraction','0.5','--modes','hybrid_v2','--out',$OutputDir,'--ids') + $ids
    Checked 'python' $params
    Checked 'python' @('check_run.py',$OutputDir,'--skip-partial')
    $compare = @('audit_results_v2.py',$OutputDir)
    if (Test-Path 'runs/20261119-151238/protocol.json') { $compare += @('--prior','runs/20261119-151238') }
    Checked 'python' $compare
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) { nvidia-smi | Out-File (Join-Path $OutputDir 'gpu.txt') -Encoding utf8 }
    Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors |
        ConvertTo-Json | Out-File (Join-Path $OutputDir 'cpu.json') -Encoding utf8
    $archive = "$OutputDir.zip"
    if (Test-Path $archive) {throw "Result ZIP already exists: $archive"}
    Compress-Archive -Path $OutputDir -DestinationPath $archive
    Write-Host "Verified results: $archive"
} finally { Pop-Location }
