[CmdletBinding()]
param([switch]$ChallengeOnly, [string]$OutputDir='', [string]$BallDir='balls',
      [string]$BoundaryDir='boundary-cache', [int]$Threads=8,
      [int]$PublicBases=2, [int]$ExtraBases=1, [double]$ProofSeconds=60)
$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
function Checked([string]$Tool,[string[]]$Arguments) {
    & $Tool @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Tool returned $LASTEXITCODE" }
}
try {
    if (!$OutputDir) { $OutputDir=Join-Path 'runs' ('rtx3070_v3_'+(Get-Date -Format 'yyyyMMdd-HHmmss')) }
    if ((Test-Path $OutputDir) -or (Test-Path "$OutputDir.zip")) {throw "Choose a new OutputDir: $OutputDir"}
    Checked 'python' @('verify_inputs.py')
    Checked 'python' @('-c','import torch, numpy, psutil; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(),torch.__version__)')
    Checked 'cmake' @('-S','.','-B','build-v3','-A','x64')
    Checked 'cmake' @('--build','build-v3','--config','Release','--parallel','--target','soc_contour','soc_contour_v2','soc_contour_v3','build_ball','build_boundary','audit_ball','fiber_birth')
    Checked 'python' @('v3_core.py','--ball-dir',$BallDir,'--boundary-dir',$BoundaryDir)
    Checked 'python' @('test_proof.py','--v2','--cuda-v3')
    Checked 'python' @('verify_fibers8.py')
    $params=@('matrix.py','--device','cuda','--modes','hybrid_v3','--seconds','60','--transport-seconds','4','--omp-threads',"$Threads",'--ball-dir',$BallDir,'--boundary-dir',$BoundaryDir,'--out',$OutputDir)
    if ($ChallengeOnly) {$params += @('--ids','sf0','sf1','sf2','sf3') + @(20..34 | ForEach-Object {'chapter1_{0:D3}' -f $_})}
    Checked 'python' $params
    Checked 'python' @('comparisons_v3.py',$OutputDir)
    Checked 'python' @('check_run.py',$OutputDir,'--ball-dir',$BallDir,'--boundary-dir',$BoundaryDir,'--skip-partial')
    $proof=Join-Path $OutputDir 'diameter'
    Checked 'python' @('prove_diameter21.py','--out',$proof,'--seconds',"$ProofSeconds",'--threads',"$Threads",'--ball-dir',$BallDir,'--boundary-dir',$BoundaryDir,'--public',"$PublicBases",'--extra',"$ExtraBases")
    foreach ($record in Get-ChildItem $proof -Filter '*.json') {
        $row=Get-Content -Raw $record.FullName | ConvertFrom-Json
        if ($row.claim_lower_21) {
            Checked 'python' @('prove_diameter21.py','--check',$record.FullName,'--second-traversal','--ball-dir',$BallDir,'--boundary-dir',$BoundaryDir)
        }
    }
    Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json | Out-File (Join-Path $OutputDir 'cpu.json') -Encoding utf8
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {nvidia-smi | Out-File (Join-Path $OutputDir 'gpu.txt') -Encoding utf8}
    Checked 'python' @('archive_run_v3.py',$OutputDir)
    Write-Host "Completed $OutputDir.zip"
} finally {Pop-Location}
