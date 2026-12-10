[CmdletBinding()]
param([string]$OutputDir='', [string]$BallDir='balls', [string]$BoundaryDir='boundary-cache',
      [switch]$RunDiameterProbes, [switch]$RunAblations)
$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
function Checked([string]$Tool,[string[]]$Arguments) {
    & $Tool @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Tool exited with $LASTEXITCODE" }
}
function Trial([string]$Dir,[string]$Profile) {
    & python matrix.py --device cuda --modes hybrid_v4 --seconds 60 --omp-threads 8 --ball-dir $BallDir --boundary-dir $BoundaryDir --v4-profile $Profile --out $Dir
    $matrixExit=$LASTEXITCODE
    if (!(Test-Path (Join-Path $Dir 'run.json'))) {throw "Incomplete run at $Dir"}
    Checked 'python' @('check_run.py',$Dir,'--ball-dir',$BallDir,'--boundary-dir',$BoundaryDir,'--allow-errors','--skip-partial')
    if ($matrixExit) {Write-Warning "Worker errors are included in $Dir"}
}
try {
    if (!$OutputDir) {$OutputDir=Join-Path 'runs' ('rtx3070_v4_'+(Get-Date -Format 'yyyyMMdd-HHmmss'))}
    if ((Test-Path $OutputDir) -or (Test-Path "$OutputDir.zip")) {throw "Choose a fresh OutputDir: $OutputDir"}
    Checked 'python' @('verify_inputs.py')
    Checked 'python' @('verify_math_v4.py')
    Checked 'python' @('v4_cache.py','--ball-dir',$BallDir,'--boundary-dir',$BoundaryDir)
    Checked 'python' @('-c','import numpy,psutil,torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(),torch.__version__)')
    Checked 'cmake' @('-S','.','-B','build-v4','-A','x64')
    Checked 'cmake' @('--build','build-v4','--config','Release','--parallel','--target','soc_contour','soc_contour_v3','soc_contour_v4','build_ball','build_boundary')
    Checked 'python' @('test_proof.py','--cuda-v3')
    Checked 'python' @('test_v4.py','--cuda')
    Checked 'python' @('test_stats_v4.py')
    Trial $OutputDir 'full'
    $params=@('report_tables_v4.py','--run',$OutputDir)
    if ($RunAblations) {
        $controls=Join-Path $OutputDir 'controls'
        foreach ($profile in @('no_prepass','tt512','forward_tree','fp32','no_beam_join','no_boundary','forward_beam','wide_8192')) {
            Trial (Join-Path $controls $profile) $profile
        }
        $params+=@('--controls',$controls)
    }
    if ($RunDiameterProbes) {
        $proof=Join-Path $OutputDir 'diameter'
        Checked 'python' @('prove_diameter21.py','--out',$proof,'--seconds','60','--threads','8','--public','2','--extra','1','--ball-dir',$BallDir,'--boundary-dir',$BoundaryDir)
        foreach ($record in Get-ChildItem $proof -Filter '*.json') {
            if ((Get-Content -Raw $record.FullName | ConvertFrom-Json).claim_lower_21) {
                Checked 'python' @('prove_diameter21.py','--check',$record.FullName,'--second-traversal','--ball-dir',$BallDir,'--boundary-dir',$BoundaryDir)
            }
        }
    }
    Checked 'python' $params
    $paper=Join-Path $OutputDir 'paper'
    $tablesDir=Join-Path $paper 'validation/v4'
    [void](New-Item -ItemType Directory -Path $tablesDir -Force)
    Copy-Item -Path 'validation/v4/tables' -Destination $tablesDir -Recurse
    Copy-Item -Path 'REPORT.tex','results_text.tex' -Destination $paper
    if (Get-Command pdflatex -ErrorAction SilentlyContinue) {
        $latexArgs=@('-interaction=nonstopmode','-halt-on-error','-jobname=Chapter3_Report_Final','REPORT.tex')
        Checked 'pdflatex' $latexArgs
        Checked 'pdflatex' $latexArgs
        Copy-Item 'Chapter3_Report_Final.pdf' $paper
        Copy-Item 'Chapter3_Report_Final.pdf' 'Chapter3_Report.pdf' -Force
    } else {Write-Host 'LaTeX sources refreshed. Run pdflatex -jobname=Chapter3_Report_Final REPORT.tex to compile.'}
    Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json | Out-File (Join-Path $OutputDir 'cpu.json') -Encoding utf8
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {nvidia-smi | Out-File (Join-Path $OutputDir 'gpu.txt') -Encoding utf8}
    Checked 'python' @('archive_run_v3.py',$OutputDir)
    Write-Host "Results saved in $OutputDir.zip"
} finally {Pop-Location}
