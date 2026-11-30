# Run the final CNN runs (best tuned settings, 5 seeds, one test evaluation each) with W&B logging.
# Requires the ml_env_1 conda environment. Other arguments go to src/run_cnn.py. Run from any folder:
#   .\scripts\run_cnn.ps1 [--model MODEL] [--resolution RES] [--seeds 0 1 2 3 4] [--test]

if ($env:CONDA_DEFAULT_ENV -ne "ml_env_1") {
    $Message = "Activate the ml_env_1 conda environment first (active: '$env:CONDA_DEFAULT_ENV')."
    Write-Host $Message -ForegroundColor Red
    exit 1
}

Push-Location (Split-Path -Parent $PSScriptRoot)
python src/run_cnn.py --wandb @args
$ExitCode = $LASTEXITCODE
if ($ExitCode -ne 0) {
    Write-Host "Final CNN runs failed (exit code $ExitCode)." -ForegroundColor Red
}
Pop-Location
exit $ExitCode
