# Run the feature group and top-k selection experiment (RQ3) for both classical models.
# Requires the ml_env_1 conda environment. Run from any folder: .\scripts\feature_selection.ps1

if ($env:CONDA_DEFAULT_ENV -ne "ml_env_1") {
    $Message = "Activate the ml_env_1 conda environment first (active: '$env:CONDA_DEFAULT_ENV')."
    Write-Host $Message -ForegroundColor Red
    exit 1
}

Push-Location (Split-Path -Parent $PSScriptRoot)
python src/feature_selection.py
$ExitCode = $LASTEXITCODE
if ($ExitCode -ne 0) {
    Write-Host "Feature selection failed (exit code $ExitCode)." -ForegroundColor Red
}
Pop-Location
exit $ExitCode
