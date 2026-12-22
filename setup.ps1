param([string]$DesktopPython, [string]$WorkerPython)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PIP_CACHE_DIR = Join-Path $PSScriptRoot '.cache/pip'
$env:HF_HOME = Join-Path $PSScriptRoot '.cache/huggingface'

function Install-WorkspaceEnvironment {
    param([string]$EnvironmentName, [string[]]$Packages, [string]$BasePython = 'python')
    $environmentPath = Join-Path $PSScriptRoot $EnvironmentName
    $interpreter = Join-Path $environmentPath 'Scripts/python.exe'
    $checkVersion = "import struct, sys; sys.exit(0 if sys.version_info[:2] == (3, 12) and struct.calcsize('P') == 8 else 1)"
    if (-not (Test-Path -LiteralPath $interpreter)) {
        & $BasePython -c $checkVersion
        if ($LASTEXITCODE) { throw "$EnvironmentName needs 64-bit Python 3.12." }
        & $BasePython -m venv $environmentPath
        if ($LASTEXITCODE) { throw "Failed to create $EnvironmentName." }
    }
    & $interpreter -c $checkVersion
    if ($LASTEXITCODE) { throw "Recreate $EnvironmentName with 64-bit Python 3.12 before rerunning setup." }
    & $interpreter -m pip install @Packages
    if ($LASTEXITCODE) { throw "Failed to install dependencies into $EnvironmentName." }
}

if (-not $DesktopPython -or -not $WorkerPython) {
    $defaultPython = 'python'
    if (Get-Command py -ErrorAction SilentlyContinue) {
        try {
            $registeredPython = & py -3.12 -c "import sys; print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $registeredPython) { $defaultPython = $registeredPython }
        } catch {
            # Fall back to Python on PATH if the launcher has no registered 3.12.
        }
    }
    if (-not $DesktopPython) { $DesktopPython = $defaultPython }
    if (-not $WorkerPython) { $WorkerPython = $defaultPython }
}

Install-WorkspaceEnvironment '.venv-desktop' @('PySide6-Addons==6.12.1', 'PySide6-Essentials==6.12.1', 'pypinyin==0.55.0') $DesktopPython
Install-WorkspaceEnvironment '.venv-asr' @('qwen-asr==0.0.6', 'torch>=2.12.1,<3', 'soundfile==0.14.0') $WorkerPython
Install-WorkspaceEnvironment '.venv-clean' @('transformers==5.27.1', 'torch>=2.12.1,<3') $WorkerPython
Install-WorkspaceEnvironment '.venv-download' @('huggingface-hub') $WorkerPython

& '.\.venv-download\Scripts\python.exe' -u download_models.py
if ($LASTEXITCODE) { throw 'Hugging Face model download failed.' }

& (Join-Path $PSScriptRoot 'create-shortcut.ps1')
