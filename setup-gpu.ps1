$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

$probe = @'
from inference import use_base_cuda_torch

use_base_cuda_torch()
import torch

if not torch.cuda.is_available():
    raise SystemExit(1)
matrix = torch.ones((64, 64), device='cuda', dtype=torch.float16)
assert (matrix @ matrix)[0, 0].item() == 64
print(torch.cuda.get_device_name(0), torch.__version__)
'@

foreach ($task in @('asr', 'clean')) {
    $interpreter = Join-Path $PSScriptRoot ".venv-$task/Scripts/python.exe"
    if (-not (Test-Path -LiteralPath $interpreter)) {
        throw 'Run setup.ps1 to create the worker environments first.'
    }
    & $interpreter -c $probe
    if ($LASTEXITCODE) {
        throw "CUDA is unavailable for $task. Install CUDA PyTorch in this worker or in the Python environment that created it."
    }
}
