# 环境自检脚本（PowerShell）
Write-Host "Python:"; python --version
Write-Host "pip:"; python -m pip --version
Write-Host "NVIDIA GPU:"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
Write-Host "--- naura doctor ---"
python -m naura_topopt doctor
Write-Host "--- pytest ---"
python -m pytest tests -q
