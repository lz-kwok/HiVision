$env:YOLO_CONFIG_DIR = "J:\Cache\ultralytics"
$env:TORCH_HOME = "J:\Cache\torch"
$env:HF_HOME = "J:\Cache\huggingface"
$env:TEMP = "J:\Cache\tmp"
$env:TMP = "J:\Cache\tmp"

Write-Host "Starting YOLO26n Local Annotation & Fine-Tuning Server on http://127.0.0.1:8765 ..." -ForegroundColor Cyan
& "J:\Cache\venvs\mediapipe_env\Scripts\python.exe" "$PSScriptRoot\server.py"
