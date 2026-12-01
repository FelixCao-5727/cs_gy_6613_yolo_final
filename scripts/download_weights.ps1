$ErrorActionPreference = 'Stop'
$weightsDir = Join-Path $PSScriptRoot '../weights'
$release = 'https://github.com/ultralytics/assets/releases/download/v8.3.0'
foreach ($filename in @('yolov8n.pt', 'yolo11n.pt')) {
    $target = Join-Path $weightsDir $filename
    if (Test-Path -LiteralPath $target -PathType Leaf) {
        continue
    }

    $partial = "$target.part"
    Invoke-WebRequest -Uri "$release/$filename" -OutFile $partial
    Move-Item -LiteralPath $partial -Destination $target
}
