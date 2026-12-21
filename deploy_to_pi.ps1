# CareVision → Raspberry Pi 배포 (낙상 + 복약 + Hailo)
# 사용: .\deploy_to_pi.ps1 -PiHost "pi@10.241.27.69"
#   또는: .\deploy_to_pi.ps1 -PiHost "pi@carevision.local"

param(
    [Parameter(Mandatory = $true)]
    [string]$PiHost,
    [string]$RemoteDir = "~/CareVision",
    [switch]$SkipPillWeights,
    [switch]$SkipHef
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$pyFiles = @(
    "main.py",
    "device_config.py",
    "device_config.json",
    "pi_camera.py",
    "hailo_pose.py",
    "hailo_infer_rt.py",
    "hailo_pose_postprocess.py",
    "fall_detector.py",
    "fall_logic.py",
    "vision_analyzer.py",
    "medication_detector.py",
    "medication_service.py",
    "medication_objects.py",
    "medication_schedule.json",
    "assistant_config.json",
    "requirements-pi.txt",
    "test_medication_pi.py",
    "start_pi_device.sh"
)

$assistantFiles = @(
    "assistant/__init__.py",
    "assistant/config.py",
    "assistant/harness.py",
    "assistant/rag.py",
    "assistant/sllm.py",
    "assistant/tools.py",
    "assistant/agent.py"
)

$knowledgeFiles = @(
    "knowledge/fall.md",
    "knowledge/medication.md",
    "knowledge/operations.md"
)

$staticFiles = @(
    "static/index.html",
    "static/guardian.html",
    "static/medication.html",
    "static/nav.css",
    "static/nav.js",
    "static/manifest.json",
    "static/sw.js"
)

Write-Host "==> Pi: $PiHost  Remote: $RemoteDir"
ssh $PiHost "mkdir -p $RemoteDir/static $RemoteDir/uploads $RemoteDir/models $RemoteDir/assistant $RemoteDir/knowledge $RemoteDir/reports"

$all = $pyFiles + $assistantFiles + $knowledgeFiles + $staticFiles
foreach ($f in $all) {
    $local = Join-Path $Root $f
    if (-not (Test-Path $local)) {
        Write-Warning "skip missing: $f"
        continue
    }
    $remote = "$PiHost`:$RemoteDir/$($f.Replace('\','/'))"
    Write-Host "scp $f"
    scp $local $remote
}

if (-not $SkipHef) {
    $hef = Join-Path $Root "models\yolov8s_pose.hef"
    if (Test-Path $hef) {
        Write-Host "scp models/yolov8s_pose.hef"
        scp $hef "${PiHost}:${RemoteDir}/models/yolov8s_pose.hef"
    } else {
        Write-Warning "skip missing HEF: models/yolov8s_pose.hef"
    }
}

if (-not $SkipPillWeights) {
    $pill = Join-Path $Root "models\pill_yolov8n.pt"
    if (Test-Path $pill) {
        Write-Host "scp models/pill_yolov8n.pt"
        scp $pill "${PiHost}:${RemoteDir}/models/pill_yolov8n.pt"
    } else {
        Write-Warning "skip missing pill weights: models/pill_yolov8n.pt (COCO fallback)"
    }
}

Write-Host ""
Write-Host "Deploy done. On the Pi run:"
Write-Host "  ssh $PiHost"
Write-Host "  cd $RemoteDir"
Write-Host "  sed -i 's/\r`$//' start_pi_device.sh"
Write-Host "  pkill -f 'python3.*main.py' || true"
Write-Host "  bash start_pi_device.sh"
Write-Host "  Browser: http://<PiIP>:8000/           # fall live"
Write-Host "           http://<PiIP>:8000/guardian   # guardian + assistant"
Write-Host "           http://<PiIP>:8000/medication # medication UI"
Write-Host "  Check logs for: Hailo NPU / pill_yolov8n / assistant RAG"
