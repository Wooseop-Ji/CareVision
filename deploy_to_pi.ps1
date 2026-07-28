# CareVision → Raspberry Pi 배포 (복약 기능 포함)
# 사용: .\deploy_to_pi.ps1 -PiHost "pi@192.168.x.x"
#   또는: .\deploy_to_pi.ps1 -PiHost "pi@carevision.local"

param(
    [Parameter(Mandatory = $true)]
    [string]$PiHost,
    [string]$RemoteDir = "~/CareVision"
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
    "fall_detector.py",
    "fall_logic.py",
    "vision_analyzer.py",
    "medication_detector.py",
    "medication_service.py",
    "medication_objects.py",
    "medication_schedule.json",
    "requirements-pi.txt",
    "test_medication_pi.py"
)

$staticFiles = @(
    "static/index.html",
    "static/guardian.html",
    "static/medication.html",
    "static/manifest.json",
    "static/sw.js"
)

Write-Host "==> Pi: $PiHost  Remote: $RemoteDir"
ssh $PiHost "mkdir -p $RemoteDir/static $RemoteDir/uploads"

$all = $pyFiles + $staticFiles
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

Write-Host ""
Write-Host "배포 완료. Pi에서:"
Write-Host "  ssh $PiHost"
Write-Host "  cd $RemoteDir"
Write-Host "  python3 test_medication_pi.py          # 복약 모듈 스모크"
Write-Host "  python3 main.py                        # 서버 실행"
Write-Host "  브라우저: http://<PiIP>:8000/medication"
Write-Host "  관제에서 '지금 복약 창(데모)' 켠 뒤 카메라로 시험"
