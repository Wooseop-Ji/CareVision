#!/bin/bash
# Pi에서 실행: CareVision이 CSI(picamera2)를 쓰는지 확인하고 서버 기동
set -e
cd ~/CareVision || { echo "No ~/CareVision"; exit 1; }

echo "=== IP ==="
hostname -I

echo "=== Camera Module ==="
if command -v rpicam-hello >/dev/null 2>&1; then
  rpicam-hello --list-cameras 2>&1 | head -25
else
  echo "rpicam-hello 없음"
fi

echo "=== device_config ==="
python3 - <<'PY'
import json
from pathlib import Path
p = Path("device_config.json")
cfg = json.loads(p.read_text(encoding="utf-8"))
print("mode=", cfg.get("mode"), "camera=", cfg.get("camera"))
changed = False
if cfg.get("mode") != "device":
    cfg["mode"] = "device"; changed = True
if cfg.get("camera") not in ("picamera2", "auto"):
    cfg["camera"] = "picamera2"; changed = True
elif cfg.get("camera") == "auto":
    cfg["camera"] = "picamera2"; changed = True
if changed:
    p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("updated -> mode=device camera=picamera2")
PY

echo "=== picamera2 import ==="
python3 - <<'PY'
try:
    from picamera2 import Picamera2
    print("picamera2 OK", Picamera2.global_camera_info())
except Exception as e:
    print("picamera2 FAIL:", e)
    raise SystemExit(1)
PY

echo "=== stop old servers ==="
sudo systemctl stop chemieye 2>/dev/null || true
pkill -f "python3 main.py" 2>/dev/null || true
sleep 1

echo "=== start CareVision (device/picamera2) ==="
exec python3 main.py
