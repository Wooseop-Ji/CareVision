"""
ASTRON 기기(Pi 5 + AI HAT+ + Camera Module 3)용 런타임 설정.

부품 목록 기준:
  - Raspberry Pi 5 8GB + Active Cooler + 27W
  - AI HAT+ (Hailo-8, 26TOPS) — HEF 준비 시 NPU, 없으면 CPU 경량 모드
  - Pi Camera Module 3 (picamera2)
  - INMP441 / MAX98357A / HC-SR501 — 추후 연동 예약
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
CFG_PATH = BASE_DIR / "device_config.json"

# CPU만 쓸 때 Pi가 버티는 기본값 (Hailo 미연동 시)
DEFAULTS: dict[str, Any] = {
    "mode": "device",  # auto | device | browser — Pi는 device 고정
    "camera": "picamera2",  # auto | picamera2 | webcam
    "camera_width": 1280,
    "camera_height": 720,
    "fps": 12.0,
    "imgsz": 480,
    "box_conf": 0.16,
    "jpeg_quality": 65,
    "preview_width": 640,
    "use_track": False,  # ByteTrack+lap 부담·누락 회피 → IdAssigner
    "hailo_hef": "yolov8s_pose.hef",  # models/ 또는 프로젝트 루트
    "prefer_hailo": True,
    "privacy": False,
    "location": "거실",
    "hardware": {
        "board": "Raspberry Pi 5 8GB",
        "ai_hat": "AI HAT+ Hailo-8 26TOPS",
        "camera": "Camera Module 3",
        "mic": "INMP441",
        "pir": "HC-SR501",
        "speaker": "MAX98357A",
    },
}


def load_device_config() -> dict[str, Any]:
    cfg = dict(DEFAULTS)
    if CFG_PATH.is_file():
        try:
            with open(CFG_PATH, encoding="utf-8") as f:
                cfg.update(json.load(f))
        except Exception:
            pass
    # 환경 변수로 덮어쓰기 (배포 편의)
    if os.environ.get("CAREVISION_FPS"):
        cfg["fps"] = float(os.environ["CAREVISION_FPS"])
    if os.environ.get("CAREVISION_IMGSZ"):
        cfg["imgsz"] = int(os.environ["CAREVISION_IMGSZ"])
    if os.environ.get("CAREVISION_CAMERA"):
        cfg["camera"] = os.environ["CAREVISION_CAMERA"]
    return cfg


def save_device_config(cfg: dict[str, Any]) -> None:
    with open(CFG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


def hailo_hef_path(cfg: dict[str, Any] | None = None) -> Path:
    """HEF 경로: 설정 파일명 → models/ → 루트 순으로 탐색."""
    cfg = cfg or load_device_config()
    name = str(cfg.get("hailo_hef") or "yolov8s_pose.hef")
    candidates = [
        Path(name) if Path(name).is_absolute() else BASE_DIR / name,
        BASE_DIR / "models" / Path(name).name,
        BASE_DIR / Path(name).name,
    ]
    for p in candidates:
        if p.is_file():
            return p
    return candidates[1]
