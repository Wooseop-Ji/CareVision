"""
AI HAT+ (Hailo-8) YOLOv8-Pose 추론 자리.

HEF 파일(yolov8n_pose.hef)과 HailoRT가 준비되면 여기만 채우면 됩니다.
지금은 사용 가능 여부만 보고, 없으면 None → Ultralytics CPU 경로로 폴백합니다.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np

logger = logging.getLogger("carevision.hailo")

_hef_ready: Optional[bool] = None


def hailo_available(hef_path: Path) -> bool:
    global _hef_ready
    if _hef_ready is not None:
        return _hef_ready
    if not hef_path.is_file():
        _hef_ready = False
        return False
    try:
        import hailo_platform  # noqa: F401

        _hef_ready = True
    except Exception:
        _hef_ready = False
    return _hef_ready


def hef_infer_people(frame_bgr: np.ndarray, hef_path: Path) -> Optional[list[dict[str, Any]]]:
    """
    Hailo 추론 → CareVision _extract_all_people 호환 dict 리스트.

    각 dict: track_id, xy (17,2), conf (17,), area

    HEF 미준비 / 런타임 미설치 시 None (CPU YOLO 사용).
    """
    if not hailo_available(hef_path):
        return None

    # TODO: HailoRT로 YOLOv8-Pose HEF 실행 후 COCO-17 키포인트 반환
    # fall_service engine.py 의 hef_infer() 주석과 동일 계약
    logger.warning(
        "Hailo HEF는 있으나 추론 바인딩이 아직 비어 있습니다 → CPU YOLO로 폴백 (%s)",
        hef_path.name,
    )
    return None
