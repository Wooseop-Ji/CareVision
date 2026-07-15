"""
CareVision 영상 분석 모듈

YOLOv8-Pose + fall_logic(FallJudge) 기반 낙상 감지.
바탕화면 fall_service와 동일한 판정 코어를 사용합니다.
"""

from __future__ import annotations

import numpy as np

from fall_detector import analyze_frame_with_keypoints as _analyze_frame_with_keypoints
from fall_detector import analyze_video_file, get_live_status, reset_detection_state


def analyze_frame(frame_array: np.ndarray) -> tuple[bool, list[list[float]]]:
    """
    실시간 프레임 낙상 분석 (노트북 웹캠용 민감 설정 포함).
    """
    return _analyze_frame_with_keypoints(frame_array)


__all__ = [
    "analyze_frame",
    "reset_detection_state",
    "analyze_video_file",
    "get_live_status",
]