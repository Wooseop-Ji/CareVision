"""
CareVision 오디오 분석 모듈

비명·충격음 등 음향 기반 위험 판정 함수를 제공합니다.
"""

from scream_detector import analyze_audio_for_scream

__all__ = ["analyze_audio_for_scream"]
