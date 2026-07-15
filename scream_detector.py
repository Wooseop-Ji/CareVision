"""
CareVision 비명·충격음 감지 모듈

웹소켓 등으로 수신한 짧은 오디오 청크의 RMS(음량) 에너지를 분석하여
비명이나 충격음 발생 여부를 판정합니다.
"""

from __future__ import annotations

import numpy as np
import librosa

# RMS 최대값이 이 임계값을 초과하면 비명·충격음으로 판정
RMS_THRESHOLD = 0.1

# librosa.feature.rms 기본 frame_length(2048)보다 짧은 버퍼는 분석하지 않음
MIN_AUDIO_SAMPLES = 256


def analyze_audio_for_scream(
    audio_chunk: np.ndarray,
    sr: int = 16000,
) -> tuple[bool, float]:
    """
    짧은 오디오 청크에서 비명·충격음 여부를 RMS 에너지로 판정합니다.

    Args:
        audio_chunk: 1차원 오디오 샘플 배열 (float, 권장 범위 -1.0 ~ 1.0).
        sr: 샘플링 레이트(Hz). 기본값 16000.

    Returns:
        (scream_detected, max_rms):
            scream_detected (bool): 위험 음향 감지 시 True.
            max_rms (float): 계산된 RMS 시계열 중 최대값. 분석 실패 시 0.0.
    """
    try:
        # 빈 배열·너무 짧은 버퍼는 librosa RMS 연산 전에 걸러냄
        if audio_chunk is None:
            return False, 0.0

        samples = np.asarray(audio_chunk, dtype=np.float32).flatten()
        if samples.size < MIN_AUDIO_SAMPLES:
            return False, 0.0

        # 짧은 청크에서도 동작하도록 frame_length를 버퍼 길이 이하로 제한
        # (librosa 기본값 2048은 16kHz 기준 약 128ms — 웹소켓 청크보다 길 수 있음)
        frame_length = min(2048, len(samples))
        hop_length = max(1, frame_length // 4)

        # librosa.feature.rms: 프레임별 Root Mean Square 에너지 반환
        # shape (1, n_frames) → [0]으로 1차원 시계열 추출
        rms_values = librosa.feature.rms(
            y=samples,
            frame_length=frame_length,
            hop_length=hop_length,
            center=False,
        )[0]

        if rms_values.size == 0:
            return False, 0.0

        max_rms = float(np.max(rms_values))
        scream_detected = max_rms > RMS_THRESHOLD

        return scream_detected, max_rms

    except (ValueError, TypeError, librosa.util.exceptions.ParameterError):
        # 잘못된 입력 형식, 파라미터 오류 등
        return False, 0.0
    except Exception:
        # 예상치 못한 librosa/NumPy 런타임 오류 (버퍼 부족 등)
        return False, 0.0
