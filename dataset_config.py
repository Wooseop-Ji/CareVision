"""
바탕화면 '낙상' 폴더 경로 설정

데스크톱에 있는 fall_service 코드와 AI Hub 낙상 영상·라벨을
CareVision에서 찾아 쓸 수 있도록 경로를 자동 탐색합니다.
"""

from __future__ import annotations

import os
from pathlib import Path


def _find_nakssang_root() -> Path | None:
    """Desktop 아래 'fall_service'가 있는 '낙상' 폴더를 찾습니다."""
    desktop = Path.home() / "Desktop"
    if not desktop.is_dir():
        return None
    for child in desktop.iterdir():
        if child.is_dir() and (child / "fall_service").is_dir():
            return child
    return None


NAKSSANG_ROOT = _find_nakssang_root()

# fall_service 프로젝트 (낙상 판정 코드·채점 도구)
FALL_SERVICE_DIR = (NAKSSANG_ROOT / "fall_service") if NAKSSANG_ROOT else None

# AI Hub 시니어 이상행동 — 낙상(Falldown) 데이터셋
FALLDOWN_DATA_ROOT: Path | None = None
if NAKSSANG_ROOT:
    for candidate in NAKSSANG_ROOT.rglob("Abnormal_Behavior_Falldown"):
        if candidate.is_dir():
            FALLDOWN_DATA_ROOT = candidate
            break

# 환경 변수로 경로를 직접 지정할 수도 있음
_env_root = os.environ.get("CAREVISION_NAKSSANG_ROOT")
if _env_root:
    NAKSSANG_ROOT = Path(_env_root)
    FALL_SERVICE_DIR = NAKSSANG_ROOT / "fall_service"
    for candidate in NAKSSANG_ROOT.rglob("Abnormal_Behavior_Falldown"):
        if candidate.is_dir():
            FALLDOWN_DATA_ROOT = candidate
            break


def get_label_video_pairs() -> list[tuple[Path, Path]]:
    """
    AI Hub 라벨(JSON)과 대응 MP4 영상 쌍 목록을 반환합니다.

    [학습] 폴더: JSON 라벨
    [검증] 폴더: MP4 원천 영상 (파일명으로 1:1 매칭)
    """
    if FALLDOWN_DATA_ROOT is None:
        return []

    labels = sorted(FALLDOWN_DATA_ROOT.rglob("*.json"))
    mp4_index: dict[str, Path] = {}
    for mp4 in FALLDOWN_DATA_ROOT.rglob("*.mp4"):
        mp4_index[mp4.name] = mp4

    pairs: list[tuple[Path, Path]] = []
    import json

    for label_path in labels:
        try:
            data = json.loads(label_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue

        resource = None
        ann = data.get("annotations")
        if isinstance(ann, dict):
            resource = ann.get("resource")
        if not resource:
            resource = data.get("resource")
        if not resource:
            continue

        video_path = mp4_index.get(resource)
        if video_path is None:
            stem = Path(resource).stem
            for name, path in mp4_index.items():
                if Path(name).stem == stem:
                    video_path = path
                    break
        if video_path is not None:
            pairs.append((label_path, video_path))

    return pairs


def paths_status() -> dict[str, str | int | None]:
    """경로 탐색 결과 요약."""
    pairs = get_label_video_pairs()
    return {
        "nakssang_root": str(NAKSSANG_ROOT) if NAKSSANG_ROOT else None,
        "fall_service_dir": str(FALL_SERVICE_DIR) if FALL_SERVICE_DIR else None,
        "falldown_data_root": str(FALLDOWN_DATA_ROOT) if FALLDOWN_DATA_ROOT else None,
        "label_video_pairs": len(pairs),
    }
