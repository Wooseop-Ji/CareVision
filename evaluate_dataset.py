"""
CareVision 낙상 데이터셋 채점 스크립트

바탕화면 '낙상' 폴더의 AI Hub 낙상 영상·라벨을 사용해
fall_logic.FallJudge 기반 CareVision 로직의 정탐/미탐/오탐을 측정합니다.

사용법:
  python evaluate_dataset.py
  python evaluate_dataset.py --max-videos 5
  python evaluate_dataset.py --video "경로\\영상.mp4" --label "경로\\라벨.json"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

from dataset_config import FALLDOWN_DATA_ROOT, get_label_video_pairs, paths_status
from fall_detector import analyze_frame_with_keypoints, reset_detection_state


def load_aihub_label(label_path: Path) -> dict:
    """AI Hub JSON 라벨에서 낙상 구간(프레임)을 추출합니다."""
    data = json.loads(label_path.read_text(encoding="utf-8"))
    ann = data.get("annotations", {})
    fps = float(ann.get("fps") or 30.0)
    objects = ann.get("object") or []

    starts, ends = [], []
    for obj in objects:
        if "startFrame" in obj and "endFrame" in obj:
            starts.append(float(obj["startFrame"]))
            ends.append(float(obj["endFrame"]))

    if not starts:
        raise ValueError(f"낙상 구간 없음: {label_path}")

    return {
        "fps": fps,
        "gt_start": min(starts),
        "gt_end": max(ends),
        "resource": ann.get("resource", label_path.stem),
    }


def verdict(
    det_frame: int | None,
    gt_start: float,
    gt_end: float,
    fps: float,
    pre_sec: float = 0.5,
    post_sec: float = 8.0,
) -> dict:
    """첫 낙상 감지 프레임과 정답 구간을 비교합니다."""
    if det_frame is None:
        return {"result": "미탐", "detail": "낙상 미검출", "latency_s": None}

    pre = gt_start - pre_sec * fps
    post = gt_end + post_sec * fps

    if det_frame < pre:
        early = (gt_start - det_frame) / fps
        return {"result": "오탐", "detail": f"낙상 {early:.1f}s 전에 울림", "latency_s": None}
    if det_frame > post:
        return {"result": "미탐", "detail": "구간 이후 검출(늦음)", "latency_s": None}

    return {
        "result": "정탐",
        "detail": "구간 내 검출",
        "latency_s": (det_frame - gt_start) / fps,
    }


def run_on_video(
    video_path: Path,
    target_fps: float = 5.0,
    resize: int = 1280,
) -> int | None:
    """영상에 FallJudge를 적용하고 첫 fall_detected 프레임 번호를 반환합니다."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"영상 열기 실패: {video_path}")

    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(vfps / target_fps))

    reset_detection_state()

    frame_idx = -1
    det_frame: int | None = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        if frame_idx % step != 0:
            continue

        if resize and max(frame.shape[:2]) > resize:
            h, w = frame.shape[:2]
            scale = resize / max(h, w)
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

        fall_detected, _ = analyze_frame_with_keypoints(frame)
        if fall_detected and det_frame is None:
            det_frame = frame_idx
            break

    cap.release()
    return det_frame


def evaluate_pair(
    label_path: Path,
    video_path: Path,
    args: argparse.Namespace,
) -> dict:
    """라벨·영상 한 쌍을 채점합니다."""
    label = load_aihub_label(label_path)
    det_frame = run_on_video(
        video_path,
        target_fps=args.fps,
        resize=args.resize,
    )
    v = verdict(
        det_frame,
        label["gt_start"],
        label["gt_end"],
        label["fps"],
        args.pre,
        args.post,
    )
    return {
        "video": video_path.name,
        "label": label_path.name,
        "result": v["result"],
        "detail": v["detail"],
        "latency_s": v["latency_s"],
        "gt_start_f": int(label["gt_start"]),
        "gt_end_f": int(label["gt_end"]),
        "det_f": det_frame,
    }


def summarize(rows: list[dict]) -> dict:
    """정탐/미탐/오탐 집계."""
    tp = sum(r["result"] == "정탐" for r in rows)
    fn = sum(r["result"] == "미탐" for r in rows)
    fp = sum(r["result"] == "오탐" for r in rows)
    lats = [r["latency_s"] for r in rows if r.get("latency_s") is not None]
    n = len(rows)
    return {
        "n": n,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "recall_pct": round(100.0 * tp / n, 1) if n else 0.0,
        "avg_latency_s": round(sum(lats) / len(lats), 2) if lats else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CareVision 낙상 데이터셋 채점")
    parser.add_argument("--video", type=Path, help="단일 영상 경로")
    parser.add_argument("--label", type=Path, help="단일 라벨 JSON 경로")
    parser.add_argument("--max-videos", type=int, default=0, help="최대 채점 개수 (0=전체)")
    parser.add_argument("--fps", type=float, default=5.0, help="분석 FPS (웹 전송 200ms≈5)")
    parser.add_argument("--resize", type=int, default=1280, help="긴 변 리사이즈 (0=원본)")
    parser.add_argument("--pre", type=float, default=0.5, help="낙상 전 오탐 허용(초)")
    parser.add_argument("--post", type=float, default=8.0, help="낙상 후 미탐 허용(초)")
    parser.add_argument("--out", type=Path, help="결과 CSV 저장 경로")
    args = parser.parse_args()

    status = paths_status()
    print("[경로]", json.dumps(status, ensure_ascii=False, indent=2))

    if args.video and args.label:
        pairs = [(args.label, args.video)]
    else:
        if FALLDOWN_DATA_ROOT is None:
            print("바탕화면 '낙상' 폴더를 찾지 못했습니다.")
            print("환경변수 CAREVISION_NAKSSANG_ROOT 로 경로를 지정할 수 있습니다.")
            sys.exit(1)
        pairs = get_label_video_pairs()
        if args.max_videos > 0:
            pairs = pairs[: args.max_videos]

    if not pairs:
        print("채점할 라벨·영상 쌍이 없습니다.")
        sys.exit(1)

    print(f"\n채점 시작: {len(pairs)}개 영상 (fall_logic.FallJudge)\n")

    rows: list[dict] = []
    for i, (label_path, video_path) in enumerate(pairs, 1):
        print(f"[{i}/{len(pairs)}] {video_path.name} ... ", end="", flush=True)
        try:
            row = evaluate_pair(label_path, video_path, args)
            rows.append(row)
            print(f"{row['result']} — {row['detail']}")
        except Exception as exc:
            print(f"오류: {exc}")

    summary = summarize(rows)
    print("\n=== 집계 ===")
    print(f"  영상 수: {summary['n']}")
    print(f"  정탐(TP): {summary['tp']}")
    print(f"  미탐(FN): {summary['fn']}")
    print(f"  오탐(FP): {summary['fp']}")
    print(f"  재현율: {summary['recall_pct']}%")
    if summary["avg_latency_s"] is not None:
        print(f"  평균 감지 지연: {summary['avg_latency_s']}s")

    if args.out and rows:
        import csv

        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"\n결과 저장: {args.out}")


if __name__ == "__main__":
    main()
