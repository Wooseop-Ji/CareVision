#!/usr/bin/env python3
"""학습된 알약 모델로 이미지/웹캠 추론 테스트."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="알약 YOLO 추론 테스트")
    parser.add_argument(
        "--weights",
        type=Path,
        default=base / "runs" / "pill_train" / "weights" / "best.pt",
        help="학습된 .pt (없으면 runs/ 아래 최신 best 탐색)",
    )
    parser.add_argument("--source", type=str, default="0", help="이미지 경로 또는 0=웹캠")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--save", action="store_true", help="결과 이미지 저장")
    args = parser.parse_args()

    weights = args.weights
    if not weights.is_file():
        candidates = sorted(base.glob("runs/**/weights/best.pt"))
        if candidates:
            weights = candidates[-1]
        else:
            print(f"[오류] weights 없음: {args.weights}")
            return 1

    try:
        from ultralytics import YOLO
    except ImportError:
        print("[오류] pip install -r requirements-train.txt")
        return 1

    print(f"weights: {weights}")
    print(f"source:  {args.source}")
    model = YOLO(str(weights))
    model.predict(
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        save=args.save,
        show=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
