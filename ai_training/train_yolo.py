#!/usr/bin/env python3
"""
YOLOv8 알약 검출 학습 (Ultralytics)

사용 예:
  cd ai_training
  pip install -r requirements-train.txt
  python prepare_aihub.py --series 1 --max-images 500
  python train_yolo.py --epochs 50 --model yolov8n.pt
"""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path


def main() -> int:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="CareVision 알약 YOLO 학습")
    parser.add_argument(
        "--data",
        type=Path,
        default=base / "data" / "yolo" / "pill.yaml",
        help="YOLO data yaml",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="베이스 가중치 (yolov8n.pt / yolov8s.pt)",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="", help="cuda:0 또는 cpu (빈값=자동)")
    parser.add_argument(
        "--project",
        type=Path,
        default=base / "runs",
        help="학습 결과 저장 루트",
    )
    parser.add_argument("--name", type=str, default="", help="실험 이름 (빈값=자동)")
    parser.add_argument(
        "--export-best",
        action="store_true",
        help="best.pt 를 ../models/pill_yolov8n.pt 로 복사",
    )
    args = parser.parse_args()

    data_yaml = args.data.resolve()
    if not data_yaml.is_file():
        print(f"[오류] data yaml 없음: {data_yaml}")
        print("  먼저: python prepare_aihub.py")
        return 1

    try:
        from ultralytics import YOLO
    except ImportError:
        print("[오류] ultralytics 미설치 — pip install -r requirements-train.txt")
        return 1

    run_name = args.name or f"pill_{datetime.now().strftime('%Y%m%d_%H%M')}"
    print(f"data:   {data_yaml}")
    print(f"model:  {args.model}")
    print(f"epochs: {args.epochs}, imgsz: {args.imgsz}, batch: {args.batch}")

    model = YOLO(args.model)
    train_kwargs = dict(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(args.project.resolve()),
        name=run_name,
        exist_ok=True,
        patience=15,
        save=True,
        plots=True,
    )
    if args.device:
        train_kwargs["device"] = args.device

    results = model.train(**train_kwargs)
    best = Path(results.save_dir) / "weights" / "best.pt"
    print(f"\n=== 학습 완료 ===")
    print(f"  save_dir: {results.save_dir}")
    print(f"  best.pt:  {best}")

    if args.export_best and best.is_file():
        dest = base.parent / "models" / "pill_yolov8n.pt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, dest)
        print(f"  exported: {dest}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
