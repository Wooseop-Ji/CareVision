#!/usr/bin/env python3
"""
AI Hub 경구약제(소량) → YOLO 데이터셋 변환

사용 예:
  cd ai_training
  python prepare_aihub.py --raw-dir data/raw --series 1 --max-images 500
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from aihub_to_yolo import (
    convert_aihub_ts_tl,
    convert_aihub_zip_pair,
    convert_coco_json,
    find_aihub_zip_pair,
)


def main() -> int:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="AI Hub 경구약제 → YOLO 변환")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=base / "data" / "raw",
        help="AI Hub 압축 해제 경로",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=base / "data" / "yolo",
        help="YOLO 출력 경로",
    )
    parser.add_argument(
        "--series",
        type=int,
        nargs="*",
        default=None,
        help="사용할 TS/TL 번호 (예: --series 1 3 → TS_1 TL_1, TS_3 TL_3)",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="검증 비율 (0~1)",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="최대 이미지 수 (소량 테스트용)",
    )
    parser.add_argument(
        "--multi-class",
        action="store_true",
        help="약품 종류별 다중 클래스 (기본: pill 단일 클래스)",
    )
    parser.add_argument(
        "--coco-json",
        type=Path,
        default=None,
        help="통합 COCO annotations.json 경로 (TS/TL 대신)",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=None,
        help="--coco-json 사용 시 이미지 루트",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_dir = args.raw_dir.resolve()
    out_dir = args.out_dir.resolve()
    single_class = not args.multi_class

    if not raw_dir.is_dir():
        print(f"[오류] raw-dir 없음: {raw_dir}")
        print("  AI Hub 데이터를 data/raw/ 에 압축 해제하세요.")
        return 1

    print(f"raw:  {raw_dir}")
    print(f"out:  {out_dir}")
    print(f"mode: {'single-class (pill)' if single_class else 'multi-class'}")
    if args.series:
        print(f"series: {args.series}")

    try:
        if args.coco_json is not None:
            coco = args.coco_json.resolve()
            img_root = (args.images_dir or raw_dir).resolve()
            if not coco.is_file():
                print(f"[오류] COCO JSON 없음: {coco}")
                return 1
            stats = convert_coco_json(
                raw_dir,
                coco,
                img_root,
                out_dir,
                val_ratio=args.val_ratio,
                single_class=single_class,
                max_images=args.max_images,
                seed=args.seed,
            )
        else:
            series_num = (args.series or [1])[0]
            ts_zip, tl_zip = find_aihub_zip_pair(raw_dir, series=series_num)
            if ts_zip and tl_zip:
                print(f"ZIP 모드: {ts_zip.name} + {tl_zip.name}")
                stats = convert_aihub_zip_pair(
                    raw_dir,
                    out_dir,
                    series=series_num,
                    val_ratio=args.val_ratio,
                    single_class=single_class,
                    max_images=args.max_images,
                    seed=args.seed,
                )
            else:
                stats = convert_aihub_ts_tl(
                    raw_dir,
                    out_dir,
                    val_ratio=args.val_ratio,
                    single_class=single_class,
                    series=args.series,
                    max_images=args.max_images,
                    seed=args.seed,
                )
    except Exception as exc:
        print(f"[오류] {exc}")
        return 1

    print("\n=== 변환 완료 ===")
    print(f"  발견 이미지:     {stats.images_found}")
    print(f"  복사+라벨:       {stats.labels_written}")
    print(f"  JSON 없음/스킵:  {stats.skipped_no_json}")
    print(f"  bbox 없음:       {stats.skipped_no_bbox}")
    print(f"  yaml:            {out_dir / 'pill.yaml'}")
    print("\n다음: python train_yolo.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
