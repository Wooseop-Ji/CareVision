#!/usr/bin/env python3
"""
공개 알약 데이터(Ultralytics medical-pills) + 기존 AI Hub YOLO 변환분을 합칩니다.

  cd ai_training
  python prepare_open_pills.py
  python train_yolo.py --data data/yolo_combined/pill.yaml --epochs 40 --device cpu --batch 4 --export-best
"""

from __future__ import annotations

import argparse
import random
import shutil
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

MEDICAL_PILLS_URL = (
    "https://github.com/ultralytics/assets/releases/download/v0.0.0/medical-pills.zip"
)


def _copy_pair(img: Path, lbl: Path, dest_img_dir: Path, dest_lbl_dir: Path, stem: str) -> None:
    dest_img_dir.mkdir(parents=True, exist_ok=True)
    dest_lbl_dir.mkdir(parents=True, exist_ok=True)
    ext = img.suffix.lower() or ".jpg"
    shutil.copy2(img, dest_img_dir / f"{stem}{ext}")
    if lbl.is_file():
        shutil.copy2(lbl, dest_lbl_dir / f"{stem}.txt")
    else:
        (dest_lbl_dir / f"{stem}.txt").write_text("", encoding="utf-8")


def _add_from_yolo_tree(
    src_root: Path,
    dest_root: Path,
    prefix: str,
    *,
    train_ratio: float = 0.85,
    seed: int = 42,
) -> tuple[int, int]:
    """images/train|val + labels/train|val 구조를 dest에 복사/병합."""
    rng = random.Random(seed)
    n_train = n_val = 0

    # Prefer existing split if present
    for split in ("train", "val"):
        img_dir = src_root / "images" / split
        lbl_dir = src_root / "labels" / split
        if not img_dir.is_dir():
            continue
        for img in sorted(img_dir.glob("*")):
            if img.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue
            lbl = lbl_dir / f"{img.stem}.txt"
            stem = f"{prefix}_{split}_{img.stem}"
            _copy_pair(
                img,
                lbl,
                dest_root / "images" / split,
                dest_root / "labels" / split,
                stem,
            )
            if split == "train":
                n_train += 1
            else:
                n_val += 1

    if n_train or n_val:
        return n_train, n_val

    # Flat images/ + labels/
    imgs = []
    for img_dir in (src_root / "images", src_root):
        if not img_dir.is_dir():
            continue
        for img in sorted(img_dir.rglob("*")):
            if img.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                imgs.append(img)
        if imgs:
            break
    rng.shuffle(imgs)
    cut = int(len(imgs) * train_ratio)
    for i, img in enumerate(imgs):
        split = "train" if i < cut else "val"
        lbl = img.with_suffix(".txt")
        # try sibling labels/
        cand = src_root / "labels" / f"{img.stem}.txt"
        if cand.is_file():
            lbl = cand
        stem = f"{prefix}_{i:04d}_{img.stem}"
        _copy_pair(
            img,
            lbl,
            dest_root / "images" / split,
            dest_root / "labels" / split,
            stem,
        )
        if split == "train":
            n_train += 1
        else:
            n_val += 1
    return n_train, n_val


def write_yaml(dest_root: Path) -> Path:
    yaml_path = dest_root / "pill.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {dest_root.resolve().as_posix()}",
                "train: images/train",
                "val: images/val",
                "nc: 1",
                "names:",
                "  0: pill",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return yaml_path


def main() -> int:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="공개 알약 + AI Hub YOLO 병합")
    parser.add_argument(
        "--aihub-yolo",
        type=Path,
        default=base / "data" / "yolo",
        help="기존 prepare_aihub 결과 루트",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=base / "data" / "yolo_combined",
        help="병합 출력 루트",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="medical-pills zip 다운로드 생략",
    )
    args = parser.parse_args()

    raw_dir = base / "data" / "open" / "medical-pills"
    zip_path = base / "data" / "open" / "medical-pills.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    if not args.skip_download:
        if not (raw_dir / "images").is_dir() and not (raw_dir / "train").is_dir():
            print(f"다운로드: {MEDICAL_PILLS_URL}")
            urlretrieve(MEDICAL_PILLS_URL, zip_path)
            if raw_dir.exists():
                shutil.rmtree(raw_dir)
            raw_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(raw_dir)
            print(f"압축 해제: {raw_dir}")
        else:
            print(f"이미 있음: {raw_dir}")

    # zip may extract to medical-pills/medical-pills/...
    mp_root = raw_dir
    for cand in raw_dir.rglob("images"):
        if (cand / "train").is_dir() or any(cand.glob("*.jpg")):
            mp_root = cand.parent
            break

    out = args.out
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    total_tr = total_va = 0
    if mp_root.exists():
        tr, va = _add_from_yolo_tree(mp_root, out, prefix="mp")
        print(f"medical-pills: train={tr} val={va} (from {mp_root})")
        total_tr += tr
        total_va += va

    if args.aihub_yolo.is_dir() and (args.aihub_yolo / "images").is_dir():
        tr, va = _add_from_yolo_tree(args.aihub_yolo, out, prefix="aihub")
        print(f"AI Hub yolo:   train={tr} val={va} (from {args.aihub_yolo})")
        total_tr += tr
        total_va += va
    else:
        print(f"[경고] AI Hub YOLO 없음: {args.aihub_yolo}")

    yaml_path = write_yaml(out)
    print(f"\n합계 train={total_tr} val={total_va}")
    print(f"yaml: {yaml_path}")
    if total_tr < 10:
        print("[오류] 학습 이미지가 너무 적습니다.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
