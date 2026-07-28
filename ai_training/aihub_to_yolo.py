"""
AI Hub 경구약제 JSON → YOLO detection 포맷 변환.

지원:
  - TS_* (이미지) + TL_* (JSON) 쌍
  - COCO 형식 통합 annotations.json
  - 단일 클래스(pill) 또는 다중 클래스
"""

from __future__ import annotations

import json
import random
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


@dataclass
class ConvertStats:
    images_found: int = 0
    images_copied: int = 0
    labels_written: int = 0
    skipped_no_json: int = 0
    skipped_no_bbox: int = 0
    skipped_bad_bbox: int = 0
    class_names: dict[int, str] = field(default_factory=dict)


def _as_list(obj: Any) -> list[Any]:
    if obj is None:
        return []
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        return [obj]
    return []


def bbox_xywh_to_yolo(
    x: float, y: float, w: float, h: float, img_w: float, img_h: float
) -> Optional[tuple[float, float, float, float]]:
    if img_w <= 0 or img_h <= 0 or w <= 0 or h <= 0:
        return None
    x2, y2 = x + w, y + h
    x = max(0.0, min(x, img_w))
    y = max(0.0, min(y, img_h))
    x2 = max(0.0, min(x2, img_w))
    y2 = max(0.0, min(y2, img_h))
    w = x2 - x
    h = y2 - y
    if w <= 1.0 or h <= 1.0:
        return None
    xc = (x + x2) / 2.0 / img_w
    yc = (y + y2) / 2.0 / img_h
    nw = w / img_w
    nh = h / img_h
    if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < nw <= 1 and 0 < nh <= 1):
        return None
    return xc, yc, nw, nh


def parse_label_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"JSON root must be object: {path}")
    return data


def extract_categories(data: dict[str, Any]) -> dict[int, str]:
    out: dict[int, str] = {}
    for cat in _as_list(data.get("categories")):
        if not isinstance(cat, dict):
            continue
        cid = cat.get("id")
        name = cat.get("name") or cat.get("label") or f"class_{cid}"
        if cid is not None:
            out[int(cid)] = str(name)
    return out


def iter_annotations_from_json(
    data: dict[str, Any],
) -> Iterator[tuple[str, int, int, list[tuple[int, tuple[float, float, float, float]]]]]:
    """
    JSON 하나에서 (file_name, width, height, [(class_id, yolo_xywh), ...]) yield.
    """
    images = _as_list(data.get("images"))
    anns = _as_list(data.get("annotations"))

    if not images and "file_name" in data:
        images = [data.get("images") or data]

    id_to_image: dict[int, dict[str, Any]] = {}
    name_to_image: dict[str, dict[str, Any]] = {}
    for img in images:
        if not isinstance(img, dict):
            continue
        iid = img.get("id")
        fname = img.get("file_name") or img.get("filename")
        if iid is not None:
            id_to_image[int(iid)] = img
        if fname:
            name_to_image[str(fname)] = img

    grouped: dict[str, list[tuple[int, tuple[float, float, float, float]]]] = {}

    for ann in anns:
        if not isinstance(ann, dict):
            continue
        if ann.get("ignore") in (1, "1", True):
            continue
        if ann.get("iscrowd") in (1, "1", True):
            continue
        bbox = ann.get("bbox")
        if not bbox or len(bbox) < 4:
            continue
        try:
            x, y, w, h = [float(v) for v in bbox[:4]]
        except (TypeError, ValueError):
            continue

        img_meta = None
        iid = ann.get("image_id")
        if iid is not None and int(iid) in id_to_image:
            img_meta = id_to_image[int(iid)]
        if img_meta is None and len(images) == 1:
            img_meta = images[0]

        if img_meta is None:
            continue

        fname = str(img_meta.get("file_name") or img_meta.get("filename") or "")
        if not fname:
            continue
        try:
            iw = float(img_meta.get("width") or 0)
            ih = float(img_meta.get("height") or 0)
        except (TypeError, ValueError):
            iw, ih = 0.0, 0.0

        yolo = bbox_xywh_to_yolo(x, y, w, h, iw, ih)
        if yolo is None:
            continue

        cid = int(ann.get("category_id", 0))
        grouped.setdefault(fname, []).append((cid, yolo))

    for fname, boxes in grouped.items():
        img_meta = name_to_image.get(fname) or {}
        iw = int(float(img_meta.get("width") or 0))
        ih = int(float(img_meta.get("height") or 0))
        yield fname, iw, ih, boxes


def discover_ts_tl_pairs(raw_dir: Path, series: Optional[list[int]] = None) -> list[tuple[Path, Path]]:
    """TS_* / TL_* 폴더 쌍 탐색."""
    pairs: list[tuple[Path, Path]] = []
    ts_dirs = sorted(raw_dir.rglob("TS_*"))
    for ts in ts_dirs:
        if not ts.is_dir():
            continue
        suffix = ts.name.split("_", 1)[-1]
        if series is not None:
            try:
                if int(suffix) not in series:
                    continue
            except ValueError:
                continue
        tl_candidates = list(ts.parent.glob(f"TL_{suffix}")) + list(raw_dir.rglob(f"TL_{suffix}"))
        tl = next((p for p in tl_candidates if p.is_dir()), None)
        if tl is not None:
            pairs.append((ts, tl))
    return pairs


def index_images(ts_dir: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for p in ts_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            out[p.name.lower()] = p
            out[p.stem.lower()] = p
    return out


def index_json_labels(tl_dir: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for p in tl_dir.rglob("*.json"):
        if p.is_file():
            out[p.stem.lower()] = p
    return out


def write_yaml(
    yaml_path: Path,
    dataset_root: Path,
    class_names: list[str],
    train_rel: str = "images/train",
    val_rel: str = "images/val",
) -> None:
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"path: {dataset_root.resolve().as_posix()}",
        f"train: {train_rel}",
        f"val: {val_rel}",
        f"nc: {len(class_names)}",
        "names:",
    ]
    for i, name in enumerate(class_names):
        lines.append(f"  {i}: {name}")
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _image_size(img_path: Path, iw: float, ih: float) -> tuple[float, float]:
    if iw > 0 and ih > 0:
        return iw, ih
    try:
        import cv2

        im = cv2.imread(str(img_path))
        if im is not None:
            h, w = im.shape[:2]
            return float(w), float(h)
    except Exception:
        pass
    return iw, ih


def convert_aihub_ts_tl(
    raw_dir: Path,
    out_dir: Path,
    val_ratio: float = 0.2,
    single_class: bool = True,
    series: Optional[list[int]] = None,
    max_images: Optional[int] = None,
    seed: int = 42,
) -> ConvertStats:
    stats = ConvertStats()
    pairs = discover_ts_tl_pairs(raw_dir, series=series)
    if not pairs:
        raise FileNotFoundError(
            f"TS_*/TL_* 폴더를 찾지 못했습니다: {raw_dir}\n"
            "AI Hub 압축을 data/raw/ 에 풀었는지 확인하세요."
        )

    items: list[tuple[Path, list[tuple[int, tuple[float, float, float, float]]]]] = []

    for ts_dir, tl_dir in pairs:
        img_index = index_images(ts_dir)
        for json_path in tl_dir.rglob("*.json"):
            stem = json_path.stem.lower()
            img_path = img_index.get(stem)
            if img_path is None:
                stats.skipped_no_json += 1
                continue
            try:
                data = parse_label_json(json_path)
            except Exception:
                stats.skipped_no_json += 1
                continue

            stats.class_names.update(extract_categories(data))

            boxes: list[tuple[int, tuple[float, float, float, float]]] = []
            img_w, img_h = 0.0, 0.0
            for _fname, iw, ih, ann_boxes in iter_annotations_from_json(data):
                img_w, img_h = _image_size(img_path, float(iw), float(ih))
                for entry in ann_boxes:
                    cid, (xc, yc, nw, nh) = entry
                    if img_w > 0 and img_h > 0:
                        boxes.append((cid, (xc, yc, nw, nh)))
                    else:
                        stats.skipped_bad_bbox += 1

            if not boxes:
                anns = _as_list(data.get("annotations"))
                if anns:
                    images = _as_list(data.get("images"))
                    img_meta = images[0] if images else {}
                    img_w, img_h = _image_size(
                        img_path,
                        float(img_meta.get("width") or 0),
                        float(img_meta.get("height") or 0),
                    )
                    for ann in anns:
                        if not isinstance(ann, dict):
                            continue
                        bbox = ann.get("bbox")
                        if not bbox or len(bbox) < 4:
                            continue
                        try:
                            x, y, w, h = [float(v) for v in bbox[:4]]
                        except (TypeError, ValueError):
                            continue
                        yolo = bbox_xywh_to_yolo(x, y, w, h, img_w, img_h)
                        if yolo is None:
                            stats.skipped_bad_bbox += 1
                            continue
                        boxes.append((int(ann.get("category_id", 0)), yolo))

            if not boxes:
                stats.skipped_no_bbox += 1
                continue
            items.append((img_path, boxes))

    stats.images_found = len(items)
    if max_images is not None and len(items) > max_images:
        rng = random.Random(seed)
        rng.shuffle(items)
        items = items[:max_images]

    if not items:
        raise RuntimeError("변환할 이미지+라벨 쌍이 없습니다. TL JSON과 TS 이미지 파일명이 같은지 확인하세요.")

    if single_class:
        class_names = ["pill"]
        id_map = None
    else:
        ids = sorted(stats.class_names.keys()) if stats.class_names else [0]
        class_names = [stats.class_names.get(i, f"class_{i}") for i in ids]
        id_map = {orig: idx for idx, orig in enumerate(ids)}

    rng = random.Random(seed)
    rng.shuffle(items)
    n_val = max(1, int(len(items) * val_ratio))
    val_set = set(id(x[0]) for x in items[:n_val])

    for img_path, boxes in items:
        split = "val" if id(img_path) in val_set else "train"
        dst_img = out_dir / "images" / split / img_path.name
        dst_lbl = out_dir / "labels" / split / f"{img_path.stem}.txt"
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        dst_lbl.parent.mkdir(parents=True, exist_ok=True)

        if not dst_img.is_file():
            shutil.copy2(img_path, dst_img)
        stats.images_copied += 1

        lines: list[str] = []
        for cid, (xc, yc, nw, nh) in boxes:
            if single_class:
                cls_idx = 0
            else:
                cls_idx = id_map.get(cid, 0) if id_map else 0
            lines.append(f"{cls_idx} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")

        dst_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
        stats.labels_written += 1

    write_yaml(out_dir / "pill.yaml", out_dir, class_names)
    return stats


def convert_coco_json(
    raw_dir: Path,
    coco_json: Path,
    images_dir: Path,
    out_dir: Path,
    val_ratio: float = 0.2,
    single_class: bool = True,
    max_images: Optional[int] = None,
    seed: int = 42,
) -> ConvertStats:
    """통합 COCO annotations.json → YOLO."""
    stats = ConvertStats()
    data = parse_label_json(coco_json)
    stats.class_names.update(extract_categories(data))

    grouped: dict[str, list[tuple[int, tuple[float, float, float, float]]]] = {}
    for fname, _iw, _ih, boxes in iter_annotations_from_json(data):
        if boxes:
            grouped[fname].extend(boxes) if fname in grouped else grouped.setdefault(fname, boxes)

    items: list[tuple[Path, list[tuple[int, tuple[float, float, float, float]]]]] = []
    for fname, boxes in grouped.items():
        candidates = list(images_dir.rglob(fname)) + list(images_dir.rglob(Path(fname).name))
        if not candidates:
            stats.skipped_no_json += 1
            continue
        items.append((candidates[0], boxes))

    stats.images_found = len(items)
    if max_images is not None and len(items) > max_images:
        rng = random.Random(seed)
        rng.shuffle(items)
        items = items[:max_images]

    if single_class:
        class_names = ["pill"]
        id_map = None
    else:
        ids = sorted(stats.class_names.keys()) if stats.class_names else [0]
        class_names = [stats.class_names.get(i, f"class_{i}") for i in ids]
        id_map = {orig: idx for idx, orig in enumerate(ids)}

    rng = random.Random(seed)
    rng.shuffle(items)
    n_val = max(1, int(len(items) * val_ratio))
    val_ids = set(id(x[0]) for x in items[:n_val])

    for img_path, boxes in items:
        split = "val" if id(img_path) in val_ids else "train"
        dst_img = out_dir / "images" / split / img_path.name
        dst_lbl = out_dir / "labels" / split / f"{img_path.stem}.txt"
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        dst_lbl.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img_path, dst_img)
        stats.images_copied += 1
        lines = []
        for cid, (xc, yc, nw, nh) in boxes:
            cls_idx = 0 if single_class else (id_map.get(cid, 0) if id_map else 0)
            lines.append(f"{cls_idx} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
        dst_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
        stats.labels_written += 1

    write_yaml(out_dir / "pill.yaml", out_dir, class_names)
    return stats


def find_aihub_zip_pair(raw_dir: Path, series: int = 1) -> tuple[Optional[Path], Optional[Path]]:
    ts_pat = f"TS_{series}"
    tl_pat = f"TL_{series}"
    ts_zips = [p for p in raw_dir.rglob("*.zip") if ts_pat in p.name and "TL_" not in p.name]
    tl_zips = [p for p in raw_dir.rglob("*.zip") if tl_pat in p.name]
    return (ts_zips[0] if ts_zips else None), (tl_zips[0] if tl_zips else None)


def _stem_from_zip_name(name: str) -> str:
    base = Path(name).name
    if base.lower().endswith(".json"):
        return base[:-5]
    if base.lower().endswith(".png"):
        return base[:-4]
    return base


def _boxes_from_json_bytes(raw: bytes) -> list[tuple[int, tuple[float, float, float, float]]]:
    import json as json_mod

    data = json_mod.loads(raw.decode("utf-8"))
    boxes: list[tuple[int, tuple[float, float, float, float]]] = []
    for _fname, _iw, _ih, ann_boxes in iter_annotations_from_json(data):
        boxes.extend(ann_boxes)
    if boxes:
        return boxes
    anns = _as_list(data.get("annotations"))
    images = _as_list(data.get("images"))
    img_meta = images[0] if images else {}
    iw, ih = float(img_meta.get("width") or 0), float(img_meta.get("height") or 0)
    for ann in anns:
        if not isinstance(ann, dict):
            continue
        bbox = ann.get("bbox")
        if not bbox or len(bbox) < 4:
            continue
        try:
            x, y, w, h = [float(v) for v in bbox[:4]]
        except (TypeError, ValueError):
            continue
        yolo = bbox_xywh_to_yolo(x, y, w, h, iw, ih)
        if yolo is None:
            continue
        boxes.append((int(ann.get("category_id", 0)), yolo))
    return boxes


def convert_aihub_zip_pair(
    raw_dir: Path,
    out_dir: Path,
    series: int = 1,
    val_ratio: float = 0.2,
    single_class: bool = True,
    max_images: Optional[int] = None,
    seed: int = 42,
) -> ConvertStats:
    """AI Hub TS_1.zip + TL_1.zip → YOLO (ZIP에서 직접 읽기)."""
    import zipfile

    stats = ConvertStats()
    ts_zip, tl_zip = find_aihub_zip_pair(raw_dir, series=series)
    if ts_zip is None or tl_zip is None:
        raise FileNotFoundError(
            f"TS_{series}*.zip / TL_{series}*.zip 을 찾지 못했습니다: {raw_dir}"
        )

    with zipfile.ZipFile(tl_zip) as ztl:
        json_index = {
            _stem_from_zip_name(n): n
            for n in ztl.namelist()
            if n.lower().endswith(".json") and "_index" not in n.lower()
        }

    with zipfile.ZipFile(ts_zip) as zts:
        png_index = {
            _stem_from_zip_name(n): n
            for n in zts.namelist()
            if n.lower().endswith(".png") and "_index" not in n.lower()
        }

    stems = sorted(set(json_index) & set(png_index))
    stats.images_found = len(stems)
    if not stems:
        raise RuntimeError("ZIP 안에서 png-json 짝을 찾지 못했습니다.")

    if max_images is not None and len(stems) > max_images:
        rng = random.Random(seed)
        rng.shuffle(stems)
        stems = stems[:max_images]

    class_names = ["pill"]
    items: list[tuple[str, list[tuple[int, tuple[float, float, float, float]]]]] = []

    with zipfile.ZipFile(tl_zip) as ztl:
        for stem in stems:
            try:
                boxes = _boxes_from_json_bytes(ztl.read(json_index[stem]))
            except Exception:
                stats.skipped_no_json += 1
                continue
            if not boxes:
                stats.skipped_no_bbox += 1
                continue
            items.append((stem, boxes))

    if not items:
        raise RuntimeError("유효한 라벨이 있는 이미지가 없습니다.")

    rng = random.Random(seed)
    rng.shuffle(items)
    n_val = max(1, int(len(items) * val_ratio))
    val_stems = {items[i][0] for i in range(n_val)}

    with zipfile.ZipFile(ts_zip) as zts:
        for stem, boxes in items:
            split = "val" if stem in val_stems else "train"
            png_name = Path(png_index[stem]).name
            dst_img = out_dir / "images" / split / png_name
            dst_lbl = out_dir / "labels" / split / f"{stem}.txt"
            dst_img.parent.mkdir(parents=True, exist_ok=True)
            dst_lbl.parent.mkdir(parents=True, exist_ok=True)
            dst_img.write_bytes(zts.read(png_index[stem]))
            stats.images_copied += 1
            lines = [f"0 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}" for _c, (xc, yc, nw, nh) in boxes]
            dst_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
            stats.labels_written += 1

    write_yaml(out_dir / "pill.yaml", out_dir, class_names)
    return stats
