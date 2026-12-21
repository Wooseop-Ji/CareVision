"""
복약 객체 검출 — 알약(또는 약통) · 물병/컵

우선순위:
  1) models/pill_yolov8n.pt (AI Hub 학습 알약) + COCO bottle/cup(물)
  2) YOLO-World (옵션)
  3) COCO만 — 작은 bottle을 약통 대용
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

logger = logging.getLogger("carevision.medication.objects")

_ROOT = Path(__file__).resolve().parent
_PILL_WEIGHT_CANDIDATES = (
    _ROOT / "models" / "pill_yolov8n.pt",
    _ROOT / "pill_yolov8n.pt",
)

# COCO
_COCO_BOTTLE = 39
_COCO_CUP = 41
_COCO_WINE = 40

_CFG: dict[str, Any] = {
    "object_conf": 0.30,
    "imgsz": 320,
    "detect_interval_s": 0.35,
    "pill_max_area_frac": 0.045,  # 프레임 대비 작은 박스 → 약통/알약 후보
    "water_min_area_frac": 0.008,
    "use_world": False,
    "use_pill_model": True,
}

_det_model = None
_pill_model = None
_pill_failed = False
_world_model = None
_world_failed = False
_last_t = -1.0
_last_result: dict[str, Any] = {
    "pills": [],
    "waters": [],
    "raw": [],
    "backend": "none",
}


def apply_object_config(cfg: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    if not cfg:
        return dict(_CFG)
    for key, lo, hi in (
        ("object_conf", 0.1, 0.9),
        ("imgsz", 160, 640),
        ("detect_interval_s", 0.1, 2.0),
        ("pill_max_area_frac", 0.005, 0.2),
        ("water_min_area_frac", 0.001, 0.3),
    ):
        if key in cfg and cfg[key] is not None:
            try:
                val = float(cfg[key])
                _CFG[key] = type(_CFG[key])(max(lo, min(hi, val)))
            except (TypeError, ValueError):
                pass
    if "use_world" in cfg:
        _CFG["use_world"] = bool(cfg["use_world"])
    if "use_pill_model" in cfg:
        _CFG["use_pill_model"] = bool(cfg["use_pill_model"])
    return dict(_CFG)


def get_object_config() -> dict[str, Any]:
    return dict(_CFG)


def _resolve_pill_weights() -> Optional[Path]:
    for path in _PILL_WEIGHT_CANDIDATES:
        if path.is_file():
            return path
    return None


def _get_det_model():
    global _det_model
    if _det_model is None:
        from ultralytics import YOLO

        _det_model = YOLO("yolov8n.pt")
        logger.info("복약 객체 모델 로드: yolov8n.pt (물/병)")
    return _det_model


def _get_pill_model():
    global _pill_model, _pill_failed
    if _pill_failed or not _CFG.get("use_pill_model", True):
        return None
    if _pill_model is not None:
        return _pill_model
    weights = _resolve_pill_weights()
    if weights is None:
        logger.info("pill_yolov8n.pt 없음 → COCO/World 알약 경로 사용")
        _pill_failed = True
        return None
    try:
        from ultralytics import YOLO

        _pill_model = YOLO(str(weights))
        logger.info("복약 알약 모델 로드: %s", weights)
        return _pill_model
    except Exception as exc:
        logger.warning("알약 모델 로드 실패: %s", exc)
        _pill_failed = True
        _pill_model = None
        return None


def _get_world_model():
    global _world_model, _world_failed
    if _world_failed or not _CFG.get("use_world", True):
        return None
    if _world_model is not None:
        return _world_model
    try:
        from ultralytics import YOLO

        # YOLO-World (open vocab) — 환경에 따라 없을 수 있음
        _world_model = YOLO("yolov8s-world.pt")
        if hasattr(_world_model, "set_classes"):
            _world_model.set_classes(
                ["pill", "tablet", "capsule", "medicine", "water bottle", "bottle", "cup"]
            )
        logger.info("복약 객체 모델 로드: yolov8s-world.pt")
        return _world_model
    except Exception as exc:
        logger.warning("YOLO-World 사용 불가, COCO bottle/cup만 사용: %s", exc)
        _world_failed = True
        _world_model = None
        return None


def _parse_pill_model(result, frame_area: float) -> list[dict[str, Any]]:
    pills: list[dict[str, Any]] = []
    if result.boxes is None or len(result.boxes) == 0:
        return pills
    conf_min = float(_CFG["object_conf"])
    pill_max = float(_CFG["pill_max_area_frac"]) * frame_area
    xyxy = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    clss = result.boxes.cls.cpu().numpy().astype(int)
    names = result.names or {}
    for box, conf, cls_id in zip(xyxy, confs, clss):
        if float(conf) < conf_min:
            continue
        area = _xyxy_area(box)
        if area > pill_max * 2.5:
            continue
        name = str(names.get(int(cls_id), "pill"))
        pills.append(_pack(name, box, conf, "pill"))
    return pills


def _xyxy_area(box: Any) -> float:
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _pack(label: str, box: Any, conf: float, kind: str) -> dict[str, Any]:
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    return {
        "label": label,
        "kind": kind,  # pill | water
        "conf": round(float(conf), 3),
        "xyxy": [x1, y1, x2, y2],
        "cx": (x1 + x2) * 0.5,
        "cy": (y1 + y2) * 0.5,
        "area": (x2 - x1) * (y2 - y1),
    }


def _parse_coco(result, frame_area: float) -> dict[str, list]:
    pills: list[dict[str, Any]] = []
    waters: list[dict[str, Any]] = []
    raw: list[dict[str, Any]] = []
    if result.boxes is None or len(result.boxes) == 0:
        return {"pills": pills, "waters": waters, "raw": raw}

    conf_min = float(_CFG["object_conf"])
    pill_max = float(_CFG["pill_max_area_frac"]) * frame_area
    water_min = float(_CFG["water_min_area_frac"]) * frame_area

    xyxy = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    clss = result.boxes.cls.cpu().numpy().astype(int)
    names = result.names or {}

    for box, conf, cls_id in zip(xyxy, confs, clss):
        if float(conf) < conf_min:
            continue
        name = str(names.get(int(cls_id), cls_id))
        area = _xyxy_area(box)
        if int(cls_id) in (_COCO_BOTTLE, _COCO_CUP, _COCO_WINE):
            # 작은 bottle → 약통(알약 대용), 큰 bottle/cup → 물
            if int(cls_id) == _COCO_BOTTLE and area <= pill_max:
                item = _pack(name, box, conf, "pill")
                pills.append(item)
                raw.append(item)
            elif area >= water_min:
                item = _pack(name, box, conf, "water")
                waters.append(item)
                raw.append(item)
            else:
                item = _pack(name, box, conf, "water")
                waters.append(item)
                raw.append(item)
    return {"pills": pills, "waters": waters, "raw": raw}


def _parse_world(result, frame_area: float) -> dict[str, list]:
    pills: list[dict[str, Any]] = []
    waters: list[dict[str, Any]] = []
    raw: list[dict[str, Any]] = []
    if result.boxes is None or len(result.boxes) == 0:
        return {"pills": pills, "waters": waters, "raw": raw}

    conf_min = float(_CFG["object_conf"])
    xyxy = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    clss = result.boxes.cls.cpu().numpy().astype(int)
    names = result.names or {}
    water_keys = ("water", "bottle", "cup")
    pill_keys = ("pill", "tablet", "capsule", "medicine")

    for box, conf, cls_id in zip(xyxy, confs, clss):
        if float(conf) < conf_min:
            continue
        name = str(names.get(int(cls_id), cls_id)).lower()
        if any(k in name for k in pill_keys):
            item = _pack(name, box, conf, "pill")
            pills.append(item)
            raw.append(item)
        elif any(k in name for k in water_keys):
            item = _pack(name, box, conf, "water")
            waters.append(item)
            raw.append(item)
    return {"pills": pills, "waters": waters, "raw": raw}


def detect_medication_objects(frame: np.ndarray) -> dict[str, Any]:
    """프레임에서 알약·물 후보를 검출. 결과는 짧게 캐시."""
    global _last_t, _last_result
    now = time.time()
    if frame is None or getattr(frame, "size", 0) == 0:
        return dict(_last_result)

    if now - _last_t < float(_CFG["detect_interval_s"]) and _last_result.get("backend") != "none":
        out = dict(_last_result)
        out["cached"] = True
        return out

    h, w = int(frame.shape[0]), int(frame.shape[1])
    frame_area = float(max(1, h * w))
    imgsz = int(_CFG["imgsz"])
    backend = "coco"
    parsed: dict[str, list]

    try:
        pill_model = _get_pill_model()
        if pill_model is not None:
            pill_results = pill_model.predict(
                frame, imgsz=imgsz, conf=float(_CFG["object_conf"]), verbose=False
            )
            pills = _parse_pill_model(pill_results[0], frame_area)
            det = _get_det_model()
            water_results = det.predict(
                frame,
                imgsz=imgsz,
                conf=float(_CFG["object_conf"]),
                classes=[_COCO_BOTTLE, _COCO_CUP, _COCO_WINE],
                verbose=False,
            )
            coco = _parse_coco(water_results[0], frame_area)
            # 학습 알약이 있으면 COCO 작은 bottle(약통 대용)은 쓰지 않음
            waters = coco["waters"]
            parsed = {
                "pills": pills,
                "waters": waters,
                "raw": pills + waters,
            }
            backend = "pill+coco"
        else:
            world = _get_world_model()
            if world is not None:
                results = world.predict(
                    frame, imgsz=imgsz, conf=float(_CFG["object_conf"]), verbose=False
                )
                parsed = _parse_world(results[0], frame_area)
                backend = "world"
                if not parsed["pills"] and not parsed["waters"]:
                    det = _get_det_model()
                    results = det.predict(
                        frame,
                        imgsz=imgsz,
                        conf=float(_CFG["object_conf"]),
                        classes=[_COCO_BOTTLE, _COCO_CUP, _COCO_WINE],
                        verbose=False,
                    )
                    parsed = _parse_coco(results[0], frame_area)
                    backend = "coco-fallback"
            else:
                det = _get_det_model()
                results = det.predict(
                    frame,
                    imgsz=imgsz,
                    conf=float(_CFG["object_conf"]),
                    classes=[_COCO_BOTTLE, _COCO_CUP, _COCO_WINE],
                    verbose=False,
                )
                parsed = _parse_coco(results[0], frame_area)
                backend = "coco"
    except Exception as exc:
        logger.warning("복약 객체 검출 실패: %s", exc)
        parsed = {"pills": [], "waters": [], "raw": []}
        backend = "error"

    _last_result = {
        "pills": parsed["pills"],
        "waters": parsed["waters"],
        "raw": parsed["raw"],
        "pill": bool(parsed["pills"]),
        "water": bool(parsed["waters"]),
        "backend": backend,
        "ts": now,
        "cached": False,
    }
    _last_t = now
    return dict(_last_result)


def reset_object_cache() -> None:
    global _last_t, _last_result
    _last_t = -1.0
    _last_result = {
        "pills": [],
        "waters": [],
        "raw": [],
        "backend": "none",
    }
