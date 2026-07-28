"""
AI HAT+ (Hailo-8) YOLOv8-Pose 추론.

HEF + HailoRT가 있으면 NPU로 COCO-17 키포인트를 반환하고,
없으면 None → Ultralytics CPU 경로로 폴백합니다.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

logger = logging.getLogger("carevision.hailo")

_hef_ready: Optional[bool] = None
_engine_lock = threading.Lock()
_engine: Any = None
_engine_hef: Optional[str] = None
_post: Any = None
_model_h: int = 640
_model_w: int = 640
_warned_bind = False


def hailo_available(hef_path: Path) -> bool:
    global _hef_ready
    if _hef_ready is not None:
        return _hef_ready
    if not hef_path.is_file():
        _hef_ready = False
        return False
    try:
        import hailo_platform  # noqa: F401

        _hef_ready = True
    except Exception:
        _hef_ready = False
    return _hef_ready


def _letterbox(image_bgr: np.ndarray, model_w: int, model_h: int) -> np.ndarray:
    """Aspect-preserving resize + gray pad (공식 default_preprocess와 동일)."""
    img_h, img_w = image_bgr.shape[:2]
    scale = min(model_w / img_w, model_h / img_h)
    new_w, new_h = int(img_w * scale), int(img_h * scale)
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    padded = np.full((model_h, model_w, 3), (114, 114, 114), dtype=np.uint8)
    x_off = (model_w - new_w) // 2
    y_off = (model_h - new_h) // 2
    padded[y_off : y_off + new_h, x_off : x_off + new_w] = resized
    return padded


def _ensure_engine(hef_path: Path) -> bool:
    global _engine, _engine_hef, _post, _model_h, _model_w
    path = str(hef_path.resolve())
    with _engine_lock:
        if _engine is not None and _engine_hef == path:
            return True
        if _engine is not None:
            try:
                _engine.close()
            except Exception:
                pass
            _engine = None
            _engine_hef = None
        try:
            from hailo_infer_rt import HailoInfer
            from hailo_pose_postprocess import PoseEstPostProcessing

            eng = HailoInfer(path, batch_size=1, output_type="FLOAT32")
            shape = eng.get_input_shape()
            _model_h, _model_w = int(shape[0]), int(shape[1])
            _post = PoseEstPostProcessing(
                max_detections=100,
                score_threshold=0.001,
                nms_iou_thresh=0.7,
                regression_length=15,
                strides=[8, 16, 32],
            )
            _engine = eng
            _engine_hef = path
            logger.info(
                "Hailo pose engine ready: %s input=%dx%d",
                hef_path.name,
                _model_w,
                _model_h,
            )
            return True
        except Exception as exc:
            logger.warning("Hailo engine init failed → CPU 폴백: %s", exc)
            _engine = None
            _engine_hef = None
            _post = None
            return False


def _infer_raw(preprocessed: np.ndarray) -> Optional[dict]:
    """동기 1프레임 추론 → layer name → ndarray dict."""
    holder: dict[str, Any] = {}

    def _cb(completion_info, bindings_list=None):
        if completion_info.exception:
            holder["err"] = completion_info.exception
            return
        bindings = bindings_list[0]
        if len(bindings._output_names) == 1:
            buf = bindings.output().get_buffer()
            holder["raw"] = {"out": np.expand_dims(buf, axis=0)}
        else:
            holder["raw"] = {
                name: np.expand_dims(bindings.output(name).get_buffer(), axis=0)
                for name in bindings._output_names
            }

    with _engine_lock:
        eng = _engine
        if eng is None:
            return None
        eng.run([preprocessed], _cb)
        if eng.last_infer_job is not None:
            eng.last_infer_job.wait(10000)

    if "err" in holder:
        logger.warning("Hailo infer error: %s", holder["err"])
        return None
    return holder.get("raw")


def _people_from_pose(
    results: dict,
    orig_h: int,
    orig_w: int,
    model_h: int,
    model_w: int,
    score_thr: float,
) -> list[dict[str, Any]]:
    post = _post
    bboxes = results["bboxes"][0]
    scores = results["scores"][0]
    keypoints = results["keypoints"][0]
    joint_scores = results["joint_scores"][0]

    people: list[dict[str, Any]] = []
    for box, score, kpts, jscores in zip(bboxes, scores, keypoints, joint_scores):
        det_score = float(np.asarray(score).reshape(-1)[0])
        if det_score < score_thr:
            continue
        mapped_box = post.map_box_to_original_coords(
            [float(v) for v in box], orig_w, orig_h, model_w, model_h
        )
        x1, y1, x2, y2 = [float(v) for v in mapped_box]
        xy = np.asarray(kpts, dtype=np.float32).reshape(17, 2).copy()
        xy = post.map_keypoints_to_original_coords(xy, orig_w, orig_h, model_w, model_h)
        xy = np.asarray(xy, dtype=np.float32)
        if xy.shape != (17, 2) or not np.any(xy):
            continue
        conf = np.asarray(jscores, dtype=np.float32).reshape(17)
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        people.append(
            {
                "track_id": None,
                "xy": xy,
                "conf": conf,
                "bbox": (x1, y1, x2, y2),
                "cx": (x1 + x2) * 0.5,
                "cy": (y1 + y2) * 0.5,
                "area": area,
                "box_conf": det_score,
            }
        )

    people.sort(key=lambda p: p["area"], reverse=True)
    return people


def hef_infer_people(frame_bgr: np.ndarray, hef_path: Path) -> Optional[list[dict[str, Any]]]:
    """
    Hailo 추론 → CareVision people dict 리스트.

    각 dict: track_id, xy (17,2), conf (17,), bbox, cx, cy, area, box_conf
    HEF/런타임 미준비 또는 실패 시 None (CPU YOLO 사용).
    """
    global _warned_bind

    if frame_bgr is None or frame_bgr.size == 0:
        return None
    if not hailo_available(hef_path):
        return None
    if not _ensure_engine(hef_path):
        return None

    try:
        from device_config import load_device_config

        score_thr = float(load_device_config().get("box_conf") or 0.16)
    except Exception:
        score_thr = 0.16

    orig_h, orig_w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
    pre = _letterbox(frame_bgr, _model_w, _model_h)
    raw = _infer_raw(pre)
    if raw is None:
        return None

    try:
        processed = _post.post_process(raw, _model_h, _model_w, class_num=1)
        people = _people_from_pose(
            processed, orig_h, orig_w, _model_h, _model_w, score_thr
        )
        if not _warned_bind:
            logger.info("Hailo NPU pose path active (%s)", hef_path.name)
            _warned_bind = True
        return people
    except Exception as exc:
        logger.warning("Hailo postprocess failed → CPU 폴백: %s", exc)
        return None
