"""
복약 인식 — 알약 + 물병 객체 + 손→입 복용

1) 알약(또는 작은 약통)과 물병/컵을 검출
2) 손→입 동작으로 「먹음」을 추정
3) 알약 복용과 물 복용이 consume_window_s 이내이면 복약 확정
"""

from __future__ import annotations

import time
from typing import Any, Optional

import numpy as np

from medication_objects import (
    apply_object_config,
    detect_medication_objects,
    get_object_config,
    reset_object_cache,
)

# COCO-17
NOSE = 0
L_SH, R_SH = 5, 6
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12

_CFG: dict[str, float | bool] = {
    "face_dist_frac": 0.58,
    "hand_mouth_hold_s": 0.28,
    "consume_window_s": 12.0,  # 알약·물 복용 사이 허용 초
    "object_memory_s": 8.0,  # 객체 보인 뒤 기억
    "cooldown_s": 20.0,
    # True면 알약+물 둘 다, False면 한쪽(물병 또는 약통)만으로도 확정(테스트용)
    "require_both": False,
    # 하위 호환(예전 제스처 키)
    "reach_y_frac": 0.12,
    "reach_memory_s": 4.0,
}


def apply_gesture_config(cfg: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """스케줄 gesture/detection 설정을 반영."""
    if not cfg:
        return dict(_CFG)
    mapping = {
        "face_dist_frac": (0.2, 1.2),
        "hand_mouth_hold_s": (0.1, 3.0),
        "consume_window_s": (2.0, 30.0),
        "object_memory_s": (1.0, 30.0),
        "cooldown_s": (5.0, 300.0),
        "reach_y_frac": (0.0, 0.8),
        "reach_memory_s": (0.5, 20.0),
    }
    for key, (lo, hi) in mapping.items():
        if key in cfg and cfg[key] is not None:
            try:
                _CFG[key] = max(lo, min(hi, float(cfg[key])))
            except (TypeError, ValueError):
                pass
    if "require_both" in cfg and cfg["require_both"] is not None:
        _CFG["require_both"] = bool(cfg["require_both"])
    # 객체 검출 설정도 같이
    obj_keys = {
        k: cfg[k]
        for k in (
            "object_conf",
            "imgsz",
            "detect_interval_s",
            "pill_max_area_frac",
            "water_min_area_frac",
            "use_world",
        )
        if k in cfg
    }
    if obj_keys:
        apply_object_config(obj_keys)
    if "detection" in cfg and isinstance(cfg["detection"], dict):
        apply_object_config(cfg["detection"])
        for key, (lo, hi) in mapping.items():
            if key in cfg["detection"] and cfg["detection"][key] is not None:
                try:
                    _CFG[key] = max(lo, min(hi, float(cfg["detection"][key])))
                except (TypeError, ValueError):
                    pass
        if "require_both" in cfg["detection"]:
            _CFG["require_both"] = bool(cfg["detection"]["require_both"])
    return dict(_CFG)


def get_gesture_config() -> dict[str, float]:
    out = dict(_CFG)
    out.update({f"obj_{k}": v for k, v in get_object_config().items()})
    return out


def _valid(p: Any) -> bool:
    if p is None:
        return False
    try:
        return float(p[0]) != 0.0 or float(p[1]) != 0.0
    except (TypeError, IndexError, ValueError):
        return False


def _pt(kp: Any, idx: int) -> Optional[np.ndarray]:
    try:
        p = kp[idx]
    except (TypeError, IndexError):
        return None
    if not _valid(p):
        return None
    return np.array([float(p[0]), float(p[1])], dtype=float)


def _mid(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if a is not None and b is not None:
        return (a + b) * 0.5
    return a if a is not None else b


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def _hand_to_mouth(kp: Any) -> dict[str, Any]:
    nose = _pt(kp, NOSE)
    sh = _mid(_pt(kp, L_SH), _pt(kp, R_SH))
    hip = _mid(_pt(kp, L_HIP), _pt(kp, R_HIP))
    if nose is None or sh is None or hip is None:
        return {"ok": False, "hand_to_mouth": False, "face_dist": None}
    torso = _dist(sh, hip)
    if torso < 1.0:
        return {"ok": False, "hand_to_mouth": False, "face_dist": None}
    th = float(_CFG["face_dist_frac"])
    best = 9.0
    near = False
    for wi in (L_WRIST, R_WRIST):
        w = _pt(kp, wi)
        if w is None:
            continue
        d = _dist(w, nose) / torso
        best = min(best, d)
        if d <= th:
            near = True
    return {
        "ok": True,
        "hand_to_mouth": near,
        "face_dist": round(best, 3),
    }


def _near_face(obj: dict[str, Any], kp: Any, scale: float = 0.7) -> bool:
    """객체가 얼굴 근처(또는 손목 근처)인지 — 복용 보조 신호."""
    nose = _pt(kp, NOSE)
    sh = _mid(_pt(kp, L_SH), _pt(kp, R_SH))
    hip = _mid(_pt(kp, L_HIP), _pt(kp, R_HIP))
    if nose is None or sh is None or hip is None:
        return False
    torso = _dist(sh, hip)
    if torso < 1.0:
        return False
    oc = np.array([float(obj["cx"]), float(obj["cy"])])
    if _dist(oc, nose) <= torso * scale:
        return True
    for wi in (L_WRIST, R_WRIST):
        w = _pt(kp, wi)
        if w is not None and _dist(oc, w) <= torso * 0.55:
            return True
    return False


class MedicationDetector:
    """알약 보임→먹음, 물 보임→먹음이 수초 안에 일어나면 확정."""

    def __init__(self) -> None:
        self.pill_seen_until = -1.0
        self.water_seen_until = -1.0
        self.pill_taken_at: Optional[float] = None
        self.water_taken_at: Optional[float] = None
        self.mouth_since: Optional[float] = None
        self.last_confirm_t = -1e9
        self.phase = "대기"
        self._last: dict[str, Any] = {
            "phase": "대기",
            "confirmed": False,
            "person_id": None,
            "face_dist": None,
            "pill": False,
            "water": False,
            "pill_taken": False,
            "water_taken": False,
            "objects": {"pills": [], "waters": [], "backend": "none"},
            "ts": None,
        }

    def reset(self) -> None:
        self.pill_seen_until = -1.0
        self.water_seen_until = -1.0
        self.pill_taken_at = None
        self.water_taken_at = None
        self.mouth_since = None
        self.last_confirm_t = -1e9
        self.phase = "대기"
        reset_object_cache()
        self._last = {
            "phase": "대기",
            "confirmed": False,
            "person_id": None,
            "face_dist": None,
            "pill": False,
            "water": False,
            "pill_taken": False,
            "water_taken": False,
            "objects": {"pills": [], "waters": [], "backend": "none"},
            "ts": None,
        }

    def update(
        self,
        people: list[dict[str, Any]],
        frame: Optional[np.ndarray] = None,
        t: Optional[float] = None,
    ) -> dict[str, Any]:
        now = time.time() if t is None else float(t)
        window = float(_CFG["consume_window_s"])
        memory = float(_CFG["object_memory_s"])
        hold = float(_CFG["hand_mouth_hold_s"])
        cooldown = float(_CFG["cooldown_s"])

        objs = (
            detect_medication_objects(frame)
            if frame is not None
            else {"pills": [], "waters": [], "pill": False, "water": False, "backend": "none"}
        )
        has_pill = bool(objs.get("pill") or objs.get("pills"))
        has_water = bool(objs.get("water") or objs.get("waters"))
        if has_pill:
            self.pill_seen_until = now + memory
        if has_water:
            self.water_seen_until = now + memory
        pill_recent = now <= self.pill_seen_until
        water_recent = now <= self.water_seen_until

        # 대표 사람 키포인트
        primary_kp = None
        person_id = None
        if people:
            person = people[0]
            person_id = person.get("id")
            primary_kp = person.get("keypoints")

        mouth = {"ok": False, "hand_to_mouth": False, "face_dist": None}
        if primary_kp:
            mouth = _hand_to_mouth(primary_kp)

        # 객체가 얼굴/손 근처 + 손→입 → 해당 종류 복용으로 기록
        pill_near = False
        water_near = False
        if primary_kp:
            for p in objs.get("pills") or []:
                if _near_face(p, primary_kp):
                    pill_near = True
                    break
            for w in objs.get("waters") or []:
                if _near_face(w, primary_kp):
                    water_near = True
                    break

        if mouth.get("hand_to_mouth"):
            if self.mouth_since is None:
                self.mouth_since = now
            holding = now - self.mouth_since >= hold
            if holding:
                if pill_recent or pill_near or has_pill:
                    if self.pill_taken_at is None or now - self.pill_taken_at > window:
                        self.pill_taken_at = now
                if water_recent or water_near or has_water:
                    if self.water_taken_at is None or now - self.water_taken_at > window:
                        self.water_taken_at = now
        else:
            self.mouth_since = None

        # 오래된 복용 기록 만료
        if self.pill_taken_at is not None and now - self.pill_taken_at > window:
            self.pill_taken_at = None
        if self.water_taken_at is not None and now - self.water_taken_at > window:
            self.water_taken_at = None

        confirmed = False
        require_both = bool(_CFG.get("require_both", False))
        if now - self.last_confirm_t >= cooldown:
            both_ok = (
                self.pill_taken_at is not None
                and self.water_taken_at is not None
                and abs(self.pill_taken_at - self.water_taken_at) <= window
            )
            either_ok = self.pill_taken_at is not None or self.water_taken_at is not None
            if both_ok or (not require_both and either_ok):
                confirmed = True
                self.last_confirm_t = now
                self.phase = "확인됨"
                self.pill_taken_at = None
                self.water_taken_at = None
                self.mouth_since = None
        else:
            self.phase = "확인됨"

        if not confirmed:
            if self.pill_taken_at and self.water_taken_at:
                self.phase = "복용중"
            elif self.pill_taken_at:
                self.phase = "알약복용"
            elif self.water_taken_at:
                self.phase = "물복용"
            elif has_pill and has_water:
                self.phase = "알약·물감지"
            elif has_pill or pill_recent:
                self.phase = "알약감지"
            elif has_water or water_recent:
                self.phase = "물병감지"
            elif mouth.get("hand_to_mouth"):
                self.phase = "복용동작"
            else:
                self.phase = "대기"

        self._last = {
            "phase": self.phase,
            "confirmed": confirmed,
            "person_id": person_id,
            "face_dist": mouth.get("face_dist"),
            "pill": has_pill or pill_recent,
            "water": has_water or water_recent,
            "pill_taken": self.pill_taken_at is not None,
            "water_taken": self.water_taken_at is not None,
            "consume_window_s": window,
            "objects": {
                "pills": objs.get("pills") or [],
                "waters": objs.get("waters") or [],
                "backend": objs.get("backend"),
                "cached": objs.get("cached", False),
            },
            "ts": now,
        }
        return dict(self._last)

    def update_people(
        self, people: list[dict[str, Any]], t: Optional[float] = None
    ) -> dict[str, Any]:
        """하위 호환: 프레임 없이 포즈만 (객체 없이 확정 불가)."""
        return self.update(people, frame=None, t=t)

    def status(self) -> dict[str, Any]:
        return dict(self._last)


_detector = MedicationDetector()


def reset_medication_detector() -> None:
    _detector.reset()


def update_medication_from_people(
    people: list[dict[str, Any]],
    t: Optional[float] = None,
    frame: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    return _detector.update(people, frame=frame, t=t)


def update_medication(
    frame: np.ndarray,
    people: list[dict[str, Any]],
    t: Optional[float] = None,
) -> dict[str, Any]:
    return _detector.update(people, frame=frame, t=t)


def get_medication_gesture_status() -> dict[str, Any]:
    return _detector.status()


try:
    from medication_service import load_schedule

    sch = load_schedule() or {}
    apply_gesture_config(sch.get("gesture"))
    if isinstance(sch.get("detection"), dict):
        apply_gesture_config(sch["detection"])
except Exception:
    pass
