"""
복약 스케줄·오늘 기록 관리

기본 슬롯(아침/점심/저녁)과 카메라 복약 확정·수동 확인을 저장합니다.
"""

from __future__ import annotations

import json
import threading
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Optional

BASE_DIR = Path(__file__).resolve().parent
SCHEDULE_PATH = BASE_DIR / "medication_schedule.json"
STATE_PATH = BASE_DIR / "medication_state.json"

_LOCK = threading.Lock()

DEFAULT_GESTURE: dict[str, Any] = {
    "face_dist_frac": 0.58,
    "hand_mouth_hold_s": 0.28,
    "consume_window_s": 12.0,
    "object_memory_s": 8.0,
    "cooldown_s": 20.0,
    "reach_y_frac": 0.12,
    "reach_memory_s": 4.0,
    "require_both": False,
}

DEFAULT_DETECTION: dict[str, Any] = {
    "object_conf": 0.22,
    "imgsz": 416,
    "detect_interval_s": 0.30,
    "pill_max_area_frac": 0.08,
    "water_min_area_frac": 0.004,
    "use_world": False,
    "consume_window_s": 12.0,
    "require_both": False,
}

TEST_SLOT: dict[str, Any] = {
    "id": "test",
    "label": "테스트 복약",
    "time": "00:00",
    "window_min": 1440,
}

DEFAULT_SCHEDULE: dict[str, Any] = {
    "enabled": True,
    "remind_before_min": 15,
    # 테스트: 스케줄 시간과 무관하게 항상 복약 동작 감시
    "force_watch": True,
    "test_mode": True,
    "gesture": dict(DEFAULT_GESTURE),
    "detection": dict(DEFAULT_DETECTION),
    "slots": [
        dict(TEST_SLOT),
        {
            "id": "morning",
            "label": "아침약",
            "time": "08:00",
            "window_min": 90,
        },
        {
            "id": "noon",
            "label": "점심약",
            "time": "12:30",
            "window_min": 90,
        },
        {
            "id": "evening",
            "label": "저녁약",
            "time": "19:00",
            "window_min": 90,
        },
    ],
}


def _today() -> str:
    return date.today().isoformat()


def _parse_hhmm(s: str) -> tuple[int, int]:
    parts = str(s).strip().split(":")
    return int(parts[0]), int(parts[1]) if len(parts) > 1 else 0


def load_schedule() -> dict[str, Any]:
    if not SCHEDULE_PATH.is_file():
        save_schedule(DEFAULT_SCHEDULE)
        return dict(DEFAULT_SCHEDULE)
    try:
        data = json.loads(SCHEDULE_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "slots" not in data:
            return dict(DEFAULT_SCHEDULE)
        data.setdefault("enabled", True)
        data.setdefault("remind_before_min", 15)
        data.setdefault("force_watch", True)
        data.setdefault("test_mode", True)
        gest = dict(DEFAULT_GESTURE)
        gest.update(data.get("gesture") or {})
        data["gesture"] = gest
        det = dict(DEFAULT_DETECTION)
        det.update(data.get("detection") or {})
        data["detection"] = det
        # 테스트 슬롯이 없으면 앞에 추가
        slots = list(data.get("slots") or [])
        if not any(str(s.get("id")) == "test" for s in slots):
            slots.insert(0, dict(TEST_SLOT))
            data["slots"] = slots
        return data
    except Exception:
        return dict(DEFAULT_SCHEDULE)


def save_schedule(data: dict[str, Any]) -> None:
    merged = dict(DEFAULT_SCHEDULE)
    merged.update(data)
    gest = dict(DEFAULT_GESTURE)
    gest.update(merged.get("gesture") or {})
    merged["gesture"] = gest
    det = dict(DEFAULT_DETECTION)
    det.update(merged.get("detection") or {})
    merged["detection"] = det
    if "slots" not in merged or not isinstance(merged["slots"], list):
        merged["slots"] = list(DEFAULT_SCHEDULE["slots"])
    SCHEDULE_PATH.write_text(
        json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    try:
        from medication_detector import apply_gesture_config

        apply_gesture_config(merged["gesture"])
        apply_gesture_config(merged["detection"])
    except Exception:
        pass


def _empty_day(day: str, schedule: dict[str, Any]) -> dict[str, Any]:
    records = {}
    for slot in schedule.get("slots") or []:
        sid = str(slot.get("id"))
        records[sid] = {
            "status": "pending",  # pending | taken | missed | skipped
            "taken_at": None,
            "method": None,  # camera | manual
            "label": slot.get("label") or sid,
            "alerted": False,
            "reminded": False,
        }
    return {"date": day, "records": records, "force_watch": False}


def load_state() -> dict[str, Any]:
    schedule = load_schedule()
    day = _today()
    with _LOCK:
        if STATE_PATH.is_file():
            try:
                data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
                if data.get("date") == day and isinstance(data.get("records"), dict):
                    base = _empty_day(day, schedule)
                    for sid, rec in base["records"].items():
                        if sid not in data["records"]:
                            data["records"][sid] = rec
                        else:
                            data["records"][sid].setdefault("alerted", False)
                            data["records"][sid].setdefault("reminded", False)
                    data.setdefault("force_watch", False)
                    return data
            except Exception:
                pass
        fresh = _empty_day(day, schedule)
        _write_state(fresh)
        return fresh


def _write_state(data: dict[str, Any]) -> None:
    STATE_PATH.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def save_state(data: dict[str, Any]) -> None:
    with _LOCK:
        _write_state(data)


def _slot_window(slot: dict[str, Any], now: Optional[datetime] = None) -> dict[str, Any]:
    now = now or datetime.now()
    hh, mm = _parse_hhmm(slot.get("time") or "00:00")
    start = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    window = int(slot.get("window_min") or 60)
    end = start + timedelta(minutes=window)
    soon = start - timedelta(minutes=10)
    active = soon <= now <= end
    overdue = now > end
    minutes_left = (end - now).total_seconds() / 60.0 if now <= end else 0.0
    return {
        "start": start,
        "end": end,
        "soon": soon,
        "active": active,
        "overdue": overdue,
        "in_core": start <= now <= end,
        "minutes_left": round(max(0.0, minutes_left), 1),
    }


def mark_taken(
    slot_id: str, *, method: str = "camera", at: Optional[float] = None
) -> dict[str, Any]:
    state = load_state()
    rec = state["records"].get(slot_id)
    if rec is None:
        return {"ok": False, "error": "unknown_slot"}
    if rec.get("status") == "taken":
        return {"ok": True, "already": True, "state": public_status()}
    ts = at or time.time()
    rec["status"] = "taken"
    rec["taken_at"] = datetime.fromtimestamp(ts).isoformat(timespec="seconds")
    rec["method"] = method
    state["records"][slot_id] = rec
    save_state(state)
    return {"ok": True, "already": False, "state": public_status()}


def mark_skipped(slot_id: str) -> dict[str, Any]:
    state = load_state()
    rec = state["records"].get(slot_id)
    if rec is None:
        return {"ok": False, "error": "unknown_slot"}
    rec["status"] = "skipped"
    rec["taken_at"] = datetime.now().isoformat(timespec="seconds")
    rec["method"] = "manual"
    state["records"][slot_id] = rec
    save_state(state)
    return {"ok": True, "state": public_status()}


def set_force_watch(enabled: bool) -> dict[str, Any]:
    """테스트 모드: 스케줄 시간과 무관하게 복약 동작 감시."""
    schedule = load_schedule()
    schedule["force_watch"] = bool(enabled)
    schedule["test_mode"] = bool(enabled)
    save_schedule(schedule)
    state = load_state()
    state["force_watch"] = bool(enabled)
    save_state(state)
    return {"ok": True, "force_watch": bool(enabled), "test_mode": bool(enabled), "state": public_status()}


def _is_test_watch(schedule: Optional[dict[str, Any]] = None, state: Optional[dict[str, Any]] = None) -> bool:
    schedule = schedule or load_schedule()
    state = state or load_state()
    return bool(
        schedule.get("test_mode", True)
        or schedule.get("force_watch")
        or state.get("force_watch")
    )


def active_slot(now: Optional[datetime] = None) -> Optional[dict[str, Any]]:
    """지금 복약 창에 있는 미복용 슬롯(우선 가장 이른 것).

    test_mode/force_watch 이면 스케줄 시간과 무관하게 '테스트 복약' 슬롯을
    항상 감시한다. 이미 taken이어도 pending으로 되돌려 반복 테스트 가능.
    """
    schedule = load_schedule()
    if not schedule.get("enabled", True):
        return None
    state = load_state()
    now = now or datetime.now()

    if _is_test_watch(schedule, state):
        slots = list(schedule.get("slots") or [])
        test = next((s for s in slots if str(s.get("id")) == "test"), None)
        if test is None:
            test = dict(TEST_SLOT)
        sid = "test"
        rec = dict(state.get("records", {}).get(sid) or {})
        # 반복 테스트: 확인 후에도 다시 pending
        if rec.get("status") in ("taken", "skipped", None) or not rec:
            last_method = rec.get("method")
            last_at = rec.get("taken_at")
            rec = {
                "status": "pending",
                "date": _today(),
                "last_test_taken_at": last_at,
                "last_test_method": last_method,
            }
            state.setdefault("records", {})[sid] = rec
            save_state(state)
        win = {
            "active": True,
            "in_core": True,
            "overdue": False,
            "minutes_left": 30.0,
            "start": now,
            "end": now + timedelta(hours=24),
        }
        return {
            **test,
            "window": win,
            "record": rec,
            "forced": True,
            "test_mode": True,
        }

    candidates: list[tuple[datetime, dict[str, Any]]] = []
    for slot in schedule.get("slots") or []:
        sid = str(slot.get("id"))
        if sid == "test":
            continue
        rec = state["records"].get(sid) or {}
        if rec.get("status") == "taken":
            continue
        win = _slot_window(slot, now)
        if win["active"]:
            candidates.append((win["start"], {**slot, "window": win, "record": rec}))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[0][1]


def refresh_missed(now: Optional[datetime] = None) -> list[dict[str, Any]]:
    """창이 지난 pending → missed. 상태만 갱신(알림 플래그는 건드리지 않음)."""
    schedule = load_schedule()
    if schedule.get("force_watch"):
        return []
    state = load_state()
    now = now or datetime.now()
    newly_status: list[dict[str, Any]] = []
    changed = False
    for slot in schedule.get("slots") or []:
        sid = str(slot.get("id"))
        rec = state["records"].get(sid)
        if not rec or rec.get("status") != "pending":
            continue
        win = _slot_window(slot, now)
        if win["overdue"]:
            rec["status"] = "missed"
            rec.setdefault("missed_at", now.isoformat(timespec="seconds"))
            state["records"][sid] = rec
            newly_status.append(
                {
                    "id": sid,
                    "label": slot.get("label") or sid,
                    "time": slot.get("time"),
                    "missed_at": rec.get("missed_at"),
                }
            )
            changed = True
    if changed:
        save_state(state)
    return newly_status


def claim_missed_alerts(now: Optional[datetime] = None) -> list[dict[str, Any]]:
    """미복용인데 아직 보호자 알림을 안 보낸 슬롯을 반환하고 alerted 표시."""
    refresh_missed(now)
    schedule = load_schedule()
    if not schedule.get("enabled", True):
        return []
    state = load_state()
    claimed: list[dict[str, Any]] = []
    changed = False
    for slot in schedule.get("slots") or []:
        sid = str(slot.get("id"))
        rec = state["records"].get(sid)
        if not rec or rec.get("status") != "missed":
            continue
        if rec.get("alerted"):
            continue
        rec["alerted"] = True
        state["records"][sid] = rec
        claimed.append(
            {
                "id": sid,
                "label": slot.get("label") or sid,
                "time": slot.get("time"),
                "missed_at": rec.get("missed_at"),
            }
        )
        changed = True
    if changed:
        save_state(state)
    return claimed


def claim_remind_alerts(now: Optional[datetime] = None) -> list[dict[str, Any]]:
    """창 종료 N분 전 pending → 리마인드 알림 1회."""
    schedule = load_schedule()
    if not schedule.get("enabled", True) or schedule.get("force_watch"):
        return []
    remind_before = int(schedule.get("remind_before_min") or 15)
    if remind_before <= 0:
        return []
    now = now or datetime.now()
    state = load_state()
    claimed: list[dict[str, Any]] = []
    changed = False
    for slot in schedule.get("slots") or []:
        sid = str(slot.get("id"))
        rec = state["records"].get(sid)
        if not rec or rec.get("status") != "pending":
            continue
        if rec.get("reminded"):
            continue
        win = _slot_window(slot, now)
        if not win["in_core"]:
            continue
        left = float(win.get("minutes_left") or 0)
        if 0 < left <= remind_before:
            rec["reminded"] = True
            state["records"][sid] = rec
            claimed.append(
                {
                    "id": sid,
                    "label": slot.get("label") or sid,
                    "time": slot.get("time"),
                    "minutes_left": left,
                }
            )
            changed = True
    if changed:
        save_state(state)
    return claimed


def poll_medication_alerts(now: Optional[datetime] = None) -> dict[str, list[dict[str, Any]]]:
    """주기 폴링: 리마인드 + 미복용."""
    return {
        "remind": claim_remind_alerts(now),
        "missed": claim_missed_alerts(now),
    }


def poll_missed_alerts(now: Optional[datetime] = None) -> list[dict[str, Any]]:
    return claim_missed_alerts(now)


def public_status(gesture: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    refresh_missed()
    schedule = load_schedule()
    state = load_state()
    now = datetime.now()
    remind_before = int(schedule.get("remind_before_min") or 15)
    force = _is_test_watch(schedule, state)
    test_mode = bool(schedule.get("test_mode", True) or force)
    slots_out = []
    for slot in schedule.get("slots") or []:
        sid = str(slot.get("id"))
        rec = state["records"].get(sid) or {}
        win = _slot_window(slot, now)
        status = rec.get("status") or "pending"
        in_core = bool(win["in_core"]) or (force and status == "pending")
        minutes_left = float(win.get("minutes_left") or 0)
        if force and status == "pending":
            minutes_left = min(minutes_left if minutes_left > 0 else 30.0, 30.0)
        ending_soon = bool(
            status == "pending"
            and in_core
            and 0 < minutes_left <= remind_before
        )
        slots_out.append(
            {
                "id": sid,
                "label": slot.get("label") or sid,
                "time": slot.get("time"),
                "window_min": slot.get("window_min"),
                "status": status,
                "taken_at": rec.get("taken_at"),
                "method": rec.get("method"),
                "active": bool((win["active"] or force) and status != "taken"),
                "in_core": in_core,
                "minutes_left": round(minutes_left, 1),
                "ending_soon": ending_soon,
                "manual_prompt": ending_soon or force,
            }
        )

    current = active_slot(now)
    watching = current is not None and bool(
        (current.get("window") or {}).get("in_core")
        or (current.get("window") or {}).get("active")
        or current.get("forced")
    )

    ending_soon = False
    manual_prompt = False
    minutes_left = None
    if current:
        win = current.get("window") or {}
        minutes_left = win.get("minutes_left")
        st = (current.get("record") or {}).get("status")
        if st == "pending" and (
            current.get("forced")
            or (
                win.get("in_core")
                and minutes_left is not None
                and 0 < float(minutes_left) <= remind_before
            )
        ):
            ending_soon = True
            manual_prompt = True

    msg = "오늘은 예정된 복약이 없습니다."
    if force or test_mode:
        msg = "테스트 모드: 시간 없이 복약 동작만 감시합니다. 물병을 들고 입으로 가져가 보세요."
    elif current:
        label = current.get("label") or "약"
        st = (current.get("record") or {}).get("status")
        if st == "pending":
            if ending_soon:
                msg = f"{label} 시간이 얼마 남지 않았어요. 드시고 「먹었어요」를 눌러 주세요."
            elif (current.get("window") or {}).get("in_core"):
                msg = f"지금은 {label} 시간입니다. 약을 드세요."
            else:
                msg = f"곧 {label} 시간입니다. 준비해 주세요."
        else:
            msg = f"{label} 상태를 확인 중입니다."
    elif all(s["status"] == "taken" for s in slots_out):
        msg = "오늘 약은 모두 드셨습니다. 잘하셨어요!"
    elif any(s["status"] == "missed" for s in slots_out):
        msg = "놓친 약이 있어요. 보호자와 상의해 주세요."

    g = gesture or {}
    phase = g.get("phase") or "대기"
    if watching and phase == "알약감지":
        msg = "알약이 보여요. 드시고 물도 함께 드세요."
    elif watching and phase == "물병감지":
        msg = "물병이 보여요. 약과 함께 드세요."
    elif watching and phase == "알약·물감지":
        msg = "알약과 물이 준비됐어요. 드셔 주세요."
    elif watching and phase == "알약복용":
        msg = "알약 복용을 확인했어요. 물을 마셔 주세요."
    elif watching and phase == "물복용":
        msg = "물 복용을 확인했어요. 약도 드셨는지 확인 중…"
    elif watching and phase in ("복용중", "복용동작"):
        msg = "알약과 물을 확인하는 중이에요…"
    elif g.get("confirmed") or (
        current and (current.get("record") or {}).get("status") == "taken"
    ):
        if current:
            msg = f"{current.get('label') or '약'} 복약을 확인했어요!"
    if g.get("pill") is not None or g.get("water") is not None:
        pass  # status payload에 포함

    return {
        "enabled": bool(schedule.get("enabled", True)),
        "date": state.get("date"),
        "now": now.isoformat(timespec="seconds"),
        "message": msg,
        "watching": watching,
        "force_watch": force,
        "test_mode": test_mode,
        "remind_before_min": remind_before,
        "ending_soon": ending_soon,
        "manual_prompt": manual_prompt,
        "minutes_left": minutes_left,
        "gesture_config": schedule.get("gesture") or dict(DEFAULT_GESTURE),
        "detection": schedule.get("detection") or dict(DEFAULT_DETECTION),
        "current_slot": (
            {
                "id": current.get("id"),
                "label": current.get("label"),
                "time": current.get("time"),
            }
            if current
            else None
        ),
        "slots": slots_out,
        "gesture": {
            "phase": phase,
            "person_id": g.get("person_id"),
            "face_dist": g.get("face_dist"),
            "pill": bool(g.get("pill")),
            "water": bool(g.get("water")),
            "pill_taken": bool(g.get("pill_taken")),
            "water_taken": bool(g.get("water_taken")),
            "consume_window_s": g.get("consume_window_s"),
            "objects": g.get("objects"),
        },
    }


def try_confirm_from_camera(gesture: dict[str, Any]) -> Optional[dict[str, Any]]:
    """카메라가 복약 장면을 확정했을 때, 활성 슬롯에 taken 기록."""
    if not gesture.get("confirmed"):
        return None
    slot = active_slot()
    if slot is None:
        return None
    result = mark_taken(str(slot.get("id")), method="camera")
    result["slot_id"] = slot.get("id")
    result["label"] = slot.get("label")
    return result
