"""
CareVision 낙상 감지 모듈

YOLOv8-Pose + fall_logic.FallJudge.
노트북 웹캠(상반신 위주·프레임 지연)용 실시간 판정과
동영상 파일 판정을 분리합니다.
"""

from __future__ import annotations

import math
import time
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
from ultralytics import YOLO

from fall_logic import (
    CFG,
    MultiSubjectJudge,
    L_HIP,
    L_SH,
    R_HIP,
    R_SH,
    _center,
    _valid,
)

POSE_WEIGHTS = "yolov8n-pose.pt"
KEYPOINT_CONFIDENCE_MIN = 0.25
BOX_CONF_MIN = 0.30
MAX_PEOPLE = 6

DEFAULT_JUDGE_FPS = 5.0
VIDEO_ANALYZE_FPS = 12.0

# 노트북 웹캠용 — 실제 낙상(급하강)만, 접근·천천히 눕기 오탐 억제
LIVE_CFG = dict(
    CFG,
    DROP_RATE=35.0,          # 느린 누움은 탈락
    DROP_WINDOW=0.9,
    DESCENT_MEMORY=3.5,
    CONFIRM_S=0.55,
    CONFIRM_GRACE=0.45,
    CONFIRM_LONG_MULT=2.8,   # 무동작 없이 확정하려면 더 오래 유지
    IMMOBILE_EPS=0.38,
    ANGLE_LYING=48.0,
    ASPECT_LYING=1.05,
    HIP_FLOOR=38.0,
    HIP_DROP_TH=0.16,
    HIP_DROP_MIN=0.08,
    SITFALL_HIP=22.0,
    SITFALL_DROP=0.30,
    ALLOW_TORSO_FALL=True,
    TORSO_Y_RATE_MIN=0.40,   # 어깨 y 하강 속도 하한(천천히 눕기 배제)
    APPROACH_SCALE_RATIO=1.28,  # 체형이 이만큼 커지면 카메라 접근으로 간주
)

# 보조 판정 — 짧은 구간·큰 낙폭 + 누운 자세만 (접근/천천히는 제외)
NOSE_DROP_RATIO = 0.22
NOSE_LOOKBACK_MIN = 0.20
NOSE_LOOKBACK_MAX = 0.95
NOSE_MIN_SPEED = 0.28          # 프레임높이 대비 /초 (느린 하강 배제)
TORSO_ANGLE_FALL = 50.0
ASPECT_FALL = 1.05
SHOULDER_GROWTH_MAX = 1.30     # 어깨폭 급확대 = 카메라로 다가옴
LIVE_ALERT_COOLDOWN_SEC = 8.0

_pose_model: Optional[YOLO] = None
_multi_judge: Optional[MultiSubjectJudge] = None
_session_start: Optional[float] = None
_id_assigner: Optional["_IdAssigner"] = None
_backup_by_tid: dict[int, dict] = {}
_live_last_alert_t: Optional[float] = None
_last_live_status: str = "대기"
_last_live_pose: str = "-"
_last_people_payload: list[dict] = []
_last_person_count: int = 0


def get_live_status() -> dict:
    return {
        "status": _last_live_status,
        "pose": _last_live_pose,
        "people": list(_last_people_payload),
        "person_count": _last_person_count,
    }


def _get_pose_model() -> YOLO:
    global _pose_model
    if _pose_model is None:
        _pose_model = YOLO(POSE_WEIGHTS)
    return _pose_model


def _make_multi_judge(fps: float, live: bool = False) -> MultiSubjectJudge:
    if live:
        return MultiSubjectJudge(
            fps=fps, cfg=LIVE_CFG, detect_sit_fall=False, forget_s=2.5
        )
    return MultiSubjectJudge(fps=fps, detect_sit_fall=True, forget_s=2.0)


def _get_multi_judge() -> MultiSubjectJudge:
    global _multi_judge
    if _multi_judge is None:
        _multi_judge = _make_multi_judge(DEFAULT_JUDGE_FPS, live=True)
    return _multi_judge


def reset_detection_state() -> None:
    global _multi_judge, _session_start, _live_last_alert_t, _id_assigner
    global _last_live_status, _last_live_pose, _backup_by_tid
    global _last_people_payload, _last_person_count
    _multi_judge = _make_multi_judge(DEFAULT_JUDGE_FPS, live=True)
    _id_assigner = _IdAssigner()
    _session_start = None
    _backup_by_tid.clear()
    _live_last_alert_t = None
    _last_live_status = "대기"
    _last_live_pose = "-"
    _last_people_payload = []
    _last_person_count = 0


def _session_time() -> float:
    global _session_start
    now = time.monotonic()
    if _session_start is None:
        _session_start = now
    return now - _session_start


class _IdAssigner:
    """YOLO track id가 없을 때 중심점 거리로 안정적 ID를 부여."""

    def __init__(self, max_dist: float = 120.0, max_lost: int = 12):
        self.next_id = 1
        self.max_dist = max_dist
        self.max_lost = max_lost
        self.tracks: dict[int, tuple[float, float, int]] = {}  # id -> (cx, cy, lost)

    def reset(self) -> None:
        self.next_id = 1
        self.tracks.clear()

    def assign(self, centroids: list[tuple[float, float]]) -> list[int]:
        if not centroids:
            for tid in list(self.tracks):
                cx, cy, lost = self.tracks[tid]
                lost += 1
                if lost > self.max_lost:
                    self.tracks.pop(tid, None)
                else:
                    self.tracks[tid] = (cx, cy, lost)
            return []

        used_tracks: set[int] = set()
        assigned: list[Optional[int]] = [None] * len(centroids)
        pairs: list[tuple[float, int, int]] = []
        track_items = list(self.tracks.items())
        for di, (cx, cy) in enumerate(centroids):
            for tid, (tx, ty, _lost) in track_items:
                dist = math.hypot(cx - tx, cy - ty)
                if dist <= self.max_dist:
                    pairs.append((dist, di, tid))
        pairs.sort()
        for _dist, di, tid in pairs:
            if assigned[di] is not None or tid in used_tracks:
                continue
            assigned[di] = tid
            used_tracks.add(tid)

        out_ids: list[int] = []
        for di, (cx, cy) in enumerate(centroids):
            tid = assigned[di]
            if tid is None:
                tid = self.next_id
                self.next_id += 1
            self.tracks[tid] = (cx, cy, 0)
            out_ids.append(tid)

        for tid in list(self.tracks):
            if tid not in out_ids:
                cx, cy, lost = self.tracks[tid]
                lost += 1
                if lost > self.max_lost:
                    self.tracks.pop(tid, None)
                else:
                    self.tracks[tid] = (cx, cy, lost)
        return out_ids


def _get_id_assigner() -> _IdAssigner:
    global _id_assigner
    if _id_assigner is None:
        _id_assigner = _IdAssigner()
    return _id_assigner


def _is_keypoint_reliable(person_conf: np.ndarray, index: int) -> bool:
    return float(person_conf[index]) >= KEYPOINT_CONFIDENCE_MIN


def _format_keypoints_for_client(
    person_xy: np.ndarray,
    person_conf: Optional[np.ndarray],
) -> list[list[float]]:
    keypoints: list[list[float]] = []
    for index in range(17):
        x = float(person_xy[index, 0])
        y = float(person_xy[index, 1])
        if person_conf is not None and not _is_keypoint_reliable(person_conf, index):
            keypoints.append([0.0, 0.0])
        elif x == 0.0 and y == 0.0:
            keypoints.append([0.0, 0.0])
        else:
            keypoints.append([x, y])
    return keypoints


def _keypoints_for_judge(
    person_xy: np.ndarray,
    person_conf: Optional[np.ndarray],
) -> np.ndarray:
    kp = np.asarray(person_xy, dtype=np.float64).reshape(17, 2).copy()
    if person_conf is None:
        return kp

    critical = {0, 5, 6, 11, 12, 13, 14, 15, 16}
    for index in range(17):
        thr = 0.12 if index in critical else KEYPOINT_CONFIDENCE_MIN
        if float(person_conf[index]) < thr:
            kp[index] = 0.0
    return kp


def _run_pose(frame_array: np.ndarray, *, track: bool):
    model = _get_pose_model()
    if track:
        try:
            return model.track(
                frame_array,
                persist=True,
                verbose=False,
                conf=BOX_CONF_MIN,
            )
        except Exception:
            return model(frame_array, verbose=False, conf=BOX_CONF_MIN)
    return model(frame_array, verbose=False, conf=BOX_CONF_MIN)


def _extract_all_people(
    result,
    assigner: Optional[_IdAssigner] = None,
) -> list[dict]:
    """검출된 모든 사람 (최대 MAX_PEOPLE). track_id 포함."""
    if result.keypoints is None or len(result.keypoints) == 0:
        return []
    if result.boxes is None or result.boxes.conf is None or len(result.boxes) == 0:
        return []

    boxes_conf = result.boxes.conf.cpu().numpy()
    boxes_xyxy = result.boxes.xyxy.cpu().numpy()
    xy_all = result.keypoints.xy.cpu().numpy()
    conf_all = None
    if result.keypoints.conf is not None:
        conf_all = result.keypoints.conf.cpu().numpy()

    track_ids = None
    if getattr(result.boxes, "id", None) is not None:
        try:
            raw_ids = result.boxes.id.cpu().numpy()
            track_ids = [int(x) for x in raw_ids]
        except Exception:
            track_ids = None

    people: list[dict] = []
    for i in range(len(boxes_conf)):
        if float(boxes_conf[i]) < BOX_CONF_MIN:
            continue
        if i >= len(xy_all):
            continue
        xy = xy_all[i]
        if xy.shape != (17, 2) or not np.any(xy):
            continue
        x1, y1, x2, y2 = [float(v) for v in boxes_xyxy[i]]
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        conf = conf_all[i] if conf_all is not None else None
        tid = None
        if track_ids is not None and i < len(track_ids):
            tid = int(track_ids[i])
        people.append(
            {
                "track_id": tid,
                "xy": np.asarray(xy, dtype=np.float32),
                "conf": np.asarray(conf, dtype=np.float32) if conf is not None else None,
                "bbox": (x1, y1, x2, y2),
                "cx": cx,
                "cy": cy,
                "area": area,
                "box_conf": float(boxes_conf[i]),
            }
        )

    people.sort(key=lambda p: p["area"], reverse=True)
    people = people[:MAX_PEOPLE]

    if people and any(p["track_id"] is None for p in people):
        asg = assigner if assigner is not None else _get_id_assigner()
        ids = asg.assign([(p["cx"], p["cy"]) for p in people])
        for person, tid in zip(people, ids):
            person["track_id"] = tid
    return people


def _extract_primary_person(result) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    people = _extract_all_people(result)
    if not people:
        return None, None
    top = people[0]
    return top["xy"], top["conf"]


def _bbox_aspect(kp: np.ndarray) -> float:
    pts = np.array([p for p in kp if _valid(p)], dtype=float)
    if len(pts) < 2:
        return 0.0
    w = float(pts[:, 0].max() - pts[:, 0].min())
    h = float(pts[:, 1].max() - pts[:, 1].min())
    return w / max(h, 1e-6)


def _torso_angle(kp: np.ndarray) -> Optional[float]:
    sh = _center(kp, L_SH, R_SH)
    hip = _center(kp, L_HIP, R_HIP)
    if sh is None or hip is None:
        return None
    v = sh - hip
    return math.degrees(math.atan2(abs(v[0]), abs(v[1]) + 1e-6))


def _shoulder_width(kp: np.ndarray) -> Optional[float]:
    if not (_valid(kp[L_SH]) and _valid(kp[R_SH])):
        return None
    return float(abs(kp[L_SH][0] - kp[R_SH][0]))


def _update_live_backup_for(
    tid: int, kp: np.ndarray, frame_height: int, t: float
) -> bool:
    """사람별 보조 낙상 판정."""
    if frame_height <= 0:
        return False

    state = _backup_by_tid.setdefault(
        tid,
        {
            "nose": deque(maxlen=40),
            "width": deque(maxlen=40),
            "armed": False,
        },
    )

    nose = kp[0]
    sh = _center(kp, L_SH, R_SH)
    head_y = float(nose[1]) if _valid(nose) else (float(sh[1]) if sh is not None else None)
    if head_y is None:
        return False

    nose_hist: deque = state["nose"]
    nose_hist.append((t, head_y))
    while nose_hist and t - nose_hist[0][0] > NOSE_LOOKBACK_MAX + 0.5:
        nose_hist.popleft()

    sw = _shoulder_width(kp)
    width_hist: deque = state["width"]
    if sw is not None:
        width_hist.append((t, sw))
        while width_hist and t - width_hist[0][0] > NOSE_LOOKBACK_MAX + 0.5:
            width_hist.popleft()
        old_w = min((w for tw, w in width_hist if t - tw >= 0.25), default=sw)
        if old_w > 1e-3 and sw / old_w >= SHOULDER_GROWTH_MAX:
            state["armed"] = False
            return False

    drop_px = frame_height * NOSE_DROP_RATIO
    rapid = False
    for hist_t, hist_y in nose_hist:
        dt = t - hist_t
        if NOSE_LOOKBACK_MIN <= dt <= NOSE_LOOKBACK_MAX:
            drop = head_y - hist_y
            speed = (drop / frame_height) / max(dt, 1e-3)
            if drop >= drop_px and speed >= NOSE_MIN_SPEED:
                rapid = True
                break

    if not rapid:
        state["armed"] = False
        return False

    aspect = _bbox_aspect(kp)
    angle = _torso_angle(kp)
    lying = aspect >= ASPECT_FALL or (angle is not None and angle >= TORSO_ANGLE_FALL)
    if not lying:
        return False

    if state["armed"]:
        return False
    state["armed"] = True
    return True


def _can_emit_live_alert(t: float) -> bool:
    global _live_last_alert_t
    if _live_last_alert_t is None:
        return True
    return (t - _live_last_alert_t) >= LIVE_ALERT_COOLDOWN_SEC


def _mark_live_alert(t: float) -> None:
    global _live_last_alert_t
    _live_last_alert_t = t


def analyze_frame_with_keypoints(
    frame_array: np.ndarray,
) -> tuple[bool, list[list[float]]]:
    """
    실시간 웹캠 프레임 분석 — 여러 사람을 각각 추적·판정.
    누구라도 낙상하면 경보. keypoints는 화면용(우선 낙상자→가장 큰 사람).
    """
    global _last_live_status, _last_live_pose, _last_people_payload, _last_person_count

    if frame_array is None or frame_array.size == 0:
        return False, []

    frame_height = int(frame_array.shape[0])
    t = _session_time()
    results = _run_pose(frame_array, track=True)
    people = _extract_all_people(results[0]) if results else []
    judge = _get_multi_judge()

    people_map: dict[int, np.ndarray] = {}
    client_people: list[dict] = []
    for person in people:
        tid = int(person["track_id"])
        judge_kp = _keypoints_for_judge(person["xy"], person["conf"])
        people_map[tid] = judge_kp
        client_people.append(
            {
                "id": tid,
                "keypoints": _format_keypoints_for_client(person["xy"], person["conf"]),
                "area": person["area"],
            }
        )

    # 시작 1.5초: 기준선만 수집
    warming = t < 1.5
    multi = judge.update(people_map, t)

    people_status: list[dict] = []
    primary_keypoints: list[list[float]] = []
    backup_fall = False
    fall_edge = bool(multi.get("any_fall"))

    results_by_id = multi.get("results") or {}
    for person in client_people:
        tid = person["id"]
        ev_fall = results_by_id.get(tid)
        if ev_fall is None:
            status, pose = "정상", "-"
        else:
            ev, _fell = ev_fall
            status = str(ev.get("final", "정상"))
            pose = str(ev.get("pose", "-"))
        person["status"] = status
        person["pose"] = pose
        people_status.append(person)

        if not warming and tid in people_map:
            if _update_live_backup_for(tid, people_map[tid], frame_height, t):
                backup_fall = True

    # 사라진 대상의 보조 판정 상태 정리
    alive = set(people_map) | set(judge.judges)
    for tid in list(_backup_by_tid):
        if tid not in alive:
            _backup_by_tid.pop(tid, None)

    _last_person_count = len(people_status)
    _last_people_payload = people_status

    if warming:
        _last_live_status = f"준비 중 ({_last_person_count}명)"
        _last_live_pose = "-"
        if people_status:
            primary_keypoints = people_status[0]["keypoints"]
        return False, primary_keypoints

    primary_ev = multi.get("primary_event") or {}
    _last_live_status = str(primary_ev.get("final", "미검출" if not people_status else "정상"))
    _last_live_pose = str(primary_ev.get("pose", "-"))
    if _last_person_count > 1:
        _last_live_status = f"{_last_live_status} · {_last_person_count}명"

    # 화면 스켈레톤: 낙상자 우선, 없으면 가장 큰 사람
    fall_id = multi.get("fall_id")
    if fall_id is not None:
        for person in people_status:
            if person["id"] == fall_id:
                primary_keypoints = person["keypoints"]
                break
    if not primary_keypoints and people_status:
        primary_keypoints = people_status[0]["keypoints"]

    should_alert = False
    if not warming and fall_edge and _can_emit_live_alert(t):
        should_alert = True
        who = f"#{fall_id}" if fall_id is not None else ""
        _last_live_status = f"낙상 의심{who} · {_last_person_count}명"
    elif not warming and backup_fall and _can_emit_live_alert(t):
        should_alert = True
        _last_live_status = f"낙상 의심(상체) · {_last_person_count}명"

    if should_alert:
        _mark_live_alert(t)

    return should_alert, primary_keypoints


def analyze_frame_for_fall(frame_array: np.ndarray) -> bool:
    fall_detected, _ = analyze_frame_with_keypoints(frame_array)
    return fall_detected


def _format_timestamp(sec: Optional[float]) -> Optional[str]:
    if sec is None:
        return None
    total = max(0.0, float(sec))
    minutes = int(total // 60)
    seconds = total - minutes * 60
    if minutes > 0:
        return f"{minutes}분 {seconds:.1f}초 ({total:.1f}s)"
    return f"{seconds:.1f}초 ({total:.1f}s)"


def analyze_video_file(
    video_path: str | Path,
    target_fps: float = VIDEO_ANALYZE_FPS,
    resize: int = 960,
) -> dict:
    """동영상 파일 낙상 판정 (라이브와 별도 FallJudge)."""
    import cv2

    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"영상 파일을 찾을 수 없습니다: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없습니다: {path}")

    vfps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = (total_frames / vfps) if vfps > 0 and total_frames > 0 else 0.0
    step = max(1, round(vfps / target_fps))
    eff_fps = vfps / step

    model = _get_pose_model()
    multi = _make_multi_judge(eff_fps, live=False)
    id_assigner = _IdAssigner()

    frame_idx = -1
    analyzed = 0
    fall_frame: Optional[int] = None
    fall_time_sec: Optional[float] = None
    fall_candidate_sec: Optional[float] = None
    fall_end_sec: Optional[float] = None
    last_pose = "미검출"
    last_status = "정상"
    was_fallen = False
    fallen_ids: set[int] = set()

    try:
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

            t = frame_idx / vfps
            results = model.track(frame, persist=True, verbose=False, conf=BOX_CONF_MIN)
            people = _extract_all_people(
                results[0], assigner=id_assigner
            ) if results else []

            people_map = {
                int(p["track_id"]): _keypoints_for_judge(p["xy"], p["conf"])
                for p in people
            }
            multi_out = multi.update(people_map, t)
            primary = multi_out.get("primary_event") or {}
            analyzed += 1
            last_pose = str(primary.get("pose", "미검출"))
            last_status = str(primary.get("final", "정상"))

            if fall_candidate_sec is None and last_status in (
                "낙상 후보(확인 중)",
                "낙상 의심",
            ):
                fall_candidate_sec = round(t, 2)

            if multi_out.get("any_fall") and fall_frame is None:
                fall_frame = frame_idx
                fall_time_sec = round(t, 2)
                was_fallen = True
                if multi_out.get("fall_id") is not None:
                    fallen_ids.add(int(multi_out["fall_id"]))

            # 낙상으로 판정된 대상이 하나라도 fallen 상태면 유지
            for tid, (ev, _f) in (multi_out.get("results") or {}).items():
                j = multi.judges.get(tid)
                if j is not None and j.fallen:
                    fallen_ids.add(int(tid))
                    was_fallen = True
                    if fall_frame is None:
                        fall_frame = frame_idx
                        fall_time_sec = round(t, 2)

            if was_fallen and fall_end_sec is None:
                still_down = False
                for tid in fallen_ids:
                    j = multi.judges.get(tid)
                    if j is not None and j.fallen:
                        still_down = True
                        break
                if not still_down and last_status == "정상":
                    fall_end_sec = round(t, 2)
                    break
    finally:
        cap.release()

    if was_fallen and fall_end_sec is None and duration_sec > 0:
        fall_end_sec = round(duration_sec, 2)

    fall_span_label = None
    if fall_time_sec is not None:
        start = fall_candidate_sec if fall_candidate_sec is not None else fall_time_sec
        end = fall_end_sec if fall_end_sec is not None else fall_time_sec
        fall_span_label = f"{start:.1f}초 ~ {end:.1f}초"

    return {
        "fall_detected": fall_frame is not None,
        "fall_time_sec": fall_time_sec,
        "fall_time_label": _format_timestamp(fall_time_sec),
        "fall_candidate_sec": fall_candidate_sec,
        "fall_candidate_label": _format_timestamp(fall_candidate_sec),
        "fall_end_sec": fall_end_sec,
        "fall_end_label": _format_timestamp(fall_end_sec),
        "fall_span_label": fall_span_label,
        "fall_frame": fall_frame,
        "duration_sec": round(duration_sec, 2),
        "duration_label": _format_timestamp(duration_sec),
        "frames_analyzed": analyzed,
        "video_fps": round(vfps, 2),
        "last_pose": last_pose,
        "last_status": last_status,
        "filename": path.name,
    }
