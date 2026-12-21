"""
CareVision 메인 서버

FastAPI + WebSocket (관제) + SSE (보호자 앱 중계).
브라우저 웹캠 / Pi Camera Module 3 기기 모드 지원.
관제 UI는 fall_service(rpi_service) 레이아웃을 따릅니다.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import socket
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from device_config import hailo_hef_path, load_device_config, save_device_config
from fall_detector import (
    analyze_video_file,
    configure_live_runtime,
    get_live_status,
)
from hailo_pose import hailo_available
from medication_detector import (
    apply_gesture_config,
    get_medication_gesture_status,
    reset_medication_detector,
    update_medication_from_people,
)
from medication_service import (
    load_schedule,
    mark_skipped,
    mark_taken,
    poll_medication_alerts,
    public_status as medication_public_status,
    save_schedule,
    set_force_watch,
    try_confirm_from_camera,
)
from pi_camera import open_camera, probe_picamera2
from vision_analyzer import analyze_frame, reset_detection_state
from assistant import run_assistant
from assistant.config import load_assistant_config
from assistant.rag import reload_index as reload_assistant_rag
from assistant.sllm import sllm_status
from assistant.tools import bind_context as bind_assistant_context

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("carevision")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
INDEX_HTML = STATIC_DIR / "index.html"
GUARDIAN_HTML = STATIC_DIR / "guardian.html"
MEDICATION_HTML = STATIC_DIR / "medication.html"
OVERVIEW_HTML = STATIC_DIR / "CareVision_개요표.html"
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

app = FastAPI(title="CareVision", description="노인 돌봄 AI 실시간 모니터링 서버")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

EVENTS: list[dict[str, Any]] = []
SUBS: list[asyncio.Queue] = []
ENGINE_STATE = {
    "running": False,
    "started_at": None,
    "fps": 0.0,
    "frames": 0,
    "frames_t0": time.time(),
}
_missed_watch_task: Optional[asyncio.Task] = None


def publish(ev: dict[str, Any]) -> None:
    ev = dict(ev)
    ev.setdefault("ts", time.time())
    EVENTS.append(ev)
    if len(EVENTS) > 400:
        del EVENTS[:-300]
    for q in list(SUBS):
        try:
            q.put_nowait(ev)
        except Exception:
            pass


def publish_medication_missed(slots: list[dict[str, Any]]) -> None:
    for slot in slots:
        label = slot.get("label") or "약"
        publish(
            {
                "type": "medication_missed",
                "msg": f"{label}을(를) 드시지 않은 것 같습니다. 확인해 주세요.",
                "slot_id": slot.get("id"),
                "label": label,
                "time": slot.get("time"),
                "missed_at": slot.get("missed_at"),
                "medication": medication_public_status(get_medication_gesture_status()),
            }
        )
        logger.info("미복용 알림: %s", label)


def publish_medication_remind(slots: list[dict[str, Any]]) -> None:
    for slot in slots:
        label = slot.get("label") or "약"
        left = slot.get("minutes_left")
        left_txt = f"약 {int(left)}분" if left is not None else "곧"
        publish(
            {
                "type": "medication_remind",
                "msg": f"{label} 시간이 {left_txt} 남았습니다. 약을 드시는지 확인해 주세요.",
                "slot_id": slot.get("id"),
                "label": label,
                "time": slot.get("time"),
                "minutes_left": left,
                "medication": medication_public_status(get_medication_gesture_status()),
            }
        )
        logger.info("복약 리마인드: %s (%s)", label, left_txt)


async def medication_missed_watch_loop() -> None:
    while True:
        try:
            alerts = await asyncio.to_thread(poll_medication_alerts)
            remind = alerts.get("remind") or []
            missed = alerts.get("missed") or []
            if remind:
                publish_medication_remind(remind)
            if missed:
                publish_medication_missed(missed)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("복약 감시 오류")
        await asyncio.sleep(30)


@app.on_event("startup")
async def _startup_med_watch() -> None:
    global _missed_watch_task
    try:
        sch = load_schedule()
        apply_gesture_config(sch.get("gesture"))
        apply_gesture_config(sch.get("detection"))
    except Exception:
        pass

    def _assistant_mark_taken(slot_id: Optional[str] = None, source: str = "assistant") -> dict[str, Any]:
        sid = slot_id
        if not sid:
            st = medication_public_status(get_medication_gesture_status())
            cur = st.get("current_slot") or {}
            sid = cur.get("id")
        if not sid:
            return {"ok": False, "error": "no_slot"}
        return mark_taken(str(sid), method=source)

    bind_assistant_context(
        get_live_status=get_live_status,
        engine_state=ENGINE_STATE,
        events=lambda: EVENTS,
        medication_public_status=medication_public_status,
        get_medication_gesture_status=get_medication_gesture_status,
        load_schedule=load_schedule,
        mark_taken=_assistant_mark_taken,
        set_force_watch=set_force_watch,
    )
    try:
        n = reload_assistant_rag()
        logger.info("어시스턴트 RAG 인덱스: %s chunks", n)
    except Exception:
        logger.exception("어시스턴트 RAG 로드 실패")

    _missed_watch_task = asyncio.create_task(medication_missed_watch_loop())
    logger.info("복약 리마인드·미복용 감시 시작 (30초 주기)")


@app.on_event("shutdown")
async def _shutdown_med_watch() -> None:
    global _missed_watch_task
    if _missed_watch_task is not None:
        _missed_watch_task.cancel()
        try:
            await _missed_watch_task
        except asyncio.CancelledError:
            pass
        _missed_watch_task = None


def lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        try:
            return socket.gethostbyname(socket.gethostname())
        except Exception:
            return "127.0.0.1"
    finally:
        s.close()


def device_temp() -> Optional[float]:
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            return round(int(f.read().strip()) / 1000, 1)
    except Exception:
        return None


def _encode_preview_jpeg(frame: np.ndarray, width: int, quality: int) -> str:
    h, w = frame.shape[:2]
    if w > width > 0:
        scale = width / float(w)
        frame = cv2.resize(
            frame, (width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA
        )
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def apply_device_runtime(cfg: dict[str, Any]) -> None:
    configure_live_runtime(
        fps=float(cfg.get("fps") or 5.0),
        imgsz=int(cfg.get("imgsz") or 480),
        use_track=bool(cfg.get("use_track", False)),
        box_conf=float(cfg.get("box_conf") or 0.16),
        prefer_hailo=bool(cfg.get("prefer_hailo", True)),
        hailo_hef=hailo_hef_path(cfg),
    )


def note_fps() -> None:
    ENGINE_STATE["frames"] += 1
    now = time.time()
    dt = now - float(ENGINE_STATE["frames_t0"])
    if dt >= 1.0:
        ENGINE_STATE["fps"] = round(ENGINE_STATE["frames"] / dt, 1)
        ENGINE_STATE["frames"] = 0
        ENGINE_STATE["frames_t0"] = now


@app.get("/")
async def serve_index() -> FileResponse:
    return FileResponse(INDEX_HTML, media_type="text/html")


@app.get("/monitor")
async def serve_monitor() -> FileResponse:
    return FileResponse(INDEX_HTML, media_type="text/html")


@app.get("/guardian")
async def serve_guardian() -> FileResponse:
    if not GUARDIAN_HTML.is_file():
        raise HTTPException(status_code=404, detail="guardian.html 없음")
    return FileResponse(GUARDIAN_HTML, media_type="text/html")


@app.get("/medication")
async def serve_medication() -> FileResponse:
    if not MEDICATION_HTML.is_file():
        raise HTTPException(status_code=404, detail="medication.html 없음")
    return FileResponse(MEDICATION_HTML, media_type="text/html")


@app.get("/manifest.json")
async def serve_manifest() -> FileResponse:
    return FileResponse(STATIC_DIR / "manifest.json", media_type="application/manifest+json")


@app.get("/sw.js")
async def serve_sw() -> FileResponse:
    return FileResponse(STATIC_DIR / "sw.js", media_type="application/javascript")


@app.get("/overview")
async def serve_overview() -> FileResponse:
    if not OVERVIEW_HTML.is_file():
        raise HTTPException(status_code=404, detail="개요표 파일이 없습니다.")
    return FileResponse(
        OVERVIEW_HTML,
        media_type="text/html",
        filename="CareVision_개요표.html",
        content_disposition_type="inline",
    )


@app.get("/api/info")
async def api_info(request: Request) -> dict[str, Any]:
    cfg = load_device_config()
    host = request.headers.get("host") or f"{lan_ip()}:8000"
    scheme = "https" if request.url.scheme == "https" else "http"
    base = f"{scheme}://{host}"
    return {
        "monitor": f"{base}/monitor",
        "guardian": f"{base}/guardian",
        "medication": f"{base}/medication",
        "assistant": f"{base}/api/assistant/chat",
        "location": (cfg.get("hardware") or {}).get("location")
        or cfg.get("location")
        or "거실",
    }


@app.get("/api/qr.svg")
async def api_qr(request: Request) -> Response:
    info = await api_info(request)
    url = info["guardian"]
    try:
        import io

        import segno

        out = segno.make(url)
        buf = io.BytesIO()
        out.save(buf, kind="svg", scale=4)
        return Response(content=buf.getvalue(), media_type="image/svg+xml")
    except Exception:
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="200" height="200">'
            f'<rect width="200" height="200" fill="#fff"/>'
            f'<text x="100" y="100" text-anchor="middle" font-size="11" fill="#333">'
            f"QR 패키지 없음</text></svg>"
        )
        return Response(content=svg, media_type="image/svg+xml")


@app.get("/api/device")
async def device_info() -> dict[str, Any]:
    cfg = load_device_config()
    hef = hailo_hef_path(cfg)
    has_csi = probe_picamera2()
    prefer = str(cfg.get("mode") or "auto")
    if prefer == "auto":
        recommended = "device" if has_csi else "browser"
    else:
        recommended = prefer
    return {
        "recommended_mode": recommended,
        "has_picamera2": has_csi,
        "hailo_hef_present": hef.is_file(),
        "hailo_runtime": hailo_available(hef) if hef.is_file() else False,
        "config": cfg,
        "engine": {
            "running": ENGINE_STATE["running"],
            "fps": ENGINE_STATE["fps"],
            "uptime": (
                int(time.time() - ENGINE_STATE["started_at"])
                if ENGINE_STATE["started_at"]
                else 0
            ),
            "temp": device_temp(),
        },
    }


@app.get("/api/engine/status")
async def engine_status() -> dict[str, Any]:
    cfg = load_device_config()
    return {
        "running": ENGINE_STATE["running"],
        "fps": ENGINE_STATE["fps"],
        "uptime": (
            int(time.time() - ENGINE_STATE["started_at"])
            if ENGINE_STATE["started_at"]
            else 0
        ),
        "temp": device_temp(),
        "config": {
            "detect_sit_fall": bool(cfg.get("detect_sit_fall", False)),
            "privacy": bool(cfg.get("privacy", False)),
            "autostart": bool(cfg.get("autostart", False)),
        },
    }


@app.post("/api/config")
async def post_config(body: dict[str, Any]) -> dict[str, Any]:
    cfg = load_device_config()
    for key in ("detect_sit_fall", "privacy", "autostart", "fps", "imgsz", "location"):
        if key in body:
            cfg[key] = body[key]
    save_device_config(cfg)
    apply_device_runtime(cfg)
    return {"ok": True, "config": cfg}


@app.get("/api/history")
async def api_history() -> list[dict[str, Any]]:
    return EVENTS[-80:]


@app.get("/api/assistant/status")
async def api_assistant_status() -> dict[str, Any]:
    cfg = load_assistant_config()
    return {
        "enabled": bool(cfg.get("enabled", True)),
        "sllm": sllm_status(),
        "rag": {"knowledge_dir": (cfg.get("rag") or {}).get("knowledge_dir")},
        "harness": cfg.get("harness") or {},
    }


@app.post("/api/assistant/chat")
async def api_assistant_chat(request: Request, body: dict[str, Any]) -> dict[str, Any]:
    question = str(body.get("question") or body.get("q") or "").strip()
    history = body.get("history") if isinstance(body.get("history"), list) else None
    client = request.client.host if request.client else "default"
    result = await asyncio.to_thread(
        run_assistant, question, client_id=str(client), history=history
    )
    return result


@app.get("/api/medication/status")
async def api_medication_status() -> dict[str, Any]:
    return medication_public_status(get_medication_gesture_status())


@app.get("/api/medication/schedule")
async def api_medication_schedule() -> dict[str, Any]:
    return load_schedule()


@app.post("/api/medication/schedule")
async def api_medication_schedule_save(body: dict[str, Any]) -> dict[str, Any]:
    schedule = load_schedule()
    if "enabled" in body:
        schedule["enabled"] = bool(body["enabled"])
    if "remind_before_min" in body:
        try:
            schedule["remind_before_min"] = max(1, min(120, int(body["remind_before_min"])))
        except (TypeError, ValueError):
            pass
    if "force_watch" in body:
        schedule["force_watch"] = bool(body["force_watch"])
    if "gesture" in body and isinstance(body["gesture"], dict):
        gest = dict(schedule.get("gesture") or {})
        gest.update(body["gesture"])
        schedule["gesture"] = gest
        apply_gesture_config(gest)
    if "detection" in body and isinstance(body["detection"], dict):
        det = dict(schedule.get("detection") or {})
        det.update(body["detection"])
        schedule["detection"] = det
        apply_gesture_config(det)
    if "slots" in body and isinstance(body["slots"], list):
        schedule["slots"] = body["slots"]
    save_schedule(schedule)
    return {"ok": True, "schedule": load_schedule(), "status": medication_public_status()}


@app.post("/api/medication/force-watch")
async def api_medication_force_watch(body: dict[str, Any]) -> dict[str, Any]:
    enabled = bool(body.get("enabled", True))
    return set_force_watch(enabled)


@app.post("/api/medication/taken")
async def api_medication_taken(body: dict[str, Any]) -> dict[str, Any]:
    slot_id = str(body.get("slot_id") or "")
    if not slot_id:
        raise HTTPException(status_code=400, detail="slot_id 필요")
    method = str(body.get("method") or "manual")
    return mark_taken(slot_id, method=method)


@app.post("/api/medication/skip")
async def api_medication_skip(body: dict[str, Any]) -> dict[str, Any]:
    slot_id = str(body.get("slot_id") or "")
    if not slot_id:
        raise HTTPException(status_code=400, detail="slot_id 필요")
    return mark_skipped(slot_id)


@app.get("/api/stream")
async def api_stream():
    q: asyncio.Queue = asyncio.Queue(maxsize=32)
    SUBS.append(q)

    async def gen():
        try:
            yield f"data: {json.dumps({'type': 'hello'})}\n\n"
            while True:
                ev = await q.get()
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
        finally:
            if q in SUBS:
                SUBS.remove(q)

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.post("/api/analyze-video")
async def analyze_video_endpoint(file: UploadFile = File(...)) -> dict[str, Any]:
    suffix = Path(file.filename or "video.mp4").suffix.lower()
    if suffix not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"지원하지 않는 형식입니다. 허용: {', '.join(sorted(ALLOWED_VIDEO_EXTENSIONS))}",
        )

    import uuid

    temp_name = f"{uuid.uuid4().hex}{suffix}"
    temp_path = UPLOAD_DIR / temp_name

    try:
        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="빈 파일입니다.")
        temp_path.write_bytes(contents)
        result = await asyncio.to_thread(analyze_video_file, str(temp_path))
        return result
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("동영상 분석 실패: %s", exc)
        raise HTTPException(status_code=500, detail=f"분석 실패: {exc}") from exc
    finally:
        try:
            if temp_path.exists():
                temp_path.unlink()
        except OSError:
            pass


def decode_base64_image(image_b64: str) -> Optional[np.ndarray]:
    if not image_b64 or not isinstance(image_b64, str):
        return None
    try:
        if "," in image_b64:
            image_b64 = image_b64.split(",", 1)[1]
        image_bytes = base64.b64decode(image_b64, validate=True)
        if not image_bytes:
            return None
        buffer = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            return None
        return frame
    except (binascii.Error, ValueError, TypeError):
        return None
    except Exception as exc:
        logger.warning("이미지 디코딩 오류: %s", exc)
        return None


def _run_frame_pipeline(
    frame: np.ndarray,
    med_frame: Optional[np.ndarray],
) -> tuple[bool, list[list[float]], dict[str, Any], dict[str, Any], Optional[dict[str, Any]]]:
    """Pose + medication in one worker thread (less asyncio hop overhead)."""
    fall_detected, keypoints_list = analyze_frame(frame)
    live = get_live_status()
    people = live.get("people") or []
    gesture = update_medication_from_people(people, None, med_frame)
    med_confirm = try_confirm_from_camera(gesture)
    return fall_detected, keypoints_list, live, gesture, med_confirm


async def send_analysis(
    websocket: WebSocket,
    frame: np.ndarray,
    *,
    include_preview: bool = False,
    cfg: Optional[dict[str, Any]] = None,
    med_frame: Optional[np.ndarray] = None,
    run_med_objects: bool = True,
) -> None:
    # run_med_objects=False → 알약 YOLO 생략(제스처·object memory만)
    use_med = frame if run_med_objects else None
    if med_frame is not None:
        use_med = med_frame

    fall_detected, keypoints_list, live, gesture, med_confirm = await asyncio.to_thread(
        _run_frame_pipeline, frame, use_med
    )
    metrics = live.get("metrics") or {}
    note_fps()

    people = live.get("people") or []
    med_status = medication_public_status(gesture)

    payload: dict[str, Any] = {
        "type": "frame",
        "fall_detected": fall_detected,
        "keypoints": keypoints_list,
        "people": people,
        "subjects": [
            {
                "id": p.get("id"),
                "pose": p.get("pose"),
                "final": p.get("final") or p.get("status"),
                "hip_pct": p.get("hip_pct"),
                "angle": p.get("angle"),
            }
            for p in people
        ],
        "person_count": live.get("person_count") or 0,
        "status": live.get("status"),
        "pose": metrics.get("pose") or live.get("pose"),
        "final": metrics.get("final") or live.get("status"),
        "angle": metrics.get("angle"),
        "aspect": metrics.get("aspect"),
        "hip_pct": metrics.get("hip_pct"),
        "image_width": int(frame.shape[1]),
        "image_height": int(frame.shape[0]),
        "source": "device" if include_preview else "browser",
        "fps": ENGINE_STATE["fps"],
        "medication": med_status,
        "medication_gesture": gesture,
    }

    privacy = bool((cfg or {}).get("privacy", False))
    if include_preview and cfg is not None and not privacy:
        preview = await asyncio.to_thread(
            _encode_preview_jpeg,
            frame,
            int(cfg.get("preview_width") or 480),
            int(cfg.get("jpeg_quality") or 60),
        )
        if preview:
            payload["preview"] = preview
            payload["img"] = preview

    await websocket.send_json(payload)
    pub = {k: v for k, v in payload.items() if k not in ("keypoints", "people")}
    publish(pub)

    if fall_detected:
        logger.info("낙상 감지")
        publish(
            {
                "type": "fall",
                "msg": "낙상 의심 확정 — 보호 대상 상태를 확인해 주세요.",
                "img": payload.get("img"),
            }
        )

    if med_confirm and not med_confirm.get("already"):
        label = med_confirm.get("label") or "약"
        logger.info("복약 확인(카메라): %s", label)
        publish(
            {
                "type": "medication",
                "msg": f"{label} 복약을 카메라로 확인했습니다.",
                "slot_id": med_confirm.get("slot_id"),
                "medication": med_confirm.get("state") or med_status,
            }
        )


async def process_frame_message(websocket: WebSocket, message: dict[str, Any]) -> None:
    image_b64 = message.get("image")
    if not image_b64:
        return
    frame = decode_base64_image(image_b64)
    if frame is None:
        return
    try:
        await send_analysis(websocket, frame, include_preview=False, cfg=load_device_config())
    except Exception as exc:
        logger.exception("낙상 분석 오류: %s", exc)


async def device_capture_loop(websocket: WebSocket, stop_event: asyncio.Event) -> None:
    cfg = load_device_config()
    apply_device_runtime(cfg)
    reset_detection_state()
    reset_medication_detector()
    ENGINE_STATE["running"] = True
    ENGINE_STATE["started_at"] = time.time()

    try:
        read, close, srcname = await asyncio.to_thread(
            open_camera,
            str(cfg.get("camera") or "auto"),
            int(cfg.get("camera_width") or 640),
            int(cfg.get("camera_height") or 480),
            0,
        )
    except Exception as exc:
        ENGINE_STATE["running"] = False
        ENGINE_STATE["started_at"] = None
        logger.exception("기기 카메라 열기 실패: %s", exc)
        await websocket.send_json({"type": "error", "message": f"카메라 열기 실패: {exc}"})
        return

    fps = max(1.0, float(cfg.get("fps") or 6.0))
    period = 1.0 / fps
    preview_every_n = max(1, int(cfg.get("preview_every_n") or 1))
    med_frame_every_n = max(1, int(cfg.get("med_frame_every_n") or 1))
    frame_i = 0
    logger.info(
        "기기 카메라 시작 — %s target_fps=%.1f preview_every=%d med_every=%d",
        srcname,
        fps,
        preview_every_n,
        med_frame_every_n,
    )
    await websocket.send_json(
        {"type": "device_started", "source": srcname, "fps": fps, "imgsz": cfg.get("imgsz")}
    )

    try:
        while not stop_event.is_set():
            loop_start = asyncio.get_event_loop().time()
            frame = await asyncio.to_thread(read)
            if frame is None:
                await asyncio.sleep(0.05)
                continue
            try:
                frame_i += 1
                # 설정 파일 I/O는 매 프레임 하지 않음
                if frame_i % 30 == 0:
                    cfg = load_device_config()
                    apply_device_runtime(cfg)
                    fps = max(1.0, float(cfg.get("fps") or fps))
                    period = 1.0 / fps
                    preview_every_n = max(1, int(cfg.get("preview_every_n") or 1))
                    med_frame_every_n = max(1, int(cfg.get("med_frame_every_n") or 1))
                do_preview = frame_i % preview_every_n == 0
                do_med = frame_i % med_frame_every_n == 0
                await send_analysis(
                    websocket,
                    frame,
                    include_preview=do_preview,
                    cfg=cfg,
                    run_med_objects=do_med,
                )
            except Exception as exc:
                logger.exception("기기 프레임 분석 실패: %s", exc)
                break
            elapsed = asyncio.get_event_loop().time() - loop_start
            if elapsed < period:
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=period - elapsed)
                except asyncio.TimeoutError:
                    pass
    finally:
        try:
            await asyncio.to_thread(close)
        except Exception:
            pass
        ENGINE_STATE["running"] = False
        ENGINE_STATE["started_at"] = None
        logger.info("기기 카메라 루프 종료")


async def handle_client_message(
    websocket: WebSocket,
    raw_data: str,
    *,
    device_task: Optional[asyncio.Task],
    stop_event: asyncio.Event,
) -> Optional[asyncio.Task]:
    try:
        message = json.loads(raw_data)
    except json.JSONDecodeError:
        return device_task
    if not isinstance(message, dict):
        return device_task

    msg_type = message.get("type")

    if msg_type == "frame":
        if device_task is not None and not device_task.done():
            return device_task
        await process_frame_message(websocket, message)
        return device_task

    if msg_type == "device_start":
        if device_task is not None and not device_task.done():
            return device_task
        stop_event.clear()
        apply_device_runtime(load_device_config())
        return asyncio.create_task(device_capture_loop(websocket, stop_event))

    if msg_type == "device_stop":
        stop_event.set()
        if device_task is not None and not device_task.done():
            try:
                await asyncio.wait_for(device_task, timeout=5.0)
            except Exception:
                device_task.cancel()
        return None

    if msg_type == "device_restart":
        stop_event.set()
        if device_task is not None and not device_task.done():
            try:
                await asyncio.wait_for(device_task, timeout=5.0)
            except Exception:
                device_task.cancel()
        stop_event.clear()
        apply_device_runtime(load_device_config())
        return asyncio.create_task(device_capture_loop(websocket, stop_event))

    return device_task


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    client = websocket.client
    client_addr = f"{client.host}:{client.port}" if client else "unknown"
    await websocket.accept()
    cfg = load_device_config()
    apply_device_runtime(cfg)
    reset_detection_state()
    reset_medication_detector()
    logger.info("WebSocket 연결 — %s", client_addr)

    stop_event = asyncio.Event()
    device_task: Optional[asyncio.Task] = None
    try:
        while True:
            try:
                raw_data = await websocket.receive_text()
            except WebSocketDisconnect:
                break
            except RuntimeError:
                break
            device_task = await handle_client_message(
                websocket, raw_data, device_task=device_task, stop_event=stop_event
            )
    except asyncio.CancelledError:
        pass
    finally:
        stop_event.set()
        if device_task is not None and not device_task.done():
            device_task.cancel()
            try:
                await device_task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass
        logger.info("WebSocket 종료 — %s", client_addr)


if __name__ == "__main__":
    import uvicorn

    cfg = load_device_config()
    apply_device_runtime(cfg)
    logger.info(
        "CareVision 시작 — fps=%.1f imgsz=%s camera=%s",
        float(cfg.get("fps") or 6),
        cfg.get("imgsz"),
        cfg.get("camera"),
    )
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
