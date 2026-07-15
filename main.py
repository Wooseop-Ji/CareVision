"""
CareVision 메인 서버

FastAPI + WebSocket으로 프론트엔드와 통신하며
실시간 영상 프레임 낙상 감지를 수행합니다.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from vision_analyzer import analyze_frame, reset_detection_state
from fall_detector import analyze_video_file, get_live_status

# 오디오 분석은 추후 활성화 예정 (구조만 준비)
# from audio_analyzer import analyze_audio_for_scream

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("carevision")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
INDEX_HTML = STATIC_DIR / "index.html"
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

app = FastAPI(title="CareVision", description="노인 돌봄 AI 실시간 모니터링 서버")


@app.get("/")
async def serve_index() -> FileResponse:
    """루트 경로에서 프론트엔드 HTML을 서빙합니다."""
    return FileResponse(INDEX_HTML, media_type="text/html")


@app.post("/api/analyze-video")
async def analyze_video_endpoint(file: UploadFile = File(...)) -> dict[str, Any]:
    """
    업로드된 동영상에서 낙상 여부를 판정합니다.

    Returns:
        fall_detected, fall_time_sec, duration_sec, last_pose, last_status 등
    """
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

        logger.info("동영상 분석 시작: %s (%d bytes)", file.filename, len(contents))
        result = await asyncio.to_thread(analyze_video_file, str(temp_path))

        if result["fall_detected"]:
            logger.info(
                "동영상 낙상 감지 — %s @ %s (구간 %s)",
                file.filename,
                result.get("fall_time_label") or result.get("fall_time_sec"),
                result.get("fall_span_label"),
            )
        else:
            logger.info("동영상 낙상 미감지 — %s", file.filename)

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
    """
    Base64 JPEG 문자열을 OpenCV가 읽을 수 있는 BGR NumPy 배열로 디코딩합니다.

    Args:
        image_b64: 순수 Base64 문자열 또는 data URL 형식 문자열.

    Returns:
        디코딩 성공 시 (H, W, 3) uint8 배열, 실패 시 None.
    """
    if not image_b64 or not isinstance(image_b64, str):
        return None

    try:
        # data:image/jpeg;base64, 접두사가 포함된 경우 제거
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

    except (binascii.Error, ValueError, TypeError) as exc:
        logger.debug("Base64 이미지 디코딩 실패: %s", exc)
        return None
    except Exception as exc:
        logger.warning("이미지 디코딩 중 예기치 않은 오류: %s", exc)
        return None


async def process_frame_message(websocket: WebSocket, message: dict[str, Any]) -> None:
    """
    프레임 메시지를 디코딩하고 낙상 분석 후 결과를 클라이언트에 전송합니다.
    """
    image_b64 = message.get("image")
    if not image_b64:
        logger.debug("프레임 메시지에 image 필드가 없습니다.")
        return

    frame = decode_base64_image(image_b64)
    if frame is None:
        logger.debug("프레임 디코딩 결과가 비어 있습니다.")
        return

    try:
        # YOLO 추론은 CPU 바운드 작업이므로 이벤트 루프를 막지 않도록 별도 스레드에서 실행
        fall_detected, keypoints_list = await asyncio.to_thread(
            analyze_frame, frame
        )
    except Exception as exc:
        logger.exception("낙상 분석 중 오류 발생: %s", exc)
        return

    if fall_detected:
        logger.info("낙상 감지 — 클라이언트에 알림 전송")

    live = get_live_status()
    await websocket.send_json({
        "fall_detected": fall_detected,
        "keypoints": keypoints_list,
        "people": live.get("people") or [],
        "person_count": live.get("person_count") or 0,
        "status": live.get("status"),
        "pose": live.get("pose"),
        "image_width": int(frame.shape[1]),
        "image_height": int(frame.shape[0]),
    })


# async def process_audio_message(websocket: WebSocket, message: dict[str, Any]) -> None:
#     """
#     [추후 활성화] 오디오 청크 메시지를 디코딩하고 비명·충격음 분석을 수행합니다.
#     """
#     audio_b64 = message.get("audio")
#     if not audio_b64:
#         return
#
#     try:
#         if "," in audio_b64:
#             audio_b64 = audio_b64.split(",", 1)[1]
#
#         raw_bytes = base64.b64decode(audio_b64)
#         audio_chunk = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
#         sample_rate = int(message.get("sr", 16000))
#
#         scream_detected, max_rms = await asyncio.to_thread(
#             analyze_audio_for_scream, audio_chunk, sample_rate
#         )
#
#         if scream_detected:
#             logger.info("비명/충격음 감지 (max_rms=%.4f)", max_rms)
#             await websocket.send_json({"scream_detected": True})
#
#     except Exception as exc:
#         logger.exception("오디오 분석 중 오류 발생: %s", exc)


async def handle_client_message(websocket: WebSocket, raw_data: str) -> None:
    """수신된 WebSocket 텍스트 메시지를 파싱하고 유형별로 분기 처리합니다."""
    try:
        message = json.loads(raw_data)
    except json.JSONDecodeError:
        logger.debug("JSON 파싱 불가 메시지 수신 — 무시")
        return

    if not isinstance(message, dict):
        logger.debug("dict가 아닌 메시지 수신 — 무시")
        return

    msg_type = message.get("type")

    if msg_type == "frame":
        await process_frame_message(websocket, message)
    # elif msg_type == "audio":
    #     await process_audio_message(websocket, message)
    else:
        logger.debug("알 수 없는 메시지 type: %s", msg_type)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    """
    프론트엔드 WebSocket 연결을 수락하고 실시간 프레임 분석을 수행합니다.
    """
    client = websocket.client
    client_addr = f"{client.host}:{client.port}" if client else "unknown"

    await websocket.accept()
    reset_detection_state()
    logger.info("WebSocket 연결됨 — client=%s (판정 상태 초기화)", client_addr)

    try:
        while True:
            try:
                raw_data = await websocket.receive_text()
            except WebSocketDisconnect:
                logger.info("WebSocket 연결 해제 — client=%s", client_addr)
                break
            except RuntimeError as exc:
                # 연결이 이미 닫힌 상태에서 receive 시도한 경우
                logger.info("WebSocket 수신 중단 (%s) — client=%s", exc, client_addr)
                break

            await handle_client_message(websocket, raw_data)

    except WebSocketDisconnect:
        logger.info("WebSocketDisconnect — client=%s", client_addr)

    except Exception as exc:
        logger.exception("WebSocket 처리 중 예기치 않은 오류 — client=%s: %s", client_addr, exc)
        try:
            await websocket.close(code=1011, reason="Internal server error")
        except Exception:
            pass

    finally:
        logger.info("WebSocket 세션 종료 — client=%s", client_addr)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
