"""
Pi Camera Module 3 (picamera2) / USB 웹캠 캡처.
fall_service fall_engine.open_source 를 CareVision용으로 이식.
"""

from __future__ import annotations

import sys
import time
from typing import Callable, Optional, Tuple

ReadFn = Callable[[], Optional[object]]
CloseFn = Callable[[], None]


def probe_picamera2() -> bool:
    try:
        from picamera2 import Picamera2  # noqa: F401

        return True
    except Exception:
        return False


def _safe_close_picam(cam) -> None:
    try:
        cam.stop()
    except Exception:
        pass
    try:
        cam.close()
    except Exception:
        pass


def _open_picamera2(width: int, height: int) -> Tuple[ReadFn, CloseFn, str]:
    from picamera2 import Picamera2

    last_err: Optional[BaseException] = None
    for attempt in range(3):
        cam = Picamera2()
        try:
            # video 구성 + buffer 여유 → CFE queue I/O error 완화
            try:
                cfg = cam.create_video_configuration(
                    main={"size": (int(width), int(height)), "format": "RGB888"},
                    buffer_count=4,
                )
            except TypeError:
                cfg = cam.create_preview_configuration(
                    main={"size": (int(width), int(height)), "format": "RGB888"},
                    buffer_count=4,
                )
            cam.configure(cfg)
            cam.start()
            time.sleep(0.5 if attempt == 0 else 1.0)

            # 첫 프레임으로 파이프라인 검증
            rgb = cam.capture_array("main")
            if rgb is None or getattr(rgb, "size", 0) == 0:
                raise RuntimeError("빈 프레임")

            def read(_cam=cam):
                try:
                    frame = _cam.capture_array("main")
                    if frame is None:
                        return None
                    return frame[:, :, ::-1].copy()
                except Exception:
                    return None

            def close(_cam=cam):
                _safe_close_picam(_cam)

            return read, close, f"picamera2({width}x{height})"
        except Exception as exc:
            last_err = exc
            _safe_close_picam(cam)
            time.sleep(0.8)

    raise RuntimeError(
        f"picamera2 열기 실패(재시도 3회). "
        f"다른 카메라 프로세스(chemieye/rpicam)를 종료하거나 Pi를 재부팅하세요. "
        f"원인: {last_err}"
    )


def open_camera(
    source: str = "auto",
    width: int = 640,
    height: int = 480,
    webcam_index: int = 0,
) -> Tuple[ReadFn, CloseFn, str]:
    """
    Returns (read_fn, close_fn, source_name).
    read_fn() -> BGR ndarray or None.
    """
    src = source
    if src == "auto":
        src = "picamera2" if probe_picamera2() else "webcam"

    if src == "picamera2":
        return _open_picamera2(width, height)

    import cv2

    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else 0
    cap = cv2.VideoCapture(int(webcam_index), backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
    if not cap.isOpened():
        raise RuntimeError(f"카메라 열기 실패 (source={src}, index={webcam_index})")

    def read():
        ok, frame = cap.read()
        return frame if ok else None

    return read, cap.release, f"webcam[{webcam_index}]({width}x{height})"
