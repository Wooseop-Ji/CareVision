#!/usr/bin/env python3
"""복약(알약+물) 판정 스모크 — 객체 검출은 모킹, 상태기계만 검사."""

from __future__ import annotations

import sys

import numpy as np


def main() -> int:
    print("=== medication pill+water smoke ===")
    import medication_detector as md
    import medication_objects as mo

    def fake_detect(_frame):
        return {
            "pills": [
                {
                    "label": "pill",
                    "kind": "pill",
                    "conf": 0.9,
                    "cx": 100,
                    "cy": 90,
                    "xyxy": [90, 80, 110, 100],
                    "area": 400,
                }
            ],
            "waters": [
                {
                    "label": "bottle",
                    "kind": "water",
                    "conf": 0.9,
                    "cx": 140,
                    "cy": 160,
                    "xyxy": [120, 100, 160, 220],
                    "area": 4800,
                }
            ],
            "pill": True,
            "water": True,
            "backend": "mock",
            "cached": False,
        }

    mo.detect_medication_objects = fake_detect  # type: ignore
    md.detect_medication_objects = fake_detect  # type: ignore
    md.apply_gesture_config(
        {"consume_window_s": 8.0, "hand_mouth_hold_s": 0.2, "cooldown_s": 5.0}
    )

    def kp_mouth():
        kp = [[0.0, 0.0] for _ in range(17)]
        kp[0] = [100.0, 80.0]
        kp[5] = [80.0, 120.0]
        kp[6] = [120.0, 120.0]
        kp[11] = [85.0, 220.0]
        kp[12] = [115.0, 220.0]
        kp[9] = [102.0, 85.0]
        return kp

    det = md.MedicationDetector()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    people = [{"id": 1, "keypoints": kp_mouth()}]
    t0 = 1000.0
    r1 = det.update(people, frame=frame, t=t0)
    print("see objects:", r1["phase"], "pill", r1["pill"], "water", r1["water"])
    r3 = det.update(people, frame=frame, t=t0 + 0.6)
    print(
        "after mouth:",
        r3["phase"],
        "pill_taken",
        r3["pill_taken"],
        "water_taken",
        r3["water_taken"],
        "confirmed",
        r3["confirmed"],
    )
    if not r3.get("confirmed"):
        r4 = det.update(people, frame=frame, t=t0 + 0.9)
        print("retry:", r4["phase"], r4["confirmed"], r4["pill_taken"], r4["water_taken"])
        if not r4.get("confirmed"):
            print("FAIL")
            return 2
    print("ALL OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
