# CareVision 복약 확인

복약 모듈은 스케줄 시간과 카메라 제스처(손→입) 및 알약/물 객체 검출을 결합합니다.

## 스케줄
- `medication_schedule.json`의 slots(아침/점심/저녁 등)로 복약 창을 관리합니다.
- `remind_before_min` 분 전에 리마인드, 창이 지나면 미복용 알림을 보냅니다.
- 테스트용으로 `force_watch` / `test_mode`를 켤 수 있습니다.

## 카메라 확인
- 알약 모델: `models/pill_yolov8n.pt` (있으면 우선), 물은 COCO bottle/cup.
- 손→입 동작과 객체 기억이 맞으면 복용 완료로 기록합니다.
- `require_both: false`면 제스처만으로도 확인될 수 있습니다(데모용).

## 보호자 팁
- 미복용 알림 → 전화 확인 → 필요 시 `/medication`에서 수동 복용/건너뛰기.
- 약은 임의로 증감하지 말고 처방·약사 안내를 따르세요.
