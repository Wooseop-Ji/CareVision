# CareVision 운영

## URL
- 모니터: `/` 또는 `/monitor`
- 보호자: `/guardian`
- 복약: `/medication`
- 어시스턴트 API: `POST /api/assistant/chat`

## 기기 모드
- `device_config.json`에서 `mode: device`, `camera: picamera2`, `prefer_hailo: true`.
- 시작: `bash start_pi_device.sh` (포트 8000).
- 배포(PC): `.\deploy_to_pi.ps1 -PiHost pi@HOST`

## 어시스턴트 (Agent / RAG / sLLM / Harness)
- Agent: 낙상·복약 상태 도구를 호출해 답합니다.
- RAG: `knowledge/` 문서를 검색해 근거를 붙입니다.
- sLLM: 기본은 Ollama(`qwen2.5:1.5b` 등). 없으면 규칙 기반 폴백.
- Harness: 도구 허용 목록, 스텝 상한, 분당 요청 제한, 감사 로그.

## 주의
- Pi에서 비전과 동시에 큰 LLM을 돌리면 발열·프레임 저하가 납니다.
- 가능하면 Ollama는 PC/다른 기기에서 돌리고 `base_url`만 맞추세요.
