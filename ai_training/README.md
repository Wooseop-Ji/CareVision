# CareVision — AI Hub 경구약제 YOLO 학습

AI Hub **「약품식별 인공지능 개발을 위한 경구약제 이미지」** (dataSetSn=576)  
소량(TS_1/TL_1 등)부터 YOLOv8 알약 검출 모델을 학습합니다.

## 1. 준비

```powershell
cd C:\CareVision\ai_training
python -m pip install -r requirements-train.txt
```

AI Hub에서 데이터 신청·다운로드 후 `data/raw/` 에 압축 해제.

## 2. YOLO 변환 (소량부터)

**TS_1 + TL_1 만, 최대 500장:**

```powershell
python prepare_aihub.py --series 1 --max-images 500
```

**여러 시리즈:**

```powershell
python prepare_aihub.py --series 1 3 4 --max-images 2000
```

**약 종류별 다중 클래스 (고급):**

```powershell
python prepare_aihub.py --series 1 --multi-class
```

출력: `data/yolo/images/{train,val}`, `data/yolo/labels/{train,val}`, `data/yolo/pill.yaml`

## 2b. 공개 알약 + AI Hub 병합 (권장)

```powershell
python prepare_open_pills.py
python train_yolo.py --data data/yolo_combined/pill.yaml --model ../models/pill_yolov8n.pt --epochs 40 --device cpu --batch 4 --name pill_combined_v1 --export-best
```

- Ultralytics medical-pills (115장) + 기존 AI Hub YOLO 변환분 병합
- 결과는 `models/pill_yolov8n.pt` 로보내 `medication_objects.py`가 자동 로드


```powershell
python train_yolo.py --epochs 50 --model yolov8n.pt --batch 16
```

GPU 없으면:

```powershell
python train_yolo.py --epochs 30 --device cpu --batch 4
```

CareVision `models/` 로 best 복사:

```powershell
python train_yolo.py --epochs 50 --export-best
```

→ `C:\CareVision\models\pill_yolov8n.pt`

## 4. 추론 테스트

```powershell
python predict_sample.py --weights runs\pill_*\weights\best.pt --source test.jpg --save
python predict_sample.py --source 0
```

## 5. CareVision 연동 (다음 단계)

학습된 `pill_yolov8n.pt`를 `medication_objects.py`에서 로드하도록 바꾸면  
COCO 대신 **AI Hub 학습 알약 모델**을 쓸 수 있습니다.

## 폴더 구조

```
ai_training/
  prepare_aihub.py      # AI Hub → YOLO 변환
  train_yolo.py         # YOLOv8 학습
  predict_sample.py     # 추론 테스트
  aihub_to_yolo.py      # 변환 라이브러리
  data/raw/             # AI Hub 원본 (git 제외)
  data/yolo/            # 변환 결과 (git 제외)
  runs/                 # 학습 결과 (git 제외)
```

## AI Hub 원본 폴더 예시

```
data/raw/
  Training/
    원천데이터/TS_1/*.png
    라벨링데이터/TL_1/*.json
```

TS/TL 번호가 다르면 `--series` 로 지정하세요.

## 참고

- CareVision 복용 **여부** 판정은 pose(손→입) + 이 알약 모델을 함께 씁니다.
- 전체 5000종 학습은 PC GPU·시간이 많이 필요 → **소량 → Pi 거실 fine-tune** 순 권장.
- AI Hub 이용약관·출처 표기 준수.

데이터셋: https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=576
