# NSFW 비디오 필터링 시스템

이 프로젝트는 비디오 파일에서 NSFW(Not Safe For Work) 콘텐츠를 자동으로 탐지하고 필터링하는 시스템입니다.

## 🎯 프로젝트 개요

### 주요 기능
- **2단계 탐지 파이프라인**: 분류 → 탐지로 정확도 향상
- **실시간 처리**: FFmpeg을 사용한 효율적인 프레임 추출
- **스마트 필터링**: 노이즈 제거 및 스무딩을 통한 오탐 감소
- **다양한 의사결정**: clean, review, block 세 가지 레벨의 결과 제공

### 기술 스택
- **Python 3.8+**: 메인 프로그래밍 언어
- **OpenNSFW2**: Yahoo의 NSFW 분류 모델
- **NudeNet**: 성적 콘텐츠 객체 탐지 모델
- **FFmpeg**: 비디오 처리 및 프레임 추출
- **PIL/Pillow**: 이미지 처리 및 시각화
- **CLIP**: OpenAI의 멀티모달 모델 (선택적)

## 📁 프로젝트 구조

```
backend/
├── models/                    # AI 모델 관련 모듈
│   ├── classifier_opennsfw.py # OpenNSFW2 분류기
│   ├── classifier_clip_head.py# CLIP 기반 분류기 (선택)
│   └── detector_nudenet.py   # NudeNet 객체 탐지기
├── utils/                     # 유틸리티 모듈
│   ├── ffmpeg_io.py          # FFmpeg 비디오 처리
│   ├── smoothing.py          # 시계열 데이터 스무딩
│   └── viz.py               # 시각화 도구
├── pipeline.py               # 메인 파이프라인
├── cli.py                   # 명령줄 인터페이스
├── run.sh                   # 서버 실행 스크립트
├── pyproject.toml           # 프로젝트 설정 및 의존성
└── README.md               # 프로젝트 문서
```

## 🚀 설치 및 실행

### 1. 시스템 요구사항
- Python 3.8 이상
- FFmpeg 설치
  ```bash
  # macOS
  brew install ffmpeg
  
  # Ubuntu/Debian
  sudo apt update && sudo apt install ffmpeg
  
  # Windows
  # https://ffmpeg.org/download.html 에서 다운로드
  ```

### 2. 프로젝트 설정
```bash
# 저장소 클론
git clone <repository-url>
cd video-filter/backend

# 가상환경 생성 및 의존성 설치
uv sync

# 또는 pip 사용
pip install -r requirements.txt
```

### 3. 실행
```bash
# CLI로 직접 실행
python cli.py

# 또는 서버 모드로 실행
./run.sh
```

## 🔧 사용 방법

### 기본 사용법
```python
from pipeline import run

# 비디오 파일 분석
result = run("video.mp4")

# 결과 확인
print(f"결정: {result['decision']}")
print(f"문제 구간: {result['segments']}")
```

### CLI 사용법
```bash
# 기본 비디오 파일 분석
python cli.py

# 특정 비디오 파일 분석
python -c "from cli import main; main('your_video.mp4')"
```

## 📊 파이프라인 동작 원리

### 1단계: 프레임 추출
- FFmpeg을 사용하여 비디오에서 2FPS로 프레임 추출
- 임시 디렉토리에 JPEG 형태로 저장

### 2단계: NSFW 분류
- OpenNSFW2 모델로 각 프레임의 NSFW 확률 예측
- porn, sexy, hentai 중 최대값을 점수로 사용

### 3단계: 의심 구간 식별
- 임계값(0.7) 이상의 프레임들을 마킹
- 연속된 구간을 시간 세그먼트로 변환
- 노이즈 제거를 위한 최소 길이 조건 적용

### 4단계: 객체 탐지
- 의심 구간의 프레임에서만 NudeNet 객체 탐지 수행
- 바운딩 박스와 신뢰도 점수 제공

### 5단계: 최종 의사결정
- 탐지 결과를 바탕으로 최종 구간 결정
- 구간 길이에 따른 의사결정:
  - clean: 문제 없음
  - review: 짧은 문제 구간 (1초 미만)
  - block: 긴 문제 구간 (1초 이상)

## ⚙️ 설정 옵션

### 파이프라인 설정 (pipeline.py)
```python
FPS = 2                    # 프레임 추출 FPS
NSFW_T = 0.7              # NSFW 분류 임계값
K_CONSEC = 4              # 최소 연속 프레임 수
MIN_SEC = 2.0             # 최소 세그먼트 길이 (초)
```

### 탐지기 설정
```python
# NudeNet 탐지기
det = NudeBoxes(score_th=0.6)  # 신뢰도 임계값

# OpenNSFW2 분류기
clf = OpenNSFW2()  # 기본 설정 사용
```

## 🎨 시각화 도구

### 바운딩 박스 그리기
```python
from utils.viz import overlay_boxes

# 탐지된 객체에 바운딩 박스 그리기
overlay_boxes('input.jpg', boxes, 'output.jpg')
```

### 블러 처리
```python
from utils.viz import blur_regions

# 탐지된 영역에 블러 효과 적용
blur_regions('input.jpg', boxes, 'blurred.jpg')
```

## 🔍 모델 정보

### OpenNSFW2
- **개발사**: Yahoo
- **아키텍처**: ResNet 기반
- **출력**: 5개 클래스 (porn, sexy, hentai, neutral, drawings)
- **특징**: 빠른 추론, 높은 정확도

### NudeNet
- **기반**: YOLO 아키텍처
- **출력**: 8개 카테고리 (FACE_F, BREAST_F, GENITALIA_F 등)
- **특징**: 바운딩 박스 제공, 세밀한 객체 탐지

### CLIP (선택적)
- **개발사**: OpenAI
- **아키텍처**: Vision Transformer
- **특징**: 멀티모달 학습, 강력한 특징 표현

## 📈 성능 최적화

### 처리 속도 향상
- GPU 사용 시 CLIP 모델 성능 대폭 향상
- 배치 처리로 메모리 효율성 증대
- FFmpeg 하드웨어 가속 활용

### 정확도 향상
- 2단계 파이프라인으로 오탐 감소
- 스무딩 알고리즘으로 노이즈 제거
- 임계값 조정으로 민감도 조절

## 🛠️ 개발 및 확장

### 새로운 모델 추가
```python
# 새로운 분류기 구현
class CustomClassifier:
    def __init__(self):
        # 모델 초기화
        pass
    
    def predict(self, frame_paths):
        # 예측 로직 구현
        return probabilities
```

### 의사결정 정책 수정
```python
# pipeline.py의 의사결정 로직 수정
if final_segs:
    # 커스텀 로직 추가
    decision = custom_decision_logic(final_segs)
```

## 🐛 문제 해결

### 일반적인 오류
1. **FFmpeg 오류**: 시스템에 FFmpeg이 설치되어 있는지 확인
2. **메모리 부족**: FPS를 낮추거나 배치 크기 조정
3. **모델 로딩 실패**: 의존성 패키지 재설치

### 디버깅
```python
# 상세한 로그 출력
import logging
logging.basicConfig(level=logging.DEBUG)

# 중간 결과 확인
print(f"분류 결과: {p_list}")
print(f"의심 구간: {rough_segs}")
```


