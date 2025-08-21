# pipeline.py
"""
NSFW 비디오 필터링 메인 파이프라인

이 모듈은 비디오 파일을 입력받아 NSFW(Not Safe For Work) 콘텐츠를 
탐지하고 필터링하는 전체 파이프라인을 구현합니다.

파이프라인 구성:
1. 비디오에서 프레임 추출 (FFmpeg 사용)
2. NSFW 분류기로 프레임별 확률 예측 (Hugging Face 기반)
3. 임계값 기반 의심 구간 마스킹
4. 의심 구간에서 객체 탐지 (NudeNet)
5. 최종 구간화 및 의사결정

주요 특징:
- 2단계 접근법: 분류 → 탐지로 정확도 향상
- 스무딩을 통한 노이즈 제거
- 다양한 의사결정 정책 지원
- Hugging Face 기반으로 TensorFlow 호환성 문제 해결

사용 예시:
    result = run("video.mp4")
    print(f"결정: {result['decision']}")
    print(f"문제 구간: {result['segments']}")
"""

import os, glob, json
from utils.ffmpeg_io import extract_frames
from models.classifier_huggingface import HuggingFaceNSFWClassifier  # Hugging Face 기반으로 변경
from models.detector_nudenet import NudeBoxes
from utils.smoothing import segments_from_mask

# 파이프라인 설정 상수들
FPS = 2                    # 프레임 추출 FPS (초당 2프레임)
NSFW_T = 0.7              # NSFW 분류 임계값 (0.7 이상이면 문제 있음)
K_CONSEC = 4              # 최소 연속 프레임 수 (4프레임 이상 연속)
MIN_SEC = 2.0             # 최소 세그먼트 길이 (2초 이상)
BLOCK_SEC = 1.0

def run(video_path: str):
    """
    NSFW 비디오 필터링 파이프라인을 실행합니다.
    
    Args:
        video_path (str): 분석할 비디오 파일의 경로
    
    Returns:
        dict: 분석 결과를 담은 딕셔너리
              - video: 입력 비디오 경로
              - fps: 사용된 FPS
              - segments: 문제 구간 리스트 [{"start": float, "end": float}]
              - decision: 최종 결정 ("clean", "review", "block")
    
    의사결정 로직:
        - clean: 문제 구간이 없음
        - review: 짧은 문제 구간이 있음 (1초 미만)
        - block: 긴 문제 구간이 있음 (1초 이상)
    
    예시:
        >>> result = run("test_video.mp4")
        >>> print(f"결정: {result['decision']}")
        >>> for seg in result['segments']:
        ...     print(f"문제 구간: {seg['start']:.1f}s ~ {seg['end']:.1f}s")
    """
    # 1단계: 비디오에서 프레임 추출
    # FFmpeg을 사용하여 지정된 FPS로 프레임을 추출합니다
    # workdir에는 추출된 프레임들이 "frame_000001.jpg" 형태로 저장됩니다
    workdir = extract_frames(video_path, fps=FPS)  # frames/*.jpg
    
    # 추출된 프레임 파일들의 경로를 정렬된 리스트로 가져오기
    frames = sorted(glob.glob(os.path.join(workdir, "*.jpg")))

    print('frames', frames)

    # 2단계: NSFW 분류 (배치 처리)
    # Hugging Face 기반 분류기를 초기화하고 모든 프레임을 한 번에 분류
    clf = HuggingFaceNSFWClassifier()              # Hugging Face 기반으로 변경
    p_list = clf.predict(frames)                   # 0~1 nsfw 확률 리스트(프레임 순서)

    print('p_list', p_list)

    # 3단계: 의심 프레임 마스크 생성
    # 임계값(NSFW_T=0.1) 이상의 확률을 가진 프레임들을 True로 마킹
    # 이를 통해 의심스러운 프레임들을 식별합니다
    mask = [p >= NSFW_T for p in p_list]
    
    # 마스크를 시간 세그먼트로 변환 (노이즈 제거 및 스무딩)
    # 연속된 K_CONSEC(2) 프레임 이상이고 MIN_SEC(0.5초) 이상인 구간만 유지
    rough_segs = segments_from_mask(mask, fps=FPS, min_frames=K_CONSEC, min_seconds=MIN_SEC)

    # 4단계: 객체 탐지 (의심 구간의 프레임만)
    # NudeNet 탐지기를 사용하여 의심 구간의 프레임에서만 객체 탐지 수행
    # 이를 통해 근거를 확보하고 오탐을 줄입니다
    det = NudeBoxes(score_th=0.6)  # 객체 탐지 임계값
    final_marks = []
    
    # 각 의심 구간에 대해 객체 탐지 수행
    for s, e in rough_segs:
        # 구간의 시작과 끝 프레임 인덱스 계산
        f_idx = range(int(s*FPS), int(e*FPS)+1)
        
        # 구간 내의 각 프레임에 대해 객체 탐지
        for i in f_idx:
            # NudeNet으로 성적 콘텐츠 객체 탐지
            boxes = det.detect(frames[i])  # [{'label','score','box'}...]
            
            # 탐지된 객체 중 신뢰도 0.3 이상인 것이 있으면 해당 프레임을 마킹
            if any(b['score'] >= 0.3 for b in boxes):
                final_marks.append(i)

    # 5단계: 최종 구간화 및 의사결정
    # 객체 탐지로 확인된 프레임들만 True로 하는 새로운 마스크 생성
    mask2 = [i in set(final_marks) for i in range(len(frames))]
    
    # 최종 마스크를 시간 세그먼트로 변환
    final_segs = segments_from_mask(mask2, fps=FPS, min_frames=K_CONSEC, min_seconds=MIN_SEC)

    # 최종 의사결정 로직
    decision = "clean"  # 기본값: 깨끗함
    if final_segs:
        # 문제 구간이 있는 경우 길이에 따라 결정
        # 길이/평균 확률 기준 등 정책 확장 가능
        if any((e - s) >= BLOCK_SEC for s, e in final_segs):
            decision = "block"    # 1초 이상: 차단
        else:
            decision = "review"   # 1초 미만: 검토

    # 결과 반환
    return {
        "video": video_path,
        "fps": FPS,
        "segments": [{"start": float(s), "end": float(e)} for s, e in final_segs],
        "decision": decision
    }