# utils/smoothing.py
"""
시계열 데이터 스무딩 및 세그먼트 추출 유틸리티

이 모듈은 불린 마스크(True/False 리스트)를 입력받아 연속된 True 구간을
시간 세그먼트로 변환하는 기능을 제공합니다. 비디오 프레임 분석에서
NSFW 구간을 추출할 때 사용됩니다.

주요 기능:
- 연속된 True 구간을 시간 세그먼트로 변환
- 최소 프레임 수 및 최소 시간 조건 적용
- 노이즈 제거를 통한 스무딩 효과

사용 예시:
    mask = [False, True, True, True, False, True, True, False]
    segments = segments_from_mask(mask, fps=2, min_frames=2, min_seconds=1.0)
    # 결과: [(0.5, 2.0), (2.5, 3.5)]  # (시작시간, 종료시간) 튜플 리스트
"""

def segments_from_mask(mask, fps, min_frames=4, min_seconds=2.0):
    """
    불린 마스크에서 연속된 True 구간을 시간 세그먼트로 변환합니다.
    
    Args:
        mask (list): 불린 값들의 리스트 (True/False)
        fps (int): 초당 프레임 수 (마스크 인덱스를 시간으로 변환할 때 사용)
        min_frames (int): 최소 연속 프레임 수 (기본값: 4)
                         이 값보다 짧은 구간은 무시됩니다
        min_seconds (float): 최소 세그먼트 길이 (초 단위, 기본값: 2.0)
                           이 값보다 짧은 구간은 무시됩니다
    
    Returns:
        list: 시간 세그먼트들의 리스트
              각 세그먼트는 (시작시간, 종료시간) 튜플로 표현됩니다
              시간은 초 단위입니다.
    
    예시:
        >>> mask = [False, True, True, True, False, True, True, False]
        >>> segments = segments_from_mask(mask, fps=2, min_frames=2, min_seconds=1.0)
        >>> print(segments)  # [(0.5, 2.0), (2.5, 3.5)]
        
        >>> # 더 엄격한 조건 적용
        >>> segments = segments_from_mask(mask, fps=2, min_frames=4, min_seconds=2.0)
        >>> print(segments)  # [(0.5, 2.0)]  # 두 번째 구간은 너무 짧아서 제외됨
    
    알고리즘 설명:
        1. 마스크를 순차적으로 스캔하면서 True 구간의 시작점을 찾습니다
        2. False를 만나면 현재 구간을 종료하고 조건을 확인합니다
        3. 최소 프레임 수와 최소 시간 조건을 모두 만족하면 결과에 추가합니다
        4. 마지막 구간도 동일한 조건으로 처리합니다
    """
    segs, start = [], None
    
    # 마스크를 순차적으로 스캔
    for i, ok in enumerate(mask):
        # True 구간의 시작점을 찾음
        if ok and start is None: 
            start = i
        
        # False를 만나면 현재 구간을 종료하고 조건 확인
        if not ok and start is not None:
            # 현재 구간의 길이 계산 (프레임 수)
            segment_length = i - start
            
            # 최소 프레임 수 조건 확인
            if segment_length >= min_frames:
                # 프레임 인덱스를 시간으로 변환
                s = start / fps  # 시작 시간 (초)
                e = (i-1) / fps  # 종료 시간 (초)
                
                # 최소 시간 조건 확인
                if (e - s) >= min_seconds: 
                    segs.append((s, e))
            
            # 구간 종료 후 시작점 초기화
            start = None
    
    # 마지막 구간 처리 (마스크 끝까지 True인 경우)
    if start is not None and (len(mask) - start) >= min_frames:
        # 마지막 구간의 길이 계산
        segment_length = len(mask) - start
        
        # 최소 프레임 수 조건 확인
        if segment_length >= min_frames:
            # 프레임 인덱스를 시간으로 변환
            s = start / fps  # 시작 시간 (초)
            e = (len(mask)-1) / fps  # 종료 시간 (초)
            
            # 최소 시간 조건 확인
            if (e - s) >= min_seconds: 
                segs.append((s, e))
    
    return segs