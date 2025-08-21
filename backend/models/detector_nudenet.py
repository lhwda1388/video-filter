# models/detector_nudenet.py
"""
NudeNet을 사용한 누드 객체 탐지기

이 모듈은 NudeNet 라이브러리를 사용하여 이미지에서 성적 콘텐츠를 포함하는 
객체들을 탐지하고 바운딩 박스를 제공합니다. NudeNet은 YOLO 기반의 
객체 탐지 모델로, 다양한 성적 콘텐츠 카테고리를 탐지할 수 있습니다.

주요 기능:
- 이미지에서 성적 콘텐츠 객체 탐지
- 바운딩 박스 좌표와 신뢰도 점수 제공
- 다양한 성적 콘텐츠 카테고리 분류
- 임계값 기반 필터링

탐지 가능한 카테고리:
- FACE_F: 여성 얼굴
- FACE_M: 남성 얼굴  
- BREAST_F: 여성 가슴
- BREAST_M: 남성 가슴
- GENITALIA_F: 여성 생식기
- GENITALIA_M: 남성 생식기
- ANUS: 항문
- BUTTOCKS: 엉덩이

사용 예시:
    det = NudeBoxes(score_th=0.6)
    boxes = det.detect('image.jpg')
"""

from nudenet import NudeDetector

class NudeBoxes:
    """
    NudeNet 모델을 래핑한 성적 콘텐츠 탐지기 클래스
    
    이 클래스는 NudeNet 모델을 초기화하고, 이미지에서 성적 콘텐츠를 
    포함하는 객체들을 탐지하여 바운딩 박스 정보를 제공합니다.
    """
    
    def __init__(self, score_th=0.6):
        """
        NudeNet 탐지기를 초기화합니다.
        
        Args:
            score_th (float): 탐지 결과 필터링을 위한 신뢰도 임계값 (0~1)
                            기본값은 0.6으로 설정
        
        참고:
            - score_th가 높을수록 더 확실한 탐지 결과만 반환됩니다
            - score_th가 낮을수록 더 많은 탐지 결과가 반환되지만 오탐 가능성이 높습니다
        """
        # NudeNet 탐지기 초기화 (기본 가중치 사용)
        self.det = NudeDetector()
        
        # 탐지 결과 필터링을 위한 신뢰도 임계값 설정
        self.th = score_th
    
    def detect(self, image_path):
        """
        이미지에서 성적 콘텐츠 객체를 탐지합니다.
        
        Args:
            image_path (str): 분석할 이미지 파일의 경로
            
        Returns:
            list: 탐지된 객체들의 정보 리스트
                  각 객체는 다음 정보를 포함합니다:
                  - label: 객체 카테고리 (예: 'BREAST_F', 'FACE_M' 등)
                  - score: 신뢰도 점수 (0~1)
                  - box: 바운딩 박스 좌표 [x1, y1, x2, y2]
                         (x1,y1: 좌상단, x2,y2: 우하단)
        
        예시:
            >>> det = NudeBoxes(score_th=0.6)
            >>> boxes = det.detect('image.jpg')
            >>> for box in boxes:
            ...     print(f"{box['label']}: {box['score']:.2f} at {box['box']}")
        """
        # NudeNet 모델을 사용하여 이미지에서 성적 콘텐츠 탐지
        # 결과는 각 탐지된 객체의 정보를 담은 딕셔너리 리스트입니다
        dets = self.det.detect(image_path)  # [{'label','score','box'}]
        
        # 설정된 임계값 이상의 신뢰도를 가진 탐지 결과만 필터링하여 반환
        # 이를 통해 오탐을 줄이고 더 정확한 결과만 얻을 수 있습니다
        return [d for d in dets if d['score'] >= self.th]