# pipeline/classifier_clip_head.py
"""
CLIP 임베딩 + 간단한 분류 헤드 (선택)
- open-clip-torch 로 CLIP 백본 불러옴
- nsfw/clean 이진 분류 헤드만 얹어 재학습 가능

이 모듈은 OpenAI의 CLIP(Contrastive Language-Image Pre-training) 모델을 
기반으로 한 NSFW 이미지 분류기를 구현합니다. CLIP은 이미지와 텍스트를 
함께 학습하는 멀티모달 모델로, 강력한 이미지 표현 능력을 가지고 있습니다.

주요 특징:
- CLIP 백본 모델을 특징 추출기로 사용
- 간단한 선형 분류 헤드를 추가하여 NSFW/clean 이진 분류 수행
- 사전 훈련된 CLIP 가중치를 활용하여 높은 성능 달성
- 재학습 가능한 구조로 도메인 특화 최적화 가능

사용 예시:
    clf = CLIPHeadClassifier(device="cuda")
    scores = clf.predict(['image1.jpg', 'image2.jpg'])
"""

import torch
import torch.nn as nn
import open_clip
from PIL import Image

class CLIPHeadClassifier:
    """
    CLIP 기반 NSFW 이미지 분류기
    
    이 클래스는 CLIP 모델의 이미지 인코더를 백본으로 사용하고,
    그 위에 간단한 선형 분류 헤드를 추가하여 NSFW/clean 이진 분류를 수행합니다.
    """
    
    def __init__(self, device="cpu", model_name="ViT-B-32", pretrained="laion2b_s34b_b79k"):
        """
        CLIP 기반 분류기를 초기화합니다.
        
        Args:
            device (str): 모델을 실행할 디바이스 ("cpu", "cuda" 등)
            model_name (str): 사용할 CLIP 모델 아키텍처
                            - "ViT-B-32": Vision Transformer Base 32x32 패치
                            - "ViT-L-14": Vision Transformer Large 14x14 패치
                            - "ViT-H-14": Vision Transformer Huge 14x14 패치
            pretrained (str): 사전 훈련된 가중치 체크포인트
                            - "laion2b_s34b_b79k": LAION-2B 데이터셋으로 훈련된 가중치
                            - "openai": OpenAI에서 공개한 원본 가중치
        
        참고:
            - 더 큰 모델일수록 성능이 좋지만 추론 시간이 길어집니다
            - GPU 사용 시 device="cuda"로 설정하면 훨씬 빠른 추론이 가능합니다
        """
        self.device = device
        
        # CLIP 모델, 토크나이저, 전처리 함수를 로드
        # model: 이미지와 텍스트를 인코딩하는 CLIP 모델
        # _, preprocess: 이미지 전처리를 위한 변환 함수들
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=device
        )
        
        # 모델을 평가 모드로 설정 (드롭아웃 등 비활성화)
        self.model.eval()
        
        # 단순 MLP 헤드 (2클래스: clean / nsfw)
        # CLIP의 이미지 인코더 출력 차원을 입력으로 받아 2차원 출력 생성
        # NOTE: 여기선 랜덤 초기화 상태 → 학습 후 로드 필요
        self.head = nn.Linear(self.model.visual.output_dim, 2).to(device)
        
        # 학습된 가중치를 로드하려면 다음과 같이 수정:
        # self.head.load_state_dict(torch.load('trained_head.pth'))

    def predict(self, image_paths):
        """
        이미지 경로 리스트에 대해 NSFW 확률을 예측합니다.
        
        Args:
            image_paths (list): 분석할 이미지 파일 경로들의 리스트
            
        Returns:
            list: 각 이미지의 NSFW 확률 리스트 (0~1 사이의 값)
                 인덱스 1이 NSFW 클래스에 해당합니다.
        
        예시:
            >>> clf = CLIPHeadClassifier(device="cuda")
            >>> scores = clf.predict(['image1.jpg', 'image2.jpg'])
            >>> print(scores)  # [0.1, 0.8, ...]
        """
        results = []
        
        # 그래디언트 계산을 비활성화하여 메모리 사용량 감소 및 속도 향상
        with torch.no_grad():
            for p in image_paths:
                # PIL Image로 이미지 로드
                img = Image.open(p)
                
                # CLIP 전처리 적용 (정규화, 리사이즈, 텐서 변환)
                # unsqueeze(0)로 배치 차원 추가
                img = self.preprocess(img).unsqueeze(0).to(self.device)
                
                # CLIP 이미지 인코더를 사용하여 이미지 특징 추출
                # feat: [1, feature_dim] 형태의 텐서
                feat = self.model.encode_image(img)
                
                # 분류 헤드를 통과하여 로짓 계산
                # torch.softmax로 확률로 변환
                # cpu().numpy()[0]로 첫 번째 배치의 확률 배열 추출
                probs = torch.softmax(self.head(feat), dim=-1).cpu().numpy()[0]
                
                # nsfw 확률을 반환 (인덱스 1)
                # probs[0]: clean 확률, probs[1]: nsfw 확률
                results.append(float(probs[1]))
        
        return results