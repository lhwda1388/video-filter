# pipeline/classifier_clip_head.py
"""
CLIP 임베딩 + 간단한 분류 헤드 (선택)
- open-clip-torch 로 CLIP 백본 불러옴
- nsfw/clean 이진 분류 헤드만 얹어 재학습 가능
"""

import torch
import torch.nn as nn
import open_clip
from PIL import Image

class CLIPHeadClassifier:
    def __init__(self, device="cpu", model_name="ViT-B-32", pretrained="laion2b_s34b_b79k"):
        self.device = device
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=device
        )
        self.model.eval()
        # 단순 MLP 헤드 (2클래스: clean / nsfw)
        self.head = nn.Linear(self.model.visual.output_dim, 2).to(device)
        # NOTE: 여기선 랜덤 초기화 상태 → 학습 후 로드 필요

    def predict(self, image_paths):
        results = []
        with torch.no_grad():
            for p in image_paths:
                img = self.preprocess(Image.open(p)).unsqueeze(0).to(self.device)
                feat = self.model.encode_image(img)
                probs = torch.softmax(self.head(feat), dim=-1).cpu().numpy()[0]
                # nsfw 확률을 반환 (인덱스 1)
                results.append(float(probs[1]))
        return results