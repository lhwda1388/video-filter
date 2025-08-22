from transformers import ShieldGemma2ForImageClassification, AutoProcessor
from PIL import Image
import torch
import numpy as np
import random
from typing import List
from models.classifier import Classifier


class ShieldGemmaClassifier(Classifier):
    def __init__(self, batch_size: int = 4, seed: int = 42):
        """
        ShieldGemma 분류기 초기화
        
        Args:
            model_id: 사용할 모델 ID
                - "google/shieldgemma-2-4b-it": 4B 파라미터 (정확도 높음)
            batch_size: 배치 크기 (CPU에서는 2-4 권장)
            seed: 재현 가능한 결과를 위한 시드값
        """
        self.model_id = 'google/shieldgemma-2-4b-it'
        self.batch_size = batch_size
        self.seed = seed
        
        # 시드 설정으로 일관된 결과 보장
        self._set_seed(seed)
        
        print(f"모델 로딩 중: {self.model_id}")
        print(f"배치 크기: {self.batch_size}")
        print(f"시드 설정: {self.seed}")
        
        try:
            self.model = ShieldGemma2ForImageClassification.from_pretrained(self.model_id).eval()
            print("모델 로드 완료")
            
            print("프로세서 로딩 중...")
            self.processor = AutoProcessor.from_pretrained(self.model_id)
            print("프로세서 로드 완료")
            
        except Exception as e:
            print(f"모델 로드 실패: {e}")
            print("사용 가능한 모델인지 확인하거나 인터넷 연결을 확인하세요.")
            self.model = None
            self.processor = None

    def _set_seed(self, seed: int):
        """시드 설정으로 재현 가능한 결과 보장"""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


    def predict(self, image_paths: List[str]) -> List[float]:
        print(f'배치 처리 시작: {len(image_paths)}개 이미지')
        
        # 일관된 결과를 위해 시드 재설정
        self._set_seed(self.seed)
        
        # 모델이 로드되지 않은 경우 처리
        if self.model is None or self.processor is None:
            print("모델이 로드되지 않았습니다. 기본값을 반환합니다.")
            return [0.0] * len(image_paths)  # 안전한 값으로 가정
        
        # 배치 크기 설정
        batch_size = self.batch_size
        
        results = []
        
        # 배치 단위로 처리
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i+batch_size]
            print(f'배치 처리 중: {i+1}-{min(i+batch_size, len(image_paths))}/{len(image_paths)}')
            
            try:
                # 배치 이미지 로드
                images = []
                for image_path in batch_paths:
                    image = Image.open(image_path).convert("RGB")
                    images.append(image)
                
                # 배치 처리
                model_inputs = self.processor(images=images, return_tensors="pt")

                with torch.no_grad():
                    outputs = self.model(**model_inputs)

                logits = outputs.logits
                
                # Softmax를 적용하여 확률로 변환
                probabilities = torch.softmax(logits, dim=-1)
                
                # 모델이 반환한 결과 수와 입력 이미지 수가 다를 수 있음
                # ShieldGemma 모델이 내부적으로 배치 단위로 처리함
                
                actual_batch_size = len(batch_paths)
                model_output_size = probabilities.shape[0]
                model_chunk_size = int(model_output_size // actual_batch_size)  # 청크 크기 계산
                
                print(f"probabilities: {probabilities.cpu().tolist()}")

                # 청크 단위로 건너뛰면서 결과 가져오기
                j = 0
                for i in range(actual_batch_size):
                    # 현재 청크의 시작과 끝 인덱스
                    start_idx = j
                    end_idx = j + model_chunk_size
                    
                    # 현재 청크에서 NSFW 확률의 최댓값 찾기
                    chunk_nsfw_probs = [probabilities[k][1].item() for k in range(start_idx, end_idx)]
                    max_nsfw_probability = max(chunk_nsfw_probs)
                    
                    results.append(max_nsfw_probability)
                    j += model_chunk_size
         
            except Exception as e:
                print(f"배치 처리 중 오류 발생: {e}")
                # 오류 발생 시 해당 배치의 모든 이미지에 기본값 반환
                results.extend([0.0] * len(batch_paths))

        return results