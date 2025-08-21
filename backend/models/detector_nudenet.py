# models/detector_nudenet.py
from nudenet import NudeDetector

class NudeBoxes:
    def __init__(self, score_th=0.6, model_name=None):
        self.det = NudeDetector(model_name=model_name)  # 기본 가중치 사용
        self.th = score_th
    def detect(self, image_path):
        dets = self.det.detect(image_path)  # [{'label','score','box'}]
        return [d for d in dets if d['score'] >= self.th]