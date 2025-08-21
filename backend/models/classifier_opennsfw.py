# models/classifier_opennsfw.py
from nsfw_detector import predict

class OpenNSFW2:
    def __init__(self):
        self.model = predict.load_model(predict.get_default_model())
    def predict(self, frame_paths):
        out = predict.classify(self.model, frame_paths)
        ps = []
        for p in frame_paths:
            s = out[p]
            # 성적/하드 쪽 클래스의 최대값을 점수로 사용
            ps.append(max(s.get('porn',0), s.get('sexy',0), s.get('hentai',0)))
        return ps