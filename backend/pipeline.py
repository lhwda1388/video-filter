# pipeline.py
import os, glob, json
from utils.ffmpeg_io import extract_frames
from models.classifier_opennsfw import OpenNSFW2
from models.detector_nudenet import NudeBoxes
from utils.smoothing import segments_from_mask

FPS = 2
NSFW_T = 0.7
K_CONSEC = 4
MIN_SEC = 2.0

def run(video_path: str):
    workdir = extract_frames(video_path, fps=FPS)  # frames/*.jpg
    frames = sorted(glob.glob(os.path.join(workdir, "*.jpg")))

    # 1) 분류 (배치)
    clf = OpenNSFW2()                  # 또는 CLIPHead(...)
    p_list = clf.predict(frames)       # 0~1 nsfw 확률 리스트(프레임 순서)

    # 2) 의심 프레임 마스크
    mask = [p >= NSFW_T for p in p_list]
    rough_segs = segments_from_mask(mask, fps=FPS, min_frames=K_CONSEC, min_seconds=MIN_SEC)

    # 3) 탐지: 의심 구간의 프레임만 박스 검출(근거 확보 & 오탐 감소)
    det = NudeBoxes(score_th=0.6)
    final_marks = []
    for s, e in rough_segs:
        f_idx = range(int(s*FPS), int(e*FPS)+1)
        for i in f_idx:
            boxes = det.detect(frames[i])  # [{'label','score','box'}...]
            if any(b['score'] >= 0.6 for b in boxes):
                final_marks.append(i)

    # 4) 최종 구간화 & 의사결정
    mask2 = [i in set(final_marks) for i in range(len(frames))]
    final_segs = segments_from_mask(mask2, fps=FPS, min_frames=K_CONSEC, min_seconds=MIN_SEC)

    decision = "clean"
    if final_segs:
        # 길이/평균 확률 기준 등 정책 확장 가능
        decision = "block" if any((e - s) >= 1.0 for s, e in final_segs) else "review"

    return {
        "video": video_path,
        "fps": FPS,
        "segments": [{"start": float(s), "end": float(e)} for s, e in final_segs],
        "decision": decision
    }