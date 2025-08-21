# utils/smoothing.py
def segments_from_mask(mask, fps, min_frames=4, min_seconds=2.0):
    segs, start = [], None
    for i, ok in enumerate(mask):
        if ok and start is None: start = i
        if not ok and start is not None:
            if (i - start) >= min_frames:
                s, e = start / fps, (i-1) / fps
                if (e - s) >= min_seconds: segs.append((s, e))
            start = None
    if start is not None and (len(mask) - start) >= min_frames:
        s, e = start / fps, (len(mask)-1) / fps
        if (e - s) >= min_seconds: segs.append((s, e))
    return segs