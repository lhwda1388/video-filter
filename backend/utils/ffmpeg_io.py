# utils/ffmpeg_io.py
import subprocess, os, tempfile, json

def extract_frames(video_path: str, fps: int = 2, out_dir: str = None):
    if out_dir is None:
        out_dir = tempfile.mkdtemp(prefix="frames_")
    os.makedirs(out_dir, exist_ok=True)
    pattern = os.path.join(out_dir, "frame_%06d.jpg")
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vf", f"fps={fps}",
        pattern
    ]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return out_dir

def get_metadata(video_path: str):
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_streams", "-show_format", video_path
    ]
    out = subprocess.check_output(cmd)
    info = json.loads(out)
    duration = float(info["format"]["duration"])
    w = info["streams"][0]["width"]
    h = info["streams"][0]["height"]
    return {"duration": duration, "resolution": f"{w}x{h}"}