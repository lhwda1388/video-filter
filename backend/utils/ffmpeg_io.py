# utils/ffmpeg_io.py
"""
FFmpeg을 사용한 비디오 처리 유틸리티 모듈

이 모듈은 FFmpeg을 사용하여 비디오 파일에서 프레임을 추출하고,
비디오 메타데이터를 읽는 기능을 제공합니다.

주요 기능:
- 비디오에서 특정 FPS로 프레임 추출
- 비디오 메타데이터 (길이, 해상도 등) 읽기
- 임시 디렉토리를 사용한 안전한 파일 처리

의존성:
- FFmpeg이 시스템에 설치되어 있어야 합니다
- macOS: brew install ffmpeg
- Ubuntu: sudo apt install ffmpeg
- Windows: https://ffmpeg.org/download.html

사용 예시:
    workdir = extract_frames("video.mp4", fps=2)
    metadata = get_metadata("video.mp4")
"""

import subprocess, os, tempfile, json

def extract_frames(video_path: str, fps: int = 2, out_dir: str = None):
    """
    비디오 파일에서 프레임을 추출합니다.
    
    Args:
        video_path (str): 입력 비디오 파일의 경로
        fps (int): 추출할 프레임의 초당 프레임 수 (기본값: 2)
        out_dir (str): 프레임을 저장할 디렉토리 경로
                      None이면 임시 디렉토리가 자동 생성됩니다
    
    Returns:
        str: 프레임이 저장된 디렉토리의 경로
        
    예시:
        >>> workdir = extract_frames("video.mp4", fps=2)
        >>> print(workdir)  # "/tmp/frames_abc123"
        >>> frames = sorted(glob.glob(os.path.join(workdir, "*.jpg")))
        >>> print(len(frames))  # 추출된 프레임 개수
    
    참고:
        - 추출된 프레임은 "frame_000001.jpg", "frame_000002.jpg" 형태로 저장됩니다
        - out_dir이 None이면 임시 디렉토리가 생성되며, 프로그램 종료 시 자동 삭제됩니다
        - fps가 높을수록 더 많은 프레임이 추출되지만 처리 시간이 길어집니다
    """
    # 출력 디렉토리가 지정되지 않으면 임시 디렉토리 생성
    if out_dir is None:
        out_dir = tempfile.mkdtemp(prefix="frames_")
    
    # 출력 디렉토리가 존재하지 않으면 생성
    os.makedirs(out_dir, exist_ok=True)
    
    # FFmpeg 출력 파일 패턴 설정
    # %06d는 6자리 숫자로 프레임 번호를 표현 (예: 000001, 000002, ...)
    pattern = os.path.join(out_dir, "frame_%06d.jpg")
    
    # FFmpeg 명령어 구성
    # -y: 출력 파일이 존재하면 덮어쓰기
    # -i: 입력 파일 지정
    # -vf fps=2: 비디오 필터로 FPS 설정 (2fps로 추출)
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vf", f"fps={fps}",
        pattern
    ]
    
    # FFmpeg 명령어 실행
    # stdout, stderr를 PIPE로 리다이렉트하여 출력 숨김
    # check=True로 설정하여 오류 발생 시 예외 발생
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    
    return out_dir

def get_metadata(video_path: str):
    """
    비디오 파일의 메타데이터를 읽습니다.
    
    Args:
        video_path (str): 메타데이터를 읽을 비디오 파일의 경로
    
    Returns:
        dict: 비디오 메타데이터를 담은 딕셔너리
              - duration: 비디오 길이 (초)
              - resolution: 해상도 (예: "1920x1080")
    
    예시:
        >>> metadata = get_metadata("video.mp4")
        >>> print(f"길이: {metadata['duration']}초")
        >>> print(f"해상도: {metadata['resolution']}")
    
    참고:
        - 첫 번째 비디오 스트림의 정보를 사용합니다
        - 오디오 스트림이 첫 번째인 경우 오류가 발생할 수 있습니다
    """
    # FFprobe 명령어 구성
    # -v quiet: 상세 출력 비활성화
    # -print_format json: JSON 형태로 출력
    # -show_streams: 스트림 정보 포함
    # -show_format: 포맷 정보 포함
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_streams", "-show_format", video_path
    ]
    
    # FFprobe 명령어 실행 및 JSON 출력 읽기
    out = subprocess.check_output(cmd)
    
    # JSON 문자열을 파이썬 딕셔너리로 변환
    info = json.loads(out)
    
    # 비디오 길이 추출 (초 단위)
    duration = float(info["format"]["duration"])
    
    # 첫 번째 스트림의 해상도 정보 추출
    # 일반적으로 첫 번째 스트림이 비디오 스트림입니다
    w = info["streams"][0]["width"]
    h = info["streams"][0]["height"]
    
    return {"duration": duration, "resolution": f"{w}x{h}"}