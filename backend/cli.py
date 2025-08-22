# cli.py
"""
명령줄 인터페이스 (CLI) 모듈

이 모듈은 NSFW 비디오 필터링 파이프라인을 명령줄에서 실행할 수 있도록 
하는 간단한 인터페이스를 제공합니다.

주요 기능:
- 비디오 파일 경로를 받아서 파이프라인 실행
- 결과를 콘솔에 출력
- 간단한 에러 처리

사용 방법:
    python cli.py
    
    또는 다른 비디오 파일을 분석하려면:
    python -c "from cli import main; main('your_video.mp4')"
"""

from pipeline import run as run_pipeline
from models.classifier_shield_gemma import ShieldGemmaClassifier

def main(video_path="test-video/BigBuckBunny.mp4"):  # 경로 수정
    """
    NSFW 비디오 필터링 파이프라인을 실행합니다.
    
    Args:
        video_path (str): 분석할 비디오 파일의 경로 (기본값: "test-video/BigBuckBunny.mp4")
    
    Returns:
        dict: 파이프라인 실행 결과
        
    예시:
        >>> result = main("my_video.mp4")
        >>> print(f"결정: {result['decision']}")
    """
    try:
        # 파이프라인 실행
        result = run_pipeline(video_path = video_path, classifier=ShieldGemmaClassifier())
        
        # 결과 출력
        print(f"비디오 분석 완료: {video_path}")
        print(f"최종 결정: {result['decision']}")
        
        if result['segments']:
            print("문제 구간:")
            for i, seg in enumerate(result['segments'], 1):
                print(f"  {i}. {seg['start']:.1f}s ~ {seg['end']:.1f}s")
        else:
            print("문제 구간 없음")
            
        return result
        
    except FileNotFoundError:
        print(f"오류: 비디오 파일을 찾을 수 없습니다: {video_path}")
        return None
    except Exception as e:
        print(f"오류: 파이프라인 실행 중 문제가 발생했습니다: {e}")
        return None

if __name__ == "__main__":
    # 스크립트가 직접 실행될 때 기본 비디오 파일로 파이프라인 실행
    main()
