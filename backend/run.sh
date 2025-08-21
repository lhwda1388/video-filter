#!/bin/bash
# run.sh
# NSFW 비디오 필터링 서버 실행 스크립트
#
# 이 스크립트는 NSFW 비디오 필터링 서버를 시작하기 위한 
# 환경 설정과 실행을 담당합니다.
#
# 주요 기능:
# - 가상환경 생성 및 의존성 설치 확인
# - 서버 실행
# - 에러 처리 및 로깅
#
# 사용 방법:
#     chmod +x run.sh
#     ./run.sh
#
# 의존성:
# - uv (Python 패키지 관리자)
# - Python 3.8 이상

echo "NSFW Video Filter 서버를 시작합니다..."

# 의존성 설치 확인
# .venv 디렉토리가 존재하지 않으면 가상환경을 생성하고 의존성을 설치
if [ ! -d ".venv" ]; then
    echo "가상환경을 생성하고 의존성을 설치합니다..."
    # uv sync 명령어로 pyproject.toml에 정의된 의존성들을 설치
    # 이 과정에서 필요한 모든 패키지들이 자동으로 설치됩니다
    uv sync
fi

# 서버 실행
echo "서버를 시작합니다..."
# uv run을 사용하여 가상환경 내에서 Python 앱을 실행
# app.py 파일이 메인 서버 애플리케이션입니다
uv run python app.py
