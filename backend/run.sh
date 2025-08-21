#!/bin/bash

echo "NSFW Video Filter 서버를 시작합니다..."

# 의존성 설치 확인
if [ ! -d ".venv" ]; then
    echo "가상환경을 생성하고 의존성을 설치합니다..."
    uv sync
fi

# 서버 실행
echo "서버를 시작합니다..."
uv run python app.py
