# utils/viz.py
"""
시각화 및 이미지 처리 유틸리티 모듈

이 모듈은 탐지된 객체에 대한 시각화 기능을 제공합니다.
바운딩 박스를 그리거나, 특정 영역을 블러 처리하는 기능을 포함합니다.

주요 기능:
- 탐지된 객체에 바운딩 박스 그리기
- 탐지된 영역에 블러 효과 적용
- 라벨과 신뢰도 점수 표시

사용 예시:
    boxes = [{'label': 'FACE_F', 'score': 0.8, 'box': [100, 100, 200, 200]}]
    overlay_boxes('input.jpg', boxes, 'output.jpg')
    blur_regions('input.jpg', boxes, 'blurred.jpg')
"""

from PIL import Image, ImageDraw, ImageFilter

def overlay_boxes(image_path, boxes, out_path=None):
    """
    이미지에 탐지된 객체의 바운딩 박스를 그립니다.
    
    Args:
        image_path (str): 입력 이미지 파일 경로
        boxes (list): 탐지된 객체들의 정보 리스트
                     각 객체는 다음 정보를 포함해야 합니다:
                     - label: 객체 라벨 (str)
                     - score: 신뢰도 점수 (float, 0~1)
                     - box: 바운딩 박스 좌표 [x1, y1, x2, y2] (list)
        out_path (str): 출력 이미지 파일 경로 (None이면 이미지 객체 반환)
    
    Returns:
        PIL.Image.Image: 바운딩 박스가 그려진 이미지 객체
        
    예시:
        >>> boxes = [
        ...     {'label': 'FACE_F', 'score': 0.8, 'box': [100, 100, 200, 200]},
        ...     {'label': 'BREAST_F', 'score': 0.9, 'box': [300, 150, 400, 250]}
        ... ]
        >>> overlay_boxes('input.jpg', boxes, 'output.jpg')
    """
    # 이미지를 RGB 모드로 로드 (투명도 제거)
    img = Image.open(image_path).convert("RGB")
    
    # 이미지에 그리기 위한 Draw 객체 생성
    draw = ImageDraw.Draw(img)
    
    # 각 탐지된 객체에 대해 바운딩 박스 그리기
    for b in boxes:
        # 바운딩 박스 좌표 추출
        x1, y1, x2, y2 = b["box"]
        
        # 빨간색 직사각형 그리기 (테두리만)
        # width=2로 선 두께 설정
        draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
        
        # 라벨과 신뢰도 점수를 텍스트로 표시
        # 텍스트는 박스 위쪽에 위치 (y1-10)
        label_text = f"{b['label']} {b['score']:.2f}"
        draw.text((x1, y1-10), label_text, fill="red")
    
    # 출력 경로가 지정되면 이미지 저장
    if out_path:
        img.save(out_path)
    
    return img

def blur_regions(image_path, boxes, out_path=None):
    """
    탐지된 객체 영역에 블러 효과를 적용합니다.
    
    Args:
        image_path (str): 입력 이미지 파일 경로
        boxes (list): 블러 처리할 객체들의 정보 리스트
                     각 객체는 다음 정보를 포함해야 합니다:
                     - box: 바운딩 박스 좌표 [x1, y1, x2, y2] (list)
        out_path (str): 출력 이미지 파일 경로 (None이면 이미지 객체 반환)
    
    Returns:
        PIL.Image.Image: 블러 효과가 적용된 이미지 객체
        
    예시:
        >>> boxes = [
        ...     {'box': [100, 100, 200, 200]},
        ...     {'box': [300, 150, 400, 250]}
        ... ]
        >>> blur_regions('input.jpg', boxes, 'blurred.jpg')
    
    참고:
        - 블러 강도는 radius=15로 고정되어 있습니다
        - 더 강한 블러를 원하면 ImageFilter.GaussianBlur의 radius 값을 조정하세요
    """
    # 이미지를 RGB 모드로 로드
    img = Image.open(image_path).convert("RGB")
    
    # 각 탐지된 객체 영역에 블러 효과 적용
    for b in boxes:
        # 바운딩 박스 좌표를 정수로 변환
        x1, y1, x2, y2 = map(int, b["box"])
        
        # 해당 영역을 잘라내기
        region = img.crop((x1, y1, x2, y2))
        
        # 가우시안 블러 필터 적용 (radius=15)
        # radius가 클수록 더 강한 블러 효과
        region = region.filter(ImageFilter.GaussianBlur(15))
        
        # 블러 처리된 영역을 원본 이미지에 다시 붙이기
        img.paste(region, (x1, y1, x2, y2))
    
    # 출력 경로가 지정되면 이미지 저장
    if out_path:
        img.save(out_path)
    
    return img