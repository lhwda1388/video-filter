# utils/viz.py
from PIL import Image, ImageDraw, ImageFilter

def overlay_boxes(image_path, boxes, out_path=None):
    """
    boxes: [{'label': str, 'score': float, 'box': [x1,y1,x2,y2]}, ...]
    """
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    for b in boxes:
        x1, y1, x2, y2 = b["box"]
        draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
        draw.text((x1, y1-10), f"{b['label']} {b['score']:.2f}", fill="red")
    if out_path:
        img.save(out_path)
    return img

def blur_regions(image_path, boxes, out_path=None):
    img = Image.open(image_path).convert("RGB")
    for b in boxes:
        x1, y1, x2, y2 = map(int, b["box"])
        region = img.crop((x1, y1, x2, y2))
        region = region.filter(ImageFilter.GaussianBlur(15))
        img.paste(region, (x1, y1, x2, y2))
    if out_path:
        img.save(out_path)
    return img