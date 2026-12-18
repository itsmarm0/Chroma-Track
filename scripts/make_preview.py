"""Build a portfolio preview from actual OpenCV demo outputs (Pillow required)."""
from pathlib import Path
import json
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples"
metrics = json.loads((EX/"evaluation.json").read_text())
detections = json.loads((EX/"detections.json").read_text())
W,H=1500,900
canvas=Image.new("RGB",(W,H),"#101820")
d=ImageDraw.Draw(canvas)
def font(size,bold=False):
    for name in (["DejaVuSans-Bold.ttf","Arial Bold.ttf"] if bold else ["DejaVuSans.ttf","Arial.ttf"]):
        try: return ImageFont.truetype(name,size)
        except OSError: pass
    return ImageFont.load_default(size=size)
def text(pos,content,size=20,fill="#E6EDF0",bold=False):
    d.text(pos,content,font=font(size,bold),fill=fill)
def panel(bounds, fill="#182630"):
    d.rounded_rectangle(bounds, radius=18, fill=fill, outline="#2B3E49",width=1)
def photo(src,xy,size):
    im=Image.open(EX/src).convert("RGB")
    im=im.resize(size,Image.Resampling.LANCZOS)
    mask=Image.new("L",size)
    ImageDraw.Draw(mask).rounded_rectangle((0,0,size[0]-1,size[1]-1),radius=12,fill=255)
    canvas.paste(im,xy,mask)
text((42,34),"CHROMATRACK",44,bold=True)
text((45,91),"Color & shape inspection  /  OpenCV",23,"#9CB4BD")
text((1110,43),"SYNTHETIC INSPECTION",19,"#8FE3C2",True)
text((1110,70),"Actual algorithm output",18,"#9CB4BD")
panel((40,143,965,790))
panel((985,143,1460,790))
text((64,162),"Annotated frame",25,bold=True)
text((64,200),f"{len(detections)} objects  •  bounding boxes + class labels",18,"#A4B9C2")
photo("detections.png",(64,239),(877,539))
text((1009,164),"Color segmentation",25,bold=True)
text((1009,201),"False-color mask after morphology",18,"#A4B9C2")
photo("segmentation.png",(1009,239),(427,262))
text((1009,529),"Evaluation",25,bold=True)
text((1009,565),f"{metrics['scenes']} scenes  ·  {metrics['ground_truth_objects']} labeled objects",18,"#A4B9C2")
for xx,yy,value,label in [
    (1009,611,f"{metrics['precision']:.0%}","Precision"),
    (1236,611,f"{metrics['recall']:.1%}","Recall"),
    (1009,696,f"{metrics['shape_accuracy_on_matches']:.0%}","Shape on matches"),
    (1236,696,f"{metrics['mean_matched_bbox_iou']:.3f}","Mean box IoU"),
]:
    text((xx,yy),value,32,"#8FE3C2",True)
    text((xx,yy+39),label,17,"#A4B9C2")
d.line((42,806,1457,806),fill="#344B55",width=2)
text((44,826),"BGR → HSV  /  threshold  /  morphology  /  contours  /  geometry  /  tracking",22,"#E6EDF0")
text((44,864),"Controlled synthetic benchmark; real-world accuracy has not been established.",18,"#9CB4BD")
canvas.save(EX/"portfolio_preview.png")
