"""Run the fine-tuned deer YOLO on one image and show the boxes."""
from ultralytics import YOLO

WEIGHTS = r"C:\Users\itsan\Desktop\UAS\computer-vision-2026\prototyping\deer-v3-comparison\YOLO26s-Deer-v3-best (1).pt"   # YOLO26s weights (Modal volume uas-deer-v3-yolo26s: /yolo26s/fit/weights/best.pt)
IMAGE = r"C:\Users\itsan\Desktop\UAS\computer-vision-2026\prototyping\deer-v3-comparison\images (1).jpg"
CONF = 0.31                        # validation-selected threshold for YOLO26s (Deer v3 summary)

result = YOLO(WEIGHTS).predict(IMAGE, imgsz=1280, conf=CONF)[0]
print(f"{len(result.boxes)} deer")

for box, score in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist()):
    print([round(v) for v in box], f"{score:.2f}")

result.show()                                      # pop-up window with boxes
result.save(filename="prediction.jpg")             # annotated copy next to where you run it
