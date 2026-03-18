from ultralytics import YOLO

# load pretrained model
model = YOLO("yolov8n.pt")

# train model
model.train(
    data="dataset/data.yaml",
    epochs=50,
    imgsz=512
)