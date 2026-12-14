from ultralytics import YOLO

model = YOLO("yolov8n_person.pt")  # Load a pretrained YOLOv8 model
model.export(format="onnx", opset=12, simplify=True,dynamic=False )
