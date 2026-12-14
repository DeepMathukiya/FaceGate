from ultralytics import YOLO

model = YOLO('yolov8n_person.pt')  # Load the YOLO model
model.export(format='engine', device=0)  # Export the model to ONNX format