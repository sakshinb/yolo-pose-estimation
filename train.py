from ultralytics import YOLO

# Load pretrained pose model
model = YOLO("yolov8n-pose.pt")

# Train (fine-tuning)
model.train(
    data="dataset/data.yaml",
    epochs=120,
    imgsz=640,
    batch=4,
    lr0=0.0005,
    optimizer="AdamW",
    patience=20,
    degrees=10,
    translate=0.1,
    scale=0.5,
    fliplr=0.5,
    name="fitness_pose"
)

print("✅ Training Completed!")