
from ultralytics import YOLO
from pathlib import Path

# Load trained SafeSite 17-class model
model = YOLO("models/best_17class_backup.pt")

video_path = "input_videos/workplace.mp4"

if not Path(video_path).exists():
    raise FileNotFoundError("Workplace video not found!")

print("Loading SafeSite model...")
print("Starting workplace video detection...")

results = model.predict(
    source=video_path,
    conf=0.276,
    imgsz=640,
    save=True,
    project="outputs",
    name="video_detection",
    exist_ok=True,
    stream=True
)

for result in results:
    print(f"Processed frame: {result.path}")

print("\nVideo detection completed!")
print("Check runs/detect/outputs/video_detection/")
