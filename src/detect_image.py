
from ultralytics import YOLO
from pathlib import Path

# Load trained 17-class model
model = YOLO("models/best_17class_backup.pt")

# Input workplace image
image_path = "input_images/workplace.jpg"

# Check image exists
if not Path(image_path).exists():
    raise FileNotFoundError("Workplace image not found!")

print("Loading SafeSite 17-class model...")
print("Detecting workers and PPE...")

# Perform detection
results = model.predict(
    source=image_path,
    conf=0.276,
    imgsz=640,
    save=True,
    project="outputs",
    name="image_detection",
    exist_ok=True
)

# Display detected objects
for result in results:
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        class_name = model.names[class_id]

        print(
            f"Detected: {class_name} | "
            f"Confidence: {confidence:.2f}"
        )

print("\nImage detection completed!")
print("Check outputs/image_detection/")
