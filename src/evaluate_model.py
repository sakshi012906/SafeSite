
from ultralytics import YOLO
from pathlib import Path

MODEL_PATH = "models/best.pt"
DATA_YAML = "dataset/processed/data.yaml"

if not Path(MODEL_PATH).is_file():
    raise FileNotFoundError("Trained model not found!")

print("Loading trained SafeSite model...")

model = YOLO(MODEL_PATH)

print("\nStarting model evaluation...")

metrics = model.val(
    data=DATA_YAML,
    split="val",
    imgsz=640,
    batch=2,
    device="cpu",
    workers=0,
    plots=True,
    project="runs",
    name="safesite_evaluation"
)

print("\nEvaluation completed!")
print("\nPerformance Metrics:")
print(metrics.results_dict)
