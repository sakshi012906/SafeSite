
from ultralytics import YOLO
from pathlib import Path

# ==========================================
# SAFESITE - 7 CLASS MODEL TRAINING
# ==========================================

# Dataset configuration
DATA_YAML = Path("dataset/safesite_7class/data.yaml")

# Output configuration
PROJECT = "runs"
RUN_NAME = "safesite_7class_fast"

# Check dataset configuration
if not DATA_YAML.exists():
    raise FileNotFoundError(
        f"7-class dataset configuration not found: {DATA_YAML}"
    )

print("====================================")
print("     SAFESITE 7-CLASS TRAINING")
print("====================================")

# Load pretrained YOLO11 Nano model
print("\nLoading YOLO11 Nano pretrained model...")

model = YOLO("yolo11n.pt")

# Start training
print("\nStarting 7-class model training...")

results = model.train(
    data=str(DATA_YAML),
    epochs=15,
    imgsz=320,
    batch=4,
    device="cpu",
    workers=0,
    project="runs",
    name="safesite_7class_cpu_fast",
    patience=5,
    save=True,
    plots=True,
    pretrained=True,
    seed=42,
    cache=False,
    verbose=True
)

# Training completed
print("\n====================================")
print("       TRAINING COMPLETED")
print("====================================")

BEST_MODEL = Path(PROJECT) / RUN_NAME / "weights" / "best.pt"
LAST_MODEL = Path(PROJECT) / RUN_NAME / "weights" / "last.pt"

print("\nBest model:", BEST_MODEL)
print("Last model:", LAST_MODEL)

print("\nYour SafeSite model is trained using 7 classes!")
