
import cv2
from ultralytics import YOLO

# Load trained 17-class model
model = YOLO("models/best_17class_backup.pt")

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot access webcam!")

print("SafeSite Worker Tracking Started")
print("Press Q to stop.")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Track only persons with persistent IDs
    results = model.track(
        source=frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=[0],
        conf=0.276,
        imgsz=640,
        verbose=False
    )

    # Draw worker boxes and tracking IDs
    annotated_frame = results[0].plot()

    cv2.imshow("SafeSite - Worker Tracking", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("Worker tracking stopped.")
