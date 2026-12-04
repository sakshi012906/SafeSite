
import cv2
from ultralytics import YOLO

# Load trained 17-class SafeSite model
model = YOLO("models/best_17class_backup.pt")

# Open laptop webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot access webcam!")

print("SafeSite Real-Time Monitoring Started")
print("Press Q to stop detection.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Cannot read webcam frame!")
        break

    # Detect workers and PPE
    results = model.predict(
        source=frame,
        conf=0.276,
        imgsz=640,
        verbose=False
    )

    # Draw detection boxes
    annotated_frame = results[0].plot()

    cv2.imshow("SafeSite - Live PPE Monitoring", annotated_frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("Webcam monitoring stopped.")
