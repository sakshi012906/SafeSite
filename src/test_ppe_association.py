
import cv2
from ultralytics import YOLO
from ppe_association import associate_ppe

# Load trained 17-class model
model = YOLO("models/best_17class_backup.pt")

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot access webcam!")

print("SafeSite PPE Association Started")
print("Press Q to stop.")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Detect and track all classes
    results = model.track(
        source=frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=0.276,
        imgsz=640,
        verbose=False
    )

    result = results[0]

    # Associate PPE with tracked workers
    associations = associate_ppe(result, model.names)

    # Draw detection boxes
    output = result.plot()

    # Display worker IDs and associated PPE
    for worker_id, data in associations.items():
        x1, y1, x2, y2 = data["worker_bbox"]

        ppe_list = data["ppe"]
        ppe_names = sorted(set(item["class"] for item in ppe_list))

        label = (
            f"Worker {worker_id}: "
            + (", ".join(ppe_names) if ppe_names else "No PPE detected")
        )

        cv2.putText(
            output,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )

    cv2.imshow("SafeSite - PPE Association", output)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("PPE Association Test Stopped.")
