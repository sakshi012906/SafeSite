
import cv2
from ultralytics import YOLO

from zone_monitor import (
    check_restricted_zone,
    draw_restricted_zone
)

model = YOLO("models/best_17class_backup.pt")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot access webcam!")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("SafeSite Restricted Zone Monitoring Started")
print("Move into the red area to test the alert.")
print("Press Q to stop.")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Unable to read webcam frame.")
        break

    results = model.track(
        source=frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=[0],
        conf=0.20,
        imgsz=640,
        verbose=False
    )

    result = results[0]

    output = draw_restricted_zone(frame.copy())

    for box in result.boxes:

        x1, y1, x2, y2 = map(
            int, box.xyxy[0].tolist()
        )

        worker_bbox = (x1, y1, x2, y2)

        if box.id is not None:
            worker_id = int(box.id[0])
        else:
            worker_id = "Unknown"

        entered = check_restricted_zone(
            worker_bbox, frame
        )

        if entered:
            label = f"ALERT: Worker {worker_id} in restricted zone"
            color = (0, 165, 255)
        else:
            label = f"Worker {worker_id} - SAFE"
            color = (0, 255, 0)

        cv2.rectangle(
            output, (x1, y1), (x2, y2), color, 2
        )

        cv2.putText(
            output,
            label,
            (x1, max(y1 - 10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

        print(
            f"Worker {worker_id} | "
            f"Restricted Zone: {entered}"
        )

    cv2.imshow(
        "SafeSite - Restricted Zone Monitoring",
        output
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("Monitoring stopped.")
