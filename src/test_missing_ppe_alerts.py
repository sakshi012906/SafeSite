
import cv2
from ultralytics import YOLO

# Load trained SafeSite 17-class model
model = YOLO("models/best_17class_backup.pt")

# Required PPE
REQUIRED_PPE = [
    "helmet",
    "safety-vest",
    "gloves",
    "glasses"
]

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot access webcam!")

print("SafeSite PPE Monitoring Started")
print("Press Q to stop.")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Unable to read webcam frame")
        break

    # Detect and track all objects
    results = model.track(
        source=frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=0.20,
        imgsz=640,
        verbose=False
    )

    result = results[0]

    workers = []
    ppe_objects = []

    # Separate workers and PPE detections
    for box in result.boxes:

        x1, y1, x2, y2 = map(
            int, box.xyxy[0].tolist()
        )

        class_id = int(box.cls[0])
        class_name = model.names[class_id]
        confidence = float(box.conf[0])

        track_id = None

        if box.id is not None:
            track_id = int(box.id[0])

        detection = {
            "bbox": (x1, y1, x2, y2),
            "class": class_name,
            "confidence": confidence,
            "track_id": track_id
        }

        if class_name == "person":
            workers.append(detection)

        elif class_name in REQUIRED_PPE:
            ppe_objects.append(detection)

    # Create worker records
    associations = {}

    for index, worker in enumerate(workers):

        worker_id = worker["track_id"]

        # Fallback ID if tracker has not assigned one yet
        if worker_id is None:
            worker_id = f"temporary-{index + 1}"

        associations[worker_id] = {
            "bbox": worker["bbox"],
            "ppe": set()
        }

    # Associate PPE with workers
    for ppe in ppe_objects:

        px1, py1, px2, py2 = ppe["bbox"]

        center_x = (px1 + px2) / 2
        center_y = (py1 + py2) / 2

        possible_workers = []

        for worker_id, data in associations.items():

            wx1, wy1, wx2, wy2 = data["bbox"]

            # Slightly expand worker bounding box
            width = wx2 - wx1
            height = wy2 - wy1

            wx1 -= width * 0.05
            wx2 += width * 0.05
            wy1 -= height * 0.05
            wy2 += height * 0.05

            if (
                wx1 <= center_x <= wx2
                and wy1 <= center_y <= wy2
            ):
                area = width * height
                possible_workers.append((area, worker_id))

        if possible_workers:

            possible_workers.sort(
                key=lambda item: item[0]
            )

            worker_id = possible_workers[0][1]

            associations[worker_id]["ppe"].add(
                ppe["class"]
            )

    # Draw detections
    output = result.plot()

    # Display missing PPE alerts
    for worker_id, data in associations.items():

        x1, y1, x2, y2 = data["bbox"]

        detected_ppe = data["ppe"]

        missing_ppe = [
            item for item in REQUIRED_PPE
            if item not in detected_ppe
        ]

        if missing_ppe:

            label = (
                f"Worker {worker_id}: REVIEW - "
                + ", ".join(missing_ppe)
            )

            color = (0, 165, 255)

        else:

            label = (
                f"Worker {worker_id}: PPE DETECTED"
            )

            color = (0, 255, 0)

        # Keep label inside the visible frame
        text_y = max(25, y1 - 10)

        # Draw readable label background
        (text_width, text_height), _ = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            2
        )

        cv2.rectangle(
            output,
            (x1, text_y - text_height - 8),
            (min(x1 + text_width + 8, output.shape[1] - 1), text_y + 4),
            color,
            -1
        )

        cv2.putText(
            output,
            label,
            (x1 + 4, text_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            2
        )

    # Display status if no workers are detected
    if not associations:
        cv2.putText(
            output,
            "No worker detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    cv2.imshow(
        "SafeSite - Missing PPE Monitoring",
        output
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("SafeSite PPE Monitoring Stopped.")
