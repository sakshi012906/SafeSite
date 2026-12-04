
import cv2
import numpy as np

# Custom restricted zone
ZONE_POINTS = [
    (0.20, 0.20),
    (0.70, 0.20),
    (0.70, 0.80),
    (0.20, 0.80)
]


def get_zone(frame):
    height, width = frame.shape[:2]

    points = [
        (int(x * width), int(y * height))
        for x, y in ZONE_POINTS
    ]

    return np.array(points, dtype=np.int32)


def check_restricted_zone(worker_bbox, frame):

    x1, y1, x2, y2 = map(int, worker_bbox)

    zone = get_zone(frame)

    # Find the bottom-centre and centre of worker
    center_x = (x1 + x2) // 2
    center_y = (y1 + y2) // 2
    foot_x = center_x
    foot_y = y2

    # Check both positions
    center_inside = cv2.pointPolygonTest(
        zone, (center_x, center_y), False
    ) >= 0

    feet_inside = cv2.pointPolygonTest(
        zone, (foot_x, foot_y), False
    ) >= 0

    # Also check whether the worker box overlaps the zone
    worker_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    zone_mask = np.zeros(frame.shape[:2], dtype=np.uint8)

    cv2.rectangle(
        worker_mask,
        (max(0, x1), max(0, y1)),
        (min(frame.shape[1] - 1, x2),
         min(frame.shape[0] - 1, y2)),
        255, -1
    )

    cv2.fillPoly(zone_mask, [zone], 255)

    overlap = cv2.countNonZero(
        cv2.bitwise_and(worker_mask, zone_mask)
    )

    worker_area = max(
        1,
        cv2.countNonZero(worker_mask)
    )

    overlap_ratio = overlap / worker_area

    return center_inside or feet_inside or overlap_ratio >= 0.20


def draw_restricted_zone(frame):

    points = get_zone(frame)

    overlay = frame.copy()
    cv2.fillPoly(overlay, [points], (0, 0, 255))

    frame = cv2.addWeighted(
        overlay, 0.15, frame, 0.85, 0
    )

    cv2.polylines(
        frame, [points], True, (0, 0, 255), 3
    )

    x, y = points[0]

    cv2.putText(
        frame,
        "RESTRICTED AREA",
        (x + 5, max(y - 10, 25)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2
    )

    return frame
