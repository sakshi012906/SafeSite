
def associate_ppe(result, model_names):
    """
    Associate detected PPE with the worker whose bounding
    box contains the centre of the PPE bounding box.
    """

    workers = []
    ppe_objects = []

    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        class_id = int(box.cls[0])
        class_name = model_names[class_id]
        confidence = float(box.conf[0])

        track_id = None
        if box.id is not None:
            track_id = int(box.id[0])

        detection = {
            "class": class_name,
            "confidence": confidence,
            "bbox": (x1, y1, x2, y2),
            "track_id": track_id
        }

        if class_name == "person":
            workers.append(detection)

        elif class_name in [
            "helmet",
            "safety-vest",
            "gloves",
            "glasses",
            "face-mask",
            "face-guard",
            "ear-mufs",
            "shoes",
            "safety-suit",
            "medical-suit"
        ]:
            ppe_objects.append(detection)

    # Create a PPE record for every worker
    associations = {}

    for worker in workers:
        worker_id = worker["track_id"]

        if worker_id is None:
            continue

        associations[worker_id] = {
            "worker_bbox": worker["bbox"],
            "ppe": []
        }

    # Associate PPE using bounding-box centre
    for ppe in ppe_objects:
        px1, py1, px2, py2 = ppe["bbox"]

        center_x = (px1 + px2) / 2
        center_y = (py1 + py2) / 2

        possible_workers = []

        for worker in workers:
            wx1, wy1, wx2, wy2 = worker["bbox"]

            if wx1 <= center_x <= wx2 and wy1 <= center_y <= wy2:
                area = (wx2 - wx1) * (wy2 - wy1)
                possible_workers.append((area, worker["track_id"]))

        # Assign PPE to the smallest containing worker box
        if possible_workers:
            possible_workers.sort()

            worker_id = possible_workers[0][1]

            if worker_id in associations:
                associations[worker_id]["ppe"].append({
                    "class": ppe["class"],
                    "confidence": ppe["confidence"],
                    "bbox": ppe["bbox"]
                })

    return associations
