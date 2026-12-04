
from pathlib import Path
from collections import Counter

RAW = Path("dataset/raw/SH17")
LABELS = RAW / "labels"

TRAIN_FILE = RAW / "train_files.txt"
VAL_FILE = RAW / "val_files.txt"

NUM_CLASSES = 17

def check_split(file_path):
    filenames = [
        line.strip()
        for line in file_path.read_text().splitlines()
        if line.strip()
    ]

    invalid_files = []
    empty_files = []
    total_boxes = 0
    class_counts = Counter()

    for filename in filenames:
        label_name = Path(filename).with_suffix(".txt")
        label_path = LABELS / label_name

        if not label_path.exists():
            invalid_files.append((filename, "Missing label"))
            continue

        lines = label_path.read_text().splitlines()

        if not lines:
            empty_files.append(filename)
            continue

        for line_number, line in enumerate(lines, start=1):
            parts = line.split()

            if len(parts) != 5:
                invalid_files.append(
                    (filename, f"Line {line_number}: Expected 5 values")
                )
                continue

            try:
                class_id = int(parts[0])
                x, y, w, h = map(float, parts[1:])
            except ValueError:
                invalid_files.append(
                    (filename, f"Line {line_number}: Non-numeric value")
                )
                continue

            if not 0 <= class_id < NUM_CLASSES:
                invalid_files.append(
                    (filename, f"Line {line_number}: Invalid class ID {class_id}")
                )
                continue

            if not all(0 <= value <= 1 for value in (x, y, w, h)):
                invalid_files.append(
                    (filename, f"Line {line_number}: Coordinate outside 0-1")
                )
                continue

            if w <= 0 or h <= 0:
                invalid_files.append(
                    (filename, f"Line {line_number}: Invalid box dimensions")
                )
                continue

            total_boxes += 1
            class_counts[class_id] += 1

    return {
        "images": len(filenames),
        "empty": empty_files,
        "invalid": invalid_files,
        "boxes": total_boxes,
        "classes": class_counts
    }


if __name__ == "__main__":
    for split_name, split_file in [
        ("TRAINING", TRAIN_FILE),
        ("VALIDATION", VAL_FILE)
    ]:
        result = check_split(split_file)

        print(f"\n========== {split_name} ==========")
        print("Images:", result["images"])
        print("Valid bounding boxes:", result["boxes"])
        print("Empty label files:", len(result["empty"]))
        print("Invalid annotations:", len(result["invalid"]))

        print("\nClass-wise annotation counts:")
        for class_id in range(NUM_CLASSES):
            print(
                f"Class {class_id}: "
                f"{result['classes'].get(class_id, 0)}"
            )

        if result["invalid"]:
            print("\nFirst 10 invalid annotations:")
            for item in result["invalid"][:10]:
                print(item)
