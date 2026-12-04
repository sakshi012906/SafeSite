
from pathlib import Path
from collections import Counter
from PIL import Image

ROOT = Path("dataset/safesite_7class")

class_names = {
    0: "person",
    1: "helmet",
    2: "safety-vest",
    3: "gloves",
    4: "glasses",
    5: "head",
    6: "hands"
}

for split in ["train", "val"]:

    image_dir = ROOT / "images" / split
    label_dir = ROOT / "labels" / split

    counts = Counter()
    invalid = 0
    missing = 0
    corrupt = 0
    checked = 0

    for image_path in image_dir.iterdir():

        if image_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        checked += 1

        label_path = label_dir / (image_path.stem + ".txt")

        if not label_path.exists():
            missing += 1
            continue

        try:
            with Image.open(image_path) as img:
                img.verify()
        except Exception:
            corrupt += 1
            continue

        with open(label_path, "r") as f:
            for line in f:

                values = line.strip().split()

                if len(values) != 5:
                    invalid += 1
                    continue

                try:
                    class_id = int(values[0])
                    x, y, w, h = map(float, values[1:])
                except ValueError:
                    invalid += 1
                    continue

                if (
                    class_id not in class_names
                    or not all(0 <= v <= 1 for v in [x, y, w, h])
                    or w <= 0
                    or h <= 0
                ):
                    invalid += 1
                    continue

                counts[class_id] += 1

    print(f"\n{'=' * 40}")
    print(f"{split.upper()} VALIDATION")
    print(f"{'=' * 40}")
    print("Images checked:", checked)
    print("Missing labels:", missing)
    print("Corrupt images:", corrupt)
    print("Invalid annotations:", invalid)

    for class_id, name in class_names.items():
        print(f"{name:15}: {counts[class_id]}")

    print("Total valid objects:", sum(counts.values()))

print("\nDataset validation completed!")
