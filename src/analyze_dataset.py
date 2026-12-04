
from pathlib import Path
from collections import Counter

classes = {
    0: "person",
    1: "ear",
    2: "ear-mufs",
    3: "face",
    4: "face-guard",
    5: "face-mask",
    6: "foot",
    7: "tool",
    8: "glasses",
    9: "gloves",
    10: "helmet",
    11: "hands",
    12: "head",
    13: "medical-suit",
    14: "shoes",
    15: "safety-suit",
    16: "safety-vest"
}

label_root = Path("dataset/processed/labels")

for split in ["train", "val"]:
    counts = Counter()
    folder = label_root / split

    for file in folder.glob("*.txt"):
        with open(file, "r") as f:
            for line in f:
                values = line.strip().split()

                if values:
                    class_id = int(values[0])
                    counts[class_id] += 1

    print(f"\n{'=' * 40}")
    print(f"{split.upper()} CLASS DISTRIBUTION")
    print(f"{'=' * 40}")

    for class_id, name in classes.items():
        print(f"{name:15} : {counts[class_id]}")

    print("Total objects:", sum(counts.values()))
