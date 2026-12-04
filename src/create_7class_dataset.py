
from pathlib import Path
import shutil

SOURCE = Path("dataset/processed")
DEST = Path("dataset/safesite_7class")

# Original class ID : New class ID
CLASS_MAPPING = {
    0: 0,    # person
    10: 1,   # helmet
    16: 2,   # safety-vest
    9: 3,    # gloves
    8: 4,    # glasses
    12: 5,   # head
    11: 6    # hands
}

for split in ["train", "val"]:

    image_folder = SOURCE / "images" / split
    label_folder = SOURCE / "labels" / split

    output_images = DEST / "images" / split
    output_labels = DEST / "labels" / split

    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)

    image_count = 0
    object_counts = {i: 0 for i in range(7)}
    empty_images = 0

    for image_path in image_folder.iterdir():

        if image_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        label_path = label_folder / (image_path.stem + ".txt")

        if not label_path.exists():
            raise FileNotFoundError(
                f"Missing label for image: {image_path.name}"
            )

        new_lines = []

        with open(label_path, "r") as file:
            for line in file:
                values = line.strip().split()

                if not values:
                    continue

                old_id = int(values[0])

                if old_id in CLASS_MAPPING:
                    new_id = CLASS_MAPPING[old_id]
                    values[0] = str(new_id)
                    new_lines.append(" ".join(values))
                    object_counts[new_id] += 1

        # Copy image
        shutil.copy2(
            image_path,
            output_images / image_path.name
        )

        # Save filtered annotations
        with open(
            output_labels / (image_path.stem + ".txt"),
            "w"
        ) as file:
            file.write("\n".join(new_lines))

        image_count += 1

        if not new_lines:
            empty_images += 1

    print(f"\n{split.upper()} DATASET")
    print("Images copied:", image_count)
    print("Images without selected classes:", empty_images)

    for class_id, count in object_counts.items():
        print(f"Class {class_id}: {count}")

    print("Total selected objects:", sum(object_counts.values()))

print("\nSeven-class dataset creation completed!")
