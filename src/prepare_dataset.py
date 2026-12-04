
from pathlib import Path
import shutil

RAW = Path("dataset/raw/SH17")
PROCESSED = Path("dataset/processed")

def copy_split(split_name):
    print(f"\nPreparing {split_name} dataset...")

    split_file = RAW / f"{split_name}_files.txt"

    image_source = RAW / "images"
    label_source = RAW / "labels"

    image_destination = PROCESSED / "images" / split_name
    label_destination = PROCESSED / "labels" / split_name

    image_destination.mkdir(parents=True, exist_ok=True)
    label_destination.mkdir(parents=True, exist_ok=True)

    filenames = [
        line.strip()
        for line in split_file.read_text().splitlines()
        if line.strip()
    ]

    copied_images = 0
    copied_labels = 0
    errors = []

    for filename in filenames:
        image_name = Path(filename).name
        label_name = Path(image_name).with_suffix(".txt")

        source_image = image_source / image_name
        source_label = label_source / label_name

        destination_image = image_destination / image_name
        destination_label = label_destination / label_name

        if not source_image.is_file():
            errors.append(f"Missing image: {image_name}")
            continue

        if not source_label.is_file():
            errors.append(f"Missing label: {label_name}")
            continue

        shutil.copy2(source_image, destination_image)
        shutil.copy2(source_label, destination_label)

        copied_images += 1
        copied_labels += 1

    print("Images copied:", copied_images)
    print("Labels copied:", copied_labels)
    print("Errors:", len(errors))

    if errors:
        for error in errors[:10]:
            print(error)

    return copied_images, copied_labels, errors


if __name__ == "__main__":
    train = copy_split("train")
    val = copy_split("val")

    print("\n========== FINAL SUMMARY ==========")
    print("Total images copied:", train[0] + val[0])
    print("Total labels copied:", train[1] + val[1])
    print("Total errors:", len(train[2]) + len(val[2]))
