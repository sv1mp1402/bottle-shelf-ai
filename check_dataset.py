
from pathlib import Path
from collections import Counter

DATASET = Path("dataset_bottle")
SPLITS = ["train", "valid", "test"]

for split in SPLITS:
    labels_dir = DATASET / split / "labels"

    class_counts = Counter()
    total_boxes = 0
    empty_labels = 0
    invalid_labels = 0

    for label_file in labels_dir.glob("*.txt"):
        lines = label_file.read_text(encoding="utf-8").splitlines()

        if not lines:
            empty_labels += 1

        for line in lines:
            parts = line.split()

            if len(parts) != 5 or parts[0] != "0":
                invalid_labels += 1
                continue

            try:
                coords = [float(x) for x in parts[1:]]
            except ValueError:
                invalid_labels += 1
                continue

            if not all(0 <= x <= 1 for x in coords):
                invalid_labels += 1
                continue

            if coords[2] <= 0 or coords[3] <= 0:
                invalid_labels += 1
                continue

            class_counts[0] += 1
            total_boxes += 1

    print(f"\n{split.upper()}")
    print(f"Бутылок: {total_boxes}")
    print(f"Пустых файлов разметки: {empty_labels}")
    print(f"Ошибок разметки: {invalid_labels}")
    print(f"Классы: {dict(class_counts)}")
