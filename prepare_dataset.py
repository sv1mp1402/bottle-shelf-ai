
from pathlib import Path
import shutil

# Папка с исходным датасетом
SOURCE = Path("dataset")

# Новая папка для обучения
DEST = Path("dataset_bottle")

# Оставляем только три класса бутылок:
# 0 — bottle-glass
# 1 — bottle-plastic
# 7 — gym bottle
KEEP_CLASSES = {0, 1, 7}

# Все расширения изображений, которые будем обрабатывать
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

SPLITS = ["train", "valid", "test"]


def prepare_split(split):
    images_dir = SOURCE / split / "images"
    labels_dir = SOURCE / split / "labels"

    output_images = DEST / split / "images"
    output_labels = DEST / split / "labels"

    if not images_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError(
            f"Не найдены папки images или labels для {split}"
        )

    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)

    images = [
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    if not images:
        raise RuntimeError(f"В {images_dir} нет изображений")

    total_boxes = 0
    negative_images = 0

    for image_path in images:
        label_path = labels_dir / f"{image_path.stem}.txt"

        # Копируем изображение
        shutil.copy2(image_path, output_images / image_path.name)

        kept_lines = []

        if label_path.exists():
            lines = label_path.read_text(encoding="utf-8").splitlines()

            for line_number, line in enumerate(lines, start=1):
                parts = line.split()

                if not parts:
                    continue

                if len(parts) != 5:
                    raise ValueError(
                        f"Неожиданный формат разметки: "
                        f"{label_path}, строка {line_number}. "
                        f"Ожидалось 5 значений: class x y w h, "
                        f"получено {len(parts)}."
                    )

                try:
                    class_id = int(parts[0])
                    coordinates = [float(x) for x in parts[1:]]
                except ValueError:
                    raise ValueError(
                        f"Ошибка в разметке: {label_path}, "
                        f"строка {line_number}"
                    )

                if class_id in KEEP_CLASSES:
                    # Все виды бутылок объединяем в класс 0
                    new_line = "0 " + " ".join(
                        str(x) for x in coordinates
                    )
                    kept_lines.append(new_line)

        # Записываем новую разметку
        new_label_path = output_labels / f"{image_path.stem}.txt"
        new_label_path.write_text(
            "\n".join(kept_lines),
            encoding="utf-8"
        )

        total_boxes += len(kept_lines)

        if not kept_lines:
            negative_images += 1

    print(f"\nРаздел: {split}")
    print(f"Изображений: {len(images)}")
    print(f"Объектов bottle: {len(kept_lines) if False else 'см. общий итог'}")
    print(f"Изображений без бутылок: {negative_images}")

    return len(images), total_boxes, negative_images


def main():
    if not (SOURCE / "data.yaml").exists():
        raise FileNotFoundError("Не найден dataset/data.yaml")

    if DEST.exists():
        raise FileExistsError(
            f"Папка {DEST} уже существует. "
            "Переименуй её или удали перед повторным запуском."
        )

    DEST.mkdir(parents=True)

    total_images = 0
    total_boxes = 0
    total_negative = 0

    for split in SPLITS:
        images, boxes, negative = prepare_split(split)
        total_images += images
        total_boxes += boxes
        total_negative += negative

    # Создаём новый YAML с правильными путями
    yaml_text = """train: train/images
val: valid/images
test: test/images

nc: 1
names: ['bottle']
"""

    (DEST / "data.yaml").write_text(
        yaml_text,
        encoding="utf-8"
    )

    print("\n========== ИТОГ ==========")
    print(f"Всего изображений: {total_images}")
    print(f"Всего бутылок: {total_boxes}")
    print(f"Изображений без бутылок: {total_negative}")
    print(f"Новый датасет: {DEST.resolve()}")
    print("Подготовка завершена!")


if __name__ == "__main__":
    main()
