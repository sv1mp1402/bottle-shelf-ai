
from pathlib import Path
from ultralytics import YOLO

# Путь к лучшей обученной модели
MODEL_PATH = "runs/detect/runs/bottle_yolo26n/weights/best.pt"

# Папка с тестовыми изображениями
SOURCE_PATH = "dataset_bottle/test/images"

# Папка для сохранения результатов
OUTPUT_PATH = "runs/predictions_test"


def main():
    print("Загрузка обученной модели...")

    model = YOLO(MODEL_PATH)

    print("Запуск распознавания тестовых изображений...")

    results = model.predict(
        source=SOURCE_PATH,
        imgsz=640,
        conf=0.25,
        device=0,
        save=True,
        project="runs",
        name="predictions_test",
        exist_ok=True,
        verbose=False
    )

    # Подсчитываем количество обнаруженных бутылок
    total_images = len(results)
    total_bottles = sum(len(result.boxes) for result in results)

    print("\nРаспознавание завершено!")
    print("Обработано изображений:", total_images)
    print("Обнаружено бутылок:", total_bottles)
    print("Результаты сохранены в:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
