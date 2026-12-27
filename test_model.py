
from ultralytics import YOLO


def main():
    # Загружаем лучшую обученную модель
    model = YOLO(
        r"runs/detect/runs/bottle_yolo26n/weights/best.pt"
    )

    # Проверяем модель на тестовой выборке
    results = model.val(
        data="dataset_bottle/data.yaml",
        split="test",
        imgsz=640,
        device=0,
        workers=0,
        plots=True,
        verbose=True
    )

    # Выводим итоговые метрики
    print("\nТестирование завершено!")
    print("Precision:", results.box.mp)
    print("Recall:", results.box.mr)
    print("mAP50:", results.box.map50)
    print("mAP50-95:", results.box.map)


if __name__ == "__main__":
    main()
