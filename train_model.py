
import torch
from ultralytics import YOLO

# Проверяем доступность видеокарты
print("PyTorch:", torch.__version__)
print("CUDA:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise RuntimeError("Видеокарта NVIDIA не обнаружена!")

print("GPU:", torch.cuda.get_device_name(0))

# Загружаем предобученную модель YOLO26n
model = YOLO("yolo26n.pt")

# Запускаем обучение
results = model.train(
    data="dataset_bottle/data.yaml",

    epochs=100,          # Максимум 100 эпох
    imgsz=640,           # Размер изображения
    batch=4,             # Размер пакета
    device=0,            # Первая видеокарта NVIDIA
    workers=0,            # Надёжный режим для Windows

    patience=20,         # Остановка при отсутствии улучшений
    pretrained=True,     # Используем предобученные веса

    optimizer="auto",
    cache=False,

    project="runs",
    name="bottle_yolo26n",

    save=True,
    plots=True,
    verbose=True
)

print("\nОбучение завершено!")
print("Результаты сохранены в runs/detect/bottle_yolo26n")
