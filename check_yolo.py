
from ultralytics import YOLO
import torch

print("YOLO установлен успешно!")

print("Версия PyTorch:", torch.__version__)

print("Доступна ли видеокарта:", torch.cuda.is_available())

# Загружаем предобученную модель YOLO26n
model = YOLO("yolo26n.pt")

print("Модель YOLO26n успешно загружена!")
