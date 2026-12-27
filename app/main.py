
from pathlib import Path
import base64
import json

import cv2
import numpy as np
import torch

from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from ultralytics import YOLO


# ==========================================
# 1. ПУТИ К ФАЙЛАМ И НАСТРОЙКИ
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best.pt"

ANNOTATIONS_PATH = (
    BASE_DIR
    / "annotations"
    / "shelf_slots.json"
)

RESULTS_DIR = BASE_DIR / "results"
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"

CONFIDENCE_THRESHOLD = 0.25
IMAGE_SIZE = 640

DEVICE = 0 if torch.cuda.is_available() else "cpu"


# ==========================================
# 2. ПРОВЕРКА НАЛИЧИЯ ФАЙЛОВ
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Не найдена обученная модель: {MODEL_PATH}"
    )

if not ANNOTATIONS_PATH.exists():
    raise FileNotFoundError(
        f"Не найден файл разметки: {ANNOTATIONS_PATH}"
    )

if not STATIC_DIR.exists():
    raise FileNotFoundError(
        f"Не найдена папка: {STATIC_DIR}"
    )

if not TEMPLATES_DIR.exists():
    raise FileNotFoundError(
        f"Не найдена папка: {TEMPLATES_DIR}"
    )

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 3. ЗАГРУЗКА РАЗМЕТКИ ТОВАРНЫХ МЕСТ
# ==========================================

with open(ANNOTATIONS_PATH, "r", encoding="utf-8") as file:
    annotation_data = json.load(file)

SHELF_SLOTS = annotation_data["slots"]

TOTAL_SLOTS = len(SHELF_SLOTS)

if TOTAL_SLOTS == 0:
    raise ValueError("В файле разметки нет товарных мест.")

print(f"Загружено товарных мест: {TOTAL_SLOTS}")


# ==========================================
# 4. ЗАГРУЗКА МОДЕЛИ YOLO26n
# ==========================================

print("Загрузка модели YOLO26n...")

model = YOLO(str(MODEL_PATH))

print("Модель успешно загружена!")
print("Используемое устройство:", DEVICE)


# ==========================================
# 5. СОЗДАНИЕ FASTAPI-ПРИЛОЖЕНИЯ
# ==========================================

app = FastAPI(
    title="Bottle AI",
    description="Обнаружение бутылок и анализ заполненности торговой полки",
    version="2.0.0"
)


# ==========================================
# 6. НАСТРОЙКА CORS
# ==========================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# 7. ПОДКЛЮЧЕНИЕ HTML И СТАТИЧЕСКИХ ФАЙЛОВ
# ==========================================

app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_DIR)),
    name="static"
)

templates = Jinja2Templates(
    directory=str(TEMPLATES_DIR)
)


# ==========================================
# 8. ГЛАВНАЯ СТРАНИЦА
# ==========================================

@app.get("/", include_in_schema=False)
def index(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )


# ==========================================
# 9. ПРОВЕРКА РАБОТОСПОСОБНОСТИ API
# ==========================================

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model": "YOLO26n",
        "device": str(DEVICE),
        "total_slots": TOTAL_SLOTS
    }


# ==========================================
# 10. ОПРЕДЕЛЕНИЕ ЗАНЯТЫХ И СВОБОДНЫХ МЕСТ
# ==========================================

def analyze_shelf(detections, image_width, image_height):

    slots = []

    # Создаём список состояний всех мест
    for slot in SHELF_SLOTS:

        slots.append({
            "id": slot["id"],
            "occupied": False,
            "bottle_confidence": None,
            "bottle_index": None
        })

    # Проверяем каждую обнаруженную бутылку
    for bottle_index, detection in enumerate(detections):

        bbox = detection["bbox"]

        # Находим центр рамки бутылки
        center_x = (
            bbox["x1"] + bbox["x2"]
        ) / 2

        center_y = (
            bbox["y1"] + bbox["y2"]
        ) / 2

        # Переводим координаты в диапазон от 0 до 1
        normalized_x = center_x / image_width
        normalized_y = center_y / image_height

        # Ищем товарное место, в которое попал центр
        for slot_index, slot in enumerate(SHELF_SLOTS):

            inside_slot = (
                slot["x1"] <= normalized_x <= slot["x2"]
                and
                slot["y1"] <= normalized_y <= slot["y2"]
            )

            if inside_slot:

                current_slot = slots[slot_index]

                # Одно место учитывается только один раз.
                # Если в него попало несколько рамок,
                # сохраняем обнаружение с большей уверенностью.
                if (
                    not current_slot["occupied"]
                    or detection["confidence"] >
                    current_slot["bottle_confidence"]
                ):

                    current_slot["occupied"] = True
                    current_slot["bottle_confidence"] = (
                        detection["confidence"]
                    )
                    current_slot["bottle_index"] = bottle_index + 1

                break

    # Подсчитываем занятые и свободные места
    occupied_slots = sum(
        1 for slot in slots if slot["occupied"]
    )

    free_slots = TOTAL_SLOTS - occupied_slots

    occupancy_percent = round(
        occupied_slots / TOTAL_SLOTS * 100,
        2
    )

    return {
        "total_slots": TOTAL_SLOTS,
        "occupied_slots": occupied_slots,
        "free_slots": free_slots,
        "occupancy_percent": occupancy_percent,
        "slots": slots
    }


# ==========================================
# 11. РАСПОЗНАВАНИЕ БУТЫЛОК
# ==========================================

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # Проверяем тип загруженного файла
    if (
        not file.content_type
        or not file.content_type.startswith("image/")
    ):
        raise HTTPException(
            status_code=400,
            detail="Загрузите файл изображения."
        )

    # Читаем загруженный файл
    contents = await file.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Файл пустой."
        )

    # Преобразуем изображение в формат OpenCV
    image_array = np.frombuffer(contents, np.uint8)

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Не удалось прочитать изображение."
        )

    # Получаем исходные размеры изображения
    image_height, image_width = image.shape[:2]

    # Выполняем распознавание объектов
    results = model.predict(
        source=image,
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE_THRESHOLD,
        device=DEVICE,
        verbose=False
    )

    result = results[0]

    # ======================================
    # 12. ПОЛУЧЕНИЕ ОБНАРУЖЕННЫХ БУТЫЛОК
    # ======================================

    detections = []

    for box in result.boxes:

        x1, y1, x2, y2 = box.xyxy[0].tolist()

        confidence = float(box.conf[0])

        class_id = int(box.cls[0])

        detections.append({
            "class_id": class_id,
            "class_name": "bottle",
            "confidence": round(confidence, 4),
            "bbox": {
                "x1": round(x1, 2),
                "y1": round(y1, 2),
                "x2": round(x2, 2),
                "y2": round(y2, 2)
            }
        })

    # Подсчитываем количество бутылок
    bottle_count = len(detections)

    # ======================================
    # 13. АНАЛИЗ ЗАПОЛНЕННОСТИ ПОЛКИ
    # ======================================

    shelf_analysis = analyze_shelf(
        detections=detections,
        image_width=image_width,
        image_height=image_height
    )

    # ======================================
    # 14. СОЗДАНИЕ ИЗОБРАЖЕНИЯ С РАМКАМИ
    # ======================================

    annotated_image = result.plot()

    # Дополнительно рисуем границы товарных мест
    for slot_index, slot in enumerate(SHELF_SLOTS):

        x1 = int(slot["x1"] * image_width)
        y1 = int(slot["y1"] * image_height)

        x2 = int(slot["x2"] * image_width)
        y2 = int(slot["y2"] * image_height)

        occupied = shelf_analysis["slots"][slot_index]["occupied"]

        # Занятое место — зелёное, свободное — красное
        color = (0, 200, 0) if occupied else (0, 0, 255)

        cv2.rectangle(
            annotated_image,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        label = (
            f"Slot {slot['id']}: "
            f"{'Occupied' if occupied else 'Free'}"
        )

        cv2.putText(
            annotated_image,
            label,
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA
        )

    # ======================================
    # 15. СОХРАНЕНИЕ ОБРАБОТАННОГО ИЗОБРАЖЕНИЯ
    # ======================================

    output_path = RESULTS_DIR / "last_prediction.jpg"

    saved = cv2.imwrite(
        str(output_path),
        annotated_image
    )

    if not saved:
        raise HTTPException(
            status_code=500,
            detail="Не удалось сохранить обработанное изображение."
        )

    print("Изображение сохранено:", output_path.resolve())

    # ======================================
    # 16. ПРЕОБРАЗОВАНИЕ ИЗОБРАЖЕНИЯ В BASE64
    # ======================================

    success, encoded_image = cv2.imencode(
        ".jpg",
        annotated_image
    )

    if not success:
        raise HTTPException(
            status_code=500,
            detail="Не удалось обработать изображение."
        )

    image_base64 = base64.b64encode(
        encoded_image.tobytes()
    ).decode("utf-8")

    # ======================================
    # 17. ВОЗВРАЩАЕМ РЕЗУЛЬТАТ
    # ======================================

    return {
        "success": True,
        "bottle_count": bottle_count,
        "detections": detections,
        "image": image_base64,

        # Новые показатели заполненности полки
        "total_slots": shelf_analysis["total_slots"],
        "occupied_slots": shelf_analysis["occupied_slots"],
        "free_slots": shelf_analysis["free_slots"],
        "occupancy_percent": shelf_analysis["occupancy_percent"],
        "slots": shelf_analysis["slots"]
    }
