
import cv2
import json
from pathlib import Path

# Папки проекта
BASE_DIR = Path(__file__).resolve().parent
IMAGES_DIR = BASE_DIR / "test_images"
ANNOTATIONS_DIR = BASE_DIR / "annotations"

ANNOTATIONS_DIR.mkdir(exist_ok=True)

# Фотография для разметки
IMAGE_PATH = IMAGES_DIR / "shelf_1.jpeg"

# Файл для сохранения координат
OUTPUT_PATH = ANNOTATIONS_DIR / "shelf_slots.json"

# Проверяем наличие фотографии
if not IMAGE_PATH.exists():
    raise FileNotFoundError(
        f"Не найдена фотография: {IMAGE_PATH}"
    )

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise ValueError("Не удалось открыть изображение.")

original_height, original_width = image.shape[:2]

# Список прямоугольников
slots = []

# Текущее состояние рисования
drawing = False
start_x, start_y = 0, 0
current_x, current_y = 0, 0

# Масштаб для отображения больших фотографий
MAX_WIDTH = 1200
MAX_HEIGHT = 750

scale = min(
    MAX_WIDTH / original_width,
    MAX_HEIGHT / original_height,
    1.0
)

display_width = int(original_width * scale)
display_height = int(original_height * scale)


def get_display_image():
    """Создаёт изображение с отображением всех разметок."""
    result = image.copy()

    # Нарисованные товарные места
    for i, (x1, y1, x2, y2) in enumerate(slots):
        cv2.rectangle(
            result,
            (x1, y1),
            (x2, y2),
            (0, 220, 0),
            2
        )

        cv2.putText(
            result,
            f"Place {i + 1}",
            (x1 + 5, y1 + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 220, 0),
            2
        )

    # Прямоугольник, который сейчас рисуется
    if drawing:
        x1 = int(min(start_x, current_x) / scale)
        y1 = int(min(start_y, current_y) / scale)
        x2 = int(max(start_x, current_x) / scale)
        y2 = int(max(start_y, current_y) / scale)

        cv2.rectangle(
            result,
            (x1, y1),
            (x2, y2),
            (0, 255, 255),
            2
        )

    return cv2.resize(
        result,
        (display_width, display_height)
    )


def save_annotations():
    """Сохраняет разметку в JSON."""
    data = {
        "image": IMAGE_PATH.name,
        "image_width": original_width,
        "image_height": original_height,
        "slots": []
    }

    for i, (x1, y1, x2, y2) in enumerate(slots):
        data["slots"].append({
            "id": i + 1,
            "x1": round(x1 / original_width, 6),
            "y1": round(y1 / original_height, 6),
            "x2": round(x2 / original_width, 6),
            "y2": round(y2 / original_height, 6)
        })

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=4)

    print(f"\nРазметка сохранена: {OUTPUT_PATH}")
    print(f"Количество товарных мест: {len(slots)}")


def mouse_callback(event, x, y, flags, param):
    global drawing
    global start_x, start_y
    global current_x, current_y

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        start_x, start_y = x, y
        current_x, current_y = x, y

    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        current_x, current_y = x, y

    elif event == cv2.EVENT_LBUTTONUP and drawing:
        drawing = False
        current_x, current_y = x, y

        x1 = int(min(start_x, current_x) / scale)
        y1 = int(min(start_y, current_y) / scale)
        x2 = int(max(start_x, current_x) / scale)
        y2 = int(max(start_y, current_y) / scale)

        # Игнорируем слишком маленькие прямоугольники
        if x2 - x1 > 10 and y2 - y1 > 10:
            slots.append((x1, y1, x2, y2))
            print(f"Добавлено товарное место №{len(slots)}")


# Создаём окно
window_name = "Bottle AI - Shelf Annotation"

cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.setMouseCallback(window_name, mouse_callback)

print("\n====================================")
print("       BOTTLE AI - РАЗМЕТКА")
print("====================================")
print("Левая кнопка мыши - нарисовать место")
print("Z - отменить последнее место")
print("C - очистить всю разметку")
print("S - сохранить разметку")
print("Q или ESC - выйти")
print("====================================\n")

while True:
    cv2.imshow(window_name, get_display_image())

    key = cv2.waitKey(20) & 0xFF

    if key == ord("s"):
        if slots:
            save_annotations()
        else:
            print("Сначала нарисуйте хотя бы одно место.")

    elif key == ord("z"):
        if slots:
            slots.pop()
            print("Последняя разметка отменена.")

    elif key == ord("c"):
        slots.clear()
        print("Вся разметка очищена.")

    elif key == ord("q") or key == 27:
        break

cv2.destroyAllWindows()
