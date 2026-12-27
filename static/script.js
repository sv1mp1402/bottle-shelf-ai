
const fileInput = document.getElementById("fileInput");
const uploadArea = document.getElementById("uploadArea");
const selectButton = document.getElementById("selectButton");
const predictButton = document.getElementById("predictButton");

const previewImage = document.getElementById("previewImage");
const resultImage = document.getElementById("resultImage");

const previewPlaceholder = document.getElementById("previewPlaceholder");
const resultPlaceholder = document.getElementById("resultPlaceholder");

const bottleCount = document.getElementById("bottleCount");
const detectionsList = document.getElementById("detectionsList");
const resultsSection = document.getElementById("resultsSection");

const loadingMessage = document.getElementById("loadingMessage");
const errorMessage = document.getElementById("errorMessage");

// Элементы аналитики полки
const totalSlots = document.getElementById("totalSlots");
const occupiedSlots = document.getElementById("occupiedSlots");
const freeSlots = document.getElementById("freeSlots");
const occupancyPercent = document.getElementById("occupancyPercent");
const occupancyFill = document.getElementById("occupancyFill");
const slotsGrid = document.getElementById("slotsGrid");

let selectedFile = null;


// ==========================================
// 1. ОТКРЫТИЕ ОКНА ВЫБОРА ФАЙЛА
// ==========================================

selectButton.addEventListener("click", () => {
    fileInput.click();
});


// ==========================================
// 2. ВЫБОР ИЗОБРАЖЕНИЯ
// ==========================================

fileInput.addEventListener("change", (event) => {
    const file = event.target.files[0];

    if (file) {
        handleFile(file);
    }
});


// ==========================================
// 3. ОБРАБОТКА ВЫБРАННОГО ИЗОБРАЖЕНИЯ
// ==========================================

function handleFile(file) {

    if (!file.type.startsWith("image/")) {
        showError("Пожалуйста, выберите изображение.");
        return;
    }

    selectedFile = file;

    const reader = new FileReader();

    reader.onload = (event) => {

        previewImage.src = event.target.result;
        previewImage.style.display = "block";

        previewPlaceholder.style.display = "none";

        resultImage.style.display = "none";
        resultPlaceholder.style.display = "flex";

        predictButton.disabled = false;

        resultsSection.style.display = "none";

        errorMessage.textContent = "";
    };

    reader.onerror = () => {
        showError("Не удалось прочитать изображение.");
    };

    reader.readAsDataURL(file);
}


// ==========================================
// 4. ПЕРЕТАСКИВАНИЕ ИЗОБРАЖЕНИЯ
// ==========================================

uploadArea.addEventListener("dragover", (event) => {

    event.preventDefault();

    uploadArea.classList.add("dragover");
});

uploadArea.addEventListener("dragleave", () => {

    uploadArea.classList.remove("dragover");
});

uploadArea.addEventListener("drop", (event) => {

    event.preventDefault();

    uploadArea.classList.remove("dragover");

    const file = event.dataTransfer.files[0];

    if (file) {
        handleFile(file);
    }
});


// ==========================================
// 5. ОТПРАВКА ИЗОБРАЖЕНИЯ НА СЕРВЕР
// ==========================================

predictButton.addEventListener("click", async () => {

    if (!selectedFile) {

        showError("Сначала выберите изображение.");

        return;
    }

    const formData = new FormData();

    formData.append("file", selectedFile);

    predictButton.disabled = true;

    loadingMessage.style.display = "block";

    errorMessage.textContent = "";

    try {

        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {

            throw new Error(
                data.detail || "Ошибка распознавания."
            );
        }

        if (!data.success) {

            throw new Error(
                data.detail || "Не удалось распознать изображение."
            );
        }


        // ==================================
        // 6. ОТОБРАЖЕНИЕ КОЛИЧЕСТВА БУТЫЛОК
        // ==================================

        bottleCount.textContent = data.bottle_count;


        // ==================================
        // 7. ОТОБРАЖЕНИЕ ОБРАБОТАННОГО ФОТО
        // ==================================

        resultImage.src = data.image.startsWith("data:")
            ? data.image
            : `data:image/jpeg;base64,${data.image}`;

        resultImage.style.display = "block";

        resultPlaceholder.style.display = "none";


        // ==================================
        // 8. ОТОБРАЖЕНИЕ СТАТИСТИКИ ПОЛКИ
        // ==================================

        totalSlots.textContent = data.total_slots;

        occupiedSlots.textContent = data.occupied_slots;

        freeSlots.textContent = data.free_slots;

        occupancyPercent.textContent =
            `${data.occupancy_percent}%`;

        // Обновляем полосу заполненности
        occupancyFill.style.width =
            `${Math.min(100, Math.max(0, data.occupancy_percent))}%`;


        // ==================================
        // 9. ОТОБРАЖЕНИЕ СОСТОЯНИЯ МЕСТ
        // ==================================

        slotsGrid.innerHTML = "";

        data.slots.forEach((slot) => {

            const slotElement = document.createElement("div");

            slotElement.className = slot.occupied
                ? "slot-item occupied"
                : "slot-item free";

            const number = document.createElement("span");

            number.className = "slot-number";

            number.textContent = `№${slot.id}`;

            const status = document.createElement("span");

            status.className = "slot-status";

            status.textContent = slot.occupied
                ? "✓ Занято"
                : "○ Свободно";

            slotElement.appendChild(number);

            slotElement.appendChild(status);

            slotsGrid.appendChild(slotElement);
        });


        // ==================================
        // 10. СПИСОК ОБНАРУЖЕННЫХ БУТЫЛОК
        // ==================================

        detectionsList.innerHTML = "";

        data.detections.forEach((item, index) => {

            const row = document.createElement("div");

            const name = document.createElement("span");

            name.textContent = `Бутылка №${index + 1}`;

            const confidence = document.createElement("span");

            confidence.textContent =
                `${(item.confidence * 100).toFixed(1)}%`;

            row.appendChild(name);

            row.appendChild(confidence);

            detectionsList.appendChild(row);
        });


        // ==================================
        // 11. ПОКАЗЫВАЕМ РЕЗУЛЬТАТЫ
        // ==================================

        resultsSection.style.display = "block";

        resultsSection.scrollIntoView({
            behavior: "smooth",
            block: "start"
        });

    } catch (error) {

        showError(error.message);

    } finally {

        predictButton.disabled = false;

        loadingMessage.style.display = "none";
    }

});


// ==========================================
// 12. ВЫВОД СООБЩЕНИЙ ОБ ОШИБКАХ
// ==========================================

function showError(message) {

    errorMessage.textContent = message;
}
