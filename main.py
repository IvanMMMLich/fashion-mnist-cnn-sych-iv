import torch

from config import (
    DEVICE,
    DATASET_MODE,
    MODEL_VERSION,
    CHECKPOINT_DIR
)

from src.model   import FashionCNN
from src.train   import train
from src.evaluate import evaluate
from utils.visualize import save_all_plots

# ─────────────────────────────────────────────
# ВЫБОР ДАТАСЕТА
# Читаем DATASET_MODE из config.py и подключаем
# нужный скрипт загрузки данных
# "torchvision" → dataset_torchvision.py
# ─────────────────────────────────────────────
from src.dataset_torchvision import get_loaders


def main():

    print("=" * 65)
    print(f"{'FASHION MNIST CNN':^65}")
    print("=" * 65)
    print(f"Версия модели:  {MODEL_VERSION}")
    print(f"Режим датасета: {DATASET_MODE}")
    print(f"Устройство:     {DEVICE}")
    print(f"Чекпоинты:      {CHECKPOINT_DIR}/")
    print("=" * 65)

    # ── Шаг 1: Загружаем данные ──────────────────
    # get_loaders() возвращает train_loader и test_loader
    # каждый батч: [64, 1, 28, 28]
    print("\n[1/4] Загружаем данные...")
    train_loader, test_loader = get_loaders()

    # ── Шаг 2: Создаём модель ────────────────────
    # FashionCNN описана в src/model.py
    # переносим на нужное устройство (cpu или cuda)
    print("\n[2/4] Создаём модель...")
    model = FashionCNN().to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters()
                       if p.requires_grad)
    print(f"Обучаемых параметров: {total_params:,}")

    # ── Шаг 3: Обучаем модель ────────────────────
    # train() запускает полный цикл обучения
    # возвращает history — метрики по всем эпохам
    # лучшие веса сохраняются в CHECKPOINT_DIR/best_model.pth
    print("\n[3/4] Обучаем модель...")
    history = train(model, train_loader, test_loader)

    # ── Шаг 4: Оцениваем модель ──────────────────
    # evaluate() загружает best_model.pth
    # прогоняет все 10,000 тестовых картинок
    # считает accuracy, F1, confusion matrix
    print("\n[4/4] Оцениваем модель...")
    metrics = evaluate(model, test_loader)

    # ── Сохраняем графики ────────────────────────
    # save_all_plots() строит все 4 графика
    # и сохраняет их в CHECKPOINT_DIR/
    print("\nСтроим графики...")
    save_all_plots(history, metrics)

    # ── Финальный итог ───────────────────────────
    print("\n" + "=" * 65)
    print(f"{'ГОТОВО':^65}")
    print("=" * 65)
    print(f"Точность модели: {metrics['accuracy']:.2f}%")
    print(f"Графики:         {CHECKPOINT_DIR}/")
    print(f"Лучшие веса:     {CHECKPOINT_DIR}/best_model.pth")
    print("=" * 65)


if __name__ == "__main__":
    main()