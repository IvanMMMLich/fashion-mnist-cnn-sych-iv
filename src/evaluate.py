import os
import torch
import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    classification_report
)

from config import (
    DEVICE,
    CHECKPOINT_DIR,
    CLASS_NAMES,
    N_CLASSES
)

# ─────────────────────────────────────────────
# СБОР ПРЕДСКАЗАНИЙ
# Прогоняем все тестовые данные через модель
# и собираем предсказания и правильные ответы
# ─────────────────────────────────────────────

def get_predictions(model, loader):
    """
    Прогоняет все тестовые батчи через модель.

    Возвращает:
        all_preds  — все предсказания модели [10000]
        all_labels — все правильные ответы   [10000]
    """

    # eval режим — Dropout выключен, честный замер
    model.eval()

    all_preds  = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            # прямой проход → [64, 10]
            output = model(images)

            # берём индекс максимального значения = предсказанный класс
            _, predicted = torch.max(output, dim=1)

            # переносим на CPU и конвертируем в numpy
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return np.array(all_preds), np.array(all_labels)


# ─────────────────────────────────────────────
# РАСЧЁТ МЕТРИК
# Адаптация твоего прошлого кода под 10 классов
# Вместо бинарных метрик — per-class метрики
# ─────────────────────────────────────────────

def calculate_metrics(all_preds, all_labels):
    """
    Считает все метрики для 10-классовой классификации.

    В отличие от бинарной классификации (твой прошлый проект):
    - нет единого TP/TN/FP/FN — матрица 10×10
    - F1/Precision/Recall считаются per-class и как среднее

    Возвращает:
        metrics — словарь со всеми метриками
    """

    # общая accuracy по всем 10 классам
    accuracy = accuracy_score(all_labels, all_preds) * 100

    # F1 per-class — отдельно для каждого класса одежды
    # average=None → возвращает массив [10] значений
    f1_per_class = f1_score(all_labels, all_preds,
                            average=None, zero_division=0)

    # F1 macro — среднее по всем классам
    # честнее чем micro для несбалансированных классов
    f1_macro = f1_score(all_labels, all_preds,
                        average="macro", zero_division=0)

    # Precision per-class
    precision_per_class = precision_score(all_labels, all_preds,
                                          average=None, zero_division=0)

    # Recall per-class
    recall_per_class = recall_score(all_labels, all_preds,
                                    average=None, zero_division=0)

    # Confusion matrix 10×10
    # строка = правильный класс, столбец = предсказанный класс
    # диагональ = правильные ответы
    # вне диагонали = ошибки (что с чем путает модель)
    cm = confusion_matrix(all_labels, all_preds)

    return {
        "accuracy":          accuracy,
        "f1_macro":          f1_macro,
        "f1_per_class":      f1_per_class,
        "precision_per_class": precision_per_class,
        "recall_per_class":  recall_per_class,
        "confusion_matrix":  cm
    }


# ─────────────────────────────────────────────
# ВЫВОД МЕТРИК В КОНСОЛЬ
# ─────────────────────────────────────────────

def print_metrics(metrics):
    """
    Красиво выводит все метрики в консоль.
    """

    print("\n" + "=" * 65)
    print(f"{'ИТОГОВЫЕ МЕТРИКИ МОДЕЛИ':^65}")
    print("=" * 65)

    print(f"\nОбщая Accuracy:  {metrics['accuracy']:.2f}%")
    print(f"F1 macro:        {metrics['f1_macro']:.4f}")

    print(f"\n{'Класс':<15} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print("-" * 50)

    for i, name in enumerate(CLASS_NAMES):
        print(f"{name:<15} "
              f"{metrics['precision_per_class'][i]:>10.4f} "
              f"{metrics['recall_per_class'][i]:>10.4f} "
              f"{metrics['f1_per_class'][i]:>10.4f}")

    print("=" * 65)

    # проверка требования задания
    if metrics["accuracy"] >= 89.5:
        print(f"\nТребование выполнено: {metrics['accuracy']:.2f}% >= 89.5%")
    else:
        print(f"\nТочность {metrics['accuracy']:.2f}% < 89.5%")


# ─────────────────────────────────────────────
# ПОЛНАЯ ОЦЕНКА МОДЕЛИ
# Запускается из main.py после обучения
# ─────────────────────────────────────────────

def evaluate(model, test_loader):
    """
    Полная оценка модели на тестовых данных.

    1. Загружает лучшие веса из best_model.pth
    2. Собирает все предсказания
    3. Считает метрики
    4. Выводит в консоль
    5. Возвращает метрики для visualize.py

    Возвращает:
        metrics — словарь со всеми метриками
    """

    # загружаем лучшие веса — те что дали максимальную accuracy
    best_model_path = f"{CHECKPOINT_DIR}/best_model.pth"

    if os.path.exists(best_model_path):
        model.load_state_dict(
            torch.load(best_model_path, map_location=DEVICE)
        )
        print(f"\nЗагружены лучшие веса: {best_model_path}")
    else:
        print("best_model.pth не найден, используем текущие веса")

    # собираем предсказания
    all_preds, all_labels = get_predictions(model, test_loader)

    # считаем метрики
    metrics = calculate_metrics(all_preds, all_labels)

    # выводим в консоль
    print_metrics(metrics)

    return metrics