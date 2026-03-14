import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from config import (
    DEVICE,
    EPOCHS,
    LR,
    WEIGHT_DECAY,
    PATIENCE,
    CHECKPOINT_DIR
)

# ─────────────────────────────────────────────
# ФУНКЦИЯ ОДНОГО ШАГА ОБУЧЕНИЯ
# Вызывается для каждого батча внутри эпохи
# ─────────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion):
    """
    Прогоняет все батчи через модель один раз (одна эпоха).
    Для каждого батча:
        1. Прямой проход → предсказание
        2. Считаем loss
        3. Backward → градиенты
        4. Optimizer → обновляем веса

    Возвращает:
        avg_loss — средний loss за эпоху
        accuracy — точность за эпоху в %
    """

    # model.train() включает режим обучения:
    # - Dropout случайно выключает нейроны
    # - BatchNorm считает статистику по текущему батчу
    model.train()

    running_loss = 0.0  # накапливаем loss по всем батчам
    correct      = 0    # счётчик правильных ответов
    total        = 0    # счётчик всех картинок

    # tqdm — прогресс-бар в терминале
    # показывает сколько батчей обработано из 938
    for images, labels in tqdm(loader, leave=False):

        # переносим данные на нужное устройство (cpu или cuda)
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        # ── Шаг 1: Обнуляем градиенты с прошлого батча ──
        # без этого градиенты накапливались бы и ломали обучение
        optimizer.zero_grad()

        # ── Шаг 2: Прямой проход ──
        # model(images) вызывает forward() из model.py
        # PyTorch строит граф вычислений
        # output: [64, 10] — 10 чисел для каждой из 64 картинок
        output = model(images)

        # ── Шаг 3: Считаем loss ──
        # CrossEntropyLoss сравнивает предсказание [64, 10]
        # с правильными ответами [64]
        # чем больше ошибка — тем выше loss
        loss = criterion(output, labels)

        # ── Шаг 4: Backward pass ──
        # PyTorch идёт по графу в обратную сторону
        # и считает градиент для каждого из 202,218 весов
        loss.backward()

        # ── Шаг 5: Gradient Descent ──
        # сдвигаем каждый вес на -LR × градиент
        optimizer.step()

        # ── Считаем статистику ──
        running_loss += loss.item() * images.size(0)

        # torch.max возвращает максимальное значение и его индекс
        # индекс = предсказанный класс (0-9)
        _, predicted = torch.max(output, dim=1)
        correct += (predicted == labels).sum().item()
        total   += labels.size(0)

    avg_loss = running_loss / total
    accuracy = correct / total * 100

    return avg_loss, accuracy


# ─────────────────────────────────────────────
# ФУНКЦИЯ ОЦЕНКИ НА ТЕСТОВЫХ ДАННЫХ
# Вызывается после каждой эпохи
# ─────────────────────────────────────────────

def evaluate_epoch(model, loader, criterion):
    """
    Прогоняет тестовые данные через модель без обучения.

    Возвращает:
        avg_loss — средний loss на тесте
        accuracy — точность на тесте в %
    """

    # model.eval() включает режим оценки:
    # - Dropout отключается — все нейроны работают
    # - BatchNorm использует накопленную статистику
    model.eval()

    running_loss = 0.0
    correct      = 0
    total        = 0

    # torch.no_grad() — не строим граф вычислений
    # градиенты не нужны, экономим память и время
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            output = model(images)
            loss   = criterion(output, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted  = torch.max(output, dim=1)
            correct += (predicted == labels).sum().item()
            total   += labels.size(0)

    avg_loss = running_loss / total
    accuracy = correct / total * 100

    return avg_loss, accuracy


# ─────────────────────────────────────────────
# ПОЛНЫЙ ЦИКЛ ОБУЧЕНИЯ
# Запускается из main.py
# ─────────────────────────────────────────────

def train(model, train_loader, test_loader):
    """
    Полный цикл обучения на EPOCHS эпох.

    За каждую эпоху:
        1. Обучаем на 938 батчах
        2. Проверяем на тестовых данных
        3. Если лучший результат → сохраняем веса
        4. Планировщик снижает LR если нет улучшений

    Возвращает:
        history — словарь с метриками по всем эпохам
                  (нужен для построения графиков в visualize.py)
    """

    # создаём папку для весов и графиков этой версии модели
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # ── Функция потерь ──
    # CrossEntropyLoss — стандарт для многоклассовой классификации
    # внутри объединяет Softmax + NegativeLogLikelihood
    criterion = nn.CrossEntropyLoss()

    # ── Оптимайзер ──
    # Adam — адаптивный градиентный спуск
    # автоматически подстраивает lr для каждого параметра
    # weight_decay = L2 регуляризация встроенная в оптимайзер
    optimizer = optim.Adam(
        model.parameters(),
        lr           = LR,
        weight_decay = WEIGHT_DECAY
    )

    # ── Планировщик learning rate ──
    # если test accuracy не растёт PATIENCE эпох подряд →
    # умножаем lr на factor=0.5 (делим пополам)
    # помогает модели точнее нащупать минимум ошибки
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode    = "max",    # следим за максимизацией accuracy
        factor  = 0.5,      # lr × 0.5 при отсутствии улучшений
        patience= PATIENCE  # сколько эпох ждать
    )

    # переносим модель на нужное устройство
    model = model.to(DEVICE)

    # ── История метрик ──
    # сохраняем все значения для построения графиков
    history = {
        "train_loss": [],
        "test_loss":  [],
        "train_acc":  [],
        "test_acc":   []
    }

    best_acc = 0.0  # лучшая точность за всё обучение

    print(f"\nУстройство: {DEVICE}")
    print(f"Эпох: {EPOCHS} | Батчей за эпоху: {len(train_loader)}")
    print("=" * 65)
    print(f"{'Эпоха':>6} | {'Train Loss':>10} | {'Train Acc':>9} | "
          f"{'Test Loss':>9} | {'Test Acc':>8} | {'LR':>8}")
    print("=" * 65)

    for epoch in range(1, EPOCHS + 1):

        # одна эпоха обучения
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion
        )

        # оценка на тестовых данных
        test_loss, test_acc = evaluate_epoch(
            model, test_loader, criterion
        )

        # планировщик смотрит на test_acc
        scheduler.step(test_acc)

        # текущий learning rate
        current_lr = optimizer.param_groups[0]["lr"]

        # сохраняем в историю для графиков
        history["train_loss"].append(train_loss)
        history["test_loss"].append(test_loss)
        history["train_acc"].append(train_acc)
        history["test_acc"].append(test_acc)

        # если лучший результат — сохраняем веса
        marker = ""
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(
                model.state_dict(),
                f"{CHECKPOINT_DIR}/best_model.pth"
            )
            marker = " ← лучший"

        print(f"{epoch:>6} | {train_loss:>10.4f} | {train_acc:>8.2f}% | "
              f"{test_loss:>9.4f} | {test_acc:>7.2f}%{marker} | {current_lr:.6f}")

    # сохраняем веса последней эпохи
    torch.save(
        model.state_dict(),
        f"{CHECKPOINT_DIR}/last_model.pth"
    )

    print("=" * 65)
    print(f"\nЛучшая точность на тесте: {best_acc:.2f}%")

    if best_acc >= 89.5:
        print(" Требование выполнено (>= 89.5%)")
    else:
        print("  Точность ниже 89.5% — попробуем изменить:")

    return history