import os
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from config import (
    RAW_DIR,
    PROCESSED_DIR,
    BATCH_SIZE,
    MEAN,
    STD
)

# ─────────────────────────────────────────────
# ТРАНСФОРМАЦИИ
# Цепочка преобразований которая применяется
# к каждой картинке перед подачей в модель
# ─────────────────────────────────────────────

# Трансформации для ТРЕНИРОВОЧНЫХ данных
# Аугментации добавляют случайные изменения —
# модель видит одну и ту же картинку по-разному
# каждую эпоху, это снижает переобучение
train_transform = transforms.Compose([

    # Случайно зеркалит картинку по горизонтали
    # Футболка повёрнутая влево = футболка повёрнутая вправо
    # Вероятность срабатывания: 50%
    transforms.RandomHorizontalFlip(),

    # Случайно обрезает и масштабирует обратно до 28×28
    # Учит модель не зависеть от положения объекта в кадре
    transforms.RandomCrop(28, padding=4),

    # Переводит PIL Image (0-255) в тензор (0.0-1.0)
    # Меняет порядок осей: (H, W, C) → (C, H, W)
    # Наш тензор: (1, 28, 28)
    transforms.ToTensor(),

    # Нормализует пиксели по формуле: (пиксель - MEAN) / STD
    # Результат: белый → +2.02, чёрный → -0.81, серый → +0.60
    # Данные центрируются вокруль нуля — сеть учится быстрее
    transforms.Normalize(mean=MEAN, std=STD)
])

# Трансформации для ТЕСТОВЫХ данных
# Никаких аугментаций — только честное преобразование
# Нам нужен объективный замер качества модели
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD)
])

# ─────────────────────────────────────────────
# ЗАГРУЗКА ДАТАСЕТА
# torchvision скачивает Fashion MNIST автоматически
# при первом запуске в папку data/raw/
# При повторном запуске — видит что файлы есть и пропускает
# ─────────────────────────────────────────────

def get_datasets():
    """
    Создаёт тренировочный и тестовый датасеты.

    Возвращает:
        train_dataset — 60,000 картинок с аугментациями
        test_dataset  — 10,000 картинок без аугментаций
    """

    os.makedirs(RAW_DIR, exist_ok=True)

    # Тренировочная выборка
    # train=True → берёт файл train-images-idx3-ubyte (60,000 картинок)
    train_dataset = torchvision.datasets.FashionMNIST(
        root      = RAW_DIR,
        train     = True,
        transform = train_transform,
        download  = True
    )

    # Тестовая выборка
    # train=False → берёт файл t10k-images-idx3-ubyte (10,000 картинок)
    test_dataset = torchvision.datasets.FashionMNIST(
        root      = RAW_DIR,
        train     = False,
        transform = test_transform,
        download  = True
    )

    return train_dataset, test_dataset


# ─────────────────────────────────────────────
# ЗАГРУЗЧИКИ ДАННЫХ (DataLoader)
# Нарезают датасет на батчи и подают их в модель
# ─────────────────────────────────────────────

def get_loaders():
    """
    Создаёт загрузчики батчей для обучения и теста.

    Возвращает:
        train_loader — подаёт батчи [64, 1, 28, 28] в train.py
        test_loader  — подаёт батчи [64, 1, 28, 28] в evaluate.py

    Размер одного батча:
        [64, 1, 28, 28]
         ↑   ↑  ↑   ↑
         │   │  │   └── ширина картинки (пикселей)
         │   │  └─────── высота картинки (пикселей)
         │   └────────── каналов (1 — чёрно-белое, RGB было бы 3)
         └────────────── картинок в батче
    """

    train_dataset, test_dataset = get_datasets()

    # Тренировочный загрузчик
    # shuffle=True — перемешивает каждую эпоху
    # чтобы модель не запоминала порядок картинок
    train_loader = DataLoader(
        dataset    = train_dataset,
        batch_size = BATCH_SIZE,     # 64 картинки за шаг
        shuffle    = True,           # перемешивать каждую эпоху
        num_workers = 2,             # 2 параллельных потока загрузки
        pin_memory  = True           # ускоряет передачу данных на GPU
    )

    # Тестовый загрузчик
    # shuffle=False — порядок не важен, нам нужен честный замер
    test_loader = DataLoader(
        dataset    = test_dataset,
        batch_size = BATCH_SIZE,
        shuffle    = False,
        num_workers = 2,
        pin_memory  = True
    )

    print(f"Тренировочных батчей: {len(train_loader)}")   # → 937
    print(f"Тестовых батчей:      {len(test_loader)}")    # → 157
    print(f"Размер батча:         {BATCH_SIZE}")
    print(f"Тренировочных картинок: {len(train_dataset)}")  # → 60,000
    print(f"Тестовых картинок:      {len(test_dataset)}")   # → 10,000

    return train_loader, test_loader