import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from config import CLASS_NAMES, CHECKPOINT_DIR, EPOCHS

# ─────────────────────────────────────────────
# ОБЩИЙ СТИЛЬ
# ─────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "white",
    "axes.edgecolor":   "#cccccc",
    "axes.labelcolor":  "#333333",
    "xtick.color":      "#333333",
    "ytick.color":      "#333333",
    "text.color":       "#333333",
    "grid.color":       "#e0e0e0",
    "grid.linewidth":   0.8,
    "font.family":      "DejaVu Sans",
    "font.size":        12,
})

TRAIN_COLOR = "#2196F3"
TEST_COLOR  = "#f44336"
FILL_COLOR  = "#9c27b0"


# ─────────────────────────────────────────────
# ГРАФИК 1 — Loss по эпохам
# Вход: history из train.py
# ─────────────────────────────────────────────
def plot_loss_curve(history):
    """
    Строит график Loss по эпохам.
    Две линии: тренировочный и тестовый loss.
    Фиолетовая заливка показывает разрыв между ними —
    чем шире, тем сильнее переобучение.
    """

    epochs = np.arange(1, len(history["train_loss"]) + 1)

    fig, ax = plt.subplots(figsize=(12, 7))

    ax.plot(epochs, history["train_loss"],
            color=TRAIN_COLOR, linewidth=2.5,
            marker="o", markersize=5, zorder=3,
            label="Тренировочный Loss")

    ax.plot(epochs, history["test_loss"],
            color=TEST_COLOR, linewidth=2.5,
            marker="o", markersize=5, linestyle="--", zorder=3,
            label="Тестовый Loss")

    ax.fill_between(epochs,
                    history["train_loss"],
                    history["test_loss"],
                    alpha=0.12, color=FILL_COLOR, label="Разрыв")

    ax.set_title("Loss по эпохам", fontsize=16,
                 fontweight="bold", pad=15, color="#222222")
    ax.set_xlabel("Эпоха", fontsize=13)
    ax.set_ylabel("Loss", fontsize=13)
    ax.set_xticks(epochs)
    ax.tick_params(labelsize=11)
    ax.grid(True, alpha=0.5)
    ax.set_xlim(0.5, len(epochs) + 0.5)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=3, fontsize=12,
        facecolor="white", edgecolor="#cccccc",
        framealpha=1, handlelength=2.5
    )

    path = f"{CHECKPOINT_DIR}/loss_curve.png"
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Сохранено: {path}")


# ─────────────────────────────────────────────
# ГРАФИК 2 — Accuracy по эпохам
# Вход: history из train.py
# ─────────────────────────────────────────────
def plot_accuracy_curve(history):
    """
    Строит график Accuracy по эпохам.
    Пунктирная линия — целевая точность 89.5%.
    Если test accuracy пересекает её — задание выполнено.
    """

    epochs = np.arange(1, len(history["train_acc"]) + 1)

    fig, ax = plt.subplots(figsize=(12, 7))

    ax.plot(epochs, history["train_acc"],
            color=TRAIN_COLOR, linewidth=2.5,
            marker="o", markersize=5, zorder=3,
            label="Тренировочная точность")

    ax.plot(epochs, history["test_acc"],
            color=TEST_COLOR, linewidth=2.5,
            marker="o", markersize=5, linestyle="--", zorder=3,
            label="Тестовая точность")

    ax.fill_between(epochs,
                    history["train_acc"],
                    history["test_acc"],
                    alpha=0.12, color=FILL_COLOR, label="Разрыв")

    ax.axhline(y=89.5, color="#ff9800", linewidth=2,
               linestyle=":", zorder=2, label="Цель 89.5%")

    ax.set_title("Accuracy по эпохам", fontsize=16,
                 fontweight="bold", pad=15, color="#222222")
    ax.set_xlabel("Эпоха", fontsize=13)
    ax.set_ylabel("Accuracy (%)", fontsize=13)
    ax.set_xticks(epochs)
    ax.tick_params(labelsize=11)
    ax.grid(True, alpha=0.5)
    ax.set_xlim(0.5, len(epochs) + 0.5)
    ax.set_ylim(75, 100)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=4, fontsize=12,
        facecolor="white", edgecolor="#cccccc",
        framealpha=1, handlelength=2.5
    )

    path = f"{CHECKPOINT_DIR}/accuracy_curve.png"
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Сохранено: {path}")


# ─────────────────────────────────────────────
# ГРАФИК 3 — Confusion Matrix
# Вход: metrics из evaluate.py
# ─────────────────────────────────────────────
def plot_confusion_matrix(metrics):
    """
    Строит тепловую карту матрицы ошибок 10×10.
    Диагональ = правильные предсказания (яркие клетки).
    Вне диагонали = ошибки (тёмные клетки).
    Помогает увидеть какие классы модель путает между собой.
    """

    cm = metrics["confusion_matrix"]

    fig, ax = plt.subplots(figsize=(13, 11))

    sns.heatmap(
        cm,
        annot=True, fmt="d",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        cmap="Blues",
        linewidths=0.5,
        linecolor="#cccccc",
        ax=ax,
        annot_kws={"size": 12, "weight": "bold", "color": "#222222"},
        cbar_kws={"shrink": 0.8}
    )

    ax.set_title("Confusion Matrix", fontsize=16,
                 fontweight="bold", pad=15, color="#222222")
    ax.set_xlabel("Предсказано", fontsize=13,
                  labelpad=10, color="#333333")
    ax.set_ylabel("Правильный класс", fontsize=13,
                  labelpad=10, color="#333333")
    ax.tick_params(axis="x", rotation=45, labelsize=11)
    ax.tick_params(axis="y", rotation=0,  labelsize=11)

    path = f"{CHECKPOINT_DIR}/confusion_matrix.png"
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Сохранено: {path}")


# ─────────────────────────────────────────────
# ГРАФИК 4 — F1 / Precision / Recall по классам
# Вход: metrics из evaluate.py
# ─────────────────────────────────────────────
def plot_metrics_per_class(metrics):
    """
    Горизонтальные бары F1, Precision, Recall для каждого класса.
    Подписи классов чередуются слева и справа для читаемости.
    Красная пунктирная линия — целевая точность 89.5%.
    """

    f1        = metrics["f1_per_class"]
    precision = metrics["precision_per_class"]
    recall    = metrics["recall_per_class"]

    x     = np.arange(len(CLASS_NAMES))
    width = 0.26

    fig, ax = plt.subplots(figsize=(13, 9))

    ax.barh(x + width,   f1,        width,
            label="F1",        color="#2196F3", alpha=0.9)
    ax.barh(x,           precision, width,
            label="Precision",  color="#4caf50", alpha=0.9)
    ax.barh(x - width,   recall,    width,
            label="Recall",     color="#ff9800", alpha=0.9)

    # подписи значений на барах
    for i, (f, p, r) in enumerate(zip(f1, precision, recall)):
        ax.text(f  + 0.008, i + width,   f"{f:.2f}",
                va="center", fontsize=9, fontweight="bold", color="#333333")
        ax.text(p  + 0.008, i,           f"{p:.2f}",
                va="center", fontsize=9, fontweight="bold", color="#333333")
        ax.text(r  + 0.008, i - width,   f"{r:.2f}",
                va="center", fontsize=9, fontweight="bold", color="#333333")

    # чётные классы — слева, нечётные — справа
    left_labels  = [name if i % 2 == 0 else "" for i, name in enumerate(CLASS_NAMES)]
    right_labels = [name if i % 2 == 1 else "" for i, name in enumerate(CLASS_NAMES)]

    ax.set_yticks(x)
    ax.set_yticklabels(left_labels, fontsize=12)

    ax2 = ax.twinx()
    ax2.set_ylim(ax.get_ylim())
    ax2.set_yticks(x)
    ax2.set_yticklabels(right_labels, fontsize=12)
    ax2.tick_params(right=False)

    ax.axvline(x=0.895, color="#f44336", linewidth=1.5,
               linestyle=":", label="Цель 89.5%")

    ax.set_xlim(0, 1.15)
    ax.set_title("F1 / Precision / Recall по классам",
                 fontsize=16, fontweight="bold", pad=15, color="#222222")
    ax.set_xlabel("Значение метрики", fontsize=13)
    ax.legend(facecolor="white", edgecolor="#cccccc",
              fontsize=11, loc="lower right")
    ax.grid(True, axis="x", alpha=0.5)
    ax.tick_params(labelsize=11)

    path = f"{CHECKPOINT_DIR}/metrics_per_class.png"
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Сохранено: {path}")


# ─────────────────────────────────────────────
# СОХРАНИТЬ ВСЕ ГРАФИКИ СРАЗУ
# Вызывается из main.py
# ─────────────────────────────────────────────
def save_all_plots(history, metrics):
    """
    Строит и сохраняет все 4 графика в CHECKPOINT_DIR.
    Вызывается из main.py после обучения и оценки.
    """

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    print(f"\nСохраняем графики в {CHECKPOINT_DIR}/")
    plot_loss_curve(history)
    plot_accuracy_curve(history)
    plot_confusion_matrix(metrics)
    plot_metrics_per_class(metrics)
    print("Все графики сохранены")