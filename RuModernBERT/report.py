"""графики train и val можно построить заново из сохраненной таблицы"""

import os

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from data_io import ROOT

RESULTS = f"{ROOT}/results"
CATEGORIES = {
    "Goods": "Товары",
    "Transport": "Транспорт",
    "Realty": "Недвижимость",
    "Services": "Услуги",
}


def draw_metric(ax, data, metric, title):
    """сравниваем значения train и val в конце каждой эпохи"""
    # в каждой строке одна эпоха, в столбцах значения train и val
    values = data.pivot(index="epoch", columns="split", values=metric)
    for split, style, color in [("train", "o-", "#1062a8"), ("val", "s--", "#c34a0d")]:
        ax.plot(
            values.index, values[split], style, color=color, label=split,
            linewidth=2.2, markersize=8 if split == "train" else 6, markeredgecolor="white",
        )

        # подпись большей оценки ставим над точкой, меньшей под ней
        for epoch, row in values.iterrows():
            offset = 15 if row["train"] >= row["val"] else -15
            if split == "val":
                offset = -offset
            # крайние подписи сдвигаем в сторону от линии
            shift = 0
            if epoch == values.index[0]:
                shift = -17
            elif epoch == values.index[-1]:
                shift = 17
            ax.annotate(
                f"{row[split]:.4f}", (epoch, row[split]), xytext=(shift, offset),
                textcoords="offset points", ha="center", va="center", fontsize=10,
                color=color, weight="bold", bbox={"fc": "white", "ec": "none", "pad": 1},
            )

    ax.set_title(title, loc="left", fontsize=15, color="#182c42", weight="bold", pad=18)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.02), frameon=False, ncol=2)
    ax.set_xlabel("Эпоха", labelpad=9)
    ax.set_xticks(values.index)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    ax.tick_params(length=0, pad=7, colors="#43566b")
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#dce4ec")
    ax.margins(x=0.14, y=0.21)


def plot_history(data):
    """рисуем основные метрики и отдельно сравниваем категории на одной шкале"""
    figure = Figure(figsize=(12, 4.4), layout="constrained")
    loss_ax, f1_ax = figure.subplots(1, 2)
    draw_metric(loss_ax, data, "loss", "Ошибка (loss)")
    draw_metric(f1_ax, data, "macro_f1", "Macro F1")
    figure.savefig(f"{RESULTS}/learning_curves.png", dpi=150, bbox_inches="tight", pad_inches=0.2)

    figure = Figure(figsize=(12, 8.5), layout="constrained")
    axes = figure.subplots(2, 2, sharey=True)
    for ax, (key, name) in zip(axes.flat, CATEGORIES.items(), strict=True):
        draw_metric(ax, data, key, name)
    figure.savefig(f"{RESULTS}/category_f1.png", dpi=150, bbox_inches="tight", pad_inches=0.2)


def save_report(history):
    """обновляем таблицу и графики после каждой эпохи"""
    os.makedirs(RESULTS, exist_ok=True)
    data = pd.DataFrame(history)
    data.to_csv(f"{RESULTS}/history.csv", index=False)
    plot_history(data)


if __name__ == "__main__":
    plot_history(pd.read_csv(f"{RESULTS}/history.csv"))
