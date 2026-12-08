"""Plot the measured AUC and paired validation gains from the open model search."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FAMILIES = {
    "cat": "CatBoost · подбор параметров",
    "context": "CatBoost · контекст запроса",
    "extra_lgb": "LightGBM · случайные пороги",
    "feedback": "LightGBM · история возвратов",
    "fusion_cat": "CatBoost · отбор общих признаков",
    "hgb": "Гистограммный бустинг sklearn",
    "history": "CatBoost · профиль и граф просмотров",
    "joint": "Бустинг · общие признаки",
    "leaf": "Логистическая модель по листьям",
    "lgb": "LightGBM",
    "neural": "Нейросеть с эмбеддингами",
    "release": "LightGBM · доступность меток",
    "semantic": "LightGBM · семантика и граф",
    "semantic_cat": "CatBoost · семантика и граф",
    "sparse": "Разреженная модель",
    "xgb": "XGBoost",
}


def display_rows(board):
    models = board.set_index("model", verify_integrity=True)
    final = models.index[models.submission].item()
    singles = models.loc[models.kind.eq("nominee") & models.family.ne("legacy")]
    leaders = singles.sort_values("auc_T3", ascending=False).drop_duplicates("family")
    selected = [final, "tree_plus_neural", *leaders.head(4).index]
    selected.extend(leaders.loc[leaders.family.eq("neural")].index)
    selected.extend([leaders.auc_V.idxmax(), "legacy_mixed6"])
    return models.loc[list(dict.fromkeys(selected))].copy(), final


def label(model, family, final):
    if model == final:
        mode = model.split("+")[0]
        names = {
            "single": "одна модель",
            "top3": "среднее трёх моделей",
            "equal": "среднее по семействам",
            "tree_plus_neural": "дерево + нейросеть 50/50",
            "greedy_auc": "пошаговый отбор по AUC",
            "rank": "парная оптимизация весов",
            "rank_shrink": "регуляризация весов",
            "slice_rank": "веса по группам показов",
        }
        return "Итог · " + names[mode]
    if model == "tree_plus_neural":
        return "Дерево + нейросеть · 50/50"
    if model == "legacy_mixed6":
        return "Старый ансамбль · 6 CatBoost"
    if model.startswith("neural_semantic_aux"):
        return "Нейросеть · вспомогательная цель"
    return FAMILIES[family]


def decimal(value, digits=5, signed=False):
    return format(value, f"{'+' if signed else ''}.{digits}f").replace(".", ",")


def render(board, destination):
    rows, final = display_rows(board)
    metrics = ["auc_T3", "auc_V", "delta_V", "ci_low_V", "ci_high_V"]
    if not np.isfinite(rows[metrics].to_numpy()).all():
        raise ValueError("Missing or non-finite AUC or paired interval")
    if ((rows.ci_low_V > rows.delta_V) | (rows.ci_high_V < rows.delta_V)).any():
        raise ValueError("Invalid paired interval")
    ref = rows.loc["legacy_mixed6"]
    np.testing.assert_allclose(rows.auc_V - ref.auc_V, rows.delta_V, atol=1e-8)

    ink, muted, accent = "#172534", "#526473", "#006e64"
    fig, (table, forest) = plt.subplots(
        1,
        2,
        figsize=(11.8, 2.45 + 0.48 * len(rows)),
        gridspec_kw={"width_ratios": [1.32, 1]},
    )
    fig.subplots_adjust(left=0.035, right=0.972, top=0.78, bottom=0.17, wspace=0.06)
    fig.text(
        0.035, 0.945, "Качество прогноза клика", color=ink, fontsize=22, weight="bold"
    )
    fig.text(
        0.035,
        0.885,
        "ROC-AUC на двух последовательных окнах валидации"
        + {
            "raw": "",
            "history": "  ·  итог с поправкой по истории",
            "groups": "  ·  итог с поправкой по группам",
            "history_groups": "  ·  итог с поправками по истории и группам",
        }[final.split("+")[1] if "+" in final else "raw"],
        fontsize=12,
        color=muted,
    )
    table.set_xlim(0, 1)
    table.set_axis_off()
    for ax in (table, forest):
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.axhspan(-0.47, 0.47, color="#e5f3f0", zorder=-2)
    for x, name, align in [
        (0, "Рецепт или семейство", "left"),
        (0.75, "T3", "right"),
        (0.98, "V", "right"),
    ]:
        table.text(
            x,
            1.035,
            name,
            transform=table.transAxes,
            ha=align,
            color=muted,
            weight="bold",
            fontsize=11,
        )
    forest.text(
        0,
        1.035,
        "Δ AUC на V к старому ансамблю · 95% ДИ",
        transform=forest.transAxes,
        fontsize=11,
        weight="bold",
        color=muted,
    )
    forest.axvline(0, linewidth=1.1, color="#657785")
    forest.set_axisbelow(True)
    forest.grid(axis="x", color="#dce3e5", linewidth=0.7)
    forest.spines[:].set_visible(False)
    forest.set_yticks([])
    forest.tick_params(axis="x", colors=muted, width=0, labelsize=10)
    forest.xaxis.set_major_locator(MaxNLocator(nbins=5))
    forest.xaxis.set_major_formatter(FuncFormatter(lambda x, _: decimal(x, 3)))
    lower, upper = min(0, rows.ci_low_V.min()), max(0, rows.ci_high_V.max())
    span = max(0.001, upper - lower)
    forest.set_xlim(lower - span * 0.07, upper + span * 0.31)
    for i, (model, row) in enumerate(rows.iterrows()):
        color = accent if model == final else ink
        weight = "bold" if model == final else "normal"
        table.text(
            0.006,
            i,
            label(model, row.family, final),
            va="center",
            color=color,
            weight=weight,
            fontsize=11,
        )
        for x, value in [(0.75, row.auc_T3), (0.98, row.auc_V)]:
            table.text(
                x,
                i,
                decimal(value),
                va="center",
                ha="right",
                color=color,
                weight=weight,
                fontsize=11,
            )
        forest.hlines(i, row.ci_low_V, row.ci_high_V, color=color, linewidth=2)
        forest.vlines(
            [row.ci_low_V, row.ci_high_V], i - 0.09, i + 0.09, color=color, linewidth=1
        )
        forest.plot(row.delta_V, i, "o", ms=6.5, color=color)
        forest.annotate(
            decimal(row.delta_V, 4, signed=True),
            (row.ci_high_V, i),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9.5,
            weight=weight,
            color=color,
        )
    fig.text(
        0.035,
        0.077,
        "T3 — 20 октября, 16:00–24:00. V — 21 октября, 00:00–16:00. В каждом семействе показан лидер по T3.",
        color=muted,
        fontsize=9.5,
    )
    fig.text(
        0.035,
        0.036,
        "Интервалы учитывают повторные показы одному устройству при фиксированных прогнозах.",
        color=muted,
        fontsize=9.5,
    )
    destination.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(
        destination, dpi=185, facecolor="white", bbox_inches="tight", pad_inches=0.18
    )
    plt.close(fig)


if __name__ == "__main__":
    render(
        pd.read_csv(RESULTS / "open_leaderboard.csv"), RESULTS / "figures/open_auc.png"
    )
