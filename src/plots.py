"""Функции для построения графиков сравнения."""
import matplotlib.pyplot as plt
import numpy as np


def plot_variant_bars(table, metrics, title=""):
    """Столбчатые диаграммы: по одной на метрику, столбцы - варианты модели.

    table: DataFrame, индекс - названия вариантов, столбцы - метрики.
    """
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.6 * len(metrics), 4))
    axes = np.atleast_1d(axes)
    colors = ["#9aa5b1", "#4c78a8", "#f58518", "#54a24b", "#b279a2", "#e45756"]
    for ax, m in zip(axes, metrics):
        vals = table[m].values
        bars = ax.bar(range(len(vals)), vals, color=colors[:len(vals)])
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(table.index, rotation=25, ha="right")
        ax.set_title(m)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.3g}",
                    ha="center", va="bottom", fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def plot_cv_bars(cv_table, metric, lower_is_better=False, title=""):
    """Столбчатая диаграмма среднего значения метрики на CV со стандартным отклонением."""
    fig, ax = plt.subplots(figsize=(7, 3.8))
    mean, std = cv_table[f"{metric}_mean"], cv_table[f"{metric}_std"]
    ax.barh(range(len(mean)), mean.values, xerr=std.values, color="#4c78a8")
    ax.set_yticks(range(len(mean)))
    ax.set_yticklabels(mean.index)
    ax.invert_yaxis()
    ax.set_xlabel(f"{metric} (CV, среднее ± std)" + ("  - меньше = лучше" if lower_is_better else ""))
    ax.set_title(title)
    fig.tight_layout()
    plt.show()


def plot_regression_diagnostics(y_true, y_pred, title=""):
    """Предсказание vs факт и гистограмма остатков."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(y_true, y_pred, s=6, alpha=0.4)
    lim = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    axes[0].plot(lim, lim, "r--", lw=1)
    axes[0].set_xlabel("Фактическая цена"); axes[0].set_ylabel("Предсказанная цена")
    axes[0].set_title("Предсказание vs факт")
    axes[1].hist(np.asarray(y_true) - np.asarray(y_pred), bins=60, color="#4c78a8")
    axes[1].set_xlabel("Остаток (факт - предсказание)"); axes[1].set_title("Остатки")
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def plot_boosting_validation(clf, reg, Xc, yc, groups, Xr, yr):
    """Кривые стадий по одному валидационному фолду train, без доступа к test.

    Используются уже выбранные по CV конфигурации. Это иллюстрация поведения
    ансамбля, а не дополнительный подбор числа стадий.
    """
    from sklearn.base import clone
    from sklearn.compose import TransformedTargetRegressor
    from src.evaluation import get_cv, resolve_groups

    def predictions(fitted, X):
        target_wrapper = isinstance(fitted, TransformedTargetRegressor)
        pipe = fitted.regressor_ if target_wrapper else fitted
        transformed = X
        for _, step in pipe.steps[:-1]:
            transformed = step.transform(transformed)
        for pred in pipe.steps[-1][1].staged_predict(transformed):
            yield fitted.inverse_func(pred) if target_wrapper else pred

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, estimator, X, y, group, task in [
        (axes[0], clf, Xc, yc, groups, "classification"),
        (axes[1], reg, Xr, yr, resolve_groups(Xr), "regression")]:
        train, valid = next(get_cv(task, group).split(X, y, group))
        yy = np.asarray(y)
        fitted = clone(estimator).fit(X.iloc[train], yy[train])
        values = [(np.mean(p == yy[valid]) if task == "classification"
                   else np.sqrt(np.mean((p - yy[valid]) ** 2)))
                  for p in predictions(fitted, X.iloc[valid])]
        ax.plot(np.arange(1, len(values) + 1), values)
        ax.set_xlabel("Число стадий бустинга")
        ax.set_ylabel("accuracy" if task == "classification" else "RMSE, $")
        ax.set_title(("HAR" if task == "classification" else "King County") + ": validation внутри train")
    fig.tight_layout()
    plt.show()
