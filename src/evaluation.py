"""Метрики, кросс-валидация, поиск гиперпараметров и журнал результатов."""
import time
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_absolute_percentage_error, mean_squared_error,
                             precision_score, r2_score, recall_score)
from sklearn.model_selection import (GridSearchCV, GroupKFold, KFold,
                                     RandomizedSearchCV, cross_validate)
from sklearn.utils import _safe_indexing

from src.config import CV_FOLDS, RANDOM_STATE, RESULTS_FILE, N_JOBS

# Метрики, которые считаем при кросс-валидации
CLS_SCORING = {"accuracy": "accuracy", "f1_macro": "f1_macro"}
REG_SCORING = {"rmse": "neg_root_mean_squared_error",
               "mae": "neg_mean_absolute_error",
               "mape": "neg_mean_absolute_percentage_error",
               "r2": "r2"}


# ----------------------------------------------------------------------------
# Метрики на тестовой выборке
# ----------------------------------------------------------------------------
def classification_metrics(y_true, y_pred):
    return {"accuracy": accuracy_score(y_true, y_pred),
            "f1_macro": f1_score(y_true, y_pred, average="macro"),
            "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
            "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0)}


def regression_metrics(y_true, y_pred):
    return {"rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": mean_absolute_error(y_true, y_pred),
            "r2": r2_score(y_true, y_pred),
            "mape": mean_absolute_percentage_error(y_true, y_pred) * 100}


def evaluate_model(model, X_train, y_train, X_test, y_test, task,
                   fit=True, fit_time=None):
    """Обучает (при fit=True) модель и считает метрики на тесте.

    Возвращает (словарь метрик с временем обучения и предсказания, y_pred).
    """
    if task not in {"classification", "regression"}:
        raise ValueError("Неизвестная задача: " + task)
    if fit:
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    y_pred = model.predict(X_test)
    predict_time = time.perf_counter() - t0
    if not np.isfinite(np.asarray(y_pred, dtype=float)).all():
        raise ValueError("Модель вернула нечисловые или бесконечные предсказания")
    fn = classification_metrics if task == "classification" else regression_metrics
    row = fn(y_test, y_pred)
    row["fit_time_s"] = fit_time
    row["predict_time_s"] = predict_time
    return row, y_pred


# ----------------------------------------------------------------------------
# Кросс-валидация и подбор гиперпараметров
# ----------------------------------------------------------------------------
def get_cv(task, groups=None):
    """GroupKFold для групп; KFold применяется только к данным без групп."""
    if groups is not None:
        return GroupKFold(n_splits=CV_FOLDS)
    return KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def resolve_groups(X, groups=None):
    """В King County группа — id дома; у HAR группы передаются явно."""
    if groups is None and isinstance(X, pd.DataFrame) and "id" in X.columns:
        return X["id"].to_numpy()
    return groups


def cv_compare(models, X, y, task, groups=None, n_jobs=1):
    """Сравнивает несколько конфигураций на кросс-валидации (только train!).

    models: {название: estimator}. Возвращает таблицу mean/std метрик.
    """
    scoring = CLS_SCORING if task == "classification" else REG_SCORING
    groups = resolve_groups(X, groups)
    n_jobs = N_JOBS if n_jobs == -1 else n_jobs
    cv = get_cv(task, groups)
    rows = {}
    for name, est in models.items():
        res = cross_validate(est, X, y, cv=cv, scoring=scoring, groups=groups,
                             n_jobs=n_jobs, error_score="raise",
                             return_estimator=True, return_indices=True)
        row = {}
        for m, scorer in scoring.items():
            sign = -1 if scorer.startswith("neg_") else 1
            vals = sign * res[f"test_{m}"]
            if m == "mape":
                vals = 100 * vals  # в процентах, как в тестовых таблицах
            row[f"{m}_mean"], row[f"{m}_std"] = vals.mean(), vals.std()
        row["fit_time_s"] = res["fit_time"].mean()
        # score_time включает вычисление метрик и не равен времени predict.
        # Повторно предсказываем только валидационные объекты уже обученными моделями.
        timings = []
        for fitted, valid in zip(res["estimator"], res["indices"]["test"]):
            X_valid = _safe_indexing(X, valid)
            started = time.perf_counter()
            fitted.predict(X_valid)
            timings.append(time.perf_counter() - started)
        row["predict_time_s"] = np.mean(timings)
        rows[name] = row
    return pd.DataFrame(rows).T


def tune(estimator, param_grid, task, X, y, groups=None, search="grid",
         n_iter=8, n_jobs=-1):
    """GridSearchCV / RandomizedSearchCV с правильной кросс-валидацией."""
    groups = resolve_groups(X, groups)
    cv = get_cv(task, groups)
    n_jobs = N_JOBS if n_jobs == -1 else n_jobs
    scoring = "f1_macro" if task == "classification" else "neg_root_mean_squared_error"
    if search == "grid":
        gs = GridSearchCV(estimator, param_grid, cv=cv, scoring=scoring,
                          n_jobs=n_jobs, refit=True, error_score="raise")
    else:
        gs = RandomizedSearchCV(estimator, param_grid, n_iter=n_iter, cv=cv,
                                scoring=scoring, n_jobs=n_jobs, refit=True,
                                random_state=RANDOM_STATE, error_score="raise")
    gs.fit(X, y, groups=groups)
    return gs


def strip_prefix(params, prefix, allowed=None):
    """Достаёт из best_params_ параметры модели без префикса пайплайна."""
    out = {k[len(prefix):]: v for k, v in params.items() if k.startswith(prefix)}
    if allowed is not None:
        out = {k: v for k, v in out.items() if k in allowed}
    return out


# ----------------------------------------------------------------------------
# Журнал результатов (results/results.csv) - его читает итоговый ноутбук
# ----------------------------------------------------------------------------
def log_result(lab, algorithm, variant, task, dataset, metrics, params=None):
    """Записывает/обновляет строку результата в results/results.csv."""
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    row = {"lab": lab, "algorithm": algorithm, "variant": variant,
           "task": task, "dataset": dataset,
           "run_id": os.environ.get("LAB_RUN_ID", "interactive"),
           "params": json.dumps(params or {}, ensure_ascii=False, default=str)}
    row.update(metrics)
    new = pd.DataFrame([row])
    if RESULTS_FILE.exists():
        old = pd.read_csv(RESULTS_FILE)
        key = ["lab", "variant", "task"]
        mask = np.ones(len(old), dtype=bool)
        for k in key:
            mask &= (old[k] == row[k]).values
        old = old[~mask]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(RESULTS_FILE, index=False)
    return pd.DataFrame([row])


def load_results():
    df = pd.read_csv(RESULTS_FILE)
    if df.duplicated(["lab", "variant", "task"]).any():
        raise ValueError("В журнале есть повторяющиеся результаты")
    return df


def compare_variants(lab, task, variants):
    """Таблица сравнения нескольких вариантов одной лабораторной."""
    df = load_results()
    df = df[(df["lab"] == lab) & (df["task"] == task) & (df["variant"].isin(variants))]
    cols = (["accuracy", "f1_macro", "precision_macro", "recall_macro"]
            if task == "classification" else ["rmse", "mae", "r2", "mape"])
    out = df.set_index("variant")[cols + ["fit_time_s", "predict_time_s"]]
    return out.reindex([v for v in variants if v in out.index])
