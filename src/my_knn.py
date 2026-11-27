"""Собственная реализация метода k ближайших соседей (классификация и регрессия).

Только numpy: перебор всех обучающих объектов (brute force), расстояния
считаются блоками, чтобы не хранить матрицу целиком в памяти.
Для манхэттенского расстояния (p=1) используется scipy.spatial.distance.cdist
(только вычисление матрицы расстояний, поиск соседей и голосование - наши).
"""
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y


class _BaseKNN(BaseEstimator):
    def __init__(self, n_neighbors=5, weights="uniform", p=2, chunk_size=500):
        self.n_neighbors = n_neighbors
        self.weights = weights        # 'uniform' | 'distance'
        self.p = p                    # 1 - манхэттенское, 2 - евклидово
        self.chunk_size = chunk_size

    def _distances(self, A):
        """Матрица расстояний между блоком A и обучающей выборкой."""
        if self.p == 2:
            # ||a-b||^2 = ||a||^2 + ||b||^2 - 2ab (быстро через матричное умножение)
            d2 = (A ** 2).sum(1)[:, None] + self._sq_norms[None, :] - 2.0 * A @ self._X.T
            return np.sqrt(np.maximum(d2, 0.0))
        if self.p == 1:
            return cdist(A, self._X, metric="cityblock")
        raise ValueError("p должно быть 1 или 2")

    def _neighbors(self, X):
        """Для каждого объекта X возвращает индексы k соседей и расстояния до них."""
        k = min(self.n_neighbors, len(self._X))
        idx_all, dist_all = [], []
        for s in range(0, len(X), self.chunk_size):
            D = self._distances(X[s:s + self.chunk_size])
            # argpartition находит k наименьших без полной сортировки
            part = np.argpartition(D, k - 1, axis=1)[:, :k]
            d_part = np.take_along_axis(D, part, axis=1)
            order = np.argsort(d_part, axis=1)           # сортируем только k штук
            idx_all.append(np.take_along_axis(part, order, axis=1))
            dist_all.append(np.take_along_axis(d_part, order, axis=1))
        return np.vstack(idx_all), np.vstack(dist_all)

    def _weights(self, dist):
        if self.weights == "uniform":
            return np.ones_like(dist)
        if self.weights == "distance":
            w = 1.0 / np.maximum(dist, 1e-12)
            # если есть точное совпадение, учитываем только совпавшие объекты
            exact = (dist < 1e-12)
            has_exact = exact.any(axis=1)
            w[has_exact] = exact[has_exact].astype(float)
            return w
        raise ValueError("weights должно быть 'uniform' или 'distance'")


class MyKNeighborsClassifier(ClassifierMixin, _BaseKNN):
    """KNN-классификатор: взвешенное голосование k ближайших соседей."""

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=np.float64)
        self.classes_, self._y = np.unique(y, return_inverse=True)
        self._X = X
        self._sq_norms = (X ** 2).sum(1)
        self.n_features_in_ = X.shape[1]     # публичный атрибут: по нему sklearn понимает, что модель обучена
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "_X")
        X = check_array(X, dtype=np.float64)
        idx, dist = self._neighbors(X)
        w = self._weights(dist)
        labels = self._y[idx]                       # (m, k) классы соседей
        proba = np.zeros((len(X), len(self.classes_)))
        for c in range(len(self.classes_)):         # сумма весов соседей каждого класса
            proba[:, c] = (w * (labels == c)).sum(axis=1)
        return proba / proba.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class MyKNeighborsRegressor(RegressorMixin, _BaseKNN):
    """KNN-регрессор: (взвешенное) среднее целевых значений k соседей."""

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=np.float64, y_numeric=True)
        self._X, self._y = X, y.astype(np.float64)
        self._sq_norms = (X ** 2).sum(1)
        self.n_features_in_ = X.shape[1]     # публичный атрибут: по нему sklearn понимает, что модель обучена
        return self

    def predict(self, X):
        check_is_fitted(self, "_X")
        X = check_array(X, dtype=np.float64)
        idx, dist = self._neighbors(X)
        w = self._weights(dist)
        return (w * self._y[idx]).sum(axis=1) / w.sum(axis=1)
