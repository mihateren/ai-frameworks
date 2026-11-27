"""Собственная реализация градиентного бустинга над деревьями (Friedman, 2001).

Регрессия:      функция потерь MSE; на каждом шаге дерево аппроксимирует
                остатки y - F(x), F(x) <- F(x) + learning_rate * дерево(x).
Классификация:  многоклассовая логистическая функция потерь (softmax).
                На каждом шаге для каждого класса k строится дерево по
                остаткам (Y_k - p_k); значения в листьях пересчитываются
                одношаговым методом Ньютона (как в sklearn):
                    gamma = (K-1)/K * sum(r) / sum(|r| * (1 - |r|)).
Базовые модели - регрессионные деревья из src/my_tree.py (неглубокие).
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from src.my_tree import QuantileBinner, grow_tree


def _softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


class _BaseGB(BaseEstimator):
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3,
                 min_samples_split=2, min_samples_leaf=1, subsample=1.0,
                 max_features=None, n_bins=64, random_state=None):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.max_features = max_features
        self.n_bins = n_bins
        self.random_state = random_state

    def _prepare(self, X):
        self._binner = QuantileBinner(self.n_bins).fit(X)
        self._rng = np.random.RandomState(0 if self.random_state is None else self.random_state)
        return self._binner.transform(X)

    def _sample_idx(self, n):
        """Подвыборка объектов для очередного дерева (stochastic gradient boosting)."""
        if self.subsample >= 1.0:
            return np.arange(n)
        return np.sort(self._rng.choice(n, max(2, int(self.subsample * n)), replace=False))

    def _tree(self, Xb, r, idx):
        return grow_tree(Xb, self._binner.edges_, r, "reg", 1, idx, self.max_depth,
                         self.min_samples_split, self.min_samples_leaf,
                         self.max_features, self.n_bins,
                         int(self._rng.randint(0, 2 ** 31 - 1)))


class MyGradientBoostingRegressor(RegressorMixin, _BaseGB):
    """Градиентный бустинг для регрессии (MSE)."""

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=np.float64, y_numeric=True)
        y = y.astype(np.float64)
        Xb = self._prepare(X)
        self.init_ = y.mean()                         # начальное приближение - среднее
        F = np.full(len(y), self.init_)
        self.trees_ = []
        for _ in range(self.n_estimators):
            r = y - F                                 # антиградиент MSE = остатки
            tree = self._tree(Xb, r, self._sample_idx(len(y)))
            F += self.learning_rate * tree.predict_value(X)[:, 0]
            self.trees_.append(tree)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        check_is_fitted(self, "trees_")
        X = check_array(X, dtype=np.float64)
        F = np.full(len(X), self.init_)
        for tree in self.trees_:
            F += self.learning_rate * tree.predict_value(X)[:, 0]
        return F


class MyGradientBoostingClassifier(ClassifierMixin, _BaseGB):
    """Градиентный бустинг для многоклассовой классификации (softmax-потери)."""

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=np.float64)
        self.classes_, y_int = np.unique(y, return_inverse=True)
        K, n = len(self.classes_), len(y)
        Y = np.eye(K)[y_int]
        Xb = self._prepare(X)
        prior = np.clip(Y.mean(axis=0), 1e-12, 1.0)
        self.init_ = np.log(prior)                    # начальные логиты - лог-априорные вероятности
        F = np.tile(self.init_, (n, 1))
        self.trees_ = []
        for _ in range(self.n_estimators):
            P = _softmax(F)                           # вероятности до обновления шага
            idx = self._sample_idx(n)
            stage = []
            for k in range(K):
                r = Y[:, k] - P[:, k]                 # антиградиент логистических потерь
                tree = self._tree(Xb, r, idx)
                leaves = tree.apply(X)
                # шаг Ньютона для значений в листьях (по объектам подвыборки)
                num = np.bincount(leaves[idx], weights=r[idx], minlength=len(tree.feature))
                den = np.bincount(leaves[idx], weights=np.abs(r[idx]) * (1 - np.abs(r[idx])),
                                  minlength=len(tree.feature))
                gamma = np.where(den > 1e-12, (K - 1) / K * num / np.maximum(den, 1e-12), 0.0)
                tree.value = gamma[:, None]
                F[:, k] += self.learning_rate * gamma[leaves]
                stage.append(tree)
            self.trees_.append(stage)
        self.n_features_in_ = X.shape[1]
        return self

    def _raw(self, X):
        X = check_array(X, dtype=np.float64)
        F = np.tile(self.init_, (len(X), 1))
        for stage in self.trees_:
            for k, tree in enumerate(stage):
                F[:, k] += self.learning_rate * tree.predict_value(X)[:, 0]
        return F

    def predict_proba(self, X):
        check_is_fitted(self, "trees_")
        return _softmax(self._raw(X))

    def predict(self, X):
        return self.classes_[np.argmax(self._raw(X), axis=1)]
