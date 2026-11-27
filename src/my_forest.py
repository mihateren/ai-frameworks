"""Собственная реализация случайного леса (бэггинг деревьев CART).

Каждое дерево строится на bootstrap-выборке (выбор с возвращением) и на
каждом разбиении рассматривает случайное подмножество признаков
(max_features). Предсказание: усреднение вероятностей (классификация) или
значений (регрессия). Деревья строятся параллельно через joblib.
Использует построитель деревьев из src/my_tree.py.
"""
import numpy as np
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from src.my_tree import QuantileBinner, grow_tree


class _BaseForest(BaseEstimator):
    def __init__(self, n_estimators=100, max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, max_features="sqrt", bootstrap=True,
                 n_bins=64, n_jobs=-1, random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.n_bins = n_bins
        self.n_jobs = n_jobs
        self.random_state = random_state

    def _fit_forest(self, X, y_enc, task, K):
        n = len(X)
        binner = QuantileBinner(self.n_bins).fit(X)      # корзины общие для всех деревьев
        Xb = binner.transform(X)
        rng = np.random.RandomState(0 if self.random_state is None else self.random_state)
        seeds = rng.randint(0, 2 ** 31 - 1, size=self.n_estimators)
        # индексы bootstrap-выборок (с повторами) для каждого дерева
        samples = [rng.randint(0, n, n) if self.bootstrap else np.arange(n)
                   for _ in range(self.n_estimators)]
        self.trees_ = Parallel(n_jobs=self.n_jobs)(
            delayed(grow_tree)(Xb, binner.edges_, y_enc, task, K, samples[i],
                               self.max_depth, self.min_samples_split,
                               self.min_samples_leaf, self.max_features,
                               self.n_bins, int(seeds[i]))
            for i in range(self.n_estimators))
        self.n_features_in_ = X.shape[1]
        return self

    def _mean_value(self, X):
        check_is_fitted(self, "trees_")
        X = check_array(X, dtype=np.float64)
        return np.mean([t.predict_value(X) for t in self.trees_], axis=0)


class MyRandomForestClassifier(ClassifierMixin, _BaseForest):
    """Случайный лес для классификации (усреднение вероятностей деревьев)."""

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=np.float64)
        self.classes_, y_int = np.unique(y, return_inverse=True)
        return self._fit_forest(X, y_int, "clf", len(self.classes_))

    def predict_proba(self, X):
        return self._mean_value(X)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class MyRandomForestRegressor(RegressorMixin, _BaseForest):
    """Случайный лес для регрессии (усреднение предсказаний деревьев).

    По умолчанию max_features=1.0 (все признаки), как в sklearn.
    """

    def __init__(self, n_estimators=100, max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, max_features=1.0, bootstrap=True,
                 n_bins=64, n_jobs=-1, random_state=None):
        super().__init__(n_estimators, max_depth, min_samples_split,
                         min_samples_leaf, max_features, bootstrap,
                         n_bins, n_jobs, random_state)

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=np.float64, y_numeric=True)
        return self._fit_forest(X, y.astype(np.float64), "reg", 1)

    def predict(self, X):
        return self._mean_value(X)[:, 0]
