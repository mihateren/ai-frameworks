"""Собственная реализация дерева решений CART (классификация и регрессия).

Особенности реализации
----------------------
* Критерий разбиения: Gini (классификация) и MSE (регрессия). Оба критерия
  сводятся к одной формуле: для разбиения на левую (L) и правую (R) части
  нужно максимизировать   sum_k S_L[k]^2 / n_L  +  sum_k S_R[k]^2 / n_R,
  где S - сумма целевых векторов в части (для классификации - one-hot
  вектора, т.е. счётчики классов; для регрессии - просто сумма y).
* Для скорости используется гистограммный подход (как в LightGBM):
  каждый признак один раз разбивается на n_bins квантильных корзин, а
  кандидатами в пороги служат границы корзин. Если у признака уникальных
  значений не больше n_bins, перебираются все возможные пороги (точно как в
  классическом CART). Для остальных признаков перебор приближённый.
* Дерево хранится в виде numpy-массивов; предсказание векторизовано.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y


# ----------------------------------------------------------------------------
# Квантильное разбиение признаков на корзины
# ----------------------------------------------------------------------------
class QuantileBinner:
    """Хранит пороги (edges_) для каждого признака и переводит X в номера корзин."""

    def __init__(self, n_bins=64):
        self.n_bins = n_bins

    def fit(self, X):
        if not isinstance(self.n_bins, (int, np.integer)) or self.n_bins < 2:
            raise ValueError("n_bins должно быть целым числом не меньше 2")
        self.edges_ = []
        for j in range(X.shape[1]):
            col = X[:, j]
            u = np.unique(col)
            if len(u) <= self.n_bins:
                e = (u[:-1] + u[1:]) / 2.0       # середины между соседними значениями
            else:
                q = np.quantile(col, np.linspace(0, 1, self.n_bins + 1)[1:-1])
                e = np.unique(q)
            self.edges_.append(e)
        return self

    def transform(self, X):
        dtype = np.uint8 if self.n_bins <= 256 else (np.uint16 if self.n_bins <= 65536 else np.uint32)
        Xb = np.empty(X.shape, dtype=dtype)
        for j, e in enumerate(self.edges_):
            # корзина = число порогов, строго меньших x  =>  "bin <= b" эквивалентно "x <= edges[b]"
            Xb[:, j] = np.searchsorted(e, X[:, j], side="left")
        return Xb


# ----------------------------------------------------------------------------
# Структура дерева
# ----------------------------------------------------------------------------
class _Tree:
    """Дерево в виде массивов. feature[i] = -1 означает лист."""

    def __init__(self, feature, threshold, left, right, value):
        self.feature = np.asarray(feature, dtype=np.int64)
        self.threshold = np.asarray(threshold, dtype=np.float64)
        self.left = np.asarray(left, dtype=np.int64)
        self.right = np.asarray(right, dtype=np.int64)
        self.value = np.asarray(value, dtype=np.float64)   # (n_nodes, K)

    def apply(self, X):
        """Возвращает индекс листа для каждого объекта."""
        node = np.zeros(len(X), dtype=np.int64)
        while True:
            f = self.feature[node]
            rows = np.where(f >= 0)[0]
            if len(rows) == 0:
                return node
            nd = node[rows]
            go_left = X[rows, f[rows]] <= self.threshold[nd]
            node[rows] = np.where(go_left, self.left[nd], self.right[nd])

    def predict_value(self, X):
        return self.value[self.apply(X)]


# ----------------------------------------------------------------------------
# Гистограммы и поиск лучшего разбиения
# ----------------------------------------------------------------------------
def _hist_class(Xb_sub, y_int, n_bins, K):
    """Счётчики классов по (признак, корзина): массив (F, B, K)."""
    n, F = Xb_sub.shape
    key = ((Xb_sub.astype(np.int32) + (np.arange(F, dtype=np.int32) * n_bins)[None, :]) * K
           + y_int[:, None].astype(np.int32))
    counts = np.bincount(key.ravel(), minlength=F * n_bins * K).astype(np.float64)
    S = counts.reshape(F, n_bins, K)
    return S, S.sum(axis=2)


def _hist_reg(Xb_sub, y, n_bins):
    """Суммы y и число объектов по (признак, корзина): (F, B, 1) и (F, B)."""
    n, F = Xb_sub.shape
    flat = (Xb_sub.astype(np.int32) + (np.arange(F, dtype=np.int32) * n_bins)[None, :]).ravel()
    w = np.broadcast_to(y[:, None], (n, F)).ravel()
    S = np.bincount(flat, weights=w, minlength=F * n_bins).reshape(F, n_bins, 1)
    N = np.bincount(flat, minlength=F * n_bins).astype(np.float64).reshape(F, n_bins)
    return S, N


def _best_split(S, N, min_leaf):
    """Лучший порог по гистограммам. Возвращает (признак, корзина, прирост критерия)."""
    SL, NL = np.cumsum(S, axis=1), np.cumsum(N, axis=1)   # левая часть: корзины <= b
    S_tot, N_tot = SL[:, -1:, :], NL[:, -1:]
    SR, NR = S_tot - SL, N_tot - NL
    valid = (NL >= min_leaf) & (NR >= min_leaf)
    with np.errstate(divide="ignore", invalid="ignore"):
        score = (SL ** 2).sum(2) / NL + (SR ** 2).sum(2) / NR
    score = np.where(valid, score, -np.inf)
    f, b = np.unravel_index(np.argmax(score), score.shape)
    parent = (S_tot[0, 0] ** 2).sum() / N_tot[0, 0]
    return f, b, score[f, b] - parent


def _resolve_max_features(max_features, F):
    if max_features is None:
        return F
    if max_features == "sqrt":
        return max(1, int(np.sqrt(F)))
    if max_features == "log2":
        return max(1, int(np.log2(F)))
    if isinstance(max_features, float):
        return max(1, int(max_features * F))
    return max(1, min(int(max_features), F))


def grow_tree(Xb, edges, y, task, n_classes, idx, max_depth, min_samples_split,
              min_samples_leaf, max_features, n_bins, seed):
    """Строит дерево на объектах idx (допускаются повторы - для bootstrap).

    task = 'clf': y - целые метки 0..K-1;  task = 'reg': y - вещественные.
    """
    rng = np.random.RandomState(seed)
    F = Xb.shape[1]
    K = n_classes if task == "clf" else 1
    mtry = _resolve_max_features(max_features, F)
    feature, threshold, left, right, value = [], [], [], [], []

    def new_node(node_idx):
        """Создаёт узел-лист и возвращает его номер."""
        if task == "clf":
            cnt = np.bincount(y[node_idx], minlength=K).astype(np.float64)
            val = cnt / cnt.sum()
        else:
            val = np.array([y[node_idx].mean()])
        feature.append(-1); threshold.append(0.0); left.append(-1); right.append(-1)
        value.append(val)
        return len(feature) - 1

    root = new_node(idx)
    stack = [(root, idx, 0)]
    while stack:
        node, nidx, depth = stack.pop()
        n = len(nidx)
        if ((max_depth is not None and depth >= max_depth)
                or n < min_samples_split or n < 2 * min_samples_leaf):
            continue
        if task == "clf":
            if value[node].max() >= 1.0:          # узел чистый
                continue
        elif np.ptp(y[nidx]) == 0:
            continue
        feats = (rng.choice(F, mtry, replace=False) if mtry < F else np.arange(F))
        sub = Xb[np.ix_(nidx, feats)]
        if task == "clf":
            S, N = _hist_class(sub, y[nidx], n_bins, K)
        else:
            # Центрирование не меняет лучший порог, но устраняет вычитание
            # больших близких чисел при расчёте выигрыша по ценам домов.
            S, N = _hist_reg(sub, y[nidx] - y[nidx].mean(), n_bins)
        fl, b, gain = _best_split(S, N, min_samples_leaf)
        # Нулевой выигрыш допустим: например, XOR разделяется только на глубине 2.
        if not np.isfinite(gain) or gain < -1e-10:
            continue
        f = feats[fl]
        mask = Xb[nidx, f] <= b
        l_idx, r_idx = nidx[mask], nidx[~mask]
        feature[node], threshold[node] = int(f), float(edges[f][b])
        left[node], right[node] = new_node(l_idx), new_node(r_idx)
        stack.append((left[node], l_idx, depth + 1))
        stack.append((right[node], r_idx, depth + 1))
    return _Tree(feature, threshold, left, right, value)


# ----------------------------------------------------------------------------
# sklearn-совместимые оценщики
# ----------------------------------------------------------------------------
class _BaseTree(BaseEstimator):
    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features=None, n_bins=64, random_state=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.n_bins = n_bins
        self.random_state = random_state

    def _build(self, X, y_enc, task, K):
        binner = QuantileBinner(self.n_bins).fit(X)
        Xb = binner.transform(X)
        seed = 0 if self.random_state is None else int(self.random_state)
        self.tree_ = grow_tree(Xb, binner.edges_, y_enc, task, K, np.arange(len(X)),
                               self.max_depth, self.min_samples_split,
                               self.min_samples_leaf, self.max_features,
                               self.n_bins, seed)
        self.n_features_in_ = X.shape[1]
        return self

    @property
    def node_count_(self):
        return len(self.tree_.feature)


class MyDecisionTreeClassifier(ClassifierMixin, _BaseTree):
    """Дерево решений для классификации (критерий Gini)."""

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=np.float64)
        self.classes_, y_int = np.unique(y, return_inverse=True)
        return self._build(X, y_int, "clf", len(self.classes_))

    def predict_proba(self, X):
        check_is_fitted(self, "tree_")
        return self.tree_.predict_value(check_array(X, dtype=np.float64))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class MyDecisionTreeRegressor(RegressorMixin, _BaseTree):
    """Дерево решений для регрессии (критерий MSE)."""

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=np.float64, y_numeric=True)
        return self._build(X, y.astype(np.float64), "reg", 1)

    def predict(self, X):
        check_is_fitted(self, "tree_")
        return self.tree_.predict_value(check_array(X, dtype=np.float64))[:, 0]
