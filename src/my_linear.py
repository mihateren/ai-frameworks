"""Собственные реализации линейной (Ridge) и логистической регрессий (numpy)."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y


class MyLinearRegression(RegressorMixin, BaseEstimator):
    """Линейная регрессия по методу наименьших квадратов с L2-регуляризацией.

    Минимизируется ||y - Xw - b||^2 + alpha * ||w||^2 (свободный член b не
    штрафуется - так же, как в sklearn.linear_model.Ridge).
    Решение через SVD центрированной матрицы признаков. Это не возводит
    число обусловленности в квадрат, в отличие от нормального уравнения.
    При alpha=0 получается обычная линейная регрессия (OLS).
    """

    def __init__(self, alpha=0.0):
        self.alpha = alpha

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=np.float64, y_numeric=True)
        if self.alpha < 0:
            raise ValueError("alpha должна быть неотрицательной")
        # центрируем данные - тогда свободный член вычисляется отдельно и не штрафуется
        self._x_mean = X.mean(axis=0)
        self._y_mean = y.mean()
        Xc, yc = X - self._x_mean, y - self._y_mean
        U, singular, Vt = np.linalg.svd(Xc, full_matrices=False)
        if self.alpha == 0:
            cutoff = np.finfo(float).eps * max(Xc.shape) * singular[0]
            factors = np.divide(1.0, singular, out=np.zeros_like(singular),
                                where=singular > cutoff)
        else:
            factors = singular / (singular ** 2 + self.alpha)
        self.coef_ = Vt.T @ (factors * (U.T @ yc))
        self.intercept_ = self._y_mean - self._x_mean @ self.coef_
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        check_is_fitted(self, "coef_")
        X = check_array(X, dtype=np.float64)
        return X @ self.coef_ + self.intercept_


def _softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)    # вычитаем максимум для устойчивости
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


class MyLogisticRegression(ClassifierMixin, BaseEstimator):
    """Мультиномиальная логистическая регрессия (softmax) c L2-регуляризацией.

    Функция потерь (как в sklearn):  mean(кросс-энтропия) + ||W||^2 / (2*C*n),
    поэтому параметр C сопоставим с C из sklearn.LogisticRegression.
    Оптимизация — L-BFGS с ограниченной памятью и поиском шага Армихо.
    Двухцикловая рекурсия, градиент и поиск шага реализованы вручную на numpy.
    """

    def __init__(self, C=1.0, max_iter=2000, tol=1e-6, history_size=10):
        self.C = C
        self.max_iter = max_iter
        self.tol = tol
        self.history_size = history_size

    def _loss(self, P, Y, W, n):
        ce = -np.mean(np.sum(Y * np.log(np.clip(P, 1e-15, 1.0)), axis=1))
        return ce + (W ** 2).sum() / (2.0 * self.C * n)

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=np.float64)
        if self.C <= 0 or self.max_iter < 1 or self.tol <= 0 or self.history_size < 1:
            raise ValueError("C, max_iter, tol и history_size должны быть положительными")
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n, d = X.shape
        K = len(self.classes_)
        Y = np.eye(K)[y_idx]                       # one-hot матрица ответов
        if K < 2:
            raise ValueError("Для логистической регрессии нужны хотя бы два класса")

        def value_gradient(theta):
            W, b = theta[:d * K].reshape(d, K), theta[d * K:]
            logits = X @ W + b
            shifted = logits - logits.max(axis=1, keepdims=True)
            exp_z = np.exp(shifted)
            normalizer = exp_z.sum(axis=1, keepdims=True)
            P = exp_z / normalizer
            loss = np.mean(np.log(normalizer[:, 0]) - shifted[np.arange(n), y_idx])
            loss += np.sum(W * W) / (2 * self.C * n)
            residual = (P - Y) / n
            gradient = np.r_[(X.T @ residual + W / (self.C * n)).ravel(), residual.sum(axis=0)]
            return loss, gradient

        theta = np.zeros((d + 1) * K)
        value, gradient = value_gradient(theta)
        self.loss_history_, history = [float(value)], []
        self.converged_ = False
        for iteration in range(self.max_iter):
            if np.linalg.norm(gradient, ord=np.inf) <= self.tol:
                self.converged_ = True
                break
            # Двухцикловая рекурсия: умножение на приближение обратного гессиана.
            q = gradient.copy()
            alphas = []
            for s, delta, rho in reversed(history):
                a = rho * np.dot(s, q)
                alphas.append(a)
                q -= a * delta
            if history:
                s, delta, _ = history[-1]
                q *= np.dot(s, delta) / np.dot(delta, delta)
            for (s, delta, rho), a in zip(history, reversed(alphas)):
                q += s * (a - rho * np.dot(delta, q))
            direction = -q
            slope = np.dot(gradient, direction)
            if slope >= 0:
                direction, slope, history = -gradient, -np.dot(gradient, gradient), []
            step = min(1.0, 1.0 / max(1.0, np.linalg.norm(gradient))) if not history else 1.0
            for _ in range(60):
                candidate = theta + step * direction
                new_value, new_gradient = value_gradient(candidate)
                if np.isfinite(new_value) and new_value <= value + 1e-4 * step * slope:
                    break
                step *= 0.5
            else:
                raise RuntimeError("Поиск шага L-BFGS не сошёлся")
            s, delta = candidate - theta, new_gradient - gradient
            curvature = np.dot(s, delta)
            if curvature > 1e-14:
                history.append((s, delta, 1.0 / curvature))
                history = history[-self.history_size:]
            theta, value, gradient = candidate, new_value, new_gradient
            self.loss_history_.append(float(value))
        self.n_iter_ = len(self.loss_history_) - 1
        self.gradient_norm_ = float(np.linalg.norm(gradient, ord=np.inf))
        self.converged_ = self.gradient_norm_ <= self.tol
        if not self.converged_:
            import warnings
            from sklearn.exceptions import ConvergenceWarning
            warnings.warn("Собственная логистическая регрессия не достигла заданного tol", ConvergenceWarning)
        self.coef_ = theta[:d * K].reshape(d, K).T
        self.intercept_ = theta[d * K:]
        self.n_features_in_ = d
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "coef_")
        X = check_array(X, dtype=np.float64)
        return _softmax(X @ self.coef_.T + self.intercept_)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
