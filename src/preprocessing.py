"""Препроцессинг и сборка пайплайнов для обоих датасетов."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_STATE


# ----------------------------------------------------------------------------
# King County: признаки
# ----------------------------------------------------------------------------
class HouseBaselineFeatures(BaseEstimator, TransformerMixin):
    """Бейзлайн: только удаляем нечисловую дату и идентификатор.

    Остальные столбцы (в т.ч. zipcode как число) остаются как есть.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.drop(columns=["id", "date"])


class HouseFeatureEngineer(BaseEstimator, TransformerMixin):
    """Формирование новых признаков для King County.

    zipcode: 'drop'   - удалить (числовой почтовый индекс не имеет смысла),
             'onehot' - one-hot кодирование (категории запоминаются в fit).
    """
    SEATTLE_LAT, SEATTLE_LON = 47.6062, -122.3321  # центр Сиэтла

    def __init__(self, zipcode="drop"):
        self.zipcode = zipcode

    def fit(self, X, y=None):
        if self.zipcode == "onehot":
            self.zip_categories_ = sorted(X["zipcode"].unique())
        return self

    def transform(self, X):
        df = X.copy()
        sold = pd.to_datetime(df["date"].str[:8], format="%Y%m%d")
        df["sale_year"] = sold.dt.year
        df["sale_month"] = sold.dt.month
        # выброс: в данных есть дом с 33 спальнями - ограничиваем сверху
        df["bedrooms"] = df["bedrooms"].clip(upper=10)
        df["house_age"] = df["sale_year"] - df["yr_built"]
        df["was_renovated"] = (df["yr_renovated"] > 0).astype(int)
        df["years_since_reno"] = np.where(df["yr_renovated"] > 0,
                                          df["sale_year"] - df["yr_renovated"],
                                          df["house_age"])
        df["has_basement"] = (df["sqft_basement"] > 0).astype(int)
        df["total_rooms"] = df["bedrooms"] + df["bathrooms"]
        df["living_per_lot"] = df["sqft_living"] / df["sqft_lot"]
        df["log_sqft_living"] = np.log1p(df["sqft_living"])
        df["log_sqft_lot"] = np.log1p(df["sqft_lot"])
        # расстояние до центра Сиэтла (км, приближённо)
        dlat = (df["lat"] - self.SEATTLE_LAT) * 111.0
        dlon = (df["long"] - self.SEATTLE_LON) * 111.0 * np.cos(np.radians(self.SEATTLE_LAT))
        df["dist_center_km"] = np.sqrt(dlat ** 2 + dlon ** 2)
        df["grade_x_living"] = df["grade"] * df["sqft_living"]
        df = df.drop(columns=["id", "date"])
        if self.zipcode == "onehot":
            # Неизвестный на fit район кодируется нулевым вектором.
            # Явно заменяем такие значения на NA перед созданием Categorical.
            known_zip = df["zipcode"].where(df["zipcode"].isin(self.zip_categories_))
            z = pd.Categorical(known_zip, categories=self.zip_categories_)
            dummies = pd.get_dummies(z, prefix="zip", dtype=float)
            dummies.index = df.index
            df = pd.concat([df.drop(columns=["zipcode"]), dummies], axis=1)
        else:
            df = df.drop(columns=["zipcode"])
        df.columns = df.columns.astype(str)
        return df


def make_house_pipeline(model, features="base", scale=False, log_target=False):
    """Собирает пайплайн для King County.

    features:   'base' | 'engineered' | 'engineered_zip'
    scale:      применять StandardScaler
    log_target: обучать на log1p(price), предсказания возвращаются в долларах
    Пайплайн всегда принимает "сырой" DataFrame (с id и date).
    """
    fe = {"base": HouseBaselineFeatures(),
          "engineered": HouseFeatureEngineer("drop"),
          "engineered_zip": HouseFeatureEngineer("onehot")}[features]
    steps = [("features", fe)]
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", model))
    pipe = Pipeline(steps)
    if log_target:
        return TransformedTargetRegressor(regressor=pipe, func=np.log1p,
                                          inverse_func=np.expm1)
    return pipe


def house_prefix(log_target):
    """Префикс имён гиперпараметров модели внутри пайплайна."""
    return "regressor__model__" if log_target else "model__"


# ----------------------------------------------------------------------------
# HAR: пайплайн
# ----------------------------------------------------------------------------
def make_har_pipeline(model, scale=False, reduce=None, reduce_param=None):
    """Собирает пайплайн для HAR.

    scale:        применять StandardScaler
    reduce:       None | 'pca' (reduce_param = доля дисперсии, напр. 0.95)
                  | 'kbest' (reduce_param = число лучших признаков по F-тесту)
    """
    steps = []
    if scale:
        steps.append(("scale", StandardScaler()))
    if reduce == "pca":
        steps.append(("reduce", PCA(n_components=reduce_param, random_state=RANDOM_STATE)))
    elif reduce == "kbest":
        steps.append(("reduce", SelectKBest(f_classif, k=reduce_param)))
    steps.append(("model", model))
    return Pipeline(steps)


def prefix_grid(grid, prefix="model__"):
    """Добавляет префикс к именам гиперпараметров для GridSearchCV."""
    return {prefix + k: v for k, v in grid.items()}
