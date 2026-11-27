"""Загрузка датасетов.

1) Human Activity Recognition Using Smartphones (UCI) - классификация.
2) House Sales in King County, USA (Kaggle)           - регрессия.
"""
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.config import DATA_DIR, RANDOM_STATE

HAR_URL = ("https://archive.ics.uci.edu/static/public/240/"
           "human+activity+recognition+using+smartphones.zip")


# ----------------------------------------------------------------------------
# HAR
# ----------------------------------------------------------------------------
def _find_har_root(base: Path):
    """Ищет папку, где лежат features.txt, train/ и test/."""
    if not base.exists():
        return None
    for f in base.rglob("features.txt"):
        if (f.parent / "train" / "X_train.txt").exists():
            return f.parent
    return None


def _download_har(base: Path):
    """Скачивает и распаковывает архив UCI (в нём лежит вложенный zip)."""
    base.mkdir(parents=True, exist_ok=True)
    print("Скачиваю HAR с UCI ...")
    raw = urllib.request.urlopen(HAR_URL, timeout=120).read()
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        zf.extractall(base)
    # внутри обычно лежит ещё один архив "UCI HAR Dataset.zip"
    for inner in list(base.rglob("*.zip")):
        with zipfile.ZipFile(inner) as zf:
            zf.extractall(base)


def load_har(data_dir: Path = DATA_DIR):
    """Возвращает X_train, X_test, y_train, y_test, groups_train, class_names.

    Используется официальное разбиение авторов датасета: в train и test
    находятся РАЗНЫЕ испытуемые (subject). groups_train - номер испытуемого,
    нужен для GroupKFold (чтобы в кросс-валидации не было утечки между
    записями одного человека).
    """
    root = _find_har_root(data_dir)
    if root is None:
        try:
            _download_har(data_dir)
        except Exception as e:  # нет интернета и т.п.
            raise FileNotFoundError(
                "Датасет HAR не найден в папке data/ и скачать его не удалось "
                f"({e}).\nСкачайте архив вручную: "
                "https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones\n"
                "и распакуйте так, чтобы существовал файл "
                "data/UCI HAR Dataset/train/X_train.txt") from e
        root = _find_har_root(data_dir)
        if root is None:
            raise FileNotFoundError("После распаковки не найден features.txt")

    def read(path):
        return pd.read_csv(path, sep=r"\s+", header=None)

    feats = read(root / "features.txt")[1].tolist()
    # в датасете есть повторяющиеся имена признаков - делаем их уникальными
    feats = [f"{i}_{n}" for i, n in enumerate(feats)]
    labels = read(root / "activity_labels.txt")
    class_names = labels[1].tolist()

    X_train = read(root / "train" / "X_train.txt"); X_train.columns = feats
    X_test = read(root / "test" / "X_test.txt"); X_test.columns = feats
    y_train = read(root / "train" / "y_train.txt")[0].values - 1  # 1..6 -> 0..5
    y_test = read(root / "test" / "y_test.txt")[0].values - 1
    groups = read(root / "train" / "subject_train.txt")[0].values
    test_groups = read(root / "test" / "subject_test.txt")[0].values
    if set(groups) & set(test_groups):
        raise ValueError("Один испытуемый HAR попал и в train, и в test")
    if not np.isfinite(X_train.to_numpy()).all() or not np.isfinite(X_test.to_numpy()).all():
        raise ValueError("HAR содержит нечисловые или бесконечные значения")

    return X_train, X_test, y_train, y_test, groups, class_names


# ----------------------------------------------------------------------------
# King County
# ----------------------------------------------------------------------------
def load_house_raw(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Читает kc_house_data.csv целиком (без разбиения)."""
    path = None
    if data_dir.exists():
        path = next(iter(data_dir.rglob("kc_house_data.csv")), None)
    if path is None:
        try:  # необязательная попытка через kagglehub
            import kagglehub
            folder = kagglehub.dataset_download("harlfoxem/housesalesprediction")
            path = next(Path(folder).rglob("kc_house_data.csv"))
        except Exception as e:
            raise FileNotFoundError(
                "Файл kc_house_data.csv не найден.\nСкачайте его с "
                "https://www.kaggle.com/datasets/harlfoxem/housesalesprediction "
                f"и положите в папку data/ (kagglehub: {e})") from e
    df = pd.read_csv(path)
    df["date"] = df["date"].astype(str)
    return df


def load_house(data_dir: Path = DATA_DIR):
    """Разделяет дома по id: повторные продажи одного дома не пересекают train/test.

    Около 80% уникальных домов отведено обучению и 20% тесту. Доли строк
    могут немного отличаться, поскольку у дома бывает несколько продаж.
    """
    df = load_house_raw(data_dir)
    X, y = df.drop(columns=["price"]), df["price"]
    if df["id"].isna().any() or not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("King County: необходимы непустой id и конечная положительная цена")
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train, test = next(splitter.split(X, y, groups=X["id"]))
    assert not set(X.iloc[train]["id"]) & set(X.iloc[test]["id"])
    return X.iloc[train], X.iloc[test], y.iloc[train], y.iloc[test]
