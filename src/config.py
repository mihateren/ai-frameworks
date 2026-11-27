"""Глобальные настройки экспериментов."""
import os
from pathlib import Path

# Корень репозитория (папка, в которой лежит src/)
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

RESULTS_DIR = ROOT / "results"
RESULTS_FILE = RESULTS_DIR / "results.csv"
# Ограничиваем вложенный параллелизм: CV и BLAS не должны занимать все ядра одновременно.
N_JOBS = min(4, os.cpu_count() or 1)

# Единый seed для воспроизводимости
RANDOM_STATE = 42

# Число фолдов кросс-валидации
CV_FOLDS = 5

# Размеры ансамблей (для собственных реализаций и sklearn)
N_TREES = 100
GB_STAGES = 100
# Число комбинаций гиперпараметров в RandomizedSearchCV
N_ITER_SEARCH = 8
