"""Последовательный воспроизводимый запуск всех ноутбуков."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start-at', help='Продолжить текущий запуск с указанного имени ноутбука')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    os.chdir(root)
    runtime = root / '.runtime'
    for name in ('ipython', 'matplotlib'):
        (runtime / name).mkdir(parents=True, exist_ok=True)
    os.environ.update({
        'LAB_RUN_ID': datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'),
        'IPYTHONDIR': str(runtime / 'ipython'),
        'MPLCONFIGDIR': str(runtime / 'matplotlib'),
        'PYTHONDONTWRITEBYTECODE': '1',
        'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
        'MKL_NUM_THREADS': '1', 'VECLIB_MAXIMUM_THREADS': '1',
        'LOKY_MAX_CPU_COUNT': '4',
    })
    from src.config import RESULTS_DIR, RESULTS_FILE, RANDOM_STATE, CV_FOLDS, N_ITER_SEARCH

    RESULTS_DIR.mkdir(exist_ok=True)
    if RESULTS_FILE.exists() and not args.start_at:
        shutil.copy2(RESULTS_FILE, runtime / f'previous-{RESULTS_DIR.name}.csv')
        RESULTS_FILE.unlink()
    files = sorted(root.glob('lab[1-5]_*.ipynb')) + [root / 'final_comparison.ipynb']
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    data_files = [root / 'data/kc_house_data.csv']
    har_roots = list((root / 'data').rglob('features.txt'))
    if har_roots:
        har = har_roots[0].parent
        data_files += [har / name for name in ('features.txt', 'activity_labels.txt',
                       'train/X_train.txt', 'train/y_train.txt', 'train/subject_train.txt',
                       'test/X_test.txt', 'test/y_test.txt', 'test/subject_test.txt')]
    manifest = {'run_id': os.environ['LAB_RUN_ID'],
                'python': sys.version, 'seed': RANDOM_STATE, 'cv_folds': CV_FOLDS,
                'random_search_iterations': N_ITER_SEARCH,
                'versions': {p: importlib.metadata.version(p) for p in
                             ('numpy', 'pandas', 'scipy', 'scikit-learn', 'matplotlib', 'nbformat', 'ipython')},
                'source_sha256': {str(p.relative_to(root)): digest(p) for p in sorted((root/'src').glob('*.py'))},
                'data_sha256': {str(p.relative_to(root)): digest(p) for p in data_files if p.exists()},
                'completed': [], 'status': 'running'}
    manifest_path = RESULTS_DIR / 'run_manifest.json'
    if args.start_at:
        previous = json.loads(manifest_path.read_text())
        if previous['source_sha256'] != manifest['source_sha256']:
            raise ValueError('Исходники изменились: нужен новый полный запуск')
        names = [p.name for p in files]
        start = names.index(args.start_at)
        if previous['completed'][:start] != names[:start]:
            raise ValueError('Предыдущие ноутбуки этого запуска не завершены')
        manifest = previous
        manifest.update(status='running', completed=names[:start])
        manifest.pop('error', None)
        manifest.pop('failed_notebook', None)
        os.environ['LAB_RUN_ID'] = manifest['run_id']
        files = files[start:]
    def save_manifest():
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    save_manifest()
    for path in files:
        print(f'\n=== {path.name} ===', flush=True)
        try:
            subprocess.run([sys.executable, str(root/'execute_notebook.py'), str(path)],
                           cwd=root, env=os.environ.copy(), check=True)
        except Exception as exc:
            manifest.update(status='failed', failed_notebook=path.name, error=str(exc))
            save_manifest()
            raise
        manifest['completed'].append(path.name)
        save_manifest()
    manifest.update(status='completed', finished_at=datetime.now(timezone.utc).isoformat())
    save_manifest()
    print(f'\nГотово: {len(files)} ноутбуков; результаты в {RESULTS_DIR.name}/', flush=True)


if __name__ == '__main__':
    main()
