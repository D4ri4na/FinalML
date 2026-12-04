"""Predicción selectiva: el modelo responde solo cuando su puntaje está lejos del corte.

El margen se elige con predicciones fuera de muestra de 2017-2021: cada año se predice con un
modelo ajustado solo con los años anteriores. Se busca la mayor cobertura cuya exactitud sea al
menos la meta. 2022 se usa solo para verificar, y la prueba 2023-2024 no se lee.

    python -m experimentos.selectiva --model resultados/ruta_a_v3
"""
from argparse import ArgumentParser
from pathlib import Path
from statistics import NormalDist

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from build_movies_dataset import atomic_json
from entrenar import file_hash, scores, temporal_folds
from experimentos.mejorar_exactitud import CACHE, cached_training, training_pool
from experimentos.medir_bloques import RECENT_CACHE
from variables import INPUTS, load_dataset

DATA = Path('datos_actualizados/ruta_a/cobertura/tmdb/peliculas_elegibles.csv')
TARGET = .70
MARGINS = np.round(np.arange(0, .301, .005), 3)


def wilson(hits, n):
    if not n:
        return [None, None]
    z = NormalDist().inv_cdf(.975)
    p = hits / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(center - half), float(center + half)]


def coverage_table(y, score, threshold):
    rows = []
    for margin in MARGINS:
        keep = np.abs(score - threshold) >= margin
        hits = int(((score[keep] >= threshold) == y[keep]).sum())
        rows.append({'margin': float(margin), 'coverage': float(keep.mean()), 'answered': int(keep.sum()),
                     'correct': hits, 'accuracy': hits / keep.sum() if keep.any() else np.nan})
    return pd.DataFrame(rows)


def summary(y, score, threshold, margin):
    keep = np.abs(score - threshold) >= margin
    hits = int(((score[keep] >= threshold) == y[keep]).sum())
    return {'n': len(y), 'answered': int(keep.sum()), 'coverage': float(keep.mean()),
            'correct': hits, 'accuracy': hits / keep.sum() if keep.any() else None,
            'accuracy_wilson_95': wilson(hits, int(keep.sum())),
            'accuracy_all': float(((score >= threshold) == y).mean())}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True, help='Directorio con modelo.joblib')
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--meta', type=float, default=TARGET)
    args = parser.parse_args()
    path = args.model / 'modelo.joblib'
    bundle = joblib.load(path)
    if bundle['dataset_sha256'] != file_hash(args.data):
        raise ValueError('El CSV no corresponde al modelo.')
    if bundle['name'] == 'mayoria':
        raise ValueError('La clase mayoritaria no tiene puntaje para abstenerse.')
    data = load_dataset(args.data)
    train = data[data.split == 'train'].reset_index(drop=True)
    val = data[data.split == 'val'].reset_index(drop=True)
    info = bundle.get('extra_training')
    if info:
        # Reconstruye el mismo entrenamiento ampliado y verifica que la caché no cambió.
        additional = [RECENT_CACHE] if info['additional_sha256'] else []
        if (file_hash(CACHE) != info['cache_sha256']
                or [file_hash(p) for p in additional] != info['additional_sha256']):
            raise ValueError('La caché cambió desde el entrenamiento del modelo.')
        extra = cached_training(data, CACHE, additional, data.loc[data.split.eq('test'), 'tmdb_id'])
        train = training_pool(train, extra, int(val.year.min()))
    cv = temporal_folds(train, start=int(data.year.min()) + 2 if info else None)
    X, y = train[list(INPUTS)], train.success.to_numpy()
    threshold = bundle['threshold']
    oof, oof_y, oof_year = [], [], []
    with threadpool_limits(limits=2):
        for left, right in cv:
            model = clone(bundle['pipeline']).fit(X.iloc[left], y[left])
            oof.extend(scores(model, X.iloc[right])[0])
            oof_y.extend(y[right])
            oof_year.extend(train.year.iloc[right])
            print(f'Año {train.year.iloc[right[0]]}: {len(right)} películas', flush=True)
        oof, oof_y = np.array(oof), np.array(oof_y)
        table = coverage_table(oof_y, oof, threshold)
        # El menor margen desde el cual la exactitud se mantiene sobre la meta en todos los márgenes
        # mayores con al menos 100 respuestas: evita elegir un cruce aislado por azar.
        usable = table.loc[table.answered.ge(100)]
        stays = usable.accuracy.ge(args.meta)[::-1].cummin()[::-1]
        viable = usable.loc[stays]
        if viable.empty:
            raise ValueError(f'Ningún margen alcanza {args.meta:.0%} en 2017-2021.')
        margin = float(viable.margin.iloc[0])
        val_score = scores(bundle['pipeline'], val[list(INPUTS)])[0]
    result = {
        'target_accuracy': args.meta, 'threshold': threshold, 'margin': margin,
        'rule': f'Responde solo si |puntaje - {threshold:.3f}| >= {margin:.3f}; si no, "dudoso".',
        'selection_2017_2021': summary(oof_y, oof, threshold, margin),
        'check_2022': summary(val.success.to_numpy(), val_score, threshold, margin),
        'notes': ['El margen se eligió solo con 2017-2021 fuera de muestra.',
                  'El corte del modelo se eligió con 2022, así que la verificación en 2022 es algo optimista.',
                  'La exactitud se refiere a las películas respondidas; la cobertura indica cuántas son.'],
    }
    table.to_csv(args.model / 'selectiva_curva.csv', index=False)
    atomic_json(args.model / 'selectiva.json', result)
    bundle['selective'] = {'margin': margin, 'target_accuracy': args.meta,
                           'coverage_cv': result['selection_2017_2021']['coverage'],
                           'accuracy_cv': result['selection_2017_2021']['accuracy']}
    tmp = path.with_suffix('.joblib.tmp')
    joblib.dump(bundle, tmp)
    tmp.replace(path)
    for name in ('selection_2017_2021', 'check_2022'):
        part = result[name]
        print(f'{name}: responde {part["answered"]}/{part["n"]} ({part["coverage"]:.0%}), '
              f'acierta {part["accuracy"]:.1%} (IC95 {part["accuracy_wilson_95"][0]:.1%}-'
              f'{part["accuracy_wilson_95"][1]:.1%}); sin abstenerse {part["accuracy_all"]:.1%}')
    print(f'Margen {margin:.3f} guardado en {path}')


if __name__ == '__main__':
    main()
