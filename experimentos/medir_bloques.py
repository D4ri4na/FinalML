"""Mide el aporte de cada bloque de variables con validación temporal rodante en 2015-2022.

Cada año de 2017 a 2022 se predice con un modelo ajustado solo con los años anteriores.
La prueba 2023-2024 no se lee.

    python -m experimentos.medir_bloques
    python -m experimentos.medir_bloques --ampliado

Con --ampliado también ajusta cada año con las películas extra de la caché (2008-2021),
siempre anteriores al año evaluado, y compara contra el ajuste solo con el CSV.
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from entrenar import SEED
from experimentos.mejorar_exactitud import CACHE, DATA, cached_training, training_pool
from variables import (BINARY, CATEGORICAL_BASE, CATEGORICAL_BLOCKS, EXPERIMENTAL_BLOCKS, FEATURE_BLOCKS, INPUTS,
                       NUMERIC_BASE, MovieFeatures, load_calendar, load_dataset)

CALENDAR = load_calendar()

OUT = Path('resultados/bloques_historial')
RECENT_CACHE = Path('datos_actualizados/cache_tmdb_v2/entrenamiento_reciente/details.jsonl')
FIRST_YEAR = 2017


def models():
    return {
        'logistica': LogisticRegression(C=.1, max_iter=1000),
        'arbol': DecisionTreeClassifier(max_depth=6, min_samples_leaf=15, random_state=SEED),
        'random_forest': RandomForestClassifier(n_estimators=160, min_samples_leaf=6, max_depth=9,
                                                n_jobs=1, random_state=SEED),
        'gradient_boosting': GradientBoostingClassifier(n_estimators=120, max_depth=2,
                                                        learning_rate=.05, random_state=SEED),
    }


def blocks():
    """Base, base + cada bloque por separado y todos juntos."""
    variants = {'base': ([], [])}
    for name, columns in FEATURE_BLOCKS.items():
        variants[name] = (columns, [])
    for name, columns in CATEGORICAL_BLOCKS.items():
        variants[name] = ([], columns)
    # "todos" reproduce el pipeline de entrenar.py: sin los bloques experimentales.
    variants['todos'] = ([c for block, cols in FEATURE_BLOCKS.items()
                          if block not in EXPERIMENTAL_BLOCKS for c in cols],
                         [c for cols in CATEGORICAL_BLOCKS.values() for c in cols])
    return variants


def pipeline(model, numeric, categorical):
    numbers = Pipeline([('fill', SimpleImputer(strategy='median', add_indicator=True,
                                               keep_empty_features=True)),
                        ('scale', StandardScaler())])
    prep = ColumnTransformer([
        ('num', numbers, NUMERIC_BASE + numeric),
        ('cat', OneHotEncoder(handle_unknown='ignore', min_frequency=5, sparse_output=False),
         CATEGORICAL_BASE + categorical),
        ('genre', 'passthrough', BINARY),
    ])
    return Pipeline([('features', MovieFeatures(calendar=CALENDAR)), ('prep', prep), ('model', model)])


def run(data, extra=None):
    development = data.loc[data.split.isin(('train', 'val'))].reset_index(drop=True)
    years = [year for year in sorted(development.year.unique()) if year >= FIRST_YEAR]
    variants = blocks()
    pools = ['original'] + (['ampliado'] if extra is not None else [])
    scores = {(p, m, b): [] for p in pools for m in models() for b in variants}
    targets, fold_years = [], []
    for year in years:
        hold = development.loc[development.year.eq(year)]
        fits = {'original': development.loc[development.year.lt(year)]}
        if extra is not None:
            fits['ampliado'] = training_pool(fits['original'], extra, year)
        if fits['original'].success.nunique() < 2 or hold.empty:
            continue
        print(f'Año {year}: evaluación con {len(hold)}; ajuste con '
              + ', '.join(f'{p} {len(f)}' for p, f in fits.items()), flush=True)
        targets.extend(hold.success)
        fold_years.extend([year] * len(hold))
        Xh = hold[list(INPUTS)]
        for pool, fit in fits.items():
            X, y = fit[list(INPUTS)], fit.success
            for model_name, model in models().items():
                for block, (numeric, categorical) in variants.items():
                    estimator = pipeline(model, numeric, categorical).fit(X, y)
                    scores[pool, model_name, block].extend(estimator.predict_proba(Xh)[:, 1])
    y = np.array(targets)
    rows = []
    for (pool, model_name, block), values in scores.items():
        values = np.array(values)
        predicted = values >= .5
        rows.append({'data': pool, 'model': model_name, 'block': block, 'n': len(y),
                     'accuracy': accuracy_score(y, predicted),
                     'f1_macro': f1_score(y, predicted, average='macro', zero_division=0),
                     'roc_auc': roc_auc_score(y, values) if len(np.unique(y)) == 2 else np.nan})
    table = pd.DataFrame(rows)
    # Todas las diferencias se miden contra la ficha base ajustada solo con el CSV.
    base = table.loc[table.block.eq('base') & table.data.eq('original')].set_index('model')
    for metric in ('accuracy', 'roc_auc'):
        table[f'delta_{metric}'] = table[metric] - table.model.map(base[metric])
    return table, sorted(set(fold_years))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--ampliado', action='store_true',
                        help='Compara además con el ajuste que suma películas extra de la caché.')
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--cache-adicional', type=Path, action='append', default=None)
    args = parser.parse_args()
    data = load_dataset(args.data, splits=('train', 'val'))
    extra = None
    if args.ampliado:
        membership = pd.read_csv(args.data, usecols=['tmdb_id', 'split'])
        reserved = membership.loc[membership.split.eq('test'), 'tmdb_id']
        additional = args.cache_adicional if args.cache_adicional is not None else (
            [RECENT_CACHE] if RECENT_CACHE.is_file() else [])
        extra = cached_training(data, args.cache, additional, reserved)
        print(f'Películas extra de la caché: {len(extra)}', flush=True)
    with threadpool_limits(limits=2):
        table, years = run(data, extra)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / 'aporte_bloques.csv', index=False)
    pd.set_option('display.width', 160)
    print(f'\nAños evaluados: {years[0]}-{years[-1]} ({table.n.iloc[0]} películas). Umbral fijo 0,5.')
    for metric in ('accuracy', 'roc_auc'):
        print(f'\n{metric}')
        print(table.pivot(index='block', columns=['data', 'model'], values=metric).round(3).to_string())
    print(f'\nTabla completa en {args.out / "aporte_bloques.csv"}')


if __name__ == '__main__':
    main()
