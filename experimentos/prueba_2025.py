"""Prueba prospectiva del modelo congelado con estrenos de 2025.

Recolecta una muestra de 2025 con el mismo diseño de 2022-2024 (franjas de votos 5-49, 50-499
y 500 o más, con cupos 200, 300 y 300, semilla 42) y evalúa el modelo v3 tal como quedó:
mismo pipeline, mismo corte y mismo margen de abstención. No reentrena ni ajusta nada.

    python -m experimentos.prueba_2025 recolectar
    python -m experimentos.prueba_2025 evaluar

La credencial se lee de TMDB_TOKEN o TMDB_API_KEY; si falta, se pide sin mostrarla.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from getpass import getpass
import json
from pathlib import Path
import random

import joblib
import numpy as np
import pandas as pd

from build_movies_dataset import (Client, atomic_json, configured_credentials, fetch_details,
                                  label_row, parse_date, read_cache)
from entrenar import confidence, file_hash, measures, scores
from experimentos.recolectar_recientes import cached_discovery
from variables import INPUTS

YEAR = 2025
# Cupos 200/300/300 como en 2022-2024 dieron solo 73 películas utilizables (la mayoría de fichas de
# 2025 no tienen finanzas o su primer estreno fue antes). Antes de evaluar se amplió a todo el
# catálogo de las franjas de 50 o más votos; el sorteo con la misma semilla contiene la muestra inicial.
BANDS = ((5, 49, 200), (50, 499, None), (500, None, None))
CACHE = Path('datos_actualizados/cache_tmdb_v2')
BASE = CACHE / 'details.jsonl'
OUT = CACHE / 'prueba_2025'
DATA = Path('datos_actualizados/ruta_a/prueba_2025/peliculas_elegibles.csv')
DEVELOPMENT = Path('datos_actualizados/ruta_a/cobertura/tmdb/peliculas_elegibles.csv')
MODEL = Path('resultados/ruta_a_v3')


def create_plan(client, path):
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    boundaries = [date(YEAR, month, 1) for month in (1, 4, 7, 10)] + [date(YEAR + 1, 1, 1)]
    strata = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs = {}
        for low, high, _ in BANDS:
            filters = {'vote_count.gte': low}
            if high is not None:
                filters['vote_count.lte'] = high
            jobs[low] = [pool.submit(cached_discovery, client, path.parent / 'catalogo', start,
                                     following - timedelta(days=1), filters)
                         for start, following in zip(boundaries, boundaries[1:])]
        for low, high, quota in BANDS:
            ids = sorted(set.union(*(job.result() for job in jobs[low])))
            random.Random(f'prueba-2025-v1:42:{low}').shuffle(ids)
            chosen = ids if quota is None else ids[:quota]
            strata.append({'year': YEAR, 'min_votes': low, 'max_votes': high,
                           'catalog_size': len(ids), 'candidate_ids': chosen})
            print(f'Catálogo {YEAR}, franja desde {low} votos: {len(ids)} fichas; se toman {len(chosen)}.',
                  flush=True)
    atomic_json(path, strata)
    return strata


def collect():
    kind, secret = configured_credentials()
    if not secret:
        kind, secret = 'token', getpass('Token TMDb: ').strip()
    client = Client(kind, secret, rate=8.0, timeout=20, retries=3)
    client.get('/configuration')
    OUT.mkdir(parents=True, exist_ok=True)
    strata = create_plan(client, OUT / 'plan.json')
    candidates = list(dict.fromkeys(m for stratum in strata for m in stratum['candidate_ids']))
    base, _, _ = read_cache(BASE)
    cache, _, _ = read_cache(OUT / 'details.jsonl')
    pending = sorted(set(candidates) - cache.keys())
    print(f'Fichas por descargar: {len(pending)}.', flush=True)
    errors = fetch_details(client, pending, OUT / 'details.jsonl', 24, cache) if pending else {}
    cache, _, _ = read_cache(OUT / 'details.jsonl')
    known = set(pd.read_csv(DEVELOPMENT, usecols=['tmdb_id']).tmdb_id)
    rows, reasons = [], {}
    for movie_id in candidates:
        record = cache.get(movie_id)
        if not record or record.get('skip_reason'):
            reason = (record or {}).get('skip_reason', 'sin_ficha')
            reasons[reason] = reasons.get(reason, 0) + 1
            continue
        released = parse_date(record.get('release_date'))
        if released is None or released.year != YEAR:
            reasons['primer_estreno_fuera_de_2025'] = reasons.get('primer_estreno_fuera_de_2025', 0) + 1
            continue
        if movie_id in known:
            reasons['ya_en_el_desarrollo'] = reasons.get('ya_en_el_desarrollo', 0) + 1
            continue
        row = label_row(record)
        if row['eligible_for_training'] != 1:
            reason = row.get('exclusion_reason') or 'no_elegible'
            reasons[reason] = reasons.get(reason, 0) + 1
            continue
        row['split'] = 'prueba_2025'
        rows.append(row)
    data = pd.DataFrame(rows).sort_values(['release_date', 'tmdb_id'])
    DATA.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(DATA, index=False)
    summary = {'candidates': len(candidates), 'eligible': len(data),
               'by_class': {str(k): int(v) for k, v in data.success.value_counts().sort_index().items()},
               'exclusions': reasons, 'download_errors': len(errors),
               'catalog': [{k: v for k, v in s.items() if k != 'candidate_ids'} for s in strata]}
    atomic_json(DATA.with_name('calidad.json'), summary)
    print(f'Películas elegibles de 2025: {len(data)} {summary["by_class"]}. Exclusiones: {reasons}', flush=True)


def prepared(path):
    data = pd.read_csv(path, dtype={name: str for name in ('director_ids', 'cast_ids', 'production_countries',
                                                           'production_company_ids', 'age_certification')})
    data['runtime_minutes'] = pd.to_numeric(data.runtime_minutes, errors='coerce')
    data['runtime_minutes'] = data.runtime_minutes.where(data.runtime_minutes.gt(0))
    data['collection_id'] = pd.to_numeric(data.collection_id, errors='coerce')
    return data


def evaluate():
    bundle = joblib.load(MODEL / 'modelo.joblib')
    if bundle['dataset_sha256'] != file_hash(DEVELOPMENT):
        raise ValueError('El modelo no corresponde al dataset de desarrollo esperado.')
    data = prepared(DATA)
    X, y = data[list(INPUTS)], data.success.astype(int).to_numpy()
    if len(np.unique(y)) < 2:
        raise ValueError('La muestra de 2025 necesita ambas clases.')
    ranking, kind = scores(bundle['pipeline'], X)
    predicted = (ranking >= bundle['threshold']).astype(int)
    baseline = bundle['baseline'].predict(X)
    base_rank, base_kind = scores(bundle['baseline'], X)
    keep = np.abs(ranking - bundle['threshold']) >= bundle['selective']['margin']
    result = {
        'year': YEAR, 'n': len(y), 'dataset_sha256': file_hash(DATA),
        'model_dataset_sha256': bundle['dataset_sha256'], 'model': bundle['name'],
        'threshold': bundle['threshold'], 'margin': bundle['selective']['margin'],
        'metrics': measures(y, ranking, predicted, kind),
        'baseline_metrics': measures(y, base_rank, baseline, base_kind),
        'ci': confidence(y, predicted, baseline),
        'selective': {'answered': int(keep.sum()), 'coverage': float(keep.mean()),
                      'correct': int((predicted[keep] == y[keep]).sum()),
                      'accuracy': float((predicted[keep] == y[keep]).mean()) if keep.any() else None},
        'by_votes': {},
        'note': 'Modelo, corte y margen congelados antes de recolectar 2025. Primera evaluación con estas películas.',
    }
    plan = json.loads((OUT / 'plan.json').read_text(encoding='utf-8'))
    band_of = {m: s['min_votes'] for s in plan for m in s['candidate_ids']}
    bands = data.tmdb_id.map(band_of)
    for band in sorted(bands.dropna().unique()):
        mask = (bands == band).to_numpy()
        result['by_votes'][f'desde_{int(band)}_votos'] = {
            'n': int(mask.sum()), 'accuracy': float((predicted[mask] == y[mask]).mean())}
    directory = MODEL / 'prueba_2025'
    directory.mkdir(parents=True, exist_ok=True)
    cases = data[['tmdb_id', 'title', 'release_date', 'budget_usd', 'success']].copy()
    cases['prediction'], cases['score'], cases['answered'] = predicted, ranking, keep
    cases.to_csv(directory / 'predicciones_2025.csv', index=False)
    from graficos import create_test_figures
    create_test_figures(directory, y, ranking, result['metrics']['confusion'])
    atomic_json(directory / 'prueba_2025.json', result)
    m, s = result['metrics'], result['selective']
    print(f'2025: {len(y)} películas. Exactitud {m["accuracy"]:.1%}, F1 macro {m["f1_macro"]:.3f}, '
          f'ROC-AUC {m["auc_roc"]:.3f}. Selectiva: responde {s["coverage"]:.0%} y acierta {s["accuracy"]:.1%}. '
          f'Mayoría: F1 {result["baseline_metrics"]["f1_macro"]:.3f}.', flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('accion', choices=('recolectar', 'evaluar'))
    args = parser.parse_args()
    collect() if args.accion == 'recolectar' else evaluate()


if __name__ == '__main__':
    main()
