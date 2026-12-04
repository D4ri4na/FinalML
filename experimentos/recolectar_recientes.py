"""Amplía entrenamiento en 2020–2021 con una muestra reproducible de TMDb."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from getpass import getpass
import json
from pathlib import Path
import random

from build_movies_dataset import (
    Client, atomic_json, configured_credentials, discover_window, fetch_details,
    label_row, parse_date, read_cache,
)

BASE = Path('datos_actualizados/cache_tmdb_v2')
YEARS = (2020, 2021)
BANDS = ((50, 499, 300), (500, None, 200))


def cached_discovery(client, directory, start, end, filters):
    path = directory / f"{start}_{end}_{filters['vote_count.gte']}.json"
    if path.exists():
        return set(json.loads(path.read_text(encoding='utf-8')))
    found = discover_window(client, start, end, filters)
    atomic_json(path, sorted(found))
    return found


def create_plan(client, path):
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    strata = []
    print('Preparando el catálogo estratificado de 2020 y 2021.', flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs = {}
        for year in YEARS:
            boundaries = [date(year, month, 1) for month in (1, 4, 7, 10)] + [date(year + 1, 1, 1)]
            for low, high, _ in BANDS:
                filters = {'vote_count.gte': low}
                if high is not None:
                    filters['vote_count.lte'] = high
                jobs[year, low] = [pool.submit(cached_discovery, client, path.parent / 'catalogo',
                                               start, following - timedelta(days=1), filters)
                                   for start, following in zip(boundaries, boundaries[1:])]
        for year in YEARS:
            for low, high, quota in BANDS:
                ids = sorted(set.union(*(job.result() for job in jobs[year, low])))
                random.Random(f'entrenamiento-reciente-v1:42:{year}:{low}').shuffle(ids)
                strata.append({'year': year, 'min_votes': low, 'max_votes': high,
                               'catalog_size': len(ids), 'candidate_ids': ids[:quota]})
                print(f'Catálogo {year}, desde {low} votos: {len(ids)} fichas.', flush=True)
    atomic_json(path, strata)
    return strata


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=BASE / 'details.jsonl')
    parser.add_argument('--out', type=Path, default=BASE / 'entrenamiento_reciente')
    args = parser.parse_args()
    kind, secret = configured_credentials()
    if not secret:
        kind, secret = 'token', getpass('Token TMDb: ').strip()
    client = Client(kind, secret, rate=8.0, timeout=20, retries=3)
    client.get('/configuration')
    strata = create_plan(client, args.out / 'plan.json')
    candidates = dict.fromkeys(movie_id for stratum in strata for movie_id in stratum['candidate_ids'])
    base, _, _ = read_cache(args.base)
    path = args.out / 'details.jsonl'
    cache, _, _ = read_cache(path)
    pending = sorted(set(candidates) - base.keys() - cache.keys())
    print(f'Fichas nuevas de entrenamiento por resolver: {len(pending)}.', flush=True)
    errors = fetch_details(client, pending, path, 24, cache) if pending else {}
    eligible = {}
    for year in YEARS:
        eligible[year] = sum(
            label_row(row)['eligible_for_training'] for row in cache.values()
            if (released := parse_date(row.get('release_date'))) and released.year == year
        )
    atomic_json(args.out / 'progreso.json', {'unresolved': len(errors), 'new_eligible_by_year': eligible,
                                            'errors': errors})
    print(f'Películas utilizables adicionales por año: {eligible}. Fichas pendientes: {len(errors)}.', flush=True)
    return int(bool(errors))


if __name__ == '__main__':
    raise SystemExit(main())
