"""Genera el calendario de estrenos grandes que usan las variables de competencia.

Solo guarda fecha y presupuesto, que se conocen antes del estreno; nunca la recaudación.

    python -m experimentos.calendario
"""
from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

from build_movies_dataset import parse_date, read_cache
from variables import BIG_BUDGET, CALENDAR_PATH

CACHES = (Path('datos_actualizados/cache_tmdb_v2/details.jsonl'),
          Path('datos_actualizados/cache_tmdb_v2/entrenamiento_reciente/details.jsonl'))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, action='append', default=None)
    parser.add_argument('--out', type=Path, default=CALENDAR_PATH)
    args = parser.parse_args()
    rows = {}
    for path in args.cache or [path for path in CACHES if path.is_file()]:
        records, _, _ = read_cache(path)
        for movie_id, record in records.items():
            release = parse_date(record.get('release_date'))
            budget = pd.to_numeric(record.get('budget_usd'), errors='coerce')
            if release and pd.notna(budget) and budget >= BIG_BUDGET:
                rows[movie_id] = (movie_id, release.isoformat(), float(budget))
    calendar = pd.DataFrame(rows.values(), columns=['tmdb_id', 'release_date', 'budget_usd'])
    calendar = calendar.sort_values(['release_date', 'tmdb_id'])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    calendar.to_csv(args.out, index=False)
    print(f'{len(calendar)} estrenos de al menos {BIG_BUDGET:,.0f} USD entre '
          f'{calendar.release_date.min()} y {calendar.release_date.max()} en {args.out}')


if __name__ == '__main__':
    main()
