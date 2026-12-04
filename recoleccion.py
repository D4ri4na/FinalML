"""Muestreo reproducible y construcción del dataset de la Ruta A."""
import argparse
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
import csv
import datetime as dt
import getpass
import json
from hashlib import sha256
import os
from pathlib import Path
import random
import time

import build_movies_dataset as tmdb

YEARS = range(2015, 2025)
ROUNDS = (300, 5000, 7500, 10000)
COVERAGE_BANDS = ((5, 49, 200), (50, 499, 300), (500, None, 300))
RECENT_YEARS = range(2022, 2025)
DEFAULT_OUTPUT = Path('datos_actualizados/ruta_a')
ATTRIBUTION = 'This product uses the TMDB API but is not endorsed or certified by TMDB.'


@contextmanager
def collection_lock(workdir):
    workdir.mkdir(parents=True, exist_ok=True)
    with (workdir / 'recoleccion.lock').open('a+b') as lock:
        lock.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise tmdb.DownloadError('Hay otra recolección en esta carpeta de caché.') from None
        yield


def discovery_frame(workdir, client):
    """Reusa catálogos mensuales completos de la misma política de descubrimiento."""
    months = {}
    for path in sorted(workdir.glob('discovery_*.json')):
        snapshot = json.loads(path.read_text(encoding='utf-8'))
        policy = snapshot['policy']
        if (policy.get('version') == 2
                and policy.get('date_basis') == 'earliest_worldwide_theatrical_release'
                and policy.get('discovery') == 'TMDb discover release_date filters + theatrical types 2|3'):
            months.update(snapshot['months'])
    eligible = {}
    windows = tmdb.month_windows(dt.date(2015, 1, 1), dt.date(2024, 12, 31))
    missing = []
    for start, end in windows:
        key = f'{start}_{end}'
        if key not in months and client:
            months[key] = sorted(tmdb.discover_window(client, start, end))
            tmdb.atomic_json(workdir / 'discovery_ruta_a.json', {
                'policy': {'version': 2, 'date_basis': 'earliest_worldwide_theatrical_release',
                           'discovery': 'TMDb discover release_date filters + theatrical types 2|3'},
                'months': months,
            })
        if key not in months:
            missing.append(key)
            continue
        for movie_id in months[key]:
            eligible.setdefault(int(movie_id), start.year)
    return eligible, missing


def sample_order(frame, seed):
    by_year = defaultdict(list)
    for movie_id, year in sorted(frame.items()):
        by_year[year].append(movie_id)
    for year, ids in by_year.items():
        random.Random(f'{seed}:{year}').shuffle(ids)
    queues = [deque(by_year[year]) for year in YEARS]
    return [queue.popleft() for _ in range(max(map(len, queues)))
            for queue in queues if queue]


def selected_rows(ids, cache, expected_years=None):
    raw, rows, exclusions = [], [], Counter()
    for movie_id in ids:
        row = cache.get(movie_id)
        if row is None:
            exclusions['detalle_pendiente'] += 1
            continue
        raw.append(row)
        if row.get('skip_reason'):
            exclusions[row['skip_reason']] += 1
            continue
        date = tmdb.parse_date(row.get('release_date'))
        if not date or date.year not in YEARS:
            exclusions['estreno_fuera_del_periodo'] += 1
            continue
        if expected_years is not None and date.year != expected_years[movie_id]:
            exclusions['estreno_fuera_del_estrato'] += 1
            continue
        labeled = tmdb.label_row(row)
        rows.append(labeled)
        if labeled['exclusion_reason']:
            exclusions[labeled['exclusion_reason']] += 1
    return raw, rows, exclusions


def export(folder, frame, ids, cache, audit, missing, seed, rounds, errors, mode, coverage=None):
    raw, rows, exclusions = selected_rows(ids, cache, frame if coverage is not None else None)
    rows.sort(key=lambda row: (row['release_date'], row['tmdb_id']))
    eligible = [row for row in rows if row['eligible_for_training']]
    folder.mkdir(parents=True, exist_ok=True)
    tmdb.csv_output(folder / 'peliculas_auditadas.csv', rows)
    tmdb.csv_output(folder / 'peliculas_elegibles.csv', eligible)
    temp = folder / 'extraccion.jsonl.tmp'
    with temp.open('w', encoding='utf-8') as stream:
        for row in raw:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    temp.replace(folder / 'extraccion.jsonl')
    sample = [{'tmdb_id': i, 'estrato': frame[i]} for i in ids]
    if coverage is not None:
        for entry in sample:
            entry['origen'] = coverage.get(entry['tmdb_id'], 'cache_entrenamiento')
    tmdb.atomic_json(folder / 'muestra.json', sample)
    report = {
        'source': 'TMDb API', 'attribution': ATTRIBUTION, 'mode': mode,
        'generated_at': tmdb.utc_now(), 'seed': seed, 'batch_size': 250,
        'planned_rounds': ROUNDS, 'target': 2000,
        'frame_by_year': dict(sorted(Counter(frame.values()).items())),
        'candidate_by_year': dict(sorted(Counter(frame[i] for i in ids).items())),
        'missing_discovery_windows': missing, 'cached_details': len(cache),
        **audit, 'selected': len(ids), 'resolved': len(raw),
        'eligible': len(eligible), 'eligible_by_year': dict(sorted(Counter(
            row['release_date'][:4] for row in eligible).items())),
        'split_class': dict(sorted(Counter(
            f"{row['split']}:{row['success']}" for row in eligible).items())),
        'exclusions': dict(exclusions), 'rounds': rounds, 'request_errors': errors,
        'financial_rules': {'min_budget_usd_exclusive': 0, 'min_revenue_usd_exclusive': 0,
                            'ratio': 2, 'settle_days': 90, 'tmdb_status': 'Released'},
        'known_limits': [
            'extraccion.jsonl conserva la extracción estructurada histórica, no el JSON HTTP completo.',
            'Los estratos del catálogo corresponden al primer mes encontrado dentro del período.',
            'La fecha analítica es el primer estreno teatral mundial conocido.',
            'La fecha de extracción no certifica cierre de taquilla ni disponibilidad previa al estreno.',
            'La falta de datos financieros restringe la población evaluable.',
        ],
    }
    if coverage is not None:
        valid_ids = {row['tmdb_id'] for row in eligible}
        groups = defaultdict(Counter)
        for movie_id in ids:
            key = f'{frame[movie_id]}:{coverage.get(movie_id, "cache_entrenamiento")}'
            groups[key].update({'candidatos': 1, 'resueltos': int(movie_id in cache),
                                'utilizables': int(movie_id in valid_ids)})
        sufficient = all(report['split_class'].get(f'{split}:{label}', 0) >= 30
                         for split in ('val', 'test') for label in (0, 1))
        report.update(planned_rounds=[], target=None, coverage_by_stratum=dict(sorted(groups.items())),
                      minimum_per_eval_class=30, meets_eval_coverage=sufficient,
                      recent_eligible=sum(row['split'] in ('val', 'test') for row in eligible))
        report.pop('frame_by_year')
        report['known_limits'].extend([
            'Los votos de TMDb se usan para seleccionar estratos recientes, no como variable predictora.',
            'El alcance reciente se limita a títulos con al menos cinco votos y sesgo de visibilidad.',
            'El entrenamiento proviene de fichas elegibles archivadas. La evaluación usa un diseño distinto.',
        ])
    tmdb.atomic_json(folder / 'calidad.json', report)
    print(f'{mode}: {len(eligible)} utilizables de {len(ids)} candidatos; clases {report["split_class"]}',
          flush=True)
    return report


def coverage_catalog(workdir, client):
    """Congela el marco por año y tramo de votos para poder reanudar la descarga."""
    path = workdir / 'coverage_discovery_v1.json'
    catalog = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    for year in RECENT_YEARS:
        for low, high, _ in COVERAGE_BANDS:
            band = f'{low}-{high}' if high is not None else f'{low}+'
            key = f'{year}:{band}'
            if key in catalog:
                continue
            if client is None:
                raise tmdb.DownloadError('Falta el catálogo por franjas de votos. Ejecuta --coverage con acceso a TMDb.')
            filters = {'vote_count.gte': low}
            if high is not None:
                filters['vote_count.lte'] = high
            print(f'Descubriendo {year}, {band} votos', flush=True)
            catalog[key] = sorted(tmdb.discover_window(
                client, dt.date(year, 1, 1), dt.date(year, 12, 31), filters))
            tmdb.atomic_json(path, catalog)
    return catalog


def coverage_selection(catalog, seed, reserved):
    """Sorteo por año y votos con un máximo fijo y sin mirar los datos financieros."""
    selected, seen = [], set(reserved)
    for year in RECENT_YEARS:
        for low, high, quota in COVERAGE_BANDS:
            band = f'{low}-{high}' if high is not None else f'{low}+'
            key = f'{year}:{band}'
            candidates = sorted(set(catalog[key]) - seen)
            random.Random(f'coverage-v1:{seed}:{key}').shuffle(candidates)
            selected.extend((movie_id, year, band) for movie_id in candidates[:quota])
            seen.update(candidates[:quota])
    return selected


def collect_coverage(args, client, cache_path, cache, audit):
    folder = args.out_dir / 'cobertura' / 'tmdb'
    plan_path = folder / 'plan.json'
    catalog = coverage_catalog(args.workdir, client)
    identity = {'version': 1, 'seed': args.seed, 'bands': [list(band) for band in COVERAGE_BANDS],
                'catalog_sha256': sha256(json.dumps(catalog, sort_keys=True).encode()).hexdigest()}
    if plan_path.exists():
        plan = json.loads(plan_path.read_text(encoding='utf-8'))
        if plan['identity'] != identity:
            raise tmdb.DownloadError('Cambió el diseño de cobertura. Usa otro --out-dir para una nueva versión.')
    else:
        historical = args.out_dir / 'historico' / 'peliculas_elegibles.csv'
        if not historical.exists():
            historical = DEFAULT_OUTPUT / 'historico' / 'peliculas_elegibles.csv'
        reserved = set()
        if historical.exists():
            with historical.open(encoding='utf-8-sig', newline='') as stream:
                reserved = {int(row['tmdb_id']) for row in csv.DictReader(stream)
                            if row['split'] in ('val', 'test')}
        training = []
        for movie_id, row in sorted(cache.items()):
            date = tmdb.parse_date(row.get('release_date'))
            if (movie_id not in reserved and date and 2015 <= date.year <= 2021
                    and tmdb.label_row(row)['eligible_for_training']):
                training.append([movie_id, date.year])
        if not training:
            raise tmdb.DownloadError('No hay fichas elegibles de 2015-2021 en la caché de entrenamiento.')
        plan = {'identity': identity, 'training': training, 'excluded_exploratory_ids': sorted(reserved),
                'recent': coverage_selection(catalog, args.seed, reserved | {row[0] for row in training})}
        tmdb.atomic_json(plan_path, plan)

    frame = dict(plan['training'])
    frame.update((movie_id, year) for movie_id, year, _ in plan['recent'])
    bands = {movie_id: band for movie_id, _, band in plan['recent']}
    recent = list(bands)
    blocks, errors = [], {}
    for offset in range(0, len(recent), 250):
        batch = recent[offset:offset + 250]
        pending = [movie_id for movie_id in batch if movie_id not in cache]
        started = time.monotonic()
        if client and pending:
            errors.update(tmdb.fetch_details(client, pending, cache_path, args.workers, cache))
        blocks.append({'batch': offset, 'candidates': len(batch),
                       'cached_before': len(batch) - len(pending),
                       'new_details': sum(movie_id in cache for movie_id in pending),
                       'seconds': round(time.monotonic() - started, 3)})
        tmdb.atomic_json(folder / 'progreso.json', {'blocks': blocks, 'errors': errors})
        print(f'Cobertura reciente: {offset + len(batch)}/{len(recent)}', flush=True)
    report = export(folder, frame, sorted(frame), cache,
                    {**audit, 'excluded_exploratory_ids': len(plan['excluded_exploratory_ids']),
                     'catalog_candidates_by_stratum': {key: len(ids) for key, ids in catalog.items()},
                     'recent_candidates': len(recent), 'recent_resolved': sum(i in cache for i in recent)},
                    [], args.seed, blocks, errors, 'cobertura_por_votos', coverage=bands)
    if report['recent_resolved'] != len(recent):
        raise tmdb.DownloadError('Quedan detalles pendientes. Repite el comando con acceso a TMDb.')
    if not report['meets_eval_coverage']:
        print('Cobertura insuficiente para evaluar: se requieren 30 por clase en validación y prueba.', flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workdir', type=Path, default=Path('datos_actualizados/cache_tmdb_v2'))
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUTPUT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--interactive', action='store_true')
    mode.add_argument('--assemble-only', action='store_true', help='Simula el plan con lo ya cacheado.')
    mode.add_argument('--historical-cache', action='store_true', help='Censo exploratorio de la caché.')
    parser.add_argument('--check-auth', action='store_true')
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--coverage', action='store_true',
                        help='Refuerza 2022-2024 con un muestreo por franjas de votos de TMDb.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--rate', type=float, default=8.0)
    args = parser.parse_args(argv)
    if args.workers < 1 or not 0 < args.rate <= 8:
        parser.error('Usar al menos un trabajador y una tasa mayor a 0 y hasta 8.')
    if args.historical_cache and (args.check_auth or args.pilot):
        parser.error('El censo histórico se ejecuta solo.')
    if args.coverage and (args.historical_cache or args.pilot):
        parser.error('--coverage no se combina con --historical-cache ni --pilot.')
    client = None
    if not (args.assemble_only or args.historical_cache):
        auth_type, secret = tmdb.configured_credentials()
        if not secret and args.interactive:
            secret = getpass.getpass('Credencial de TMDb (entrada oculta): ').strip()
            auth_type = 'token' if '.' in secret or secret.startswith('Bearer ') else 'key'
            secret = secret.removeprefix('Bearer ').strip()
        client = tmdb.Client(auth_type, secret, rate=args.rate)
        if client.get('/configuration') is None:
            raise tmdb.DownloadError('No se pudo validar la autenticación.')
        if args.check_auth:
            print('Acceso a TMDb verificado.')
            return 0
    elif args.check_auth:
        parser.error('--check-auth requiere acceso a TMDb.')
    with collection_lock(args.workdir):
        return collect(args, client)


def collect(args, client):
    cache_path = args.workdir / 'details.jsonl'
    cache, invalid, duplicates = tmdb.read_cache(cache_path)
    audit = {'invalid_cache_lines': invalid, 'repeated_cache_ids': duplicates}
    if args.coverage:
        return collect_coverage(args, client, cache_path, cache, audit)
    if args.historical_cache:
        frame = {i: date.year for i, row in cache.items()
                 if (date := tmdb.parse_date(row.get('release_date'))) and date.year in YEARS}
        if not frame:
            raise tmdb.DownloadError('La caché no contiene películas del período 2015–2024.')
        export(args.out_dir / 'historico', frame, sorted(frame), cache, audit, [], None, [], {},
               'censo_exploratorio_cache')
        return 0

    frame, missing = discovery_frame(args.workdir, client)
    if missing:
        raise tmdb.DownloadError(f'Faltan {len(missing)} meses de descubrimiento. Usar acceso a TMDb.')
    fingerprint = sha256(json.dumps(sorted(frame.items())).encode()).hexdigest()
    folder = args.out_dir / ('piloto' if args.pilot else 'muestra') / ('tmdb' if client else 'cache')
    plan = folder / 'plan.json'
    identity = {'seed': args.seed, 'catalog_sha256': fingerprint}
    if plan.exists() and json.loads(plan.read_text(encoding='utf-8')) != identity:
        raise tmdb.DownloadError('El catálogo o la semilla cambiaron. Usar otro --out-dir para la nueva versión.')
    tmdb.atomic_json(plan, identity)
    ordered = sample_order(frame, args.seed)
    rounds, errors, offset = [], {}, 0
    for limit in ROUNDS[:1] if args.pilot else ROUNDS:
        started = time.monotonic()
        segment = ordered[offset:limit]
        cached_before = sum(i in cache for i in segment)
        for idx in range(0, len(segment), 250):
            batch = segment[idx:idx + 250]
            pending = [i for i in batch if i not in cache]
            block_started = time.monotonic()
            if client and pending:
                errors.update(tmdb.fetch_details(client, pending, cache_path, args.workers, cache))
            rounds.append({'round': limit, 'batch': offset + idx,
                           'candidates': len(batch), 'cached_before': len(batch) - len(pending),
                           'new_details': sum(i in cache for i in pending),
                           'seconds': round(time.monotonic() - block_started, 3)})
            tmdb.atomic_json(folder / 'progreso.json', {'blocks': rounds, 'errors': errors})
            print(f'Bloque {offset + idx + len(batch)}/{limit}; sin detalle: '
                  f'{sum(i not in cache for i in batch)}', flush=True)
        _, segment_rows, _ = selected_rows(segment, cache)
        resolved = sum(i in cache for i in segment)
        valid = sum(row['eligible_for_training'] for row in segment_rows)
        rounds.append({'round': limit, 'cached_before': cached_before, 'resolved': resolved,
                       'eligible': valid, 'eligible_rate_resolved': valid / resolved if resolved else None,
                       'seconds': round(time.monotonic() - started, 3)})
        report = export(folder, frame, ordered[:limit], cache, audit, missing, args.seed, rounds,
                        errors, 'muestra_tmdb' if client else 'muestra_parcial_cache')
        offset = limit
        if report['eligible'] >= 2000 or offset >= len(ordered):
            break
        if client and errors:
            raise tmdb.DownloadError('Hubo errores de detalle. Repetir el comando reanuda antes de ampliar.')
    return 0

