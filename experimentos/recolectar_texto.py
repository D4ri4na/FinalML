"""Descarga sinopsis y palabras clave para las películas de desarrollo."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from getpass import getpass
import json
from pathlib import Path

from build_movies_dataset import Client, DownloadError, configured_credentials, read_cache, utc_now
from variables import load_dataset

DATA = Path('datos_actualizados/ruta_a/cobertura/tmdb/peliculas_elegibles.csv')
TEXT_CACHE = Path('datos_actualizados/cache_tmdb_v2/texto_desarrollo.jsonl')


def fetch_text(client, movie_id):
    payload = client.get(f'/movie/{movie_id}', {'append_to_response': 'keywords'}) or {}
    return {
        'tmdb_id': movie_id,
        'text_observed_at': utc_now(),
        'overview': payload.get('overview') or '',
        'tagline': payload.get('tagline') or '',
        'keywords': [item['name'] for item in (payload.get('keywords') or {}).get('keywords', [])],
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--out', type=Path, default=TEXT_CACHE)
    parser.add_argument('--rate', type=float, default=12.0)
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    if args.rate <= 0 or args.workers <= 0:
        parser.error('--rate y --workers deben ser positivos')
    movies = load_dataset(args.data, splits=('train', 'val'))
    cache, _, _ = read_cache(args.out)
    pending_ids = [movie_id for movie_id in movies.tmdb_id if movie_id not in cache]
    if not pending_ids:
        print('La caché ya cubre todas las fichas de desarrollo.')
        return 0

    kind, value = configured_credentials()
    if not value:
        kind, value = 'token', getpass('Token TMDb: ').strip()
    client = Client(kind, value, rate=args.rate, timeout=20, retries=3)
    client.get('/configuration')
    print(f'TMDb autenticado. Fichas por revisar: {len(pending_ids)}.', flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists() and args.out.stat().st_size:
        with args.out.open('rb') as stream:
            stream.seek(-1, 2)
            needs_newline = stream.read(1) != b'\n'
        if needs_newline:
            with args.out.open('a', encoding='utf-8') as stream:
                stream.write('\n')

    failures = 0
    # Los lotes mantienen acotada la cola y guardan cada respuesta antes de avanzar.
    with args.out.open('a', encoding='utf-8') as stream, ThreadPoolExecutor(max_workers=args.workers) as pool:
        for start in range(0, len(pending_ids), 96):
            batch = pending_ids[start:start+96]
            jobs = [pool.submit(fetch_text, client, movie_id) for movie_id in batch]
            for job in as_completed(jobs):
                try:
                    record = job.result()
                except DownloadError as error:
                    if 'HTTP 401' in str(error) or 'HTTP 403' in str(error):
                        client.stop.set()
                        raise
                    failures += 1
                else:
                    stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                    stream.flush()
            print(f'Fichas revisadas: {start + len(batch)}/{len(pending_ids)}. Errores: {failures}.', flush=True)
    return int(failures > 0)


if __name__ == '__main__':
    raise SystemExit(main())
