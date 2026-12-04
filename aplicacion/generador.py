"""Remite fichas coherentes, con fallos e interrupciones programables."""
from argparse import ArgumentParser
import json
from pathlib import Path
import random
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4


def synthetic_profile(template, rng):
    """Varia campos numéricos sin romper la combinación de los metadatos de la ficha."""
    record = dict(template)
    record['budget_usd'] = min(2_000_000_000, max(1, round(record['budget_usd'] * rng.uniform(.9, 1.1))))
    if record['runtime_minutes'] is not None:
        record['runtime_minutes'] = min(1440, max(1, round(record['runtime_minutes']) + rng.randint(-5, 5)))
    return record


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--examples', type=Path,
                        default=Path('resultados/ruta_a_v3/ejemplos_demo.json'))
    parser.add_argument('--port', type=int, default=8050)
    parser.add_argument('--interval', type=float, default=5)
    parser.add_argument('--count', type=int, default=0, help='Cero ejecuta hasta interrumpirlo.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--scenario', choices=('normal', 'demostracion', 'deriva'), default='demostracion')
    args = parser.parse_args()
    if not 4 <= args.interval <= 10 or args.count < 0:
        parser.error('Usar un intervalo de 4 a 10 segundos y una cantidad no negativa.')
    if not args.examples.is_file():
        parser.error(f'No se encontraron fichas en {args.examples}. Entrena la versión final o indica --examples.')
    rows = json.loads(args.examples.read_text(encoding='utf-8'))
    if not rows:
        parser.error('El archivo no contiene fichas.')
    rng = random.Random(args.seed)
    opener = build_opener(ProxyHandler({}))
    iteration = 0
    while not args.count or iteration < args.count:
        started = time.monotonic()
        scenario = iteration % 7 if args.scenario == 'demostracion' else 0
        record = synthetic_profile(rng.choice(rows), rng)
        title = record.pop('title', None)
        if args.scenario == 'deriva' and iteration >= 10:
            record['budget_usd'] = 900_000_000
        if scenario == 2:
            record['runtime_minutes'] = None
        elif scenario == 3:
            record['budget_usd'] = 900_000_000
        elif scenario == 4:
            record['budget_usd'] = -1
        elif scenario == 5:
            print('Pausa simulada. Se reanuda automáticamente.', flush=True)
            time.sleep(3 * args.interval)
            # La pausa no cuenta como parte del intervalo: el siguiente envío respeta la cadencia.
            started = time.monotonic()
        request = Request(f'http://127.0.0.1:{args.port}/api/predecir',
                          data=json.dumps({'event_id': str(uuid4()), 'record': record,
                                           'source': 'simulacion', 'title': title}).encode(),
                          headers={'Content-Type': 'application/json'}, method='POST')
        while True:
            try:
                with opener.open(request, timeout=2) as response:
                    result = json.load(response)
                    print(f'Envío {iteration + 1} aceptado. Clase {result["prediction"]}.', flush=True)
                break
            except HTTPError as error:
                if error.code < 500:
                    print(f'Envío {iteration + 1} rechazado. HTTP {error.code}.', flush=True)
                    break
                print('Servicio temporalmente no disponible.', flush=True)
            except (URLError, TimeoutError, ConnectionError) as error:
                print(f'Sin conexión ({error}). Se reintenta el mismo envío.', flush=True)
            time.sleep(args.interval)
        iteration += 1
        if not args.count or iteration < args.count:
            time.sleep(max(0, args.interval - (time.monotonic() - started)))


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass

