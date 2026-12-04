"""Servicio HTTP local y panel de predicción."""
import argparse
from contextlib import closing
from datetime import date, datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
import sqlite3
from time import perf_counter
from uuid import UUID

import joblib
import numpy as np
import pandas as pd

from variables import GENRES, INPUTS

HTML = Path(__file__).with_name('panel.html')
DEFAULT_MODEL = Path('resultados/ruta_a_v1/modelo.joblib')
TITLE_FIELDS = ('release_date', 'genres', 'original_language', 'production_countries',
                'director_ids', 'cast_ids')


def text_list(value, expression, max_items):
    if value in (None, ''):
        return None
    if not isinstance(value, str) or len(value) > 450:
        raise ValueError('Lista de texto inválida.')
    parts = value.split('|')
    if len(parts) > max_items or any(not expression(part) for part in parts):
        raise ValueError('Elementos de lista fuera del esquema.')
    return '|'.join(dict.fromkeys(parts))


def numeric(value, minimum, maximum, name, optional=False):
    if value is None and optional:
        return None
    if (type(value) not in (int, float) or not minimum <= value <= maximum
            or not math.isfinite(value)):
        raise ValueError(f'{name} debe estar entre {minimum} y {maximum}.')
    return value


def validate(record):
    if not isinstance(record, dict) or set(record) - set(INPUTS):
        raise ValueError('El registro contiene campos ajenos al esquema.')
    info = {key: record.get(key) for key in INPUTS}
    try:
        parsed = date.fromisoformat(info['release_date'])
        if parsed.isoformat() != info['release_date'] or not 1900 <= parsed.year <= 2100:
            raise ValueError
    except (TypeError, ValueError):
        raise ValueError('El estreno requiere una fecha AAAA-MM-DD válida.') from None
    info['budget_usd'] = numeric(info['budget_usd'], 1, 2e9, 'Presupuesto')
    info['runtime_minutes'] = numeric(info['runtime_minutes'], 1, 1440, 'Duración', optional=True)
    info['genres'] = text_list(info['genres'], lambda x: x in GENRES, len(GENRES))
    info['production_countries'] = text_list(info['production_countries'],
                                            lambda x: re.fullmatch(r'[A-Z]{2}', x), 30)
    for key in ('cast_ids', 'director_ids'):
        info[key] = text_list(info[key], lambda x: re.fullmatch(r'[1-9][0-9]{0,14}', x), 30)
    language = info['original_language']
    if language in (None, ''):
        info['original_language'] = None
    elif not isinstance(language, str) or not re.fullmatch(r'[a-z]{2,3}', language):
        raise ValueError('El idioma debe ser un código ISO.')
    return info


def predict(bundle, record):
    start = perf_counter()
    info = validate(record)
    alerts = []
    outliers = []
    for name, (low, high) in bundle['bounds'].items():
        value = info[name]
        if value is None:
            alerts.append('Duración faltante. El pipeline aplica su imputación.')
        elif not low <= value <= high:
            outliers.append(name)
            alerts.append(f'{"Presupuesto" if name == "budget_usd" else "Duración"} fuera del percentil 1–99 de entrenamiento.')
    if not 2015 <= int(info['release_date'][:4]) <= 2024:
        alerts.append('Año fuera del período evaluado.')
    pipeline = bundle['pipeline']
    # Pequeña sensibilidad local. Cada cambio conserva el resto de la ficha.
    variations = [info, {**info, 'budget_usd': max(1, info['budget_usd'] * .75)},
                  {**info, 'runtime_minutes': max(1, info['runtime_minutes'] - 15)
                  if info['runtime_minutes'] is not None else 100}]
    X = pd.DataFrame(variations, columns=INPUTS)
    if bundle['score_type'] == 'probability':
        ranking = pipeline.predict_proba(X)[:, 1]
    else:
        ranking = pipeline.decision_function(X)
    predicted = (int(pipeline.predict(X.iloc[:1])[0]) if bundle['name'] == 'mayoria'
                 else int(ranking[0] >= bundle['threshold']))
    changes = ranking[1:] - ranking[0]
    return {'record': info, 'status': 'accepted', 'prediction': predicted, 'alerts': alerts,
            'score': float(ranking[0]), 'score_type': bundle['score_type'],
            'threshold': None if bundle['name'] == 'mayoria' else bundle['threshold'],
            'outliers': outliers, 'latency_ms': round((perf_counter() - start) * 1000, 2),
            'version': bundle['version'],
            'sensitivity': {'Presupuesto −25 %': round(float(changes[0]), 4),
                            'Duración −15 min' if info['runtime_minutes'] is not None else
                            'Duración informada de 100 min': round(float(changes[1]), 4)}}


def recent_metrics(events, version):
    accepted = [event for event in events if event.get('version') == version
                and event['status'] == 'accepted' and 'outliers' in event]
    latencies = [event['latency_ms'] for event in accepted]
    p95 = round(float(np.percentile(latencies, 95)), 2) if latencies else None
    window = accepted[:20]
    measured = {
        key: [event for event in window if event['record'][key] is not None]
        for key in ('budget_usd', 'runtime_minutes')
    }
    drift_indicators = {}
    for key, records in measured.items():
        count = sum(key in event['outliers'] for event in records)
        drift_indicators[key] = {'n': len(records), 'outliers': count,
                                 'alert': len(records) >= 10 and 10 * count >= 3 * len(records)}
    return {'p95_latency_ms': p95, 'latency_n': len(latencies), 'drift_indicators': drift_indicators}


def evaluation_summary(model_path, bundle):
    report_path = model_path.with_name('prueba.json')
    if not report_path.is_file():
        return None
    report = json.loads(report_path.read_text(encoding='utf-8'))
    if (report.get('dataset_sha256') != bundle.get('dataset_sha256')
            or report.get('model') != bundle['name']):
        return None
    metrics = report['metrics']
    _, fp = metrics['confusion'][0]
    fn, tp = metrics['confusion'][1]
    return {'n': metrics['n'], 'years': sorted(report['by_year']),
            'exploratory': report['exploratory'], 'f1_macro': metrics['f1_macro'],
            'baseline_f1_macro': report['baseline_metrics']['f1_macro'],
            'recognized_positive': tp, 'actual_positive': tp + fn,
            'predicted_positive': tp + fp}


def demo_titles(path):
    if not path.is_file():
        return {}
    titles = {}
    for row in json.loads(path.read_text(encoding='utf-8')):
        title = row.get('title')
        if title:
            key = tuple(row.get(field) for field in TITLE_FIELDS)
            titles[key] = title if key not in titles or titles[key] == title else None
    return titles


class Handler(BaseHTTPRequestHandler):
    def send_body(self, status, body, content_type='application/json; charset=utf-8'):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', len(body))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def reply(self, status, payload):
        self.send_body(status, json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8'))

    def do_GET(self):
        if self.path == '/':
            self.send_body(200, HTML.read_bytes(), 'text/html; charset=utf-8')
        elif self.path == '/api/historial':
            with closing(sqlite3.connect(self.server.db_path, timeout=10)) as conn:
                rows = conn.execute('SELECT payload FROM events ORDER BY rowid DESC LIMIT 100').fetchall()
            events = [json.loads(row[0]) for row in rows]
            version = self.server.bundle['version']
            titles = getattr(self.server, 'demo_titles', {})
            for event in events:
                if (event.get('version') == version and event.get('source') == 'simulacion'
                        and 'title' not in event and event.get('record')):
                    key = tuple(event['record'].get(field) for field in TITLE_FIELDS)
                    if title := titles.get(key):
                        event['title'] = title
            self.reply(200, {'events': events, 'model': self.server.bundle['name'], 'version': version,
                             'monitoring': recent_metrics(events, version),
                             'evaluation': getattr(self.server, 'evaluation', None), 'manual_entry': True})
        else:
            self.reply(404, {'error': 'Ruta desconocida.'})

    def do_POST(self):
        if self.path != '/api/predecir':
            return self.reply(404, {'error': 'Ruta desconocida.'})
        try:
            length = int(self.headers['Content-Length'])
            if not 0 < length <= 8192:
                raise ValueError('Tamaño de mensaje inválido.')
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError('El mensaje debe ser un objeto JSON.')
            event = str(UUID(payload['event_id']))
        except (ValueError, KeyError, AttributeError, TypeError, OverflowError):
            return self.reply(400, {'error': 'Mensaje inválido. Se requiere JSON y event_id UUID.'})
        try:
            with closing(sqlite3.connect(self.server.db_path, timeout=1)) as conn:
                previous = conn.execute('SELECT payload FROM events WHERE event_id=?', (event,)).fetchone()
                if previous:
                    result = json.loads(previous[0])
                else:
                    try:
                        result = predict(self.server.bundle, payload.get('record'))
                    except (ValueError, TypeError) as error:
                        result = {'status': 'rejected', 'error': str(error)}
                    result.update(event_id=event, received_at=datetime.now(timezone.utc).isoformat(),
                                  version=self.server.bundle['version'])
                    if payload.get('source') in ('simulacion', 'manual'):
                        result['source'] = payload['source']
                    title = payload.get('title')
                    if isinstance(title, str) and (title := ' '.join(title.split())):
                        result['title'] = title[:250]
                    with conn:
                        conn.execute('INSERT OR IGNORE INTO events VALUES (?, ?)',
                                     (event, json.dumps(result, ensure_ascii=False, allow_nan=False)))
                    result = json.loads(conn.execute('SELECT payload FROM events WHERE event_id=?',
                                                     (event,)).fetchone()[0])
        except sqlite3.OperationalError as error:
            self.log_error('Historial no disponible: %s', error)
            return self.reply(503, {'error': 'Historial temporalmente no disponible.'})
        self.reply(200 if result['status'] == 'accepted' else 422, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--history', type=Path)
    parser.add_argument('--port', default=8050, type=int)
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f'No se encontró el modelo {args.model}. Entrena la versión final o indica --model.')
    bundle = joblib.load(args.model)
    db = args.history or args.model.with_name('historial.sqlite')
    db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute('CREATE TABLE IF NOT EXISTS events (event_id TEXT UNIQUE NOT NULL, payload TEXT NOT NULL)')
    with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as server:
        server.bundle, server.db_path = bundle, db
        server.evaluation = evaluation_summary(args.model, bundle)
        server.demo_titles = demo_titles(args.model.with_name('ejemplos_demo.json'))
        print(f'Panel activo en http://127.0.0.1:{args.port}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()

