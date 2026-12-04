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
DEFAULT_MODEL = Path('resultados/ruta_a_v3/modelo.joblib')
# Solo campos base: el historial guardado antes de añadir productoras y clasificación sigue coincidiendo.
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
    for key in ('cast_ids', 'director_ids', 'production_company_ids'):
        info[key] = text_list(info[key], lambda x: re.fullmatch(r'[1-9][0-9]{0,14}', x), 30)
    collection = info['collection_id']
    if collection in (None, ''):
        info['collection_id'] = None
    elif isinstance(collection, str) and re.fullmatch(r'[1-9][0-9]{0,14}', collection):
        info['collection_id'] = int(collection)
    elif (type(collection) in (int, float) and math.isfinite(collection)
          and float(collection).is_integer() and 0 < collection < 10**15):
        # El CSV guarda los IDs como 591122.0; se aceptan si son enteros.
        info['collection_id'] = int(collection)
    else:
        raise ValueError('La colección debe ser un ID numérico de TMDb.')
    certification = info['age_certification']
    if certification in (None, ''):
        info['age_certification'] = None
    elif (not isinstance(certification, str)
          or not re.fullmatch(r'[A-Z]{2}:[^\x00-\x1f\x7f|]{1,60}', certification)):
        raise ValueError('La clasificación por edades debe tener la forma PAÍS:CÓDIGO, por ejemplo US:PG-13.')
    language = info['original_language']
    if language in (None, ''):
        info['original_language'] = None
    elif not isinstance(language, str) or not re.fullmatch(r'[a-z]{2,3}', language):
        raise ValueError('El idioma debe ser un código ISO.')
    return info


FEATURE_LABELS = {
    'log_budget': 'Presupuesto', 'runtime_minutes': 'Duración', 'release_year': 'Año de estreno',
    'season_sin': 'Época del año', 'season_cos': 'Época del año', 'country_count': 'Número de países',
    'director_previous': 'Trayectoria de la dirección', 'cast_previous': 'Trayectoria del elenco',
    'director_success_rate': 'Éxitos previos de la dirección', 'director_known': 'Éxitos previos de la dirección',
    'cast_success_rate': 'Éxitos previos del elenco', 'cast_known': 'Éxitos previos del elenco',
    'company_success_rate': 'Éxitos previos de la productora', 'company_known': 'Éxitos previos de la productora',
    'company_previous': 'Títulos previos de la productora',
    'collection_success_rate': 'Resultado previo de la franquicia',
    'collection_known': 'Resultado previo de la franquicia',
    'original_language': 'Idioma original', 'first_country': 'País de producción',
    'age_certification': 'Clasificación por edades',
}


def feature_label(name):
    """Agrupa una columna transformada (p. ej. cat__original_language_en) en su variable de origen."""
    base = name.split('__', 1)[-1].removeprefix('missingindicator_')
    if base.startswith('genre_'):
        return 'Géneros'
    for key in sorted(FEATURE_LABELS, key=len, reverse=True):
        if base == key or base.startswith(key + '_'):
            return FEATURE_LABELS[key]
    return base


def reference_point(bundle, records):
    """Fila transformada promedio de las fichas de validación: el punto contra el que se explica."""
    model = bundle['pipeline'][-1]
    if not hasattr(model, 'coef_') or not records:
        return None
    frame = pd.DataFrame([{key: row.get(key) for key in INPUTS} for row in records], columns=INPUTS)
    return np.asarray(bundle['pipeline'][:-1].transform(frame)).mean(axis=0)


def drivers(bundle, X, reference, top=3):
    """Variables que más mueven el puntaje de un modelo lineal respecto de una ficha promedio."""
    model = bundle['pipeline'][-1]
    if reference is None or not hasattr(model, 'coef_'):
        return None
    transformed = np.asarray(bundle['pipeline'][:-1].transform(X))[0]
    names = bundle['pipeline'][-2].get_feature_names_out()
    effects = {}
    for name, value in zip(names, (transformed - reference) * model.coef_[0]):
        label = feature_label(name)
        effects[label] = effects.get(label, 0.) + float(value)
    ranked = sorted(effects.items(), key=lambda item: -abs(item[1]))
    # En log-odds: menos de 0,05 apenas cambia la probabilidad.
    return [{'label': label, 'effect': round(effect, 3)} for label, effect in ranked[:top] if abs(effect) >= .05]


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
    selective = bundle.get('selective')
    # Predicción selectiva: cerca del corte el modelo no se pronuncia.
    confident = (None if not selective or bundle['name'] == 'mayoria'
                 else bool(abs(ranking[0] - bundle['threshold']) >= selective['margin']))
    if confident is False:
        alerts.append('Puntaje cercano al corte: el modelo no se pronuncia sobre esta ficha.')
    return {'record': info, 'status': 'accepted', 'prediction': predicted, 'alerts': alerts,
            'confident': confident, 'drivers': drivers(bundle, X.iloc[:1], bundle.get('_reference')),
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
    prospective = None
    path_2025 = model_path.with_name('prueba_2025') / 'prueba_2025.json'
    if path_2025.is_file():
        p25 = json.loads(path_2025.read_text(encoding='utf-8'))
        if p25.get('model_dataset_sha256') == bundle.get('dataset_sha256'):
            prospective = {'year': p25['year'], 'n': p25['n'], 'accuracy': p25['metrics']['accuracy'],
                           'selective_accuracy': p25['selective']['accuracy'],
                           'selective_coverage': p25['selective']['coverage']}
    return {'prospective': prospective, 'n': metrics['n'], 'years': sorted(report['by_year']),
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
                             'evaluation': getattr(self.server, 'evaluation', None), 'manual_entry': True,
                             'selective': self.server.bundle.get('selective')})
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
    examples_path = args.model.with_name('ejemplos_demo.json')
    examples = json.loads(examples_path.read_text(encoding='utf-8')) if examples_path.is_file() else []
    bundle['_reference'] = reference_point(bundle, examples)
    if examples:
        # Primera predicción en el arranque: evita que el primer envío del generador espere la carga.
        predict(bundle, {key: examples[0].get(key) for key in INPUTS})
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

