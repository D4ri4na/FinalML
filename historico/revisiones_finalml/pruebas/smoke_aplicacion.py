import io
import json
import os
from pathlib import Path
import socket
import sqlite3
import sys
from threading import Thread
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import ProxyHandler, build_opener
from uuid import uuid4

import joblib

sys.path.insert(0, str(Path.cwd()))
from aplicacion import generador, servicio

root = Path('resultados/ruta_a_exploratoria')
db = Path('resultados/smoke_historial.sqlite')
with sqlite3.connect(db) as conn:
    conn.execute('CREATE TABLE IF NOT EXISTS events (event_id TEXT UNIQUE NOT NULL, payload TEXT NOT NULL)')
    conn.execute('DELETE FROM events')
bundle = joblib.load(root / 'modelo.joblib')
with servicio.ThreadingHTTPServer(('127.0.0.1', 0), servicio.Handler) as server:
    server.bundle, server.db_path = bundle, db
    host, port = server.server_address
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        try:
            opener = build_opener(ProxyHandler({}))
            assert b'Taquilla' in opener.open(f'http://{host}:{port}/', timeout=2).read()
            mode = 'socket HTTP'
        except (OSError, PermissionError):
            class FakeConnection:
                def __init__(self, message):
                    self.input, self.output = io.BytesIO(message), io.BytesIO()

                def makefile(self, *args, **kwargs):
                    return self.input

                def sendall(self, message):
                    self.output.write(message)

            def request_to_handler(request, timeout=None):
                if isinstance(request, str):
                    head, body = 'GET /api/historial HTTP/1.1', b''
                else:
                    body = request.data
                    head = f'POST /api/predecir HTTP/1.1\r\nContent-Length: {len(body)}'
                conn = FakeConnection(head.encode() + b'\r\nConnection: close\r\n\r\n' + body)
                servicio.Handler(conn, ('127.0.0.1', 1234), server)
                header, result = conn.output.getvalue().split(b'\r\n\r\n', 1)
                status = int(header.split()[1])
                if status >= 400:
                    raise HTTPError('http://127.0.0.1', status, 'test', {}, io.BytesIO(result))
                return io.BytesIO(result)

            opener = SimpleNamespace(open=request_to_handler)
            mode = 'handler HTTP con transporte en memoria'
        with patch.object(generador, 'build_opener', return_value=opener), patch.object(generador.time, 'sleep'):
            sys.argv = ['generador', '--port', str(port), '--interval', '5', '--count', '7']
            generador.main()
        with opener.open(f'http://{host}:{port}/api/historial', timeout=2) as response:
            events = json.load(response)['events']
        assert len(events) == 7, events
        assert sum(event['status'] == 'rejected' for event in events) == 1, events
        assert sum(event['status'] == 'accepted' for event in events) == 6, events
        assert any('faltante' in note for event in events for note in event.get('alerts', []))
        assert any('percentil' in note for event in events for note in event.get('alerts', []))
        original = next(event for event in events if event['status'] == 'accepted')
        request = generador.Request(f'http://{host}:{port}/api/predecir', method='POST',
                                    data=json.dumps({'event_id': original['event_id'],
                                                     'record': original['record']}).encode())
        with opener.open(request, timeout=2) as response:
            assert json.load(response) == original
        print(mode, '6 aceptados, 1 rechazado, idempotencia confirmada.')
        print('Latencia observada', [x['latency_ms'] for x in events if 'latency_ms' in x])
    finally:
        server.shutdown()

