"""Transformaciones compartidas por el entrenamiento y la inferencia."""
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

BASE_INPUTS = ('release_date', 'budget_usd', 'runtime_minutes', 'genres', 'original_language',
               'production_countries', 'director_ids', 'cast_ids')
# Campos opcionales en la inferencia: el panel puede dejarlos vacíos.
OPTIONAL_INPUTS = ('production_company_ids', 'age_certification', 'collection_id')
INPUTS = BASE_INPUTS + OPTIONAL_INPUTS
GENRES = ('Action', 'Adventure', 'Animation', 'Comedy', 'Crime', 'Documentary', 'Drama',
          'Family', 'Fantasy', 'History', 'Horror', 'Music', 'Mystery', 'Romance',
          'Science Fiction', 'TV Movie', 'Thriller', 'War', 'Western')
NUMERIC_BASE = ['log_budget', 'runtime_minutes', 'release_year', 'season_sin', 'season_cos',
                'country_count', 'director_previous', 'cast_previous']
CATEGORICAL_BASE = ['original_language', 'first_country']
# Bloques nuevos, agrupados para medir su aporte por separado.
FEATURE_BLOCKS = {
    'exito_director': ['director_success_rate', 'director_known'],
    'exito_elenco': ['cast_success_rate', 'cast_known'],
    'exito_productora': ['company_success_rate', 'company_known'],
    'productora_previa': ['company_previous'],
    'exito_coleccion': ['collection_success_rate', 'collection_known'],
    'competencia': ['competition_big', 'competition_share'],
}
CATEGORICAL_BLOCKS = {'clasificacion': ['age_certification']}
# Bloques medidos que no mejoraron la exactitud rodante 2017-2022: quedan fuera del pipeline.
EXPERIMENTAL_BLOCKS = ('competencia',)
NUMERIC = NUMERIC_BASE + [name for block, names in FEATURE_BLOCKS.items()
                          if block not in EXPERIMENTAL_BLOCKS for name in names]
CATEGORICAL = CATEGORICAL_BASE + [name for block in CATEGORICAL_BLOCKS.values() for name in block]
BINARY = ['genre_' + genre for genre in GENRES]
# Igual que la regla de la etiqueta: un resultado se conoce 90 días después del estreno.
SETTLE_DAYS = 90
# Personas del elenco principal consideradas para la tasa de éxito.
TOP_CAST = 3
# Competencia: estrenos de al menos 50 M USD a una semana o menos de distancia.
# Por debajo de ese monto la caché no cubre todos los años por igual.
BIG_BUDGET = 50_000_000
COMPETITION_DAYS = 7
CALENDAR_PATH = Path('datos_actualizados/calendario_estrenos.csv')


def load_calendar(path=CALENDAR_PATH):
    """Fechas y presupuestos de estrenos grandes, o None si no se generó el calendario."""
    path = Path(path)
    if not path.is_file():
        return None
    calendar = pd.read_csv(path)
    return calendar.loc[calendar.budget_usd.ge(BIG_BUDGET), ['release_date', 'budget_usd']]


SUCCESS_GROUPS = {'director': 'director_ids', 'cast': 'cast_ids', 'company': 'production_company_ids',
                  'collection': 'collection_id'}


def tokens(value):
    return tuple(dict.fromkeys(part.strip() for part in str(value).split('|')
                               if part.strip())) if pd.notna(value) else ()


def members(value, field):
    if field == 'collection_id':
        # El CSV lo guarda como 315091.0 y el panel como 315091.
        try:
            return (str(int(float(value))),) if value not in (None, '') and pd.notna(value) else ()
        except (TypeError, ValueError):
            return ()
    values = tokens(value)
    return values[:TOP_CAST] if field == 'cast_ids' else values


class MovieFeatures(TransformerMixin, BaseEstimator):
    # Valor por defecto para modelos guardados antes de existir el parámetro (clone lo necesita).
    calendar = None

    def __init__(self, calendar=None):
        self.calendar = calendar

    def fit(self, X, y=None):
        dates = pd.to_datetime(X['release_date'], errors='raise')
        calendar = getattr(self, 'calendar', None)
        self.calendar_ = None
        if calendar is not None and len(calendar):
            frame = calendar.assign(date=pd.to_datetime(calendar['release_date'])).sort_values('date')
            self.calendar_ = (frame.date.to_numpy(dtype='datetime64[D]'),
                              frame.budget_usd.to_numpy(dtype=float),
                              np.r_[0., np.cumsum(frame.budget_usd.to_numpy(dtype=float))])
        self.history_ = {}
        for group in ('director_ids', 'cast_ids', 'production_company_ids'):
            if group not in X:
                continue
            index = defaultdict(list)
            for date, people in zip(dates, X[group]):
                for person in tokens(people):
                    index[person].append(date)
            self.history_[group] = {person: sorted(values) for person, values in index.items()}
        # Las tasas de éxito solo existen si el ajuste recibe la etiqueta.
        self.outcomes_ = None
        if y is not None:
            labels = np.asarray(y, dtype=int)
            self.prior_ = float(labels.mean())
            self.outcomes_ = {}
            for name, field in SUCCESS_GROUPS.items():
                if field not in X:
                    continue
                index = defaultdict(list)
                for date, people, label in zip(dates, X[field], labels):
                    for person in members(people, field):
                        index[person].append((date, label))
                table = self.outcomes_[name] = {}
                for person, cases in index.items():
                    cases.sort()
                    table[person] = ([date for date, _ in cases],
                                     np.r_[0, np.cumsum([label for _, label in cases])])
        return self

    def competition(self, dates, budgets):
        """Estrenos grandes a ±7 días y la parte del presupuesto total de esa semana."""
        days, values, cumulative = self.calendar_
        first, last = days[0], days[-1]
        width = np.timedelta64(COMPETITION_DAYS, 'D')
        count, share = [], []
        for date, budget in zip(dates.to_numpy(dtype='datetime64[D]'), budgets):
            if date - width < first or date + width > last:
                # Fuera del calendario: se imputa en el pipeline.
                count.append(np.nan)
                share.append(np.nan)
                continue
            left = np.searchsorted(days, date - width, side='left')
            right = np.searchsorted(days, date + width, side='right')
            n, total = right - left, cumulative[right] - cumulative[left]
            # La propia película figura en el calendario si es grande: se descuenta.
            same = np.searchsorted(days, date, 'left'), np.searchsorted(days, date, 'right')
            if pd.notna(budget) and np.any(np.isclose(values[same[0]:same[1]], budget)):
                n, total = n - 1, total - budget
            count.append(n)
            share.append(budget / (budget + total) if pd.notna(budget) and budget > 0 else np.nan)
        return count, share

    def success_history(self, dates, X):
        """Tasa suavizada y número de películas previas con resultado ya conocido."""
        result = {}
        for name, field in SUCCESS_GROUPS.items():
            # Un modelo ajustado sin este campo produce la tasa base y cero antecedentes.
            table = self.outcomes_.get(name, {})
            rates, known = [], []
            values = X[field] if field in X else [None] * len(X)
            for date, people in zip(dates, values):
                cutoff = date - pd.Timedelta(days=SETTLE_DAYS)
                n = hits = 0
                for person in members(people, field):
                    if person in table:
                        past, cumulative = table[person]
                        count = bisect_left(past, cutoff)
                        n += count
                        hits += cumulative[count]
                # Suavizado hacia la tasa global: dos películas ficticias con la tasa base.
                rates.append((hits + 2 * self.prior_) / (n + 2))
                known.append(n)
            result[f'{name}_success_rate'], result[f'{name}_known'] = rates, known
        return result

    def transform(self, X):
        dates = pd.to_datetime(X['release_date'], errors='raise')
        result = pd.DataFrame(index=X.index)
        result['log_budget'] = np.log1p(pd.to_numeric(X['budget_usd'], errors='coerce'))
        result['runtime_minutes'] = pd.to_numeric(X['runtime_minutes'], errors='coerce')
        result['release_year'] = dates.dt.year
        month = (dates.dt.month - 1) * (2 * np.pi / 12)
        result['season_sin'], result['season_cos'] = np.sin(month), np.cos(month)
        countries = X['production_countries'].map(tokens)
        result['country_count'] = countries.map(len)
        result['first_country'] = countries.map(lambda values: values[0] if values else '(faltante)')
        result['original_language'] = X['original_language'].fillna('(faltante)').replace('', '(faltante)')
        genres = X['genres'].map(tokens)
        for genre in GENRES:
            result['genre_' + genre] = genres.map(lambda values: int(genre in values))
        for group, column in (('director_ids', 'director_previous'), ('cast_ids', 'cast_previous'),
                              ('production_company_ids', 'company_previous')):
            # Los modelos guardados antes de este cambio no tienen historial de productoras.
            if group not in self.history_:
                continue
            index = self.history_[group]
            values = X[group] if group in X else [None] * len(X)
            result[column] = [max((bisect_left(index.get(person, ()), date)
                                   for person in tokens(people)), default=0)
                              for date, people in zip(dates, values)]
        if getattr(self, 'outcomes_', None) is not None:
            for column, values in self.success_history(dates, X).items():
                result[column] = values
        if getattr(self, 'calendar_', None) is not None:
            budgets = pd.to_numeric(X['budget_usd'], errors='coerce')
            result['competition_big'], result['competition_share'] = self.competition(dates, budgets)
        elif hasattr(self, 'calendar_'):
            # Ajustado sin calendario: columnas vacías para que el pipeline las impute.
            result['competition_big'] = result['competition_share'] = np.nan
        if 'age_certification' in X:
            certification = X['age_certification'].astype(object).where(X['age_certification'].notna(), '')
            result['age_certification'] = certification.astype(str).str.strip().replace('', '(faltante)')
        return result


class MovieHistoryFeatures(MovieFeatures):
    """Añade resultados de otras películas con corte temporal por cada ficha."""

    GROUPS = {
        'director': 'director_ids',
        'elenco': 'cast_ids',
        'productora': 'production_company_ids',
        'coleccion': 'collection_id',
    }
    METRICS = ('n', 'exito_previo', 'ratio_previo')

    def __init__(self, delay_days=180, verified_only=True):
        self.delay_days = delay_days
        self.verified_only = verified_only

    @staticmethod
    def people(row, field):
        values = tokens(getattr(row, field, None))
        return values[:3] if field == 'cast_ids' else values

    def fit(self, X, y=None):
        super().fit(X, y)
        buckets = {group: defaultdict(list) for group in self.GROUPS}
        for row in X.itertuples(index=False):
            available = pd.Timestamp(row.release_date) + pd.Timedelta(days=self.delay_days)
            if self.verified_only:
                observed = pd.to_datetime(row.revenue_observed_at, errors='coerce', utc=True)
                if pd.isna(observed):
                    continue
                available = max(available, observed.tz_convert(None))
            ratio = row.revenue_worldwide_usd / row.budget_usd
            outcome = (available, int(ratio >= 2), min(ratio, 20.0))
            for group, field in self.GROUPS.items():
                for person in self.people(row, field):
                    buckets[group][person].append(outcome)
        self.performance_ = {}
        for group, members in buckets.items():
            table = self.performance_[group] = {}
            for person, cases in members.items():
                dates, hits, ratios = zip(*sorted(cases))
                table[person] = (dates, np.r_[0, np.cumsum(hits)], np.r_[0, np.cumsum(ratios)])
        return self

    def transform(self, X):
        result = super().transform(X)
        values = {group: [] for group in self.GROUPS}
        for row in X.itertuples(index=False):
            date = pd.Timestamp(row.release_date)
            for group, field in self.GROUPS.items():
                n = hits = ratio = 0
                members = self.performance_[group]
                for person in self.people(row, field):
                    if person not in members:
                        continue
                    dates, cumulative_hits, cumulative_ratios = members[person]
                    cutoff = bisect_left(dates, date)
                    n += cutoff
                    hits += cumulative_hits[cutoff]
                    ratio += cumulative_ratios[cutoff]
                # En equipos de varias personas la unidad es la participación, no la película única.
                values[group].append((n, (hits + 2) / (n + 4) if n else np.nan,
                                      ratio / n if n else np.nan))
        for group, rows in values.items():
            columns = [f'{group}_{metric}' for metric in self.METRICS]
            result[columns] = pd.DataFrame(rows, columns=columns, index=X.index)
        return result


def load_dataset(path, splits=None):
    header = pd.read_csv(path, nrows=0).columns
    required = [*INPUTS, 'tmdb_id', 'split', 'success', 'revenue_worldwide_usd', 'eligible_for_training']
    missing = [name for name in required if name not in header]
    if missing:
        raise ValueError(f'Al CSV {path} le faltan columnas: {", ".join(missing)}. '
                         'Regenera el dataset con build_movies_dataset.py.')
    data = pd.read_csv(path, dtype={name: str for name in
                       ('director_ids', 'cast_ids', 'production_countries',
                        'production_company_ids', 'age_certification')})
    if splits is not None:
        data = data.loc[data['split'].isin(splits)].copy()
    dates = pd.to_datetime(data['release_date'], errors='raise')
    if (data.empty or dates.isna().any() or data.tmdb_id.duplicated().any()
            or not data['success'].isin((0, 1)).all()
            or not dates.dt.year.between(2015, 2024).all()
            or not (data['budget_usd'].gt(0) & data['revenue_worldwide_usd'].gt(0)).all()
            or not data['eligible_for_training'].eq(1).all()):
        raise ValueError('El CSV debe contener IDs únicos, fechas del período y etiquetas válidas.')
    computed = data['revenue_worldwide_usd'].ge(2 * data['budget_usd']).astype(int)
    expected = np.select([dates.dt.year.le(2021), dates.dt.year.eq(2022)], ['train', 'val'], 'test')
    if not computed.eq(data['success']).all() or not data['split'].eq(expected).all():
        raise ValueError('Etiquetas o particiones incompatibles con la Ruta A.')
    data['year'] = dates.dt.year
    data['runtime_minutes'] = data['runtime_minutes'].where(data['runtime_minutes'].gt(0))
    return data.sort_values(['release_date', 'tmdb_id']).reset_index(drop=True)

