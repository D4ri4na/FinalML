"""Transformaciones compartidas por el entrenamiento y la inferencia."""
from bisect import bisect_left
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

INPUTS = ('release_date', 'budget_usd', 'runtime_minutes', 'genres', 'original_language',
          'production_countries', 'director_ids', 'cast_ids')
GENRES = ('Action', 'Adventure', 'Animation', 'Comedy', 'Crime', 'Documentary', 'Drama',
          'Family', 'Fantasy', 'History', 'Horror', 'Music', 'Mystery', 'Romance',
          'Science Fiction', 'TV Movie', 'Thriller', 'War', 'Western')
NUMERIC = ['log_budget', 'runtime_minutes', 'release_year', 'season_sin', 'season_cos',
           'country_count', 'director_previous', 'cast_previous']
CATEGORICAL = ['original_language', 'first_country']
BINARY = ['genre_' + genre for genre in GENRES]


def tokens(value):
    return tuple(dict.fromkeys(part.strip() for part in str(value).split('|')
                               if part.strip())) if pd.notna(value) else ()


class MovieFeatures(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        dates = pd.to_datetime(X['release_date'], errors='raise')
        self.history_ = {}
        for group in ('director_ids', 'cast_ids'):
            index = defaultdict(list)
            for date, people in zip(dates, X[group]):
                for person in tokens(people):
                    index[person].append(date)
            self.history_[group] = {person: sorted(values) for person, values in index.items()}
        return self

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
        for group, column in (('director_ids', 'director_previous'), ('cast_ids', 'cast_previous')):
            index = self.history_[group]
            result[column] = [max((bisect_left(index.get(person, ()), date)
                                   for person in tokens(people)), default=0)
                              for date, people in zip(dates, X[group])]
        return result


def load_dataset(path):
    data = pd.read_csv(path, dtype={name: str for name in
                       ('director_ids', 'cast_ids', 'production_countries')})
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

