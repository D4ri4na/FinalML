"""Experimentos de desarrollo de FinalML. La prueba publicada queda fuera."""
from argparse import ArgumentParser
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
from statistics import NormalDist

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from build_movies_dataset import atomic_json, label_row, parse_date, read_cache
from entrenar import file_hash, temporal_folds
from evaluar_tecnica import fractional_learning_curve
# Se conserva la ficha base de estas corridas para que el registro siga siendo comparable.
from variables import (BINARY, CATEGORICAL_BASE as CATEGORICAL, INPUTS,
                       NUMERIC_BASE as NUMERIC, MovieHistoryFeatures, load_dataset)

DATA = Path('datos_actualizados/ruta_a/cobertura/tmdb/peliculas_elegibles.csv')
OUT = Path('resultados/exactitud_desarrollo_v2')
REGISTRY = Path('experimentos/registro_exactitud.csv')
CACHE = Path('datos_actualizados/cache_tmdb_v2/details.jsonl')
TARGET = .80
CATEGORICAL_EXTENDED = [*CATEGORICAL, 'age_certification']
HISTORY_INPUTS = [*INPUTS,
                  'revenue_worldwide_usd', 'revenue_observed_at']
CANDIDATE_THRESHOLDS = np.r_[.30:.71:.025]
OUTCOME_LANGUAGE = re.compile(
    r'box[ -]office|opening weekend|critical acclaim|audience score|tickets sold|taquilla',
    re.IGNORECASE,
)
# Promedios anuales del CPI-U, BLS, serie CUUR0000SA0.
# https://www.bls.gov/cpi/tables/supplemental-files/historical-cpi-u-202312.pdf
CPI_U = {
    2006: 201.6, 2007: 207.342, 2008: 215.303, 2009: 214.537, 2010: 218.056,
    2011: 224.939, 2012: 229.594, 2013: 232.957, 2014: 236.736, 2015: 237.017,
    2016: 240.007, 2017: 245.120, 2018: 251.107, 2019: 255.657, 2020: 258.811,
    2021: 270.970,
}


@dataclass(frozen=True)
class Experiment:
    name: str
    block: str
    model: str
    hypothesis: str
    trim: bool = False
    extended: bool = False
    text: bool = False
    leaves: int = 12
    real_budget: bool = False


RUNS = (
    Experiment('arbol_control', 'base', 'tree', 'Regla actual con umbral original'),
    Experiment('logistica_base', 'base', 'logistic', 'Regularización y combinación lineal de la ficha'),
    Experiment('bosque_base', 'base', 'forest', 'Robustez al promediar árboles'),
    Experiment('gradiente_base', 'base', 'boost', 'Interacciones sin variables nuevas'),
    Experiment('gradiente_personas', 'people', 'boost', 'Historial de dirección y elenco'),
    Experiment('gradiente_productoras', 'companies', 'boost', 'Añadir historial de productoras'),
    Experiment('gradiente_metadata', 'metadata', 'boost', 'Clasificación de edades y contexto temporal'),
    Experiment('gradiente_completo', 'full', 'boost', 'Combinar metadatos, historiales y franquicias'),
    Experiment('bosque_completo', 'full', 'forest', 'Promediar árboles con las variables ampliadas'),
    Experiment('logistica_completa', 'full', 'logistic', 'Contrastar el gradiente con regresión regularizada'),
    Experiment('gradiente_sin_grises', 'full', 'boost', 'Excluir casos ambiguos del ajuste', trim=True),
    Experiment('regresion_del_ratio', 'full', 'ratio', 'Modelar el retorno continuo y después aplicar un umbral'),
    Experiment('arbol_mas_datos', 'base', 'tree', 'Más películas históricas sin variables nuevas', extended=True),
    Experiment('gradiente_mas_datos', 'full', 'boost', 'Historias más largas y mayor muestra de ajuste', extended=True),
    Experiment('logistica_mas_datos', 'full', 'logistic', 'Separar el efecto de los datos y el del gradiente', extended=True),
    Experiment('logistica_presupuesto_real', 'full', 'logistic',
               'Comparar presupuestos históricos con CPI-U rezagado', extended=True, real_budget=True),
)
ENSEMBLE = ('gradiente_completo', 'bosque_completo', 'logistica_completa')
TEXT_RUNS = (
    Experiment('logistica_sinopsis', 'base', 'logistic', 'Ficha base y sinopsis en TF-IDF', text=True),
    Experiment('logistica_sinopsis_e_historial', 'full', 'logistic', 'Sinopsis y antecedentes comerciales', text=True),
    Experiment('gradiente_sinopsis', 'full', 'boost', 'Interacciones con temas de la sinopsis', text=True),
    Experiment('logistica_texto_mas_datos', 'full', 'logistic',
               'Antecedentes ampliados y texto donde fue recolectado', extended=True, text=True),
)
LIGHTGBM_RUNS = (
    Experiment('lightgbm_7', 'full', 'lightgbm', 'Árboles pequeños con la ficha ampliada', leaves=7),
    Experiment('lightgbm_15', 'full', 'lightgbm', 'Interacciones con mayor capacidad', leaves=15),
    Experiment('lightgbm_mas_datos_7', 'full', 'lightgbm', 'Mayor historial y árboles pequeños', extended=True, leaves=7),
    Experiment('lightgbm_mas_datos_15', 'full', 'lightgbm', 'Mayor historial y árboles medianos', extended=True, leaves=15),
)


def predictors(fit, evaluate):
    past = fit[HISTORY_INPUTS]
    history = MovieHistoryFeatures(verified_only=False).fit(past)

    def transform(frame):
        new = history.transform(frame[list(INPUTS)])
        new['age_certification'] = frame.age_certification.fillna('(faltante)').astype(str).str.strip()
        new['age_certification'] = new.age_certification.replace('', '(faltante)')
        if 'movie_text' in frame:
            new['movie_text'] = frame['movie_text']
        new['pandemic_period'] = frame.year.isin((2020, 2021)).astype(int)
        release = pd.to_datetime(frame.release_date)
        # Se usa un promedio anual publicado con holgura antes de cada fecha de estreno.
        cpi_year = release.dt.year - 1 - release.dt.month.le(2).astype(int)
        new['log_real_budget'] = np.log1p(frame.budget_usd * CPI_U[2020] / cpi_year.map(CPI_U))
        days = release.to_numpy(dtype='datetime64[D]')
        train_dates = pd.to_datetime(fit.release_date).to_numpy(dtype='datetime64[D]')
        budgets = fit.budget_usd.to_numpy()
        relative = []
        for date, budget in zip(days, frame.budget_usd):
            left, right = np.searchsorted(train_dates, [date - np.timedelta64(730, 'D'), date])
            relative.append(np.log(budget / np.median(budgets[left:right])) if right > left else np.nan)
        new['log_budget_relative'] = relative
        return new

    return transform(fit), transform(evaluate)


def model_for(run):
    base = [*NUMERIC, *BINARY]
    if run.real_budget:
        base[base.index('log_budget')] = 'log_real_budget'
    histories = {
        group: [f'{group}_{metric}' for metric in MovieHistoryFeatures.METRICS]
        for group in MovieHistoryFeatures.GROUPS
    }
    numbers, categories = base.copy(), CATEGORICAL
    if run.block in ('people', 'companies', 'full'):
        numbers += histories['director'] + histories['elenco']
    if run.block in ('companies', 'full'):
        numbers += histories['productora']
    if run.block == 'full':
        numbers += histories['coleccion']
    if run.block in ('metadata', 'full'):
        numbers += ['pandemic_period', 'log_budget_relative']
        categories = CATEGORICAL_EXTENDED
    columns = [
        ('numeric', make_pipeline(SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True),
                                  StandardScaler()), numbers),
        ('category', OneHotEncoder(handle_unknown='ignore', min_frequency=5, sparse_output=False), categories),
    ]
    if run.text:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=8000, sublinear_tf=True)
        text_features = (make_pipeline(vectorizer, TruncatedSVD(n_components=32, random_state=42))
                         if run.model == 'boost' else vectorizer)
        columns.append(('text', text_features, 'movie_text'))
    prep = ColumnTransformer(columns)
    estimators = {
        'tree': DecisionTreeClassifier(max_depth=6, min_samples_leaf=15, random_state=42),
        'logistic': LogisticRegression(C=.1, max_iter=1000),
        'forest': RandomForestClassifier(n_estimators=160, min_samples_leaf=6, max_depth=9,
                                         n_jobs=1, random_state=42),
        'boost': HistGradientBoostingClassifier(max_iter=120, learning_rate=.05, max_leaf_nodes=12,
                                               l2_regularization=2, random_state=42),
        'ratio': HistGradientBoostingRegressor(max_iter=120, learning_rate=.05, max_leaf_nodes=12,
                                              l2_regularization=2, random_state=42),
    }
    if run.name in ('arbol_control', 'arbol_mas_datos'):
        # Replica la codificación sin agrupar categorías del pipeline publicado.
        prep.set_params(category__min_frequency=None)
    if run.model == 'lightgbm':
        from lightgbm import LGBMClassifier

        return make_pipeline(prep, LGBMClassifier(n_estimators=180, learning_rate=.035,
                                                  num_leaves=run.leaves, min_child_samples=30,
                                                  colsample_bytree=.85, reg_lambda=3.0, n_jobs=1,
                                                  random_state=42, verbosity=-1))
    return make_pipeline(prep, estimators[run.model])


def predict(run, train, val, frames=None):
    fit = train
    if run.trim:
        ratio = train.revenue_worldwide_usd.div(train.budget_usd)
        fit = train.loc[~ratio.between(1.7, 2.3)]
        frames = None
    if frames is None:
        frames = predictors(fit, val)
    Xin, Xout = frames
    y = fit.success
    model = model_for(run)
    if run.model == 'ratio':
        log_ratio = np.log(fit.revenue_worldwide_usd.div(fit.budget_usd))
        scores = model.fit(Xin, log_ratio).predict(Xout) - np.log(2)
        return 1 / (1 + np.exp(-np.clip(scores, -40, 40)))
    return model.fit(Xin, y).predict_proba(Xout)[:, 1]


def summary(y, pred):
    lo, hi = wilson(int(np.equal(y, pred).sum()), len(y))
    return {
        'n': len(y), 'accuracy': accuracy_score(y, pred), 'accuracy_wilson_95': [lo, hi],
        'f1_macro': f1_score(y, pred, average='macro', zero_division=0),
        'recall_positive': recall_score(y, pred, zero_division=0),
        'precision_positive': precision_score(y, pred, zero_division=0),
    }


def wilson(hits, n):
    if not n:
        return None, None
    z = NormalDist().inv_cdf(.975)
    seen = hits / n
    weight = 1 + z * z / n
    center = (seen + z * z / (2 * n)) / weight
    margin = z * np.sqrt((seen * (1 - seen) + z * z / (4 * n)) / n) / weight
    return float(center - margin), float(center + margin)


def threshold(y, scores):
    return float(max(CANDIDATE_THRESHOLDS,
                     key=lambda x: (np.equal(y, scores >= x).mean(), -abs(x - .5))))


def selective(y, scores, cutoff, margin):
    keep = np.abs(scores - cutoff) >= margin
    return {'coverage': float(keep.mean()), 'selected': int(keep.sum()),
            'metrics': summary(y[keep], scores[keep] >= cutoff) if keep.any() else None}


def cached_training(data, path, additional_paths=(), reserved_ids=()):
    cache, _, _ = read_cache(path)
    for additional in additional_paths:
        records, _, _ = read_cache(additional)
        if not records:
            raise ValueError(f'Caché adicional vacía o inexistente: {additional}')
        recent = {movie_id: record for movie_id, record in records.items()
                  if (released := parse_date(record.get('release_date'))) and released.year in (2020, 2021)}
        cache = recent | cache
    listed = set(data.tmdb_id).union(reserved_ids)
    rows = []
    for movie_id, record in cache.items():
        if movie_id in listed:
            continue
        release = parse_date(record.get('release_date'))
        if release is None or not 2008 <= release.year <= 2021:
            continue
        if not parse_date(record.get('collected_at')):
            continue
        row = label_row(record)
        if row['eligible_for_training'] == 1:
            row['year'] = release.year
            rows.append(row)
    if not rows:
        raise ValueError('La caché no contiene películas adicionales elegibles entre 2008 y 2021.')
    extra = pd.DataFrame(rows)
    extra['runtime_minutes'] = pd.to_numeric(extra.runtime_minutes, errors='coerce')
    extra['runtime_minutes'] = extra.runtime_minutes.where(extra.runtime_minutes.gt(0))
    extra['collection_id'] = pd.to_numeric(extra.collection_id, errors='coerce').astype(float)
    return extra


def training_pool(train, extra, year):
    pooled = pd.concat([train, extra.loc[extra.year.lt(year)]], ignore_index=True).sort_values(
        ['release_date', 'tmdb_id']).reset_index(drop=True)
    if 'movie_text' in pooled:
        pooled['movie_text'] = pooled.movie_text.fillna('')
    return pooled


def add_movie_text(development, path):
    cache, _, _ = read_cache(path)
    if not set(development.tmdb_id).issubset(cache):
        raise ValueError('La caché de texto debe cubrir las fichas de desarrollo. Reanuda la recolección antes de ajustar.')
    corpus = []
    for movie_id in development.tmdb_id:
        record = cache[movie_id]
        parts = [record['overview'], record['tagline'], *record['keywords']]
        corpus.append(' '.join(part for part in parts if not OUTCOME_LANGUAGE.search(part)).strip())
    return development.assign(movie_text=corpus)


def paired_accuracy_interval(y, candidate, reference, strata):
    differences = (candidate == y).astype(int) - (reference == y).astype(int)
    rng = np.random.default_rng(42)
    changes = np.zeros(1000)
    for stratum in np.unique(strata):
        subset = differences[strata == stratum]
        sampled = rng.choice(subset, size=(len(changes), len(subset)), replace=True)
        changes += sampled.sum(axis=1)
    return (np.quantile(changes / len(y), [.025, .975])).tolist()


def errors_by_group(train, val, prediction, directory):
    checks = pd.DataFrame({'year':val.year, 'correct':prediction == val.success,
                           'positive':val.success}, index=val.index)
    limit = train.budget_usd.quantile([.33, .67]).to_list()
    checks['presupuesto'] = pd.cut(val.budget_usd, [-np.inf, *limit, np.inf],
                                  labels=['bajo', 'medio', 'alto'])
    checks['zona_2x'] = np.where(val.revenue_worldwide_usd.div(val.budget_usd).between(1.5, 2.5),
                                'entre_1.5_y_2.5', 'fuera')
    checks['genero'] = val.genres.fillna('(faltante)').str.split('|', regex=False)
    rows = []
    for name in ('year', 'presupuesto', 'zona_2x', 'genero'):
        source = checks.explode(name) if name == 'genero' else checks
        for label, subset in source.groupby(name, observed=True):
            rows.append({'group': name, 'value':label, 'n':len(subset),
                         'positives':int(subset.positive.sum()), 'errors':int((~subset.correct).sum()),
                         'accuracy':float(subset.correct.mean())})
    pd.DataFrame(rows).to_csv(directory / 'errores_validacion_2022.csv', index=False)


def execute(data, extra, directory, registry, fingerprints, lightgbm=False, extended_only=False):
    train = data.loc[data.split.eq('train')].reset_index(drop=True)
    val = data.loc[data.split.eq('val')].reset_index(drop=True)
    cv = temporal_folds(train)
    directory.mkdir(parents=True, exist_ok=True)
    has_text = 'movie_text' in data
    runs = RUNS + (TEXT_RUNS if has_text else ()) + (LIGHTGBM_RUNS if lightgbm else ())
    if extended_only:
        runs = tuple(run for run in runs if run.extended or run.name == 'arbol_control')
    predictions = {run.name: [] for run in runs}
    targets, years, references = [], [], []
    for left, right in cv:
        fit, hold = train.iloc[left], train.iloc[right]
        print(f'Pliegue {hold.year.iloc[0]} con {len(hold)} películas', flush=True)
        targets.extend(hold.success)
        years.extend(hold.year)
        references.extend([int(fit.success.mean() >= .5)] * len(hold))
        frames = predictors(fit, hold)
        expanded = training_pool(fit, extra, hold.year.iloc[0])
        extended_frames = predictors(expanded, hold)
        for run in runs:
            fit_rows, run_frames = (expanded, extended_frames) if run.extended else (fit, frames)
            predictions[run.name].extend(predict(run, fit_rows, hold, run_frames))
    y, years = np.array(targets), np.array(years)
    predictions = {name:np.array(scores) for name, scores in predictions.items()}
    if not extended_only:
        predictions['ensamble'] = np.mean([predictions[name] for name in ENSEMBLE], axis=0)
    results = {}
    reference = summary(y, np.array(references))
    for name, scores in predictions.items():
        cutoff = .5 if name == 'arbol_control' else threshold(y, scores)
        guess = scores >= cutoff
        rates = {str(year):float((guess[years == year] == y[years == year]).mean())
                 for year in sorted(set(years))}
        results[name] = {'threshold':cutoff, 'internal':summary(y, guess), 'by_fold_accuracy':rates,
                         'fold_mean':float(np.mean(list(rates.values()))),
                         'fold_std':float(np.std(list(rates.values())))}
    winner = max(results, key=lambda name: (results[name]['internal']['accuracy'], results[name]['internal']['f1_macro']))
    print(f'Candidato congelado antes de 2022: {winner}', flush=True)
    frames = predictors(train, val)
    expanded = training_pool(train, extra, 2022)
    extended_frames = predictors(expanded, val)
    scores_2022 = {run.name: predict(run, expanded, val, extended_frames) if run.extended
                   else predict(run, train, val, frames) for run in runs}
    if not extended_only:
        scores_2022['ensamble'] = np.mean([scores_2022[name] for name in ENSEMBLE], axis=0)
    for name, scores in scores_2022.items():
        results[name]['validation_2022'] = summary(val.success.to_numpy(), scores >= results[name]['threshold'])
    prediction = scores_2022[winner] >= results[winner]['threshold']
    errors_by_group(train, val, prediction, directory)
    curve = fractional_learning_curve(train, cv, lambda fit, hold: predict(RUNS[0], fit, hold) >= .5)
    pd.DataFrame(curve).to_csv(directory / 'curva_aprendizaje_fracciones.csv', index=False)
    t = results[winner]['threshold']
    margins = (.05, .10, .15, .20, .25, .30, .35)
    options = [selective(y, predictions[winner], t, m) for m in margins]
    viable = [(m, o) for m, o in zip(margins, options) if o['selected'] >= 30 and o['metrics']['accuracy'] >= TARGET]
    selective_result = None
    if viable:
        m, internal = max(viable, key=lambda pair: pair[1]['coverage'])
        selective_result = {'margin':m, 'internal':internal,
                            'validation_2022':selective(val.success.to_numpy(), scores_2022[winner], t, m)}
    dates = pd.to_datetime(data.release_date)
    observed = pd.to_datetime(train.revenue_observed_at, errors='coerce', utc=True).dt.tz_convert(None)
    verified = int(observed.lt(dates.max()).sum())
    historical = {
        'available_financial_snapshots_by_last_development_date': verified,
        'training_movies':len(train),
        'explanation':'Los historiales de resultados usan un rezago supuesto de 180 días y recaudaciones recolectadas retrospectivamente. La disponibilidad histórica de las fichas no está verificada.',
    }
    atomic_json(directory / 'diagnostico.json', {
        'target_accuracy':TARGET, 'test_evaluated':False, 'winner_selected_on_internal_folds':winner,
        'target_met_on_2022':results[winner]['validation_2022']['accuracy'] >= TARGET,
        **fingerprints,
        'movies_with_text':int(data.movie_text.ne('').sum()) if has_text else 0,
        'extra_training_movies':len(extra),
        'extra_training_movies_by_year':{str(year):int(n) for year,n in extra.year.value_counts().sort_index().items()},
        'majority_internal':reference,
        'majority_2022':summary(val.success.to_numpy(), np.full(len(val), int(train.success.mean() >= .5))),
        'models':results, 'curve':curve, 'selective_candidate':selective_result,
        'selective_internal_options':[{'margin':m, **item} for m,item in zip(margins, options)],
        'winner_delta_vs_control_internal_bootstrap_95':paired_accuracy_interval(
            y, predictions[winner] >= t, predictions['arbol_control'] >= .5, years),
        'winner_delta_vs_control_2022_bootstrap_95':paired_accuracy_interval(
            val.success.to_numpy(), prediction, scores_2022['arbol_control'] >= .5, val.success.to_numpy()),
        'historical_feature_audit':historical,
    })
    hypotheses = {run.name:run.hypothesis for run in runs}
    hypotheses['ensamble'] = 'Promedio de logística, bosque y gradiente ampliados'
    started = datetime.now(timezone.utc).isoformat(timespec='seconds')
    rows = [{'date':started, **fingerprints,
             'experiment':name, 'hypothesis':hypotheses[name],
             'threshold':item['threshold'],
             'accuracy_internal':item['internal']['accuracy'], 'f1_macro_internal':item['internal']['f1_macro'],
             'accuracy_2022':item['validation_2022']['accuracy'], 'f1_macro_2022':item['validation_2022']['f1_macro'],
             'selected_on_internal_folds':name == winner}
            for name, item in results.items()]
    registry.parent.mkdir(parents=True, exist_ok=True)
    new_rows = pd.DataFrame(rows)
    if registry.is_file():
        new_rows = pd.concat([pd.read_csv(registry), new_rows], ignore_index=True)
    new_rows.to_csv(registry, index=False)
    for row in rows:
        print(f'{row["experiment"]:24} interno {row["accuracy_internal"]:.1%} · 2022 {row["accuracy_2022"]:.1%}', flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--registro', type=Path, default=REGISTRY)
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--cache-adicional', type=Path, action='append', default=[])
    parser.add_argument('--texto', type=Path, help='Caché completa de sinopsis y palabras clave de desarrollo.')
    parser.add_argument('--lightgbm', action='store_true', help='Incluye las comparaciones opcionales de LightGBM.')
    parser.add_argument('--solo-ampliados', action='store_true',
                        help='Repite el árbol de control y las variantes que usan el entrenamiento ampliado.')
    args = parser.parse_args()
    development = load_dataset(args.data, splits=('train', 'val'))
    membership = pd.read_csv(args.data, usecols=['tmdb_id', 'split'])
    reserved_ids = membership.loc[membership.split.eq('test'), 'tmdb_id']
    if args.texto:
        development = add_movie_text(development, args.texto)
    fingerprints = {'dataset_sha256':file_hash(args.data),
                    'training_cache_sha256':file_hash(args.cache),
                    'supplement_sha256':','.join(file_hash(path) for path in args.cache_adicional),
                    'text_cache_sha256':file_hash(args.texto) if args.texto else None}
    with threadpool_limits(limits=2):
        execute(development, cached_training(development, args.cache, args.cache_adicional, reserved_ids),
                args.out, args.registro, fingerprints, args.lightgbm, args.solo_ampliados)


if __name__ == '__main__':
    main()
