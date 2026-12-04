"""Compara los modelos de Ruta A con particiones temporales y congela el ganador."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from build_movies_dataset import atomic_json
from variables import BINARY, CATEGORICAL, INPUTS, NUMERIC, MovieFeatures, load_calendar, load_dataset

SEED = 42
F1 = 'f1_macro'
ROOT = Path('datos_actualizados/ruta_a/historico/peliculas_elegibles.csv')
OUT = Path('resultados/ruta_a_exploratoria')


def configuration():
    return {
        'mayoria': (DummyClassifier(strategy='prior'), {}),
        'logistica': (LogisticRegression(max_iter=1000, random_state=SEED),
                      {'model__C': [0.1, 1, 10],
                       'prep__num__scale': [StandardScaler(), RobustScaler()]}),
        'svm_rbf': (SVC(random_state=SEED), {'model__C': [0.25, 1, 4],
                                             'model__gamma': ['scale', 0.03]}),
        'arbol': (DecisionTreeClassifier(random_state=SEED),
                  {'model__max_depth': [3, 6, 10], 'model__min_samples_leaf': [5, 15]}),
        'random_forest': (RandomForestClassifier(n_estimators=120, random_state=SEED, n_jobs=1),
                          {'model__max_depth': [5, 10, None], 'model__min_samples_leaf': [3, 10]}),
        'gradient_boosting': (GradientBoostingClassifier(random_state=SEED),
                              {'model__n_estimators': [60, 120], 'model__max_depth': [1, 2]}),
        'adaboost': (AdaBoostClassifier(random_state=SEED),
                     {'model__n_estimators': [50, 100], 'model__learning_rate': [0.25, 1]}),
    }


def make_pipeline(model):
    numeric = Pipeline([('fill', SimpleImputer(strategy='median', add_indicator=True,
                                               keep_empty_features=True)),
                        ('scale', StandardScaler())])
    prep = ColumnTransformer([('num', numeric, NUMERIC),
                              ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False),
                               CATEGORICAL),
                              ('genre', 'passthrough', BINARY)])
    return Pipeline([('features', MovieFeatures(calendar=load_calendar())), ('prep', prep), ('model', model)])


def scores(pipeline, X):
    if hasattr(pipeline, 'predict_proba'):
        return pipeline.predict_proba(X)[:, 1], 'probability'
    return pipeline.decision_function(X), 'margin'


def temporal_folds(train, start=None):
    folds = []
    for year in sorted(train.year.unique())[2:]:
        if start is not None and year < start:
            continue
        left, right = np.flatnonzero(train.year < year), np.flatnonzero(train.year == year)
        if train.success.iloc[left].nunique() == train.success.iloc[right].nunique() == 2:
            folds.append((left, right))
    if len(folds) < 2:
        raise ValueError('Se requieren al menos dos pliegues temporales con ambas clases.')
    return folds


def measures(y, ranking, predicted, score_type):
    precision, recall, f1, support = precision_recall_fscore_support(
        y, predicted, labels=[0, 1], zero_division=0)
    return {'n': len(y), 'accuracy': float(np.mean(np.asarray(y) == np.asarray(predicted))),
            'f1_macro': f1_score(y, predicted, labels=[0, 1],
            average='macro', zero_division=0), 'balanced_accuracy': balanced_accuracy_score(y, predicted),
            'auc_roc': roc_auc_score(y, ranking) if len(np.unique(y)) == 2 else None,
            'brier': brier_score_loss(y, ranking) if score_type == 'probability' else None,
            'confusion': confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
            'by_class': {str(i): {'precision': precision[i], 'recall': recall[i],
                         'f1': f1[i], 'support': int(support[i])} for i in (0, 1)}}


def confidence(y, predicted, baseline):
    """Bootstrap estratificado y pareado, condicionado al soporte observado."""
    y = np.asarray(y)
    rng = np.random.default_rng(SEED)
    strata = [np.flatnonzero(y == label) for label in (0, 1)]
    intervals = []
    for _ in range(1000):
        indices = np.concatenate([rng.choice(group, len(group), replace=True) for group in strata])
        model_f1 = f1_score(y[indices], predicted[indices], average='macro', zero_division=0)
        base_f1 = f1_score(y[indices], baseline[indices], average='macro', zero_division=0)
        intervals.append((model_f1, model_f1 - base_f1))
    bounds = np.quantile(intervals, [0.025, 0.975], axis=0).T
    return {'model_f1_macro': bounds[0].tolist(), 'delta_vs_majority': bounds[1].tolist()}


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def training_diagnostics(train, logistic, directory):
    X, y = train[list(INPUTS)], train.success
    features = logistic['features'].transform(X)
    cut = pd.qcut(features.log_budget, 8, duplicates='drop')
    bins = pd.DataFrame({'log_budget': features.log_budget, 'outcome': y, 'bin': cut})
    bins = bins.groupby('bin', observed=True).agg(n=('outcome', 'size'),
        log_budget=('log_budget', 'mean'), rate=('outcome', 'mean')).reset_index(drop=True)
    # Corrección de Jeffreys para tasas 0 y 1 en intervalos pequeños.
    rate = (bins.rate * bins.n + .5) / (bins.n + 1)
    bins['empirical_log_odds'] = np.log(rate / (1 - rate))
    bins.to_csv(directory / 'linealidad_logit.csv', index=False)
    names = logistic['prep'].get_feature_names_out()
    pd.DataFrame({'feature': names, 'coefficient': logistic['model'].coef_[0]}).sort_values(
        'coefficient').to_csv(directory / 'coeficientes_logistica.csv', index=False)
    numeric = features[NUMERIC].replace([np.inf, -np.inf], np.nan)
    numeric.describe().to_csv(directory / 'distribuciones.csv')
    numeric.corr(method='spearman').to_csv(directory / 'correlacion_spearman.csv')
    train[list(INPUTS)].replace('', np.nan).isna().mean().rename(
        'missing_rate').to_csv(directory / 'faltantes.csv')
    probabilities = logistic.predict_proba(X)[:, 1]
    residuals = (y - probabilities) / np.sqrt(np.maximum(probabilities * (1-probabilities), 1e-8))
    pd.DataFrame({'year': train.year, 'pearson_residual': residuals}).groupby(
        'year').agg(['count', 'mean', 'std']).to_csv(directory / 'residuos_por_anio.csv')
    return numeric, bins


def demo_records(validation):
    fields = list(INPUTS)
    if 'title' in validation:
        fields.insert(0, 'title')
    rows = validation[fields].astype(object)
    return rows.where(rows.notna(), None).to_dict(orient='records')


def train_models(data, directory, data_path, extra=None, extra_info=None):
    train = data[data.split == 'train'].reset_index(drop=True)
    val = data[data.split == 'val'].reset_index(drop=True)
    if extra is not None:
        # Películas extra de la caché, siempre anteriores al año de validación.
        from experimentos.mejorar_exactitud import training_pool
        train = training_pool(train, extra, int(val.year.min()))
    X, y = train[list(INPUTS)], train.success
    Xv, yv = val[list(INPUTS)], val.success
    if any(group.success.nunique() != 2 for group in (train, val)):
        raise ValueError('Entrenamiento y validación deben contener ambas clases.')
    # Con datos ampliados se evalúan los mismos años que sin ellos, para que la CV sea comparable.
    cv = temporal_folds(train, start=int(data.year.min()) + 2 if extra is not None else None)
    models, comparison = {}, []
    for name, (model, params) in configuration().items():
        print(f'Ajustando {name}', flush=True)
        started = perf_counter()
        search = GridSearchCV(make_pipeline(model), params, cv=cv, scoring=F1,
                              return_train_score=True, error_score='raise')
        search.fit(X, y)
        model = models[name] = search.best_estimator_
        results = pd.DataFrame(search.cv_results_)
        results.to_csv(directory / f'cv_{name}.csv', index=False)
        ranking, kind = scores(model, Xv)
        threshold = .5 if kind == 'probability' else 0.
        prediction = model.predict(Xv)
        comparison.append({'model': name, 'cv_macro_f1': search.best_score_,
                           'cv_std': float(results.loc[search.best_index_, 'std_test_score']),
                           'cv_train_f1': float(results.loc[search.best_index_, 'mean_train_score']),
                           'seconds': perf_counter() - started, 'score_type': kind,
                           'params': {k: str(v) for k, v in search.best_params_.items()},
                           'threshold': threshold, 'validation': measures(yv, ranking, prediction, kind)})
    # Comparamos candidatos con regla fija. El umbral del ganador se congela usando 2022.
    ranked = sorted(comparison, key=lambda row: (-row['validation']['f1_macro'], -row['cv_macro_f1']))
    winner = ranked[0]
    model = models[winner['model']]
    ranking, kind = scores(model, Xv)
    base_threshold = winner['threshold']
    if winner['model'] != 'mayoria':
        thresholds = sorted(set([base_threshold, *np.quantile(ranking, [.2, .35, .5, .65, .8])]))
        winner['threshold'] = float(max(thresholds, key=lambda value: (f1_score(
            yv, ranking >= value, average='macro', zero_division=0), -abs(value - base_threshold))))
    pred = model.predict(Xv) if winner['model'] == 'mayoria' else (ranking >= winner['threshold']).astype(int)
    selection_metrics = measures(yv, ranking, pred, kind)
    selection_ci = confidence(yv, pred, models['mayoria'].predict(Xv))
    importance = permutation_importance(model, Xv, yv, scoring=F1, n_repeats=12, random_state=SEED)
    pd.DataFrame({'feature': INPUTS, 'mean': importance.importances_mean,
                  'std': importance.importances_std}).sort_values('mean', ascending=False).to_csv(
                      directory / 'importancia_permutacion.csv', index=False)
    forest = models['random_forest']
    pd.DataFrame({'feature': forest['prep'].get_feature_names_out(),
                  'impurity_importance': forest['model'].feature_importances_}).sort_values(
                      'impurity_importance', ascending=False).to_csv(directory / 'importancia_bagging.csv', index=False)
    curve = []
    for left, right in cv:
        estimator = clone(model).fit(X.iloc[left], y.iloc[left])
        guess = estimator.predict(X.iloc[right])
        curve.append({'n_train': len(left), 'year_validation': int(train.year.iloc[right[0]]),
                      'n_validation': len(right),
                      'fit_macro_f1': f1_score(y.iloc[left], estimator.predict(X.iloc[left]), average='macro'),
                      'val_macro_f1': f1_score(y.iloc[right], guess, average='macro'),
                      'val_correct': int((guess == y.iloc[right].to_numpy()).sum())})
    pd.DataFrame(curve).to_csv(directory / 'curva_aprendizaje.csv', index=False)
    # Exactitud rodante del ganador con su regla por defecto: la cifra menos optimista.
    rolling_accuracy = sum(row['val_correct'] for row in curve) / sum(row['n_validation'] for row in curve)
    numeric, bins = training_diagnostics(train, models['logistica'], directory)
    atomic_json(directory / 'ejemplos_demo.json', demo_records(val))
    bounds = {name: [float(X[name].quantile(.01)), float(X[name].quantile(.99))]
              for name in ('budget_usd', 'runtime_minutes') if X[name].notna().any()}
    data_hash = file_hash(data_path)
    bundle = {'pipeline': model, 'name': winner['model'], 'threshold': winner['threshold'],
              'version': data_hash[:12], 'dataset_sha256': data_hash, 'bounds': bounds,
              'baseline': models['mayoria'], 'score_type': kind,
              'validation': selection_metrics, 'sklearn': sklearn.__version__,
              'extra_training': extra_info}
    tmp = directory / 'modelo.joblib.tmp'
    joblib.dump(bundle, tmp)
    tmp.replace(directory / 'modelo.joblib')
    atomic_json(directory / 'validacion.json', {'ranking': ranked, 'winner': bundle['name'],
                'chosen_threshold': bundle['threshold'], 'winner_validation': selection_metrics,
                'validation_ci': selection_ci, 'dataset_sha256': data_hash,
                'validation_accuracy': float(np.mean(pred == yv.to_numpy())),
                'rolling_cv_accuracy': rolling_accuracy,
                'rolling_cv_years': [row['year_validation'] for row in curve],
                'extra_training': extra_info,
                'training_rows': len(train), 'validation_rows': len(val),
                'test_rows': int(data.split.eq('test').sum()),
                'coverage': data.groupby(['year', 'success']).size().rename('count').reset_index().to_dict('records'),
                'versions': {'scikit_learn': sklearn.__version__, 'pandas': pd.__version__,
                             'numpy': np.__version__}})
    from graficos import create_training_figures
    create_training_figures(directory, numeric, bins, ranked, curve, data)
    print(f'Modelo congelado: {bundle["name"]}; validación F1 macro {selection_metrics["f1_macro"]:.3f}; '
          f'exactitud 2022 {np.mean(pred == yv.to_numpy()):.1%}; exactitud rodante {rolling_accuracy:.1%}')


def evaluate(data, directory, data_path, exploratory):
    path = directory / 'prueba.json'
    if path.exists():
        previous = json.loads(path.read_text(encoding='utf-8'))
        if previous['dataset_sha256'] != file_hash(data_path):
            raise ValueError('El directorio pertenece a otra prueba. Usar un directorio versionado.')
        print(f'Prueba ya registrada en {path}.')
        return
    bundle = joblib.load(directory / 'modelo.joblib')
    if bundle['dataset_sha256'] != file_hash(data_path):
        raise ValueError('El CSV de prueba debe corresponder al modelo congelado.')
    test = data[data.split == 'test'].reset_index(drop=True)
    validation = data[data.split == 'val']
    if (test.success.nunique() != 2 or (not exploratory and min(
            test.success.value_counts().min(), validation.success.value_counts().min()) < 30)):
        raise ValueError('La prueba definitiva exige al menos 30 casos por clase en 2022 y en prueba. '
                         'Para una lectura preliminar usar --exploratory.')
    X, y = test[list(INPUTS)], test.success
    started = perf_counter()
    ranking, kind = scores(bundle['pipeline'], X)
    predicted = (bundle['pipeline'].predict(X) if bundle['name'] == 'mayoria'
                 else (ranking >= bundle['threshold']).astype(int))
    elapsed = (perf_counter() - started) * 1000
    base_rank, base_kind = scores(bundle['baseline'], X)
    baseline = bundle['baseline'].predict(X)
    result = {'exploratory': exploratory, 'dataset_sha256': bundle['dataset_sha256'],
              'model': bundle['name'], 'metrics': measures(y, ranking, predicted, kind),
              'baseline_metrics': measures(y, base_rank, baseline, base_kind),
              'ci': confidence(y, predicted, baseline), 'batch_prediction_ms': elapsed,
              'by_year': {str(year): {'n': len(part), 'correct': int((predicted[part.index] == part.success).sum())}
                          for year, part in test.groupby('year')}}
    if bundle.get('selective') and bundle['name'] != 'mayoria':
        # Regla selectiva congelada antes de la prueba: solo se mide aquí.
        keep = np.abs(ranking - bundle['threshold']) >= bundle['selective']['margin']
        answered = int(keep.sum())
        result['selective'] = {'margin': bundle['selective']['margin'], 'answered': answered,
                               'coverage': float(keep.mean()),
                               'correct': int((predicted[keep] == y.to_numpy()[keep]).sum()),
                               'accuracy': float((predicted[keep] == y.to_numpy()[keep]).mean()) if answered else None}
    cases = test[['tmdb_id', 'title', 'release_date', 'budget_usd', 'success']].copy()
    cases['prediction'], cases['score'], cases['correct'] = predicted, ranking, predicted == y
    if 'selective' in result:
        cases['answered'] = np.abs(ranking - bundle['threshold']) >= bundle['selective']['margin']
    cases.to_csv(directory / 'predicciones_prueba.csv', index=False)
    from graficos import create_test_figures
    create_test_figures(directory, y, ranking, result['metrics']['confusion'])
    atomic_json(path, result)
    print(f'Prueba {"exploratoria" if exploratory else "final"}: F1 macro {result["metrics"]["f1_macro"]:.3f}')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--evaluate-test', action='store_true')
    parser.add_argument('--exploratory', action='store_true')
    parser.add_argument('--ampliar', action='store_true',
                        help='Suma al entrenamiento las películas extra de la caché TMDb (2008-2021).')
    parser.add_argument('--cache', type=Path, help='Caché principal. Por defecto la de mejorar_exactitud.')
    parser.add_argument('--cache-adicional', type=Path, action='append', default=None)
    args = parser.parse_args()
    from threadpoolctl import threadpool_limits
    data = load_dataset(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=2):
        if args.evaluate_test:
            evaluate(data, args.out, args.data, args.exploratory)
        elif (args.out / 'prueba.json').exists():
            raise ValueError('La prueba de este directorio ya está registrada. Usar otra versión.')
        else:
            extra = extra_info = None
            if args.ampliar:
                from experimentos.mejorar_exactitud import CACHE, cached_training
                from experimentos.medir_bloques import RECENT_CACHE
                cache = args.cache or CACHE
                additional = args.cache_adicional if args.cache_adicional is not None else (
                    [RECENT_CACHE] if RECENT_CACHE.is_file() else [])
                reserved = data.loc[data.split.eq('test'), 'tmdb_id']
                extra = cached_training(data, cache, additional, reserved)
                extra_info = {'movies': len(extra), 'cache_sha256': file_hash(cache),
                              'additional_sha256': [file_hash(path) for path in additional]}
                print(f'Películas extra de la caché: {len(extra)}', flush=True)
            train_models(data, args.out, args.data, extra, extra_info)


if __name__ == '__main__':
    main()

