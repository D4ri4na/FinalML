"""Diagnósticos de desarrollo con entrenamiento hasta 2021 y validación en 2022."""
from argparse import ArgumentParser
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline as sequential_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from build_movies_dataset import atomic_json
from entrenar import (F1, confidence, configuration, make_pipeline, measures, scores,
                      temporal_folds)
from variables import INPUTS, load_dataset, tokens


DATA = Path('datos_actualizados/ruta_a/cobertura/tmdb/peliculas_elegibles.csv')
OUTPUT = Path('resultados/evaluacion_tecnica_v1')


def candidates():
    models = configuration()
    logistic, logistic_grid = models['logistica']
    linear = make_pipeline(logistic)
    budget = clone(linear)
    numeric = clone(linear['prep'].transformers[0][1])
    budget['prep'].set_params(transformers=[('presupuesto', numeric, ['log_budget'])])
    spline = clone(linear)
    extra = sequential_pipeline(SimpleImputer(strategy='median'),
                                SplineTransformer(n_knots=4, degree=2, include_bias=False),
                                StandardScaler())
    spline['prep'].set_params(transformers=[
        *spline['prep'].transformers,
        ('curvatura', extra, ['log_budget', 'runtime_minutes']),
    ])
    forest, _ = models['random_forest']
    gradient, _ = models['gradient_boosting']
    return {
        'solo_presupuesto': (budget, {'model__C': [.1, 1, 10]}),
        'logistica': (linear, logistic_grid),
        'logistica_curvatura': (spline, logistic_grid),
        'arbol': (make_pipeline(models['arbol'][0]), models['arbol'][1]),
        'random_forest': (make_pipeline(forest), {'model__n_estimators': [60, 120],
                                                 'model__max_depth': [5, 10],
                                                 'model__min_samples_leaf': [3, 10]}),
        'gradient_boosting': (make_pipeline(gradient), {'model__n_estimators': [60, 120],
                                                       'model__max_depth': [1, 2],
                                                       'model__learning_rate': [.05, .1]}),
        'adaboost': (make_pipeline(models['adaboost'][0]), models['adaboost'][1]),
        'svm_rbf': (make_pipeline(models['svm_rbf'][0]), models['svm_rbf'][1]),
    }


def data_profile(train, val, directory):
    observed = pd.concat([train, val], ignore_index=True)
    groups = observed.groupby('year', observed=True)
    coverage = groups.agg(n=('success', 'size'), class_1_rate=('success', 'mean'),
                          median_budget_usd=('budget_usd', 'median'),
                          median_runtime_minutes=('runtime_minutes', 'median'),
                          budget_p90_usd=('budget_usd', lambda values: values.quantile(.9)))
    gaps = groups[list(INPUTS)].agg(lambda values: values.isna().mean()).add_suffix('_missing_rate')
    coverage.join(gaps).to_csv(directory / 'perfil_por_anio.csv')
    dependence = {}
    for key in ('director_ids', 'cast_ids'):
        historical = {person for value in train[key] for person in tokens(value)}
        observed_val = [tokens(value) for value in val[key] if tokens(value)]
        dependence[key] = {'known_val_rows': len(observed_val),
                           'rows_with_people_from_training': sum(
                               any(person in historical for person in people) for people in observed_val)}
    return dependence


def learning_curves(models, X, y, years, Xv, yv):
    rows = []
    for name in ('arbol', 'random_forest', 'gradient_boosting', 'adaboost'):
        for through in (2017, 2019, 2021):
            mask = years.le(through)
            model = clone(models[name]).fit(X.loc[mask], y.loc[mask])
            rows.append({'model': name, 'train_through': through, 'training_rows': int(mask.sum()),
                         'f1_train': f1_score(y[mask], model.predict(X[mask]), average='macro'),
                         'f1_validation_2022': f1_score(yv, model.predict(Xv), average='macro')})
    return rows


def fractional_learning_curve(data, folds, fit_predict):
    """Mide el efecto de usar fracciones del pasado sobre los mismos años de evaluación."""
    rows = []
    for fraction in (.25, .50, .75, 1.0):
        targets, predictions = [], []
        for idx, (left, right) in enumerate(folds):
            train, holdout = data.iloc[left], data.iloc[right]
            # Conserva ambos resultados comerciales y mezcla años sin incorporar el pliegue futuro.
            if fraction < 1:
                train = pd.concat([class_rows.sample(frac=fraction, random_state=42 + idx)
                                   for _, class_rows in train.groupby('success')]).sort_index()
            targets.extend(holdout.success)
            predictions.extend(fit_predict(train, holdout))
        rows.append({'train_fraction': fraction, 'validation_rows': len(targets),
                     'f1_macro': f1_score(targets, predictions, average='macro', zero_division=0)})
    return rows


def evaluate(path, directory):
    if (directory / 'modelo.joblib').exists() or (directory / 'prueba.json').exists():
        raise ValueError('Selecciona un directorio separado para los diagnósticos de desarrollo.')
    development = load_dataset(path)
    train = development.loc[development.split.eq('train')].reset_index(drop=True)
    val = development.loc[development.split.eq('val')].reset_index(drop=True)
    del development
    X, y = train[list(INPUTS)], train.success
    Xv, yv = val[list(INPUTS)], val.success
    cv = temporal_folds(train)
    directory.mkdir(parents=True, exist_ok=True)
    overlap = data_profile(train, val, directory)
    results, predictions, models, fold_rows = {}, {}, {}, []
    for name, (model, grid) in candidates().items():
        print(f'Evaluando {name}', flush=True)
        start = perf_counter()
        search = GridSearchCV(model, grid, cv=cv, scoring=F1, return_train_score=True,
                              error_score='raise').fit(X, y)
        models[name] = fitted = search.best_estimator_
        grid_results = pd.DataFrame(search.cv_results_)
        grid_results.to_csv(directory / f'cv_{name}.csv', index=False)
        best = grid_results.iloc[search.best_index_]
        for i, (_, right) in enumerate(cv):
            fold_rows.append({'model': name, 'year': int(train.year.iloc[right[0]]),
                              'f1_train': best[f'split{i}_train_score'],
                              'f1_validation': best[f'split{i}_test_score']})
        rank, kind = scores(fitted, Xv)
        predictions[name] = predicted = fitted.predict(Xv)
        results[name] = {
            'cv_f1_macro': search.best_score_, 'cv_std': float(best['std_test_score']),
            'cv_train_f1_macro': float(best['mean_train_score']),
            'validation_2022': measures(yv, rank, predicted, kind),
            'fit_seconds': perf_counter() - start,
            'parameters': {key: str(value) for key, value in search.best_params_.items()},
        }

    comparisons = [
        ('logistica', 'solo_presupuesto'), ('arbol', 'solo_presupuesto'),
        ('logistica_curvatura', 'logistica'), ('svm_rbf', 'logistica'),
        ('random_forest', 'arbol'), ('random_forest', 'gradient_boosting'),
        ('random_forest', 'adaboost'), ('gradient_boosting', 'adaboost'),
    ]
    paired = []
    for first, second in comparisons:
        interval = confidence(yv, predictions[first], predictions[second])['delta_vs_majority']
        difference = (results[first]['validation_2022']['f1_macro']
                      - results[second]['validation_2022']['f1_macro'])
        paired.append({'model': first, 'reference': second, 'delta_f1_macro': difference,
                       'paired_stratified_bootstrap_95': interval})
    logistic = models['logistica']
    coefficient = logistic['model'].coef_[0]
    pd.DataFrame({'feature': logistic['prep'].get_feature_names_out(), 'coefficient': coefficient,
                  'odds_ratio_per_transformed_unit': np.exp(coefficient)}).sort_values(
        'coefficient').to_csv(directory / 'coeficientes_logistica.csv', index=False)
    folds = pd.DataFrame(fold_rows)
    curves = pd.DataFrame(learning_curves(models, X, y, train.year, Xv, yv))
    folds.to_csv(directory / 'metricas_por_pliegue.csv', index=False)
    curves.to_csv(directory / 'curvas_validacion_fija_2022.csv', index=False)
    with path.open('rb') as stream:
        dataset_hash = file_digest(stream, 'sha256').hexdigest()
    atomic_json(directory / 'evaluacion.json', {
        'dataset_sha256': dataset_hash, 'training_rows': len(train), 'validation_rows': len(val),
        'test_scored': False, 'models': results, 'paired_comparisons_on_2022': paired,
        'people_overlap_on_2022': overlap,
        'interpretation_limits': [
            'Las comparaciones son diagnósticos de desarrollo condicionados a las clases observadas en 2022.',
            'El bootstrap pareado no modela dependencia entre películas ni corrige comparaciones múltiples.',
            'Las curvas fijan 2022 y reutilizan hiperparámetros elegidos con toda la ventana interna.',
            'Al ampliar la historia cambian el tamaño y los años de entrenamiento.',
            'La comparación con splines evalúa utilidad predictiva conjunta de curvatura en presupuesto y duración.',
            'El solapamiento de personas describe dependencia potencial y no mide correlación residual.',
        ],
    })
    from graficos import create_development_figures
    create_development_figures(directory, folds, curves)
    print(f'Diagnósticos guardados en {directory}.', flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        evaluate(args.data, args.out)


if __name__ == '__main__':
    main()
