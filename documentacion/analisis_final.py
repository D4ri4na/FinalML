"""Análisis del modelo final (v3) para el informe técnico: EDA, supuestos, ajuste y costos.

Lee solo evidencias ya guardadas y los datos de desarrollo. No reentrena el modelo final ni
mira la prueba más allá de lo registrado en prueba.json.

    python documentacion/analisis_final.py
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from build_movies_dataset import atomic_json  # noqa: E402
from variables import INPUTS, NUMERIC, load_dataset  # noqa: E402

MODEL = PROJECT / 'resultados/ruta_a_v3'
V1 = PROJECT / 'resultados/ruta_a_v1'
BLOCKS = PROJECT / 'resultados/bloques_historial_ampliado_v3/aporte_bloques.csv'
DATA = PROJECT / 'datos_actualizados/ruta_a/cobertura/tmdb/peliculas_elegibles.csv'
COLORS = {0: '#674f70', 1: '#a8281e'}
LABELS = {
    'log_budget': 'log presupuesto', 'runtime_minutes': 'duración', 'release_year': 'año',
    'season_sin': 'época (seno)', 'season_cos': 'época (coseno)', 'country_count': 'n.º países',
    'director_previous': 'títulos previos dirección', 'cast_previous': 'títulos previos elenco',
    'director_success_rate': 'éxito previo dirección', 'director_known': 'películas previas dirección',
    'cast_success_rate': 'éxito previo elenco', 'cast_known': 'películas previas elenco',
    'company_success_rate': 'éxito previo productora', 'company_known': 'películas previas productora',
    'company_previous': 'títulos previos productora', 'collection_success_rate': 'éxito previo franquicia',
    'collection_known': 'entregas previas franquicia',
}
BLOCK_NAMES = {
    'base': 'Ficha base', 'clasificacion': 'Clasificación por edades', 'competencia': 'Competencia en el estreno',
    'exito_coleccion': 'Éxito previo de la franquicia', 'exito_director': 'Éxito previo de la dirección',
    'exito_elenco': 'Éxito previo del elenco', 'exito_productora': 'Éxito previo de la productora',
    'productora_previa': 'Títulos previos de la productora', 'todos': 'Modelo final (todos menos competencia)',
}
PARAMS = {
    'logistica': ('param_model__C', 'C (regularización inversa)', True),
    'svm_rbf': ('param_model__C', 'C', True),
    'arbol': ('param_model__max_depth', 'profundidad máxima', False),
    'random_forest': ('param_model__max_depth', 'profundidad máxima', False),
    'gradient_boosting': ('param_model__n_estimators', 'n.º de estimadores', False),
    'adaboost': ('param_model__learning_rate', 'tasa de aprendizaje', True),
}
NAMES = {'logistica': 'Regresión logística', 'svm_rbf': 'SVM RBF', 'arbol': 'Árbol',
         'random_forest': 'Random Forest', 'gradient_boosting': 'Gradient Boosting', 'adaboost': 'AdaBoost'}


def save(fig, directory, name):
    fig.tight_layout()
    fig.savefig(directory / f'{name}.png', dpi=155, facecolor='white')
    plt.close(fig)


def training_pool(bundle):
    """El mismo conjunto de ajuste de v3: CSV 2015-2021 más las películas extra de la caché."""
    from experimentos.mejorar_exactitud import CACHE, cached_training, training_pool as pool
    from experimentos.medir_bloques import RECENT_CACHE
    data = load_dataset(DATA)
    train = data[data.split == 'train'].reset_index(drop=True)
    info = bundle.get('extra_training')
    if info:
        extra = cached_training(data, CACHE, [RECENT_CACHE] if info['additional_sha256'] else [],
                                data.loc[data.split.eq('test'), 'tmdb_id'])
        train = pool(train, extra, 2022)
    return data, train


def eda(train, features, out):
    frame = features[NUMERIC].assign(success=train.success.to_numpy())
    # Distribuciones por clase de las variables con más peso.
    keys = ['log_budget', 'runtime_minutes', 'company_success_rate', 'collection_success_rate',
            'cast_success_rate', 'country_count']
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    for ax, key in zip(axes.flat, keys):
        for label in (0, 1):
            values = frame.loc[frame.success.eq(label), key].dropna()
            ax.hist(values, bins=25, alpha=.55, density=True, color=COLORS[label],
                    label='alcanza 2×' if label else 'no alcanza')
        ax.set(title=LABELS[key], ylabel='densidad')
    axes.flat[0].legend()
    fig.suptitle('Distribución de las variables principales por clase (entrenamiento v3)')
    save(fig, out, 'eda_distribuciones_clase')
    # Tasa de éxito por año: muestra el cambio de distribución que motiva la división temporal.
    rate = train.groupby('year').success.agg(['mean', 'size'])
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(rate.index, rate['mean'], color='#225d71')
    for year, row in rate.iterrows():
        ax.text(year, row['mean'] + .01, f'{int(row["size"])}', ha='center', fontsize=7)
    ax.set(xlabel='año de estreno', ylabel='proporción que alcanza 2×',
           title='Tasa de éxito por año (número de películas sobre cada barra)')
    save(fig, out, 'eda_exito_por_anio')
    # Heatmap de correlaciones.
    corr = frame[NUMERIC].rename(columns=LABELS).corr(method='spearman')
    fig, ax = plt.subplots(figsize=(10, 8.5))
    sns.heatmap(corr, cmap='RdBu_r', vmin=-1, vmax=1, annot=True, fmt='.1f', annot_kws={'size': 6},
                cbar_kws={'label': 'Spearman'}, ax=ax)
    ax.set_title('Correlación de Spearman entre variables numéricas')
    save(fig, out, 'eda_correlacion')
    # Pairplot sobre una muestra para mantenerlo legible.
    sample = frame[['log_budget', 'runtime_minutes', 'company_success_rate', 'collection_success_rate',
                    'success']].sample(min(900, len(frame)), random_state=42).rename(columns=LABELS)
    grid = sns.pairplot(sample, hue='success', palette=COLORS, corner=True, plot_kws={'s': 9, 'alpha': .45},
                        diag_kind='kde')
    grid.figure.suptitle('Relaciones entre variables principales (muestra de 900 películas)', y=1.01)
    grid.savefig(out / 'eda_pairplot.png', dpi=130, facecolor='white')
    plt.close(grid.figure)
    described = frame[NUMERIC].describe().T[['mean', 'std', 'min', '50%', 'max']]
    described['faltantes'] = frame[NUMERIC].isna().mean()
    described.rename(index=LABELS).to_csv(out / 'eda_descriptivos.csv')
    return {'rows': len(train), 'years': [int(train.year.min()), int(train.year.max())],
            'success_rate': float(train.success.mean()),
            'success_by_year': {int(k): float(v) for k, v in rate['mean'].items()},
            'top_correlations': [
                {'a': a, 'b': b, 'rho': float(corr.loc[a, b])}
                for a, b in sorted({tuple(sorted((a, b))) for a in corr for b in corr if a != b},
                                   key=lambda pair: -abs(corr.loc[pair[0], pair[1]]))[:6]]}


def assumptions(bundle, train, out):
    pipeline = bundle['pipeline']
    X = train[list(INPUTS)]
    transformed = pipeline[:-1].transform(X)
    names = list(pipeline['prep'].get_feature_names_out())
    numeric = pd.DataFrame(np.asarray(transformed), columns=names)
    columns = [f'num__{key}' for key in NUMERIC if f'num__{key}' in numeric]
    Z = numeric[columns].to_numpy()
    vif = []
    for i, column in enumerate(columns):
        others = np.delete(Z, i, axis=1)
        design = np.c_[np.ones(len(Z)), others]
        beta, *_ = np.linalg.lstsq(design, Z[:, i], rcond=None)
        residual = Z[:, i] - design @ beta
        r2 = 1 - residual.var() / Z[:, i].var() if Z[:, i].var() else 0
        vif.append({'variable': LABELS[column[5:]], 'vif': float(1 / max(1 - r2, 1e-9))})
    vif = pd.DataFrame(vif).sort_values('vif', ascending=False)
    vif.to_csv(out / 'supuestos_vif.csv', index=False)
    # Linealidad del logit: log-odds empírico por decil de cada variable continua.
    features = pipeline['features'].transform(X)
    keys = ['log_budget', 'runtime_minutes', 'company_success_rate', 'cast_success_rate',
            'collection_success_rate', 'release_year']
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    linearity = {}
    for ax, key in zip(axes.flat, keys):
        values = features[key]
        bins = pd.qcut(values.rank(method='first'), 10, labels=False)
        table = pd.DataFrame({'x': values, 'y': train.success.to_numpy(), 'bin': bins}).groupby('bin').agg(
            x=('x', 'mean'), rate=('y', 'mean'), n=('y', 'size'))
        rate = (table.rate * table.n + .5) / (table.n + 1)
        logit = np.log(rate / (1 - rate))
        ax.plot(table.x, logit, 'o-', color='#225d71')
        slope, intercept = np.polyfit(table.x, logit, 1)
        ax.plot(table.x, slope * table.x + intercept, '--', color='#999999')
        r2 = 1 - np.var(logit - (slope * table.x + intercept)) / np.var(logit)
        linearity[LABELS[key]] = float(r2)
        ax.set(title=f'{LABELS[key]} (R² lineal {r2:.2f})', ylabel='log-odds empírico')
    fig.suptitle('Linealidad del logit por decil (la línea discontinua es el ajuste lineal)')
    save(fig, out, 'supuestos_linealidad_logit')
    # Independencia: residuos de Pearson por año.
    probability = pipeline.predict_proba(X)[:, 1]
    residual = (train.success - probability) / np.sqrt(probability * (1 - probability))
    by_year = pd.DataFrame({'year': train.year, 'r': residual}).groupby('year').r.agg(['mean', 'std', 'size'])
    by_year.to_csv(out / 'supuestos_residuos_anio.csv')
    fig, ax = plt.subplots(figsize=(8, 3.3))
    ax.bar(by_year.index, by_year['mean'], color=['#a8281e' if abs(v) > .15 else '#225d71' for v in by_year['mean']])
    ax.axhline(0, color='black', lw=.8)
    ax.set(xlabel='año', ylabel='residuo de Pearson medio', title='Residuos del modelo final por año de estreno')
    save(fig, out, 'supuestos_residuos_anio')
    return {'vif': vif.head(6).to_dict('records'), 'vif_max': float(vif.vif.max()),
            'logit_linearity_r2': linearity,
            'residual_years_over_015': [int(y) for y, v in by_year['mean'].items() if abs(v) > .15]}


def corrections(bundle, train):
    """Mide dos correcciones a los supuestos con los mismos pliegues 2017-2021 del modelo final."""
    from sklearn.base import clone
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import SplineTransformer, StandardScaler
    from entrenar import temporal_folds
    X, y = train[list(INPUTS)], train.success.to_numpy()
    folds = temporal_folds(train, start=2017)

    def variant(name):
        pipeline = clone(bundle['pipeline'])
        transformers = list(pipeline['prep'].transformers)
        if name == 'curvatura_presupuesto':
            transformers.append(('curvatura', make_pipeline(
                SimpleImputer(strategy='median'), SplineTransformer(n_knots=5, degree=3, include_bias=False),
                StandardScaler()), ['log_budget']))
        if name == 'sin_conteos_redundantes':
            transformers = [(n, t, [c for c in cols if c not in ('director_previous', 'company_previous')])
                            if n == 'num' else (n, t, cols) for n, t, cols in transformers]
        pipeline['prep'].set_params(transformers=transformers)
        return pipeline

    rows = []
    for name in ('modelo_final', 'curvatura_presupuesto', 'sin_conteos_redundantes'):
        hits = total = 0
        for left, right in folds:
            model = variant(name).fit(X.iloc[left], y[left])
            hits += int((model.predict(X.iloc[right]) == y[right]).sum())
            total += len(right)
        rows.append({'variant': name, 'accuracy_2017_2021': hits / total, 'n': total})
    return rows


def tuning(out):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    summary = {}
    for ax, (name, (param, label, log)) in zip(axes.flat, PARAMS.items()):
        cv = pd.read_csv(MODEL / f'cv_{name}.csv')
        cv[param] = pd.to_numeric(cv[param], errors='coerce')
        best = cv.loc[cv.rank_test_score.idxmin()]
        others = [c for c in cv if c.startswith('param_') and c != param]
        part = cv
        for other in others:
            part = part[part[other].astype(str) == str(best[other])]
        part = part.dropna(subset=[param]).sort_values(param)
        ax.errorbar(part[param], part.mean_test_score, yerr=part.std_test_score, fmt='o-',
                    color='#225d71', capsize=3, label='validación')
        ax.plot(part[param], part.mean_train_score, 's--', color='#a8281e', label='ajuste')
        if log:
            ax.set_xscale('log')
        ax.set(title=NAMES[name], xlabel=label, ylabel='F1 macro')
        summary[name] = {'param': label, 'values': part[param].tolist(),
                         'validation': part.mean_test_score.round(3).tolist(),
                         'fit': part.mean_train_score.round(3).tolist()}
    axes.flat[0].legend()
    fig.suptitle('Curvas de validación: F1 macro en pliegues temporales 2017-2021 (otros parámetros en su mejor valor)')
    save(fig, out, 'ajuste_curvas_validacion')
    # F1 por pliegue de la mejor configuración de cada modelo: estabilidad entre años.
    folds = {}
    for name in NAMES:
        cv = pd.read_csv(MODEL / f'cv_{name}.csv')
        best = cv.loc[cv.rank_test_score.idxmin()]
        folds[NAMES[name]] = [float(best[f'split{i}_test_score']) for i in range(5)]
    years = pd.read_csv(MODEL / 'curva_aprendizaje.csv').year_validation.tolist()
    fold_table = pd.DataFrame(folds, index=years)
    fold_table.to_csv(out / 'comparacion_pliegues.csv', index_label='year')
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for column in fold_table:
        style = '-' if column in ('Random Forest', 'Gradient Boosting', 'AdaBoost') else ':'
        ax.plot(fold_table.index, fold_table[column], 'o' + style, label=column)
    ax.set(xlabel='año validado', ylabel='F1 macro', title='F1 macro por pliegue temporal (mejor configuración)')
    ax.legend(fontsize=7, ncol=3)
    save(fig, out, 'comparacion_pliegues')
    summary['folds'] = fold_table.round(3).to_dict('list')
    summary['fold_years'] = years
    curve = pd.read_csv(MODEL / 'curva_aprendizaje.csv')
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(curve.n_train, curve.fit_macro_f1, 's--', color='#a8281e', label='ajuste')
    ax.plot(curve.n_train, curve.val_macro_f1, 'o-', color='#225d71', label='validación (año siguiente)')
    for _, row in curve.iterrows():
        ax.annotate(int(row.year_validation), (row.n_train, row.val_macro_f1), textcoords='offset points',
                    xytext=(0, -12), ha='center', fontsize=7)
    ax.set(xlabel='películas de ajuste', ylabel='F1 macro', title='Curva de aprendizaje del modelo final')
    ax.legend()
    save(fig, out, 'ajuste_curva_aprendizaje')
    return summary


def blocks(out):
    table = pd.read_csv(BLOCKS)
    table['bloque'] = table.block.map(BLOCK_NAMES)
    logistic = table[table.model.eq('logistica')].pivot(index='bloque', columns='data', values='accuracy')
    order = [BLOCK_NAMES[key] for key in BLOCK_NAMES if BLOCK_NAMES[key] in logistic.index]
    logistic = logistic.loc[order]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    y = np.arange(len(logistic))
    ax.barh(y - .2, logistic['original'], height=.4, color='#b9b0bd', label='solo CSV (1.696 películas)')
    ax.barh(y + .2, logistic['ampliado'], height=.4, color='#225d71', label='+ películas extra (≈4.000)')
    ax.axvline(logistic.loc['Ficha base', 'original'], color='black', lw=.8, ls=':')
    ax.set_yticks(y, logistic.index)
    ax.set_xlim(.58, .69)
    ax.set(xlabel='exactitud 2017-2022 (981 películas, umbral 0,5)',
           title='Aporte de cada bloque de variables (regresión logística)')
    ax.legend(loc='lower right', fontsize=8)
    save(fig, out, 'bloques_aporte')
    table.to_csv(out / 'bloques_aporte.csv', index=False)
    return logistic.round(3).to_dict('index')


def selective(out, test):
    curve = pd.read_csv(MODEL / 'selectiva_curva.csv')
    rule = json.loads((MODEL / 'selectiva.json').read_text(encoding='utf-8'))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(curve.coverage, curve.accuracy, '-', color='#225d71', label='2017-2021 fuera de muestra')
    chosen = rule['selection_2017_2021']
    ax.plot(chosen['coverage'], chosen['accuracy'], 'o', color='#225d71', ms=8)
    if test.get('selective'):
        ax.plot(test['selective']['coverage'], test['selective']['accuracy'], '*', color='#a8281e', ms=13,
                label='prueba 2023-2024')
    ax.axhline(.70, color='#999999', ls='--', lw=.8)
    ax.invert_xaxis()
    ax.set(xlabel='cobertura (proporción de películas que responde)', ylabel='exactitud en las respondidas',
           title='Predicción selectiva: exactitud frente a cobertura')
    ax.legend()
    save(fig, out, 'selectiva_cobertura')
    return rule


def costs(test):
    """Costo relativo de errores en prueba frente a dos reglas sin modelo."""
    (tn, fp), (fn, tp) = test['metrics']['confusion']
    n, positives = tn + fp + fn + tp, fn + tp
    rows = []
    for ratio in (1, 2):
        # Costo de un falso positivo = 1 (revisar o invertir en una película que no llega a la meta);
        # costo de un falso negativo = ratio (dejar pasar una que sí llegaba).
        rows.append({'costo_fn_vs_fp': ratio,
                     'modelo': fp + ratio * fn,
                     'aprobar_todas': n - positives,
                     'rechazar_todas': ratio * positives})
    return {'n': n, 'positives': positives, 'false_positive': fp, 'false_negative': fn,
            'true_positive': tp, 'true_negative': tn, 'scenarios': rows}


def coefficients(bundle, out):
    pipeline = bundle['pipeline']
    names = pipeline['prep'].get_feature_names_out()
    table = pd.DataFrame({'feature': names, 'coefficient': pipeline['model'].coef_[0]})
    table['odds_ratio'] = np.exp(table.coefficient)
    table = table.reindex(table.coefficient.abs().sort_values(ascending=False).index)
    table.to_csv(out / 'coeficientes_final.csv', index=False)
    return table.head(10).round(3).to_dict('records')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=MODEL / 'informe')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style='whitegrid', font_scale=.85)
    bundle = joblib.load(MODEL / 'modelo.joblib')
    data, train = training_pool(bundle)
    features = bundle['pipeline']['features'].transform(train[list(INPUTS)])
    test = json.loads((MODEL / 'prueba.json').read_text(encoding='utf-8'))
    v1_test = json.loads((V1 / 'prueba.json').read_text(encoding='utf-8'))
    summary = {
        'eda': eda(train, features, args.out),
        'assumptions': assumptions(bundle, train, args.out),
        'corrections': corrections(bundle, train),
        'tuning': tuning(args.out),
        'blocks_logistic_accuracy': blocks(args.out),
        'selective': selective(args.out, test),
        'costs': costs(test),
        'costs_v1': costs(v1_test),
        'coefficients_top10': coefficients(bundle, args.out),
    }
    atomic_json(args.out / 'resumen_analisis.json', summary)
    print(f'Análisis guardado en {args.out}')


if __name__ == '__main__':
    main()
