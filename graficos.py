"""Gráficos reproducibles para los respaldos y la exposición."""
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay


def save(fig, directory, name):
    fig.tight_layout()
    fig.savefig(directory / (name + '.png'), dpi=155, facecolor='white')
    plt.close(fig)


def create_training_figures(directory, numeric, bins, ranking, curve, data):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(numeric.log_budget, bins=25, color='#225d71')
    axes[0].set(xlabel='log(1 + presupuesto USD)', ylabel='Películas', title='Presupuesto de entrenamiento')
    axes[1].plot(bins.log_budget, bins.empirical_log_odds, 'o-', color='#225d71')
    axes[1].set(xlabel='log(1 + presupuesto USD)', ylabel='Log-odds empírico', title='Diagnóstico logístico marginal')
    save(fig, directory, 'distribucion_presupuesto')
    fig, ax = plt.subplots(figsize=(8, 6))
    corr = numeric.corr(method='spearman')
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap='RdBu_r')
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha='right')
    ax.set_yticks(range(len(corr)), corr.columns)
    fig.colorbar(im, ax=ax, label='Spearman')
    save(fig, directory, 'correlacion')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    names = [row['model'] for row in ranking][::-1]
    f1 = [row['validation']['f1_macro'] for row in ranking][::-1]
    axes[0].barh(names, f1, color='#225d71')
    axes[0].set(xlim=(0, 1), xlabel='F1 macro', title='Validación 2022 · umbrales originales')
    axes[1].plot([r['year_validation'] for r in curve], [r['fit_macro_f1'] for r in curve],
                 'o-', label='Ajuste')
    axes[1].plot([r['year_validation'] for r in curve], [r['val_macro_f1'] for r in curve],
                 'o-', label='Año siguiente')
    axes[1].set(xlabel='Año de validación interna', ylabel='F1 macro', ylim=(0, 1), title='Aprendizaje temporal')
    axes[1].legend()
    save(fig, directory, 'comparacion')
    fig, ax = plt.subplots(figsize=(9, 3.8))
    data.groupby(['year', 'success']).size().unstack(fill_value=0).plot.bar(
        stacked=True, ax=ax, color=['#225d71', '#c87852'])
    ax.set(xlabel='Año de estreno', ylabel='Películas', title='Cobertura de clases por año')
    ax.legend(['Bajo el umbral', 'Alcanza el umbral'])
    save(fig, directory, 'cobertura')


def create_test_figures(directory, y, ranking, matrix):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    ConfusionMatrixDisplay(np.asarray(matrix), display_labels=[0, 1]).plot(
        ax=axes[0], cmap='Blues', colorbar=False)
    axes[0].set(title='Matriz de confusión', xlabel='Clase predicha', ylabel='Clase observada')
    RocCurveDisplay.from_predictions(y, ranking, ax=axes[1], name='Ganador')
    axes[1].plot([0, 1], [0, 1], '--', color='gray')
    save(fig, directory, 'prueba_temporal')


def create_development_figures(directory, folds, curves):
    labels = {'arbol': 'Árbol', 'random_forest': 'Random Forest',
              'gradient_boosting': 'Gradient Boosting', 'adaboost': 'AdaBoost'}
    colors = ('#225d71', '#51763e', '#984b26', '#6e4a8e')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for (model, label), color in zip(labels.items(), colors):
        series = folds.loc[folds['model'].eq(model)]
        axes[0].plot(series['year'], series['f1_validation'], 'o-', color=color, label=label)
        series = curves.loc[curves['model'].eq(model)]
        axes[1].plot(series['training_rows'], series['f1_validation_2022'], 'o-', color=color, label=label)
    axes[0].set(xlabel='Año del pliegue', ylabel='F1 macro', ylim=(0, 1),
                title='Estabilidad de la validación temporal')
    axes[0].set_xticks(sorted(folds['year'].unique()))
    axes[1].set(xlabel='Películas de entrenamiento', ylabel='F1 macro', ylim=(0, 1),
                title='Curva con validación fija en 2022')
    for ax in axes:
        ax.grid(axis='y', alpha=.25)
        ax.legend(loc='lower right', fontsize=8)
    save(fig, directory, 'comparacion_ensambles')

