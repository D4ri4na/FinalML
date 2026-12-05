"""Genera la documentación final de FinalML a partir de evidencias guardadas."""
import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

PROJECT = Path(__file__).resolve().parents[1]
FINAL = PROJECT / 'resultados/ruta_a_v3'
ANALYSIS = FINAL / 'informe'
V1 = PROJECT / 'resultados/ruta_a_v1'
DATA = PROJECT / 'datos_actualizados/ruta_a/cobertura/tmdb'
OUT = PROJECT / 'output/pdf'
WIDTH = 468
NAVY = colors.HexColor('#1F4E79')
BLUE = colors.HexColor('#2869A4')
GRAY = colors.HexColor('#595959')
LINE = colors.HexColor('#AFBED0')

styles = {
    'institution': ParagraphStyle('institution', fontName='Helvetica-Bold', fontSize=13, leading=16, alignment=TA_CENTER, textColor=NAVY, spaceAfter=4),
    'cover_meta': ParagraphStyle('cover_meta', fontSize=10, leading=13, alignment=TA_CENTER, textColor=GRAY, spaceAfter=12),
    'cover_label': ParagraphStyle('cover_label', fontName='Helvetica-Bold', fontSize=11, leading=15, alignment=TA_CENTER, textColor=GRAY, spaceAfter=7),
    'cover_title': ParagraphStyle('cover_title', fontName='Helvetica-Bold', fontSize=27, leading=30, alignment=TA_CENTER, textColor=NAVY, spaceAfter=8),
    'cover_sub': ParagraphStyle('cover_sub', fontName='Helvetica-Bold', fontSize=14, leading=17, alignment=TA_CENTER, textColor=BLUE, spaceAfter=8),
    'title': ParagraphStyle('title', fontName='Helvetica-Bold', fontSize=19, leading=23, textColor=NAVY, spaceBefore=4, spaceAfter=8, keepWithNext=True),
    'sub': ParagraphStyle('sub', fontName='Helvetica-Bold', fontSize=12, leading=15, textColor=BLUE, spaceBefore=9, spaceAfter=4, keepWithNext=True),
    'body': ParagraphStyle('body', fontSize=10.4, leading=14, spaceAfter=6, allowWidows=0, allowOrphans=0),
    'bullet': ParagraphStyle('bullet', fontSize=10.4, leading=13.8, leftIndent=12, bulletIndent=0, spaceAfter=5),
    'caption': ParagraphStyle('caption', fontName='Helvetica-Bold', fontSize=9, leading=12, textColor=NAVY, spaceBefore=6, spaceAfter=4, keepWithNext=True),
    'figure': ParagraphStyle('figure', fontSize=9, leading=12, textColor=GRAY, spaceAfter=6, alignment=TA_CENTER),
    'cell': ParagraphStyle('cell', fontSize=8.7, leading=11),
    'head_cell': ParagraphStyle('head_cell', fontName='Helvetica-Bold', fontSize=8.7, leading=11, textColor=colors.white),
    'code': ParagraphStyle('code', fontName='Courier', fontSize=8.1, leading=11, textColor=NAVY, spaceAfter=4),
}


def p(text, kind='body'):
    return Paragraph(text, styles[kind])


def bullets(items):
    return [Paragraph(item, styles['bullet'], bulletText='•') for item in items]


def table(caption, rows, widths, cover=False):
    rendered = [
        [p(str(value), 'head_cell' if (column == 0 if cover else index == 0) else 'cell')
         for column, value in enumerate(row)]
        for index, row in enumerate(rows)
    ]
    exhibit = Table(rendered, colWidths=widths, hAlign='LEFT', repeatRows=0 if cover else 1)
    dark_range = ((0, 0), (0, -1)) if cover else ((0, 0), (-1, 0))
    exhibit.setStyle(TableStyle([
        ('ROWBACKGROUNDS', (0, 0), (-1, -1), [colors.white, colors.HexColor('#F3F6FA')]),
        ('BACKGROUND', *dark_range, NAVY),
        ('GRID', (0, 0), (-1, -1), .35, LINE),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    return [p(caption, 'caption'), exhibit, Spacer(1, 5)] if caption else [exhibit]


def figure(path, caption, max_height=220):
    w, h = ImageReader(str(path)).getSize()
    scale = min(WIDTH / w, max_height / h)
    return KeepTogether([Image(str(path), w * scale, h * scale), p(caption, 'figure')])


def read(directory, filename):
    return json.loads((directory / filename).read_text(encoding='utf-8'))


def dec(number):
    return f'{number:.3f}'.replace('.', ',')


def pct(number):
    return f'{100 * number:.1f}'.replace('.', ',') + ' %'


def count(number):
    return f'{number:,}'.replace(',', '.')


def save(filename, title, story):
    def frame(canvas, doc):
        canvas.setFont('Helvetica', 8)
        canvas.setFillColor(GRAY)
        canvas.drawRightString(540, 752, 'Desempeño comercial de películas · ISW-222 Machine Learning')
        canvas.drawRightString(540, 38, f'Machine Learning | Proyecto integrador · Ruta A · Página {doc.page}')

    document = SimpleDocTemplate(
        str(OUT / filename), pagesize=letter, leftMargin=66, rightMargin=66,
        topMargin=56, bottomMargin=59, title=title, author='Dariana Pol Aramayo',
    )
    document.build(story, onFirstPage=frame, onLaterPages=frame)


def one(number):
    return f'{number:.1f}'.replace('.', ',')


def accuracy(confusion):
    (tn, fp), (fn, tp) = confusion
    return (tn + tp) / (tn + fp + fn + tp)


NAMES = {
    'mayoria': 'Clase mayoritaria', 'logistica': 'Regresión logística', 'svm_rbf': 'SVM RBF',
    'arbol': 'Árbol de decisión', 'random_forest': 'Random Forest', 'gradient_boosting': 'Gradient Boosting',
    'adaboost': 'AdaBoost',
}
FEATURES = {
    'log_budget': 'Log del presupuesto', 'runtime_minutes': 'Duración', 'release_year': 'Año de estreno',
    'season_sin': 'Época del año (seno)', 'season_cos': 'Época del año (coseno)', 'country_count': 'Número de países',
    'director_previous': 'Títulos previos de la dirección', 'cast_previous': 'Títulos previos del elenco',
    'director_success_rate': 'Éxito previo de la dirección', 'director_known': 'Películas previas de la dirección',
    'cast_success_rate': 'Éxito previo del elenco', 'cast_known': 'Películas previas del elenco',
    'company_success_rate': 'Éxito previo de la productora', 'company_known': 'Películas previas de la productora',
    'company_previous': 'Títulos previos de la productora', 'collection_success_rate': 'Éxito previo de la franquicia',
    'collection_known': 'Entregas previas de la franquicia',
}
FIELDS = {
    'production_company_ids': 'Productoras', 'budget_usd': 'Presupuesto', 'age_certification': 'Clasificación por edades',
    'production_countries': 'Países de producción', 'runtime_minutes': 'Duración', 'cast_ids': 'Elenco',
    'collection_id': 'Franquicia', 'release_date': 'Fecha de estreno', 'genres': 'Géneros',
    'original_language': 'Idioma original', 'director_ids': 'Dirección',
}


def feature_name(name):
    base = name.split('__', 1)[-1].removeprefix('missingindicator_')
    return FEATURES.get(base, base.replace('_', ' '))


def executive_section(validation, test, rule, analysis, v1_test, p25):
    m, baseline = test['metrics'], test['baseline_metrics']
    (tn, fp), (fn, tp) = m['confusion']
    selective = test['selective']
    costs = analysis['costs']['scenarios']
    return [
        p('Resumen ejecutivo', 'title'),
        p('<b>Problema.</b> Antes del estreno, ¿alcanzará una película una recaudación mundial de al menos '
          'el doble de su presupuesto? FinalML responde con una clasificación a partir de la ficha de '
          'producción: presupuesto, fecha, duración, géneros, idioma, países, equipo, productoras y franquicia.'),
        p(f'<b>Enfoque.</b> Seis clasificadores supervisados se compararon con pliegues temporales. El modelo '
          f'final es una <b>regresión logística</b> entrenada con {count(validation["training_rows"])} películas '
          'de 2008 a 2021, con el historial comercial previo de productoras, elenco, dirección y franquicia. '
          'Cuando su puntaje queda muy cerca del corte, el modelo no se pronuncia y marca la ficha como «dudosa».'),
        *bullets([
            f'<b>Resultado principal.</b> En {m["n"]} películas de 2023 y 2024, posteriores a todo el desarrollo, '
            f'acertó <b>{pct(m["accuracy"])}</b> ({tn + tp} de {m["n"]}). Con la regla selectiva respondió '
            f'{pct(selective["coverage"])} de las películas y acertó <b>{pct(selective["accuracy"])}</b> de esas.',
            f'<b>Prueba nueva con 2025.</b> Con el modelo congelado y {p25["n"]} estrenos de 2025 que nunca se '
            f'habían visto, acertó <b>{pct(p25["metrics"]["accuracy"])}</b> y, cuando se pronunció '
            f'({pct(p25["selective"]["coverage"])}), {pct(p25["selective"]["accuracy"])}. El resultado general se '
            'sostiene; la meta de 70 % en las respondidas no se repitió.',
            f'<b>Frente a la situación sin modelo.</b> Una regla que siempre dice «no alcanzará» acierta '
            f'{pct(tn / m["n"] + fp / m["n"])} y no detecta ningún éxito. FinalML detecta {tp} de {tp + fn} éxitos, '
            f'y de cada 10 películas que marca como éxito, {one(10 * tp / (tp + fp))} lo son.',
            f'<b>Costo de los errores.</b> Si un éxito omitido cuesta el doble que una apuesta fallida, FinalML '
            f'reduce el costo total de errores a {costs[1]["modelo"]} unidades, frente a {costs[1]["aprobar_todas"]} '
            f'de aprobar todas y {costs[1]["rechazar_todas"]} de rechazar todas.',
            f'<b>Mejora respecto de la primera versión.</b> El árbol de decisión inicial acertaba '
            f'{pct(accuracy(v1_test["metrics"]["confusion"]))} en la misma prueba. La mejora viene de sumar '
            'películas históricas y el historial de éxito de productoras y franquicias.',
            '<b>Recomendación.</b> Usar FinalML para <b>priorizar</b> qué proyectos revisar primero, no para '
            'descartarlos: aún omite un tercio de los éxitos. Revisar a mano los casos «dudosos» y volver a '
            'medir el desempeño con cada nuevo año de estrenos.',
        ]),
        p('<i>Nota de transparencia.</i> La prueba 2023-2024 ya se había usado una vez para evaluar la '
          'primera versión. Por eso se hizo además la prueba con 2025, la única completamente nueva: es la '
          'cifra más confiable para esperar con películas futuras.'),
        p('<b>Código, datos de evaluación y evidencias:</b> https://github.com/D4ri4na/FinalML'),
    ]


def technical(validation, test, rule, analysis, v1_validation, v1_test, quality, p25):
    m, baseline = test['metrics'], test['baseline_metrics']
    (tn, fp), (fn, tp) = m['confusion']
    v1m = v1_test['metrics']
    split = quality['split_class']
    ranking = {row['model']: row for row in validation['ranking']}
    eda, assumptions, corrections = analysis['eda'], analysis['assumptions'], analysis['corrections']
    blocks, costs, costs_v1 = analysis['blocks_logistic_accuracy'], analysis['costs'], analysis['costs_v1']
    tuning, folds = analysis['tuning'], analysis['tuning']['folds']
    selective = test['selective']
    coefficients = pd.read_csv(ANALYSIS / 'coeficientes_final.csv')
    numeric_coefficients = coefficients[coefficients.feature.str.startswith('num__')].head(8)
    permutation = pd.read_csv(FINAL / 'importancia_permutacion.csv')
    impurity = pd.read_csv(FINAL / 'importancia_bagging.csv').head(6)
    scaling = pd.read_csv(FINAL / 'cv_logistica.csv')
    scaling = scaling[scaling.param_model__C.astype(float).eq(.1)].set_index('param_prep__num__scale').mean_test_score
    descriptives = pd.read_csv(ANALYSIS / 'eda_descriptivos.csv', index_col=0)
    linearity = assumptions['logit_linearity_r2']
    correction = {row['variant']: row['accuracy_2017_2021'] for row in corrections}
    rolling = validation['rolling_cv_accuracy']
    v2_validation = read(PROJECT / 'resultados/ruta_a_v2', 'validacion.json')
    sections = [
        'Formulación del problema y selección del dataset',
        'Análisis exploratorio y preparación de los datos',
        'Verificación de supuestos',
        'Implementación y ajuste de los modelos',
        'Evaluación y comparación del desempeño',
        'Diagnóstico de ajuste y evolución del modelo',
        'Aplicación y demostración en tiempo real',
        'Interpretación de resultados y valor para el dominio',
        'Preguntas de análisis',
        'Conclusiones',
        'Limitaciones, mejoras y monitoreo',
        'Reproducibilidad, uso de IA y referencias',
        'Anexo de cumplimiento de la rúbrica',
    ]
    cover = [
        Spacer(1, 34), p('UNIVERSIDAD CATÓLICA BOLIVIANA «SAN PABLO»', 'institution'),
        p('ISW-222 Machine Learning · Proyecto integrador', 'cover_meta'), Spacer(1, 15),
        p('I N F O R M E   T É C N I C O', 'cover_label'),
        p('Clasificación del desempeño<br/>comercial de películas', 'cover_title'),
        p('Aprendizaje supervisado · Ruta A', 'cover_sub'),
        p('<i>Comparación de clasificadores, predicción selectiva y demostración en tiempo real con datos de TMDb</i>', 'cover_meta'),
        Spacer(1, 14),
        *table(None, [
            ['Asignatura', 'ISW-222 Machine Learning'],
            ['Actividad', 'Proyecto integrador · Ruta A'],
            ['Docente evaluador', 'Pedro Andrés Campos Poveda'],
            ['Estudiante', 'Dariana Pol Aramayo'],
            ['Modelos comparados', 'Regresión logística, SVM RBF, árbol de decisión, Random Forest, Gradient Boosting y AdaBoost, con la clase mayoritaria como referencia'],
            ['Modelo final', f'Regresión logística (versión 3), corte {dec(validation["chosen_threshold"])} y margen de abstención {dec(rule["margin"])}'],
            ['Dataset', f'{count(quality["eligible"])} películas con estreno teatral entre 2015 y 2024, más {count(validation["extra_training"]["movies"])} películas históricas de 2008 a 2021 para el ajuste'],
            ['Fuente', 'The Movie Database (TMDb), API y extracción propia'],
            ['Pregunta central', '¿Qué tan bien se puede anticipar, con datos de la ficha, si una película alcanzará al menos el doble de su presupuesto?'],
            ['Repositorio', 'https://github.com/D4ri4na/FinalML'],
            ['Versión del informe', 'Diciembre de 2026 · modelo v3'],
        ], [122, 346], cover=True), PageBreak(),
    ]
    story = cover + executive_section(validation, test, rule, analysis, v1_test, p25)
    story += [
        PageBreak(),
        p('Contenido', 'title'),
        *[p(f'{i}. {name}') for i, name in enumerate(sections, 1)],
        PageBreak(),
        # 1 --------------------------------------------------------------------------------------
        p('1. ' + sections[0], 'title'),
        p('1.1 Contexto, objetivo y criterios de éxito', 'sub'),
        p('Productoras y distribuidoras deben decidir en qué proyectos profundizar antes de conocer su '
          'taquilla. La industria resume el resultado comercial comparando la recaudación mundial con el '
          'presupuesto. El objetivo es clasificar, con información disponible antes del estreno, si una '
          'película alcanzará al menos el doble de su presupuesto.'),
        p('Se eligió aprendizaje supervisado frente a dos alternativas sin modelo: una regla fija sobre el '
          'presupuesto y la regla de mayoría. Ninguna de ellas combina el historial del equipo, la franquicia '
          'y el tipo de producción, y la sección 5 muestra que ambas quedan claramente por debajo.'),
        *table('Tabla 1. Criterios de éxito definidos antes de la evaluación final', [
            ['Criterio', 'Meta', 'Origen'],
            ['C1. Superar la regla de mayoría', 'F1 macro mayor y límite inferior del intervalo pareado del 95 % sobre cero', 'Fijado antes de la primera prueba'],
            ['C2. Exactitud en las películas respondidas', 'Al menos 70 %, informando siempre la cobertura', 'Fijado durante el desarrollo de v3, antes de su prueba'],
            ['C3. Cobertura útil', 'Responder al menos tres de cada cuatro películas', 'Fijado con C2'],
        ], [150, 200, 118]),
        p('1.2 Definición de la etiqueta', 'sub'),
        p('<b>Clase 1.</b> Recaudación mundial igual o superior a dos veces el presupuesto. <b>Clase 0.</b> '
          'Recaudación inferior. Ambas cantidades están en USD y deben ser positivas. La recaudación solo se '
          'considera conocida 90 días después del estreno. La relación es un indicador de taquilla y excluye '
          'marketing, distribución y reparto de ingresos.'),
        p('1.3 Fuente, muestreo y trazabilidad', 'sub'),
        p(f'La muestra principal proviene de la API de TMDb: {count(quality["eligible"])} películas elegibles '
          f'de 2015 a 2024. Para 2022 a 2024 se resolvieron {count(quality["recent_resolved"])} candidatos con '
          'cuotas por año y franjas de votos (semilla 42). Para el ajuste del modelo final se sumaron '
          f'{count(validation["extra_training"]["movies"])} películas de la misma caché con estreno entre 2008 y '
          '2021, sin repetir ninguna de la muestra principal ni de la prueba. La huella SHA-256 del dataset y '
          'de la caché queda registrada en validacion.json.'),
        *table('Tabla 2. Distribución por período y clase', [
            ['Partición', 'Estreno', 'Clase 0', 'Clase 1', 'Total'],
            ['Entrenamiento (CSV)', '2015-2021', count(split['train:0']), count(split['train:1']), count(split['train:0'] + split['train:1'])],
            ['Entrenamiento ampliado', '2008-2021', '', '', count(validation['training_rows'])],
            ['Validación', '2022', count(split['val:0']), count(split['val:1']), count(split['val:0'] + split['val:1'])],
            ['Prueba reservada', '2023-2024', count(split['test:0']), count(split['test:1']), count(split['test:0'] + split['test:1'])],
        ], [135, 93, 74, 74, 92]),
        p('1.4 Prevención de fuga de información', 'sub'),
        p('La recaudación solo construye la etiqueta. Títulos, IDs y votos quedan fuera de los predictores. '
          'Todos los ajustes respetan el orden temporal. Los historiales de éxito de productoras, elenco, '
          'dirección y franquicia solo cuentan películas estrenadas al menos 90 días antes de la película '
          'evaluada, la misma regla con la que se conoce su etiqueta, y solo dentro del conjunto de ajuste. '
          'TMDb puede corregir fichas en retrospectiva, de modo que la disponibilidad exacta de cada dato '
          'antes del estreno no está verificada.'),
        PageBreak(),
        # 2 --------------------------------------------------------------------------------------
        p('2. ' + sections[1], 'title'),
        p('2.1 Variables, tipo y relevancia esperada', 'sub'),
        *table('Tabla 3. Entradas del modelo y transformaciones', [
            ['Entrada', 'Tipo o unidad', 'Relevancia esperada y transformación'],
            ['Presupuesto', 'USD nominales', 'Escala del proyecto y parte de la meta. log(1 + presupuesto).'],
            ['Fecha de estreno', 'Fecha ISO 8601', 'Año y época del año (seno y coseno del mes).'],
            ['Duración', 'Minutos', 'Formato y ventana de exhibición. Mediana e indicador si falta.'],
            ['Géneros', 'Lista de categorías', 'Tipo de público. Un indicador por género.'],
            ['Idioma y países', 'Códigos ISO', 'Mercado y alcance. One-hot de idioma y primer país; número de países.'],
            ['Dirección y elenco', 'IDs TMDb', 'Trayectoria: títulos previos, y tasa de éxito previa suavizada con películas cuyo resultado ya se conocía.'],
            ['Productoras', 'IDs TMDb', 'Capacidad de distribución: títulos previos y tasa de éxito previa.'],
            ['Franquicia', 'ID de colección', 'Resultado de entregas anteriores de la misma saga.'],
            ['Clasificación por edades', 'País:código', 'Público admitido. Categoría one-hot.'],
        ], [104, 86, 278]),
        p('Las tasas de éxito previas se suavizan hacia la tasa global con dos películas ficticias: una '
          'productora sin historial recibe la tasa media y su peso crece con cada película conocida. Así se '
          'evita que un único éxito o fracaso domine la variable.'),
        p('2.2 Exploración del dataset de ajuste', 'sub'),
        p(f'El conjunto de ajuste tiene {count(eda["rows"])} películas de {eda["years"][0]} a {eda["years"][1]}, '
          f'con {pct(eda["success_rate"])} en la clase 1. La tasa de éxito es estable entre 2010 y 2019 '
          f'(42 % a 47 %) y cae a {pct(eda["success_by_year"]["2020"])} y {pct(eda["success_by_year"]["2021"])} '
          'en 2020 y 2021, por el cierre de cines. Ese cambio de distribución justifica separar los datos por '
          'fecha en vez de al azar.'),
        figure(ANALYSIS / 'eda_exito_por_anio.png', 'Figura 1. Proporción de películas que alcanzan la meta por año.', 150),
        figure(ANALYSIS / 'eda_distribuciones_clase.png', 'Figura 2. Distribución de las variables principales por clase.', 230),
        p('Las películas que alcanzan la meta tienen productoras y franquicias con más éxitos previos y '
          'duraciones algo mayores. El presupuesto se solapa mucho entre clases: por sí solo separa poco. '
          f'Solo {pct(descriptives.loc["duración", "faltantes"])} de las duraciones faltan; el resto de variables '
          'no tiene faltantes tras la construcción.'),
        PageBreak(),
        figure(ANALYSIS / 'eda_correlacion.png', 'Figura 3. Correlación de Spearman entre variables numéricas.', 300),
        p('Las correlaciones más altas son entre pares que miden casi lo mismo: títulos previos y películas '
          f'previas de la dirección (rho {dec(eda["top_correlations"][0]["rho"])}) y de la productora '
          f'(rho {dec(eda["top_correlations"][1]["rho"])}). Esta redundancia se analiza como supuesto en la '
          'sección 3 y es la razón para usar regularización L2.'),
        figure(ANALYSIS / 'eda_pairplot.png', 'Figura 4. Relaciones entre variables principales (muestra de 900 películas).', 300),
        PageBreak(),
        p('2.3 Preprocesamiento y efecto de cada decisión', 'sub'),
        *table('Tabla 4. Pasos del pipeline y su justificación', [
            ['Paso', 'Decisión', 'Justificación y evidencia'],
            ['Imputación numérica', 'Mediana e indicador de faltante', 'Robusta a colas largas; el indicador conserva la información de ausencia.'],
            ['Escalado', 'Estandarización', f'Con C = 0,1, estándar obtuvo {dec(scaling["StandardScaler()"])} de F1 interno frente a {dec(scaling["RobustScaler()"])} del robusto.'],
            ['Categorías', 'One-hot con categorías nuevas ignoradas', 'Idioma, primer país y clasificación pueden traer valores nunca vistos.'],
            ['Presupuesto', 'log(1 + USD)', 'Reduce una escala de cuatro órdenes de magnitud.'],
            ['Historiales de éxito', 'Tasa suavizada con corte de 90 días', 'Fueron el mayor aporte medido (tabla 5).'],
            ['Más datos', 'Películas 2008-2021 de la caché', 'Más historia para las tasas y más casos de ajuste (tabla 5).'],
        ], [100, 130, 238]),
        p('Para medir el efecto de cada bloque de variables se ajustó cada año de 2017 a 2022 con los años '
          'anteriores (981 películas evaluadas, umbral 0,5), con y sin las películas extra.'),
        *table('Tabla 5. Exactitud por bloque de variables (regresión logística, 2017-2022)', [
            ['Bloque añadido a la ficha base', 'Solo CSV', '+ películas extra'],
            *[[name, pct(values['original']), pct(values['ampliado'])] for name, values in blocks.items()],
        ], [248, 110, 110]),
        figure(ANALYSIS / 'bloques_aporte.png', 'Figura 5. Aporte de cada bloque de variables.', 210),
        p('Las películas extra por sí solas suman un punto. Combinadas con los historiales de éxito suman '
          'más de tres, porque con más años de historia más productoras y franquicias tienen antecedentes. '
          'La competencia en la semana del estreno (otros estrenos de al menos 50 M USD) no aportó y se '
          'excluyó del modelo final. El historial de la dirección y la clasificación por edades aportan poco: '
          'son candidatos a retirarse en una versión reducida.'),
        PageBreak(),
        # 3 --------------------------------------------------------------------------------------
        p('3. ' + sections[2], 'title'),
        p('La regresión logística supone una relación lineal entre cada predictor y el logit, poca '
          'multicolinealidad y observaciones independientes. Se verificó cada supuesto y se midió si '
          'corregirlo cambia el desempeño.'),
        p('3.1 Linealidad del logit', 'sub'),
        figure(ANALYSIS / 'supuestos_linealidad_logit.png', 'Figura 6. Log-odds empírico por decil y ajuste lineal.', 240),
        p(f'Las tasas de éxito previas de productora (R² {dec(linearity["éxito previo productora"])}) y elenco '
          f'(R² {dec(linearity["éxito previo elenco"])}) y la duración (R² {dec(linearity["duración"])}) son '
          f'aproximadamente lineales en el logit. El presupuesto no lo es (R² {dec(linearity["log presupuesto"])}): '
          'los proyectos más baratos y los más caros tienen más éxito que los medianos. El año tampoco, por la '
          'caída de 2020 y 2021.'),
        p('3.2 Multicolinealidad', 'sub'),
        *table('Tabla 6. Factor de inflación de la varianza (VIF), valores más altos', [
            ['Variable', 'VIF'],
            *[[row['variable'], dec(row['vif'])] for row in assumptions['vif']],
        ], [300, 168]),
        p('Los conteos de títulos previos y de películas previas con resultado conocido son casi la misma '
          'variable para la dirección y la productora (VIF cerca de 21 y 10). La multicolinealidad no sesga las '
          'predicciones, pero vuelve inestables los coeficientes de esos pares; por eso no se interpretan por '
          'separado.'),
        p('3.3 Independencia', 'sub'),
        figure(ANALYSIS / 'supuestos_residuos_anio.png', 'Figura 7. Residuo de Pearson medio por año.', 150),
        p(f'Los residuos medios superan 0,15 en valor absoluto en {", ".join(map(str, assumptions["residual_years_over_015"]))}: '
          'en todos ellos el residuo es negativo, es decir, el modelo sobreestima el éxito. En 2008 hay poca '
          'historia previa para los historiales; 2020 y 2021 son los años de pandemia. Además, películas de una misma productora, '
          'franquicia o elenco no son independientes. Por eso la validación es temporal y los intervalos se '
          'leen como condicionados a la muestra.'),
        p('3.4 Correcciones y su impacto', 'sub'),
        *table('Tabla 7. Correcciones probadas con los mismos pliegues 2017-2021', [
            ['Variante', 'Corrige', 'Exactitud 2017-2021'],
            ['Modelo final', '-', pct(correction['modelo_final'])],
            ['+ curvatura del presupuesto (splines)', 'Linealidad del logit', pct(correction['curvatura_presupuesto'])],
            ['Sin conteos redundantes', 'Multicolinealidad', pct(correction['sin_conteos_redundantes'])],
            ['Regularización L2 (C = 0,1)', 'Multicolinealidad', 'Incluida en el modelo final'],
        ], [196, 146, 126]),
        p('Ninguna corrección cambia la exactitud en más de 0,1 puntos. Las violaciones no dañan la '
          'capacidad predictiva y se mantiene el modelo más simple de interpretar. La caída de 2020-2021 '
          'no se corrige con transformaciones: se documenta como cambio de distribución (sección 11).'),
        PageBreak(),
        # 4 --------------------------------------------------------------------------------------
        p('4. ' + sections[3], 'title'),
        p('4.1 Familias y protocolo de selección', 'sub'),
        p('La regresión logística es la referencia lineal e interpretable. SVM RBF y el árbol de decisión '
          'capturan relaciones no lineales. Random Forest promedia árboles con bagging; Gradient Boosting y '
          'AdaBoost añaden estimadores en secuencia. La clase mayoritaria es la referencia mínima.'),
        p('Cada modelo se ajustó con GridSearchCV sobre cinco pliegues temporales: para validar el año t se '
          'entrena con todo lo anterior, de 2017 a 2021. La métrica de búsqueda es F1 macro. El ganador se '
          'eligió por F1 macro en 2022, que no participa en la búsqueda, y su corte se fijó también en 2022.'),
        *table('Tabla 8. Comparación en desarrollo (pliegues 2017-2021) y validación 2022', [
            ['Modelo', 'F1 CV', 'Desv. CV', 'F1 ajuste', 'F1 2022', 'Exact. 2022', 'Segundos'],
            *[[NAMES[key], dec(row['cv_macro_f1']), dec(row['cv_std']), dec(row['cv_train_f1']),
               dec(row['validation']['f1_macro']), pct(accuracy(row['validation']['confusion'])),
               f'{row["seconds"]:.0f}'] for key, row in ranking.items()],
        ], [110, 52, 52, 56, 56, 72, 70]),
        p('4.2 Ajuste de hiperparámetros', 'sub'),
        p('El espacio de búsqueda cubre el parámetro que controla la complejidad de cada familia: '
          'regularización (C) en la logística y SVM, profundidad y tamaño mínimo de hoja en los árboles, y '
          'número de estimadores, profundidad y tasa de aprendizaje en los ensambles.'),
        figure(ANALYSIS / 'ajuste_curvas_validacion.png', 'Figura 8. Curvas de validación: F1 de ajuste y de validación por hiperparámetro.', 250),
        p(f'En SVM, subir C de 0,25 a 4 eleva el F1 de ajuste de {dec(tuning["svm_rbf"]["fit"][0])} a '
          f'{dec(tuning["svm_rbf"]["fit"][-1])} pero baja el de validación: sobreajuste. En la logística, la '
          'regularización más fuerte (C = 0,1) da el mejor F1 de validación y la menor brecha. En el árbol, '
          'profundidad 6 equilibra ambos. En Gradient Boosting, 60 estimadores superan a 120.'),
        PageBreak(),
        p('4.3 Modelo lineal: coeficientes', 'sub'),
        *table('Tabla 9. Coeficientes numéricos de mayor magnitud (variables estandarizadas)', [
            ['Variable', 'Coeficiente', 'Razón de momios'],
            *[[feature_name(row.feature), dec(row.coefficient), dec(row.odds_ratio)]
              for row in numeric_coefficients.itertuples()],
        ], [248, 110, 110]),
        p('Una desviación estándar más de tasa de éxito previa de la productora multiplica las chances de '
          'alcanzar la meta por 1,5, con lo demás fijo; es la variable numérica más influyente. Le siguen la '
          'duración y el éxito previo de la franquicia. El coeficiente negativo del presupuesto refleja la '
          'forma en U de la sección 3.1: dentro del rango medio, más presupuesto hace más difícil duplicarlo. '
          'Los coeficientes one-hot más grandes son de categorías raras de clasificación y país, y se leen '
          'con cautela.'),
        p('4.4 Bagging e importancia de variables', 'sub'),
        *table('Tabla 10. Importancia por permutación del modelo final en 2022 (pérdida de F1 macro)', [
            ['Campo de la ficha', 'Media', 'Desv.'],
            *[[FIELDS.get(row.feature, row.feature), dec(row.mean), dec(row.std)] for row in permutation.itertuples()],
        ], [248, 110, 110]),
        *table('Tabla 11. Importancia por reducción de impureza en Random Forest', [
            ['Variable transformada', 'Importancia'],
            *[[feature_name(row.feature), dec(row.impurity_importance)] for row in impurity.itertuples()],
        ], [300, 168]),
        p('Los dos métodos coinciden en que productoras y presupuesto son lo más informativo. La permutación '
          'en 2022 casi no detecta aporte de la dirección, en línea con la ablación de la tabla 5, y los '
          'pares redundantes de la sección 3.2 se reparten la importancia entre sí. Propuesta de reducción: '
          'retirar el historial de la dirección y un conteo de cada par redundante, que en la tabla 7 no '
          'cambia la exactitud.'),
        PageBreak(),
        p('4.5 Boosting y comparación con bagging', 'sub'),
        figure(ANALYSIS / 'comparacion_pliegues.png', 'Figura 9. F1 macro por pliegue temporal de cada modelo.', 190),
        *table('Tabla 12. F1 macro por pliegue (mejor configuración)', [
            ['Año', *folds.keys()],
            *[[str(year), *[dec(values[i]) for values in folds.values()]]
              for i, year in enumerate(analysis['tuning']['fold_years'])],
        ], [40, 78, 64, 58, 78, 78, 72]),
    ]
    rf, gb, ada = (folds['Random Forest'], folds['Gradient Boosting'], folds['AdaBoost'])
    diff_gb = [a - b for a, b in zip(rf, gb)]
    diff_ada = [a - b for a, b in zip(rf, ada)]
    mean = lambda values: sum(values) / len(values)
    sd = lambda values: (sum((v - mean(values)) ** 2 for v in values) / (len(values) - 1)) ** .5
    story += [
        p(f'Random Forest frente a Gradient Boosting: diferencia media por pliegue {dec(mean(diff_gb))} '
          f'(desv. {dec(sd(diff_gb))}); gana en {sum(d > 0 for d in diff_gb)} de 5 años. Frente a AdaBoost: '
          f'{dec(mean(diff_ada))} (desv. {dec(sd(diff_ada))}); gana en {sum(d > 0 for d in diff_ada)} de 5. '
          'Las diferencias son menores que la variación entre años, así que ningún ensamble domina: el '
          'bagging gana en 2017 y 2018 y el boosting en 2019, 2020 y 2021. Random Forest además sobreajusta '
          f'(F1 de ajuste {dec(ranking["random_forest"]["cv_train_f1"])} frente a {dec(ranking["random_forest"]["cv_macro_f1"])}). Entre las dos variantes '
          'de boosting, AdaBoost tiene mejor F1 de validación (tabla 8) y menor brecha con el ajuste. Todos '
          'quedan por debajo de la logística en 2022, por lo que no se elige un ensamble como modelo final.'),
        PageBreak(),
        # 5 --------------------------------------------------------------------------------------
        p('5. ' + sections[4], 'title'),
        p('5.1 Métrica principal', 'sub'),
        p('La métrica de selección es F1 macro: da el mismo peso a ambas clases y castiga al modelo que '
          'ignora la minoritaria. Para comunicar el resultado se usa la exactitud, junto con la sensibilidad '
          'de la clase 1 (éxitos detectados) y la precisión (de los marcados como éxito, cuántos lo son). '
          'ROC-AUC mide el ordenamiento y Brier la calidad de las probabilidades.'),
        p('5.2 Resultado en la prueba reservada', 'sub'),
        *table(f'Tabla 13. Métricas en {m["n"]} películas de 2023 y 2024', [
            ['Métrica', 'FinalML v3', 'Árbol v1', 'Clase mayoritaria'],
            ['Exactitud', pct(m['accuracy']), pct(accuracy(v1m['confusion'])), pct(accuracy(baseline['confusion']))],
            ['F1 macro', dec(m['f1_macro']), dec(v1m['f1_macro']), dec(baseline['f1_macro'])],
            ['Exactitud balanceada', dec(m['balanced_accuracy']), dec(v1m['balanced_accuracy']), dec(baseline['balanced_accuracy'])],
            ['ROC-AUC', dec(m['auc_roc']), dec(v1m['auc_roc']), dec(baseline['auc_roc'])],
            ['Brier (menor es mejor)', dec(m['brier']), dec(v1m['brier']), dec(baseline['brier'])],
            ['Éxitos detectados', f'{tp} de {tp + fn}', f'{v1m["confusion"][1][1]} de {tp + fn}', f'0 de {tp + fn}'],
            ['Precisión de la clase 1', pct(tp / (tp + fp)), pct(v1m['by_class']['1']['precision']), '-'],
        ], [150, 106, 106, 106]),
        figure(FINAL / 'prueba_temporal.png', 'Figura 10. Matriz de confusión y curva ROC del modelo final en la prueba.', 200),
        p(f'El intervalo bootstrap del 95 % del F1 macro es [{dec(test["ci"]["model_f1_macro"][0])}, '
          f'{dec(test["ci"]["model_f1_macro"][1])}] y el de su diferencia con la mayoría es '
          f'[{dec(test["ci"]["delta_vs_majority"][0])}, {dec(test["ci"]["delta_vs_majority"][1])}]. A diferencia '
          'del árbol v1, el Brier de v3 es mejor que el de la referencia: su puntaje sí se puede leer como '
          'una probabilidad aproximada.'),
        p('5.3 Predicción selectiva', 'sub'),
        p(f'Cerca del corte el modelo acierta poco. Con predicciones fuera de muestra de 2017 a 2021 se eligió '
          f'el menor margen alrededor del corte desde el cual la exactitud se mantiene en al menos 70 %: '
          f'{dec(rule["margin"])}. Si el puntaje cae entre {dec(rule["threshold"] - rule["margin"])} y '
          f'{dec(rule["threshold"] + rule["margin"])}, la película se marca como «dudosa». El margen se congeló '
          'antes de la prueba.'),
        *table('Tabla 14. Exactitud y cobertura con la regla selectiva', [
            ['Conjunto', 'Responde', 'Exactitud en respondidas', 'Exactitud sin abstenerse'],
            ['2017-2021 (elección del margen)', f'{rule["selection_2017_2021"]["answered"]} de {rule["selection_2017_2021"]["n"]} ({pct(rule["selection_2017_2021"]["coverage"])})',
             pct(rule['selection_2017_2021']['accuracy']), pct(rule['selection_2017_2021']['accuracy_all'])],
            ['2022 (validación)', f'{rule["check_2022"]["answered"]} de {rule["check_2022"]["n"]} ({pct(rule["check_2022"]["coverage"])})',
             pct(rule['check_2022']['accuracy']), pct(rule['check_2022']['accuracy_all'])],
            ['2023-2024 (prueba)', f'{selective["answered"]} de {m["n"]} ({pct(selective["coverage"])})',
             pct(selective['accuracy']), pct(m['accuracy'])],
        ], [150, 112, 104, 102]),
        figure(ANALYSIS / 'selectiva_cobertura.png', 'Figura 11. Compromiso entre cobertura y exactitud.', 190),
        p('5.4 Criterios de éxito y costo de los errores', 'sub'),
        *table('Tabla 15. Cumplimiento de los criterios de la sección 1', [
            ['Criterio', 'Prueba 2023-2024', 'Prueba nueva 2025'],
            ['C1. Superar la mayoría', f'Sí: F1 {dec(m["f1_macro"])} frente a {dec(baseline["f1_macro"])}',
             f'Sí: F1 {dec(p25["metrics"]["f1_macro"])} frente a {dec(p25["baseline_metrics"]["f1_macro"])}'],
            ['C2. Al menos 70 % en respondidas', f'Sí: {pct(selective["accuracy"])}', f'No: {pct(p25["selective"]["accuracy"])}'],
            ['C3. Responder al menos 75 %', f'Sí: {pct(selective["coverage"])}', f'Sí: {pct(p25["selective"]["coverage"])}'],
            ['Exactitud sin abstenerse', pct(m['accuracy']), pct(p25['metrics']['accuracy'])],
        ], [160, 154, 154]),
        p('Para traducir los errores a costo se supone que una apuesta fallida (falso positivo) cuesta 1 '
          'unidad y un éxito omitido (falso negativo) cuesta 1 o 2 unidades.'),
        *table('Tabla 16. Costo total de errores en la prueba (unidades relativas)', [
            ['Costo de omitir un éxito', 'FinalML v3', 'Árbol v1', 'Aprobar todas', 'Rechazar todas'],
            *[[f'{row["costo_fn_vs_fp"]} × apuesta fallida', count(row['modelo']), count(old['modelo']),
               count(row['aprobar_todas']), count(row['rechazar_todas'])]
              for row, old in zip(costs['scenarios'], costs_v1['scenarios'])],
        ], [128, 85, 85, 85, 85]),
        p(f'Con costos iguales, v3 reduce el costo de errores en {pct(1 - costs["scenarios"][0]["modelo"] / costs["scenarios"][0]["rechazar_todas"])} '
          'frente a la mejor regla sin modelo. Si omitir un éxito cuesta el doble, el árbol v1 era peor que '
          'aprobar todas; v3 sigue siendo la opción de menor costo.'),
        PageBreak(),
        p('5.5 Prueba prospectiva con estrenos de 2025', 'sub'),
        p(f'Como la prueba 2023-2024 ya se había mirado con v1, se recolectó una muestra nueva de 2025 con '
          f'el mismo diseño (franjas de votos y primer estreno teatral mundial). Los cupos iniciales dieron '
          f'73 películas utilizables, así que <b>antes de evaluar</b> se amplió a todo el catálogo de las franjas '
          f'de 50 o más votos. Quedaron {p25["n"]} películas. El modelo, el corte y el margen se usaron tal '
          'como estaban: no se reentrenó ni se ajustó nada.'),
        *table(f'Tabla 16b. Modelo congelado en {p25["n"]} estrenos de 2025', [
            ['Métrica', 'FinalML v3', 'Clase mayoritaria'],
            ['Exactitud', pct(p25['metrics']['accuracy']), pct(p25['baseline_metrics']['accuracy'])],
            ['F1 macro', dec(p25['metrics']['f1_macro']), dec(p25['baseline_metrics']['f1_macro'])],
            ['ROC-AUC', dec(p25['metrics']['auc_roc']), '-'],
            ['Éxitos detectados', f'{p25["metrics"]["confusion"][1][1]} de {sum(p25["metrics"]["confusion"][1])}', '0'],
            ['Selectiva: responde / acierta', f'{pct(p25["selective"]["coverage"])} / {pct(p25["selective"]["accuracy"])}', '-'],
        ], [190, 139, 139]),
        figure(FINAL / 'prueba_2025' / 'prueba_temporal.png', 'Figura 12b. Matriz de confusión y curva ROC en 2025.', 180),
        p(f'La diferencia de F1 con la mayoría tiene un intervalo del 95 % de [{dec(p25["ci"]["delta_vs_majority"][0])}, '
          f'{dec(p25["ci"]["delta_vs_majority"][1])}]: el modelo sigue aportando con películas realmente nuevas. '
          f'La exactitud de {pct(p25["metrics"]["accuracy"])} coincide con lo esperado por la validación interna '
          f'(67,8 %), lo que indica que el {pct(m["accuracy"])} de 2023-2024 era algo optimista. La regla «dudoso» '
          f'mantiene la cobertura, pero solo sube la exactitud a {pct(p25["selective"]["accuracy"])}: el margen elegido '
          'con 2017-2021 no garantiza 70 % en años nuevos. En 2025 la clase positiva fue menos frecuente '
          f'({pct(sum(p25["metrics"]["confusion"][1]) / p25["n"])}), lo que también eleva la exactitud de la regla de mayoría.'),
        PageBreak(),
        # 6 --------------------------------------------------------------------------------------
        p('6. ' + sections[5], 'title'),
        p('6.1 Sobreajuste y subajuste', 'sub'),
        figure(ANALYSIS / 'ajuste_curva_aprendizaje.png', 'Figura 12. F1 de ajuste y de validación del modelo final por pliegue.', 180),
        p(f'La brecha entre ajuste y validación del modelo final es pequeña (F1 {dec(ranking["logistica"]["cv_train_f1"])} '
          f'frente a {dec(ranking["logistica"]["cv_macro_f1"])}): no hay sobreajuste relevante. El nivel '
          'moderado de ambas curvas indica <b>subajuste por falta de información</b>: los datos de la ficha '
          'explican solo una parte del resultado comercial. La caída de 2020 es un cambio de distribución, '
          'no un problema de capacidad. SVM y Random Forest sin límite de profundidad sí sobreajustan (tabla 8).'),
        p('6.2 Estrategias correctivas y su efecto', 'sub'),
        *table('Tabla 17. Evolución del modelo y efecto de cada corrección', [
            ['Versión', 'Cambio', 'Evidencia'],
            ['v1', 'Árbol de decisión con la ficha base', f'Prueba: exactitud {pct(accuracy(v1m["confusion"]))}, F1 {dec(v1m["f1_macro"])}'],
            ['v2', '+ historiales de éxito, productoras y clasificación', f'F1 interno 2017-2021: {dec(v2_validation["ranking"][0]["cv_macro_f1"])} (sin prueba)'],
            ['v3', '+ películas 2008-2021 y franquicia; regularización L2', f'F1 interno {dec(ranking["logistica"]["cv_macro_f1"])}; exactitud rodante {pct(rolling)}; prueba {pct(m["accuracy"])}'],
            ['v3 selectiva', '+ abstención cerca del corte', f'Prueba: {pct(selective["accuracy"])} en {pct(selective["coverage"])} de las películas'],
            ['v3 en 2025', 'Mismo modelo, películas nuevas', f'Exactitud {pct(p25["metrics"]["accuracy"])}; selectiva {pct(p25["selective"]["accuracy"])} en {pct(p25["selective"]["coverage"])}'],
            ['Descartadas', 'Competencia en el estreno, splines del presupuesto', 'Sin mejora (tablas 5 y 7)'],
        ], [70, 190, 208]),
        p('Se aplicaron las tres estrategias clásicas contra el subajuste y el sobreajuste: <b>más datos</b> '
          '(+1 punto solos, +3 con los historiales), <b>mejores variables</b> (historiales de éxito, +2 a +3 '
          'puntos) y <b>control de complejidad</b> (C = 0,1 y profundidades limitadas). Cada cambio se midió '
          'con los mismos pliegues antes de mirar la prueba.'),
        PageBreak(),
        # 7 --------------------------------------------------------------------------------------
        p('7. ' + sections[6], 'title'),
        p('7.1 Arquitectura y flujo de inferencia', 'sub'),
        p('Un generador independiente toma fichas reales de validación y las envía por HTTP (POST /api/predecir) '
          'cada 4 a 10 segundos, configurable. Puede inyectar duración faltante, presupuesto atípico, '
          'presupuesto inválido, pausas y deriva. El servicio valida el esquema, carga el pipeline serializado '
          'con joblib (sin reentrenar), predice, aplica la regla selectiva, explica la predicción y registra '
          'cada evento en SQLite con un ID único. El panel web consulta el historial y se actualiza solo.'),
        *table('Tabla 18. Componentes y responsabilidades', [
            ['Componente', 'Archivo', 'Responsabilidad'],
            ['Generador', 'aplicacion/generador.py', 'Fichas con el mismo esquema del entrenamiento; escenarios normal, demostración y deriva.'],
            ['Servicio', 'aplicacion/servicio.py', 'Validación, predicción, abstención, explicación, latencia, alertas y registro idempotente.'],
            ['Modelo', 'resultados/ruta_a_v3/modelo.joblib', 'Pipeline completo, corte, margen, versión y huella del dataset.'],
            ['Panel', 'aplicacion/panel.html', 'Última predicción, variables que más pesaron, gráfico de puntajes, actividad, historial y carga manual.'],
        ], [80, 150, 238]),
        *table('Tabla 19. Casos que se muestran en la demostración', [
            ['Caso', 'Comportamiento esperado'],
            ['Flujo normal', 'Una predicción por envío, con título, meta, puntaje y variables que más pesaron.'],
            ['Caso dudoso', 'Puntaje cerca del corte: el panel muestra «Dudoso: no se pronuncia» y lo cuenta aparte.'],
            ['Faltante o atípico', 'Duración imputada o alerta de presupuesto fuera de los percentiles 1-99.'],
            ['Ficha inválida', 'Rechazo con mensaje, sin detener el servicio.'],
            ['Pausa y deriva', 'Estado «Pausa en la recepción» y alerta si 3 de cada 10 entradas salen de rango.'],
            ['Carga manual', 'Formulario con título, fecha y presupuesto; queda en el historial.'],
        ], [110, 358]),
        p('El servicio precarga el modelo al iniciar para que el primer envío no espere, mide la latencia p95 '
          'y guarda cada evento con su versión de modelo. Las cifras de confiabilidad que muestra el panel '
          'provienen de la prueba reservada y de la regla selectiva.'),
        PageBreak(),
        # 8 --------------------------------------------------------------------------------------
        p('8. ' + sections[7], 'title'),
        p('El resultado comercial previo de la productora y de la franquicia es la mejor señal disponible '
          'antes del estreno: resume capacidad de distribución, marketing y público fiel, que la ficha no '
          'registra directamente. El presupuesto importa, pero no de forma lineal. El género y el idioma '
          'aportan contexto de mercado. Estas son asociaciones predictivas, no efectos causales.'),
        p(f'En la práctica, de cada 10 películas que FinalML marca como éxito, {one(10 * tp / (tp + fp))} lo '
          f'son, y detecta {pct(tp / (tp + fn))} de los éxitos reales. Su uso adecuado es ordenar una lista de '
          'proyectos para revisar primero los de mayor puntaje y revisar a mano los «dudosos». No debe usarse '
          'para descartar proyectos sin revisión, porque aún omite cerca de un tercio de los éxitos.'),
        # 9 --------------------------------------------------------------------------------------
        p('9. ' + sections[8], 'title'),
        *bullets([
            '<b>¿Qué predice?</b> Si la recaudación mundial llegará al doble del presupuesto.',
            '<b>¿Por qué F1 macro?</b> Pesa igual ambas clases; la exactitud se informa para comunicar.',
            '<b>¿Por qué dividir por fecha?</b> Simula el uso real y respeta el cambio de 2020-2021.',
            '<b>¿Por qué cambió el modelo del árbol a la logística?</b> Con más datos e historiales de éxito, '
            'la logística ganó en 2022 y fue la más estable; el árbol v1 bajó a 58,9 % en la prueba.',
            '<b>¿La prueba sigue siendo válida?</b> La de 2023-2024 se usó antes con v1, por eso se hizo una '
            f'prueba nueva con {p25["n"]} estrenos de 2025: {pct(p25["metrics"]["accuracy"])} de exactitud con el modelo congelado.',
            '<b>¿Qué significa «dudoso»?</b> Que el puntaje está tan cerca del corte que el modelo acierta poco.',
            '<b>¿Qué variable pesa más?</b> El éxito previo de la productora, luego la franquicia y la duración.',
            '<b>¿Bagging o boosting?</b> Diferencias menores que la variación entre años; ninguno supera a la logística.',
            '<b>¿El puntaje es una probabilidad?</b> Aproximadamente: el Brier de v3 supera a la referencia.',
            '<b>¿Por qué no se llega a 70 % sin abstenerse?</b> La ficha no contiene marketing, salas ni '
            'recepción; tras probar todas las variables disponibles el techo medido es de 66 a 68 %.',
        ]),
        PageBreak(),
        # 10 -------------------------------------------------------------------------------------
        p('10. ' + sections[9], 'title'),
        p(f'FinalML anticipa si una película alcanzará el doble de su presupuesto con una exactitud de '
          f'{pct(m["accuracy"])} en 2023-2024 y de {pct(p25["metrics"]["accuracy"])} en estrenos de 2025 '
          'completamente nuevos: unas dos de cada tres películas. En ambas pruebas supera con claridad a la '
          'regla de mayoría y a la primera versión. La regla «dudoso» cumplió la meta de 70 % en 2023-2024 '
          f'({pct(selective["accuracy"])}), pero no en 2025 ({pct(p25["selective"]["accuracy"])}), así que esa meta '
          'no puede darse por garantizada. La mayor ganancia no vino de un algoritmo más complejo, sino de '
          'mejores datos: más historia y el desempeño previo de productoras y franquicias. Con la información '
          'de la ficha, el techo de exactitud está cerca de 66-68 %; superarlo requiere datos que TMDb no ofrece.'),
        # 11 -------------------------------------------------------------------------------------
        p('11. ' + sections[10], 'title'),
        *table('Tabla 20. Limitaciones y su impacto', [
            ['Limitación', 'Impacto estimado'],
            ['Información de la ficha', 'Techo de exactitud cercano a 68 % tras probar todas las variables disponibles.'],
            ['Cambio de distribución (2020-2021)', 'F1 de 0,525 en el pliegue 2020 frente a 0,66-0,73 en años normales.'],
            ['Reutilización de la prueba', f'La prueba 2023-2024 ya se había usado con v1. La prueba nueva de 2025 dio {pct(p25["metrics"]["accuracy"])} frente a {pct(m["accuracy"])}.'],
            ['Regla «dudoso» en años nuevos', f'En 2025 acertó {pct(p25["selective"]["accuracy"])} en las respondidas, por debajo de la meta de 70 %.'],
            ['Cobertura de TMDb', 'Sobrerrepresenta títulos visibles: 5 de 600 candidatos con pocos votos frente a 229 de 900 con muchos.'],
            ['Datos retrospectivos', 'Fichas que TMDb pudo corregir después del estreno; disponibilidad previa no verificada.'],
        ], [168, 300]),
        *table('Tabla 21. Hoja de ruta priorizada', [
            ['Prioridad', 'Mejora', 'Esfuerzo', 'Beneficio esperado'],
            ['1', 'Recalibrar corte y margen cada año con el último año conocido', 'Bajo', 'Recuperar la meta de 70 % en las respondidas'],
            ['2', 'Reentrenar con 2022-2025 incluidos', 'Bajo', 'Historiales de productoras más recientes'],
            ['3', 'Modelo reducido sin dirección ni conteos redundantes', 'Bajo', 'Igual exactitud, más interpretable'],
            ['4', 'Datos de salas y marketing de una fuente adicional', 'Alto', 'Superar el techo de 66-68 %'],
        ], [52, 220, 66, 130]),
        p('<b>Monitoreo en producción.</b> El panel ya vigila latencia p95 y entradas fuera de rango. Se '
          'propone además: (1) proporción de casos dudosos, con alerta si supera 25 %; (2) exactitud por '
          'trimestre cuando se conozca la taquilla, con alerta si baja de 65 %; (3) tasa de positivos '
          'predichos frente a la histórica, como señal de deriva.'),
        PageBreak(),
        # 12 -------------------------------------------------------------------------------------
        p('12. ' + sections[11], 'title'),
        p('12.1 Reproducibilidad', 'sub'),
        p('El código, las evidencias y este informe están en el repositorio público https://github.com/D4ri4na/FinalML.'),
        p('Ejecutar desde la raíz del proyecto. Con la caché de TMDb disponible no se requieren nuevas consultas.'),
        p("$datos = 'datos_actualizados/ruta_a/cobertura/tmdb/peliculas_elegibles.csv'", 'code'),
        p('python -m experimentos.calendario', 'code'),
        p('python -m experimentos.medir_bloques --ampliado', 'code'),
        p('python entrenar.py --data $datos --out resultados/ruta_a_v3 --ampliar', 'code'),
        p('python -m experimentos.selectiva --model resultados/ruta_a_v3', 'code'),
        p('python entrenar.py --data $datos --out resultados/ruta_a_v3 --evaluate-test', 'code'),
        p('python -m experimentos.prueba_2025 recolectar', 'code'),
        p('python -m experimentos.prueba_2025 evaluar', 'code'),
        p('python documentacion/analisis_final.py', 'code'),
        p('python documentacion/generar_informes.py', 'code'),
        p(r'.\abrir_demo_local.cmd', 'code'),
        p(f'Huella SHA-256 del dataset: <font name="Courier" size="8">{test["dataset_sha256"]}</font>.'),
        *table('Tabla 22. Versiones registradas', [
            ['Paquete', 'Versión'], *[[key.replace('_', '-'), value] for key, value in validation['versions'].items()],
        ], [282, 186]),
        p('12.2 Declaración de asistencia con IA', 'sub'),
        p('Se utilizó asistencia de IA para programar experimentos, generar gráficos y redactar este informe '
          'a partir de los archivos del proyecto. Todas las cifras se leen de los respaldos de ejecución. '
          'La interpretación fue revisada por la estudiante.'),
        p('12.3 Referencias', 'sub'),
        *bullets([
            'The Movie Database. Documentación de la API. https://developer.themoviedb.org/reference/discover-movie',
            'Pol Aramayo, D. (2026). FinalML: repositorio del proyecto integrador. https://github.com/D4ri4na/FinalML',
            'Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. JMLR 12, 2825-2830.',
            'Geifman, Y. y El-Yaniv, R. (2017). Selective classification for deep neural networks. NeurIPS.',
            'Universidad Católica Boliviana. Rúbrica del proyecto integrador de ISW-222 Machine Learning.',
        ]),
        PageBreak(),
        # 13 -------------------------------------------------------------------------------------
        p('13. ' + sections[12], 'title'),
        *table('Tabla A1. Trazabilidad de la rúbrica técnica (Ruta A)', [
            ['Subcomponente', 'Sección', 'Evidencia'],
            ['Problema y criterios de éxito', '1.1', 'Contexto, alternativas sin ML, tres criterios cuantificables.'],
            ['Variables y target', '1.2, 2.1, 2.3', 'Tipo, unidad, relevancia esperada y aporte medido por bloque.'],
            ['Exploración del dataset', '2.2', 'Distribuciones por clase, tasa por año, heatmap y pairplot.'],
            ['Preprocesamiento', '2.3', 'Pipeline completo, alternativas de escalado y efecto de cada bloque.'],
            ['Supuestos', '3', 'Linealidad del logit, VIF, residuos por año y correcciones con su impacto.'],
            ['Modelo lineal', '4.1, 4.3', 'Logística con búsqueda temporal; coeficientes y razones de momios.'],
            ['Modelo no lineal e hiperparámetros', '4.1, 4.2', 'SVM y árbol; curvas de validación y compromiso complejidad-precisión.'],
            ['Bagging e importancia', '4.4', 'Permutación e impureza; redundancias y propuesta de reducción.'],
            ['Boosting y comparación', '4.5', 'Dos variantes de boosting; F1 por pliegue y diferencias pareadas.'],
            ['Métricas', '5.1, 5.4', 'Métrica principal justificada y costo de errores.'],
            ['Mejor modelo', '4.1, 5.2', 'Tabla comparativa, intervalos, tiempo y aplicabilidad.'],
            ['Sobreajuste y subajuste', '6', 'Curvas, brechas, estrategias correctivas con efecto medido.'],
            ['Conclusiones', '10', 'Respuesta al problema y cumplimiento de criterios.'],
            ['Limitaciones y monitoreo', '11', 'Impacto cuantificado, hoja de ruta y alertas de producción.'],
        ], [150, 70, 248]),
        *table('Tabla A2. Trazabilidad de la rúbrica de presentación', [
            ['Subcomponente', 'Sección', 'Evidencia'],
            ['Resumen ejecutivo', 'Resumen', 'Problema, enfoque, resultado y recomendación en una página.'],
            ['Comunicación no técnica', 'Resumen, 5.4, 8', 'De cada 10 marcadas, cuántas aciertan; costo frente a reglas sin modelo.'],
            ['Recomendaciones', '8, 11', 'Uso para priorizar, hoja de ruta con esfuerzo y monitoreo.'],
            ['Generador', '7.1', 'Intervalo configurable, escenarios, faltantes, atípicos y deriva.'],
            ['Pipeline de inferencia', '7.1', 'joblib completo, validación de esquema, versión y alertas de rango.'],
            ['Tiempo real y robustez', '7', 'Latencia p95, precarga, rechazo sin caída, registro idempotente.'],
            ['Interfaz', '7', 'Actualización automática, historial, probabilidad, gráfico y variables que más pesaron.'],
        ], [150, 90, 228]),
    ]
    return story


def main():
    validation, test = read(FINAL, 'validacion.json'), read(FINAL, 'prueba.json')
    rule, analysis = read(FINAL, 'selectiva.json'), read(ANALYSIS, 'resumen_analisis.json')
    p25 = read(FINAL / 'prueba_2025', 'prueba_2025.json')
    v1_validation, v1_test = read(V1, 'validacion.json'), read(V1, 'prueba.json')
    quality = read(DATA, 'calidad.json')
    if (test['exploratory'] or validation['winner'] != test['model'] or 'selective' not in test
            or len({a['dataset_sha256'] for a in (validation, test, v1_test)}) != 1):
        raise ValueError('La documentación requiere la prueba final de v3 sobre la misma muestra que v1.')
    OUT.mkdir(parents=True, exist_ok=True)
    save('Informe_tecnico_peliculas.pdf', 'Clasificación del desempeño comercial de películas',
         technical(validation, test, rule, analysis, v1_validation, v1_test, quality, p25))
    executive = [
        p('UNIVERSIDAD CATÓLICA BOLIVIANA «SAN PABLO»', 'institution'),
        p('ISW-222 Machine Learning · Proyecto integrador · Ruta A', 'cover_meta'),
        p('Clasificación del desempeño comercial de películas', 'cover_sub'),
        p('Estudiante: <b>Dariana Pol Aramayo</b> · Docente: Pedro Andrés Campos Poveda', 'cover_meta'),
        *executive_section(validation, test, rule, analysis, v1_test, p25),
        *table('Particiones', [
            ['Ajuste 2008-2021', 'Validación 2022', 'Prueba 2023-2024'],
            [count(validation['training_rows']), count(validation['validation_rows']), count(test['metrics']['n'])],
        ], [174, 134, 160]),
    ]
    save('Resumen_ejecutivo_peliculas.pdf', 'Resumen ejecutivo de FinalML', executive)
    print(f'Informes guardados en {OUT}')


if __name__ == '__main__':
    main()
