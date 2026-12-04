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
FINAL = PROJECT / 'resultados/ruta_a_v1'
DEV = PROJECT / 'resultados/evaluacion_tecnica_v1'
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


def executive_section(validation, test, quality):
    m, baseline = test['metrics'], test['baseline_metrics']
    lo, hi = test['ci']['delta_vs_majority']
    tp = m['confusion'][1][1]
    return [
        p('Resumen ejecutivo', 'title'),
        p(f'FinalML estima si la recaudación mundial de una película será al menos el doble de su '
          f'presupuesto de producción. La muestra propia, obtenida de la API de TMDb, contiene '
          f'<b>{count(quality["eligible"])} películas</b> con datos financieros utilizables. Las fechas '
          'de estreno separan desarrollo y evaluación.'),
        *bullets([
            f'<b>Modelo seleccionado.</b> El árbol de decisión obtuvo F1 macro de '
            f'{dec(validation["winner_validation"]["f1_macro"])} en 2022. En las {m["n"]} películas '
            f'reservadas de 2023 y 2024 obtuvo <b>{dec(m["f1_macro"])}</b>, frente a '
            f'<b>{dec(baseline["f1_macro"])}</b> de la clase mayoritaria.',
            f'<b>Ventaja observada.</b> En esta muestra, el intervalo bootstrap pareado del 95 % para '
            f'la diferencia de F1 macro fue [{dec(lo)}, {dec(hi)}].',
            f'<b>Límite práctico.</b> Detectó {tp} de las {m["by_class"]["1"]["support"]} películas '
            f'que alcanzaron la meta. Cuando pronosticó que sí, acertó en '
            f'{pct(m["by_class"]["1"]["precision"])} de los casos. La meta excluye varios costos del negocio.',
            '<b>Aplicación.</b> Un generador independiente simula fichas a una cadencia de cinco '
            'segundos durante el flujo normal. El panel muestra títulos, predicciones, alertas, latencia '
            'e historial, y permite cargar una ficha manual.',
            '<b>Recomendación.</b> Usar el resultado como evidencia académica y explorar su '
            'estabilidad antes de considerar decisiones de inversión o uso preestreno.',
        ]),
    ]


def technical(validation, test, development, quality):
    m, baseline = test['metrics'], test['baseline_metrics']
    scores = development['models']
    split = quality['split_class']
    paired = {(item['model'], item['reference']): item
              for item in development['paired_comparisons_on_2022']}
    coefficients = pd.read_csv(DEV / 'coeficientes_logistica.csv', index_col='feature')
    permutation = pd.read_csv(FINAL / 'importancia_permutacion.csv', index_col='feature')
    impurity = pd.read_csv(FINAL / 'importancia_bagging.csv', index_col='feature')
    labels = {
        'solo_presupuesto': 'Logística solo presupuesto', 'logistica': 'Regresión logística',
        'logistica_curvatura': 'Logística con curvatura', 'arbol': 'Árbol de decisión',
        'random_forest': 'Random Forest', 'gradient_boosting': 'Gradient Boosting',
        'adaboost': 'AdaBoost', 'svm_rbf': 'SVM RBF',
    }
    sections = [
        'Formulación del problema y selección del dataset',
        'Análisis exploratorio y preparación de los datos',
        'Implementación y ajuste de los modelos',
        'Evaluación y comparación del desempeño',
        'Diagnósticos y análisis de sensibilidad',
        'Aplicación y demostración en tiempo real',
        'Interpretación de resultados y valor para el dominio',
        'Preguntas de análisis',
        'Conclusiones',
        'Reproducibilidad, uso de IA y referencias',
        'Anexo de cumplimiento de la rúbrica',
    ]
    cover = [
        Spacer(1, 34), p('UNIVERSIDAD CATÓLICA BOLIVIANA «SAN PABLO»', 'institution'),
        p('ISW-222 Machine Learning · Proyecto integrador', 'cover_meta'), Spacer(1, 15),
        p('I N F O R M E   T É C N I C O', 'cover_label'),
        p('Clasificación del desempeño<br/>comercial de películas', 'cover_title'),
        p('Aprendizaje supervisado · Ruta A', 'cover_sub'),
        p('<i>Comparación de clasificadores y demostración en tiempo real sobre datos de TMDb</i>', 'cover_meta'),
        Spacer(1, 14),
        *table(None, [
            ['Asignatura', 'ISW-222 Machine Learning'],
            ['Actividad', 'Proyecto integrador · Ruta A'],
            ['Docente evaluador', 'Pedro Andrés Campos Poveda'],
            ['Estudiante', 'Dariana Pol Aramayo'],
            ['Modelos comparados', 'Regresión logística, SVM RBF, árbol de decisión, Random Forest, Gradient Boosting y AdaBoost, con dos referencias sencillas'],
            ['Dataset', f'{count(quality["eligible"])} películas con estreno teatral entre 2015 y 2024'],
            ['Fuente', 'The Movie Database (TMDb), API y extracción propia'],
            ['Pregunta central', '¿Qué tan bien se puede clasificar si una película alcanza al menos el doble de su presupuesto con datos de su ficha?'],
            ['Repositorio', 'https://github.com/D4ri4na/FinalML'],
            ['Versión del informe', 'Diciembre de 2026'],
        ], [122, 346], cover=True), PageBreak(),
    ]
    story = cover + executive_section(validation, test, quality)
    story += [
        p('Contenido', 'title'),
        *[p(f'{i}. {name}') for i, name in enumerate(sections, 1)],
        PageBreak(),
        p('1. ' + sections[0], 'title'),
        p('1.1 Contexto, objetivo e hipótesis', 'sub'),
        p('La industria compara el presupuesto de producción con la recaudación mundial observada. '
          'Se formula una clasificación supervisada para estudiar cuánto separan las fichas a las dos '
          'clases. El presupuesto fija la meta, pero por sí solo aporta poca separación en validación. '
          'La clasificación permite combinar información de producción con un resultado conocido '
          'para cada película. El criterio de éxito es que el árbol seleccionado en 2022 mejore el '
          'F1 macro de la mayoría en la prueba posterior y que el límite inferior del intervalo '
          'pareado del 95 % sea mayor que cero.'),
        p('1.2 Definición de la etiqueta', 'sub'),
        p('<b>Clase 1.</b> Recaudación mundial registrada igual o superior a dos veces el presupuesto. '
          '<b>Clase 0.</b> Recaudación mundial inferior. Ambas cantidades se expresan en USD y deben '
          'ser positivas. La relación es un indicador de taquilla y excluye costos de marketing, '
          'distribución y reparto entre participantes.'),
        p('1.3 Fuente, muestreo y trazabilidad', 'sub'),
        p(f'Se reutilizaron fichas elegibles archivadas para 2015 a 2021. Para 2022 a 2024 se '
          f'resolvieron {count(quality["recent_resolved"])} candidatos usando cuotas por año y franjas '
          'de votos de TMDb (5 a 49, 50 a 499, 500 o más), con semilla 42. Se verificó el primer '
          'estreno teatral mundial conocido y se deduplicó por ID. Las 49 fichas de evaluación '
          'exploratoria se excluyeron de la selección nueva. Los votos orientaron la recolección.'),
        *table('Tabla 1. Distribución del dataset final por período y clase', [
            ['Partición', 'Estreno', 'Clase 0', 'Clase 1', 'Total'],
            *[[name, years, count(split[f'{key}:0']), count(split[f'{key}:1']),
               count(split[f'{key}:0'] + split[f'{key}:1'])]
              for name, years, key in [('Entrenamiento','2015-2021','train'),
                                        ('Validación','2022','val'), ('Prueba reservada','2023-2024','test')]],
            ['Total', '2015-2024', count(sum(split[k] for k in split if k.endswith(':0'))),
             count(sum(split[k] for k in split if k.endswith(':1'))), count(quality['eligible'])],
        ], [135, 93, 74, 74, 92]),
        p('1.4 Prevención de fuga de información', 'sub'),
        p('La recaudación se usó para construir la etiqueta. Títulos, IDs de película y votos quedaron '
          'fuera de los predictores. Los ajustes siguen el orden temporal. Los indicadores de '
          'trayectoria usan películas del pliegue de ajuste con fecha de estreno estrictamente anterior. '
          'TMDb puede actualizar fichas en retrospectiva, por lo que la disponibilidad de cada predictor '
          'antes del estreno sigue sin verificarse.'),
        PageBreak(),
        p('2. ' + sections[1], 'title'),
        p('2.1 Entradas, unidades y auditoría de calidad', 'sub'),
        *table('Tabla 1b. Entradas, tipo y relevancia esperada', [
            ['Entrada', 'Tipo o unidad', 'Relevancia y transformación'],
            ['Presupuesto de producción', 'USD nominales', 'Escala financiera y componente de la meta. Se usa log(1 + presupuesto).'],
            ['Fecha de estreno', 'Fecha ISO 8601', 'Estacionalidad y cambios del mercado. Se derivan año y mes cíclico.'],
            ['Duración', 'Minutos', 'Distingue formatos y puede asociarse con ventanas de exhibición.'],
            ['Géneros', 'Lista de categorías', 'Aproxima el tipo de público. Se deriva un indicador por género.'],
            ['Idioma original', 'Código de idioma', 'Aproxima accesibilidad y contexto de mercado. Codificación categórica.'],
            ['Países de producción', 'Lista de códigos', 'Aproxima alcance de coproducción. Se usan primer país y número de países.'],
            ['Dirección y elenco', 'Listas de IDs TMDb', 'Se usan conteos de títulos previos como aproximación parcial a trayectoria.'],
        ], [120, 94, 254]),
        *table('Tabla 2. Motivos de exclusión y tratamiento de faltantes', [
            ['Hallazgo', 'Evidencia y tratamiento'],
            ['Finanzas incompletas', f'{count(quality["exclusions"]["missing_financial_values"])} registros excluidos por presupuesto o recaudación faltante.'],
            ['Estreno no elegible', f'{quality["exclusions"]["no_theatrical_release"]} sin estreno teatral, '
             f'{quality["exclusions"]["estreno_fuera_del_periodo"]} fuera del período y '
             f'{quality["exclusions"]["estreno_fuera_del_estrato"]} fuera del estrato.'],
            ['Duración ausente en entrenamiento', '14 de 1.696 películas. Mediana aprendida en entrenamiento e indicador de ausencia.'],
            ['Atípicos', 'Se conservan valores válidos. La aplicación advierte cuando quedan fuera de los percentiles 1 y 99 de entrenamiento.'],
        ], [145, 323]),
        PageBreak(),
        p('2.2 Escalas, cobertura y transformaciones', 'sub'),
        p('La duración mediana de entrenamiento fue 108 minutos, con rango observado de 3 a 209. '
          'El presupuesto tiene una escala amplia, por lo que se usa log(1 + presupuesto). En el '
          'período reciente quedaron 5 fichas de 600 candidatos con 5 a 49 votos, frente a 229 de 900 '
          'en la franja de 500 votos o más. La cobertura concentra la evaluación en títulos visibles.'),
        figure(FINAL / 'distribucion_presupuesto.png', 'Figura 1. Distribución de presupuesto y diagnóstico marginal de linealidad logit.', 165),
        p('La correlación de Spearman entre trayectoria de elenco y año fue 0,579 y entre trayectoria '
          'de elenco y presupuesto transformado fue 0,546. Esto sugiere información compartida y '
          'un posible efecto del crecimiento del historial. Los coeficientes y las importancias se '
          'interpretan como asociaciones condicionadas al modelo.'),
        p('La imputación por mediana limita la influencia de valores extremos e incluye un indicador '
          'de ausencia cuando corresponde. Los valores categóricos ausentes tienen su propia categoría '
          'o quedan representados por listas vacías. El codificador aprende en ajuste y admite '
          'categorías nuevas. Con C = 0,1, el escalado estándar obtuvo 0,600 de F1 macro interno '
          'y el escalado robusto 0,591. Esta comparación mantiene fijo C.'),
        PageBreak(),
        p('3. ' + sections[2], 'title'),
        p('3.1 Familias y protocolo de selección', 'sub'),
        p('La logística aporta una referencia lineal interpretable. SVM RBF y árbol permiten relaciones '
          'no lineales. Random Forest agrega árboles mediante bagging. Gradient Boosting y AdaBoost '
          'incorporan estimadores de forma secuencial. Como controles se incluyeron la clase mayoritaria '
          'y, en el diagnóstico, una logística con solo presupuesto.'),
        p('Se implementaron cinco pliegues temporales internos, con validaciones de 2017 a 2021. '
          'La búsqueda ajustó regularización de logística, C y gamma de SVM, profundidad y mínimo '
          'de hojas de los árboles y parámetros de los ensambles. El diagnóstico adicional amplió '
          'la comparación de Random Forest mediante el número de árboles y de Gradient Boosting '
          'mediante la tasa de aprendizaje.'),
        *table('Tabla 3. Comparación en desarrollo y validación temporal', [
            ['Modelo', 'F1 macro CV', 'Desv. CV', 'F1 macro 2022'],
            *[[labels[key], dec(scores[key]['cv_f1_macro']), dec(scores[key]['cv_std']),
               dec(scores[key]['validation_2022']['f1_macro'])] for key in labels],
        ], [206, 85, 75, 102]),
        p('3.2 Modelo final', 'sub'),
        p(f'El árbol se eligió en 2022 con F1 macro de '
          f'{dec(validation["winner_validation"]["f1_macro"])}. Usa profundidad máxima 6, mínimo '
          f'de 15 observaciones por hoja y umbral {dec(validation["chosen_threshold"])}. AdaBoost '
          'lideró los pliegues internos y quedó por debajo del árbol en 2022. El árbol se congeló '
          'antes de evaluar la prueba.'),
        p('3.3 Efecto de la complejidad y costo de búsqueda', 'sub'),
        *table('Tabla 3b. Contrastes controlados en los pliegues internos', [
            ['Modelo', 'Parámetro modificado con los demás fijos', 'F1 macro CV'],
            ['Árbol', 'Profundidad 3, 6 y 10 con mínimo de 15 por hoja', '0,569 / 0,600 / 0,588'],
            ['SVM RBF', 'C de 0,25, 1 y 4 con gamma = scale', '0,527 / 0,555 / 0,586'],
            ['Random Forest', '60 y 120 árboles con profundidad 10 y mínimo de 3 por hoja', '0,605 / 0,607'],
            ['Random Forest', 'Profundidad 5 y 10 con 120 árboles y mínimo de 3 por hoja', '0,581 / 0,607'],
            ['Gradient Boosting', 'Tasa 0,05 y 0,10 con 120 árboles de profundidad 2', '0,581 / 0,601'],
            ['AdaBoost', '50 y 100 estimadores con tasa 1', '0,620 / 0,609'],
        ], [106, 253, 109]),
        PageBreak(),
        p('4. ' + sections[3], 'title'),
        p('4.1 Resultado en prueba reservada', 'sub'),
        *table('Tabla 4. Métricas de prueba en 214 películas de 2023 y 2024', [
            ['Métrica', 'Árbol de decisión', 'Regla de clase mayoritaria'],
            *[[name, dec(m[key]), dec(baseline[key])] for name, key in [
                ('F1 macro', 'f1_macro'), ('Exactitud balanceada', 'balanced_accuracy'),
                ('ROC-AUC', 'auc_roc'), ('Brier, menor es mejor', 'brier')]],
        ], [167, 141, 160]),
        figure(FINAL / 'prueba_temporal.png', 'Figura 2. Matriz de confusión y curva ROC del conjunto reservado.', 200),
        p(f'La matriz muestra {m["confusion"][0][0]} negativos correctos, {m["confusion"][0][1]} '
          f'falsos positivos, {m["confusion"][1][0]} falsos negativos y {m["confusion"][1][1]} '
          'positivos correctos. Se detectó al 43,8 % de las películas que alcanzaron la meta '
          'y acertó el 55,3 % de las predicciones positivas. El Brier del árbol fue mayor que el '
          'de la línea base. La salida se interpreta como puntaje de clasificación.'),
        p(f'El intervalo bootstrap estratificado del 95 % del F1 macro fue '
          f'[{dec(test["ci"]["model_f1_macro"][0])}, {dec(test["ci"]["model_f1_macro"][1])}]. '
          f'La diferencia frente a la mayoría fue {dec(m["f1_macro"] - baseline["f1_macro"])} '
          f'con intervalo pareado [{dec(test["ci"]["delta_vs_majority"][0])}, '
          f'{dec(test["ci"]["delta_vs_majority"][1])}], condicionado a esta muestra.'),
        p('4.2 Resultado frente al criterio de éxito', 'sub'),
        p('El límite inferior de la mejora fue positivo y se cumplió el criterio de la sección 1. '
          'La regla de mayoría no recuperó ningún positivo. El árbol recuperó 42, a cambio de 34 '
          'falsas alertas. Una falsa alerta puede dedicar tiempo de revisión a un título que quedó '
          'por debajo de la meta. Un falso negativo puede excluir un título que sí la alcanzó. '
          'El poder de detección del modelo limita su uso como filtro excluyente.'),
        PageBreak(),
        p('5. ' + sections[4], 'title'),
        p('5.1 Generalización y estabilidad', 'sub'),
        figure(DEV / 'comparacion_ensambles.png',
               'Figura 3. Estabilidad por pliegue y curvas con validación fija en 2022.', 215),
        p('El desempeño cambia entre años y algunos ensambles retroceden en 2022 al ampliar '
          'el período de ajuste. Las curvas mezclan tamaño y composición temporal. El árbol cae '
          'de 0,700 en validación a 0,572 en prueba. La caída es compatible con cambio de distribución '
          'y con optimismo de selección en una validación de 75 casos.'),
        p('5.2 Supuestos y sensibilidad', 'sub'),
    ]
    comparisons = [
        ('arbol','solo_presupuesto'), ('logistica_curvatura','logistica'),
        ('random_forest','gradient_boosting'), ('random_forest','adaboost'),
    ]
    story += [
        *table('Tabla 5. Diferencias en F1 macro de 2022 e intervalos pareados del 95 %', [
            ['Contraste', 'Diferencia', 'Intervalo'],
            *[[labels[a] + ' frente a ' + labels[b], dec(paired[a,b]['delta_f1_macro']),
               '[' + ', '.join(dec(value) for value in paired[a,b]['paired_stratified_bootstrap_95']) + ']']
              for a,b in comparisons],
        ], [275, 83, 110]),
        p('La curvatura conjunta de presupuesto y duración redujo el desempeño de la logística '
          'en 2022. Este contraste informa utilidad predictiva y deja abierta la adecuación del '
          'logit para cada regresor. Entre validación y entrenamiento, 70 de 75 fichas compartieron '
          'al menos un integrante del elenco y 31 un director. El solapamiento sugiere dependencia '
          'potencial y los intervalos no ajustan por esas agrupaciones ni por comparaciones múltiples.'),
        p('5.3 Brechas de ajuste y comparación de ensambles', 'sub'),
        p(f'SVM obtuvo {dec(scores["svm_rbf"]["cv_train_f1_macro"])} en ajuste y '
          f'{dec(scores["svm_rbf"]["cv_f1_macro"])} en validación interna. Para el árbol fueron '
          f'{dec(scores["arbol"]["cv_train_f1_macro"])} y {dec(scores["arbol"]["cv_f1_macro"])}. '
          'La brecha de SVM es compatible con sobreajuste. En el árbol la brecha es menor y '
          f'el F1 interno moderado deja margen de mejora. Las búsquedas y reajustes tomaron '
          f'{scores["arbol"]["fit_seconds"]:.1f} s para el árbol y {scores["svm_rbf"]["fit_seconds"]:.1f} s '
          'para SVM en esta ejecución, con rejillas distintas. Random Forest superó a AdaBoost en '
          'la validación de 2022 y el intervalo del contraste con Gradient Boosting incluyó cero. '
          'La ventaja observada depende del período y del contraste.'),
        PageBreak(),
        p('5.4 Interpretación del modelo lineal y de las variables', 'sub'),
        *table('Tabla 5b. Coeficientes de la logística en desarrollo', [
            ['Variable', 'Coeficiente', 'Razón de momios', 'Lectura condicional'],
            *[[label, dec(coefficients.loc[key, 'coefficient']),
               dec(coefficients.loc[key, 'odds_ratio_per_transformed_unit']), explanation]
              for key, label, explanation in [
                  ('num__runtime_minutes', 'Duración', 'Cambio por una unidad de la variable estandarizada.'),
                  ('num__log_budget', 'Log del presupuesto', 'Asociación pequeña en este ajuste multivariable.'),
                  ('num__country_count', 'Número de países', 'Asociación negativa por unidad estandarizada.'),
                  ('genre__genre_Drama', 'Género drama', 'Cambio al activar el indicador de drama.')]],
        ], [113, 77, 95, 183]),
        p('La razón de momios multiplica la razón de probabilidades entre la clase positiva y '
          'la negativa, manteniendo las demás variables fijas. El diagnóstico por año de los '
          'residuos de Pearson muestra una media de −0,290 en 2021 en 40 fichas de entrenamiento. '
          'Es una señal descriptiva de error sistemático dentro de ese año. No identifica su '
          'causa ni valida el supuesto de independencia.'),
        *table('Tabla 5c. Importancias observadas con dos métodos', [
            ['Método y modelo', 'Campo', 'Importancia'],
            *[['Permutación del árbol en 2022', label, dec(permutation.loc[key, 'mean'])]
              for key, label in [('genres', 'Géneros'), ('production_countries', 'Países de producción'),
                                 ('runtime_minutes', 'Duración'), ('cast_ids', 'Elenco')]],
            *[['Reducción de impureza en Random Forest', label, dec(impurity.loc[key, 'impurity_importance'])]
              for key, label in [('num__log_budget', 'Log del presupuesto'), ('num__runtime_minutes', 'Duración'),
                                 ('num__country_count', 'Número de países')]],
        ], [239, 151, 78]),
        p('La permutación mide la pérdida de F1 macro al mezclar un campo en 2022. La impureza '
          'resume las particiones aprendidas en otro modelo y usa otra escala. La duración destaca '
          'en ambos. El presupuesto pesa más en las particiones del bosque que al permutarlo en '
          'el árbol. La correlación con la trayectoria de elenco sugiere probar una ablación '
          'de ese bloque en una futura validación. Los resultados actuales no justifican retirarlo.'),
        PageBreak(),
        p('6. ' + sections[5], 'title'),
        p('6.1 Flujo de inferencia', 'sub'),
        p('Un programa independiente elige fichas de validación y modifica presupuesto o duración '
          'para simular entradas. Envía la ficha por HTTP a un servicio local. El servicio valida '
          'el esquema, carga el pipeline serializado, predice sin reentrenar y registra el evento '
          'en SQLite. El navegador consulta el historial y muestra título, presupuesto, meta, clase, '
          'alertas y latencia. El título es un dato de presentación.'),
        *table('Tabla 6. Casos observables durante la demostración', [
            ['Caso', 'Qué se verifica'],
            ['Flujo normal', 'Envíos aproximadamente cada cinco segundos, predicción e historial con títulos.'],
            ['Faltante o atípico', 'Imputación de duración o alerta por presupuesto fuera del rango de referencia.'],
            ['Ficha inválida', 'Rechazo del presupuesto inválido sin detener el servicio.'],
            ['Pausa y recuperación', 'Pausa simulada y reanudación. La auditoría observó dos envíos casi simultáneos al reanudar.'],
            ['Carga manual', 'Título, fecha y presupuesto obligatorios. El formulario conserva su propio resultado y añade una fila al historial.'],
        ], [144, 324]),
        p('El panel muestra el p95 de procesamiento y señales de posibles cambios en las entradas. '
          'Las cifras de confiabilidad corresponden a la prueba reservada. La demostración no mide '
          'desempeño predictivo porque sus fichas incluyen valores simulados. El p95 se interpreta '
          'como el tiempo por debajo del cual cae aproximadamente el 95 % de los procesamientos '
          'medidos por el servicio. El monitor de entradas emite señales por valores fuera del '
          'rango histórico y no requiere etiquetas nuevas.'),
        p('7. ' + sections[6], 'title'),
        p('La importancia por permutación en validación coloca los géneros, países de producción '
          'y duración entre los campos más informativos para el árbol. La importancia describe '
          'dependencia predictiva del modelo y no efectos causales. La comparación con el modelo '
          'que usa solo presupuesto aporta evidencia de valor adicional en esta muestra.'),
        p('La principal limitación operativa son los 54 falsos negativos. Un uso didáctico permite '
          'mostrar errores y sensibilidad. Para decidir inversiones harían falta datos financieros '
          'más completos, verificación de disponibilidad preestreno y una evaluación prospectiva.'),
        *bullets([
            '<b>Primero, estabilizar la demostración.</b> Corregir la cadencia tras la pausa y medir '
            'intervalos y latencia en un ensayo. Es un cambio corto y verificable localmente.',
            '<b>Después, revisar la cobertura.</b> Registrar cuándo se conocía cada campo y ampliar '
            'la muestra de títulos poco visibles. Requiere una nueva extracción y auditoría financiera.',
            '<b>Antes de ampliar el uso.</b> Definir con los usuarios el costo relativo de ambos '
            'errores, evaluar calibración en un período posterior y seguir el F1 y la sensibilidad '
            'cuando se conozca la taquilla. Mientras tanto, vigilar faltantes y entradas fuera de rango.',
        ]),
        PageBreak(),
        p('8. ' + sections[7], 'title'),
        *bullets([
            '<b>¿Qué predice?</b> Una clase sobre la relación recaudación/presupuesto.',
            '<b>¿Por qué usar F1 macro?</b> Da el mismo peso a cada clase y penaliza un clasificador que sistemáticamente omite una.',
            '<b>¿Por qué dividir por fecha?</b> Simula el uso sobre estrenos posteriores al ajuste.',
            '<b>¿Qué información se reserva?</b> Los estrenos de 2023 y 2024 quedan fuera del ajuste y de la selección.',
            '<b>¿Por qué no usar los votos como predictor?</b> La visibilidad posterior al estreno puede contaminar la predicción y el conteo se usó para el muestreo.',
            '<b>¿Basta el presupuesto?</b> El control obtuvo 0,370 de F1 macro en 2022, frente a 0,700 del árbol.',
            '<b>¿Qué modelo fue más estable?</b> AdaBoost tuvo menor dispersión interna que el árbol, pero su resultado en 2022 fue bajo. La estabilidad depende del período.',
            '<b>¿Superó Random Forest a Boosting?</b> En 2022 superó a AdaBoost en el intervalo pareado. Frente a Gradient Boosting el intervalo incluyó cero.',
            '<b>¿Se puede tomar el puntaje como probabilidad?</b> En prueba el árbol tuvo Brier peor que la mayoría. El puntaje sirve para clasificar con el umbral definido.',
            '<b>¿Cuál fue el error más frecuente?</b> El modelo dejó fuera 54 de los 96 casos positivos.',
            '<b>¿Qué significa un aviso en el panel?</b> Señala un rechazo, un faltante o una entrada atípica según el mensaje mostrado.',
            '<b>¿Qué ampliaría el alcance?</b> Datos financieros fechados, mayor cobertura de películas poco visibles y una nueva prueba temporal definida de antemano.',
        ]),
        p('9. ' + sections[8], 'title'),
        p('En la muestra reservada, el árbol de decisión mejoró el F1 macro frente a la regla de '
          'mayoría. La caída respecto a 2022 y la baja recuperación de positivos limitan su uso '
          'como predictor comercial. El valor del proyecto es combinar una muestra propia, una '
          'evaluación temporal y una aplicación que hace visibles las clases, los errores y las alertas.'),
        PageBreak(),
        p('10. ' + sections[9], 'title'),
        p('10.1 Reproducibilidad y evidencias', 'sub'),
        p('Ejecutar desde la raíz del proyecto en Windows. La extracción en línea requiere acceso '
          'a TMDb. Con la caché disponible puede ensamblarse la muestra sin nuevas solicitudes. '
          'Para repetir el entrenamiento y la prueba, usar una carpeta de salida nueva si ya existe una evaluación.'),
        p(r'.\generar_dataset_tmdb.cmd --coverage', 'code'),
        p('python build_movies_dataset.py --coverage --assemble-only', 'code'),
        p("$datos = 'datos_actualizados/ruta_a/cobertura/tmdb/peliculas_elegibles.csv'", 'code'),
        p('python entrenar.py --data $datos --out resultados/ruta_a_v1', 'code'),
        p('python entrenar.py --data $datos --out resultados/ruta_a_v1 --evaluate-test', 'code'),
        p('python evaluar_tecnica.py', 'code'),
        p('python documentacion/generar_informes.py', 'code'),
        p(r'.\abrir_demo_local.cmd', 'code'),
        p('La aplicación final se abre en 127.0.0.1:8051. El conjunto evaluado se identifica mediante '
          f'SHA-256 <font name="Courier" size="8">{test["dataset_sha256"]}</font>. '
          'La evidencia de calidad queda en calidad.json. validacion.json y prueba.json contienen '
          'los resultados finales. evaluacion.json y las tablas CV contienen el análisis de desarrollo.'),
        *table('Tabla 7. Versiones registradas en el entrenamiento final', [
            ['Paquete', 'Versión'], *[[key.replace('_', '-'), value]
                                      for key, value in validation['versions'].items()],
        ], [282, 186]),
        p('10.2 Declaración de asistencia con IA', 'sub'),
        p('Se utilizó asistencia de IA para estructurar y redactar el informe con base en los '
          'archivos del proyecto y el formato compartido. Las cifras se extraen de los respaldos '
          'de ejecución. La interpretación debe revisarse antes de la defensa.'),
        p('10.3 Referencias', 'sub'),
        *bullets([
            'The Movie Database. Documentación de la API, descubrimiento de películas. https://developer.themoviedb.org/reference/discover-movie',
            'FinalML. Repositorio y evidencias del proyecto integrador. https://github.com/D4ri4na/FinalML',
            'Universidad Católica Boliviana. Rúbrica del proyecto integrador de ISW-222 Machine Learning, Ruta A.',
        ]),
        PageBreak(),
        p('11. ' + sections[10], 'title'),
        p('11.1 Rúbrica técnica de la Ruta A', 'sub'),
        *table('Tabla A1. Trazabilidad de los criterios técnicos', [
            ['Subcomponente', 'Sección', 'Evidencia o alcance'],
            ['Contexto y objetivos medibles', '1.1', 'Regla de mayoría, F1 macro y criterio para interpretar la ventaja.'],
            ['Variables y objetivo', '1.2, 2.1', 'Fórmula de la clase, tipo, unidad, relevancia y alcance de cada entrada.'],
            ['Exploración del dataset', '2', 'Cobertura, faltantes, atípicos, correlaciones y distribución del presupuesto.'],
            ['Preprocesamiento y limpieza', '2.2', 'Separación temporal, imputación, codificación y contraste de escalados.'],
            ['Supuestos', '5.2, 5.4', 'Curvatura, residuos y solapamiento. Independencia y validez preestreno siguen abiertas.'],
            ['Modelo lineal y ajuste', '3.1, 3.3', 'Logística con búsqueda de regularización y validación cruzada temporal.'],
            ['Coeficientes y métricas del lineal', '3, 5.4', 'F1 macro, coeficientes y razón de momios por variable transformada.'],
            ['Modelo no lineal y ajuste', '3.1-3.3', 'Árbol y SVM RBF. Variación de profundidad y de regularización.'],
            ['Búsqueda de hiperparámetros', '3.3', 'Contrastes con otros parámetros fijos. Rejillas completas en los CSV de CV.'],
            ['Bagging e importancia', '3.3, 5.4', 'Configuraciones de Random Forest y comparación descriptiva de importancias.'],
            ['Boosting y comparación con Bagging', '3.3, 5.1-5.3', 'AdaBoost y Gradient Boosting, contrastes pareados y estabilidad por período.'],
            ['Métricas y elección final', '3.2, 4', 'Selección en 2022 y prueba reservada con intervalos, clase mayoritaria y errores.'],
            ['Diagnóstico de ajuste', '5.1, 5.3', 'Curvas con validación fija, brechas por modelo y contraste de profundidades.'],
            ['Síntesis, límites y aplicación', '7, 9', 'Criterio de éxito, sesgos de muestra y mejoras ordenadas por prioridad.'],
        ], [153, 66, 249]),
        PageBreak(),
        p('11.2 Rúbrica de presentación y aplicación', 'sub'),
        *table('Tabla A2. Evidencia comprobada y actividades pendientes', [
            ['Subcomponente', 'Sección', 'Evidencia o alcance'],
            ['Resumen ejecutivo', 'Resumen', 'Resumen independiente de una página con problema, enfoque, resultados y recomendación.'],
            ['Comunicación no técnica', 'Resumen, 4.2', 'Aciertos, falsas alertas y casos que el modelo omite, con una referencia sencilla.'],
            ['Recomendaciones y monitoreo', '7, 9', 'Orden de trabajo, límites de uso, seguimiento de entradas y evaluación posterior.'],
            ['Generador independiente', '6', 'Envíos cada cinco segundos en flujo normal con casos faltantes, atípicos y de pausa.'],
            ['Integración del pipeline', '6.1', 'Servicio HTTP local, validación del esquema, modelo serializado y ficha del evento en SQLite.'],
            ['Tiempo real y robustez', '6', 'Latencia, rechazo, alerta y recuperación observada. Revisar los envíos inmediatamente posteriores a la pausa.'],
            ['Interfaz y visualización', '6', 'Actualización automática, historial, títulos, indicadores y carga manual.'],
            ['Organización y tiempo de exposición', '8', 'Secuencia preparada para la defensa. Cronometraje y exposición del equipo pendientes.'],
            ['Demostración en vivo', '6, 10', 'Existe evidencia de la revisión local. La defensa requiere ejecutar y explicar el flujo ante el docente.'],
            ['Dominio y preguntas', '8', 'Preguntas de preparación. El dominio se verifica con las respuestas del equipo.'],
        ], [153, 66, 249]),
        p('11.3 Verificación antes de entregar', 'sub'),
        *bullets([
            '<b>Respaldos.</b> Incluir el generador, la aplicación, el pipeline y la evidencia de calidad, '
            'validación y prueba asociada a la huella indicada en la sección 10.',
            '<b>Defensa.</b> Explicar problema, selección del modelo, resultados y demo. Ensayar un '
            'envío normal, un dato atípico, una pausa con recuperación y una ficha manual.',
            '<b>Materiales.</b> Alinear diapositivas y notebook con el árbol final. Las copias existentes '
            'todavía muestran la corrida exploratoria.',
        ]),
    ]
    return story


def main():
    validation, test = read(FINAL, 'validacion.json'), read(FINAL, 'prueba.json')
    development, quality = read(DEV, 'evaluacion.json'), read(DATA, 'calidad.json')
    if (test['exploratory'] or validation['winner'] != test['model']
            or len({a['dataset_sha256'] for a in (validation, test, development)}) != 1):
        raise ValueError('La documentación requiere evidencias finales de la misma muestra.')
    OUT.mkdir(parents=True, exist_ok=True)
    save('Informe_tecnico_peliculas.pdf', 'Clasificación del desempeño comercial de películas',
         technical(validation, test, development, quality))
    executive = [
        p('UNIVERSIDAD CATÓLICA BOLIVIANA «SAN PABLO»', 'institution'),
        p('ISW-222 Machine Learning · Proyecto integrador · Ruta A', 'cover_meta'),
        p('Clasificación del desempeño comercial de películas', 'cover_sub'),
        *executive_section(validation, test, quality),
        *table('Particiones y evidencias', [
            ['Entrenamiento 2015-2021', 'Validación 2022', 'Prueba 2023-2024'],
            [count(validation['training_rows']), count(validation['validation_rows']), count(test['metrics']['n'])],
        ], [174, 134, 160]),
        p('<b>Fuente.</b> Extracción propia de la API de TMDb. La aplicación local usa un flujo '
          'simulado y la evaluación del desempeño usa películas reservadas.'),
    ]
    save('Resumen_ejecutivo_peliculas.pdf', 'Resumen ejecutivo de FinalML', executive)


if __name__ == '__main__':
    main()
