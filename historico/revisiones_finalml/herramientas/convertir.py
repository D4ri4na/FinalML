import sys
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, Spacer, Table

root = Path.cwd()
sys.path.insert(0, str(root))
from documentacion import generar_informes as src


def xml(tag, parent, **attrs):
    item = OxmlElement('w:' + tag)
    for key, value in attrs.items():
        item.set(qn('w:' + key), str(value))
    parent.append(item)
    return item


def rgb(value):
    return RGBColor.from_string(value.lstrip('#'))


class Runs(HTMLParser):
    def __init__(self, paragraph):
        super().__init__(convert_charrefs=True)
        self.paragraph = paragraph
        self.bold = self.italic = 0
        self.fonts = []

    def handle_starttag(self, tag, attrs):
        if tag == 'b':
            self.bold += 1
        if tag == 'i':
            self.italic += 1
        if tag == 'br':
            self.paragraph.add_run().add_break()
        if tag == 'font':
            self.fonts.append(dict(attrs))

    def handle_endtag(self, tag):
        if tag == 'b':
            self.bold -= 1
        if tag == 'i':
            self.italic -= 1
        if tag == 'font' and self.fonts:
            self.fonts.pop()

    def handle_data(self, text):
        run = self.paragraph.add_run(text)
        if self.bold:
            run.bold = True
        if self.italic:
            run.italic = True
        if self.fonts:
            f = self.fonts[-1]
            if 'name' in f:
                run.font.name = f['name']
            if 'size' in f:
                run.font.size = Pt(float(f['size']))


style_names = {'title':'Heading 1','sub':'Heading 2','cover_title':'Title',
               'body':'Normal','bullet':'List Bullet','caption':'Caption'}
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Pt(612), Pt(792)
sec.left_margin = sec.right_margin = Pt(72)
sec.top_margin, sec.bottom_margin = Pt(55), Pt(57)
sec.header_distance, sec.footer_distance = Pt(30), Pt(31)
doc.core_properties.title = 'Clasificación del desempeño comercial de películas'
doc.core_properties.author = 'Dariana Pol Aramayo'
doc.core_properties.subject = 'ISW-222 Machine Learning - Proyecto integrador, Ruta A'
for key, spec in src.styles.items():
    name = style_names.setdefault(key, 'FinalML ' + key)
    style = doc.styles[name] if name in doc.styles else doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
    style.font.name = 'Courier New' if key == 'code' else 'Arial'
    style.font.size = Pt(spec.fontSize)
    style.font.bold = spec.fontName.endswith('-Bold')
    style.font.color.rgb = rgb(spec.textColor.hexval()[2:])
    fmt = style.paragraph_format
    fmt.space_before = Pt(spec.spaceBefore)
    fmt.space_after = Pt(spec.spaceAfter)
    fmt.line_spacing = Pt(spec.leading)
    fmt.keep_with_next = bool(getattr(spec, 'keepWithNext', False))
    fmt.widow_control = True
    if spec.alignment == src.TA_CENTER:
        fmt.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for border in style.element.xpath('./w:pPr/w:pBdr'):
        border.getparent().remove(border)

for para, value in [(sec.header.paragraphs[0], 'Desempeño comercial de películas · ISW-222 Machine Learning'),
                    (sec.footer.paragraphs[0], 'Machine Learning | Proyecto integrador · Ruta A · Página ')]:
    para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = para.add_run(value)
    run.font.name = 'Arial'
    run.font.size = Pt(8)
    run.font.color.rgb = rgb('595959')
field = xml('fldSimple', sec.footer.paragraphs[0]._p, instr='PAGE')
xml('t', xml('r', field)).text = '1'

def set_para(target, value):
    target.style = style_names[value.style.name]
    Runs(target).feed(value.text)


next_page = False

def add(item):
    global next_page
    if isinstance(item, PageBreak):
        next_page = True
    elif isinstance(item, Spacer):
        if item.height >= 10:
            space = doc.add_paragraph()
            space.paragraph_format.space_after = Pt(0)
            space.paragraph_format.line_spacing = Pt(max(1, item.height - 1))
            space.add_run(' ').font.size = Pt(1)
    elif isinstance(item, Paragraph):
        p = doc.add_paragraph()
        set_para(p, item)
        if next_page:
            p.paragraph_format.page_break_before = True
            next_page = False
    elif isinstance(item, KeepTogether):
        for piece in item._content:
            add(piece)
    elif isinstance(item, Image):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(item.filename), width=Pt(item.drawWidth), height=Pt(item.drawHeight))
    elif isinstance(item, Table):
        body = item._cellvalues
        table = doc.add_table(rows=len(body), cols=len(body[0]))
        table.style = 'Table Grid'
        table.autofit = False
        props = table._tbl.tblPr
        borders = xml('tblBorders', props)
        for edge in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
            xml(edge, borders, val='single', sz=4, color='AFBED0')
        margin = xml('tblCellMar', props)
        for edge, value in [('top', 60), ('bottom', 60), ('left', 110), ('right', 110)]:
            xml(edge, margin, w=value, type='dxa')
        for column, width in zip(table.columns, item._argW):
            column.width = Pt(width)
        if item.repeatRows:
            xml('tblHeader', table.rows[0]._tr.get_or_add_trPr())
        for i, values in enumerate(body):
            row = table.rows[i]
            xml('cantSplit', row._tr.get_or_add_trPr())
            for j, source in enumerate(values):
                cell = row.cells[j]
                cell.width = Pt(item._argW[j])
                color = '1F4E79' if source.style.name == 'head_cell' else ('F3F6FA' if i % 2 == 0 else 'FFFFFF')
                xml('shd', cell._tc.get_or_add_tcPr(), fill=color)
                cp = cell.paragraphs[0]
                set_para(cp, source)
                if item.repeatRows and i == 0:
                    cp.paragraph_format.keep_with_next = True
    else:
        raise ValueError(type(item))


def annexes(validation, test, development, quality):
    def section(number, title, intro, caption, rows, widths, note):
        return [PageBreak(), src.p(f'11.{number} {title}', 'sub'), src.p(intro),
                *src.table(caption, rows, widths), src.p(note)]

    scores = development['models']
    profile = pd.read_csv(src.DEV / 'perfil_por_anio.csv')
    folds = pd.read_csv(src.DEV / 'metricas_por_pliegue.csv')
    routes = [('arbol','Árbol'), ('logistica','Logística'), ('svm_rbf','SVM RBF'), ('random_forest','Random Forest'),
              ('gradient_boosting','Gradient Boosting'), ('adaboost','AdaBoost'),
              ('logistica_curvatura','Logística con curvatura'), ('solo_presupuesto','Solo presupuesto')]
    quality_rows = [['Año', 'Rango de votos', 'Candidatos', 'Utilizables', 'Proporción']]
    for group, row in quality['coverage_by_stratum'].items():
        year, votes = group.split(':',1)
        if int(year) >= 2022:
            quality_rows.append([year, votes, src.count(row['candidatos']), src.count(row['utilizables']),
                                 src.pct(row['utilizables']/row['candidatos'])])
    blocks = section(4, 'Cobertura por estrato de recolección',
        'La selección reciente se hizo con cuotas por año y por franja de votos. La tabla permite verificar qué estratos aportaron fichas a la evaluación.',
        'Tabla A3. Registros utilizables por año y franja',
        quality_rows, [78, 112, 90, 90, 98],
        'La proporción divide fichas utilizables entre candidatos del mismo estrato. Los estratos visibles aportan más fichas con datos financieros. Los votos se usaron en el muestreo.')
    blocks += section(5, 'Perfil por año del desarrollo',
        'Se listan los años usados en entrenamiento y validación. El presupuesto se muestra en USD nominales y la duración en minutos.',
        'Tabla A4. Cobertura, proporción positiva y medianas',
        [['Año', 'Películas', 'Clase 1', 'Presupuesto mediano (USD)', 'Duración mediana (min)'],
         *[[int(row.year), int(row.n), src.pct(row.class_1_rate), src.count(int(row.median_budget_usd)),
            f'{row.median_runtime_minutes:g}'.replace('.', ',')] for row in profile.itertuples()]],
        [56, 76, 74, 140, 122],
        'Variaciones en tamaño, composición y presupuesto aconsejan comparar por fecha. Los importes conservan la unidad de la fuente y quedan sujetos a actualizaciones de TMDb.')
    blocks += section(6, 'Configuraciones del diagnóstico de desarrollo',
        'La siguiente tabla registra los mejores parámetros de cada búsqueda temporal ampliada. Las rejillas completas se conservan en las tablas CV del proyecto.',
        'Tabla A5. Parámetros seleccionados y costo observado',
        [['Modelo', 'Parámetros de la búsqueda ganadora', 'Segundos'],
         *[[title, ', '.join(k.replace('model__','').replace('prep__num__','') + ' = ' + v
                             for k,v in scores[key]['parameters'].items()),
            f'{scores[key]["fit_seconds"]:.1f}'.replace('.', ',')] for key,title in routes]],
        [142, 257, 69],
        'El costo registra búsqueda y reajuste en esta ejecución. Las familias usan rejillas distintas y estas cifras dependen del entorno.')
    years = sorted(folds.year.unique())
    blocks += section(7, 'Resultados por pliegue temporal',
        'Cada columna muestra el F1 macro del período de validación indicado. Cada pliegue se ajustó con registros anteriores al período que evalúa.',
        'Tabla A6. F1 macro por año de validación interna',
        [['Modelo', *years],
         *[[title, *[src.dec(folds.loc[(folds.model==key)&(folds.year==y),'f1_validation'].iloc[0]) for y in years]]
           for key,title in routes]],
        [148,64,64,64,64,64],
        'Los pliegues reutilizan parte del historial de entrenamiento y sus puntajes deben leerse como evidencia temporal dependiente.')
    blocks += section(8, 'Métricas de la validación de 2022 por modelo',
        'La validación de 2022 orientó la selección. Esta tabla reúne métricas que responden a distintas preguntas sobre separación de clases y detección de positivos.',
        'Tabla A7. Comparación sobre las 75 fichas de 2022',
        [['Modelo', 'F1 macro', 'Exactitud balanceada', 'ROC-AUC', 'Sensibilidad clase 1'],
         *[[title, src.dec(m['f1_macro']), src.dec(m['balanced_accuracy']), src.dec(m['auc_roc']),
            src.pct(m['by_class']['1']['recall'])]
           for key,title in routes for m in [scores[key]['validation_2022']]]],
        [141,70,94,67,96],
        'Un F1 macro alto no implica que el puntaje sea una probabilidad bien calibrada. La prueba de 2023 y 2024 permanece reservada para el árbol elegido.')
    tm = test['metrics']
    blocks += section(9, 'Detalle de la prueba reservada',
        'El árbol final se congeló antes de evaluar estos datos. Las métricas por clase complementan la matriz de confusión y permiten distinguir detección de precisión.',
        'Tabla A8. Métricas del árbol por clase',
        [['Clase real', 'Soporte', 'Precisión', 'Sensibilidad', 'F1'],
         *[[f'Clase {key}', m['support'], src.pct(m['precision']), src.pct(m['recall']), src.dec(m['f1'])]
           for key,m in tm['by_class'].items()]],
        [116,76,90,96,90],
        'La clase 1 acumuló 54 falsos negativos. El resultado orienta la discusión del umbral y del costo de descartar una película que sí alcanzaba la meta.')
    blocks += [*src.table('Tabla A9. Aciertos por año de estreno', [
        ['Año', 'Películas', 'Aciertos', 'Exactitud'],
        *[[year, stats['n'], stats['correct'], src.pct(stats['correct']/stats['n'])]
          for year,stats in test['by_year'].items()],
    ], [102,122,122,122]), src.p('La exactitud anual resume las dos clases juntas. Su función es describir el desempeño en la muestra de cada año.')]
    blocks += section(10, 'Mapa de respaldos para reproducir y verificar',
        'Cada elemento vincula una afirmación del informe con un resultado del proyecto. Las rutas se leen desde la raíz del repositorio.',
        'Tabla A10. Artefactos y función',
        [['Artefacto', 'Verificación'],
         ['datos_actualizados/ruta_a/cobertura/tmdb/calidad.json','Tamaño de muestra, cuotas, exclusiones y cobertura.'],
         ['resultados/ruta_a_v1/validacion.json','Selección en 2022, umbral y huella del dataset.'],
         ['resultados/ruta_a_v1/prueba.json','Evaluación reservada, línea base, matriz e intervalos.'],
         ['resultados/ruta_a_v1/predicciones_prueba.csv','Comparación por película entre clase observada y predicción.'],
         ['resultados/ruta_a_v1/modelo.joblib','Pipeline de inferencia con las transformaciones entrenadas.'],
         ['resultados/evaluacion_tecnica_v1','Cuadrículas, pliegues, coeficientes y análisis de desarrollo.'],
         ['aplicacion/ y abrir_demo_local.cmd','Generador, servicio, interfaz y arranque de la demostración.']],
        [252,216],
        'Para entregar o trasladar el proyecto, comprobar que el respaldo incluya tanto el modelo como los archivos de evidencia citados.')
    blocks += section(11, 'Secuencia de demostración y verificación',
        'Usar como guía durante el ensayo. La aprobación de estos pasos se confirma al ejecutarlos ante el docente.',
        'Tabla A11. Acciones y señales esperadas',
        [['Paso', 'Qué mostrar', 'Qué comprobar'],
         ['Arranque','Servicio y generador en ventanas distintas.','El panel carga el árbol y muestra su versión.'],
         ['Flujo normal','Título, presupuesto y estimación de una ficha simulada.','Aparece una fila nueva en el historial.'],
         ['Faltante o atípico','Un caso con dato ausente o valor fuera de referencia.','Aparece la alerta y el servicio sigue recibiendo fichas.'],
         ['Rechazo','La ficha con presupuesto inválido del escenario.','El rechazo queda registrado y el flujo continúa.'],
         ['Pausa','Interrupción simulada y recuperación del generador.','Comprobar en el ensayo el intervalo entre las primeras fichas tras reanudar.'],
         ['Carga manual','Ingresar una película en el formulario.','El resultado tiene su propia tarjeta y queda en el historial.']],
        [88,186,194],
        'Explicar la cadencia aproximada de cinco segundos durante el flujo normal. Las métricas del informe provienen de películas reservadas y las fichas del generador ilustran el funcionamiento de la aplicación.')
    return blocks


v, t = src.read(src.FINAL, 'validacion.json'), src.read(src.FINAL, 'prueba.json')
dev, q = src.read(src.DEV, 'evaluacion.json'), src.read(src.DATA, 'calidad.json')
assert v['dataset_sha256']==t['dataset_sha256']==dev['dataset_sha256']
story = src.technical(v,t,dev,q) + annexes(v,t,dev,q)
for flowable in story:
    add(flowable)
out = root/'output/word/Informe_tecnico_peliculas_editable.docx'
doc.save(out)
check = Document(out)
assert len(check.tables) >= 17 and len(check.inline_shapes) == 3
assert any('11.11 Secuencia de demostración' in p.text for p in check.paragraphs)
assert not check.settings.element.xpath('./w:documentProtection')
print(out)
print(f'{len(check.paragraphs)} párrafos, {len(check.tables)} tablas, {len(check.inline_shapes)} figuras.')


