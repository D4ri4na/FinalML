from pathlib import Path
import hashlib
import re
from zipfile import ZipFile

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor

folder = Path('output/word')
source = folder / 'Informe_tecnico_peliculas_editable.docx'
target = folder / 'Informe_tecnico_peliculas_compacto.docx'
doc = Document(source)
paragraphs = doc.paragraphs
heading_styles = {'Heading 1', 'Heading 2'}
index_position = next(i for i, p in enumerate(paragraphs) if p.style.name == 'Heading 1' and p.text.strip() in ('Contenido', 'Índice'))
first_section = next(i for i in range(index_position + 1, len(paragraphs)) if paragraphs[i].style.name == 'Heading 1')
index_title = paragraphs[index_position]
executive = next(p for p in paragraphs[:index_position] if p.text.strip() == 'Resumen ejecutivo')
targets = [executive, *[p for p in paragraphs[first_section:] if p.style.name == 'Heading 1']]
old_index = {p._p for p in paragraphs[index_position:first_section]}

def body_contents(document, omit):
    return [tuple(p._p.xpath('.//w:t/text()')) for p in document.paragraphs if p._p not in omit]

def tables_contents(document):
    return [[[cell.text for cell in row.cells] for row in table.rows] for table in document.tables]

def media_hashes(path):
    with ZipFile(path) as archive:
        return sorted(hashlib.sha256(archive.read(name)).hexdigest()
                      for name in archive.namelist() if name.startswith('word/media/'))

original_text = body_contents(doc, old_index)
original_tables = tables_contents(doc)
for p in paragraphs[index_position + 1:first_section]:
    p._element.getparent().remove(p._element)
if index_title.runs:
    index_title.runs[0].text = 'Índice'
    for run in index_title.runs[1:]:
        run.text = ''
else:
    index_title.add_run('Índice')

styles = doc.styles
style = styles.add_style('Entrada del índice FinalML', WD_STYLE_TYPE.PARAGRAPH)
style.base_style = styles['Normal']
style.font.name = 'Arial'
style.font.size = Pt(10)
style.font.color.rgb = RGBColor.from_string('1F4E79')
style.paragraph_format.space_after = Pt(2)
style.paragraph_format.space_before = Pt(0)
style.paragraph_format.line_spacing = Pt(12)
style.paragraph_format.keep_with_next = False

pattern = re.compile(r'^(\d+)\.\s+(.+)$')
existing_ids = [int(el.get(qn('w:id'))) for el in doc.element.xpath('.//w:bookmarkStart')]
max_id = max(existing_ids, default=0)

def bookmark(p, name, number):
    start = OxmlElement('w:bookmarkStart')
    start.set(qn('w:id'), str(number))
    start.set(qn('w:name'), name)
    end = OxmlElement('w:bookmarkEnd')
    end.set(qn('w:id'), str(number))
    p._p.insert(1 if p._p.pPr is not None else 0, start)
    p._p.append(end)

def linked_entry(p, label, name):
    link = OxmlElement('w:hyperlink')
    link.set(qn('w:anchor'), name)
    run = OxmlElement('w:r')
    props = OxmlElement('w:rPr')
    color = OxmlElement('w:color')
    color.set(qn('w:val'), '1F4E79')
    props.append(color)
    run.append(props)
    text = OxmlElement('w:t')
    text.text = label
    run.append(text)
    link.append(run)
    p._p.append(link)

expected = {}
for number, p in enumerate(targets, 1):
    label = p.text.strip()
    match = pattern.match(label)
    key = 'FinalML_Seccion_' + (match.group(1) if match else 'Resumen')
    bookmark(p, key, max_id + number)
    entry = paragraphs[first_section].insert_paragraph_before(style=style)
    linked_entry(entry, label, key)
    expected[key] = label

for p in paragraphs:
    if p is executive:
        continue
    if p.paragraph_format.page_break_before:
        p.paragraph_format.page_break_before = False
    if p.style.name in heading_styles:
        p.paragraph_format.keep_with_next = True

for style_name, before, after in [
    ('Heading 1', 8, 4), ('Heading 2', 5, 3), ('Normal', 0, 4), ('List Bullet', 0, 3),
    ('Caption', 4, 3), ('FinalML figure', 0, 4), ('FinalML code', 0, 2),
]:
    fmt = styles[style_name].paragraph_format
    fmt.space_before = Pt(before)
    fmt.space_after = Pt(after)

for i, table in enumerate(doc.tables):
    if i == 0:
        continue
    for margin in table._tbl.tblPr.xpath('./w:tblCellMar/w:top | ./w:tblCellMar/w:bottom'):
        margin.set(qn('w:w'), '48')

doc.save(target)
check = Document(target)
found_index = {p._p for p in check.paragraphs
               if p.text == 'Índice' or p.style.name == 'Entrada del índice FinalML'}
assert body_contents(check, found_index) == original_text
assert tables_contents(check) == original_tables
assert media_hashes(target) == media_hashes(source)
bookmarked = {el.get(qn('w:name')): ''.join(el.getparent().xpath('./w:r/w:t/text()')).strip()
              for el in check.element.xpath('.//w:bookmarkStart')}
hyperlinks = {el.get(qn('w:anchor')): ''.join(el.xpath('./w:r/w:t/text()'))
              for el in check.element.xpath('.//w:hyperlink') if el.get(qn('w:anchor')) in expected}
assert hyperlinks == expected and all(bookmarked[k] == v for k, v in expected.items())
pages = [p.text for p in check.paragraphs if p.paragraph_format.page_break_before]
assert pages == ['Resumen ejecutivo']
print(f'{len(hyperlinks)} enlaces del índice, {len(check.tables)} tablas y {len(check.inline_shapes)} figuras.')
print('Contenido textual y medios verificados. Se conservó solo el salto después de la portada.')
print(target.resolve())
