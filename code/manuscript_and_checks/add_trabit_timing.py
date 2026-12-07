"""Record the frozen 30-volume TRABIT timing in the manuscript's Table VII."""
from copy import deepcopy
import csv
import json
from statistics import mean
from zipfile import ZipFile, ZIP_DEFLATED

from lxml import etree

from add_msd_comparison import FINAL, N, content, localized, q, rows, set_row, strip_ids


result = FINAL.with_name('SCALE_Medical_Images_MSD_TRABIT_Timing_2026-12-05.docx')
evidence = FINAL.parents[3] / '2026-11-25/trabit/outputs/masklink-a6'
with (evidence / 'full-volumes.csv').open(encoding='utf-8', newline='') as file:
    timings = [row for row in csv.DictReader(file) if row['dataset'] == 'trabit']
published = json.loads((evidence / 'full-summary.json').read_text(encoding='utf-8'))['trabit']
official = json.loads((evidence / 'full-manifest.json').read_text(encoding='utf-8'))['cases']['trabit']
assert len(timings) == len(official) == 30
assert {row['case'] for row in timings} == {str(case) for case in official}
assert all(row['exact'] == 'True' for row in timings)
values = [mean(float(row[key]) for row in timings) for key in ['encode_seconds', 'decode_seconds']]
for value, key in zip(values, ['encode_seconds_per_volume', 'decode_seconds_per_volume']):
    assert abs(value - published[key]) < 1e-9
new_row = ['SCALE, TRABIT', '30 volumes, fixed support', *(f'{value:.2f}' for value in values)]

with ZipFile(FINAL) as source:
    document = etree.fromstring(source.read('word/document.xml'))
    body = document.find(q('body'))
    table = body.findall(q('tbl'))[-1]
    assert content(table.getprevious()).startswith('TABLE VII')
    sample = rows(table)[1]
    assert content(sample) == 'SCALE, TRABIT3 paired volumes24.1820.48'
    row = deepcopy(sample)
    strip_ids(row)
    set_row(row, new_row, {0, 1, 2, 3})
    rows(table)[2].addnext(row)

    note = table.getnext()
    localized(note, 'The first two rows use the same three TRABIT volumes.',
              'The first two rows use the same three TRABIT volumes. The 30-volume SCALE run uses fixed-support packaging and measures codec processing with GPU synchronization. File I/O and final hash checks are excluded from that run.')
    paragraphs = [p for p in body.findall(q('p')) if content(p).startswith('On the matched three-volume TRABIT timing panel')]
    assert len(paragraphs) == 1
    localized(paragraphs[0], 'On MSD, SCALE averaged',
              'Across all 30 TRABIT test volumes with fixed-support packaging, SCALE averaged 33.85 s to encode and 24.91 s to decode. On MSD, SCALE averaged')

    with ZipFile(result, 'w', ZIP_DEFLATED) as output:
        for entry in source.infolist():
            data = (etree.tostring(document, encoding='UTF-8', xml_declaration=True, standalone=True)
                    if entry.filename == 'word/document.xml' else source.read(entry.filename))
            output.writestr(entry, data)

from docx import Document

before, after = Document(FINAL), Document(result)
table_text = lambda table: [[cell.text for cell in row.cells] for row in table.rows]
old_rows, new_rows = table_text(before.tables[-1]), table_text(after.tables[-1])
assert new_rows == old_rows[:3] + [new_row] + old_rows[3:]
assert [table_text(t) for t in before.tables[:-1]] == [table_text(t) for t in after.tables[:-1]]
assert sum(a.text != b.text for a, b in zip(before.paragraphs, after.paragraphs)) == 2
with ZipFile(FINAL) as source, ZipFile(result) as output:
    assert source.namelist() == output.namelist()
    assert all(source.read(n) == output.read(n) for n in source.namelist() if n != 'word/document.xml')
    original = etree.fromstring(source.read('word/document.xml'))
    for query in ('//m:oMath', '//w:fldChar', '//w:instrText', '//w:bookmarkStart', '//w:bookmarkEnd'):
        assert [etree.tostring(x, method='c14n') for x in original.xpath(query, namespaces=N)] == [
            etree.tostring(x, method='c14n') for x in document.xpath(query, namespaces=N)]
print(result)
print(new_row)
