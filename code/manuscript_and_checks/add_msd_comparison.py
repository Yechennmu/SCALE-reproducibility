"""Add the verified MSD comparisons to the integrated manuscript."""
from copy import deepcopy
import csv
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

from lxml import etree
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUT = ROOT / 'outputs'
BASE = OUTPUT / 'SCALE_Medical_Images_Integrated_2026-12-05.docx'
FINAL = OUTPUT / 'SCALE_Medical_Images_MSD_Comparison_2026-12-05.docx'
ASSETS = OUTPUT / 'SCALE_MSD_Comparison_assets'
SUMMARY = HERE / 'msd_jpegxl/summary.json'
PUBLISHED = [
    ('JPEG-LS', '1.3626'), ('JPEG 2000', '1.5259'), ('WebP Lossless', '1.5416'),
    ('HEVC-RExt', '1.0778'), ('BCM-Net (streams)', '1.3044'),
    ('BCM-Net (+ checkpoint)', '1.3470'), ('MM-CLICK (streams)', '1.0769'),
    ('MM-CLICK (+ shared assets)', '1.0877'),
]
MODALITIES = [('T1w', '0.941481'), ('T1gd', '1.077848'), ('T2w', '0.958684'), ('FLAIR', '0.970525')]
REFERENCE = ('N. He, W. Fang, H. Zheng, and Y. Xu, “Causal multi-stream lossless compression of multimodal '
             'volumetric magnetic resonance imaging with explicit physical payload accounting,” Entropy, '
             'vol. 28, no. 11, Art. no. 1232, Nov. 2026, doi: 10.3390/e28111232.')
W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
M = 'http://schemas.openxmlformats.org/officeDocument/2006/math'
N = {'w': W, 'm': M, 'wp': 'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing',
     'a': 'http://schemas.openxmlformats.org/drawingml/2006/main'}
SPACE = '{http://www.w3.org/XML/1998/namespace}space'


def q(name):
    return f'{{{W}}}{name}'


def tag(name, parent=None, **attrs):
    node = etree.Element(q(name)) if parent is None else etree.SubElement(parent, q(name))
    for attr, value in attrs.items():
        node.set(q(attr), str(value))
    return node


def content(el):
    return ''.join(el.xpath('.//w:t/text()', namespaces=N))


def strip_ids(el):
    for node in el.iter():
        for name in list(node.attrib):
            if name.endswith(('}paraId', '}textId')):
                del node.attrib[name]


def rewrite(p, value, bold=None):
    assert not p.xpath('.//w:fldChar|.//w:instrText|.//m:oMath|.//w:bookmarkStart|.//w:hyperlink', namespaces=N)
    props = p.find(q('pPr'))
    style = p.find('w:r/w:rPr', N)
    for node in list(p):
        if node is not props:
            p.remove(node)
    r = tag('r', p)
    if style is not None:
        r.append(deepcopy(style))
    if bold is not None:
        rp = r.find(q('rPr'))
        if rp is None:
            rp = tag('rPr', r)
        for prior in rp.findall(q('b')):
            rp.remove(prior)
        tag('b', rp, val=int(bold))
    for i, line in enumerate(value.split('\n')):
        if i:
            tag('br', r)
        t = tag('t', r)
        t.set(SPACE, 'preserve')
        t.text = line


def localized(p, old, new):
    hits = [t for t in p.iter(q('t')) if old in (t.text or '')]
    assert len(hits) == 1, old
    hits[0].text = hits[0].text.replace(old, new, 1)


def new_paragraph(template, value):
    paragraph = deepcopy(template)
    strip_ids(paragraph)
    rewrite(paragraph, value)
    return paragraph


def rows(table):
    return table.findall(q('tr'))


def cells(row):
    return row.findall(q('tc'))


def set_row(row, values, bold_columns=()):
    assert len(cells(row)) == len(values)
    for i, (cell, value) in enumerate(zip(cells(row), values)):
        ps = cell.findall(q('p'))
        for p in ps[1:]:
            cell.remove(p)
        rewrite(ps[0], value, i in bold_columns)


def set_widths(table, widths):
    grid = table.find(q('tblGrid'))
    for col in list(grid):
        grid.remove(col)
    for width in widths:
        tag('gridCol', grid, w=width)
    width_node = table.find('w:tblPr/w:tblW', N)
    width_node.set(q('w'), str(sum(widths)))
    width_node.set(q('type'), 'dxa')
    for row in rows(table):
        assert len(cells(row)) == len(widths)
        for width, cell in zip(widths, cells(row)):
            cell_width = cell.find('w:tcPr/w:tcW', N)
            cell_width.set(q('w'), str(width))
            cell_width.set(q('type'), 'dxa')


def keep(p, enabled=True):
    props = p.find(q('pPr'))
    if props is None:
        props = tag('pPr')
        p.insert(0, props)
    node = props.find(q('keepNext'))
    if node is None:
        node = tag('keepNext', props)
    node.set(q('val'), str(int(enabled)))


def render_figure(old_image, jxl):
    sys.path.insert(0, str(ROOT / 'work/plotdeps'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Arial','svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
    source = Image.open(io.BytesIO(old_image)).convert('RGB')
    width, top = source.size
    height = 1350
    fig = plt.figure(figsize=(width/600, height/600), dpi=600)
    ax = fig.add_axes([.34,.19,.56,.68])
    items = [('SCALE Collaborative', .968973, 'local'), ('SCALE Independent', .987135, 'local'),
             ('MM-CLICK (streams)', 1.0769, 'source'), ('HEVC-RExt', 1.0778, 'source'),
             ('BCM-Net (streams)', 1.3044, 'source'), ('JPEG-LS', 1.3626, 'source')]
    if jxl:
        items.append(('JPEG XL (matched)', jxl['bpv'], 'matched'))
    items.sort(key=lambda row:row[1])
    colors = {'local':'#AD7C8C','source':'#E4DAD1','matched':'#CEB58E'}
    for i,(name,rate,kind) in enumerate(items):
        ax.barh(i,rate,color=colors[kind],edgecolor='#514847',linewidth=.55,height=.58)
        ax.text(rate+.027,i,f'{rate:.4f}',va='center',fontsize=8)
    ax.set_yticks(range(len(items)),[x[0] for x in items],fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0,max(1.6,max(x[1] for x in items)+.19))
    ax.set_xlabel('Physical stream rate (bits/voxel)',fontsize=8,labelpad=2)
    ax.tick_params(axis='x', labelsize=8, length=2)
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', color='#e6e1dd', linewidth=.5)
    ax.set_axisbelow(True)
    fig.text(.07,.94,'(c) MSD Task01 compression on 266 cases',fontsize=9)
    fig.savefig(ASSETS/'Figure3_panel_c.svg')
    png=io.BytesIO()
    fig.savefig(png,format='png',dpi=600)
    plt.close(fig)
    panel=Image.open(png).convert('RGB')
    assert panel.size == (width,height)
    combined=Image.new('RGB',(width,top+height),'white')
    combined.paste(source,(0,0))
    combined.paste(panel,(0,top))
    assert combined.crop((0,0,width,top)).tobytes()==source.tobytes()
    combined.save(ASSETS/'Figure3_updated.png',dpi=(600,600))
    (ASSETS/'Figure3_original_ab.png').write_bytes(old_image)
    with (ASSETS/'Figure3_panel_c.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f);writer.writerow(['method','bpv','source']);writer.writerows(items)
    return combined.size


def main():
    ASSETS.mkdir(exist_ok=True)
    jxl=json.loads(SUMMARY.read_text(encoding='utf-8')) if SUMMARY.exists() else None
    if jxl:
        assert jxl['cases']==266 and jxl['verified_volumes']==1064 and jxl['voxels']==9499392000 and jxl['libjxl']=='0.11.1'
    with ZipFile(BASE) as source:
        original=etree.fromstring(source.read('word/document.xml'))
        document=deepcopy(original)
        body=document.find(q('body'))
        p=body.findall(q('p'))
        tables=body.findall(q('tbl'))
        assert len(p)==179 and len(tables)==8 and content(p[80]).startswith('TABLE IPhysical')

        main_table=tables[0]
        original_rows=rows(main_table)
        group_template=original_rows[1]
        local=[]
        for row in original_rows[1:8]:
            name,*values,_=[content(c) for c in cells(row)]
            local.append((name,*values,'—'))
        if jxl:
            local[2]=(*local[2][:4],f"{jxl['bpv']:.6f}")
        local[5]=('SCALE Independent',*local[5][1:4],'0.987135')
        local[6]=('SCALE Collaborative',*local[6][1:4],'0.968973')
        set_row(original_rows[0],['Method','BraTS\n500 volumes','IXI\n234 volumes','TRABIT\n30 volumes','MSD\n1,064 volumes'])
        for i, (row, values) in enumerate(zip(original_rows[1:8],local)):
            best={3} if i==5 else {1,2,4} if i==6 else set()
            set_row(row,values,best)
        set_row(original_rows[8],['BD-LVIC [9]','—','—','1.856','—'])
        set_row(original_rows[9],['TCT [33]','—','—','1.91','—'])
        for anchor,label in [(original_rows[1],'Local measurements'),(original_rows[8],'Published results')]:
            group=deepcopy(group_template);strip_ids(group)
            set_row(group,[label,'','','',''],{0})
            for cell in cells(group):
                keep(cell.find(q('p')))
            anchor.addprevious(group)
        for name,rate in PUBLISHED:
            row=deepcopy(group_template);strip_ids(row)
            set_row(row,[name+' [53]','—','—','—',rate])
            main_table.append(row)
        set_widths(main_table,[3200,1540,1540,1540,1540])
        # Keep the enlarged main table together, including the source note.
        for row in rows(main_table):
            for cell in cells(row):
                keep(cell.find(q('p')))
        rewrite(p[80],'TABLE I\nMain lossless compression performance on four MRI datasets (bpv)')
        rewrite(p[81], 'Bold marks the lowest displayed rate per dataset. The [53] rows are from MM-CLICK Table 2 and its note on 266 Task01 cases (1,064 uint16 volumes). Shared assets are included only where indicated. SCALE archive rates are reported separately. Dashes indicate unavailable comparisons.')

        for name,rate in MODALITIES:
            row=deepcopy(rows(tables[1])[-1]);strip_ids(row)
            values=[f'MSD {name}','266',rate,'—','—','—','—']
            if jxl:
                mode={'T1w':'t1','T1gd':'t1ce','T2w':'t2','FLAIR':'flair'}[name]
                seq=jxl['per_sequence'][mode]
                # The aggregate paired savings and wins use the frozen independent SCALE files.
                values[3]=f"{seq['scale_saving_percent']:.2f}"
                values[4]=f"{seq['scale_wins']}/266"
            set_row(row,values,{2})
            tables[1].append(row)
        if jxl:
            rewrite(p[83], 'Percentages compare summed physical bytes within each sequence. Brackets show 95% intervals from 10,000 paired case-level bootstrap resamples where reported. A win is a strictly smaller file. The denominator is the number of matched volumes.')

        rewrite(p[77],'Main Compression Performance')
        jxl_text=''
        if jxl:
            jxl_text=(f" Matched JPEG XL used {jxl['bpv']:.6f} bpv. Independent SCALE saved "
                      f"{jxl['scale_saving_percent']:.2f}% of the total bytes with {jxl['scale_wins']} of 1,064 paired wins.")
        rewrite(p[87],
                'On MSD Task01, the frozen TRABIT checkpoint achieved 0.987135 bpv with independent SCALE. '
                'Collaborative coding reduced the rate to 0.968973 bpv, 10.10% and 10.02% below the published HEVC-RExt '
                'and MM-CLICK stream rates, respectively (Table I). The independent streams used 1,172,147,372 bytes '
                'for 9,499,392,000 voxels. Including the checkpoint alone gave 0.987501 bpv, and including the dedicated '
                'decoder library gave 0.987614 bpv. All 1,064 uint16 volumes passed exact reconstruction. Table II and '
                'Fig. 3 show the contrast-level rates and cohort comparisons.'+jxl_text)
        body.remove(p[87]);p[79].addprevious(p[87])
        rewrite(p[86],'Cross-Sequence Collaborative Compression')
        body.remove(p[86]);p[90].addprevious(p[86])
        for node in [p[88],p[89]]:
            body.remove(node);p[84].addprevious(node)
        rewrite(p[89],
                'Fig. 3. Main compression performance. (a) Matched per-volume byte savings relative to HEVC-RExt for '
                'BraTS and IXI and BCM-Net for TRABIT. Boxes mark quartiles, center lines show medians, and whiskers '
                'span observed extrema. Pooled savings use summed bytes. (b) Rate distributions for the four MSD '
                'contrasts (266 volumes each) with the frozen TRABIT checkpoint. The dotted line marks the pooled '
                '0.987135 bpv rate. (c) MSD stream rates for SCALE and selected published comparators from [53]'
                + (' alongside matched JPEG XL.' if jxl else '.'))
        width,height=render_figure(source.read('word/media/image9.png'),jxl)
        drawing=p[88].find('.//w:drawing',N)
        extent=drawing.find('.//wp:extent',N)
        extent.set('cy',str(round(int(extent.get('cx'))*height/width)))
        drawing.find('.//a:xfrm/a:ext',N).set('cy',extent.get('cy'))
        drawing.find('.//wp:docPr',N).set('descr','Matched MRI savings, MSD sequence-rate distributions, and MSD stream-rate comparison.')
        keep(p[88])

        # Present the modality results directly beside their comparison table.
        rewrite(p[114],'Compression Across Imaging Modalities')
        for node in p[114:117]:
            body.remove(node);p[84].addprevious(node)
        for row in rows(tables[2]):
            row.remove(cells(row)[3])
        set_widths(tables[2],[3520,1940,1940,1940])
        rewrite(p[84],'TABLE III\nLossless compression across CT and knee MRI datasets (bpv)')

        rewrite(p[5],
                'Lossless compression of volumetric medical images can exploit redundancy within slices, across '
                'slice depth, and between aligned sequences. We propose SCALE (Structure-aware Causal Adaptive '
                'Lossless Encoding), which exposes bidirectional inter-slice context through volume-wide coarse-to-fine '
                'reconstruction. A 0.214M-parameter calibrator supplies neural features to per-volume robust regression '
                'and online probability adaptation. Shared support and causal residual correction jointly encode aligned '
                'sequences. Across seven MRI and CT datasets, independent decoding verified exact recovery of 2,013 '
                'volumes. SCALE reduced file sizes by 11.07% and 5.84% relative to lossless HEVC-RExt on BraTS and IXI, '
                'respectively. On 30 matched TRABIT volumes, it used 3.15% fewer stream bytes and 53.34% fewer checkpoint-inclusive '
                'archive bytes than BCM-Net. On 1,064 MSD volumes, the frozen TRABIT checkpoint achieved 0.987135 bits per '
                'voxel (bpv). Collaborative coding reached 0.968973 bpv, 10.02% below the published MM-CLICK stream rate. '
                'Across 508 multi-sequence cases, collaborative coding further reduced storage relative to independent SCALE. '
                'SCALE also reduced encoded bytes relative to matched JPEG XL on knee MRI and CT.')

        # Append the reference in the existing numbered bibliography format.
        ref=deepcopy(p[-1]);strip_ids(ref)
        localized(ref,'[52]','[53]')
        for t in ref.xpath('.//w:t',namespaces=N)[1:]:
            t.getparent().remove(t)
        ref_run=etree.SubElement(ref,q('r'))
        rp=p[-1].find('w:r/w:rPr',N)
        if rp is not None:
            ref_run.append(deepcopy(rp))
        tag('t',ref_run).text=REFERENCE
        p[-1].addnext(ref)

        def xml(el): return etree.tostring(el,method='c14n')
        for xp in ['//m:oMath','//w:bookmarkStart','//w:bookmarkEnd','//w:sectPr']:
            assert [xml(e) for e in original.xpath(xp,namespaces=N)]==[xml(e) for e in document.xpath(xp,namespaces=N)],xp
        # Moving the modality subsection changes field order, while preserving each native field.
        for xp in ['//w:fldChar','//w:instrText']:
            assert sorted(xml(e) for e in original.xpath(xp,namespaces=N))==sorted(xml(e) for e in document.xpath(xp,namespaces=N)),xp
        assert [xml(e) for e in original.find(q('body')).findall(q('tbl'))[3:]]==[xml(e) for e in tables[3:]]
        assert '3.73062' not in content(document)
        assert content(ref).startswith('[53]N. He')
        with ZipFile(FINAL,'w',ZIP_DEFLATED) as out:
            for item in source.infolist():
                data=source.read(item.filename)
                if item.filename=='word/document.xml':
                    data=etree.tostring(document,encoding='UTF-8',xml_declaration=True,standalone=True)
                elif item.filename=='word/media/image9.png':
                    data=(ASSETS/'Figure3_updated.png').read_bytes()
                out.writestr(item,data)

        for n,table in enumerate(tables[:3],1):
            with (ASSETS/f'Table_{n}.csv').open('w',encoding='utf-8-sig',newline='') as f:
                csv.writer(f).writerows([[content(c) for c in cells(r)] for r in rows(table)])
        with (ASSETS/'MSD_comparisons.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['Method','MSD bpv','Source','SCALE Collaborative lower rate (%)'])
            writer.writerows([[name,rate,'He et al., Table 2 and note',f'{100*(1-.968973/float(rate)):.2f}'] for name,rate in PUBLISHED])
            if jxl:writer.writerow(['JPEG XL (matched)',f"{jxl['bpv']:.6f}",'Local',f"{100*(1-.968973/jxl['bpv']):.2f}"])
            writer.writerows([['SCALE Independent','.987135','Local','1.84'],['SCALE Collaborative','.968973','Local','']])
        (ASSETS/'source.json').write_text(json.dumps({'doi':'10.3390/e28111232','pmcid':'PMC13801774','published':'2026-11-09',
            'locator':'Table 2 and its note','cases':266,'modalities_per_case':4,'representation':'canonical little-endian uint16',
            'new_jpegxl_baseline':jxl is not None},indent=2),encoding='utf-8')
        print(FINAL)


if __name__=='__main__':
    main()
