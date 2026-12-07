"""Build the English and Chinese SCALE manuscripts from the verified Word baseline."""
from collections import Counter
from copy import deepcopy
from decimal import Decimal
import csv
import io
import json
import re
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from lxml import etree as E
from lxml.html import parse
from PIL import Image, ImageDraw, ImageFont

from add_msd_comparison import ROOT, OUTPUT, N, M, q, content, rewrite, new_paragraph, rows, cells, set_row, set_widths, strip_ids, keep

STEM = 'SCALE_Submission_2026-12-05'
BASE = OUTPUT / 'SCALE_Medical_Images_MSD_TRABIT_Timing_2026-12-05.docx'
HERE = Path(__file__).resolve().parent
ASSETS = OUTPUT / 'SCALE_Submission_assets'
ASSETS.mkdir(exist_ok=True)
MARKER = re.compile(r'\{(m|c)(\d+)\}')


def extract(table):
    return [[content(cell) for cell in cells(row)] for row in rows(table)]


def run(text):
    node = E.Element(q('r'))
    t = E.SubElement(node, q('t'))
    t.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
    t.text = text
    return node


def native_groups(paragraph):
    groups = {'m': [], 'c': []}
    active = None
    for child in paragraph:
        if child.tag == f'{{{M}}}oMath':
            groups['m'].append([child])
        elif child.tag == q('r'):
            field = child.find(q('fldChar'))
            kind = field.get(q('fldCharType')) if field is not None else None
            if kind == 'begin':
                assert active is None
                active = []
            if active is not None:
                active.append(child)
            if kind == 'end':
                groups['c'].append(active)
                active = None
    assert active is None
    return groups


def replace_native(paragraph, value, groups=None):
    groups = native_groups(paragraph) if groups is None else groups
    used = sorted((kind, int(idx)) for kind, idx in MARKER.findall(value))
    assert used == sorted((k, n) for k, gs in groups.items() for n in range(len(gs))), (value, used, {k:len(v) for k,v in groups.items()})
    for child in list(paragraph):
        if child.tag != q('pPr'):
            paragraph.remove(child)
    i = 0
    for match in MARKER.finditer(value):
        if match.start() > i:
            paragraph.append(run(value[i:match.start()]))
        for child in groups[match[1]][int(match[2])]:
            paragraph.append(deepcopy(child))
        i = match.end()
    if i < len(value):
        paragraph.append(run(value[i:]))


def literal(paragraph, old, new):
    matches = [t for t in paragraph.iter(q('t')) if old in (t.text or '')]
    assert len(matches) == 1, (old, content(paragraph)[:100])
    matches[0].text = matches[0].text.replace(old, new, 1)


def make_table(template, values, widths, bold=()):
    table = deepcopy(template)
    strip_ids(table)
    header, body = rows(table)[:2]
    for old in rows(table):
        table.remove(old)
    for i, values_row in enumerate(values):
        r = deepcopy(header if i == 0 else body)
        prototypes = cells(r)
        for c in prototypes:
            r.remove(c)
        for j in range(len(values_row)):
            r.append(deepcopy(prototypes[0 if j == 0 else 1]))
        strip_ids(r)
        highlights = set(range(len(values_row))) if i == 0 else {j for n,j in bold if n == i}
        set_row(r, list(values_row), highlights)
        for c in cells(r):
            keep(c.find(q('p')), True)
        table.append(r)
    set_widths(table, widths)
    return table


def primary_table(tables):
    first, modalities = extract(tables[0]), extract(tables[2])
    local = {r[0]: r[1:] for r in first[2:9]}
    mm = {r[0].removesuffix(' [53]'):r[-1] for r in first if r[0].endswith(' [53]')}
    ext = {r[0]:r[1:] for r in modalities[1:]}
    original = parse(str(ROOT/'work/matrix/tct_primary.html'))
    primary = next(t for t in original.xpath('//table') if '6.49' in t.text_content() and 'MosMedData' in t.text_content())
    tct = {}
    for r in primary.xpath('.//tr'):
        v = [c.text_content().strip() for c in r.xpath('./th|./td')]
        if len(v) == 9:
            tct[v[0].split(' [')[0]] = v[1::2]
    published_names = {'JPEG 2000':'JPEG2000','JPEG XL':'JPEG-XL','TCT':'Level-44'}
    order = ['PNG','JPEG-LS','JPEG 2000','WebP Lossless','FLIF','JPEG XL','JP3D','HEVC-RExt','VVC',
             'L3C','DLPR','ICEC','aiWave','BCM-Net','BD-LVIC','TCT','MM-CLICK','SCALE','SCALE Collaborative']
    dash = '—'
    headings = ['Method','BraTS\n500','IXI\n234','TRABIT\n30','MSD\n1,064','CHAOS\n20','MosMedData\n45','MRNet\n120']
    data = [headings]
    for name in order:
        if name == 'SCALE':
            r = local['SCALE Independent'] + ext['SCALE, neural (Ours)']
        elif name == 'SCALE Collaborative':
            r = local[name] + [dash]*3
        else:
            r = list(local.get(name,[dash]*4)) + [dash]*3
            published = tct.get(published_names.get(name,name))
            if published:
                for col, rate in zip([5-1,6-1,2,7-1],published):
                    if rate not in ('-',dash) and r[col] == dash:
                        r[col] = rate.rstrip('†')+('†‡' if '†' in rate else '†')
                if name != 'TCT':
                    for col, rate in zip([4,5,6],ext.get(name,[dash]*3)):
                        assert r[col].rstrip('†‡') == rate.rstrip('†‡'), (name,col,r[col],rate)
            if name == 'JPEG XL':r[4:] = ext['JPEG XL, local matched']
            if name == 'BD-LVIC':r[2] = '1.856§'
            key = name+' (streams)' if name in ('BCM-Net','MM-CLICK') else name
            if key in mm:r[3] = mm[key]+'*'
        data.append([name,*r])
    assert data[14] == ['BCM-Net',dash,dash,'1.90962','1.3044*','6.49†‡','4.71†','3.63†']
    minimum = {j:min(Decimal(r[j].rstrip('†‡*§')) for r in data[1:] if r[j] != dash) for j in range(1,8)}
    bold = {(i,j) for i,r in enumerate(data[1:],1) for j in range(1,8)
            if r[j]!=dash and Decimal(r[j].rstrip('†‡*§'))==minimum[j]}
    assert {(data[i][0],j) for i,j in bold} == {('SCALE Collaborative',1),('SCALE Collaborative',2),('SCALE',3),
        ('SCALE Collaborative',4),('SCALE',5),('TCT',6),('DLPR',7)}
    return data,bold


EN = {
  3:'Corresponding author: [name and email to be confirmed]',
  5:('SCALE (Structure-aware Causal Adaptive Lossless Encoding) is a unified framework for lossless volumetric medical image compression. Volume-wide coarse-to-fine reconstruction exposes bidirectional inter-slice context. A 0.214M-parameter neural calibrator works with volume-specific robust regression and hierarchical online probability adaptation. For aligned sequences, shared structural support and causal residual correction reduce cross-sequence redundancy. Independent decoding verified exact recovery of 2,013 volumes across seven MRI and CT datasets. SCALE reduced encoded bytes by 11.07% and 5.84% against matched HEVC-RExt on BraTS and IXI, respectively. On 30 matched TRABIT volumes, it used 3.15% fewer stream bytes and 53.34% fewer checkpoint-inclusive archive bytes than BCM-Net. On MSD, a frozen TRABIT calibrator achieved 0.987135 bits per voxel (bpv), saving 14.75% against matched JPEG XL. SCALE Collaborative reached 0.968973 bpv, 10.02% below the published MM-CLICK stream rate. Collaborative coding reduced aggregate storage in each cohort across 508 multi-sequence cases.'),
  8:'I. Introduction',17:'II. Proposed Method',18:'A. Framework Overview',
  19:'SCALE exploits spatial, statistical, and sequence redundancy within one lossless framework (Fig. 1). Coarse anchors across the volume expose decoded context on both sides of the target slice. Neural intensity and scale features guide volume-specific prediction and symbol probability modeling. Aligned sequences share support and use residuals from earlier decoded sequences to correct prediction. The decoder follows the same reconstruction order and restores the stored voxel representation.',
  21:'Fig. 1. SCALE framework. (a) Three-dimensional causal progressive coding with reversible symbol mapping. The BraTS T1 example compresses 17,856,000 bytes to 850,422 bytes with exact voxel recovery. (b) A compact dual-head network supplies intensity and log-scale features for multilevel adaptation. The inset shows one residual block. (c) Cross-sequence collaborative coding shares structural support and applies fixed-point correction from earlier decoded sequences.',
  26:'B. Three-Dimensional Causal Progressive Modeling',31:'Volume-Level Robust Prediction',38:'Global Neural Calibration',41:'Symbol-Level Probability Adaptation',
  46:'D. Cross-Sequence Collaborative Coding',59:'E. Bitstream Construction and Lossless Decoding',63:'III. Experiments',64:'A. Datasets and Experimental Settings',77:'B. Main Compression Performance',
  79:'On MSD, SCALE achieved 0.987135 bpv with the frozen TRABIT calibrator, saving 14.75% relative to matched JPEG XL at 1.157994 bpv, with smaller files on 906 of 1,064 volumes. SCALE Collaborative reached 0.968973 bpv, 10.10% and 10.02% below the published HEVC-RExt and MM-CLICK stream rates, respectively. Fig. 3 shows the cohort comparisons and the distribution across MSD contrasts.',
  80:'SCALE reduced total JPEG XL bytes on every MRI sequence in Table II. The per-sequence savings ranged from 2.48% to 19.32%. On the four MSD sequences they ranged from 9.80% to 19.32%, with smaller files on at least 204 of 266 volumes in every contrast. Supplementary Table S-I reports the full paired comparisons and available confidence intervals.',
  81:'TABLE I\nLossless compression across seven volumetric medical image datasets (bpv, lower is better)',
  82:'Test volume counts appear below the dataset names. † Published rates from TCT Table V [33]. * Published MSD rates from MM-CLICK Table 2 and its note [53]. § Published BD-LVIC rate [9]. Unmarked values are local measurements. ‡ The published CHAOS BCM-Net rate uses the model trained on MosMedData. Bold marks the lowest displayed rate in each column.',
  83:'TABLE II\nSequence-level rates and matched JPEG XL comparisons',
  84:'Savings compare the sum of file bytes within each sequence. A win is a strictly smaller SCALE file on the matched volume.',
  92:'D. Cross-Sequence Collaborative Compression',
  93:'SCALE Collaborative reduced the pooled rate relative to SCALE by 1.19% on BraTS, 3.05% on IXI, and 1.84% on MSD (Table III). Shared support provided the first reduction, and residual correction further reduced the rate in all three cohorts. Independent decoding verified all 1,798 volumes from 508 cases.',
  94:'TABLE III\nCross-sequence collaborative compression',
  95:'Savings are relative to SCALE. The unequal-grid IXI case uses independent coding for its two volumes.',
  96:'E. Ablation Studies',
  97:'Table IV separates the fixed component panel from the fixed cross-sequence panel. Within each panel, all configurations use the same sources and pass exact reconstruction. Higher-index slice masking removes the corresponding neural and statistical inputs while retaining the original coding order and refitting the regression.',
  98:'TABLE IV\nComponent and collaborative coding ablations (bpv)',
  100:'Panel (a) uses 21 volumes from nine cases. TRABIT uses fixed-support packaging. Supplementary Table S-II gives the zero-regression and constant-probability controls.',
  103:'Using only in-plane context increased the rate by 0.1462–0.3044 bpv. Masking only higher-index slices increased it by 0.0251–0.0555 bpv, isolating the gain from the additional context at the point of decoding. Fixed regression raised the rate by 0.0067–0.0641 bpv, while fixed probabilities raised it by 0.0660–0.1358 bpv. Disabling both neural heads also raised the rate on all three cohorts. The direction of each effect was consistent across the nine matched cases (Table IV(a), Fig. 4(a) and (b)).',
  106:'Fig. 4. Paired ablation effects (Table IV). (a) Increases in pooled rate relative to SCALE. (b) Paired rate changes for each case in the same component panel. (c) Rate increases relative to the configuration using both shared support and residual correction. Zero marks that configuration.',
  107:'On the three-volume TRABIT ablation panel, the two neural heads reduced the rate from 1.8648 to 1.8295 bpv. With the heads enabled, average encode and decode times were 24.18 and 20.48 s/volume, compared with 11.81 and 4.04 s/volume with both heads disabled.',
  108:'F. Model Footprint and Coding Efficiency',
  110:'On the full 30-volume TRABIT timing panel, SCALE averaged 33.85 s/volume for encoding and 24.91 s/volume for decoding. On all 1,064 MSD volumes, the averages were 37.19 and 27.60 s/volume, respectively (Table VI). Fig. 5 shows the checkpoint and stream contributions to the matched TRABIT archive.',
  113:'TABLE V\nModel footprint and TRABIT archive cost',115:'TABLE VI\nEncoding and decoding time',
  116:'Times are mean seconds per volume. Local runs used an RTX 5060 Laptop GPU. SCALE times include model loading, inference, entropy coding and encoder fitting. The TRABIT timing run used fixed-support packaging with GPU synchronization and excluded file I/O and final hash checks. BCM-Net sums VTM and residual stages. BD-LVIC uses published RTX 3090 per-slice times scaled to 176 slices.',
  117:'IV. Discussion',
  119:'The reconstruction order determines the information available to the predictor. Coarse samples from higher-index slices become usable before those slices are fully decoded. The higher-index masking experiment isolates the value of that context while retaining the reconstruction order.',
  120:'Sharing a structural mask and conditioning on earlier sequence residuals address different parts of cross-sequence redundancy. The full-cohort and factorial results support their combined use, with the largest additional gain from residual correction on IXI.',
  121:'V. Conclusion',
  122:'SCALE integrates three-dimensional causal progressive coding, lightweight multilevel adaptation, and cross-sequence collaborative coding. Across seven MRI and CT datasets, it achieves competitive physical rates with exact voxel recovery. The compact calibrator reduces checkpoint-inclusive archive cost, and collaborative coding further reduces storage for aligned multi-sequence examinations.',
}


def set_optional_title(image_data):
    im = Image.open(io.BytesIO(image_data)).convert('RGB')
    assert im.size == (4258,3792)
    draw = ImageDraw.Draw(im)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf',96)
    for x,y,stop,label in [(95,48,203,'(a) Three-dimensional causal progressive coding'),
                           (95,1464,1605,'(b) Lightweight multilevel adaptation'),
                           (95,3142,3295,'(c) Cross-sequence collaborative coding')]:
        draw.rectangle((x-3,y-3,2825,stop),fill='white')
        draw.text((x,y),label,font=font,fill='black')
    blob=io.BytesIO();im.save(blob,format='PNG',dpi=(600,600))
    return blob.getvalue()


def make_document():
    with ZipFile(BASE) as z:
        root = E.fromstring(z.read('word/document.xml'))
        body = root.find(q('body'))
        p = body.findall(q('p'))
        t = body.findall(q('tbl'))
        assert len(p)==180 and len(t)==8
        math = Counter(E.tostring(n,method='c14n') for n in root.xpath('//m:oMath',namespaces=N))
        for i, value in EN.items():
            if i == 3:
                for token in p[i].iter(q('t')):
                    token.text = ''
                p[i].append(run(value))
            else:
                rewrite(p[i],value)
        for i, value in {1:'Ye Chen¹, [co-authors to be confirmed]',2:'¹ School of Biomedical Engineering and Informatics, Nanjing Medical University, Nanjing 211166, China.',
                         65:'Cohorts and Training',71:'Baselines, Metrics, and Verification'}.items():
            if content(p[i])!=value:rewrite(p[i],value)
        literal(p[15],'. SCALE integrates bilateral causal context, volume-specific regression, and lightweight neural calibration with shared-support and residual-context coding across aligned sequences.',
            '. SCALE uses the reconstruction order to expose context from both directions and combines a compact learned prior with per-volume fitting and online probability adaptation. MM-CLICK [53] uses causal multi-stream prediction for aligned MRI contrasts. SCALE unifies independent volume coding and cross-sequence coding through its shared support mask and fixed-point correction from earlier sequences.')
        for i in [22,31,38,41]:
            p[i].find('w:pPr/w:pStyle',N).set(q('val'),'5')
        p[27].insert(1,run('In the high-bit-depth configuration, '))
        literal(p[27],'Only the slice plane is subsampled.','only the slice plane is subsampled.')
        adaptive=new_paragraph(p[18],'C. Lightweight Multilevel Adaptive Coding')
        p[31].addprevious(adaptive)
        levels=new_paragraph(p[19],'The high-bit-depth configuration adapts at three levels. Shared neural calibration provides intensity and scale features. Volume-specific regression adapts the prediction center, and hierarchical probability updates adapt the binary events as symbols are decoded.')
        p[31].addprevious(levels)
        # Move source representation after its new parent so equation order is retained.
        for node in [p[22],p[23],p[24],p[25]]:
            body.remove(node);p[27].addprevious(node)
        mrnet=new_paragraph(p[19],'For MRNet, the SCALE coding configuration is adapted to the uint8 voxel representation.')
        p[46].addprevious(mrnet)
        for child in list(p[88]):
            if child.tag!=q('pPr'):p[88].remove(child)
        rewrite(p[88],'On 120 MRNet coronal knee volumes, SCALE achieved 3.79966 bpv, compared with 3.87332 bpv for matched JPEG XL. This saved 1.90% of the encoded bytes, with 117 of 120 files smaller. Including 590,083 shared bytes gave 3.82006 bpv.')
        rewrite(p[89],'On CT, SCALE achieved 4.20688 bpv on CHAOS [52] and 4.74267 bpv on MosMedData. Relative to matched JPEG XL, the savings were 12.59% and 1.48%, with smaller files on 19 of 20 and 43 of 45 volumes, respectively.')
        literal(p[56],'Thus correction is added before saturation. Symbol mapping and reconstruction retain the original reversible form:',
                'Correction precedes saturation and shifts the prediction centers used for symbol mapping and probability conditioning. The mapping and reconstruction retain the reversible form:')
        literal(p[60],' The arithmetic path then yields the same mapped symbols.',' The high-bit-depth arithmetic path then yields the same mapped symbols.')
        literal(p[60],' In targeted tests, changing current-frame targets while holding the frame snapshot and transmitted controls fixed preserved the frame-level conditions. Earlier raster targets affected the complete predictor at later positions as intended.','')
        literal(p[68],'; its calibrator was trained',' and its calibrator was trained')
        literal(p[78],'Independent-volume SCALE','SCALE')
        literal(p[109],'(Table VI)','(Table V)')
        literal(p[104],'Table V(b)','Table IV(b)')
        literal(p[118], 'The matched TRABIT results show how a small checkpoint and a lower per-volume rate contribute independently to archive storage.',
                'The neural heads and statistical models serve complementary roles. The heads provide transferable features, while regression and online counts adapt the predictor and probability model to each volume. Their value also appears in storage accounting.')
        p[118].addprevious(p[119])
        transfer=new_paragraph(p[19],'The frozen TRABIT checkpoint on MSD shows that volume-specific adaptation can remain effective when the neural weights are transferred across datasets. Grouped regression and online counts can adapt to the target arrays while the learned intensity and scale features remain fixed.')
        p[120].addprevious(transfer)
        limits=new_paragraph(p[19],'Collaborative coding requires a common grid. Repeated neural inference adds latency, and the exact recovery field remains a large part of the stream for noninteger float32 volumes.')
        p[121].addprevious(limits)
        # Retain the small accounting result in the dedicated cost section.
        cost=new_paragraph(p[19],'On MSD, adding the checkpoint gave 0.987501 bpv. Charging the dedicated decoder library as well gave 0.987614 bpv.')
        p[110].addprevious(cost)

        main_data,bold=primary_table(t)
        main=make_table(t[0],main_data,[2060,990,990,990,990,990,1350,1000],bold)
        body.replace(t[0],main)
        for node in [p[88],p[89]]:
            body.remove(node);p[81].addprevious(node)
        for node in [p[87],p[90],t[2],p[91]]:body.remove(node)
        for node in [p[85],p[86],p[80]]:
            body.remove(node);p[83].addprevious(node)
        sequence=new_paragraph(p[77],'C. Sequence-Level Performance')
        p[80].addprevious(sequence)
        original_seq=extract(t[1])
        seq_data=[['Sequence','Volumes','SCALE (bpv)','JPEG XL saving (%)','Wins']]+[
            [*r[:3],r[3].split(' ')[0],r[4]] for r in original_seq[1:]]
        seq=make_table(t[1],seq_data,[2060,1150,1680,2540,1930],{(i,2) for i in range(1,len(seq_data))})
        body.replace(t[1],seq)
        collaborative_data=[['Dataset','Cases','SCALE (bpv)','Shared support (bpv)','SCALE Collaborative (bpv)','Saving (%)']]+[
            [r[0],r[1].split('/')[0],*r[2:5],f'{Decimal(r[5]):.2f}'] for r in extract(t[3])[1:]]
        joint=make_table(t[3],collaborative_data,[1080,950,1460,1880,2400,1590],{(i,4) for i in range(1,4)})
        body.replace(t[3],joint)
        extra_data=extract(t[4]);extra_rows=extra_data[-2:]
        for row in rows(t[4])[-2:]:t[4].remove(row)
        set_row(rows(t[4])[1],['Full SCALE',*extra_data[1][1:]],{0,1,2,3})
        efficiency=extract(t[7]);time_data=[['Method','Dataset','Volumes','Encode (s)','Decode (s)'],
                ['BCM-Net','TRABIT','30',*efficiency[5][2:]],['BD-LVIC [9]','TRABIT','—',*efficiency[6][2:]],
                ['SCALE','TRABIT','30',*efficiency[3][2:]],['SCALE','MSD','1,064',*efficiency[4][2:]]]
        time=make_table(t[7],time_data,[2160,1860,1420,1960,1960])
        body.replace(t[7],time)

        supplement=new_paragraph(p[117],'Supplementary Material')
        table_s1=new_paragraph(p[83],'TABLE S-I\nComplete paired sequence comparisons')
        table_s2=new_paragraph(p[98],'TABLE S-II\nAdditional component controls (bpv)')
        original_table=make_table(t[1],[['Sequence','Volumes','SCALE\n(bpv)','JPEG XL saving (%)\n[95% interval]','JPEG XL\nwins','HEVC-RExt\nsaving (%)','HEVC-RExt\nwins']]+original_seq[1:],[1420,820,1050,2330,1180,1370,1190])
        extra=make_table(t[4],[['Configuration','TRABIT','BraTS','IXI'],['Full SCALE',*extra_data[1][1:]],*extra_rows],[4620,1580,1580,1580])
        note_s1=new_paragraph(p[84],'Intervals are based on 10,000 paired case bootstrap resamples where reported. An em dash marks an unavailable paired comparison.')
        note_s2=new_paragraph(p[100],'These controls use the same fixed samples as Table IV(a). The BraTS float32 XOR field accounts for 3.94526 of 4.81484 bpv on the four float32 volumes in that panel.')
        for node in [supplement,table_s1,original_table,note_s1,table_s2,extra,note_s2]:body[-1].addprevious(node)

        additional={'adaptive':adaptive,'levels':levels,'mrnet':mrnet,'sequence':sequence,'transfer':transfer,'limits':limits,'cost':cost,
                    'supplement':supplement,'table_s1':table_s1,'table_s2':table_s2,'note_s1':note_s1,'note_s2':note_s2}
        assert Counter(E.tostring(n,method='c14n') for n in root.xpath('//m:oMath',namespaces=N)) == math
        assert len(body.findall(q('tbl')))==9
        assert all(content(p[i]).startswith('TABLE '+n) for i,n in zip([81,83,94,98,113,115],['I','II','III','IV','V','VI']))
        tables_csv={'Table_I':main_data,'Table_II':seq_data,'Table_III':collaborative_data,'Table_IVa':extract(t[4]),'Table_IVb':extract(t[5]),
                    'Table_V':extract(t[6]),'Table_VI':time_data,'Table_S-I':[original_seq[0],*original_seq[1:]],'Table_S-II':extract(extra)}
        for name,data in tables_csv.items():
            with (ASSETS/f'{name}.csv').open('w',encoding='utf-8-sig',newline='') as file:csv.writer(file).writerows(data)
        image_parts={f'word/media/image{i}.png':z.read(f'word/media/image{i}.png') for i in [7,8,9,10,11]}
        image_parts['word/media/image8.png']=set_optional_title(image_parts['word/media/image8.png'])
        return root, p, additional, image_parts


def property_value(parent, key, value):
    node = parent.find(q(key))
    if node is None:
        node=E.SubElement(parent,q(key))
    node.set(q('val'),str(value))
    return node


def layout(root):
    """Use continuous full-width sections for figures and large tables."""
    body=root.find(q('body'));final_sect=body.find(q('sectPr'))
    final_sect.find(q('cols')).set(q('num'),'2')
    margins=final_sect.find(q('pgMar'))
    normal=[n for n in body if n.tag==q('p')]
    for p in normal:
        for toggle in p.xpath('./w:pPr/w:pageBreakBefore',namespaces=N):toggle.getparent().remove(toggle)
    blocks=[]
    for node in list(body):
        if node.tag==q('tbl'):
            first=node.getprevious()
            if content(first).startswith(('(a)','(b)')):
                previous=first.getprevious()
                if content(previous).startswith(('TABLE IV','表 IV')):first=previous
            blocks.append((first,node.getnext()))
        if node.tag==q('p') and node.xpath('./w:r/w:drawing',namespaces=N):
            blocks.append((node,node.getnext()))
    start=normal[0];end=next(n for n in normal if content(n).startswith('I. ')).getprevious()
    blocks.insert(0,(start,end))
    all_nodes=list(body)
    spans=[]
    for first,last in blocks:
        lo,hi=all_nodes.index(first),all_nodes.index(last)
        if spans and lo<=spans[-1][1]+1:spans[-1]=(spans[-1][0],max(hi,spans[-1][1]))
        else:spans.append((lo,hi))
    def section_after(anchor,n):
        if anchor.tag!=q('p') or anchor.xpath('./w:r/w:drawing',namespaces=N):
            p=E.Element(q('p')); anchor.addnext(p);anchor=p
        pr=anchor.find(q('pPr'))
        if pr is None:pr=E.Element(q('pPr'));anchor.insert(0,pr)
        section=deepcopy(final_sect)
        typ=E.Element(q('type'));typ.set(q('val'),'continuous');section.insert(0,typ)
        section.find(q('cols')).set(q('num'),str(n))
        pr.append(section)
    for lo,hi in spans:
        if lo:section_after(all_nodes[lo-1],2)
        if hi == len(all_nodes)-2:
            final_sect.find(q('cols')).set(q('num'),'1')
        else:
            section_after(all_nodes[hi],1)
    # Scale equation tabs to the text column and fit unusually long displays locally.
    for p in body.findall(q('p')):
        if not re.fullmatch(r'\(\d+\)',content(p)):continue
        if content(p)=='(8)':
            # Give the two predictor-center definitions one line each in a text column.
            math=p.find(f'{{{M}}}oMath')
            children=list(math)
            index=next(i for i,n in enumerate(children) if ''.join(n.itertext()).strip()==',')
            arr=E.SubElement(math,f'{{{M}}}eqArr')
            for part in (children[:index],children[index+1:]):
                entry=E.SubElement(arr,f'{{{M}}}e')
                for node in part:entry.append(node)
            math.remove(children[index])
        for tab in p.xpath('./w:pPr/w:tabs/w:tab',namespaces=N):
            position = {'center':2160,'right':4320}[tab.get(q('val'))]
            tab.set(q('pos'),str(position))
        for r in p.xpath('./m:oMath//m:r',namespaces=N):
            properties=E.Element(q('rPr'))
            size=E.SubElement(properties,q('sz'));size.set(q('val'),'19')
            # m:rPr precedes optional Word run properties.
            r.insert(1 if len(r) and r[0].tag==f'{{{M}}}rPr' else 0,properties)


def write_doc(path, root, images):
    with ZipFile(BASE) as source,ZipFile(path,'w',ZIP_DEFLATED) as out:
        for item in source.infolist():
            data=images.get(item.filename)
            if data is None:data=source.read(item.filename)
            if item.filename=='word/document.xml':data=E.tostring(root,encoding='UTF-8',xml_declaration=True,standalone=True)
            out.writestr(item,data)


if __name__=='__main__':
    from submission_zh import translate
    english, paragraphs, extra, images = make_document()
    zh=translate(english,paragraphs,extra)
    layout(english);layout(zh)
    for lang,tree in [('EN',english),('ZH',zh)]:
        write_doc(OUTPUT/f'{STEM}_{lang}.docx',tree,images)
    for i,name in [(8,'Figure_1'),(7,'Figure_2'),(9,'Figure_3'),(10,'Figure_4'),(11,'Figure_5')]:
        (ASSETS/f'{name}.png').write_bytes(images[f'word/media/image{i}.png'])
    print('Created two editable manuscripts and verified comparison tables.')
