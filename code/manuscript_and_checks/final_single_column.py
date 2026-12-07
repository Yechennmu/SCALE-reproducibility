"""Apply the final editorial changes and export bilingual single-column sources."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import csv
import re

from lxml import etree as E

from submission_revision import (
    ASSETS, M, N, OUTPUT, cells, content, extract, keep, make_document,
    q, rewrite, rows, set_widths, write_doc,
)
from submission_zh import translate

STEM = 'SCALE_Final_Single_Column_2026-12-05'
DEST = OUTPUT / 'SCALE_Final_Single_Column_assets'

INTRO = {
    'EN': ('SCALE uses the volume-wide reconstruction order to expose coarse information on both sides of the target slice. '
           'BCM-Net uses bilateral context to code the residual of a separately coded base reconstruction. '
           'TCT fits a tri-plane context tree to the input volume. SCALE combines a compact learned prior with grouped per-volume regression and online probability updates. '
           '3D-SLARM exploits a three-dimensional autoregressive scan, while SCALE decodes coarse anchors throughout the volume before refining individual slices. '
           'MM-CLICK [53] uses causal multi-stream prediction for aligned MRI contrasts. SCALE combines independent volume coding and cross-sequence coding through shared support and fixed-point correction from earlier sequences.'),
    'ZH': ('SCALE 通过全体积重建顺序，使目标切片可利用两侧的粗尺度信息。BCM-Net 使用双侧上下文对独立编码的基础重建残差进行编码。'
           'TCT 针对输入体积拟合三平面上下文树，SCALE 则将紧凑的学习先验与分组逐卷回归、在线概率更新结合。'
           '3D-SLARM 采用三维自回归扫描，SCALE 在逐层细化前先恢复全体积的粗层锚点。'
           'MM-CLICK [53] 对对齐的 MRI 序列进行因果多流预测。SCALE 通过共享支撑和先前序列的定点残差校正，将独立体积编码和跨序列编码统一在同一框架中。'),
}

FIT = {
    'EN': ('For each cohort, correction weights were fitted on the central 32 slices of six training cases. For each group, the clipped residual features from earlier sequences predict the current uncorrected residual. Starting at zero, we run 12 iterations of reweighted ridge least squares with ridge weight 4 and sample weight 1/[(|error| + 4)(|error| + 8)]. The fitted coefficients are clipped to [−2, 2], scaled by 512, rounded to the nearest integer and stored as int16.'),
    'ZH': ('每个队列使用六个训练病例的中央 32 层拟合校正权重。每组使用先前序列的限幅残差特征，预测当前序列未经校正的残差。系数以零初始化，执行 12 次迭代重加权岭最小二乘。岭权重为 4，样本权重为 1/[(|误差| + 4)(|误差| + 8)]。拟合系数限幅至 [−2, 2]，乘以 512 后舍入至最近整数，并以 int16 保存。'),
}

WORDING = {
    'EN': {
        'msd_tail': ('SCALE Collaborative reached 0.968973 bpv, 10.10% below the published HEVC-RExt rate and 10.02% below the published MM-CLICK stream-only rate (1.0769 bpv) [53]. ',
                     'The MM-CLICK comparator is the stream-only value in the note to its Table 2. Its reported 1.0877 bpv includes shared predictor and probability-model assets.'),
        'seq': 'SCALE reduced total JPEG XL bytes on every sequence in Table II. Per-sequence savings ranged from 2.48% to 19.32%. On the four MSD sequences they ranged from 9.80% to 19.32%, with smaller files on at least 204 of 266 volumes in every contrast.',
        'seq_title': 'TABLE II\nSequence-level rates and matched baseline comparisons',
        'seq_note': 'Savings are computed from summed bytes on matched volumes. Brackets give available 95% case-bootstrap intervals (10,000 resamples). A win is a strictly smaller SCALE file. A dash indicates an unavailable comparison.',
        'ab_title': '(b) Factorial ablation of coded support and residual correction',
        'ab_note': 'Panel (b) uses nine cases and 30 volumes (BraTS 12, IXI 6, MSD 12). Full-grid coding includes every voxel position and omits the support mask. Shared mask restricts coding to the union of the sequence supports. With correction off, full grid is the factorial baseline.',
        'controls': 'Supplementary Table S-I gives the zero-regression and constant-probability controls.',
        'support': ['Coded\nsupport', 'Full grid', 'Shared mask', 'Full grid', 'Shared mask'],
    },
    'ZH': {
        'msd_tail': ('SCALE Collaborative 达到 0.968973 bpv，比公开的 HEVC-RExt 码率低 10.10%，比 MM-CLICK 的仅码流码率（1.0769 bpv）低 10.02% [53]。',
                     'MM-CLICK 的对照值取自原文表 2 的表注。其报告的 1.0877 bpv 计入共享预测器和概率模型资产。'),
        'seq': '表 II 中所有序列的 SCALE 总字节均低于同源 JPEG XL。分序列降幅为 2.48% 至 19.32%。MSD 四种序列的降幅为 9.80% 至 19.32%，每种序列均有至少 204/266 卷得到更小文件。',
        'seq_title': '表 II\n分序列码率与同源基线对比',
        'seq_note': '降幅按同源卷的总字节数计算。方括号为已有的 95% 病例级自举区间（10,000 次重采样）。胜出指 SCALE 文件严格更小。短划线表示缺少可用对照。',
        'ab_title': '(b) 编码支撑与残差校正的析因消融',
        'ab_note': '子表 (b) 使用九例、30 卷（BraTS 12 卷、IXI 6 卷、MSD 12 卷）。全网格配置对所有体素位置编码，不使用支撑掩码。共享掩码配置只编码各序列支撑并集内的位置。全网格且关闭校正为析因消融基线。',
        'controls': '零回归与恒定概率对照见补充表 S-I。',
        'support': ['编码支撑', '全网格', '共享掩码', '全网格', '共享掩码'],
    },
}


def find(body, prefix):
    matches = [p for p in body.findall(q('p')) if content(p).startswith(prefix)]
    assert len(matches) == 1, (prefix, len(matches))
    return matches[0]


def replace_last_run(p, new):
    tokens = list(p.iter(q('t')))
    assert tokens
    tokens[-1].text = new


def edit(tree, lang):
    body = tree.find(q('body'))
    en = lang == 'EN'
    text = WORDING[lang]
    fingerprint = Counter(E.tostring(n, method='c14n') for n in tree.xpath('//m:oMath', namespaces=N))
    intro = find(body, 'Three-dimensional predictors and volume transforms' if en else '三维预测和体积变换')
    if en:
        replace_last_run(intro, '. ' + INTRO[lang])
    else:
        last = list(intro.iter(q('t')))[-1]
        last.text = last.text.split('。SCALE 通过重建顺序')[0] + '。' + INTRO[lang]

    subsection = find(body, 'E. Bitstream Construction' if en else 'E. 码流构建')
    details = deepcopy(subsection.getprevious())
    from submission_revision import strip_ids
    strip_ids(details)
    rewrite(details, FIT[lang])
    subsection.addprevious(details)

    msd = find(body, 'On MSD, SCALE achieved' if en else '在 MSD 上，冻结的 TRABIT 校准器使')
    value = content(msd)
    split = value.index('SCALE Collaborative')
    suffix = ' Fig. 3 shows the cohort comparisons and the distribution across MSD contrasts.' if en else '图 3 展示队列对比和 MSD 各序列的码率分布。'
    rewrite(msd, value[:split] + ''.join(text['msd_tail']) + suffix)
    table_note = find(body, 'Test volume counts appear' if en else '数据集名称下为测试卷数')
    current = content(table_note)
    description = (' * Published MSD rates from MM-CLICK Table 2 and its note [53].' if en else '* 为 MM-CLICK 表 2 及表注的 MSD 结果 [53]。')
    mm_note = (' * Published MSD rates from MM-CLICK Table 2 and its note [53]. The MM-CLICK and BCM-Net entries use stream-only rates.' if en else '* 为 MM-CLICK 表 2 及表注的 MSD 结果 [53]，其中 MM-CLICK 与 BCM-Net 采用仅码流口径。')
    assert description in current
    rewrite(table_note, current.replace(description, mm_note))

    # Use the complete supplementary table as Table II, so each sequence is listed once.
    seq_caption = find(body, 'TABLE IISequence-level rates' if en else '表 II分序列码率')
    sup_caption = find(body, 'TABLE S-IComplete paired' if en else '表 S-I完整分序列')
    seq_table, detailed = seq_caption.getnext(), sup_caption.getnext()
    sup_note = detailed.getnext()
    assert seq_table.tag == detailed.tag == q('tbl')
    assert len(rows(seq_table)) == len(rows(detailed)) == 12
    seq_note = seq_table.getnext()
    body.remove(detailed)
    body.replace(seq_table, detailed)
    set_widths(detailed, [1470,820,1000,2080,1080,1570,1320])
    rewrite(seq_caption, text['seq_title'])
    rewrite(seq_note, text['seq_note'])
    rewrite(find(body, 'SCALE reduced total JPEG XL bytes on every' if en else '表 II 中所有 MRI 序列'), text['seq'])
    for node in [sup_caption, sup_note]:body.remove(node)
    remaining_caption = find(body,'TABLE S-IIAdditional component' if en else '表 S-II补充组件')
    rewrite(remaining_caption,'TABLE S-I\nAdditional component controls (bpv)' if en else '表 S-I\n补充组件对照（bpv）')
    controls = find(body,'Panel (a) uses 21 volumes' if en else '子表 (a) 含九例')
    old = content(controls)
    rewrite(controls, old[:old.index('Supplementary Table' if en else '零回归')] + text['controls'])

    caption = find(body, '(b) Shared-support and cross-contrast matrix' if en else '(b) 共享支撑与跨对比校正矩阵')
    ablation = caption.getnext()
    assert len(rows(ablation)) == 5
    before = [r[1:] for r in extract(ablation)]
    rewrite(caption,text['ab_title'])
    for i, row in enumerate(rows(ablation)):
        rewrite(cells(row)[0].find(q('p')), text['support'][i])
    assert [r[1:] for r in extract(ablation)] == before
    rewrite(ablation.getnext(),text['ab_note'])
    keep(caption)
    fig4 = find(body, 'Fig. 4. Paired ablation effects' if en else '图 4. 配对消融效果')
    rewrite(fig4,content(fig4)+(' In panel (c), configurations without shared support use full-grid coding.' if en else ' 子图 (c) 中未使用共享支撑的配置采用全网格编码。'))

    sect = body.find(q('sectPr'))
    sect.find(q('cols')).set(q('num'),'1')
    assert len(tree.xpath('//w:sectPr',namespaces=N)) == 1
    # Keep each displayed figure with its caption after returning to single column.
    for p in body.findall(q('p')):
        if p.xpath('./w:r/w:drawing',namespaces=N):keep(p)
    assert fingerprint == Counter(E.tostring(n, method='c14n') for n in tree.xpath('//m:oMath',namespaces=N))
    assert len(body.findall(q('tbl'))) == 8
    assert len(tree.xpath('//w:drawing',namespaces=N)) == 5
    body_text = ' '.join(content(p) for p in body.findall(q('p')))
    assert not re.search(r'\brANS\b|SCALE, neural|3\.73062|Table S-II|表 S-II',body_text)
    assert 'uint8' in body_text
    return body


if __name__ == '__main__':
    english, p, additional, images = make_document()
    chinese = translate(english,p,additional)
    DEST.mkdir(exist_ok=True)
    for lang, tree in (('EN',english),('ZH',chinese)):
        body=edit(tree,lang)
        outfile=OUTPUT/f'{STEM}_{lang}.docx'
        write_doc(outfile,tree,images)
        for label,table in zip(['I','II','III','IVa','IVb','V','VI','S-I'],body.findall(q('tbl'))):
            with (DEST/f'Table_{label}_{lang}.csv').open('w',encoding='utf-8-sig',newline='') as data:
                csv.writer(data).writerows(extract(table))
        print(outfile)
