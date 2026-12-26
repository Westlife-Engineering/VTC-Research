"""Render human-readable stage reports exclusively from scored artifacts."""
import csv
import json

from .protocol import Treatment


def percent(value):
    return '—' if value is None else f'{value*100:.2f}'


def effect(metric):
    text = percent(metric['delta'])
    if metric['ci']:
        text += ' [' + ', '.join(map(percent, metric['ci'])) + ']'
    return text


def curve(path, points):
    """One class per panel. Fixed recall axis, measured milliseconds on x."""
    maximum = max(x for _, x, _ in points)*1.12
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 580 325">',
           '<rect width="580" height="325" fill="white"/>',
           '<g font-family="sans-serif" font-size="13" fill="#17334a">',
           '<text x="38" y="20">Tiny-defect recall (%)</text>',
           '<text x="260" y="314">P50 (ms)</text>']
    for step in range(5):
        y = 266 - step*56
        svg.append(f'<path d="M55 {y}H550" stroke="#dbe4ea"/><text x="21" y="{y+4}">{25*step}</text>')
        svg.append(f'<text x="{55+step*123.75}" y="286" text-anchor="middle">{maximum*step/4:.1f}</text>')
    line = []
    labels = []
    for arm, ms, recall in points:
        x, y = 55+495*ms/maximum, 266-224*recall
        color = '#007869' if arm in 'LMH' else '#a64329'
        if arm in 'LMH':
            line.append(f'{x},{y}')
        tx, ty = x+7, y-7
        while any(abs(tx-px) < 26 and abs(ty-py) < 17 for px, py in labels):
            ty += 17
        labels.append((tx, ty))
        svg.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/><text x="{tx}" y="{ty}">{arm}</text>')
    if line:
        svg.append(f'<polyline points="{" ".join(line)}" fill="none" stroke="#007869"/>')
    path.write_text(''.join(svg) + '</g></svg>\n', encoding='utf-8')


def render(root, matrices, report):
    stage, timing = report['stage'], report['timing']
    body = [f'# E001 · {stage}', '', '来源为本阶段 local-measurement。比例以百分数表示，差值以百分点表示，时间为毫秒。']
    if stage == 'P1':
        body += ['', '仅检查流程。按同类实测的每图在线前向和外排序均值估算首轮串行工作量。'
                 '估算不含启动、建库、排队、读盘和正式计时，不推算多卡墙钟。',
                 '', '| 类别 | 峰值 allocated MiB | P2a 在线计算秒（估） | P2a 像素 AP 秒（估） | 网格 MiB（估） |',
                 '|---|---:|---:|---:|---:|']
        for cat, info in report['p1'].items():
            target = matrices['P2a'][cat]
            ratio = (len(target['queries'])+len(target['cal']))/info['p1_n']
            body.append(f"| {cat} | {info['peak_allocated']/2**20:.1f} | {info['p1_online_compute_s']*ratio:.1f} "
                        f"| {info['p1_exact_ap_s']*len(target['queries'])/2:.1f} | {info['p1_bytes']*ratio/2**20:.2f} |")
        (root/'REPORT.md').write_text('\n'.join(body)+'\n', encoding='utf-8')
        return
    if stage == 'P2a':
        body += ['', '首轮只报告原始计数和配对变化，不选档。']
    elif stage == 'P2b':
        body += ['', f"开发冻结档 **{report['selection']['selected']}**。七类等权，状态 {report['selection']['status']}。"]
    elif stage == 'P3':
        body += ['', f"开发入选 **{report['selected']}**。A2 检验跨类，Real-IAD 检验同类互斥工件。"
                 'Real-IAD 正例均有既往实验暴露。仅限本轮留出确认。']
        for branch, decisions in report['decisions'].items():
            for scope, d in decisions.items():
                body.append(f"- {branch} / {scope}　源图升档 {d['source_detail_upgrade']['status']}，低档 {d['low_budget']['status']}")
    table = []
    for cat in matrices[stage]:
        data = json.loads((root/cat/'class.json').read_bytes())
        body += ['', f'## {cat}', '', '| 读出 | 档 | 微小检出/总数 | 漏检 | 误报/正常 | I-AUROC | I-AP | 像素 AP | P50 | P95 |',
                 '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        points = []
        for key, metric in data['metrics'].items():
            if metric['status'] == 'passed':
                table.append([cat, key, *[metric.get(k) for k in ('tiny_recall','recall','fpr','image_auroc',
                              'image_ap','pixel_ap','balanced_accuracy','invalid_rate')], metric['calibration']['threshold']])
        for layer, mode in ((16,'vision'), ('lang','first')):
            for arm in ('L','M','H','U','S','Half','N'):
                metric = data['metrics'].get(Treatment(arm).key(layer))
                if not metric:
                    continue
                t = timing.get(mode+'/'+cat, {}).get(arm)
                if metric['status'] != 'passed':
                    body.append(f'| {layer} | {arm} | 缺测 | — | — | — | — | — | — | — |')
                    continue
                n = metric['counts']
                times = ' | '.join(f'{t[k]*1000:.2f}' for k in ('p50','p95')) if t else '— | —'
                body.append(f"| {layer} | {arm} | {n['tiny_detected']}/{n['tiny']} | {n['tiny_missed']} | "
                            f"{n['false_positives']}/{n['normal']} | {percent(metric['image_auroc'])} | "
                            f"{percent(metric['image_ap'])} | {percent(metric['pixel_ap'])} | {times} |")
                if t and layer == 16 and metric['tiny_recall'] is not None:
                    points.append((arm,t['p50']*1000,metric['tiny_recall']))
        if points:
            curve(root / cat / 'curve.svg', points)
            body += ['', f'![{cat} 视觉判分]({cat}/curve.svg)']
        body += ['', '| 比较 | 微小召回差 | 误报差 | 错转对 | 对转错 | 变化组 |',
                 '|---|---:|---:|---:|---:|---:|']
        for name, comparison in data['comparisons'].items():
            if name.split('/')[0] not in ('16','lang','reference','support'):
                continue
            metrics = comparison['metrics']
            for kind, changes in comparison['changes'].items():
                change = changes['all']
                body.append(f"| {name} {kind} | {effect(metrics['tiny_recall'])} | {effect(metrics['fpr'])} | "
                            f"{change['wrong_to_right']} | {change['right_to_wrong']} | {change['changed_groups']} |")
        body += ['', f'[逐层、逐光照、分母及区间明细]({cat}/class.json)']
    if stage in ('P2b','P3'):
        body += ['', '## 配对汇总', '', '| 比较 | 范围 | 微小召回差 | 误报差 | AP 差 |',
                 '|---|---|---:|---:|---:|']
        for key, value in report['aggregate'].items():
            if key.split('/')[0] not in ('16','lang'):
                continue
            ap = 'image_ap' if key.startswith('lang/') else 'pixel_ap'
            for scope, m in {**value['by_dataset'], '两库等权':value['equal_dataset']}.items():
                body.append(f"| {key} | {scope} | {effect(m['tiny_recall'])} | {effect(m['fpr'])} | {effect(m[ap])} |")
    body += ['', '视觉 AP 为原坐标像素 AP，语言 AP 为首位分差的图像 AP。回答变化按固定问答计，召回与误报按分差阈值计。'
             '每项少于 5 组改变时该类仅作描述。区间仅描述固定参考和校准下的查询抽样波动。',
             '', '[完整指标 CSV，比例为 0–1](metrics.csv) · [有效类别、缺测与计时](summary.json)']
    with (root/'metrics.csv').open('x', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['category','arm.ref.role.layer','tiny_recall','recall','fpr','image_auroc','image_ap',
                         'pixel_ap','balanced_accuracy','invalid_rate','threshold'])
        writer.writerows(table)
    (root/'REPORT.md').write_text('\n'.join(body)+'\n', encoding='utf-8')
