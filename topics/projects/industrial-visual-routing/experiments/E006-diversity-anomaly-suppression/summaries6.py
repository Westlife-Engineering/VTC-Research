"""Comparison and curve CSVs. All values are joins or deterministic reductions of accepted tables."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict

from common6 import ALL, ANCHORS, DS, HERE, HISTORY, csv_rows, require, run_dir, sha
from analysis6 import GRID, checked_csv, keyed, results_path, accepted_table
from history6 import tag_for
from common6 import previous

AXES={
    'D1':'D1   Residual neighbors',
    'D2':'D2   Rank slope',
    'D3':'D3   High-pool slots',
    'A1':'A1   Nearest tokens',
    'A2':'A2   Vision block',
    'A3':'A3   Block-16 weight',
    'A4':'A4   PCA rank',
    'A5':'A5   Window side',
    'B_fixed':'Fixed β',
    'B_progress_linear_max':'Linear   Final β',
    'B_progress_power_mean025':'Equal mean   Exponent',
    'B_local':'Local   Neighbor count',
}
EXTRA_VALUES={
    ('D2','ST'):'0', ('D3','AN'):'192', ('A1','ST'):'1',
    ('A3','ST'):'0', ('A3','A2_block_16'):'1', ('B_fixed','ST'):'0',
    ('B_fixed','DY'):'1', ('B_progress_power_mean025','B4'):'1',
}
POINTS=('micro_tp','fp','auroc','ap','tp','micro_recall','recall','fpr','micro_at_05',
        'recall_at_05','macro_recall','macro_fpr')


def read(name):
    return csv_rows(results_path(name))


def curves(stability,quality,screening):
    by_arm=keyed(quality,'dataset','arm')
    gate=keyed([r for r in screening if r['omitted']=='ALL'],'arm')
    require(set(AXES)=={r['axis'] for r in stability},'missing registered parameter axis')
    seen=Counter()
    for ds in DS:
        for axis in stability:
            name=axis['axis']
            members=axis['members_in_order'].split('|')
            new=set(axis['new_members_in_order'].split('|'))
            before=None
            for index,a in enumerate(members,1):
                q=by_arm[ds,a]
                value=EXTRA_VALUES.get((name,a),GRID[a]['value'])
                require(before is None or float(value)>before, 'nonmonotonic parameter series')
                before=float(value)
                role='endpoint' if a not in new else GRID[a]['role']
                item=dict(dataset=ds,axis=name,step=index,parameter_value=value,arm=a,curve_role=role,
                          screened=(gate[a]['status'] if a in gate and ds=='VisA' and a in new else ''),
                          micro=q['micro'],normal=q['normal'],positive=q['positive'])
                item.update({k:q[k] for k in POINTS})
                if a in new:
                    seen[ds,a]+=1
                yield item
    require(all(seen[ds,a]==(2 if a=='B4' else 1) for a in gate for ds in DS),'missing curve points')


def comparison(tables,origins):
    qs=keyed(tables['quality'],'dataset','arm')
    bounds=keyed([r for r in tables['arm_intervals'] if r['category']=='ALL'],'dataset','arm','metric')
    gate=keyed([r for r in tables['screening'] if r['omitted']=='ALL'],'arm')
    robust=keyed(tables['readout_stability'],'arm')
    cost=keyed(tables['logical_inputs'],'dataset','arm')
    count=defaultdict(Counter)
    for rec in tables['thresholds']:
        ds,a=rec['dataset'],rec['arm']
        count[ds,a].update({k:int(rec[k]) for k in ('n','ties','false_positives')})
    cov=keyed([r for r in tables['coverage'] if r['subset']=='micro' and r['prefix'] in ('192','576')],
              'dataset','arm')
    maps=keyed([r for r in tables['localization_to_alarm'] if r['subset']=='micro'],'dataset','arm')
    transitions=keyed(tables['transitions'],'dataset','left','right','subset')
    pairs=keyed(tables['paired_intervals'],'dataset','left','right')
    require(len(qs)==64*len(DS) and len(gate)==46 and len(robust)==46,'reference inventory')
    for ds in DS:
        for a in ALL:
            q=qs[ds,a]
            x=cost[ds,a]
            cols=dict(dataset=ds,arm=a,role=x['role'],family=x['family'],parameter=GRID[a].get('parameter',''),
                      value=GRID[a].get('value',''),source=x['source'],cal_run=origins[ds,a,'cal'],
                      test_run=origins[ds,a,'test'],entry_rows=x['entry_rows'],expert=x['expert'])
            t=count[ds,a]
            cols.update(cal_n=t['n'],cal_ties=t['ties'],cal_fp=t['false_positives'],
                        micro=q['micro'],normal=q['normal'],positive=q['positive'])
            for key in POINTS:
                cols[key]=q[key]
                b=bounds[ds,a,key]
                require(float(q[key])==float(b['point']),'mismatched point estimates')
                cols[key+'_low']=b['low']
                cols[key+'_high']=b['high']
            cols.update(test_gate=gate[a]['status'] if ds=='VisA' and a in gate else '',
                        omissions_pass=robust[a]['omit_pass'] if ds=='VisA' and a in gate else '')
            for ref in ('ST','AN','V','AP192','D'):
                prefix=ref.lower()+'_'
                if a==ref:
                    continue
                for metric in ('micro_tp','fp','auroc','ap'):
                    cols[prefix+metric+'_delta']=pairs[ds,a,ref][metric+'_delta']
                for subset in ('micro','normal','positive'):
                    row=transitions[ds,a,ref,subset]
                    cols.update({prefix+subset+'_'+k:row[k] for k in ('rescued','lost')})
            if (ds,a) in cov:
                cols.update({'micro_'+k:cov[ds,a][k] for k in ('any_hit','area','all_cells','full_but_missed')})
            if (ds,a) in maps:
                cols.update({k:maps[ds,a][k] for k in ('signal','cell_auroc','max_auroc_all_classes')})
            yield cols


def origins():
    out={}
    for ds in DS:
        for phase in ('cal','test'):
            for a in ALL:
                old=a in HISTORY
                direct=GRID[a].get('query_tokens')=='NA'
                folder=previous(tag_for(ds,phase)) if old else run_dir(('expert-' if direct else '')+phase+'-'+ds)
                out[ds,a,phase]=folder.name
    return out


def markdown(rows):
    """Render the registered order without ranking across datasets or comparing detector budgets."""
    by=keyed(rows,'dataset','arm')
    require(set(by)=={(d,a) for d in DS for a in ALL},'incomplete comparison')
    lines=['# E006 三库全量对照','',
           '[报告](../REPORT.md) · [含区间与差值的长表](comparison.csv) · [逐产品](statistics/by_product.csv) · '
           '[配对区间](paired_intervals.csv) · [参数定义](../matrix.csv) · [外部对照](../industrial.csv)','',
           'local-measurement。按登记顺序列出全部 64 项。每格依次列 **微小缺陷检出数 / 正常误报数 / 全部异常检出数**，微小图已计入全部异常。'
           '右侧两数为产品等权的图级 AUROC 和 AP，均以百分数表示。KSDD2 微小组只有 8 张，只看原数。','']
    counts=[]
    for d in DS:
        keys={tuple(str(by[d,a][k]) for k in ('micro','normal','positive')) for a in ALL}
        require(len(keys)==1,'arm populations differ')
        counts.append(f'{d} '+ ' / '.join(keys.pop()))
    lines+=['三项计数的分母依次为 '+'，'.join(counts)+'。阈值按配置、产品分别从正常校准图确定。','',
            '“双过”指 VisA 同时满足对 ST 和 AN 的三项条件，“仅 ST”指只通过 ST，“未过”指未通过 ST。'
            '“—”表示不参与内部筛查。[筛查定义](../PLAN.md) 与 [移除产品复查](statistics/leave_one_product.csv) 可分别查阅。','',
            'D 全留 576 行。两项直接检测器不经过语言模型，其余均给 Qwen 192 个原行。'
            '前五项复用已核验的逐图记录。外部热图有额外一次视觉前向。[计算范围](statistics/logical_inputs.csv) 分列。']
    gates={'pass':'**双过**','st_only':'仅 ST','fail':'未过','':'—'}
    groups=(('单宿主对照',ALL[:13]),('多样性与配额',ALL[13:26]),('异常度',ALL[26:45]),
            ('抑制强度与时机',ALL[45:59]),('外部检测与热图选点',ALL[59:]))
    for title,arms in groups:
        lines+=['',f'## {title} · {len(arms)} 项','',
                '| 配置 | 角色 | VisA | AUC / AP | 筛查 | MVTec AD | AUC / AP | KSDD2 | AUC / AP |',
                '|---|---|---:|---:|---|---:|---:|---:|---:|']
        for a in arms:
            role={'sensitivity':'参数','anchor':'**代表**','control':'对照'}.get(GRID[a].get('role'))
            if a in ALL[59:]:
                role='检测' if a in ALL[59:61] else '热图'
            require(role is not None and (a in ANCHORS)==(role=='**代表**'),'wrong arm role')
            cols=['`'+a+'`',role]
            for d in DS:
                r=by[d,a]
                cols.append(' / '.join(str(r[k]) for k in ('micro_tp','fp','tp')))
                cols.append(' / '.join(f'{100*float(r[k]):.2f}' for k in ('auroc','ap')))
                if d=='VisA':
                    cols.append(gates[r['test_gate']])
            lines.append('| '+' | '.join(cols)+' |')
    lines+=['','B1、B2、B3、B5 依次为固定 β 的 0.1、0.25、0.5、0.75。B4 是线性终值 0.5，B6 是局部计数 4。'
            '[曲线数据](curves.csv) 同时列出共享端点及 B4 在两条轴上的位置。']
    return ('\n'.join(lines)+'\n').encode()


def write(verify=False):
    fields=('quality','arm_intervals','thresholds','logical_inputs','coverage','localization_to_alarm',
            'paired_intervals','transitions','screening','stability','readout_stability')
    tables={k:read(k) for k in fields}
    output={
        'comparison':list(comparison(tables,origins())),
        'curves':list(curves(tables['stability'],tables['quality'],tables['screening'])),
    }
    stats={k:checked_csv(results_path(k),rows,verify) for k,rows in output.items()}
    path=HERE/'results/MATRIX.md'
    raw=markdown(output['comparison'])
    if not verify and not path.exists():
        with path.open('xb') as fp:
            fp.write(raw)
    require(path.read_bytes()==raw,'matrix changed')
    stats['matrix']=dict(rows=64,bytes=len(raw),sha256=sha(raw))
    return stats


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    print(write(parser.parse_args().verify))

