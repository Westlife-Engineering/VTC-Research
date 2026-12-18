"""Summarize published P61 controls, products and transition counts. No extra selection."""
from compare_results import rows, table, OV, DS, publish
from collections import defaultdict, Counter
from argparse import ArgumentParser
from math import isclose


def groups(folder):
    by={(r['dataset'],r['arm']):r for r in rows(folder/'endpoints.csv')}
    product={(r['dataset'],r['product'],r['arm']):r for r in rows(folder/'products.csv')}
    paired={(r['position'],r['dataset'],r['baseline'],r['metric']):r for r in rows(folder/'paired.csv')}
    transfers={(r['position'],r['dataset'],r['reference'],r['subset']):r for r in rows(folder/'transfers.csv')}
    out=[]; local=[]; branches=[]
    for d in DS:
        names=[a for k,a in by if k==d and by[k,a]['kind']!='P61']
        prod=[tag for k,tag,a in product if k==d and a=='AP192']
        assert len(names)==30
        for ident in ('160510','160690','36231','36096'):
            primary=by[d,ident]
            for a in names:
                other=by[d,a]
                p=paired[ident,d,a,'AP' if d=='KSDD2'else 'micro']
                item=dict(choice=ident,dataset=d,arm=a,kind=other['kind'],wins=p['joint_success'])
                for m in ('micro','fp','tp','AUROC','AP'):
                    item[m]=float(other[m])
                    item[m+'_delta']=float(primary[m])-item[m]
                    if m in (('AP',)if d=='KSDD2'else ('micro','fp','AUROC')):
                        v=paired[ident,d,a,m]
                        assert v['joint_success']==p['joint_success']
                        assert all(isclose(float(v[field]),float(r[m]),abs_tol=1e-12)for field,r in [('choice',primary),('reference',other)])
                        assert isclose(item[m+'_delta'],float(v['delta']),abs_tol=1.e-12)
                if d=='KSDD2':assert item['AP_delta']>0
                else:assert item['micro_delta']>0 and item['fp_delta']<=0 and item['AUROC_delta']>=-1e-14
                out.append(item)
            for tag in prod:
                a,b=(product[d,tag,i] for i in (ident,'AP192'))
                delta={k:float(a[k])-float(b[k])for k in ('micro','fp','tp','AUROC','AP','cut')}
                local.append(dict(dataset=d,product=tag,choice=ident,**delta))
            for k in ('micro','fp','tp','AUROC','AP'):
                raw=[r[k] for r in local if r['dataset']==d and r['choice']==ident]
                assert isclose(sum(raw)/(len(raw) if k in ('AUROC','AP')else 1),
                               float(primary[k])-float(by[d,'AP192'][k]),abs_tol=1.e-12)
            cluster=defaultdict(Counter)
            for r in rows(folder/'routes.csv'):
                if r['dataset']==d and r['position']==ident:
                    arm=r['endpoint']
                    action='L' if arm.startswith('X_RO')else 'B' if arm=='A5_side_3'else 'U'
                    cluster[action].update({k:int(v) for k,v in r.items()if k not in ('position','dataset','endpoint')})
            assert set(cluster)=={'L','B','U'}
            for subset in ('normal','micro','anomaly'):
                t=transfers[ident,d,'AP192',subset]
                for field,key in [('added','only_choice'),('dropped','only_reference'),('n','n')]:
                    assert sum(v[subset+'_'+field]for v in cluster.values())==int(t[key])
            for label,v in cluster.items():
                branches.append(dict(choice=ident,dataset=d,route=label,**v))
    return out,local,branches


def markdown(out,local):
    md=['# P61 与同口径的 30 个配置','',
        '[结论与指标](../../COMPARISON.md) · [配对区间](choice/paired.csv) · [全量四个代表点](references.csv) · [分产品差值](products_delta.csv)','',
        '每格为微小检出 / 误报 / AUROC（%）。KSDD2 单列平均精度（%）。胜次为 160510 在各库 2,000 抽中同时赢该行主指标的次数。各行对照分别计胜。最后一行则要求同一次抽样里同时胜过 30 个对照。','',
        '| 配置 | VisA | MVTec | KSDD2 AP | 胜次 V / M / K |','|---|---:|---:|---:|---:|']
    data=[r for r in out if r['choice']=='160510']
    ref={r['arm']:{v['dataset']:v for v in data if v['arm']==r['arm']}for r in data}
    by={r['dataset']:r for r in rows(OV/'choice/endpoints.csv')if r['arm']=='160510'}
    def summarize(k,rs,count):
        v=[f"{int(float(rs[d]['micro']))} / {int(float(rs[d]['fp']))} / {100*float(rs[d]['AUROC']):.2f}" for d in DS[:2]]
        return '| '+' | '.join(['`'+k+'`',*v,f"{float(rs['KSDD2']['AP'])*100:.2f}",count])+' |'
    md.append(summarize('P61 · 160510',by,'参照点'))
    for label in ('control','static'):
        for name,q in ref.items():
            if q['VisA']['kind']!=label:continue
            md.append(summarize(name,q,' / '.join(q[d]['wins']for d in DS)))
    lines=rows(OV/'choice/paired.csv')
    def counts(group):
        return ' / '.join(next(r['joint_success'] for r in lines if r['dataset']==d and r['position']=='160510' and r['baseline']==group)for d in DS)
    for k,tag in [('max24','前 24 项'),('max30','全部 30 项')]:
        md.append('| '+tag+'共同 | — | — | — | '+counts(k)+' |')
    md.extend(['','## 分产品看 160510 减 AP192','',
               '微小检出、误报和总检出用张数。宏平均中的各个产品按本产品 AUROC 和 AP 计算，差值用百分点。单产品的前后差与删除一个产品后其他产品是否过线是两个问题。','',
               '| 数据集 | 产品 | 微小 | 误报 | 总检出 | AUROC | AP |','|---|---|---:|---:|---:|---:|---:|'])
    for r in local:
        if r['choice']=='160510':
            md.append('| '+' | '.join([r['dataset'],r['product'],*[f"{int(r[k]):+d}"if r[k]else '0'for k in ('micro','fp','tp')],
                                         *[f"{100*r[k]:+.2f}" for k in ('AUROC','AP')]])+' |')
    return '\n'.join(md)+'\n'


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    out,local,branches=groups(OV/'choice')
    for k,g in [('references',out),('products_delta',local),('branch_totals',branches)]:
        table(OV/(k+'.csv'),g,a.verify)
    publish(OV/'BASELINES.md',markdown(out,local),a.verify)
