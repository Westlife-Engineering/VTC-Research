"""Regenerate only the marked sections of REPORT.md from released CSVs."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = {'Fourier':'Fourier-0.67','P61':'P61','DINO':'DINO-guided'}
DS = {'VisA':'VisA','MVTec':'MVTec AD'}


def rows(name, **where):
    with (HERE/'results'/f'{name}.csv').open() as f:
        return [r for r in csv.DictReader(f) if all(r[k]==v for k,v in where.items())]


def table(cols, data):
    def line(vals):
        return '| ' + ' | '.join(map(str,vals)) + ' |'
    return '\n'.join([line(cols),line(['---']*len(cols)),*map(line,data)])


def rank(row,k):
    v = f"{float(row[k]):.2f}"
    mark={'1':'**','2':'*'}.get(row[k+'_compressed_rank'],'')
    return mark+v+mark


def interval(r,k):
    return f"{float(r[k]):+.2f} [{float(r[k+'_lower']):+.2f}, {float(r[k+'_upper']):+.2f}]"


def overview(ds):
    a=rows('main_results',dataset=ds)
    assert len(a)==6
    h=a[0]
    title=(f"### {DS[ds]} · {h['n_test']} 张\n\n"
           f"异常 {h['n_anomaly']} 张，其中微小 {h['n_tiny']} 张。正常 {h['n_normal']} 张。")
    metrics=['macro_auroc_pct','macro_ap_pct','recall_at_5fpr_pct','tiny_recall_at_5fpr_pct',
             'tiny_recall_pct','recall_pct','fpr_pct']
    body=table(['配置','行数','宏 AUROC','宏 AP','召回@5%','微小@5%','微小召回','全召回','FPR',
                '微小 TP','TP','FP','TN','FN'],
               [[NAMES.get(r['method'],r['method']),r['tokens'],*[rank(r,k) for k in metrics],
                 *[r[k] for k in ('tiny_tp','tp','fp','tn','fn')]] for r in a])
    return title+'\n\n'+body


def pairs():
    data=[]
    for r in rows('paired_comparison',category='ALL',subset='all_anomalies'):
        data.append([DS[r['dataset']],r['method']+' − '+r['reference'],
                     *[interval(r,k) for k in ('delta_auroc_pp','delta_ap_pp','delta_tiny_recall_pp','delta_fpr_pp')]])
    return table(['库','方向','Δ 宏 AUROC','Δ 宏 AP','Δ 微小召回','Δ FPR'],data)


def transitions():
    data=[]
    for r in rows('paired_comparison',category='ALL'):
        if (r['method'],r['reference']) not in [('Fourier','Vanilla'),('P61','Fourier')]:
            continue
        data.append([DS[r['dataset']],r['method']+' − '+r['reference'],
                     '微小' if r['subset']=='tiny_anomalies' else '全部',r['n'],r['both_detected'],
                     r['lost'],r['recovered'],r['both_missed'],f"{int(r['net_gain']):+d}",
                     f"{float(r['retention_pct']):.2f}"])
    return table(['库','方向','异常','n','共同检出','丢失','救回','共同漏检','净增','保留率 %'],data)


def diagnostics():
    out=[]
    for ds in DS:
        for subset,decision,label in [('normals','all','正常'),('all_anomalies','all','异常'),
                                      ('tiny_anomalies','alarmed','微小检出'),('tiny_anomalies','quiet','微小漏检')]:
            data=rows('fourier_diagnostics',dataset=ds,category='ALL',subset=subset,decision=decision)
            values=[]
            for r in data:
                fmt='{:.3f}' if r['metric']=='rms' else '{:.2%}'
                q1,med,q3=[fmt.format(float(r[k])) for k in ('q1','median','q3')]
                values.append(f'{med} [{q1}, {q3}]')
            out.append([DS[ds],label,data[0]['n'],*values])
    return table(['库','分组','n','低频能量占比','去 DC 能量占比','特征 RMS'],out)


def generate():
    content=(HERE/'REPORT.md').read_text()
    for name,block in [('main','\n\n'.join(overview(d) for d in DS)),('pairs',pairs()),
                       ('transitions',transitions()),('diagnostics',diagnostics())]:
        start,end=f'<!-- {name} -->',f'<!-- /{name} -->'
        assert content.count(start)==content.count(end)==1
        content=content.split(start)[0]+start+'\n\n'+block+'\n\n'+end+content.split(end)[1]
    (HERE/'REPORT.md').write_text(content)


if __name__=='__main__':
    generate()
