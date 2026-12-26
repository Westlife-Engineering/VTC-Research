"""One offline HTML file. Only aggregate measurements enter its inline JSON."""
from __future__ import annotations
import json
from html import escape
import pandas as pd

from .figures import NAMES, CATEGORIES, number
from .provenance import ARMS, BASE, checked


def development(study):
    values = ['coverage','miss','ap','false_open','p50_ms','p95_ms','gated_coverage','gated_actual',
              'tiny_open','saved_windows','iauroc','tiny_images_scored','tiny_groups_scored','tiny_regions_scored']
    # Suppress within-slice differences when fewer than five groups change.
    origin=checked(study.path/'scored/images.pkl',study.score['files']['images.pkl'])
    raw=pd.read_pickle(origin)
    tiny=raw[raw.method.isin(BASE)&raw.area.eq(10)&raw.hot.eq(1)&raw.ref.eq('main')&raw.kind.eq('tiny')].copy()
    del raw
    tiny['gated']=tiny.coverage*tiny.opened
    groups=tiny.groupby(['db','category','arm','method','group'])[['coverage','gated']].mean().reset_index()
    groups['family']=groups.method.str[0]
    keys=['db','category','arm','group','family']
    ref=groups.merge(study.main[['arm','family','opponent']],on=['arm','family'],validate='many_to_one')
    ref=ref[ref.method.eq(ref.opponent)][keys+['coverage','gated']]
    joint=groups.merge(ref,on=keys,suffixes=('','_control'),validate='many_to_one')
    assert len(joint)==len(groups)
    for col in ['coverage','gated']:
        joint[col+'_changed']=(joint[col]-joint[col+'_control']).abs().gt(1e-12).astype('int64')
    change_cols=['coverage_changed','gated_changed']
    scope = {}
    all_rows = study.scored('timing.csv')
    timing = all_rows[all_rows.method.isin(BASE)].groupby(['db','arm','method']).ms.quantile([.5,.95]).unstack()
    database = study.primary[study.primary.db!='equal-db'].merge(
        timing.rename(columns={.5:'p50_ms',.95:'p95_ms'}).reset_index(),on=['db','arm','method'],validate='one_to_one')
    classes = study.classes
    classes = classes[classes.area.eq(10)&classes.hot.eq(1)&classes.ref.eq('main')&classes.method.isin(BASE)]
    classes = classes.merge(study.times[['category','arm','method','p50_ms','p95_ms']],on=['category','arm','method'],validate='one_to_one')
    for name, table in [('equal-db',study.base),*database.groupby('db'),*classes.groupby('category')]:
        data = table.set_index(['method','arm'],verify_integrity=True)
        assert len(data)==128 and not data[values].isna().any().any()
        subset=joint if name=='equal-db' else joint[joint.db.eq(name)|joint.category.eq(name)]
        counts=subset.groupby(['method','arm'])[change_cols].sum()
        data=data.join(counts,validate='one_to_one')
        assert data[change_cols].notna().all().all()
        scope[name]={m:data.loc[m].loc[list(ARMS),values+change_cols].round(8).values.tolist() for m in BASE}
    roles=study.base.drop_duplicates('method').set_index('method').role.to_dict()
    opponents={r.family+r.arm:r.opponent for r in study.main.itertuples(index=False)}
    return dict(rows=scope,roles=roles,opponents=opponents)


def confirmation(study, file):
    data=study.base.set_index(['arm','method'],verify_integrity=True)
    main=study.main.set_index(['family','arm'],verify_integrity=True)
    def two(a,b,attribute):
        return number(a[attribute])+' / '+number(b[attribute])
    rows=[]
    for f in 'QR':
        for arm in ARMS:
            p=main.loc[(f,arm)]
            a,b=data.loc[(arm,p.candidate)],data.loc[(arm,p.opponent)]
            cols=[f+' · '+arm,p.candidate+' / '+p.opponent,two(a,b,'coverage'),two(a,b,'miss'),
                  two(a,b,'gated_coverage'),two(a,b,'gated_actual'),two(a,b,'false_open'),
                  '推荐' if p.gate_result=='recommended' else '不推荐']
            rows.append('<tr>'+''.join('<td>'+escape(c)+'</td>' for c in cols)+'</tr>')
    size=study.accept['metrics']
    yes=int(study.main.confirmation.eq('confirmed').sum())
    gate=int(study.main.gate_result.eq('recommended').sum())
    return f'''
<section id="confirm">
  <div class="scope"><strong>{yes} / 8 项固定窗比较通过</strong><span>按需开窗推荐 {gate} 项　·　{size['tiny_images']} 张微小图　·　{size['tiny_groups']} 个独立组</span></div>
  <div class="chart">{file.read_text(encoding='utf8')}</div>
  <h2>开窗后还剩多少覆盖？</h2>
  <p>每格先列候选，再列简单对手，均为百分数。未开窗的微小图计零覆盖。面积在全部图上统计，误开只看正常图。</p>
  <div class="scroll"><table id="gates"><thead><tr>
  <th>档位</th><th>候选 / 对手</th><th>固定覆盖</th><th>完全漏窗</th><th>门控覆盖</th><th>复看面积</th><th>正常误开</th><th>按需复看</th>
  </tr></thead><tbody>{''.join(rows)}</tbody></table></div>
  <p class="note">只有固定窗通过、门控后覆盖仍增加、实占面积不升，而且正常误开增量不超过 2 个百分点，才推荐按需复看。确认集与开发集查询组互斥。Real-IAD 曾在其他实验使用，本次不能视作外部盲测。</p>
</section>'''


def render(studies, destination):
    payload = {s.stage:development(s) for s in studies if s.stage!='P3'}
    names = {'equal-db':'两库等权','a2':'MVTec AD 2','real':'Real-IAD 1024',**CATEGORIES}
    data=json.dumps(dict(dev=payload,methods=NAMES,names=names),ensure_ascii=False,separators=(',',':'),allow_nan=False)
    assert '</script' not in data
    final=next((s for s in studies if s.stage=='P3'),None)
    section=confirmation(final,destination.parent/'P3/confirmation.svg') if final else ''
    nav='<button id="p3" aria-pressed="true">冻结复核</button>' if final else ''
    html=TEMPLATE.replace('@@NAV@@',nav).replace('@@CONFIRM@@',section).replace('@@DATA@@',data)
    destination.write_text(html,encoding='utf8')


TEMPLATE = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>工业微小缺陷定位 · E002</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f8f8;color:#122a37;font:15px/1.65 "Noto Sans CJK SC","Microsoft YaHei","WenQuanYi Zen Hei",Arial,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1280px,96%);margin:0 auto;padding:40px 16px 80px}
header{display:flex;justify-content:space-between;align-items:flex-end;gap:20px;flex-wrap:wrap;padding-bottom:24px;border-bottom:2px solid #122a37;margin-bottom:22px}
.brand{font:700 13px/1.5 Arial,sans-serif;color:#00675c;letter-spacing:.13em}
h1{font-size:clamp(25px,3vw,37px);line-height:1.3;letter-spacing:.01em;margin:9px 0 5px}h2{font-size:22px;margin:32px 0 5px}
p{margin:4px 0 14px}p,.scope span,.controls label{color:#495e6c}
button,select{font:inherit;line-height:1.2;color:#122a37;background:#fff;border:1px solid #b4c2ca;border-radius:5px;padding:10px 15px;cursor:pointer}
button:hover,select:hover{border-color:#007668}button[aria-pressed=true]{background:#123a44;color:white;border-color:#123a44}button:focus-visible,select:focus-visible{outline:3px solid #1085ad;outline-offset:2px}
nav,.buttons{display:flex;gap:6px;flex-wrap:wrap}.scope{display:flex;align-items:baseline;column-gap:24px;row-gap:4px;flex-wrap:wrap;margin:12px 0 16px}
.scope strong{font-size:20px}.note{font-size:14px;margin-top:14px;max-width:94ch}
.chart,.scroll{border:1px solid #dbe2e5;background:white;border-radius:7px;overflow:auto}
.chart svg{width:100%;min-width:900px;height:auto;display:block}
.controls{display:flex;gap:18px;align-items:end;flex-wrap:wrap;border-bottom:1px solid #d3dde1;padding-bottom:18px;margin-top:12px}
.controls label{display:flex;flex-direction:column;gap:4px;font-size:13px}.controls select{font-size:15px;width:max-content;max-width:100%}
table{border-collapse:separate;border-spacing:0;width:100%;font-size:14px;white-space:nowrap}
th,td{padding:12px 13px;text-align:right;border-bottom:1px solid #e3e9eb;vertical-align:middle}
thead th{background:#e9f0f2;font-weight:600;color:#223f4f;position:sticky;top:0;z-index:2}
tr:last-child td,tr:last-child th{border-bottom:0}tr:hover td,tr:hover th{background:#f1f8f7}
#matrix{min-width:945px}#matrix th:first-child{position:sticky;left:0;background:#f4f7f7;z-index:1;text-align:left}#matrix thead th:first-child{z-index:3;background:#e9f0f2}
#matrix th:first-child b{font-size:17px;margin-right:9px}
#matrix thead span{font-size:13px;color:#526977;margin-left:10px;font-weight:400}
#matrix strong{font-size:21px;min-width:70px;display:inline-block;letter-spacing:.01em}
#matrix .delta{font-size:14px;min-width:82px;display:inline-block}
#matrix .aux{color:#405966;font-size:13px;line-height:1.65}
#matrix .against{box-shadow:inset 3px 0 0 #92b1bd;background:#f0f6f8}
.positive{color:#00695c}.negative{color:#a13d2e}
#matrix .sub{display:flex;align-items:center;justify-content:space-between;gap:10px;color:#536472;font-size:12px;font-weight:400}
#grid{max-height:73vh}#gates td:nth-child(2){font-weight:600}
footer{border-top:1px solid #cfdbdd;color:#526977;margin-top:26px;padding-top:16px;font-size:13px}
[hidden]{display:none!important}
@media(max-width:690px){main{padding:24px 5px 50px}header{gap:12px}.controls{gap:10px}.scope strong{font-size:18px}#matrix th:first-child{position:static}#matrix td{padding:8px}.note{font-size:13px}}
</style>
</head>
<body><main>
<header><div><div class="brand">E002　/　SIGNAL LOCALIZATION</div><h1>工业微小缺陷定位</h1>
整图输入　·　两个不重叠方窗　·　最多覆盖原图 10%</div>
<nav aria-label="实验阶段">@@NAV@@<button id="dev">四档开发结果</button></nav></header>
@@CONFIRM@@
<section id="development" hidden>
<div class="controls">
<label>样本<select id="stage"></select></label>
<label>范围<select id="scope"></select></label>
<div class="buttons" aria-label="观测权限"><button id="Q" aria-pressed="true">单图 Q</button><button id="R" aria-pressed="false">单参考 R</button></div>
<label>显示指标<select id="endpoint"><option value="fixed">固定双窗</option><option value="gate">按需开窗</option></select></label>
<label>方法排序<select id="order"><option value="id">方法编号</option><option value="0">按 L 覆盖率</option><option value="1">按 M 覆盖率</option><option value="2">按 H 覆盖率</option><option value="3">按 N 覆盖率</option></select></label>
</div>
<div class="scope" id="sizes" aria-live="polite"></div>
<p id="guide"></p>
<div class="scroll" id="grid" tabindex="0"><table id="matrix"><thead></thead><tbody></tbody></table></div>
<p class="note" id="explain"></p>
</section>
<footer>区域有至少一半像素入窗即算覆盖。先在图内平均，再对场景或工件、类、库依次等权。完全漏窗指微小图的所有缺陷均未触及。L、M、H 由同一原图直接等比缩放，N 保留发布像素。实占面积与推理提速没有直接换算关系。</footer>
</main>
<script>
'use strict';
const DATA=@@DATA@@;
const el=id=>document.getElementById(id);
const arms=['L','M','H','N'],pct=v=>(100*v).toFixed(2);
let family='Q';
function activate(id,state){if(el(id))el(id).setAttribute('aria-pressed',String(state))}
function page(verify){
 if(el('confirm'))el('confirm').hidden=!verify;
 el('development').hidden=verify;activate('p3',verify);activate('dev',!verify);
}
function scopes(){
 const n=el('scope').value;
 el('scope').replaceChildren();
 Object.keys(DATA.dev[el('stage').value].rows).forEach(k=>el('scope').add(new Option(DATA.names[k],k)));
 if(Object.hasOwn(DATA.dev[el('stage').value].rows,n))el('scope').value=n;
 refresh()
}
function trend(values){
 const coords=values.map((v,i)=>[5+24*i,30-28*v]);
 const colour=family==='Q'?'#007668':'#3850a4';
 return '<svg aria-hidden="true" width="82" height="34" viewBox="0 0 82 34"><path d="M5 30H77" stroke="#c7d3d8"/><polyline fill="none" stroke="'+colour+'" stroke-width="2.4" points="'+coords.map(p=>p.join(',')).join(' ')+'"/>'+coords.map(p=>'<circle r="2.6" fill="'+colour+'" cx="'+p[0]+'" cy="'+p[1]+'"/>').join('')+'</svg>'
}
function refresh(){
 const stage=el('stage').value, view=DATA.dev[stage], rows=view.rows[el('scope').value];
 const gate=el('endpoint').value==='gate',pos=gate?6:0;
 const opp=arms.map(a=>view.opponents[family+a]);
 let methods=Object.keys(rows).filter(m=>m.startsWith(family));
 const support=rows[methods[0]][0].slice(11);
 el('sizes').innerHTML='<strong>'+DATA.names[el('scope').value]+'</strong><span>'+support[0]+' 张微小图　·　'+support[1]+' 个独立组　·　'+support[2]+' 个区域</span>';
 const index=el('order').value;
 if(index!=='id')methods.sort((x,y)=>rows[y][+index][pos]-rows[x][+index][pos]||x.localeCompare(y));
 el('guide').textContent=(gate?'门控覆盖率':'固定覆盖率')+'与同档简单对手的差值。蓝灰底标出对手。'+(gate?'未开窗计零覆盖。':'漏窗、像素 AP 和正常误开以百分数表示。');
 document.querySelector('#matrix thead').innerHTML='<tr><th>方法与四档趋势</th>'+arms.map((a,i)=>'<th>'+a+'<span>对 '+opp[i]+'</span></th>').join('')+'</tr>';
 const role={frequency:'频域候选',simple:'简单对手','full-ranking-only':'完整排名'};
 document.querySelector('#matrix tbody').innerHTML=methods.map(m=>{
 const name='<b>'+m+'</b>'+DATA.methods[m]+'<div class="sub">'+role[view.roles[m]]+trend(rows[m].map(r=>r[pos]))+'</div>';
 return '<tr><th scope="row">'+name+'</th>'+rows[m].map((r,i)=>{
 const diff=100*(r[pos]-rows[opp[i]][i][pos]);
 const nChanged=r[gate?15:14];
 const cls=nChanged<5?'':diff>=.005?'positive':diff<=-.005?'negative':'';
 const diffText=m===opp[i]?'对手':nChanged<5?nChanged+' 组变化':(diff>=.005?'+':'')+(Math.abs(diff)<.005?'0.00':diff.toFixed(2))+' pp';
 const cost=gate?'正常误开 '+pct(r[3])+' · 省 '+r[9].toFixed(2)+' 窗/图':'P50 / P95　'+r[4].toFixed(1)+' / '+r[5].toFixed(1)+' ms';
 const aux=gate?'微小开窗 '+pct(r[8])+' · 面积 '+pct(r[7]):'漏窗 '+pct(r[1])+' · AP '+pct(r[2])+' · 误开 '+pct(r[3]);
 return '<td class="'+(m===opp[i]?'against':'')+'"><strong>'+pct(r[pos])+'%</strong><span class="delta '+cls+'">'+diffText+'</span><div class="aux">'+aux+'<br>'+cost+'</div></td>'
 }).join('')+'</tr>'
 }).join('');
 el('explain').textContent=(stage==='P2a'?'首轮只有一个 Real-IAD 类，结果只作描述。':'七类开发选优在固定双窗下完成。')+'切换范围、指标或排序不会改变已锁定的对手。pp 表示百分点。变化组少于五组时，以变化组数代替差值。每类校准独立，正常误开是另设门限的开窗比例。'+(gate?'平均面积和节省窗数按所有图计算。':'计时对抽样组的四次独占 GPU 测量合并取分位数。');
 el('grid').scrollTop=0;el('grid').scrollLeft=0;
}
['Q','R'].forEach(f=>el(f).onclick=()=>{family=f;activate('Q',f==='Q');activate('R',f==='R');refresh()});
Object.keys(DATA.dev).reverse().forEach(s=>el('stage').add(new Option(s==='P2b'?'P2b 七类开发':'P2a 首轮开发',s)));
el('stage').onchange=scopes;
['scope','endpoint','order'].forEach(k=>el(k).onchange=refresh);
if(el('p3'))el('p3').onclick=()=>page(true);
el('dev').onclick=()=>page(false);
scopes();page(!!el('p3'));
</script></body></html>'''
