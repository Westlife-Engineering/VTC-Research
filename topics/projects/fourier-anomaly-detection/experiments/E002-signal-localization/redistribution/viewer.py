"""Build a self-contained, private-ID-free comparison table from checked CSV releases."""
from __future__ import annotations

import argparse
import json
from math import isfinite
from statistics import mean

if __package__:
    from .recheck import RESULTS, read, rows, check, keyed, flag
else:
    from recheck import RESULTS, read, rows, check, keyed, flag

DEST = RESULTS/'gpu39.html'
CLASSES = ('fabric','rice','sheet_metal','vial','bottle_cap','mint','usb_adaptor')
FIELDS = ('coverage','miss','gated_coverage')


def number(x):
    if x in ('',None):
        return None
    v = float(x)
    assert isfinite(v)
    return round(v,11) if not v.is_integer() else int(v)


def numeric(row,fields):
    return {k:number(row[k]) for k in fields.split()}


def class_metrics(load,extra,denominators):
    result = {}
    for r in load('tables/classes.csv.gz' if extra else 'tables/class_metrics.csv.gz'):
        if not extra and (float(r['hot'])!=1 or float(r['area'])!=10):
            continue
        c = r['category']
        assert r['db']==('a2' if CLASSES.index(c)<4 else 'real')
        if not extra:
            counts = [int(r['tiny_'+k+'_scored']) for k in ('groups','images','regions')]
            assert denominators.setdefault(c,counts)==counts
        k = (r['arm'],r['method'],r.get('rule'))
        group = result.setdefault(k,{})
        assert c not in group
        group[c] = [number(r[k]) for k in FIELDS]
    assert set(CLASSES)==set(denominators)
    assert list(map(sum,zip(*denominators.values())))==[212,388,784]
    return result


def dataset(short,folder,denominators):
    root = RESULTS/folder
    meta = read(root/'evidence.json')
    assert meta['development_only'] and meta['status']=='passed'
    def load(name):
        return list(rows(check(root,name,meta['published'][name])))
    extra = short=='R'
    classes = class_metrics(load,extra,denominators)
    appendix = RESULTS/'ties'
    audit = read(appendix/'evidence.json')
    assert audit['parents'][folder]['run']==meta['run'] and audit['development_only']
    def annotated(name):
        return rows(check(appendix,name,audit['published'][name]))
    sensitivity = keyed(annotated('peak.csv' if extra else 'main.csv'))
    effects = keyed(annotated('peak_effects.csv' if extra else 'contrasts.csv'),('arm','method','control'))
    def tie_id(row,method):
        if not extra:
            return method
        if row['method'] in ('Q01','Q11') and method in ('Raw_G','Peak_G','Mean_G'):
            return row['method']+('' if method=='Raw_G' else '_'+method[:-2])
    if not extra:
        time = keyed(load('timing.csv'))
        ranks = keyed(r for r in load('ranking_macro.csv') if r['db']=='equal-db')
        moves = keyed(load('transitions.csv'),('arm','method','control'))
        paired = keyed(load('decision.csv'))
        best = keyed(load('strongest.csv'))
    else:
        paired = keyed(load('decision.csv'),('arm','method','rule'))
    entries,comparisons = [],[]
    def identity(row):
        return dict(a=row['arm'],m=row['rule' if extra else 'method'],
                    f=row['method'] if extra else groups[row['arm'],row['method']])
    main = [r for r in load('main.csv') if r.get('role')!='geometry']
    if not extra:
        groups = {k:v['family'] for k,v in keyed(main).items()}
    for row in main:
        k = row['arm'],row['method']
        data = dict(**identity(row),**numeric(row,'coverage miss first gated_coverage'))
        metrics = classes[(*k,row.get('rule'))]
        data['byClass'] = [metrics[c] for c in CLASSES]
        for key,vals in zip(FIELDS,zip(*data['byClass']),strict=True):
            assert abs((mean(vals[:4])+mean(vals[4:]))/2-data[key])<2.e-10
        key = (row['arm'],tie_id(row,data['m']))
        if key[1]:
            assert abs(number(sensitivity[key]['coverage'])-data['coverage'])<2e-10
            data['t'] = numeric(sensitivity[key],'lo hi expected alternate tiny_multiple coverage_varies '
                                'joint_domains geometry_gap objective_gap ordering_gap')
        if extra:
            k = (*k,row['rule'])
            data.update(**numeric(row,'ties tiny_ties strict_high recovered lost_original lost_high gained_original'))
            if k in paired:
                data['pass'] = flag(paired[k]['fixed_all'])
                data['gate'] = flag(paired[k]['gated_all'])
                data['primary'] = flag(paired[k]['primary'])
        else:
            data.update(**numeric(row,'ap false_open gated_actual tiny_open'),
                        **numeric(ranks[k],'top01 auc'),**numeric(time[k],'p50_ms p95_ms'),
                        platform=time[k]['platform'])
            if k in paired:
                data['pass'] = flag(paired[k]['fixed_passed'])
                data['gate'] = flag(paired[k]['gated_passed'])
                data['primary'] = True
            if k in best:
                data['best'] = best[k]['control']
        entries.append(data)
    for row in load('contrasts.csv'):
        item = dict(**identity(row),c=row['control'],fixed=flag(row['fixed_support']),
                    **numeric(row,'delta ci_low ci_high a2 real without_vial change_groups'))
        key = (item['a'],tie_id(row,item['m']),tie_id(row,item['c']))
        if key in effects:
            v = effects[key]
            assert abs(number(v['observed'])-item['delta'])<2e-10
            item['tie'] = numeric(v,'delta ci_low ci_high without_vial')
        if extra:
            item.update(**numeric(row,'gain loss tiny_changed without_fabric unique_gain unique_loss'))
        else:
            t = moves[row['arm'],row['method'],row['control']]
            item.update(gain=int(t['gains']),loss=int(t['losses']),tiny_changed=int(t['different_windows']))
        comparisons.append(item)
    index = {(v['a'],v['f'],v['m']):v for v in entries}
    assert len(index)==len(entries)
    for p in comparisons:
        def row(name):
            return index[p['a'],p['f'],name]
        assert abs(row(p['m'])['coverage']-row(p['c'])['coverage']-p['delta'])<2e-10
    return dict(run=meta['run'],protocol=meta['protocol'],folder=folder,values=entries,pairs=comparisons,
                classes=[[c,*denominators[c]] for c in CLASSES],audit=audit['run'])


def lighting(records):
    folder = RESULTS/'illumination'
    meta = read(folder/'evidence.json')
    assert meta['development_only'] and meta['status']=='passed'
    for study in ('D','H'):
        prior = records[study]
        assert meta['parents'][prior['folder']]['run']==prior['run']
        assert meta['parents']['ties']['run']==prior['audit']
    details = []
    for q in rows(check(folder,'contrasts.csv',meta['published']['contrasts.csv'])):
        d = numeric(q,'normal_n tiny_n normal_01 normal_10 tiny_01 tiny_10 normal_open_base normal_open_other '
                    'tiny_open_base tiny_open_other coverage_base coverage_other gated_base gated_other '
                    'auc_base auc_other gate position gated_delta gated_expected_delta')
        assert abs(d['gate']+d['position']-d['gated_delta'])<2.e-10
        details.append(dict(a=q['arm'],m=q['method'],c=q['category'],l=q['light'],**d))
    assert len(details)==len({(d['a'],d['m'],d['c'],d['l']) for d in details})==840
    return dict(run=meta['run'],values=details)


def page():
    denoms = {}
    records = {k:dataset(k,v,denoms) for k,v in [('D','redistribution'),('H','harmonics'),('R','aggregation')]}
    records['D']['lighting'] = lighting(records)
    encoded = json.dumps(records,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    return TEMPLATE.replace('/*DATA*/',encoded)


TEMPLATE = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline';script-src 'unsafe-inline'">
<title>E002 · 频域定位比较表</title>
<style>
:root{color-scheme:light;--ink:#152f42;--muted:#506474;--line:#d4dfe4;--bg:#f1f5f6;--green:#066858;--amber:#a64115;--soft:#e4f3f0}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 system-ui,"Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}
header{background:#112f41;color:white;padding:28px 0 24px}main,.wrap{width:min(1184px,94%);margin:auto}
h1,h2,h3,p{margin:0}h1{font-size:clamp(23px,3vw,34px);letter-spacing:.02em}h2{font-size:18px}h3{font-size:15px}p{margin-top:5px}
.eyebrow{font-weight:700;color:#9fdacb;font-size:12px;letter-spacing:.1em}header p{color:#d1e3ed;font-size:14px}
section,aside{background:white;border:1px solid var(--line);border-radius:14px;padding:18px 20px;margin:16px 0}
button,select{font:inherit;color:inherit;border:1px solid #aabdc8;background:white;cursor:pointer;border-radius:7px;min-height:40px;padding:6px 13px}
button:hover,select:hover{border-color:#087466;color:#075c52;background:#e9f7f4}button:focus-visible,select:focus-visible,a:focus-visible{outline:3px solid #d38420;outline-offset:2px}
button[aria-pressed=true]{color:white;background:var(--green);border-color:var(--green);font-weight:650}
nav,.row,.controls,.detail,.scales{display:flex;gap:10px;align-items:center;flex-wrap:wrap}nav{margin:18px 0 4px}nav button{flex:1 1 auto;font-weight:600;font-size:15px}
.controls{align-items:flex-end;margin-bottom:11px;gap:16px}label{display:grid;gap:4px;flex:1;min-width:152px;font-weight:600;font-size:13px}
select{font-size:15px;font-weight:500;width:100%;min-width:0}small,.note,figcaption{font-size:13px;color:var(--muted)}.scales{gap:4px}
.scales button{min-width:43px}.top{display:grid;grid-template-columns:minmax(0,1.06fr) minmax(0,1fr);gap:16px}.top>*{margin:0;min-width:0}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:13px 0}.card{padding:10px 13px;border-radius:9px;background:#f1f6f7}
.card b{display:block;font-size:clamp(18px,2.2vw,25px)}.pos{color:var(--green)}.neg{color:var(--amber)}
.band{margin:8px 0;display:grid;grid-template-columns:34px minmax(65px,1fr) 136px;gap:8px;align-items:center;padding:8px;border-radius:8px;background:transparent;border:1px solid transparent;width:100%;text-align:left}
.band.active{background:var(--soft);border-color:#96c3b9}.plot{height:26px;background:linear-gradient(90deg,transparent 49.65%,#7d919d 49.65%,#7d919d 50.35%,transparent 50.35%);position:relative}
.line{height:3px;position:absolute;top:12px;background:currentColor}.dot{height:11px;width:11px;position:absolute;top:8px;transform:translateX(-50%);border:2px solid white;border-radius:50%;background:currentColor;box-shadow:0 0 0 1px currentColor}
.half{display:flex;justify-content:space-between;margin:4px 9px 2px 47px;padding-right:144px;font-size:12px;color:var(--muted)}
.range{text-align:right;font-size:14px;line-height:1.38}.range b,.range small{display:block}.info{background:#f5f8f9;padding:10px 12px;border-radius:8px;font-size:14px;margin-top:12px}
.scroll{overflow-x:auto;max-width:100%;margin:8px 0}table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap}
th,td{padding:8px 9px;border-bottom:1px solid #e4ecef;text-align:right}th{font-weight:600;color:var(--muted)}
th:first-child,td:first-child{text-align:left}.wide td:first-child,.wide th:first-child{position:sticky;left:0;background:white;box-shadow:1px 0 var(--line)}
tr.selected td{background:var(--soft)!important}tr.reference td{background:#fff5e7!important}
.jump{background:none;border:none;text-decoration:underline;text-decoration-style:dotted;padding:0;min-height:0;color:#005e58;font-size:14px;text-align:left}
.scroll.wide th{background:#f4f7f9}.metric td,.metric th{padding:5px 6px}.metric{font-size:13px}
.cell{display:inline-block;vertical-align:middle;width:60px;height:7px;background:#e0ebed;border-radius:3px;overflow:hidden;margin-right:10px}.cell i{background:#188272;height:100%;display:block}
.stack{display:flex;width:100%;overflow:hidden;border-radius:4px;min-width:120px;height:12px;background:#cddae0}
.stack i:nth-child(1){background:#197464}.stack i:nth-child(2){background:#637990}.stack i:nth-child(3){background:#c5733b}.stack i:nth-child(4){background:#7357a0}
code,.mono{font:13px/1.6 ui-monospace,monospace;overflow-wrap:anywhere}.mono{color:var(--muted)}a{color:var(--green);text-decoration-thickness:1px;text-underline-offset:3px}
footer{margin:12px 0 36px}footer a{margin-right:18px}details{font-size:14px;margin-top:12px}summary{cursor:pointer;font-weight:600}
@media(max-width:890px){.top{grid-template-columns:1fr}.cards{gap:6px}.controls{gap:10px}section,aside{padding:13px}.card{padding:8px}.card b{font-size:19px}}
@media(max-width:470px){nav{display:grid;grid-template-columns:1fr;width:100%}.cards{grid-template-columns:1fr 1fr}.card:first-child{grid-column:span 2}.band{grid-template-columns:20px 1fr 105px;padding:6px 2px}.half{padding-right:104px;margin-left:31px}.range small{font-size:11px}.metric{font-size:12px}label{flex-basis:100%}}
</style></head><body>
<header><div class="wrap"><div class="eyebrow">FOURIER ANOMALY DETECTION &nbsp; / &nbsp; E002 &nbsp; / &nbsp; GPU39</div>
<h1>微小缺陷能落进两个复核窗吗？</h1>
<p>P2b 开发组 · 两库七类 · 926 张查询 · 388 张微小图 · 212 个微小组 · 784 个域</p></div></header>
<main>
<nav id="tabs" aria-label="开发研究"></nav>
<section><div class="controls">
<label><span id="familyLabel">信息权限</span><select id="family"></select></label>
<label>候选<select id="candidate"></select></label><label>配对对照<select id="control"></select></label>
<div><small>分辨率档位</small><div class="scales" id="arms"></div></div>
</div><p class="note" id="intro"></p></section>
<div class="top">
<section><h2>半域覆盖差 <small>候选减对照，百分点</small></h2><div class="cards" id="kpi"></div>
<div id="bands" aria-label="四档点差及组级百分位区间"></div>
<p class="note">圆点为等权差，线段为组级重抽 2,000 次的 95% 百分位区间。有效变化少于五组或区间退化时只显示点。选择任一行可切换档位。</p>
<div class="info" id="decision" aria-live="polite"></div></section>
<section><h2 id="pairtitle">同档分项</h2><div id="pair" class="scroll"></div><p class="note" id="pairnote"></p></section>
</div>
<section><h2>覆盖差能否跨库保持？</h2><div class="scroll" id="direction"></div>
<p class="note">两库等权。完全漏窗指两窗都未碰到前景。Vial 仅一个微小场景。找回、丢失是 784 域上的原始计数，不能直接折算成组级覆盖差。</p>
<details><summary>逐类检查当前档位的覆盖、漏窗和开关影响</summary><div class="scroll" id="classes"></div>
<p class="note">分母仅计微小图。前三项是工件或场景组数、图数和域数。差值为候选减对照，单位为百分点。漏窗差为正表示漏掉更多图。</p></details></section>
<section id="sensitivity" hidden><h2>同分能改变判断吗？ <small>T · 固定热点</small></h2>
<p id="sensitivity-summary"></p><div class="scroll" id="sensitivity-data"></div>
<p class="note">备选键仅作一次扰动。期望按均匀随机全序计算。上下界取每张图全部合法贪心选择的极值，再按组汇总。这一范围与抽样置信区间含义不同。多解按无序窗对统计，末两列均以 388 张微小图为分母。R 仅复核 Q01 和 Q11 的 Peak 贪心对 Raw 与 Mean 贪心。</p>
<details><summary>同一对窗最多能覆盖多少域？</summary><div id="ceilings" class="scroll"></div>
<p class="note">保持网格与各自的打分规则不变，把两窗总分求到最大。每行依次分解 784 个域的数量。绿色为该联合解实际覆盖，灰蓝为几何上限造成的缺口，橙色为坚持总分最优还损失的数量，紫色为最优集合中因同分选择留下的差距。上界使用真值，仅限解释。</p></details></section>
<section><h2 id="title">方法全表</h2><div id="full" class="scroll wide"></div>
<p class="note" id="caption"></p></section>
<section><details><summary>I · 同一场景换光后，正常图和微小图会一起开窗吗？</summary>
<p class="note">这里单独选方法和类别，档位跟随上方。MVTec AD 2 的每个场景各光照一张，门槛只来自独立的标准光正常组。本页不合并光照做预测。Real-IAD 没有对应光照配对。</p>
<div class="controls"><label>原始方法<select id="light-method"></select></label>
<label>场景类别<select id="light-class"></select></label></div>
<p id="light-base"></p><div class="scroll" id="light-counts"></div>
<p class="note">每种光照与标准光逐场景配对。新增和解除分别是从关到开与从开到关的场景数。图分胜率按同类同光照的微小图与正常图两两比较，同分计半。</p>
<div class="scroll" id="light-changes"></div>
<p class="note">各项是非标准光减标准光的百分点差。按需覆盖变化等于开关贡献与固定窗覆盖贡献之和，分别用两次覆盖或两次开关的均值加权。后者还可能包含缺陷可见度和标注变化。末列用同分期望重复计算按需差，只作敏感性分析。</p>
<p><a href="../ILLUMINATION.md">光照诊断</a>　<a href="illumination/contrasts.csv">开关与覆盖分项</a></p>
</details></section>
<aside><h2>如何读表</h2>
<p>原图两个不重叠方窗，合计名义面积 10%。某个微小域至少一半的像素入窗即为覆盖。先在图内平均各域，再依次等权平均组内图、类内组、库内类和两个库。</p>
<p>同图背景前 1% 召回按缺陷域对全部背景的排名计算。整类像素 AP 在同一类别合并正常与异常图。覆盖、排序、门控和耗时回答不同问题。</p>
<p>这些比较重复使用开发样本。区间用于探索。原确认组保持冻结。通过一项配对仍须查看全部对照和去类复核。跨机、跨权限和不同研究的耗时不得直接相除。</p>
<details><summary>数据来源与证据</summary><div id="source"></div></details>
</aside>
<footer><a href="../GPU39.md">迁移复核</a><a href="../REDISTRIBUTION.md">D 结果</a><a href="../HARMONICS.md">H 结果</a><a href="../AGGREGATION.md">R 结果</a><a href="../TIES.md">T 复核</a><a href="../ILLUMINATION.md">I 复核</a><a href="README.md">全部证据</a></footer>
<noscript>需要使用浏览器的本地 JavaScript 功能。也可直接查阅上述报告和 CSV 表。</noscript>
</main>
<script id="data" type="application/json">/*DATA*/</script>
<script>
"use strict";
const records=JSON.parse(document.getElementById("data").textContent);
const names={D:"D　局部频谱与正常参考",H:"H　相位与正常变化",R:"R　固定热点改选窗"};
const family={Q:"Q · 仅查询图",K16:"K16 · 16 张正常参考"};
const armList=["L","M","H","N"];
const byId=k=>document.getElementById(k);
const set=(k,v)=>{byId(k).innerHTML=v};
const uniq=a=>Array.from(new Set(a));
const pct=n=>n==null?"—":(100*n).toFixed(2)+"%";
const ms=n=>n==null?"—":n.toFixed(2);
const pp=n=>n==null?"—":(n>=.00005?"+":"")+(Math.abs(n)<.00005?0:n*100).toFixed(2);
const signed=n=>'<span class="'+tone(n)+'">'+pp(n)+'</span>';
const tone=n=>n>.00005?"pos":n<-.00005?"neg":"";
const short=r=>r.replace("_J"," · 联合").replace("_G"," · 贪心");
const state={s:"D",f:"Q",m:"DPhaseLow",c:"DPhaseRMS",a:"M"};
function choose(id,items,v,dictionary){
 const k=items.includes(v)?v:items[0];
 if(!k)throw Error("empty choice "+id);
 set(id,items.map(x=>'<option value="'+x+'">'+(dictionary?.[x]||short(x))+'</option>').join(""));
 byId(id).value=k;
 return k;
}
function controls(){
 const s=state.s,r=records[s],extra=s==="R";
 let possibilities=extra?["Q11","Q01","Q19","FLapEnergy","DPhaseLow","DLapLow","K16Near","K16xCross"]:["Q","K16"];
 state.f=choose("family",possibilities,state.f,family);
 const pairs=r.pairs.filter(p=>p.f===state.f&&p.a===state.a);
 const methods=uniq(pairs.map(p=>p.m));
 const order=t=>r.values.find(v=>v.m===t&&v.a===state.a&&v.f===state.f)?.primary?0:1;
 methods.sort((a,b)=>order(a)-order(b)||a.localeCompare(b,"en"));
 state.m=choose("candidate",methods,state.m);
 const options=pairs.filter(p=>p.m===state.m).map(p=>p.c);
 state.c=choose("control",options,state.c);
 byId("familyLabel").textContent=extra?"冻结响应图":"信息权限";
 byId("intro").textContent={
  D:"低频能量是否超出仅强度、DC 与乱带？正常块对应后，谱的双向交叉能否超出距离？",
  H:"同一对应下分离二倍相位、幅值、有效位与正常特征的跨图复现性。仅与本轮指定对照池比较。",
  R:"Peak 读内含小窗的最大值，Mean 为同四窗均值。Axes 扣除行列效应，Shift 错置扣项。Raw 为原热点质量。输出均为两个原大小的窗。"
 }[s];
 set("tabs",Object.keys(names).map(x=>'<button data-study="'+x+'" aria-pressed="'+(s===x)+'">'+names[x]+'</button>').join(""));
 set("arms",armList.map(x=>'<button data-arm="'+x+'" aria-pressed="'+(state.a===x)+'">'+x+'</button>').join(""));
}
function table(cols,rows,cl=""){
 return '<table class="'+cl+'"><thead><tr>'+cols.map(k=>'<th>'+k+'</th>').join("")+'</tr></thead><tbody>'+rows.map(r=>'<tr class="'+(r.tag||'')+'">'+r.map(x=>'<td>'+x+'</td>').join("")+'</tr>').join("")+'</tbody></table>';
}
function chart(list){
 const limit=Math.max(.025,Math.ceil(Math.max(...list.flatMap(v=>[Math.abs(v.delta),Math.abs(v.ci_low),Math.abs(v.ci_high)]))*40)/40);
 const pos=n=>(50+n*50/limit).toFixed(3)+"%";
 const axis='<div class="half"><span>'+pp(-limit)+'</span><span>0</span><span>'+pp(limit)+'</span></div>';
 set("bands",axis+list.map(v=>{
   const ci=v.ci_low!=null;
   const bar=ci?'<span class="line" style="left:'+pos(v.ci_low)+';width:'+pos(v.ci_high-v.ci_low-limit)+'"></span>':"";
   const text=ci?"["+pp(v.ci_low)+", "+pp(v.ci_high)+"]":"区间不可估";
   return '<button class="band '+(v.a===state.a?'active':'')+'" data-arm="'+v.a+'"><b>'+v.a+'</b><span class="plot '+tone(v.delta)+'">'+bar+'<span class="dot" style="left:'+pos(v.delta)+'"></span></span><span class="range"><b>'+signed(v.delta)+'</b><small>'+text+'</small></span></button>';
 }).join(""));
}
function auditTies(x,y,p){
 const show=Boolean(x.t&&y.t);
 byId("sensitivity").hidden=!show;
 if(!show)return;
 let summary="贪心覆盖差从原键的 "+signed(x.coverage-y.coverage)+" 点变为全序期望下的 "+signed(x.t.expected-y.t.expected)+" 点。";
 if(p.tie){
   const ci=p.tie.ci_low==null?"组级区间不可估":"组级 95% 区间 ["+pp(p.tie.ci_low)+", "+pp(p.tie.ci_high)+"] 点";
   summary+=ci+"。去 Vial 后的期望差为 "+signed(p.tie.without_vial)+" 点。";
 }
 set("sensitivity-summary",summary);
 set("sensitivity-data",table(["方法","原键覆盖","备选键","全序期望","贪心下界","贪心上界","多解图","覆盖可变图"],
  [x,y].map(v=>[v.m,pct(v.coverage),pct(v.t.alternate),pct(v.t.expected),pct(v.t.lo),pct(v.t.hi),v.t.tiny_multiple,v.t.coverage_varies])));
 set("ceilings",table(["方法","784 域","联合覆盖","几何限制","热点目标","同分选择"],[x,y].map(v=>{
   const counts=["joint_domains","geometry_gap","objective_gap","ordering_gap"].map(key=>v.t[key]);
   const bar='<div class="stack" aria-hidden="true">'+counts.map(n=>'<i style="width:'+n*100/784+'%"></i>').join("")+'</div>';
   return [v.m,bar,...counts];
 })));
}
function lights(){
 const data=records.D.lighting.values;
 const method=choose("light-method",uniq(data.map(v=>v.m)),byId("light-method").value||"K16xCross");
 const cat=choose("light-class",uniq(data.map(v=>v.c)),byId("light-class").value||"fabric",
   {fabric:"Fabric",rice:"Rice",sheet_metal:"Sheet Metal",vial:"Vial"});
 const list=data.filter(v=>v.a===state.a&&v.c===cat&&v.m===method);
 const b=list[0];
 const fmt=(v,k,t)=>Math.round(v[k+"_open_"+t]*v[k+"_n"])+" / "+v[k+"_n"];
 const label=l=>({overexposed:"过曝",underexposed:"欠曝"}[l]||l);
 byId("light-base").textContent=state.a+" 档 · 标准光下，正常误开 "+fmt(b,"normal","base")+"，微小图开窗 "+fmt(b,"tiny","base")+"，图分胜率 "+pct(b.auc_base)+"，按需覆盖 "+pct(b.gated_base)+"。";
 set("light-counts",table(["光照","正常误开","新增 / 解除","微小开窗","新增 / 解除","图分胜率"],
    list.map(v=>[label(v.l),fmt(v,"normal","other"),v.normal_01+" / "+v.normal_10,fmt(v,"tiny","other"),v.tiny_01+" / "+v.tiny_10,pct(v.auc_other)])));
 set("light-changes",table(["光照","固定覆盖差","按需覆盖差","开关贡献","覆盖贡献","同分期望按需差"],
    list.map(v=>[label(v.l),signed(v.coverage_other-v.coverage_base),signed(v.gated_delta),signed(v.gate),signed(v.position),signed(v.gated_expected_delta)])));
}
function draw(){
 controls();
 lights();
 const {s,f,m,c,a}=state,r=records[s],extra=s==="R";
 const values=r.values.filter(v=>v.a===a&&v.f===f).sort((x,y)=>y.coverage-x.coverage||x.m.localeCompare(y.m));
 const x=values.find(v=>v.m===m),y=values.find(v=>v.m===c);
 const list=armList.map(k=>r.pairs.find(v=>v.a===k&&v.f===f&&v.m===m&&v.c===c));
 const p=list.find(v=>v.a===a);
 chart(list);
 auditTies(x,y,p);
 set("kpi",[["覆盖差",signed(p.delta)],["候选覆盖",pct(x.coverage)],["对照覆盖",pct(y.coverage)]].map(t=>'<div class="card"><small>'+t[0]+'</small><b>'+t[1]+'</b></div>').join(""));
 let verdict= x.primary ? (extra?"全部指定对照":"指定与最强对照合并判定")+(x.pass?"通过":"未通过")+"，门控"+(x.gate?"通过":"未通过") : "消融或迁移诊断，不能替代主方法";
 if(!extra&&x.best)verdict+="。本档指定池最强对照为 "+x.best;
 set("decision",'<b>'+a+' 档 · '+(p.fixed?'本项通过':'本项未通过')+'</b>　'+p.change_groups+' / 212 组有净变化。'+verdict+'。');
 const metrics=[["半域覆盖","coverage"],["完全漏窗 ↓","miss"],["首窗覆盖","first"],["按需覆盖","gated_coverage"]];
 if(extra)metrics.push(["高召回严格漏域","strict_high",1],["找回其中","recovered",1],["较 Raw 联合新增","gained_original",1],["较 Raw 联合丢失","lost_original",1],["微小图有并列","tiny_ties",1]);
 else metrics.push(["正常误开 ↓","false_open"],["实际开窗面积","gated_actual"],["背景前 1% 召回","top01"],["背景胜率","auc"],["整类像素 AP","ap"],["P50 毫秒","p50_ms",2],["P95 毫秒","p95_ms",2]);
 byId("pairtitle").textContent=a+" 档 · 同图对照";
 set("pair",table(["分项",short(m),short(c)],metrics.map(([title,key,type])=>{
   const fmt=type===1?String:type===2?ms:pct;return [title,fmt(x[key]),fmt(y[key])];
 }),"metric"));
 byId("pairnote").textContent=extra?"固定同一响应图、图分和开关。高召回指域内至少半数像素进入同图背景前 1% 对应阈值。严格漏域指无同分最优对能覆盖一半。":"正常误开以开发正常组为分母。P50 / P95 为每图整条查询链的毫秒数，含传输、两窗和开关，参考准备另列。";
 const cols=["档位","两库","A2","Real-IAD","去 Vial",...(extra?["去 Fabric"]:[]),"变化组","换窗图","找回域","丢失域"];
 set("direction",table(cols,list.map(v=>{
   let row=[v.a,signed(v.delta),signed(v.a2),signed(v.real),signed(v.without_vial),...(extra?[signed(v.without_fabric)]:[]),v.change_groups,v.tiny_changed,v.gain,v.loss];
   row.tag=v.a===a?"selected":"";return row;
 })));
 const labels=["A2 · Fabric","A2 · Rice","A2 · Sheet Metal","A2 · Vial","Real · Bottle Cap","Real · Mint","Real · USB Adaptor"];
 set("classes",table(["类别","组","图","域","候选覆盖","对照覆盖","覆盖差","漏窗差 ↓","按需覆盖差"],r.classes.map(([name,g,i,d],j)=>{
   const X=x.byClass[j],Y=y.byClass[j];
   return [labels[j],g,i,d,pct(X[0]),pct(Y[0]),signed(X[0]-Y[0]),pp(X[1]-Y[1]),signed(X[2]-Y[2])];
 })));
 byId("title").textContent=(family[f]||f)+"　/　"+a+" 档 · "+values.length+" 个读出";
 const headers=["读出","半域覆盖","完全漏窗 ↓","按需覆盖",...(extra?["找回严格漏域","丢失原联合域","并列微小图"]:["正常误开 ↓","背景前 1%","像素 AP","P50 (ms)","P95 (ms)"])];
 const can=new Set(r.pairs.filter(z=>z.f===f).map(z=>z.m));
 set("full",table(headers,values.map(v=>{
   const name=can.has(v.m)?'<button class="jump" data-pick="'+v.m+'">'+short(v.m)+'</button>':short(v.m);
   const bar='<span class="cell"><i style="width:'+pct(v.coverage)+'"></i></span>';
   const tail=extra?[v.recovered+" / "+v.strict_high,v.lost_original,v.tiny_ties]:[pct(v.false_open),pct(v.top01),pct(v.ap),ms(v.p50_ms),ms(v.p95_ms)];
   const row=[name+(v.primary?" · 主":""),bar+pct(v.coverage),pct(v.miss),pct(v.gated_coverage),...tail];
   row.tag=v.m===m?"selected":v.m===c?"reference":"";
   return row;
 })));
 byId("caption").textContent="按主覆盖排序。青色为候选，浅橙为对照。点击带下划线的读出可查看预先指定的配对。"+(extra?"找回分母属于同档同响应图的原联合解。":"各方法都复算。Q 与 K16 的信息权限不同。");
 const path=r.folder+"/";
 const audit=extra?"peak_effects":"contrasts";
 set("source",'<p class="mono">'+r.run+'<br>SHA-256　'+r.protocol+'<br>同分复核　'+r.audit+'</p><p>'+["main.csv","contrasts.csv","decision.csv","evidence.json"].map(t=>'<a href="'+path+t+'">'+t+'</a>').join("　")+'　<a href="ties/'+audit+'.csv">T 同分表</a></p>');
}
function switchStudy(s){
 Object.assign(state,{s},s==="R"?{f:"Q11",m:"Peak_J",c:"Raw_J"}:s==="H"?{f:"Q",m:"Harmonic",c:"HarmonicWeight"}:{f:"Q",m:"DPhaseLow",c:"DPhaseRMS"});
 draw();
}
document.addEventListener("click",ev=>{
 const b=ev.target.closest("button");if(!b)return;
 const {study,arm,pick}=b.dataset;
 if(study)return switchStudy(study);
 if(arm)state.a=arm;
 if(pick){state.m=pick;state.c=""}
 draw();
 if(pick)byId("candidate").scrollIntoView({block:"center"});
});
byId("family").onchange=ev=>{
 state.f=ev.target.value;
 if(state.s!=="R"){
  const normal=state.f==="K16";
  state.m=normal?(state.s==="D"?"K16xCross":"K16Bis"):(state.s==="D"?"DPhaseLow":"Harmonic");
  state.c=normal?"K16Near":(state.s==="D"?"DPhaseRMS":"HarmonicWeight");
 }
 draw();
};
byId("candidate").onchange=ev=>{state.m=ev.target.value;state.c="";draw()};
byId("control").onchange=ev=>{state.c=ev.target.value;draw()};
byId("light-method").onchange=byId("light-class").onchange=lights;
draw();
</script></body></html>
'''


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check',action='store_true')
    args = cli.parse_args()
    result = page().encode('utf8')
    if args.check:
        assert DEST.read_bytes()==result
    else:
        DEST.write_bytes(result)
    print('Rebuilt interactive comparison',len(result),'bytes')
