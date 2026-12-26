"""Build a self-contained development dashboard from the hash-checked compact tables."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import re

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
PUB = HERE/'results'
TOPICS = {
    'extension':('分解与正常库','BEMD','EXTENSION','三种模态分解、背景与周期估计、局部几何和多参考。辅助项只作机制对照。'),
    'frequency':('频带与位置','FBandBalance','FREQUENCY','对照频带、白化位置、颜色、稀有块、响应融合与正常外圈。Q 只看查询，K 另读正常库。'),
    'mechanism':('方向与协方差','APlus','MECHANISM','单图方向增强与多参考频带协方差分别检验。完整判据还需核对法线分层或正常图留一损失。'),
    'sifting':('筛分与相位','BFull','SIFTING','这里给出全部开发组。剔除已见的 97 组后还须复查方向，两个分母分别见报告。'),
    'dispersion':('定位与图分','PhiD','DISPERSION','七种图分使用同一 Q11 定位图。主要比较正常校准后的覆盖，另外两臂仅替换定位。'),
    'binding':('频带与对应位置','FPhaseChromaSum','BINDING','固定读出比较匹配频带，另用正常参考轮换与相位交叉项检验关联。各次轮换归入辅助读出，平均效果见报告。'),
    'postmap':('模型分数格','Connect','POSTMAP','使用模型第 16 块的归档分数格。模型已看过正常参考，耗时与纯 RGB 前置算子分开。'),
    'regrid':('同格频带重排','DctJoin','REGRID','同一模型分数集合按格内频带重排，开窗决定不变。另需无插值热点对照，见详细报告。')
}
ARMS = 'LMHN'
VIEWS = [(10,'coverage'),(10,'gated_coverage'),(5,'coverage'),(20,'coverage')]
KEY = ['arm','method','control']
LABEL = re.compile(r'[A-Za-z0-9_.-]+\Z')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pct(value):
    return None if pd.isna(value) else round(100*float(value),7)


def load_study(name):
    root = PUB/name
    info = json.loads((root/'evidence.json').read_bytes())
    assert info['study']==name and info['experiment']=='E002' and name in TOPICS
    for src,h in info['published'].items():
        assert sha(root/src)==h,src
    def table(file):
        assert file in info['published']
        return pd.read_csv(root/file,float_precision='round_trip')
    main = table('main.csv')
    raw = table('tables/macro_metrics.csv.gz')
    raw = raw[raw.hot.eq(1)].set_index(['arm','method','area','db'],verify_integrity=True).sort_index()
    paired = table('tables/paired.csv.gz').set_index([*KEY,'area','metric'],verify_integrity=True).sort_index()
    contrast = table('contrasts.csv').set_index(KEY,verify_integrity=True).sort_index()
    categories = ['fabric','rice','sheet_metal','vial','bottle_cap','mint','usb_adaptor']
    classes = table('tables/class_metrics.csv.gz')
    assert set(classes.category)==set(categories) and classes.hot.eq(1).all()
    assert (classes.db=='a2').equals(classes.category.isin(categories[:4]))
    supports = classes[['category','tiny_groups_scored','tiny_images_scored','tiny_regions_scored']].drop_duplicates()
    supports = supports.set_index('category',verify_integrity=True).loc[categories]
    # Only display existing class rates. Confirm their equal-class means against both databases.
    cls = {}
    for a,m in VIEWS:
        sub = classes[classes.area.eq(a)].pivot(index=['arm','method'],columns='category',values=m)[categories]
        for cols,key in [(categories[:4],'a2'),(categories[4:],'real')]:
            pd.testing.assert_series_equal(sub[cols].mean(axis=1,skipna=False).sort_index(),
                raw.xs((a,key),level=('area','db'))[m].sort_index(),check_names=False,rtol=0,atol=2e-12)
        cls[a,m] = {key:[pct(v) for v in values] for key,values in zip(sub.index,sub.to_numpy())}
    gates = table('gates.csv').set_index(KEY,verify_integrity=True) if name=='dispersion' else None
    timed = {}
    if info['timing'] is not None:
        latency = table('timing.csv')
        for row in latency.itertuples():
            assert LABEL.fullmatch(row.family) and row.samples>0 and row.calls==4*row.samples
            assert row.platform in ('cuda','hybrid')
            timed.setdefault((row.arm,row.method),[]).append(
                [row.family,int(row.gpu),round(row.p50_ms,4),round(row.p95_ms,4),int(row.calls),row.platform])
    title,initial,paper,note = TOPICS[name]
    support = []
    result = dict(title=title,initial=initial,paper=paper,note=note,n=info['cohort']['n'],arms={})
    result['groupsPerClass'] = supports.tiny_groups_scored.astype(int).tolist()
    result['classes'] = categories
    for arm in ARMS:
        cohort = main[main.arm.eq(arm)]
        names = list(cohort.method)
        assert len(names)==len(set(names))==info['methods']+3 and initial in names
        assert all(LABEL.fullmatch(m) for m in names)
        result['tiny'],result['groups'],result['regions'] = [
                  int(cohort.iloc[0][field]) for field in ['tiny_images_scored','tiny_groups_scored','tiny_regions_scored']]
        # The evidence receipt counts all abnormal regions, including non-tiny images.
        for column,field in [('tiny_images_scored','tiny'),('tiny_groups_scored','groups'),('tiny_regions_scored','regions')]:
            assert cohort[column].eq(result[field]).all()
        assert supports.sum().tolist()==[result['groups'],result['tiny'],result['regions']]
        expected = raw.xs((arm,10,'equal-db'),level=('arm','area','db'))
        assert expected.abnormal_regions_expected.eq(info['cohort']['regions']).all()
        assert expected.tiny_regions_expected.eq(result['regions']).all()
        assert result['tiny']==info['cohort']['tiny'] and 0<result['regions']<=info['cohort']['regions']
        rows = []
        for r in cohort.itertuples():
            assert LABEL.fullmatch(r.family) and LABEL.fullmatch(r.role)
            views = []
            for area,metric in VIEWS:
                data = raw.loc[(arm,r.method,area)]
                pooled = data.loc['equal-db']
                gate = metric=='gated_coverage'
                if area==10:
                    s,t = getattr(r,metric),pooled[metric]
                    assert (pd.isna(s) and pd.isna(t)) or abs(s-t)<2e-12
                views.append([pct(t) for t in [pooled[metric],data.loc['a2',metric],data.loc['real',metric],
                          pooled['false_open' if gate else 'miss'],pooled['tiny_open' if gate else 'first'],
                          pooled['gated_actual' if gate else 'actual']]])
            rows.append(dict(m=r.method,f=r.family,role=r.role,v=views,p=pct(r.ap),i=pct(r.iauroc),
                             time=timed.get((arm,r.method),[]),cl=[cls[key][arm,r.method] for key in VIEWS]))
        pairs = []
        for (method,control),c in contrast.loc[arm].iterrows():
            key = (arm,method,control)
            focus = bool(c.focal)
            states = {}
            values = []
            for area,metric in VIEWS:
                d = paired.loc[(*key,area,metric)]
                n = int(d.change_groups)
                ok = d.status=='eligible'
                assert n==int(d.group_increased+d.group_decreased)
                assert bool(ok)==(n>=5 and math.isfinite(d.ci_low) and math.isfinite(d.ci_high) and d.ci_high>d.ci_low)
                assert d.bootstrap_valid==2000 and d.paired_images==result['tiny'] and d.paired_groups==result['groups']
                if area==10:
                    states[metric] = bool(ok)
                    expected = c.delta if metric=='coverage' else c.gated_coverage
                    assert abs(d.delta-expected)<2e-12
                    if gates is not None and metric=='gated_coverage':
                        g = gates.loc[key]
                        assert g.status==d.status and g.change_groups==n and abs(d.delta-g.delta)<2e-12
                # Suppress ALL point estimates in the paired viewer for weak contrasts.
                parts = [int(d.group_increased),int(d.group_decreased),int(d.group_tied)]
                if ok:
                    parts += list(map(pct,[d.delta,d.ci_low,d.ci_high]))
                values.append(parts)
            support.append(dict(study=name,arm=arm,method=method,control=control,focal=focus,
                 fixed_interval_available=states['coverage'],gated_interval_available=states['gated_coverage'],
                 point_gate_and_fixed_rule=bool(c.gated_support),
                 fixed_and_point_gate_with_gated_interval=bool(c.gated_support and states['gated_coverage'])))
            pairs.append([names.index(method),names.index(control),int(focus),values])
        result['arms'][arm] = dict(rows=rows,pairs=pairs)
    assert len(support)==len(contrast) and len(paired)==12*len(support)
    return result,support


def prepare(preview):
    data,combined,sources = {},[],{}
    for name in TOPICS:
        evidence = PUB/name/'evidence.json'
        if preview and not evidence.is_file():
            continue
        profile,rows = load_study(name)
        data[name] = profile
        combined.extend(rows)
        sources[name] = sha(evidence)
    assert data and (preview or set(data)==set(TOPICS))
    clean = json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    payload = PAGE.replace('@@DATA@@',clean).encode('utf8')
    if preview:
        assert preview.is_absolute() and HERE not in preview.resolve().parents
        preview.parent.mkdir(parents=True,exist_ok=True)
        preview.write_bytes(payload)
        print('preview',len(data),len(combined),preview)
        return
    # Reproducible timestamp and OS flag even when gzip is run on another platform.
    import io
    memory = io.BytesIO()
    with gzip.GzipFile(fileobj=memory,mode='wb',mtime=0,filename='') as zipped:
        zipped.write(pd.DataFrame(combined).to_csv(index=False).encode())
    outputs = {'frequency-study.html':payload,'paired-support.csv.gz':memory.getvalue()}
    from .decomposition import position_chart
    outputs['binding-decomposition.svg'] = position_chart(PUB/'binding/diagnostics/effects.csv.gz')
    fingerprints = {key:hashlib.sha256(content).hexdigest() for key,content in outputs.items()}
    receipt = dict(sources=sources,outputs=fingerprints,script=sha(Path(__file__)),development_only=True,
                   chart_script=sha(HERE/'additional/decomposition.py'),rows=len(combined),studies=len(data))
    outputs['frequency-view.json'] = (json.dumps(receipt,indent=2,sort_keys=True)+'\n').encode()
    for file,blob in outputs.items():
        path = PUB/file
        if path.exists():
            assert path.read_bytes()==blob, f'Existing derived view changed: {file}'
        else:
            with path.open('xb') as stream:
                stream.write(blob)
    print('verified',len(data),'studies',len(combined),'paired contrasts',len(payload),'bytes')

PAGE = r"""<!doctype html>
<html lang="zh-Hans">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light">
<title>E002 · 频域算子开发实验</title>
<style>
*{box-sizing:border-box}html{color-scheme:light;--ink:#142d3d;--teal:#006962;--accent:#d3efdf;--muted:#546975;--line:#d7e3e3;--red:#ab432f;--wash:#f2f6f5}
body{margin:0;background:var(--wash);color:var(--ink);font:14px/1.55 Inter,-apple-system,BlinkMacSystemFont,"Segoe UI","Noto Sans CJK SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
button,select,input{color:inherit;font:inherit;background:white;border:1px solid #bdcfcf;border-radius:7px;min-height:34px;padding:5px 10px}button,select{cursor:pointer}
button:hover,select:hover{border-color:var(--teal);background:#e9f4f1}button:focus-visible,select:focus-visible,input:focus-visible,a:focus-visible{outline:3px solid #ecab43;outline-offset:2px}
h1,h2,h3,p{margin:0}h1{font-size:clamp(24px,2.2vw,32px);line-height:1.3;letter-spacing:.03em}h2{font-size:20px;line-height:1.35}h3{font-size:15px}a{color:var(--teal);text-underline-offset:3px}
.wrap{max-width:1510px;width:94%;margin:0 auto}.hero{background:#102f3e;color:#f8fffc;border-bottom:4px solid #7fc8af}.head{padding:22px 0 20px;display:flex;align-items:center;justify-content:space-between;gap:12px}
.kicker{color:#9bdfc3;font:600 11px/1.5 ui-monospace,monospace;letter-spacing:.17em;margin:0 0 6px}.head p{color:#c7dbde;max-width:510px;font-size:13px}
nav{display:flex;gap:6px;flex-wrap:wrap;margin:18px 0 13px}nav button{padding:7px 12px;font-weight:600}nav i{font-size:11px;font-style:normal;opacity:.71;margin-right:7px}
button[aria-pressed=true]{background:var(--teal);color:white;border-color:var(--teal)}.settings,.area,.lab,.toolbar,.tags,.links{display:flex;align-items:center;flex-wrap:wrap;gap:8px}
.lab{justify-content:space-between;gap:10px}.lab p{color:var(--muted);margin-top:4px}.tags{gap:7px}.tags span{padding:4px 8px;background:#e3edeb;border-radius:5px;font-size:12px}.tags b{font-size:16px;margin-right:4px}
.settings{margin:15px 0;gap:10px 16px}.settings .area button{padding:4px 13px;font-weight:650}.area{gap:4px}#geometry{font-size:12px;color:var(--muted)}.links{margin-left:auto;gap:18px;font-size:13px}
.grid{display:grid;grid-template-columns:minmax(0,1.04fr) minmax(450px,1fr);align-items:start;gap:16px;margin-top:12px}
.pane{background:white;border:1px solid var(--line);border-radius:12px;min-width:0;overflow:hidden}.toolbar{padding:14px;border-bottom:1px solid var(--line)}.toolbar input{width:135px;flex:1;min-width:100px}.toolbar select{max-width:100%}
.muted,small{color:var(--muted)}small{font-size:12px}.list{max-height:547px;overflow:auto;scrollbar-color:#bdcecb white;scrollbar-width:thin}
table{border-collapse:separate;border-spacing:0;width:100%;white-space:nowrap;text-align:right;font-size:13px}td,th{border-bottom:1px solid #e1ebea;padding:10px 9px}tr:last-child td{border-bottom:none}th{font-weight:600;font-size:12px;background:#f5f9f8;color:#495f6c;position:sticky;top:0;z-index:1}
th:first-child,td:first-child{text-align:left;padding-left:14px}td:last-child,th:last-child{padding-right:14px}.list tbody tr{cursor:pointer}.list td{padding-top:8px;padding-bottom:8px}.list button{font-family:ui-monospace,"SFMono-Regular",Consolas,monospace;background:transparent;display:block;min-height:22px;border:0;border-radius:0;padding:0;color:inherit;text-align:left}.list button:hover{text-decoration:underline}
tbody tr:hover{background:#f4f9f9}.list .active,.list .active:hover{background:#e1f4ec;box-shadow:inset 4px 0 0 var(--teal)}.active button{font-weight:bold}.spark{display:inline-block;vertical-align:middle;width:clamp(26px,4.4vw,64px);height:7px;border-radius:1px;background:#e3ebed;margin-right:6px;text-align:left;overflow:hidden}.spark b{height:100%;display:block;background:#28877f}.value{display:inline-block;min-width:41px}.via{font-size:11px;color:var(--muted);margin-left:6px;letter-spacing:0}
.note{padding:11px 15px;border-top:1px solid var(--line);line-height:1.65;color:var(--muted);font-size:12px}.detail{padding:16px 17px 13px}.eyebrow{font-weight:600;color:var(--teal);font-size:12px;letter-spacing:.05em;margin-bottom:4px}.name{font:650 clamp(19px,1.65vw,23px)/1.25 ui-monospace,Consolas,monospace;overflow-wrap:anywhere}.kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;padding:12px 0}.kpis div{padding:10px 10px 9px;border-radius:7px;background:#f1f6f6}.kpis div:first-child{background:#e4f4ee;color:#005f57}.kpis b{display:block;font-size:clamp(17px,1.7vw,23px);font-weight:650;line-height:1.4}.mini{display:flex;gap:5px 17px;flex-wrap:wrap;font-size:12px}.mini b,.mini span{white-space:nowrap}.sub{padding:13px 17px;border-top:1px solid var(--line)}.sub p,.sub small{font-size:12px;color:var(--muted)}.sub p{margin-top:4px}
.scroller{overflow:auto;max-height:347px}.pair th,.pair td{font-size:12px;padding:8px 7px}.pair th:first-child,.pair td:first-child{padding-left:16px}.pair th:last-child,.pair td:last-child{padding-right:16px}.pair .who{font-family:ui-monospace,Consolas,monospace}.pair .core i{display:inline-block;vertical-align:middle;background:#087d70;width:6px;height:6px;margin-right:6px;border-radius:50%}.pair .other:before{content:"";display:inline-block;width:12px}.track{position:relative;height:16px;display:block;min-width:90px;background:linear-gradient(90deg,transparent 49.4%,#98acae 49.5%,#98acae 50.5%,transparent 50.6%)}.segment{height:2px;position:absolute;top:7px;background:currentColor}.point{top:4px;position:absolute;width:8px;height:8px;transform:translateX(-50%);border:1px solid white;background:currentColor;border-radius:50%}.plus{color:var(--teal)}.minus{color:var(--red)}.weak{font-size:11px;color:var(--muted)}.extra{font-size:12px;line-height:1.85}.extra div{padding:6px 0 0}.extra b{color:#344f5f}.empty{padding:24px;color:var(--muted);text-align:center}.foot{margin:17px 0 26px;padding:13px 0;border-top:1px solid #c8d9d5;color:var(--muted);font-size:12px;line-height:1.9}.foot strong{color:var(--ink)}
@media(max-width:1100px){.grid{grid-template-columns:1fr}.list{max-height:392px}.head{align-items:flex-start;flex-direction:column}.head p{max-width:100%}.links{margin:0}.spark{width:75px}.toolbar input{flex:none;width:170px}}
@media(max-width:650px){body{font-size:13px}.wrap{width:94%}.head{padding:16px 0}.lab p{font-size:12px}.tags{gap:4px}.tags span{font-size:11px;padding:3px 6px}.tags b{font-size:13px}nav{gap:5px;margin:12px 0}nav button{font-size:12px;padding:5px 8px}nav i{display:none}.settings{margin:12px 0}.settings .links{width:100%}.detail{padding:14px}.toolbar{padding:9px;gap:6px}.toolbar input{flex:1}.toolbar select{font-size:12px}.list{max-height:309px}.list td,.list th{padding:7px 7px}.list th:first-child,.list td:first-child{position:sticky;left:0;background:#fff;z-index:1}.list tr.active td:first-child{background:#e1f4ec}.list th:first-child{z-index:3;background:#f5f9f8}.spark{display:none}.kpis{gap:5px}.kpis div{padding:8px}.kpis small{font-size:11px}.head p{font-size:12px}.sub{padding:12px 13px}.note{padding:10px}.via{font-size:10px}}
@media(max-width:650px){
 .list button{white-space:normal;overflow-wrap:anywhere;max-width:120px}
 .list .via{margin-left:0;font-size:10px}
 .pair,.pair tbody{display:block;width:100%}.pair thead{display:none}
 .pair tr{display:grid;grid-template-columns:1fr 1.1fr .85fr;align-items:center;padding:8px 12px;border-bottom:1px solid var(--line);column-gap:5px}
 .pair tr td,.pair tr td:first-child,.pair tr td:last-child{padding:2px 0;border:0;font-size:11px}
 .pair td:first-child{grid-column:1/3;white-space:normal;overflow-wrap:anywhere}
 .pair td:last-child{grid-row:2;grid-column:3}.pair td:last-child:before{content:"升 / 降 / 平";font-size:9px;display:block;color:var(--muted)}
 .pair td:nth-child(3):not(:last-child){grid-column:1;grid-row:2}.pair td:nth-child(4){grid-row:2;grid-column:2}
 .pair td.weak{grid-column:1/3;grid-row:2;text-align:left}.pair .track{min-width:70px}
 .pair td:nth-child(4):before{content:"普通 95% 区间";display:block;font-size:9px;color:var(--muted)}
}
#breakdown{border-top:1px solid var(--line)}#breakdown summary{padding:10px 16px;font-weight:600;cursor:pointer;color:var(--teal);font-size:13px}
#choose{display:flex;align-items:center;flex-wrap:wrap;gap:10px;padding:2px 14px 10px;font-size:13px}#versus{max-width:98%;font-family:ui-monospace,monospace}
#material td,#material th{padding:6px 8px}#material td:first-child,#material th:first-child{padding-left:14px}
#material td:last-child,#material th:last-child{padding-right:14px}#material tr:nth-child(5) td{border-top:1px solid #9ab2af}
#material .few{color:#974a12;font-weight:700}#material td small{display:inline-block;width:38px;font-size:10px}
@media(max-width:650px){#material td,#material th{font-size:11px;padding:6px 4px}#material td small{display:block;font-size:9px}}
@media print{.list,.scroller{max-height:none;overflow:visible}.grid{display:block}button:not([aria-pressed=true]){display:none}.list button{display:inline!important}.pane{page-break-inside:auto}tr{page-break-inside:avoid}}
</style>
</head>
<body>
<header class="hero"><div class="wrap head"><div><div class="kicker">E002 &nbsp;/&nbsp; FOURIER ANOMALY DETECTION</div>
<h1>频域算子能定位多少微小缺陷？</h1></div>
<p>开发集探索 · 仅比较同一实验、同一输入档和同一批图。先选研究问题与分辨率，再点选方法检查配对差和反例。这里不含确认集数据。</p></div></header>
<main class="wrap">
<nav id="studies" aria-label="研究问题"></nav>
<section class="lab"><div><h2 id="title"></h2><p id="scope"></p></div><div class="tags" id="support"></div></section>
<section class="settings"><div class="area" id="arms" aria-label="输入分辨率"></div>
<span id="geometry"></span>
<select aria-label="窗口面积和开窗方式" id="view"><option value="0">固定两窗 · 10%</option><option value="1">按需开窗 · 10%</option><option value="2">固定两窗 · 5%</option><option value="3">固定两窗 · 20%</option></select>
<div class="links"><a id="paper">研究报告 ↗</a><a id="source">主表 CSV ↗</a><a id="raw">配对原表 ↗</a></div></section>
<div class="grid">
<article class="pane">
<div class="toolbar"><select aria-label="信息来源" id="family"></select><select aria-label="方法角色" id="role"><option value="active">方法与对照</option><option value="method">仅研究方法</option><option value="control">仅对照</option><option value="auxiliary">辅助读出</option><option value="geometry">几何参照</option><option value="all">全部读出</option></select>
<select aria-label="排序" id="order"><option value="m">按名称</option><option value="0">按覆盖降序</option><option value="3" id="sortRisk">按漏窗升序</option><option value="p">按 AP 降序</option></select>
<input type="search" id="filter" placeholder="搜索方法" aria-label="按名称筛选"></div>
<div class="list" id="list"><table aria-label="开发方法结果" id="matrix"><thead id="cols"></thead><tbody id="methods"></tbody></table></div>
<div class="note"><b id="count"></b>　<span id="definition"></span> 像素 AP 逐类合并正常和异常图的原始像素，再按类、库等权。面积与分数均用百分数表示。</div></article>
<aside class="pane"><div id="detail" class="detail" aria-live="polite"></div>
<details id="breakdown"><summary>分库与分类对照 · 7 类</summary>
<div id="choose"><label for="versus">比较项</label><select id="versus"></select></div><div id="material"></div></details>
<div id="comparisons"></div><div id="cost" class="sub extra"></div></aside></div>
<footer class="foot">
<strong>怎样读图</strong>　以原始连通域为单位，至少一半像素位于两窗内计为覆盖。依次对图内区域、组内图、类内组、库内类和两库等权。完全漏窗表示整张微小图没有任何缺陷像素入窗。误开分母为正常图。按需覆盖未开计零，实占面积对所有查询求平均。<br>
<strong>比较范围</strong>　Q 只读查询，R 增加一张参考，K4、K16 读取相应数量的正常参考。相同图的不同光照仍属于同组。Vial 只有一个微小组。普通区间未作多重比较校正。排序不改变任何判定，报告和原表链接需保留相对目录。<br>
<strong>复核</strong>　gpu41 本机测量 · 逐层配对重抽 2,000 次 · 种子 42 · <a href="../EXPLORATION.md">研究结论</a>　<a href="binding-decomposition.svg">对应关系拆解图</a>　<a href="paired-support.csv.gz">逐项支持检查</a>　<a href="frequency-view.json">来源与校验值</a>
</footer></main>
<script>
'use strict';
const db=@@DATA@@;
const $=id=>document.getElementById(id);
const keys=Object.keys(db);
const arms={L:'方图 448² · 长图 896 × 224',M:'方图 672² · 长图 1344 × 336',H:'方图 1008² · 长图 2016 × 504',N:'原始 RGB · 有效像素不变'};
const roles={method:'研究方法',control:'对照',auxiliary:'辅助读出',geometry:'几何参照'};
const fam={postmap:'模型分数格',regrid:'模型格与 RGB',geometry:'几何参照'};
let current=keys[0],arm='H',view=0,pick='',listed=[];
const fx=(x,n=2)=>Number.isFinite(x)?x.toFixed(n):'—';
const pc=x=>Number.isFinite(x)?fx(x)+'%':'—';
const sig=x=>(x>0?'+':'')+fx(x);
const mode=()=>view===1;
const section=()=>db[current].arms[arm];
function pill(label,val,active){
 return '<button type="button" data-id="'+val+'" aria-pressed="'+active+'">'+label+'</button>';
}
function mount(){
 const s=db[current];
 $('studies').innerHTML=keys.map((k,i)=>pill('<i>'+String(i+1).padStart(2,'0')+'</i>'+db[k].title,k,k===current)).join('');
 $('title').textContent=s.title;
 $('scope').textContent=s.note;
 $('support').innerHTML=[[s.n,'查询图'],[s.tiny,'微小图'],[s.groups,'微小组'],[s.regions,'连通域']].map(([n,t])=>'<span><b>'+n+'</b>'+t+'</span>').join('');
 $('family').innerHTML='<option value="*">全部来源</option>'+Array.from(new Set(section().rows.map(r=>r.f))).map(f=>'<option value="'+f+'">'+(fam[f]||f)+'</option>').join('');
 $('role').value='active'; $('filter').value='';$('order').value='m';
 $('role').querySelector('[value=auxiliary]').disabled=!section().rows.some(r=>r.role==='auxiliary');
 $('paper').href='../'+s.paper+'.md'; $('source').href=current+'/main.csv'; $('raw').href=current+'/tables/paired.csv.gz';
 pick=s.initial;view=current==='dispersion'?1:0;$('view').value=view;
 render(true);
}
function render(focus=false){
 const gate=mode();
 $('arms').innerHTML=Object.keys(arms).map(k=>pill(k,k,k===arm)).join('');
 $('geometry').textContent=arms[arm];
 $('sortRisk').textContent=gate?'按误开升序':'按漏窗升序';
 const fields=['方法',gate?'按需覆盖':'固定覆盖',gate?'误开 ↓':'漏窗 ↓',gate?'微小图开窗':'首窗覆盖','像素 AP'];
 $('cols').innerHTML='<tr>'+fields.map(x=>'<th scope="col">'+x+'</th>').join('')+'</tr>';
 const family=$('family').value,role=$('role').value,term=$('filter').value.trim().toLowerCase(),ord=$('order').value;
 const numeric=r=>ord==='p'?r.p:r.v[view][Number(ord)];
 listed=section().rows.filter(r=>(family==='*'||r.f===family)&&(role==='all'||(role==='active'?['method','control'].includes(r.role):r.role===role))&&r.m.toLowerCase().includes(term));
 listed.sort((a,b)=>{
   const d=a.m.localeCompare(b.m,'en',{numeric:true});
   if(ord==='m')return d;
   const x=numeric(a),y=numeric(b);
   if(x===null||y===null)return x===y?d:x===null?1:-1;
   return (ord==='3'?x-y:y-x)||d;
 });
 if(!listed.some(x=>x.m===pick))pick=listed.length?listed[0].m:'';
 $('methods').innerHTML=listed.map(r=>{
   const t=r.v[view],v=t[0],bar=Number.isFinite(v)?'<span class="spark"><b style="width:'+v+'%"></b></span>':'';
   return '<tr data-m="'+r.m+'" class="'+(pick===r.m?'active':'')+'"><td><button aria-current="'+(pick===r.m)+'">'+r.m+'</button><span class="via">'+(fam[r.f]||r.f)+' · '+roles[r.role]+'</span></td><td>'+bar+'<b class="value">'+fx(v)+'</b></td><td>'+fx(t[3])+'</td><td>'+fx(t[4])+'</td><td>'+fx(r.p)+'</td></tr>';
 }).join('')||'<tr><td class="empty" colspan="5">没有符合条件的读出，请清空搜索或切换筛选。</td></tr>';
 $('definition').textContent=gate?'按需开窗遵循独立正常校准门限，未开窗计零。':'每图固定两窗。首窗覆盖只计第一块窗对原始区域的覆盖。';
 $('count').textContent=listed.length+' 条读出';
 detail();
 if(focus){const item=document.querySelector('.list .active');$('list').scrollTop=item?Math.max(0,item.offsetTop-$('methods').offsetTop-100):0;}
}
function categoryDetail(){
 const row=section().rows.find(r=>r.m===pick);
 if(!row||!$('breakdown').open)return;
 const s=db[current],alt=section().rows[Number($('versus').value)];
 const names=['Fabric','Rice','Sheet Metal','Vial','Bottle Cap','Mint','USB Adaptor'];
 const label=mode()?'按需覆盖':'固定覆盖';
 let body='<table aria-label="逐类微小区域覆盖率"><thead><tr><th>类别</th><th>微小组</th><th>所选方法</th>'+(alt?'<th>比较项</th>':'')+'</tr></thead><tbody>';
 for(let j=0;j<names.length;j++){
   const groups=s.groupsPerClass[j];
   body+='<tr><td><small>'+(j<4?'A2':'Real')+'</small>'+names[j]+'</td><td class="'+(groups<5?'few':'')+'">'+groups+(groups<5?' *':'')+'</td><td>'+pc(row.cl[view][j])+'</td>'+(alt?'<td>'+pc(alt.cl[view][j])+'</td>':'')+'</tr>';
 }
 $('material').innerHTML=body+'</tbody></table><div class="note">'+label+' · '+pick+(alt?' 与 '+alt.m:'')+'。分类值仅供描述。* 少于 5 个微小组，Vial 的多种光照只算一个场景。</div>';
}
function detail(){
 const row=listed.find(r=>r.m===pick);
 $('breakdown').hidden=!row;
 if(!row){$('material').innerHTML='';$('detail').innerHTML='<div class="empty">点选左表中的一项查看对照</div>';$('comparisons').innerHTML='';$('cost').innerHTML='';return;}
 const d=row.v[view],gate=mode(),kind=gate?'按需覆盖':'固定覆盖';
 const cards=[['两库等权',d[0]],['MVTec AD 2',d[1]],['Real-IAD',d[2]]];
 let desc='<div class="eyebrow">'+arm+' 档 · '+kind+' · '+roles[row.role]+'</div><div class="name">'+pick+'</div><div class="kpis">';
 desc+=cards.map(([k,v])=>'<div><small>'+k+'</small><b>'+pc(v)+'</b></div>').join('')+'</div>';
 $('detail').innerHTML=desc+'<div class="mini">'+[[gate?'正常误开':'完全漏窗',d[3]],[gate?'微小图开窗':'首窗覆盖',d[4]],['实占面积',d[5]],['像素 AP',row.p],['图级 AUROC',row.i]].map(([k,v])=>'<span>'+k+' <b>'+pc(v)+'</b></span>').join('')+'</div>';
 const sec=section(),idx=sec.rows.indexOf(row);
 const primary=sec.pairs.filter(p=>p[0]===idx),opposing=sec.pairs.filter(p=>p[1]===idx);
 const reverse=!primary.length,shown=(reverse?opposing:primary).sort((l,r)=>r[2]-l[2]);
 const choices=Array.from(new Set([...primary,...opposing].map(p=>p[0]===idx?p[1]:p[0])));
 const previous=$('versus').selectedOptions[0]?.textContent;
 $('versus').innerHTML=choices.map(i=>'<option value="'+i+'"'+(sec.rows[i].m===previous?' selected':'')+'>'+sec.rows[i].m+'</option>').join('')||'<option value="-1">无登记配对</option>';
 $('choose').hidden=!choices.length;
 $('choose').style.display=choices.length?'flex':'none';
 categoryDetail();
 const limit=Math.max(5,Math.ceil(Math.max(0,...shown.flatMap(p=>p[3][view].slice(4).map(Math.abs)))/5)*5);
 const loc=x=>50+x*50/limit;
 const figure=v=>{
   const pos=v[3],l=v[4],h=v[5],color=pos<0?'minus':'plus';
   return '<td class="'+color+'"><b>'+sig(pos)+'</b></td><td><span class="track '+color+'"><i class="segment" style="left:'+loc(l)+'%;width:'+(loc(h)-loc(l))+'%"></i><i class="point" style="left:'+loc(pos)+'%"></i></span></td><td>['+sig(l)+', '+sig(h)+']</td>';
 };
 let body='<div class="sub"><h3>同档配对差 · '+kind+'</h3>';
 if(!shown.length){body+='<p>没有为这一读出登记配对检验。几何与模态读数可用于解释现象。</p></div>';}
 else {
  body+='<p>'+(reverse?'表中方法减 '+pick:pick+' 减表中对照')+'，单位为百分点。中线为 0，横轴 ±'+limit+'。</p></div><div class="scroller"><table class="pair"><thead><tr><th>'+(reverse?'方法':'对照')+'</th><th>差值</th><th style="text-align:center">−　0　+</th><th>普通 95% 区间</th><th>升 / 降 / 平组</th></tr></thead><tbody>';
  for(const p of shown){
    const v=p[3][view],who=sec.rows[p[reverse?0:1]].m;
    body+='<tr><td class="who '+(p[2]?'core':'other')+'"><i></i>'+who+'</td>'+(v.length>3?figure(v):'<td class="weak" colspan="3">'+(v[0]+v[1]<5?'变化不足 5 组':'区间退化')+' · 只列计数</td>')+'<td>'+v.slice(0,3).join(' / ')+'</td></tr>';
  }
  body+='</tbody></table></div><div class="note">● 标记事前指定的重点配对。红色为负差，绿色为正差。区间跨零时方向不确定。分组和面积均按本次选择单独计算。'+(primary.length&&opposing.length?'另有 '+opposing.length+' 项以此方法为对照，选择相应方法可看配对区间。':'')+'</div>';
 }
 $('comparisons').innerHTML=body;
 let cost='';
 if(row.time.length){
   cost='<h3>单图计时 <small>毫秒 · RTX 3090</small></h3>'+row.time.map(([k,g,p,q,n,platform])=>'<div><b>'+k+'</b>　'+(platform==='hybrid'?'CPU + GPU ':'GPU ')+g+'　P50 '+fx(p)+'　P95 '+fx(q)+'　<span class="muted">'+n+' 次</span></div>').join('');
   cost+='<p>计时仅对应 10% 选窗。每组单独计量，同档同组同卡才能比较。重复出现的对照不合并。</p>';
 }else if(['postmap','regrid'].includes(current)){
   cost='<h3>模型后分析</h3><p>单线程 CPU 记录整组联合变换，未单独测量各读出。模型前向与分数格构造不在该项时间内。</p>';
 }else{cost='<p>无该项独立计时。辅助分量在其母算子内计算，几何参照不作效率结论。</p>';}
 $('cost').innerHTML=cost;
}
$('versus').onchange=categoryDetail;
$('breakdown').ontoggle=categoryDetail;
$('studies').onclick=e=>{const b=e.target.closest('button');if(!b)return;current=b.dataset.id;mount();};
$('arms').onclick=e=>{const b=e.target.closest('button');if(b){arm=b.dataset.id;render(true);}};
$('methods').onclick=e=>{
 const r=e.target.closest('tr[data-m]');if(!r)return;pick=r.dataset.m;
 for(const tr of $('methods').querySelectorAll('tr')){tr.classList.toggle('active',tr===r);tr.querySelector('button').setAttribute('aria-current',tr===r);}
 detail();
};
$('view').onchange=()=>{view=Number($('view').value);render(true);};
for(const key of ['family','role','order'])$(key).onchange=()=>render(key!=='order');
$('filter').oninput=()=>render(true);
mount();
</script></body></html>"""


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--preview',type=Path)
    prepare(parser.parse_args().preview)
