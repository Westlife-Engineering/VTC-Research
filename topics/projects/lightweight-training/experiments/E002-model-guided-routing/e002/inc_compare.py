"""An offline, scriptless comparison of two fixed contrasts from the W discovery pool."""
from __future__ import annotations

import csv
from html import escape
from pathlib import Path

STYLE="""
*{box-sizing:border-box}body{margin:auto;max-width:1080px;padding:32px 4vw 52px;
background:#fbfaf7;color:#152f35;font:16px/1.6 system-ui,"Noto Sans SC",sans-serif;
font-variant-numeric:tabular-nums}header{border-top:5px solid #153e44;padding-top:16px}
small,footer,.note{color:#4e6369;font-size:14px}h1{font-size:clamp(26px,4vw,40px);margin:4px 0;line-height:1.3}
h2{margin:36px 0 0;line-height:1.4;font-size:23px}p{margin:10px 0 16px}
a{color:#006751;text-underline-offset:3px}footer{margin-top:32px;border-top:1px solid #bdcac7;padding-top:15px}
label{display:inline-block;cursor:pointer;border:1px solid #819e96;border-radius:22px;
padding:7px 17px;margin:7px 8px 0 0}input{position:absolute;opacity:0}
input:checked+label{color:#fff;background:#184849}input:focus-visible+label{outline:3px solid #b85810}
.panel{display:none}#R1:checked~.R1,#R2:checked~.R2{display:block}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,195px),1fr));gap:10px}
.tile{padding:12px 15px;background:#f1f3ef;border-top:2px solid #788d86}
.tile strong{display:block;font-size:29px;line-height:1.5}.good{color:#006a5a}.bad{color:#9b4307}
section{overflow:auto}table{border-collapse:collapse;font-size:14px;width:100%;margin:12px 0}
th,td{text-align:right;white-space:nowrap;padding:8px 10px;border-bottom:1px solid #d6dfdb}
th{background:#edf1ef}th:first-child,td:first-child{text-align:left}
tr.high{background:#e2f2eb}tr:hover td{background:#f5ecd9}td:first-child{font-weight:600}
.track{width:135px;display:inline-block;background:linear-gradient(90deg,transparent 49.5%,#586b67 49.5% 50.5%,transparent 50.5%);height:14px;position:relative}
.track i{position:absolute;top:2px;height:10px;background:currentColor;border-radius:1px}
details{border-left:3px solid #74968b;background:white;padding:10px 14px;margin:16px 0}
summary{cursor:pointer;font-weight:600}h3{margin:24px 0 2px}
@media print{.panel{display:block!important;break-before:page}label,input{display:none}body{font-size:12px}}
"""


def table(headers,rows):
    text="<section><table><thead><tr>"+"".join(f"<th>{k}</th>" for k in headers)+"</tr></thead><tbody>"
    for highlighted,cells in rows:
        assert len(cells)==len(headers)
        text+=('<tr class="high">' if highlighted else '<tr>')+"".join(
            "<td>"+str(c)+"</td>" for c in cells)+"</tr>"
    return text+"</tbody></table></section>"


def color(x,negative=False):
    if x==0:
        return ""
    return "good" if (x<0)==negative else "bad"


def bar(x,limit):
    width=50*abs(x)/limit
    start=50 if x>=0 else 50-width
    return (f'<span class="track {color(x)}"><i style="left:{start:.3f}%;width:{width:.3f}%"></i></span>')


def delta(z,negative=False):
    return f'<b class="{color(z,negative)}">{z:+d}</b>' if z else "0"


def read(root,name):
    with (root/(name+".csv")).open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ci(z):
    return " 至 ".join(f"{float(z[k])*100:+.2f}" for k in ("lo","hi"))


def panel(root,support):
    suf="" if support=="R1" else ".r2"
    base,h="q16.pool","late24.avg64"
    native={z["arm"]:z for z in read(root,"w-native")}
    changes={(z["dimension"],z["group"],z["metric"]):z for z in read(root,"w-changes")
             if z["arm"]==h and z["reference"]==base and z["support"]==support}
    answers={z["measure"]:z for z in read(root,"w-answers") if z["arm"]==h+suf and z["reference"]==base+suf}
    intervals={z["metric"]:z for z in read(root,"paired") if z["dataset"]=="w-native" and
               z["arm"]==h+suf and z["reference"]==base+suf}
    src,dest=native[base+suf],native[h+suf]
    html=f'<article class="panel {support}"><h2>同样88行 · {support}</h2>'
    html+="<p>从 Global 16+72 换成 H24 64+24。主门按批、按品类留出，单用模型分差 m，误报目标10%。类型和位置分别按原题实答。</p>"
    html+='<div class="grid">'
    for k,title in [("batch_hit10","检出"),("batch_fp10","正常误报"),("V_type","类型正确"),("V_location","位置正确")]:
        before,after=int(src[k]),int(dest[k])
        n=int(intervals[k]["n"])
        if k.startswith("batch"):
            pair=changes["all","all",k]
            add,drop=int(pair["added"]),int(pair["dropped"])
            assert (before,after)==(int(pair["before"]),int(pair["after"]))
        else:
            pair=answers[k]
            add,drop=int(pair["zero_to_one"]),int(pair["one_to_zero"])
            assert int(pair["both_one"])+add==after
        assert after-before==add-drop and abs((after-before)/n-float(intervals[k]["contrast"]))<1e-9
        html+=(f'<div class="tile">{title}　{before} → {after}<strong class="{color(after-before,k=="batch_fp10")}">'
               f'{after-before:+d} <small>/ {n}</small></strong>新增 {add} · 减少 {drop}<br>'
               f'<small>区间 {ci(intervals[k])} pp</small></div>')
    html+='</div><p class="note">正数表示更多。绿色为改善，棕色为退步。区间是配对整品重抽95%区间，单位为百分点。两项实答可以来自未报警的工件。</p>'
    rows=[]
    for arm,title in [(base,"Global 16+72"),("div.pool","DIV 16+72"),(h,"H24 64+24"),
                      ("late4.pool","H24 16+4"),("core12.pool","共识 16+12"),
                      ("core12.avg64","共识 64+12"),("full.full","双全 576+576")]:
        d=native[arm+suf]
        rows.append((arm==h,[title,d['hits']+" / "+d['fp'],d["batch_hit10"]+" / "+d["batch_fp10"],
            d["batch_hit5"]+" / "+d["batch_fp5"],f"{float(d['within_auc']):.3f}",d["V_type"],d["V_location"],d["V_joint"]]))
    html+=table(["参考＋待检","首答","主门","5%门","品内 AUC","类型","位置","两项都对"],rows)
    html+='<p class="note">前三个数对为检出 / 误报。每套支持各有1,080件异常、1,080件正常。位置与两项都对的分母为994。预算指每次调用的视觉行数。</p>'
    prod={(z["arm"],z["product"]):z for z in read(root,"w-products")}
    values=[]
    for dim,name,k in changes:
        if dim!="product" or k!="batch_hit10":
            continue
        hit,fp=changes[dim,name,k],changes[dim,name,"batch_fp10"]
        x,y=prod[base+suf,name],prod[h+suf,name]
        assert x["n"]==y["n"]==hit["n"]==fp["n"]=="60" and x["V_location_n"]==y["V_location_n"]
        values.append((name,int(hit["added"])-int(hit["dropped"]),int(fp["added"])-int(fp["dropped"]),
                       int(y["V_type"])-int(x["V_type"]),int(y["V_location"])-int(x["V_location"]),
                       hit["added"],hit["dropped"],x["V_location_n"]))
    assert len(values)==18
    assert all(sum(z[i] for z in values)==int(dest[k])-int(src[k]) for i,k in
               enumerate(("batch_hit10","batch_fp10","V_type","V_location"),start=1))
    limit=max(1,max(abs(v[1]) for v in values))
    html+=('<details open><summary>88行对照拆到18品 · 每品60对</summary>'
           '<small>按检出变化排序。短条中线为零，右侧为多检。类型与位置列是实答净变化。右栏为位置题分母。</small>')
    html+=table(["品类","检出变化","净检出","救 / 丢","净误报","净类型","净位置","位置题"],
        [(False,[escape(name),bar(d,limit),delta(d),f"{add} / {drop}",delta(fp,True),delta(t),delta(q),n])
         for name,d,fp,t,q,add,drop,n in sorted(values,key=lambda z:(-z[1],z[0]))])
    html+="</details>"
    html+="<h2>早退值不值得 · 锁定 X 门</h2><p>这一组用 X 其他17品正常件冻结的门。除纯几何和仅 m 外，用 m 与 g16.4 的标准分相加。报警才追问类型，附外部四票位置。最后一列要求检出、类型和位置同时正确。</p>"
    main={(z["arm"],z["support"]):z for z in read(root,"w-cascade-main")}
    costs={z["arm"]:z for z in read(root,"w-cascade-cost") if z["support"]==support}
    deltas={(z["reference"],z["metric"]):z for z in read(root,"w-cascade-ci") if z["support"]==support}
    f=main["fixed28",support]
    rows=[]
    for a,title in (("g16","纯 g16"),("all20","常调20"),("m28","常调28 · 仅 m"),("all28","常调28"),
                    ("fixed28","早退28"),("all76","常调76"),("h24","H24 88"),("global","Global 88"),
                    ("div","DIV 88"),("full","双全")):
        d=main[a,support]
        c=costs[a]
        rows.append((a=="fixed28",[title,c["binary_calls"],c["all_calls"],f"{float(c['mean_total_rows']):.2f}",
                     d["hit"],d["fp"],d["type_correct"],d["located"],d["joint"]]))
    html+=table(["路线","二元调用","总调用","行/图","检出","误报","检出且类型对","检出且位置对","三步全对"],rows)
    html+='<p class="note">调用数按2,160张图合计，行/图包括追问的视觉行。这里是决策回放和计算量统计，时间需另查实测。两套支持是替代情景。</p>'
    html+="<h3>早退28相对各条常调路线的配对变化</h3>"
    rows=[]
    for a,title in [("all28","常调28"),("all20","常调20"),("all76","常调76"),("global","Global 88"),("full","双全")]:
        row=[title]
        for metric in ("hit","fp","joint"):
            c=deltas[a,metric]
            change=int(f[metric])-int(main[a,support][metric])
            assert change==float(c["gained"])-float(c["lost"])
            row.extend([delta(change,metric=="fp"),ci(c)])
        rows.append((a=="all28",row))
    html+=table(["对照","净检出","区间 pp","净误报","区间 pp","净三步","区间 pp"],rows)
    html+="<p>两套支持都检出时，常调28有577件，早退28有568件。至少一套误报的正常件从153减为143。这是换支持的稳定性读数，推理时每次只给一张支持。</p>"
    assert [main[a,"both"][k] for k in ("hit","fp") for a in ("all28","fixed28")]==["577","568","153","143"]
    return html+"</article>"


def build(root:Path):
    intro="""<!DOCTYPE html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>同样88行，要把预算给谁 · E002</title><style>"""+STYLE+"""</style><body>
<header><small>E002　/　Real-IAD　/　W　/　训练发现池 18 品 · 冻结 Qwen</small>
<h1>同样88行，要把预算给谁</h1>
<p>把部分待检行换给正常参照，并改用第24块的疑点。两套支持都能多检出异常，也都少答对了方位。切换支持，看哪些品类与总体相反。</p></header>
<input type="radio" name="support" id="R1" checked><label for="R1">正常支持 R1</label>
<input type="radio" name="support" id="R2"><label for="R2">正常支持 R2</label>"""
    links=["w-native","w-answers","w-changes","paired","w-products","w-cascade-main","w-cascade-cost","w-cascade-ci"]
    end='<footer>仅限 gpu41 本次发现实验。两组门的校准与答题条件不同。<br><a href="../../REPORT-INCREMENT.md">报告与解释边界</a> · '
    end+=" · ".join(f'<a href="{f}.csv">{f}</a>' for f in links)+"</footer></body></html>\n"
    return intro+panel(root,"R1")+panel(root,"R2")+end


def verify(root):
    """Audit offline. No GPU or reference to the raw execution directories."""
    from hashlib import sha256
    import json
    meta=json.loads((root/"manifest.json").read_bytes())
    for f,record in meta["outputs"].items():
        path=root/(f+".csv")
        if sha256(path.read_bytes()).hexdigest()!=record["sha256"]:
            raise ValueError(f"bad digest {path}")
    html=build(root).encode("utf-8")
    if html!=(root/"compare.html").read_bytes() or sha256(html).hexdigest()!=meta["compare"]:
        raise ValueError("panel does not match CSV inputs")
    return len(meta["outputs"])


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",required=True,type=Path)
    n=verify(parser.parse_args().verify)
    print(f"{n} CSV hashes and W panel match")
