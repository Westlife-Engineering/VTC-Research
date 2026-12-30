"""A local, reproducible explorer of hidden regions. No pictures, external links or model needed."""
import argparse
import csv
import json
import math
from pathlib import Path


def data(root):
    def read(name):
        with (root/(name+".csv")).open(encoding="utf-8") as f:
            return list(csv.DictReader(f))
    def indices(raw,limit):
        u = list(map(int,raw.split()))
        assert len(u)==len(set(u))>0 and min(u)>=0 and max(u)<limit
        return u
    items = {}
    for z in read("x-hidden-windows"):
        key = z["pair_id"]
        t,p = indices(z["truth"],36),indices(z["placebo"],36)
        assert key not in items and len(t)==len(p) and set(t).isdisjoint(p)
        items[key] = dict(id=key,t=t,p=p,anchor=z["anchor"],s={"R1":{},"R2":{}})
    assert len(items)==351
    for z in read("hidden-examples"):
        item = items[z["pair_id"]]
        assert item["anchor"]==z["anchor"] and len(item["t"])==int(z["n_t"])
        assert 576-32*len(item["t"])==int(z["n_u"])
        for k in ("product","code","camera","bin","batch"):
            assert item.setdefault(k,z[k])==z[k]
        view = item["s"][z["support"]]
        m = z["model"]
        assert m in ("ad","qwen") and m not in view
        view[m] = [float(z[h+"_"+side]) for side in ("V","N") for h in ("x","r","yes")]
        for side in ("V","N"):
            assert view.setdefault("base"+side,float(z["g16_"+side]))==float(z["g16_"+side])
    for z in read("hidden-cells"):
        view = items[z["pair_id"]]["s"][z["support"]]
        a = z["arm"]
        assert a in ("g16","g24")
        side = {"visible":"V","normal":"N"}[z["role"]]
        name = a+side
        cells = indices(z["cells"],576)
        assert name not in view and len(cells)==12
        view[name] = [float(z["win"]),cells]
        if a=="g16":
            assert view[name][0]==view["base"+side]
        if side=="V":
            view[name].extend([int(z["hits"]),float(z["area"])])
            assert (0<=view[name][3]<=1.000001 and view[name][2]==int(view[name][3]>0))
    rows = sorted(items.values(),key=lambda z:(z["product"],z["camera"],z["id"]))
    for k,s in enumerate(("R1","R2")):
        views = [z["s"][s] for z in rows]
        assert all(len(v)==8 for v in views)
        for name,expected in (("ad",(239,250)),("qwen",(226,211)),("g16V",(303,310)),("g24V",(314,318))):
            assert all(math.isfinite(v[name][0]) and v[name][0]!=0 for v in views)
            assert sum(v[name][0]>0 for v in views)==expected[k]
        assert sum(v["g16V"][0]<0<v["ad"][0] for v in views)==(36,29)[k]
        assert sum(v["g16V"][0]>0>v["ad"][0] for v in views)==(100,89)[k]
    return rows


STYLE = """
:root{--ink:#152f3a;--quiet:#536872;--line:#cdd8d9;--paper:#f7f6f0;--T:#f6bd75;--P:#76c9be}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.6 system-ui,sans-serif}
main{max-width:1160px;margin:auto;padding:28px 30px 54px}
small,footer,p,.label{color:var(--quiet)}a{color:#006b66}header{border-top:5px solid var(--ink);padding:16px 0 0}
h1{font-size:clamp(24px,4vw,39px);margin:.15em 0;line-height:1.35;letter-spacing:-.025em}
h2{font-size:20px;margin:0 0 8px}p{margin:6px 0 15px;max-width:58em}
select,button{background:white;color:var(--ink);border:1px solid #9daeb2;font:inherit;border-radius:5px;padding:7px;max-width:100%}
select:focus,button:focus{outline:3px solid #e88933}button{cursor:pointer;padding-inline:14px}button:disabled{opacity:.45}
nav,.controls,.legend{display:flex;gap:10px;flex-wrap:wrap;align-items:center}nav{justify-content:space-between}
#item{min-width:180px;flex:1}label{font-size:14px}label select{display:block;font-size:16px}
#headline{font-size:16px;background:var(--ink);color:white;padding:10px 15px;margin:18px 0;line-height:1.8}
article{display:grid;grid-template-columns:1fr 1.04fr;gap:28px;margin:18px 0 0}
.chart{padding:18px;background:white;border:1px solid var(--line);border-radius:8px}
#grid{max-width:464px;margin:16px auto;aspect-ratio:1;display:grid;grid-template-columns:repeat(6,1fr);gap:3px}
.win{display:grid;grid-template-columns:repeat(4,1fr);gap:1px;background:white}
.cell{aspect-ratio:1;background:#e6ebec;display:grid;place-items:center}
.T .cell,.key.T{background:var(--T)}.P .cell,.key.P{background:var(--P)}
.key{padding:1px 6px;border-radius:3px;background:#e6ebec}.dot{width:60%;aspect-ratio:1;border-radius:100%;background:var(--ink);box-shadow:0 0 0 1px white}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:15px}
td,th{text-align:right;border-bottom:1px solid var(--line);padding:10px 5px}th:first-child,td:first-child{text-align:left}
th{font-weight:550}.spot{background:#e3ece9}#detail{padding:14px 0}summary{cursor:pointer}
footer{font-size:14px;border-top:1px solid var(--line);padding-top:13px;margin-top:20px}
code{font-size:13px;overflow-wrap:anywhere;user-select:all}#count{min-width:5.7em;text-align:center}
@media(max-width:820px){main{padding:16px}article{grid-template-columns:1fr}.chart{padding:12px}td,th{padding:8px 3px}#item{min-width:100%}}
"""

BODY = """
<main><header><nav><small>E002　/　C9 · C10　/　351 对发现工件</small><a href="../../REPORT-INCREMENT.md">回到研究报告</a></nav>
<h1>看不见两块区域，还能分清信息从哪里来吗？</h1>
<p>把真实疑点所在的整窗 T 和匹配区 P 都藏起来。语言模型只看到剩余的 U 和一张正常图。轮流封住一块的传播，比较哪一块能让外围显得更异常。</p></header>
<div class="controls">
<label>正常图<select id="ref"><option>R1</option><option>R2</option></select></label>
<label>筛选异常件<select id="rule"><option value="gain">g16 猜错、AD 猜对</option><option value="loss">g16 猜对、AD 猜错</option>
<option value="wrong">两者都错</option><option value="right">两者都对</option><option value="mix">g16 与 g24 分歧</option>
<option value="diff">AD 与原生外围分歧</option><option value="shift">换支持后 AD 改判</option><option value="all">全部</option></select></label>
<label>品类<select id="product"><option value="">全部 18 品</option></select></label>
<label>格子标记<select id="which"><option>g16</option><option>g24</option></select></label>
<label>工件<select id="side"><option value="V">异常件 V</option><option value="N">正常件 N</option></select></label>
</div><div id="headline" role="status"></div>
<div class="controls"><select id="item" aria-label="工件对"></select><button id="prev">上一件</button><span id="count"></span><button id="next">下一件</button></div>
<article id="panel"><section class="chart"><h2 id="title"></h2>
<div class="legend"><span class="key T">T 真实区</span><span class="key P">P 匹配区</span><span class="key">U 外围</span><small>● 前 12 格</small></div>
<div id="grid" role="img" aria-label="24乘24格的区域示意图"></div><div id="caption"></div></section>
<section><h2>同一对，两侧各自判断</h2><p id="note"></p>
<table><thead><tr><th>读法</th><th>异常件 V</th><th>正常件 N</th></tr></thead><tbody id="numbers"></tbody></table>
<div id="detail"></div>
<details open><summary>怎样读这个差值</summary>
<p>正数偏向 T，负数偏向 P。外围读数是封住 P 减封住 T 的异常分。开放对照保留相同重排，两个区域均可传播，微小差异也可能翻号。几何读数是 T 减 P 的窗分，直接看到两块区域。</p>
<p>同一列请看方向。分数来自不同模型或不同计算，大小不可直接比。正常件套用配对异常件的区域，偏向 T 表示位置偏好。筛选条件始终根据异常件，切到正常件只改变标记。</p></details>
<small id="trace"></small><br><code id="id"></code></section></article>
<noscript>交互筛选需要浏览器允许本地脚本。也可从下方三张表逐件查阅。</noscript>
<footer>区域来自标注和匹配对照，图中为坐标示意。一个整窗含 4×4 格。12格是额外的原生选格诊断，语言模型实验读取全部 U。AD 已去掉比较行。两次换参共用工件和区域。<br>
<a href="hidden-examples.csv">读出明细</a>　<a href="x-hidden-windows.csv">两个区域</a>　<a href="hidden-cells.csv">几何短名单</a>　<a href="hidden-main.csv">整品区间</a>　<a href="two-gate-changes.csv">盲选重判</a></footer></main>
"""

SCRIPT = r"""
const by=id=>document.getElementById(id);
const rows=JSON.parse(by("records").textContent);
const name=(i,s)=>i.product+" · "+i.camera+" · "+i.code+" · "+i.id.slice(0,12);
const option=(id,value,label)=>{let x=document.createElement("option");x.value=value;x.textContent=label;by(id).append(x)};
const same=(d,s)=>d.s[s],other=s=>s==="R1"?"R2":"R1";
function test(d,s,filter){
  let a=same(d,s),v=a.ad[0]>0,g=a.g16V[0]>0;
  return ({gain:v&&!g,loss:!v&&g,wrong:!v&&!g,right:v&&g,mix:g!==(a.g24V[0]>0),
    shift:v!==(same(d,other(s)).ad[0]>0),diff:v!==(a.qwen[0]>0),all:true})[filter];
}
function fmt(x){return (x>0?"T　+":x<0?"P　−":"平　")+Math.abs(x).toFixed(4)}
function draw(d,s,side,k){
  let grid=by("grid"),a=same(d,s),data=a[k+side],top=new Set(data[1]),nt=0,np=0;
  grid.replaceChildren();
  for(let w=0;w<36;w++){
    const part=d.t.includes(w)?"T":d.p.includes(w)?"P":"U";
    const win=document.createElement("div");win.className="win "+part;
    for(let j=0;j<16;j++){
      const r=Math.floor(w/6)*4+Math.floor(j/4),c=(w%6)*4+j%4,id=r*24+c;
      let e=document.createElement("div");e.className="cell";e.title="窗 "+w+" · 格 "+id+" · "+part;
      if(top.has(id)){let b=document.createElement("span");b.className="dot";e.append(b);
        if(part==="T")nt++;if(part==="P")np++}
      win.append(e);
    }
    grid.append(win);
  }
  by("caption").textContent=k+" 的 12 格中，T 内 "+nt+" 格，P 内 "+np+" 格，U 内 "+(12-nt-np)+" 格。"+
    (side==="V"?"覆盖标注面积的 "+(data[3]*100).toFixed(1)+"%。":"正常件没有异常标注。");
  by("title").textContent=(side==="V"?"异常件":"正常件")+"　"+d.product+" · "+d.camera;
  let table=by("numbers");table.replaceChildren();
  for(let [label,x,y,focus] of [["AD 外围",a.ad[0],a.ad[3],false],["原生外围",a.qwen[0],a.qwen[3],false],
       ["g16",a.g16V[0],a.g16N[0],k==="g16"],["g24",a.g24V[0],a.g24N[0],k==="g24"],
       ["AD 开放",a.ad[1],a.ad[4],false],["原生开放",a.qwen[1],a.qwen[4],false]]){
    let row=document.createElement("tr");if(focus)row.className="spot";
    for(let v of [label,fmt(x),fmt(y)]){let e=document.createElement("td");e.textContent=v;row.append(e)}
    table.append(row);
  }
  let opp=same(d,other(s));
  by("detail").textContent="换到 "+other(s)+" 时，AD 异常件 "+fmt(opp.ad[0])+"，正常件 "+fmt(opp.ad[3])+"。";
  by("note").textContent="本次使用 "+s+"。T、P 各有 "+d.t.length+" 个窗，U 有 "+(576-d.t.length*32)+
     " 格。几何分歧重判在异常件上"+(test(d,s,"mix")?"触发。":"不触发。");
  by("trace").textContent="区域来源 "+d.anchor+" · "+d.batch+" · "+d.bin+" · "+d.code;
  by("id").textContent=d.id;
}
let selected=[];
function show(i){
  let n=selected.length;by("panel").style.display=n?"":"none";
  by("prev").disabled=i<=0;by("next").disabled=i>=n-1;by("item").disabled=n===0;
  by("count").textContent=(n?i+1:0)+" / "+n;
  if(n){by("item").selectedIndex=i;draw(selected[i],by("ref").value,by("side").value,by("which").value)}
}
function refresh(){
  let s=by("ref").value,p=by("product").value,f=by("rule").value;
  let pool=rows.filter(d=>!p||p===d.product);
  selected=pool.filter(d=>test(d,s,f));
  let n=k=>pool.filter(d=>test(d,s,k)).length;
  by("headline").textContent=s+" · "+pool.length+" 对中，以 AD 外围替代 g16，救回 "+n("gain")+" 件，反向丢失 "+n("loss")+
    " 件。"+(selected.length?"当前筛选 "+selected.length+" 件。":"该品类没有匹配项，请切换筛选条件。");
  by("item").replaceChildren();selected.forEach((d,j)=>option("item",j,name(d,s)));show(0);
}
for(let p of new Set(rows.map(d=>d.product)))option("product",p,p);
for(let id of ["ref","rule","product"])by(id).onchange=refresh;
for(let id of ["item","side","which"])by(id).onchange=()=>show(by("item").selectedIndex);
by("prev").onclick=()=>show(by("item").selectedIndex-1);
by("next").onclick=()=>show(by("item").selectedIndex+1);
refresh();
"""


def build(root):
    raw = json.dumps(data(root),ensure_ascii=False,separators=(",",":"),allow_nan=False)
    raw = raw.replace("<","\\u003c")
    return ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>E002　外围证据</title><style>'+STYLE+'</style><body>'+BODY+
            '<script type="application/json" id="records">'+raw+'</script><script>'+SCRIPT+'</script></body></html>\n')


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",type=Path,required=True)
    directory = parser.parse_args().verify
    assert (directory/"windows.html").read_bytes()==build(directory).encode()
    print("351 common partitions, 1404 model comparisons, 2808 cell sets and HTML match")
