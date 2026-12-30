"""Standalone, script-free evidence reader built only from the release CSVs."""
import csv
from html import escape


def index(root,source,keys,**match):
    found={}
    with (root/(source+".csv")).open(encoding="utf-8") as f:
        for z in csv.DictReader(f):
            if any(z[k]!=v for k,v in match.items()):
                continue
            key=tuple(z[k] for k in keys.split())
            if key in found:
                raise ValueError(f"two rows for {source} {key}")
            found[key]=z
    return found


def number(x,digits=3,sign=True):
    v=float(x)
    if abs(v)<.5*10**-digits:
        v=0.
    return (f"{v:+.{digits}f}" if sign and v else f"{v:.{digits}f}").replace("-","−")


def estimate(z,scale=1,digits=3):
    low,high=sorted([float(z[k])*scale for k in ("lo","hi")])
    val=scale*float(z["value"])
    state="uncertain" if low<=0<=high else "positive" if low>0 else "negative"
    return (f'<span class="effect {state}">{number(val,digits)}</span>'
            f'<small>[{number(low,digits,False)}, {number(high,digits,False)}]</small>')


def forest(data,scale=1,digits=3):
    bounds=max(.000001,max(abs(float(z[k])*scale) for _,z in data for k in ("lo","hi","value")))*1.12
    def pct(v):
        return 50+float(v)/bounds*50
    lines=[]
    for name,z in data:
        lo,hi=sorted(float(z[k])*scale for k in ("lo","hi"))
        x=pct(float(z["value"])*scale)
        color="flat" if lo<=0<=hi else "pos" if lo>0 else "neg"
        lines.append(f'<div class="row"><span>{escape(name)}</span><div class="plot {color}" aria-hidden="true">'
            f'<i style="left:{pct(lo):.3f}%;width:{pct(hi)-pct(lo):.3f}%"></i>'
            f'<b style="left:{x:.3f}%"></b></div><div>{estimate(z,scale,digits)}</div></div>')
    return '<div class="forest">'+"".join(lines)+'</div>'


def table(labels,rows):
    return ('<div class="scroll"><table><thead><tr>'+"".join(f"<th>{escape(s)}</th>" for s in labels)+
            '</tr></thead><tbody>'+"".join('<tr>'+"".join(f"<td>{v}</td>" for v in row)+'</tr>' for row in rows)+
            '</tbody></table></div>')


def link(name,caption):
    return f'<a href="{name}.csv">{caption} ↗</a>'


def sender(root,m,s):
    raw=index(root,"sender-main","kind term metric",model=m,support=s,contrast="O.V-N",stratum="all")
    data=[]
    for k,title in [("kv","同时换 K、V"),("k","只换 K"),("v","只换 V")]:
        data.append((title,number(100*float(raw[k,"T","W"]["value"]),1,False),
                     number(100*float(raw[k,"P","W"]["value"]),1,False),
                     estimate(raw[k,"E","W"],100,2),estimate(raw[k,"E","F"]),estimate(raw[k,"E","yes"],100,2)))
    return ("<section><div class='head'><em>V1</em><h2>第一次跨窗，什么能传到另一件工件？</h2></div>"
            "<p>固定第三件正常工件，只改第 8 个视觉块中外围格读取的来源。供体先用异常件，再用配对正常件。"
            "分数更偏向 Yes 记一次胜，平局记半次。T 取异常窗，P 取匹配窗，两者均不直接送给语言模型。</p>"
            +table(("供体操作","T 胜率 %","P 胜率 %","净胜率差 · 点","净分差","净 Yes 差 · 点"),data)
            +"<p class='note'>每个净差都先在同件上算 T 减 P。对正常接收者诱发 Yes 属误报，用来追踪信息传播。"
            "351 对，正常图 576 行，待检图只送外围。T 和 P 依赖离线标注与匹配。"+link("sender-decision","判据")+"　"+link("sender-changes","逐项得失")+"</p></section>")


LABELS = {
    "history":[("b","禁读前格"),("s","前格内容换成自身"),("r","反向可见")],
    "spacing":[("i","只换库内分配"),("m","只换正常总量"),("t","两者同换")],
}


def full(root,k,m,s):
    main=index(root,k+"-main","contrast term metric",model=m,support=s)
    ans=index(root,k+"-answers","arm camera_mode",model=m,support=s,batch="all")
    if k=="history":
        name,title,description="O5","正常格被待检图读到前，需要先相互交流吗？",(
            "禁止正常格读取此前的正常格，或保留原有质量而改为读自身的值。反向臂改为读取后格。仅待检行看到干预后的正常库。")
    else:
        gap="102 改到 26" if m=="ad" else "26 改到 102"
        name,title,description="O6","两张图之间的位置间隔改变了什么？",(
            "将待检图读正常图的旋转间隔从 "+gap+"。正常库内各格的相对权重和正常库占全部注意力的份额分开改变。")
    rows=[]
    for arm,label in [("a","原样"),*LABELS[k]]:
        z=ans[arm,"same"]
        rows.append((label, str(z["V_yes"])+"/"+str(z["N_yes"]),
            str(z["batch_hit10"])+"/"+str(z["batch_fp10"]),
            number(100*float(main[arm,"same","within_auc"]["value"]),2,False),
            number(main[arm,"same","mV"]["value"]),number(main[arm,"same","mN"]["value"]),
            number(main[arm,"same","D"]["value"]),number(main[arm,"shift","D"]["value"]),
            estimate(main[arm,"A","D"])))
    return (f"<section><div class='head'><em>{name}</em><h2>{title}</h2></div><p>{description}</p>"
            +table(("操作","实答检 / 误","重标检 / 误","品内 AUC %","异常 m","正常 m","同机 D","异机 D","同机优势 A"),rows)
            +"<p class='note'>检出 / 误报各以 360 件为分母。仅 D 同时列出两种机位。重标门按批用其余品类的正常件定在 10% 目标，表中列实际计数。</p>"
            +"<h3>同机优势相对原样的变化</h3>"
            +forest([(label,main["a-"+arm,"A","D"]) for arm,label in LABELS[k]],-1)
            +"<p class='note'>图中向右代表干预后的同机优势更大。若只是异机 D 降低，同机使用并没有获益。"
            +link(k+"-main","效应与区间")+"　"+link(k+"-flips","二元改答")+"</p></section>")


def products(root,m,s):
    p=index(root,"history-products","contrast term product",model=m,support=s)
    q=index(root,"spacing-products","contrast term product",model=m,support=s)
    groups=sorted({x[-1] for x in p})
    if len(groups)!=18:
        raise ValueError("incomplete product grid")
    rows=[]
    for name in groups:
        if p["a","A",name]!=q["a","A",name]:
            raise ValueError("O5 and O6 natural outcomes disagree")
        def change(data,arm,term):
            v=-float(data["a-"+arm,term,name]["D"])
            return f'<span class="{"positive" if v>0 else "negative" if v<0 else ""}">{number(v)}</span>'
        rows.append((escape(name),number(p["a","A",name]["D"]),change(p,"b","same"),change(p,"b","A"),
                     change(p,"s","A"),change(q,"i","A"),change(q,"m","A"),change(q,"t","same"),change(q,"t","A")))
    return ("<details><summary>查看全部 18 个品类的正反例</summary><p>每品 20 对。Δ 均按干预减原样计算。"
            "这些是小样本描述量，未逐品作显著性判断。</p>"
            +table(("品类","原样 A","禁读 ΔD同","禁读 ΔA","换自身 ΔA","分配 ΔA","总量 ΔA","同换 ΔD同","同换 ΔA"),rows)
            +"</details>")


def affinity(root,m,s):
    rows=index(root,"affinity-main","gap phase term",model=m,support=s,metric="H",role="normal")
    series=[]
    for gap in ("26","102"):
        for phase,label in (("live","真实位置"),("center","统一中心"),("live-roll","真实减轮换")):
            series.append((f"间隔 {gap} · {label}",rows[gap,phase,"same"]))
    return ("<section><div class='head'><em>O7</em><h2>第一层会优先读对应区域吗？</h2></div>"
            "<p>同机正常件，16 个正常均值池和 12 个待检原格。H 等于读对应池的条件概率，减去把目标池号与 12 行全部交叉后的均值。"
            "所有头等权。图中单位为万分之一，刻度只在本图内共用。</p>"
            +forest(series,10000,2)
            +"<p class='note'>轮换只改变待检位置，保留原物理目标。这里只重算第一层的 Q、K，不能推出最终选择或回答。"
            +link("affinity-main","各机位与两侧差异")+"</p></section>")


def panel(root,m,s):
    label="AD-Copilot" if m=="ad" else "原生 Qwen"
    return (f'<article id="p-{m}-{s}" class="panel"><h2 class="panel-title">{label} · {s}</h2>'
            +sender(root,m,s)+full(root,"history",m,s)+full(root,"spacing",m,s)+products(root,m,s)+affinity(root,m,s)
            +"</article>")


STYLE = """
:root{font-family:system-ui,-apple-system,"Noto Sans CJK SC",sans-serif;color:#1c302f;background:#f4f5ee;line-height:1.6}
*{box-sizing:border-box}body{margin:0}main{max-width:1160px;margin:0 auto;padding:36px 24px 52px}
header{max-width:850px;margin-bottom:24px}header span,em{letter-spacing:.14em;color:#136456;font-size:.83rem;font-style:normal;font-weight:730}
h1{font-size:clamp(1.65rem,4vw,2.6rem);letter-spacing:-.02em;line-height:1.2;margin:.5em 0}
h2{font-size:1.24rem;margin:0;line-height:1.45}h3{font-size:1rem;margin-top:26px}
p{max-width:940px;font-size:.98rem;margin:.8rem 0}.note,footer{font-size:.88rem;color:#4f6260}
section,details{background:#fff;border:1px solid #dbe1da;padding:23px 25px;border-radius:15px;margin:15px 0}
summary{cursor:pointer;font-weight:700}a{color:#096050;text-underline-offset:3px}
.head{display:flex;gap:14px;align-items:baseline}.head em{white-space:nowrap;color:#086254}
input{position:absolute;width:1px;height:1px;opacity:0}label{display:inline-block;line-height:1.3;background:#e5e9df;border:1px solid #c6d0c6;margin:0 4px 6px 0;cursor:pointer;padding:11px 17px;border-radius:9px;font-weight:600;font-size:.9rem}
label:hover{border-color:#005a48}input:focus-visible+label{outline:3px solid #cb661b;outline-offset:2px}
input:checked+label{background:#114f48;border-color:#114f48;color:white}
.panel,.panel-title{display:none}.scroll{overflow-x:auto;padding-bottom:4px}table{width:100%;border-collapse:collapse;font-size:.88rem;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
th{font-weight:600;color:#52645e;background:#f1f4ef}th,td{border-bottom:1px solid #e7eae4;padding:8px 9px}
td:first-child,th:first-child{text-align:left}tbody tr:hover{background:#faf6e9}
small{display:block;font-size:.78rem;color:#50625e;font-weight:400;white-space:nowrap}.effect{font-weight:670}
.forest{max-width:850px;margin:12px 0}.row{display:grid;grid-template-columns:minmax(112px,1.1fr) 2.6fr minmax(140px,1fr);align-items:center;gap:14px;border-bottom:1px solid #ecede8;font-size:.9rem}
.row>div:last-child{text-align:right;font-variant-numeric:tabular-nums;line-height:1.32;padding:6px 0}
.plot{position:relative;height:100%;background:linear-gradient(to right,transparent 0 24.9%,#eef0ec 24.9% 25%,transparent 25% 49.8%,#798780 49.8% 50.2%,transparent 50.2% 75%,#eef0ec 75% 75.1%,transparent 75.1% 100%)}
.plot i,.plot b{position:absolute;top:50%;display:block;background:currentColor}.plot i{height:3px;transform:translateY(-50%)}
.plot b{height:10px;width:10px;border-radius:50%;transform:translate(-50%,-50%);box-shadow:0 0 0 2px #fff}
.pos,.positive{color:#06634d}.neg,.negative{color:#a64119}.flat{color:#607571}
@media(max-width:640px){main{padding:22px 10px}section,details{padding:16px 13px}label{padding:11px 10px;font-size:.82rem}
.row{grid-template-columns:1fr 125px;gap:0 8px}.plot{grid-row:2;grid-column:1/-1;height:24px}.row>span{font-size:.86rem}}
@media print{.panel,.panel-title{display:block!important}.panel{break-before:page}input,label{display:none}main{padding:0}table{font-size:8pt}.scroll{overflow:visible}section{break-inside:avoid}}
"""


def build(root):
    modes=[(m,s) for m in ("ad","qwen") for s in ("R1","R2")]
    controls,panels,rules=[],[],[]
    for i,(m,s) in enumerate(modes):
        slug=m+"-"+s
        rules.append(f'#r-{slug}:checked~#p-{slug}{{display:block}}')
        name="AD" if m=="ad" else "Qwen"
        controls.append(f'<input type="radio" id="r-{slug}" name="panel" aria-controls="p-{slug}"'
                        +(' checked' if not i else '')+f'><label for="r-{slug}">{name} · {s}</label>')
        panels.append(panel(root,m,s))
    return ("""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>E002 · 正常参照怎样影响判断</title>
<style>"""+STYLE+"".join(rules)+"""</style></head><body><main>
<header><span>LIGHTWEIGHT TRAINING　/　E002　/　Z · 复用 X</span>
<h1>正常参照怎样影响判断</h1>
<p>切换模型和正常支持，检查同一判断在两套参照下能否重复。R1、R2 共用待检工件。每次只给一张正常图。所有结果均限训练发现池。</p>
<p class="note">m 为 Yes 相对 No 的对数分差。D 为异常 m 减正常 m，A 为同机 D 减去同一正常件换机位后的 D。
两模型分数刻度不同，只在模型内比较 m、D、A。括号为按 18 品整组重抽 4,000 次的 95% 区间，未校正多重比较。图中竖线为零。</p></header>"""
            +"".join(controls)+"".join(panels)+"""
<footer>V1 只读外围。O5 与 O6 都读双全图各 576 行，AD 移除比较行。O7 是首层局部诊断。
<a href="compete-task-overlap.csv">V7 三问变动</a>　<a href="README.md">证据目录</a>　<a href="../../REPORT-RESUME.md">最后一组报告</a>　<a href="../../ROUTING.md">跨实验综合</a></footer>
</main></body></html>""")

def guide(outputs):
    """A compact reading key plus a generated list of every exported table."""
    chapters = (("sender","V1 · 第一次跨窗"),("history","O5 · 正常格的历史"),
                ("spacing","O6 · 跨图间隔"),("affinity","O7 · 首层对应"),
                ("compete","V7 · 末块竞争"),("","运行账"))
    groups = {prefix:[] for prefix,_ in chapters}
    for name,r in sorted(outputs.items()):
        k = next(k for k,_ in chapters if not k or name.startswith(k+"-"))
        if not k and name not in ("cost","waves","workers"):
            raise ValueError("unknown table "+name)
        groups[k].append(f"[{name}]({name}.csv)（{r['records']:,}）")
    index = "\n\n".join("**"+caption+"**　"+" · ".join(groups[k]) for k,caption in chapters)
    return """# E002 最后阶段证据

[切换模型和支持](readout.html) · [最后一组报告](../../REPORT-RESUME.md) · [Routing 综合](../../ROUTING.md) · [复核手册](../../RUNBOOK-RESUME.md) · [原判据和修订](../../RESUME.md) · [前四次运行的表](../increment/README.md)

## 从一个问题查起

| 想核查的判断 | 最短路径 |
|---|---|
| 异常窗的影响可否传到另一件正常工件 | 从 [V1 主表](sender-main.csv) 取 `stratum=all, contrast=O.V-N, kind=kv, term=E`，依次看 W、F、yes。对照 [判据](sender-decision.csv)、[同件转移](sender-changes.csv) 和 [反例](sender-examples.csv) |
| 正常图先在内部交流是否有益 | [O5 主表](history-main.csv) 取 `metric=D, term=A`，读 a、a-b、a-s、a-r。再看同机与异机 D、mN 和 mV 各自怎么变。回查 [实答](history-answers.csv) 与 [各层改动](history-capture.csv) |
| 是读多少，还是读什么 | [O6 主表](spacing-main.csv) 看 a-t，随后看 a-i 与 m-t、a-m 与 i-t。用 [逐层记录](spacing-layers.csv) 查总质量和条件分布，用 [同一题的改变](spacing-flips.csv) 查原始回答 |
| 位置先验能否解释选择 | [O7](affinity-main.csv) 先固定模型和间隔，看 `role=normal, metric=H` 的 live、center、live-roll。再与 [O6 首层](spacing-first.csv) 区分输入规模 |
| 让正常图和窗外内容竞争是否有用 | 用 [V7 主表](compete-main.csv)、[同件差](compete-contrasts.csv) 对照 y 与 a、e，查 [剂量](compete-geometry.csv) 和 [多问重叠](compete-task-overlap.csv) |

## 读表时保留方向

- 本次子运行 Z 使用 X 已见的 18 品、360 对工件。V1 有 351 对符合分区约束。V 和 N 各占一个独立工件，各自作答。R1 和 R2 是同一待检件的两次单支持条件。比例以 1 为满量，分数 m 为 Yes 相对 No 的对数分差。D=mV−mN，C=(mV+mN)/2。模型间只对比概率量及差值。区间按 18 品配对重抽 4,000 次。分品、分头和极值件只作定位。
- V1 在第 8 个视觉块更换 U 从 T 或 P 读取的键 k、值 v 或两者 kv。O 是同品同机位另一正常工件。O.V-N 固定 O 作接收者，供体取 V 减 N。T 是标注触及的窗，P 是匹配窗。E=T−P。W 为供体分差为正计 1、为零计半的比例，F 为供体分差，yes 为真实 Yes 之差。小写 t、p 用于物理端点。身份、交换与同换 O 另列。O 的 Yes 是误报。
- O5、O6 的自然臂 a 共用两张完整图的答案。same 是同机，shift 是同件正常图换邻机，A=same−shift。O5 的 b 禁读前格，s 改用等质量自身值，r 反向可见。O6 的 i 只换正常库内条件权重，m 只换库的总质量，t 同换。AD 改短，原生改长。主表 `a-t` 始终是 a 减 t。判据按长减短判断，网页按改动减原样展示。
- 主表中的 `within_auc` 为品内排序，平局算半。answers 用件数，main 用均值或比例。batch 为按批留出整品，用其他品的正常件定目标误报 10% 的门。control 沿用自然同机门。两者均不改变实答。changes 按 before 到 after，表中含干预回原样的方向。nIJ 是转移数，二元 0/1/2 为 No/Yes/无效，排序为负/正/平。flips 只列确实改变的二元答案，固定原样到干预的方向。
- O7 的 H 是正常库内部对应概率减全交叉对照。live 为原格相位，roll 只轮换位置，center 共用中心位置。原始值是概率差，报告将其乘 10,000。16 个均值池和 12 格构成的短输入，与 O6 的 576 加 576 行不能直接合并。
- V7 的 y 是逐行竞争，a 为原样，m 和 e 是同头常数，分别保持混合系数均值和写入能量。s 轮换，q 只保留待检侧逐行变化，w 和 d 分别用错机位提供系数或方向。task-deltas 用正确性差，正常二元 +1 表示救回。方位和两问均对各以 328 件为分母。无题不计。

## 全部表及数据行数

""" + index + """

[清单](manifest.json) 的 outputs 将每张表连回仓外来源。inputs 记录来源指纹，extras 记录网页和本页指纹。工作进程的回答行数包含复用和重放，不能当成新样本数。原始预测、逐层明细和失败尝试留在 gpu41，定位见[运行手册](../../RUNBOOK-RESUME.md)。网页直接打开即可，无联网或脚本依赖。
"""
