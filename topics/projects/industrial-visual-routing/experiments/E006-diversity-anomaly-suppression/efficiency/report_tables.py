"""Build the Markdown tables directly from the registered CSVs."""
from pathlib import Path
import csv
import sys

METHODS=("P61-160510","P61-36231","P53-72463","P24b")
DS=("VisA","MVTec","KSDD2")
BRANCH={m:(("L","B","U") if m!="P24b" else ("low","high")) for m in METHODS}


def table(header,rows):
    def line(items):
        assert len(items)==len(header)
        return "| "+" | ".join(map(str,items))+" |"
    return "\n".join([line(header),line(["---"]+[ "---:"]*(len(header)-1)),*map(line,rows)])


def rows(folder,name,**filters):
    with (folder/(name+".csv")).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k]==str(v) for k,v in filters.items())]


def one(folder,name,**filters):
    row,=rows(folder,name,**filters)
    return row


def to(x,d=1,sign=False,scale=1):
    val=float(x)*scale
    if abs(val) < .5*10**-d:
        val=0.
        sign=False
    return format(val,("+" if sign else "")+"."+str(d)+"f").replace("-","−")


def pair(row,stat="p50",digits=1):
    return " / ".join(to(row["both_"+k+"_"+stat],digits) for k in ("D","candidate"))


def paired(row,fields,d=1,signed=False):
    return " / ".join(to(row[k],d,signed) for k in fields.split())


def interval(row,stat="p50"):
    return f'{to(row["both_"+stat+"_ratio"],3)} [{to(row[stat+"_lo"],3)}, {to(row[stat+"_hi"],3)}]'


def quality(folder,baseline=None):
    out=[]
    for m in (("D",*METHODS) if not baseline else METHODS):
        if m==baseline:
            continue
        line=[m]
        for d in DS:
            q=one(folder,"quality",method=m,dataset=d)
            b=one(folder,"quality",method=baseline,dataset=d) if baseline else None
            k="AP" if d=="KSDD2" else "AUROC"
            vals=[to(float(q[name])-(float(b[name]) if b else 0),3 if name==k else 0,bool(b),100 if name==k else 1)
                  for name in ("micro","fp",k)]
            line.append(" / ".join(vals))
        out.append(line)
    return table(["策略","VisA 微小 / 误报 / AUROC","MVTec 微小 / 误报 / AUROC","KSDD2 微小 / 误报 / AP"],out)


def main_tables(folder):
    primary=[]
    valid={r["method"]:r for r in rows(folder,"decision")}
    for m in METHODS:
        if m not in valid:
            assert one(folder,"coverage",method=m,stage="main",fixed=0)["status"]=="exhausted"
            primary.append([m,"缺测","重试用尽",*(["—"]*5)])
            continue
        r=valid[m]
        primary.append([r["method"],pair(r),interval(r),to(r["both_p50_ms_saved"],1,True),
                        to(r["both_p50_reduction"],1,True,100)+"%",
                        paired(r,"forward_p50_ratio reverse_p50_ratio",3),pair(r,"p95"),to(r["both_p95_ratio"],3)])
    main=table(["候选","P50  全量 / 候选 (ms)","P50 倍数 [95% 区间]","节省 ms","降幅",
                "正轮 / 反轮","P95  全量 / 候选 (ms)","P95 倍数"],primary)
    stages=[]
    route=[]
    for r in rows(folder,"ledger",clock="wall",dataset="pool",branch="all"):
        stages.append([r["method"],paired(r,"lm_saved projection_saved"),to(r["language_saved"]),to(r["routing"]),
                       to(r["routing_fraction"],1,False,100)+"%",paired(r,"process_delta vision_delta",2,True),
                       to(r["other_delta"],2,True),to(r["decision_saved"],1,True)])
        other=float(r["search"])-float(r["patch_search"])
        small=sum(float(r[k]) for k in ("risk","features","dispatch","gather"))
        route.append([r["method"],to(r["bank_transfer"]),to(r["patch_search"]),to(other),to(r["selection"]),
                      to(small),to(r["routing"])])
    ledger=table(["策略","LM / 投影节省","合计节省","路由开销","用掉的收益","预处理 / 视觉差","残差","判分净节省"],stages)
    routing=table(["策略","库搬运","三层 patch 检索","其余检索","选点","其余路由","路由总计"],route)
    u=[]
    for m in METHODS[:3]:
        group=rows(folder,"common_u",method=m,clock="wall",action="all")
        a={r["field"]:r for r in group}
        base=a["routing"]
        def field(k):
            return to(a[k]["mean"],2) if float(a[k]["mean"]) else "—"
        u.append([m,base["images"],base["steps"],field("single"),field("dual_fr"),field("dual_fo"),
                  field("dual_gate"),field("continuation"),field("selection"),field("routing")])
    common=table(["策略","图数","步数","单轨","FR 前缀","FO 前缀","前缀门","续选","含准备的选点","路由合计"],u)
    return dict(decision=main,ledger=ledger,routing=routing,common_u=common,quality=quality(folder))


def details(folder):
    output=["# E006 Efficiency · 补充表",
      "[结论与主表](../REPORT.md) · [结果索引](README.md) · [原件与复算](../RUNBOOK.md)",
      "本页由 [report_tables.py](../report_tables.py) 从合格配对表生成。时长单位为 ms，速度与降幅相对各自配对的 Full。各比值按未舍入统计量计算。分数可用后才做报警判断。"]
    def add(title,caption,header,lines):
        output.extend(["## "+title,caption,table(header,lines)])
    missing={(r["method"],int(r["fixed"])) for r in rows(folder,"coverage",stage="main",status="exhausted")}
    if missing:
        output.append("以下主测表仅汇总验收合格的配对。缺测表示该完整配对耗尽获准重试次数，未借用其他进程的值。见[覆盖表](coverage.csv)和[剔除记录](excluded.csv)。")
    by_set=[]
    natural=[]
    for m in METHODS:
        if (m,0) in missing:
            by_set.append([m+" · 全部","缺测",*(["—"]*5)])
            natural.append([m,"缺测",*(["—"]*5)])
            continue
        for d in ("pool", *DS):
            r=one(folder,"natural",method=m,metric="decision",dataset=d,branch="all")
            by_set.append([m+" · "+d,r["images"],pair(r),interval(r),pair(r,"p95"),interval(r,"p95"),pair(r,"mean")])
        tt=one(folder,"natural",method=m,metric="ttft",dataset="pool",branch="all")
        e2e=one(folder,"natural",method=m,metric="e2e",dataset="pool",branch="all")
        ds=[one(folder,"throughput",method=m,arm=x,fixed=0,dataset="pool",branch="all",phase="both") for x in ("D",m)]
        per=lambda k:" / ".join(to(row[k],2) for row in ds)
        natural.append([m,pair(tt),pair(e2e),per("decision_rps"),per("generation_rps"),
                        per("generated_ids_per_s"),per("ids_mean")])
    add("1　自然判分和图像抽样区间",
        "[natural.csv](natural.csv) 的全量 / 候选统计。每图每臂两次，预热不计。pool 保留原抽样比例。每个比值的方括号为 2,000 次配对分层重抽的 95% 区间。",
        ["候选 · 图池","图数","P50","P50 倍数 [区间]","P95","P95 倍数 [区间]","均值"],by_set)
    add("2　自然回答与 B1 吞吐",
        "[throughput.csv](throughput.csv) 中判分和生成分别用请求数除以对应总时长，生成 ID/s 包含预处理和首步。每格为 Full / 候选。TTFT 和 E2E 为中位数。",
        ["策略","TTFT","E2E","判分请求/s","生成请求/s","ID/s","平均 ID 数"],natural)
    fixed=[]
    for m in METHODS:
        for n in (1,16,64):
            if (m,n) in missing:
                fixed.append([m,n,"缺测",*(["—"]*5)])
                continue
            end=one(folder,"fixed",method=m,metric="e2e",fixed=n)
            t=one(folder,"fixed",method=m,metric="tpot",fixed=n) if n>1 else None
            ds=[one(folder,"throughput",method=m,arm=x,fixed=n,dataset="fixed",phase="both") for x in ("D",m)]
            fixed.append([m,n,pair(end),pair(end,"p95"),pair(end,"mean"),to(end["both_p50_ratio"],3),
                          pair(t,"p50",2) if t else "—"," / ".join(to(u["generation_rps"],3) for u in ds)])
    add("3　固定长度",
        "[fixed.csv](fixed.csv) 每档一张图，每臂两轮合计 200 次。各时长及请求/s 为 Full / 候选。TPOT 从首 ID 到末 ID，含首次候选打分，单 ID 留空。固定生成忽略 EOS，不做图像重抽。",
        ["策略","ID","E2E P50","E2E P95","E2E 均值","P50 倍数","TPOT P50","生成请求/s"],fixed)
    branch=[]
    for m in METHODS:
        for b in BRANCH[m]:
            r=one(folder,"ledger",method=m,branch=b,dataset="pool",clock="wall")
            decision=one(folder,"natural",method=m,metric="decision",dataset="pool",branch=b) if (m,0) not in missing else None
            group=one(folder,"frequency",method=m,branch=b,dataset="pool",action="all")
            branch.append([m+" · "+b,group["timed_n"]+"%",group["test_n"],pair(decision) if decision else "缺测",
                           to(decision["both_p50_ratio"],3) if decision else "—",to(r["selection"]),to(r["routing"]),
                           to(r["route_contribution_ms"]),to(r["route_share"],1,False,100)+"%"])
    add("4　实际分支与路由贡献",
        "测速占比分母为 100，历史图数分母为 4,891。主测中位数按实际分支回连同图同轮 Full。分段列为独立墙钟均值。贡献为命中率乘条件路由均值，占比为贡献除以全池路由均值。各库明细见 [ledger.csv](ledger.csv)，分支和动作见 [frequency.csv](frequency.csv)。",
        ["方法 · 分支","测速占比","历史图数","主测 P50","倍数","选点","路由","贡献 ms","路由占比"],branch)
    both=[]
    for m in METHODS:
        for clock in ("wall","event"):
            match=rows(folder,"parts",dataset="pool",branch="all",method=m,clock=clock)
            entries={r["part"]:r for r in match}
            both.append([m+" · "+clock]+[paired(entries[k],"D_mean candidate_mean",2)
                for k in ("process","vision","routing","lm","projection","postprocess_logits","decision")])
    add("5　分段时间口径",
        "每格为 Full / 候选的 100 图均值。预处理后到 logits 覆盖视觉塔入口至首步完整序列投影。父段和子段不相加。CUDA events 记录流上标记的间隔，其中可能有等待 CPU 的时间。互斥段与聚合段分别见 [parts.csv](parts.csv) 的 additive 列。",
        ["策略 · 计时","预处理","视觉与合并","路由","LM prefill","投影","预处理后到 logits","判分"],both)
    endings=[]
    for m in METHODS:
        for clock in ("wall","event"):
            vals=rows(folder,"parts",dataset="pool",branch="all",method=m,clock=clock)
            by={t["part"]:t for t in vals}
            endings.append([m+" · "+clock]+[paired(by[k],"D_mean candidate_mean",3)
                for k in ("first_sync","score","decode","step1_to_end","unassigned","e2e")])
    add("6　首 ID 以后和未归类时间",
        "Full / 候选的分段均值。首 ID 到结束为父段，恰含打分及剩余生成。剩余生成包括文本解码。未归类包括相邻段的标记间隙和 KV 元数据读取。",
        ["策略 · 计时","首 ID 同步","打分","剩余生成","首 ID 到结束","未归类","E2E"],endings)
    output.extend(["## 7　对照质量差值",
                  "历史测试图，整数为候选减参照的图数，AUROC 和 AP 差值为百分点。微小检出越高越好，误报越低越好。完整精度与所有异常检出见 [quality_delta.csv](quality_delta.csv)。",
                  "### 相对 Full",quality(folder,"D"),"### 相对 P61-160510",quality(folder,"P61-160510")])
    changes=[]
    for m in METHODS:
        for baseline in (("D","P61-36231") if m==METHODS[0] else ("D",METHODS[0])):
            for d in DS:
                r=one(folder,"transitions",method=m,reference=baseline,dataset=d,branch="all")
                changes.append([m+" 相对 "+baseline,d,paired(r,"micro_gain micro_loss",0),
                                paired(r,"normal_gain normal_loss",0),paired(r,"anomaly_gain anomaly_loss",0)])
    add("8　同图改善和回退",
        "每格为改善 / 回退图数。正常组改善为消除误报，回退为新增误报。微小异常为所有异常的子集。使用各自按产品校准的门限。[transitions.csv](transitions.csv) 还提供按候选实际分支的结果。",
        ["候选与参照","数据集","微小异常","正常","所有异常"],changes)
    memory=[]
    for m in METHODS:
        if (m,0) in missing:
            memory.append([m+" · 两臂","缺测",*(["—"]*6)])
            continue
        for arm in ("D",m):
            r=one(folder,"memory",stage="main",method=m,arm=arm,fixed=0)
            memory.append([m+" · "+arm]+[to(r[k],1,False,1/2**20) for k in ("peak_max","reserved_max","temporary_max",
                "nvml_max","prefill_kv_bytes","final_kv_bytes_max","transfer_mean")])
    add("9　每次自然请求的实测资源",
        "单位 MiB。各行为该配对单臂 200 次正式请求的最大值，末列为正常库 H2D 的均值。temporary 从开始前 allocated 算增量。reserved 在配对 PID 内共享。NVML 只取请求两端，不保证捕捉瞬时峰值。[memory.csv](memory.csv) 另含固定长度、分段和含预热的极值。",
        ["配对 · 臂","allocated","reserved","temporary","NVML 两端","首步 KV","终态 KV","库 H2D 均值"],memory)
    flops=[]
    for m in ("D",*METHODS):
        parts={r["field"]:r for r in rows(folder,"flops",method=m,dataset="pool",branch="all")}
        flops.append([m]+[to(parts[k]["mean"],3,False,1.e-12) for k in ("vision","retrieval","lm","projection","total")]+
                     [to(parts["total"][k],3,False,1.e-12) for k in ("min","p50","p95","max")])
    add("10　首次前向算量",
        "estimate，单位 TFLOPs。乘加计 2，掩码注意力采用稠密 QK 和 AV 形状估算。前五列为均值，其余为逐图总算量分布。CPU 贪心、排序、归一化、搬运等没有计入这些数字。原始形状统计见 [shapes.csv](shapes.csv)。",
        ["方法","视觉","检索与路由矩阵","LM","投影","总计","最小","P50","P95","最大"],flops)
    split=[]
    for r in rows(folder,"bank_groups"):
        split.append([r["method"],r["n_ref"],r["images"],r["faster"]+" / "+r["pairs"],
            paired(r,"D_p50 candidate_p50"),to(r["mean_bank_bytes"],1,False,1/2**20),
            to(r["bank_transfer"]),to(r["patch_search"]),to(r["routing"]),to(r["language_saved"])])
    add("11　正常参考库大小与同图胜负",
        "事后描述已有的两种正常库大小。12 张库仅涉及 MVTec toothbrush 的两张图，其余 98 张对应 32 张库。主测胜次为同图同轮候选判分更短的次数。搬运、检索、路由与语言节省来自独立分段墙钟，均按图求均值。产品和图像同时变化，不能据此外推缩库效果或临界点。",
        ["策略","库张数","图数","胜次 / 配对","主测 P50","平均 H2D MiB","搬运","patch 检索","路由","语言节省"],split)
    return "\n\n".join(output)+"\n"


def check(folder,report):
    main=main_tables(folder)
    txt=report.read_text()
    assert all(v in txt for v in main.values())
    assert txt[txt.index("| "):].startswith(main["decision"])
    assert (folder/"DETAILS.md").read_text()==details(folder)
    print("verified Markdown tables",list(main))


if __name__=="__main__":
    folder=Path(__file__).resolve().parent/"results"
    if len(sys.argv)>1 and sys.argv[1]=="--check":
        check(folder,folder.parent/"REPORT.md")
    else:
        for k,t in main_tables(folder).items():
            print(k,t,sep="\n")
