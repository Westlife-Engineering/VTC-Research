"""Chapter 5. Editable PowerPoint layouts for the four routes and two hypotheses."""
import re
from pptx.enum.shapes import MSO_CONNECTOR
from report_core import (
    A, AL, AM, BL, BLUE, CW, EDGE, GR, INK, LIGHT, MUT, NAVY, PAGES, RD, R,
    RL, TEAL, TL, WH, X, OxmlElement, Pt, U, arr, band, card, footer, label,
    new, notes, pill, rect, rgb, shape, style, table, tables, text, typeset,
)


def chapter_page(n, subtitle):
    title = re.search(r'\*\*Action Title\*\*：\x60([^\x60]+)', PAGES[n])[1]
    s = new(n)
    title_size = {18: 21.4, 19: 19.7, 20: 20.0, 21: 18.9, 22: 21.0}[n]
    text(s, X, .35, CW, .45, title, title_size, INK, True, ls=1.0)
    text(s, X, .83, CW, .24, subtitle, 11, GR, ls=1.0)
    return s


def route_table():
    s = chapter_page(18, '单卡冻结探索检验算子独立性，多卡推演覆盖 7B–35B 模型、1M–4M 像素、16K–128K 上下文和长视频 DiT。')
    band(s, X, 1.12, CW, .42, '**两轮推演**　单卡冻结条件下比较算子 → 放大至多卡规模，核对 Qwen3 / Qwen3.5 / BAGEL 源码并做双精度等价复验。', LIGHT, GR, 10.4, EDGE)
    label(s, X, 1.58, CW, '表 6　四条路线的关键对照、静态成本与裁决', INK)
    tb = table(
        s, X, 1.88, CW, 4.22, tables(18)[0],
        [2.32, 2.62, 3.34, 2.27, 1.68],
        [.56, 1, 1, 1.12, 1.05], 9.45, centers=(4,), tints={3: BL},
    )
    # Semantic verdict coloring in column 5 (row 1: muted amber, row 2: red, row 3: blue, row 4: muted amber)
    verdict_colors = {1: (AM, GR), 2: (RD, GR), 3: (BLUE, NAVY), 4: (AM, GR)}
    for row_idx, (c_top, c_sub) in verdict_colors.items():
        paras = tb.cell(row_idx, 4).text_frame.paragraphs
        for p_idx, para in enumerate(paras):
            col = c_top if p_idx == 0 else c_sub
            for run in para.runs:
                run.font.color.rgb = rgb(col)
    band(s, X, 6.22, CW, .64, '**后续保留的机制**　路 3 在 ViT 中层早分叉，并给同格目标独立地址；路 1 支持多页缓存尾部追加；路 4 提出按额外算力能纠正多少错误分配槽位。', BL, NAVY, 11.0, '93C5FD')
    footer(s, '核查截至 2026-12-01。评分为研究判断（5 分制），表中时延、显存与 GPU·h 均为静态估算。四路均未运行本地实验。')
    notes(s, '路 1 和路 4 暂缓主训练，路 2 的原方案终止。路 3 仅进入先导候选。它有机会节约 ViT 后段计算，但 2M 像素的静态首词时延仍高于直接缩图，需要在实机上比较。')


def findings():
    s = chapter_page(19, '四条路线在两轮推演中遇到三个共同问题：空间算子能否替代固定基、信号能量能否预测答错，以及高分计算花在哪里。')
    items = [
        (BLUE, '固定基的适用边界', 'Fourier 与 Braco 在 **4–36 槽**保留全局轮廓；高分读字、长上下文与视频引入了不同对照。',
         '同形变 Lanczos、**0.141 MiB** 显式表、可学习空间打包和带符号空间滤波分别挑战四路方案，最后一项逐项差仅 **1.2×10⁻¹⁵**。',
         '用最强空间对照检验固定基的独立贡献，再决定是否保留频域约束。'),
        (AM, '信号能量与答题价值', '梯度、AC 能量与像素重构误差衡量信号保真度，下游任务关心的是一次精读能否改对答案。',
         '扫描网纹、条纹和移动砖墙往往能量更高，决定答案的却是**收据小数点**、一笔细字或遮挡关系。',
         '估计便宜分支会在哪里出错，以及给该区域增加算力能修正多少错误。'),
        (TEAL, '高分计算与独立地址', 'ViT 第 8 层早分叉后全图窄支仍有开销；2M 像素估算首词时延 **157.9 ms**（等槽缩图 **149.0 ms**）。',
         '同格两栏数字塞进一槽虽可留住笔画，模型仍可能把金额归错栏。**存储、定位、读取、使用**四环各有条件。',
         '尽早跳过冗余视觉计算，并让需要区分归属的目标获得独立位置。')]
    for i, (accent, title, intro, evidence, takeaway) in enumerate(items):
        x = X + i * 4.13
        shape(s, x, 1.22, 3.97, 4.76, WH, EDGE)
        rect(s, x+.18, 1.38, .40, .034, accent)
        text(s, x+.18, 1.51, 3.61, .42, title, 15.4, INK, True)
        text(s, x+.18, 2.02, 3.61, .78, intro, 11.7, GR, val='top', ls=1.18)
        text(s, x+.18, 2.92, 3.61, .26, '关键反证', 10.6, accent, True)
        text(s, x+.18, 3.24, 3.61, 1.20, evidence, 11.8, INK, val='top', ls=1.18)
        rect(s, x+.18, 4.58, 3.61, .012, EDGE)
        text(s, x+.18, 4.74, 3.61, .26, '研究启示', 10.6, accent, True)
        text(s, x+.18, 5.06, 3.61, .76, takeaway, 11.6, GR, val='top', ls=1.18)
    band(s, X, 6.16, 5.60, .72, '**原有出发点**　固定 DCT / Haar，再寻找空间方法难以替代的场景。', LIGHT, GR, 11)
    arr(s, 6.24, 6.40, .35, .22, BLUE)
    band(s, 6.70, 6.16, 6.08, .72, '**新的出发点**　根据粗图会漏掉什么，分配计算粒度、独立地址和全局槽。', BL, NAVY, 11, '93C5FD')
    footer(s, '依据四路推演、Braco Fig. 3、δ-Vision、CAR、Glance-ETD 与双精度等价复验。显存及 157.9 / 149.0 ms 均为静态估算，未实测。')
    notes(s, '前三个例子分别检验了插值替代、显式存表和打包方式。第四个例子是数值等价复验。右栏的时延来自静态账本，能否在相同耗时下带来更好的任务质量，仍须验证。')


def connector(s, x1, y1, x2, y2, color=MUT, arrow=False):
    line = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, U(x1), U(y1), U(x2), U(y2))
    line.line.color.rgb = rgb(color)
    line.line.width = Pt(1.15)
    if arrow:
        tip = OxmlElement('a:tailEnd')
        tip.set('type', 'triangle')
        line._element.spPr.get_or_add_ln().append(tip)
    return line


def node(s, x, y, w, h, msg, bg, edge, fg, size):
    obj = shape(s, x, y, w, h, bg, edge)
    typeset(obj.text_frame, msg, size, fg, align='center', pad=(.07, .02, .07, .02), ls=1.04)
    return obj


def slot_icon(s, x, y, color, mode='coarse'):
    # Three distinct visual glyphs:
    # 'coarse' -> single plain block; 'enrich' -> single frame packed with fine inner grid;
    # 'split'  -> four separated subaddress blocks.
    if mode == 'split':
        for row in range(2):
            for col in range(2):
                rect(s, x+.15*col, y+.15*row, .125, .125, color)
    elif mode == 'enrich':
        shape(s, x, y, .275, .275, color, rad=.025)
        for row in range(2):
            for col in range(2):
                rect(s, x+.045+.098*col, y+.045+.098*row, .082, .082, 'CCFBF1')
    else:
        shape(s, x, y, .275, .275, color, rad=.025)


def mechanism():
    s = chapter_page(20, '将早分叉与独立子地址、多页尾部 KV 追加和错漏路由用于高分单图及多页文档，目标是在相同首词时延（TTFT）下提高质量。')
    shape(s, X, 1.18, 6.88, 5.68, WH, EDGE)
    text(s, .75, 1.28, 6.48, .30, '弹性粒度视觉引擎　|　按错因分别分配内容与地址', 13.4, NAVY, True)
    node(s, .75, 1.71, 1.83, .68, '**高分单图 / 多页文档**\n2M 像素 / 50 页示例', WH, EDGE, INK, 10.7)
    connector(s, 2.59, 2.05, 2.91, 2.05, BLUE, True)
    node(s, 2.93, 1.71, 4.30, .68, '**低清粗图 + 浅层错漏预测器**\n预测只看粗图容易答错的局部，按需读高清', BL, BLUE, NAVY, 11.3)
    branches = [
        (.75, 1.92, '约 80% 简单区', '直接放行', '空白或高能条纹\n保留原粗图父槽', LIGHT, EDGE, GR, 'coarse'),
        (2.82, 2.10, '动作 ① 原位补内容', '位置已知，细节模糊', '例：税额小数点\n高清细节写回父槽\n额外子地址 KV 为零', TL, TEAL, TEAL, 'enrich'),
        (5.07, 2.16, '动作 ② 1→4 拆地址', '同格多目标，归属混淆', '例：相邻两栏数字\n分配 4 个独立的\nM-RoPE 子地址', BL, BLUE, BLUE, 'split'),
    ]
    centers = [x+w/2 for x,w,*_ in branches]
    connector(s, 5.08, 2.39, 5.08, 2.58)
    connector(s, centers[0], 2.58, centers[-1], 2.58)
    for idx, (x,w,tag,title,body,bg,edge,accent,mode) in enumerate(branches):
        cx = centers[idx]
        connector(s, cx, 2.58, cx, 2.77, accent, True)
        shape(s, x, 2.78, w, 1.82, bg, edge)
        pill(s, x+.09, 2.90, w-.18, .29, tag, GR if idx==0 else accent, WH, 9.7)
        slot_icon(s, cx-.137, 3.30, (MUT,TEAL,BLUE)[idx], mode=mode)
        text(s, x+.04, 3.67, w-.08, .23, title, 10.8, INK, True, 'center')
        text(s, x+.05, 3.99, w-.10, .52, body, 9.5, GR, align='center', ls=1.02)
        connector(s, cx, 4.60, cx, 4.73)
    connector(s, centers[0], 4.73, centers[-1], 4.73)
    # Center the merge arrow precisely above the bottom LLM node (x = 0.75 + 6.48/2 = 3.99)
    merge_x = .75 + 6.48 / 2
    connector(s, merge_x, 4.73, merge_x, 4.89, BLUE, True)
    node(s, .75, 4.91, 6.48, .82, '**LLM 输入：粗父槽、原位增强父槽与独立子地址**\n多页先以低清首轮建缓存，随后仅将点名块作为后缀追加 KV，复用旧缓存。', BL, '93C5FD', NAVY, 11.1)
    band(s, .75, 5.91, 6.48, .77, '**与常规加槽的区别**　按能量加 token 会同时购买内容和地址。这里由错因决定何时补清晰度、何时增设独立位置。', AL, AM, 10.6)
    card(s, 7.62, 1.18, 5.16, 2.92, '三个设计选择',
         '**空间表示**　保留原生网格，摆脱固定 DCT 与七带截断，保留横字、竖字及斜字的位置。\n\n'
         '**路由监督**　用“粗图答错、补高清能改对”的样本训练浅层预测器。\n\n'
         '**时间目标**　跳过全页高分 ViT 冷启动与常驻窄支，在实测 TTFT 上与直接缩图竞争。', BLUE, 11.5, 14)
    card(s, 7.62, 4.28, 5.16, 2.58, '两项低成本检验',
         '**动作反转**　固定文档、候选块和耗时，对比细字模糊题与双栏归属题。若两项动作没有交叉优势，合并处理。\n\n'
         '**等时对照**　锁定物理槽数和实测 TTFT，对比直接缩图、能量 / 梯度路由、缩略图索引 + 原图裁块。', TEAL, 11.5, 14)
    footer(s, '思路 A 为待验证假设，实验尚未运行。80% / 20% 为示意分流比例。核心预测：相同额外时间下，最优精读动作随错误类型改变。')
    notes(s, '以一份双栏账单为例。税额位置已知时，可以把小数点的高清细节补回父槽。如果模型把左栏数字读给右栏，就需要拆出多个独立地址。多页追加在后缀中写入新证据，首轮低清缓存可以复用。')


def routing_formula_desc(s, x, y, w, h):
    box = s.shapes.add_textbox(U(x), U(y), U(w), U(h))
    tf = box.text_frame
    tf.clear(); tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = U(0)
    p = tf.paragraphs[0]
    p.line_spacing = 1.12
    parts = [
        ('ΔL = L', True, NAVY, False),
        ('cheap', True, NAVY, True),
        (' − L', True, NAVY, False),
        ('global', True, NAVY, True),
        ('。推理时用粗图或低清视频预演估计收益，把约 25% 的全局槽分给预计最能纠错的区域。', False, GR, False),
    ]
    for txt, bold, col, is_sub in parts:
        run = p.add_run()
        run.text = txt
        style(run, 11.2, col, bold)
        if is_sub:
            run._r.get_or_add_rPr().set('baseline', '-25000')
    return box


def routing():
    s = chapter_page(21, '在理解与长视频生成中，以便宜分支和全局主干的损失差估计每个全局槽的价值。')
    panels = [
        (X, AM, AL, '传统路由　|　输入能量或运动幅度',
         ['计算梯度、AC 能量\n或光流幅度', '选出能量最高的\n25% 区块', '平移砖墙、条纹\n优先占用全局槽'],
         '平移砖墙和条纹背景可能既高能又易预测。招牌小字或遮挡交互能量较低，却可能需要上下文。', False),
        (6.96, BLUE, BL, '边际纠错路由　|　两条分支的损失差',
         ['训练期固定预算\n成对交换区块', '估计全局主干能\n减少多少错误', '优先选择纠错\n收益高的区块'],
         None, True),
    ]
    for x, accent, tint, title, steps, desc, use_formula in panels:
        shape(s, x, 1.18, 5.82, 2.54, WH, EDGE)
        rect(s, x+.18, 1.34, .40, .034, accent)
        text(s, x+.18, 1.47, 5.46, .35, title, 14.0, INK, True)
        for j, step in enumerate(steps):
            xx = x + .16 + j * 1.92
            node(s, xx, 1.99, 1.64, .70, step, tint, None, accent, 10.9)
            if j < 2:
                arr(s, xx+1.68, 2.26, .20, .13, accent)
        if use_formula:
            routing_formula_desc(s, x+.18, 2.88, 5.46, .68)
        else:
            text(s, x+.18, 2.88, 5.46, .68, desc, 11.2, GR, val='top', ls=1.12)
    # Center the big transition arrow strictly between left panel right edge (6.37) and right panel left edge (6.96)
    arr(s, 6.485, 2.24, .36, .25, NAVY)
    card(s, X, 3.92, 5.98, 2.92, '可检验的预测：换便宜分支，分配应随之改变',
         '**同一输入**　局部头学会处理平移纹理后，即使输入能量不变，也应让出全局槽。\n\n'
         '**理解端**　直接用两条分支的损失差监督思路 A 的浅层错漏路由。\n\n'
         '**视频端**　在原生 latent 中由局部头兜底约 75% 区域，约 25% 进入全局 DiT；保留 3D RoPE，可叠加 TeaCache。', BLUE, 11.4, 13.2)
    card(s, 6.80, 3.92, 5.98, 2.92, '先测路由信号，再决定是否训练大主干',
         '**文档先验**　固定预算成对交换候选块，对比能量排序、便宜读者自身错率与预测纠错收益；更换读者后，检查排序是否随真实收益迁移。\n\n'
         '**视频探针**　单卡训练 30–50M 参数局部时空精修头，绘制真实失败热力图。若失败区与能量 / 运动前 25% 高度重合即止损，明显错位才继续扩展。', TEAL, 11.4, 13.2)
    footer(s, '思路 B 尚未运行。25% 为示例预算。多卡评测须采用生成式低清预演，将预演、路由与局部补全计入端到端时延。')
    notes(s, '全局模型也可能犯错，所以便宜模型自身的错误率并不足以代表全局计算的价值。可以用同一文档、同一预算做成对块交换来估计收益。视频热力图仅是拟做的实验，这里展示的是路由机制示意。')


def entry_probes():
    s = chapter_page(22, '优先在真实文档与高分定位切片验证两个核心假设，再结合实验室算力、研究场景和投稿节点选择主攻方向。')
    band(s, X, 1.16, CW, .76, '**当前证据**　已完成文献及 Qwen3-VL / Qwen3.5 / BAGEL 官方源码核查、静态计算账本与对照协议。四条路线和思路 A / B 均未运行本地实验，尚无精度或墙钟时延实测。', AL, AM, 11.3, 'FCD34D')
    probes = [
        (X, BLUE, BL, '推荐起步', '切口 1　理解端最小判别探针',
         [('任务切片', '真实高分文档与高分定位，保留扫描网纹、条纹等高能干扰。'),
          ('动作与路由', '细字题与双栏归属题配对，统计补内容与拆地址的错→对、对→错；比较错漏与能量 / 梯度路由的证据框召回，并与等实测 TTFT 直接缩图对比。'),
          ('扩大条件', '动作出现交叉优势，且路由优于能量法与等时缩图后，再扩大规模。')]),
        (6.82, TEAL, TL, '频域主线', '切口 2　高分早压先导对照',
         [('任务切片', 'Qwen3-VL-8B，1M–4M 像素 DocVQA 与原生高分定位，记录质量和 TTFT。'),
          ('核心对照', '第 8 层宽窄双频早压 + 1→4 子地址，对比同训随机基、空间打包与等时缩图；可从 4 臂起步（11 臂估约 116 GPU·h，4×80 GB 约 32–48 h）。'),
          ('视频选项', '若同时探索长视频，可先单卡跑 30–50M 局部精修头失败热力图。')])]
    for x, accent, tint, tag, title, rows in probes:
        shape(s, x, 2.08, 5.96, 3.84, WH, EDGE)
        rect(s, x+.18, 2.24, .40, .034, accent)
        pill(s, x+4.66, 2.31, 1.10, .32, tag, tint, accent, 10)
        text(s, x+.18, 2.33, 4.38, .40, title, 14.6, INK, True)
        for (key, body), y, h in zip(rows, [3.01, 3.86, 5.18], [.58, 1.04, .56]):
            text(s, x+.18, y+.015, .88, .28, key, 10.7, accent, True, val='top')
            text(s, x+1.07, y, 4.67, h, body, 11.3, GR, val='top', ls=1.14)
            if y < 5:
                rect(s, x+.18, y+h+.11, 5.60, .010, EDGE)
    shape(s, X, 6.08, CW, .82, BL, '93C5FD', rad=.06)
    text(s, X+.18, 6.20, 1.18, .28, '请导师定夺', 11.2, NAVY, True, val='top')
    text(
        s, X+1.36, 6.19, CW-1.54, .60,
        '① 主攻错漏驱动的思路 A / B，还是保留频域先验推进路 3？　② 结合可用 GPU 与 ICCV / CVPR / NeurIPS 节点，起步规模多大？\n'
        '③ 优先集中打穿高分文档与多页理解，还是并行验证长视频失败热力图？',
        11.0, NAVY, val='top', ls=1.24,
    )
    footer(s, '算力与时延为静态估算，依赖吞吐假设。实机启动后先测短切片吞吐与峰值显存，再确定主实验预算。')
    notes(s, '建议先通过文档的动作反转与等时对照，判断后续投入是否值得。如果更希望检验频域先验，可以从缩减版四臂对照起步。两条路线的选择、启动资源和优先场景留给本次讨论。')


def exploration_pages():
    route_table()
    findings()
    mechanism()
    routing()
    entry_probes()
