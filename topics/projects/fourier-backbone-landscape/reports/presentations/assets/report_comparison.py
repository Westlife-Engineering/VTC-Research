from report_core import *

def comparison_pages():
    # P15 · Fourier vs Braco 设计轴 + 原生胶囊训练矩阵（复刻截图 1）
    s=new(15,'两种频域接口在输出语义与训练配方上分叉','Fourier 输出统一粗网格，Braco 在极端预算下拼接频率/粗网格主干与空间槽；两者均需按预算单独训练。')
    label(s,X,1.08,CW,'表 4　Fourier Compressor 与 Braco 核心设计轴对比',INK)
    rows15=tables(15)[0]
    rows15[0][0]='对比维度'
    table(s,X,1.40,CW,2.95,rows15,[1.95,4.90,5.38],[.73,.85,1.0,1.0,1.1,.96,.91],9.65,tints={2:BL})
    label(s,X,4.51,5.87,'各阶段训练状态与 Epoch 对比',INK)
    for i,(cap,bg,fg) in enumerate([('全参训练',GL,GN),('冻结',LIGHT,GR),('LoRA','DBEAFE',BLUE),('无参数',AL,AM)]):
        xx=7.96+i*1.22;shape(s,xx,4.59,.11,.11,fg,kind=MSO_SHAPE.OVAL);text(s,xx+.18,4.48,1.0,.30,cap,10,GR)
    xs=[2.62,4.64,6.66,8.68,10.70];ww=2.02
    matrix=[
        ['Vision Encoder','冻结','冻结','冻结','冻结','全参'],
        ['Compressor','全参','全参','无参数','无参数','无参数'],
        ['Projector / Merger','全参','全参','全参','全参','全参'],
        ['LLM','冻结','全参','冻结','LoRA','全参'],
        ['Epoch','1','1','1','2','2']]
    colors={'冻结':(LIGHT,GR),'全参':(GL,GN),'无参数':(AL,AM),'LoRA':('DBEAFE','1D4ED8')}
    text(s,X,4.88,1.95,.27,'模块',10.3,MUT,True)
    for xx,head in zip(xs,['Braco S1','Braco S2','Fourier LLaVA S1','Fourier LLaVA S2','Fourier Qwen']):
        text(s,xx,4.88,ww,.27,head,10.7,INK,True,'center')
    rect(s,X,5.21,CW,.014,EDGE)
    for i,row in enumerate(matrix):
        yy=5.28+i*.342;text(s,X,yy,2.03,.265,row[0],10.65,INK,True)
        for xx,entry in zip(xs,row[1:]):
            if i==4:text(s,xx,yy,ww,.265,entry,11.3,INK,True,'center')
            else:pill(s,xx+.40,yy+.011,ww-.80,.245,entry,*colors[entry],9.8)
    footer(s,'S1：特征对齐（558k）；S2：指令微调（665k）。Fourier-Qwen 不区分这两个阶段（600k 续训）。Braco 列以主实验训练协议为准。')

    # P16 · 64 格任务保留率热图 + 3 条客观边界
    s=new(16,'逐任务保留率显示，读字与空间细节最先失分','64 个逐任务×逐预算单元格（保留率 = 100 × 压缩分 / 同表 576-token Dense 分），暴露两篇共同的失血点与评测空白。')
    photo(s,TOPIC/'reports/figures/task-retention.png',X,1.22,7.62,5.60)
    card(s,8.35,1.22,4.43,1.80,'跨表比较受协议限制','Fourier Table 3 是微调模型对照转引基线，取 8 项原始分宏平均；Braco Table 1 按统一 1-epoch 全参协议重训，取相对 Vanilla 的归一化均分。',AM,11.4,12.8)
    card(s,8.35,3.14,4.43,2.02,'SQA 托高均分，TextVQA 单调下跌','Fourier 36 槽与 Braco 4 槽的 SQA 仍达 **103.3% / 100.3%**，TextVQA 跌至 **87.6% / 86.6%**（且 Braco 脚本含 OCR 提示）；GQA（86.5%）与 MM-Vet（85.4%）同步承压。',RD,11.3,12.7)
    card(s,8.35,5.28,4.43,1.54,'两篇单图主表的共同空白','读字仅覆盖 TextVQA 一项；两篇均未评测 DocVQA、OCRBench、ChartQA、InfoVQA、RefCOCO 精确定位与 TallyQA / CountBench 计数。',TEAL,11.4,12.8)
    footer(s,'数据来源：Fourier Compressor（arXiv v3 p.10 Table 3）与 Braco（arXiv v2 p.7 Table 1）；两篇协议与稠密基线各异，颜色表示相对同表 Dense 的保留率。')

    # P17 · 真正的硬对手（去 AI 竖条 + 干净脚注）
    s=new(17,'极低预算下，TokenPacker 与 QueCC 才是真正硬对手','结合两篇单图主表与 1,674 个基线比较格，按预算区间、训练暴露与首次裁减位置区分真正同档对手。')
    card(s,X,1.22,4.00,2.44,'4–25 槽 · 同训紧凑接口','离散剪枝确实落后（Braco 对 PruMerge、DivPrune 各 **32:0**）。\n但 **TokenPacker** 在 25/16/9 槽 TextVQA 均赢 Braco（+1.0 / +1.5 / +0.1），全链快 2.7–3.9 ms；**QueCC** 24 格打平 **12:12**（4 槽 91.4 对 91.2，prefill 慢 56%）。',TEAL,11.3,12.8)
    card(s,4.67,1.22,4.00,2.44,'64–144 槽 · 免训空间压缩','免训的 **VisionZip / DivPrune** 速度快且细节保留强。\nFourier Table 3 中名义 144 槽（均值配额）的 **PruMerge+** 在 7B / 13B TextVQA 均反超 Fourier：**57.1 vs 54.7 / 58.6 vs 57.4**。',BLUE,11.3,12.8)
    card(s,8.79,1.22,3.99,2.44,'协议提醒 · 首次裁减位置','FastV 在 7 篇谱近邻主表中高频出现，但它前 2 层仍处理完整 **576 槽**，与 pre-projector 入口直接压到 K 槽不是同一本算力账，比较时须单列前段开销。',AM,11.3,12.8)
    label(s,X,3.82,CW,'表 5　两篇单图主表内共同任务格的胜／平／负（不含均分）',INK)
    table(s,X,4.16,CW,2.70,tables(17)[0],[2.77,2.04,1.05,.50,.92,4.94],[.76,1,1,1,1,1,1],9.75,centers=(2,3,4),tints={5:TL,6:TL})
    footer(s,'统计自 Fourier Table 3 与 Braco Table 1 共同任务原始指标；0.1 分差仅表示纸面顺序，未作统计显著性检验。')
