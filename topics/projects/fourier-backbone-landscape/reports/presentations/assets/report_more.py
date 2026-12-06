from report_core import *

def braco_pages():
    # P9 · Braco（1/6）问题定义（修复英文引语首行缩进 + 消除左框嵌套杂乱感）
    s=new(9,'4–25 槽的瓶颈同时来自信息选择与表征方式','Braco（Beyond Selection），Rui Zhong et al.，ZJU，NeurIPS 2026。当预算压至 K ≪ L 时，选择与重采样各遇瓶颈。')
    shape(s,X,1.20,6.22,5.64,WH,EDGE,rad=.06)
    label(s,X+.18,1.32,5.88,'Fig. 1(a)　为什么极端压缩困难？',BLUE)
    imagefit(s,A/'braco_fig1a.png',X+.14,1.82,2.84,4.78)
    rect(s,3.62,1.86,.012,4.70,EDGE)
    text(s,3.78,2.04,2.82,.30,'Token Selection（剪枝 / 合并）',12.0,RD,True)
    text(s,3.78,2.38,2.82,1.65,'极端压缩下易误删稀有关键区域；原始注意力等重要性代理指标也不够稳定。',11.6,GR,val='top',ls=1.18)
    rect(s,3.78,4.12,2.76,.012,EDGE)
    text(s,3.78,4.34,2.82,.30,'Token Resampling（重采样）',12.0,AM,True)
    text(s,3.78,4.68,2.82,1.75,'引入可学习 Query 与交叉注意力，显著增加压缩模块算力与参数开销，且跨模态对齐难度高。',11.6,GR,val='top',ls=1.18)

    band(s,6.96,1.20,5.82,.82,'"Under extreme budgets, it is not just what to keep — how to represent it."',BL,NAVY,13.5,border='BFDBFE')
    card(s,6.96,2.18,5.82,2.42,'从 Token Selection 转向 Token Parameterization','**选子空间**　用正交基集中任务相关信息并结构化截断。\n**组织坐标**　在同一保留子空间内换用下游更易学的坐标。\n**补局部细节**　并联轻量稀疏空间池化支路，恢复局域证据。',TEAL,12.1,13.4)
    shape(s,6.96,4.76,5.82,2.08,WH,EDGE,rad=.06)
    imagefit(s,A/'braco_fig1_frontier.png',7.12,4.86,2.16,1.88)
    text(s,9.48,5.08,3.06,1.46,'**23×–144× 极端压缩前沿**\n同时兼顾 Compressible 与 Learnable，在低预算下推高准确率–效率边界。',12.4,GR,ls=1.18)
    footer(s,'Braco.pdf，p.2 Fig. 1(a)(b)。左图展示极低预算下的两条空间路线局限，右下图为原论文的 Accuracy–Efficiency 前沿曲线。')

    # P10 · Braco（2/6）整体四步双分支流程（去掉冗余侧栏，让高清架构图铺满主容器）
    s=new(10,'Braco 并联全局 DCT 主干与原空间池化支路','以 16-token 配置 c3s7（36× 压缩）为例：9 个全局频率槽与 7 个图像自适应空间槽沿轴拼接后送入投影层。')
    shape(s,X,1.14,CW,3.96,WH,EDGE,rad=.06)
    imagefit(s,ART/'braco/01-architecture-overview.png',X+.18,1.20,CW-.36,3.84)
    label(s,X,5.20,7.71,'四档固定物理槽位与论文坐标配置',INK)
    table(s,X,5.52,7.64,1.38,tables(10)[0],[1.08,1.10,1.50,.83,1.8,1.30],[1]*5,9.5,centers=(0,1,2,3,4,5),tints={4:TL})
    card(s,8.38,5.22,4.40,1.68,'16 槽成本与坐标切换条件','新增 **1,093,642 参**，模块耗时 **1.073 ms**（1.389 GFLOPs，8.73 MB）；Query-independent 可跨问复用。坐标切换看主干槽数 Kᵦ：Kᵦ < 16 用系数，Kᵦ ≥ 16 切 iDCT。',TEAL,11.3,13.0)
    footer(s,'Braco.pdf，§§3–4、Fig. 2、Table 2。c3s7 的稀疏权重 P 为 7 × 576，加权池化直接读取原始特征 X。')
    notes(s,'设视觉输入 X 为 576×1024。主干先做正交 2D-DCT 并取左上 C×C，注入输入无关的极坐标 Fourier 特征，再在保留子空间内组织坐标，输出 9×1024。空间支路逐位置打分，按槽做退火 sparsemax，再对 PX 做 LayerNorm 和缩放，输出 7×1024。两路拼接后送入 MLP Projector，再进入 Vicuna-7B。')

    # P11 · Braco（3/6）理论机制（修 ||r|| 间距 + 统一 E/R 字体）
    s=new(11,'选子空间决定保留什么，换坐标影响学习难度','线性编码将正交基与子空间选择、保留子空间内的坐标组织正交分开；低 coherence 上界解释了空间补槽的必要性。')
    shape(s,X,1.18,CW,.74,BL,border='BFDBFE',rad=.06);formula(s,'braco_linear',r'Z=A\,P_S\,U_B\,X',.85,1.32,3.1,.45,fontsize=17)
    pill(s,4.54,1.38,3.16,.34,'Pₛ Uᵦ  ·  Compressibility','DBEAFE',BLUE,10.8)
    pill(s,8.02,1.38,3.07,.34,'A  ·  Learnability','CCFBF1',TEAL,10.8)
    panels=[
    ('Compressibility','选择正交基与子空间','衡量保留子空间对信号能量与线性任务方向的覆盖程度。','braco_compressibility',r'\mathcal{C}(B;S)=\lambda\mathcal{E}(B;S)+(1-\lambda)\mathcal{R}(B;S)',
     '**Eqs. 3、5、6**　E 为二阶矩能量保留率，R 为任务方向可读性。\n6 档预算上预测 held-out MLP 实测排名，Spearman 相关达 **0.93**（仅看能量为 0.67）。\n固定 DCT 左上角截断逼近数据最优 KLT，省去逐图排序。',BLUE),
    ('Learnability','在同一子空间内换坐标','正交矩阵 A ∈ ℝᴷˣᴷ 不改变信息量，但影响下游对齐与优化速度。','braco_learnability',r'\mathcal{L}_{\mathrm{learn}}(U_C)-\mathcal{L}_{\mathrm{learn}}(I)=\frac{\Delta_{\mathrm{st}}}{K_b^2}-\beta\rho_C',
     '**Eqs. 7–10**　权衡跨 Token 统计条件代价与偏离粗网格 U꜀ 的几何先验代价。\nKᵦ 极小时 1/Kᵦ² 放大统计项，系数坐标 I 更易学；Kᵦ 增大后粗网格 U꜀ 收敛更快（**Kᵦ = 64 达标步数快 60%**）。',TEAL),
    ('Residual 上界','局部稀疏证据在频域弥散','r 仅在 s 处非零；二维 DCT 的 coherence μ ≤ 2，任意 m 个系数捕获的能量受限。','braco_residual',r'\max_{|\Omega|=m}\left\|\,(Ur)_{\Omega}\,\right\|_2^2\leq\frac{m\mu^2 s}{L}\left\|\,r\,\right\|_2^2',
     '**Eq. 11**　当 mμ²s ≪ L 时，少数频率系数难以集中小字与小目标的局部证据。\n即使改按幅值挑高频系数，也受同一上界约束；Braco 因此并联空间池化支路补细节。',AM)]
    for i,(tag,h,b,fn,eq,detail,ac) in enumerate(panels):
        x=X+i*4.13;shape(s,x,2.10,3.97,4.76,WH,EDGE,rad=.06)
        rect(s,x+.18,2.24,.40,.035,ac)
        text(s,x+.18,2.34,3.60,.30,tag,14.2,ac,True)
        text(s,x+.18,2.72,3.60,.32,h,13.0,INK,True)
        text(s,x+.18,3.12,3.60,.74,b,11.6,GR,val='top',ls=1.15)
        rect(s,x+.14,3.96,3.69,.70,TL if i==1 else BL)
        formula(s,fn,eq,x+.20,4.06,3.57,.50,fontsize=15)
        text(s,x+.18,4.86,3.60,1.86,detail,11.3,GR,val='top',ls=1.16)
    footer(s,'Braco.pdf，pp.4–6 §§3.1–3.4，Eqs. (2)–(11) 与附录 A–I。几何代价以粗网格 U꜀ 为先验参照，坐标切换是有效启发式，非全正交群最优定理。')

    # P12 · Braco（4/6）训练与主结果
    s=new(12,'Braco 在 4–25 槽保留 91.2%–95.2% 的归一化均分','LLaVA-1.5-7B 统一两阶段重训，各阶段均为 1 epoch。Acc. 为 8 项任务相对 Vanilla 的归一化均分。')
    card(s,X,1.22,4.01,1.76,'Stage 1　特征对齐','558k，1 epoch。冻结 ViT 与 LLM，仅训练 Braco + MLP Projector。LR 1e-3，ZeRO-2，Sparsemax 温度 2.0 → 1.2；8×A100 耗时 **0.4 h**。',BLUE,11.4)
    shape(s,2.39,3.03,.26,.20,MUT,kind=MSO_SHAPE.DOWN_ARROW)
    card(s,X,3.28,4.01,1.78,'Stage 2　指令微调','665k，1 epoch。冻结 ViT，全参更新 LLM 与接口，无 LoRA。LR 2e-5，ZeRO-3，温度 1.2 → 0.8；8×A100 耗时 **6.5 h**。',TEAL,11.4)
    band(s,X,5.24,4.01,1.56,'**每档独立重训**\n16 槽单档耗时 **55.2 A100 GPU·h**，约为 Vanilla（108 GPU·h）的一半，但切换预算需重新训练。',AL,AM,11.7,border='FDE68A')
    label(s,4.75,1.22,8.0,'表 3　统一 1-epoch 重训主表节选 · Acc. / Lat.（ms）',INK)
    rows=tables(12)[0]
    for j in range(1,6):rows[0][j]=['Braco','QueCC','TokenPacker','Fourier-VLM*','DivPrune'][j-1]+'\nAcc. / Lat.'
    for i in range(1,len(rows)):
        for j in range(1,6):
            rows[i][j]=rows[i][j].replace(' / ',' /\n')
    table(s,4.75,1.66,8.03,3.46,rows,[1.15,1.15,1.12,1.29,1.28,1.18],[.90,1.11,1,1,1,1],10.0,centers=tuple(range(6)),tints={3:TL})
    band(s,4.75,5.32,8.03,1.48,'**AnyRes 高分辨率输入放大端到端省时**\n单图 576 槽在 4–25 槽下整链延迟锁在 40–41 ms（受 ViT 与固定开销主导）；在多视图 **2880 → 80 槽（36×）**下，延迟由 **261.08 → 44.36 ms**（近 6× 提速），Acc. **98.1%**。',TL,'115E59',11.7,border='99F6E4')
    footer(s,'Braco.pdf，pp.7–8 Tables 1–2、p.21 Table 8、p.22 Table 9。* Fourier-VLM 为 Braco 作者按统一 1-epoch 协议重训结果，非 Fourier 正式版 2-epoch LoRA。')

    # P13 · Braco（5/6）消融（使用去除顶栏与内部维基注释的干净 6 图网格 + 重平衡右侧 4 卡高度）
    s=new(13,'双支互补收益与坐标切换均得到受控消融验证','同预算对照分别检验全局/空间支路互补、坐标组织反转、Polar PE 与压缩器自身开销。')
    photo(s,A/'braco_ablations_clean.png',X,1.22,6.65,5.62)
    for yy,hh,title,body,ac in [
        (1.22,1.06,'9 槽：双支优于任一单支','混合 c2s5 **93.2** ＞ 纯空间 c0s9 92.0 ＞ 纯 DCT c3s0 89.8（Fig. 5a）。',TEAL),
        (2.40,1.72,'坐标偏好在主干 9 → 16 槽反转','16 槽（Kᵦ=9）：系数 **94.0** 胜 iDCT 90.9（+3.1）；25 槽（Kᵦ=16）：iDCT **95.2** 反超系数 93.2（+2.0）。S1 中 Kᵦ=4 仅系数达标；Kᵦ=16/64 时 iDCT 收敛快 **18% / 60%**。',BLUE),
        (4.24,1.24,'16 槽：DCT 与 Polar PE 的贡献','换 Spatial / Haar 后降至 91.0 / 91.7（−2.3 至 −3.0 分）；移除或更换 Polar PE 降 0.8–0.9 分（Fig. 5b–c）。',TEAL),
        (5.60,1.24,'Pre-Proj 边界：压缩模块成本','Braco 仅 **1.073 ms / 1.389 GFLOPs**，QueCC 为 17.864 ms / 109.504 GFLOPs；模块快 **16.6×**，FLOPs 少 **78.8×**。',AM)]:
        card(s,7.36,yy,5.42,hh,title,body,ac,11.0,12.7)
    footer(s,'Braco.pdf，p.6 Fig. 3、pp.8–9 Table 2 与 Fig. 5、p.17 App. H、p.20 Table 6。Table 12 的 3-seed 结果中，16/9/4 槽标准差仅 ±0.10–0.15。')

    # P14 · Braco（6/6）源码与协议核查（收紧卡片防半空、去内部文件名与“蓝图核查”）
    s=new(14,'Braco 的源码实现与评测脚本限定了四项结论','对照开源仓库（commit 05ef563f）与评测脚本，核出纸面叙述与工程实现之间的四处差异。')
    cards14=[
        (X,1.28,'01  空间支路直接池化原特征 X',
         '附录 Eq. 34 用正交残差 R(X)=X−P(X) 论证局部补全，但正文 Eq. 13 与源码 _spatial_residuals（L301–315）实际**直接对原视觉特征 X 做 sparsemax 加权求和**。\n技术来源是 **TokenLearner + sparsemax**，并未计算显式高频残差，也未引用 VisionZip / VisionTrim。',RD),
        (6.76,1.28,'02  25 槽 iDCT 需手动显式开启',
         '论文 25 槽（c4s9）主结果依赖切换 iDCT，但脚本 scripts/common.sh 四档默认全为 LOW_IDCT=False，复现需显式加 --idct true。\nEq. 37 写有拼接后 Norm，源码默认 post_concat_norm=False（仅开空间支路独立 LN）；小网格 iDCT 同样未做 √(Kᵦ/L) 面积校准。',AM),
        (X,4.16,'03  TextVQA 脚本含外部 OCR 文本旁路',
         '评测脚本 scripts/eval_one.sh 读取的 llava_textvqa_val_v051_ocr.jsonl 在提示中附带外部 Rosetta OCR 文本。\nMME 未拆出 OCR/计数/定位子项，DocVQA 仅用于无标签校准未报问答分；**无提示小字能否穿过 4–16 槽瓶颈尚待验证**。',AM),
        (6.76,4.16,'04  未做原生 Qwen-VL 且缺公开预算权重',
         'Table 8 的 Qwen2.5-3B 仅在 LLaVA-AnyRes 管线内替换**语言骨干**，不涉及原生动态 Merger、M-RoPE 或 Qwen3 DeepStack。\n截至 2026-11-30 检索，GitHub Releases 与 HF 均未公开 4/9/16/25 档成品权重，复现需多卡重训（约 **55.2 GPU·h/档**）。',RD)]
    for cx,cy,ch,cb,cc in cards14:
        card(s,cx,cy,6.02,2.62,ch,cb,cc,12.0,13.6)
    footer(s,'依据 Braco 开源仓库（commit 05ef563f7720ca29bd5f58e081e141489d955bea）的 compressor.py、common.sh 与 eval_one.sh 静态核查。')
