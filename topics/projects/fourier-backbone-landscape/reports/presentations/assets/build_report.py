from report_core import *
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_TICK_LABEL_POSITION, XL_TICK_MARK, XL_LABEL_POSITION
from pptx.enum.dml import MSO_LINE_DASH_STYLE

pdfclip('Fourier-Compressor.pdf',6,(138,115.4,477.6,272),'fourier_fig4.png')
pdfclip('Braco.pdf',1,(108,72,238.2,271.2),'braco_fig1a.png')
pdfclip('Braco.pdf',1,(412.8,72,503.9,155.7),'braco_fig1_frontier.png')

# Cleanly crop the 6-panel ablation grid without top title or bottom internal wiki note
with Image.open(ART/'braco/03-diagnostics-and-ablations.png') as ab_im:
    ab_im.crop((36,188,2284,1480)).save(A/'braco_ablations_clean.png')

# P1 · Cover (clean academic layout, no page number, no fill-in-the-blank template)
s=new(1)
rect(s,0,0,.10,H,NAVY)
text(s,X,1.10,4.5,.28,'VISUAL TOKEN COMPRESSION · RESEARCH REPORT',10.5,BLUE,True)
text(s,X,1.56,8.0,1.72,'频域视觉 Token 压缩（VTC）\n调研与对比汇报',33,INK,True,ls=1.12)
rect(s,X,3.50,.72,.045,BLUE)
text(s,X,3.80,8.10,1.02,'从 **Fourier Compressor**（ECCV 2026）与 **Braco**（NeurIPS 2026）出发：\n方法对比、四路系统推演与面向顶会的高上限新思路',14.6,GR,ls=1.22)
palette=['1D4ED8','2563EB','3B82F6','60A5FA','93C5FD','BFDBFE','DBEAFE','E7EFFA','EDF2F8']
for i in range(9):
    for j in range(9):
        col=palette[min(8,(i+j+1)//2)]
        rect(s,9.12+j*.362,1.58+i*.362,.303,.303,col)
text(s,9.12,4.98,3.30,.32,'2D-DCT  /  低频子空间示意',10.5,MUT,True)

# Clean typographic agenda line instead of AI pill badges
rect(s,X,5.58,8.15,.012,EDGE)
agenda=[(X,1.22,'01','赛道全景'),(1.82,2.08,'02','Fourier Compressor'),(3.95,1.02,'03','Braco'),(5.02,1.26,'04','横向对比'),(6.33,2.37,'05','深度探索与新思路')]
for ax,aw,num,lab in agenda:
    text(s,ax,5.74,aw,.24,num,10,BLUE,True)
    text(s,ax,5.98,aw,.30,lab,11.5,INK,True)
footer(s,'视觉 Token 压缩专题汇报   |   2026-12')
notes(s,'先比较 Fourier Compressor 与 Braco，再看围绕频域主干的四条路线经过两轮推演后留下了哪些问题。最后讨论两种新思路，以及能用小规模探针区分它们的实验。研究判断来自静态文献与源码核查，本地训练与评测均未运行。')

# P2 · VTC 赛道全景（空间路线表）
s=new(2,'变换编码仅占全库 1.1%，空间路线占据主流','综合 2023–2025 经典 VTC 谱系与 2026 四大顶会（CVPR/ICLR/ICML/NeurIPS）473 篇统计（方法类 379 篇，分析/基准 94 篇）。')
label(s,X,1.11,CW,'表 1　VTC 主流路线分布与典型局限',INK)
rows2=tables(2)[0]
rows2[0][1]='2026 四会篇数\n（占方法类 379）'
for r in rows2[1:]:
    r[4]=r[4].replace('狭义最红海','狭义主流路线').replace('广义第一红海','广义占比最高').replace('全库最冷门算子','目前最少见路线')
table(s,X,1.46,CW,4.55,rows2,[1.78,1.72,2.34,3.10,3.29],[.78,1,1,1,1,1,1,1.12],10.05,centers=(1,),tints={7:BL})
band(s,X,6.18,CW,.66,'狭义 Token 级压缩（01–06 共 **196 篇**）中，剪枝选择占 **59.2%**；2024–2026 六会 15 届里，以频域变换构建单图视觉入口的主干仅 **Fourier Compressor 与 Braco** 两篇。',BL,NAVY,11.6,border='BFDBFE')
footer(s,'统计口径：2026 年 CVPR/ICLR/ICML/NeurIPS 473 篇切片（含 94 篇分析/基准）与 2023–2025 经典代表作；Braco 含空间支路，在四会分类中归入混合算子。')
notes(s,'1.3% 的分母是 379 篇方法论文，1.1% 的分母是全部 473 篇。口头衔接：接下来把多模态、CV 与 NLP 里的频域工作按作用位置分层。')

# P3 · 频域方法五层分类表
s=new(3,'五类频域方法中，只有一类直接构建视觉入口','按频域变换实际作用的位置分层：外围工作提供可借鉴机制，频域 VTC 主干直接产生送入 LLM 的视觉 Token。')
label(s,X,1.10,CW,'表 2　视觉与多模态中的频域／谱方法分类',INK)
rows3=tables(3)[0]
rows3[0][1]='与 VLM 入口压缩的关系'
rows3[5][0]=rows3[5][0].replace('★ ','')
table(s,X,1.45,CW,5.38,rows3,[1.65,2.05,2.45,3.14,2.94],[.54,1,1,1,1.17,1.36],10.25,tints={5:BL})
rect(s,X,6.81,CW,.024,BLUE)
footer(s,'检索截点 2026-11-30，覆盖 2024–2026 年 NeurIPS/ICLR/ICML/CVPR/ICCV/ECCV 共 15 届题录及近 6 个月 arXiv 预印本。')
notes(s,'从上游频域技术、近邻打分机制和存储压缩，逐步收紧到变换系数或逆重建构成视觉 Token 的工作。口头衔接：下面总结我们对 VTC 赛道建立的几条基本认识。')

# P4 · 我们对 VTC 赛道的核心认知（重做版式：上 5 轴横向条 + 下 3 列均衡卡片，消除半空 2x2 AI 感）
s=new(4,'比较 VTC 方法，先拆清设计轴、裁减层与训练暴露','不把位置、算子、输出表示和训练方式混为一谈，才能公平解读论文指标与方法边界。')
shape(s,X,1.18,CW,1.52,WH,EDGE,rad=.06)
text(s,X+.20,1.28,CW-.40,.28,'用五个正交维度定位任意 VTC 方法',12.5,INK,True)
axes=[
    ('01  压缩位置','ViT / Pre-Proj\nLLM 层内 / KV',BLUE),
    ('02  压缩算子','剪枝 / 合并\n变换 / 混合',TEAL),
    ('03  输出语义','原 Patch / 粗网格\n频率系数 / 潜槽',BLUE),
    ('04  条件依赖','固定规则 / 图像条件\n问题条件',AM),
    ('05  训练暴露','免训 / 轻校准\n接口或全参重训',NAVY)]
for i,(ah,ab,ac) in enumerate(axes):
    ax=X+.20+i*2.39
    shape(s,ax,1.62,2.27,.94,LIGHT,rad=.05)
    rect(s,ax,1.62,2.27,.03,ac)
    text(s,ax+.12,1.70,2.03,.24,ah,10.5,ac,True)
    text(s,ax+.12,1.98,2.03,.52,ab,10.2,GR,val='top',ls=1.12)

cols4=[
    ('01  首次裁减层决定算力账','FastV 前 2 层仍处理完整 576 槽，LLaVA-Mini 通过预融合让文本提前读图，与入口直接压到 K 槽不可混比。\n\n此前跨论文可比性复核中，9 篇热门剪枝方法在 GQA / MMBench 上严格可比组为 **0**；LLaVolta 与 Matryoshka 也表明，**训练暴露会直接翻转算子排名**。',AM),
    ('02  频域主干的独特生态位','每个低频 DCT 系数都具有**全图支撑**，压到 **4–36 槽**仍保留全局布局，弥补离散剪枝在极低预算下的脆性。\n\n压缩不依赖当前问题（Query-independent），同图表征可跨问复用；常规单图已有 Prefix Caching，潜在系统收益更集中在**高分辨率、多图与多页文档**场景。',TEAL),
    ('03  为何先精读 Fourier 与 Braco','**Fourier Compressor** 是最纯粹的频域 V0 基线（0 参数 DCT → 截断 → iDCT），能直接看清纯低通的上限与失血点。\n\n**Braco** 是目前唯一的单图混合升级版（坐标重参数化 + 空间补槽）；吃透两篇从公式到源码的差异，就能直接锁定后续切入点。',BLUE)]
for i,(ch,cb,cc) in enumerate(cols4):
    cx=X+i*4.13
    card(s,cx,2.92,3.97,3.88,ch,cb,cc,12.0,13.6)
footer(s,'综合 2026 四会 VTC 分布统计与 2023–2025 经典谱系；LLaVolta、Matryoshka 的训练暴露反证来自各自原论文主表。')

# P5 · Fourier（1/4）低频证据（修复：3 面板独立等大，不再把整张拼板塞进中间导致 Fig.2 过小）
s=new(5,'低频保留全局结构，高频更敏感于局部细节','Fourier Compressor，Huanyu Wang et al.，ECCV 2026。§3.2 的三组实验分别观察频谱幅值、扰动鲁棒性与连续形变。')
im=ART/'fourier-compressor/02-low-frequency-evidence.png'
with Image.open(im) as src:
    for nm,box in [
        ('fourier_spectrum_detail',(80,403,616,724)),
        ('fourier_perturb_detail',(745,385,1255,730)),
        ('fourier_morph_detail',(1400,385,1860,740))]:
        src.crop(box).save(A/(nm+'.png'))

panels5=[
    ('Fig. 1f　频谱能量分布','fourier_spectrum_detail.png','GQA 10,000 张图像的平均频谱',
     '频谱幅值集中在左上角','对 10,000 张 GQA 图像的视觉特征做 2D-DCT，跨通道取幅值均值；高频系数幅值极小，存在明显频域冗余。'),
    ('Fig. 2　四类图像扰动','fourier_perturb_detail.png','扰动后与原特征的余弦相似度',
     '最低 25% 频段最抗扰动','像素替换、高斯噪声、高斯模糊、随机遮挡下，低频与原图相似度最高；最高 25% 高频最为敏感。'),
    ('Fig. 3　连续语义形变','fourier_morph_detail.png','形变帧相对首帧的余弦相似度',
     '低频随语义平滑变化','FreeMorph 连续形变序列中，低频对首帧相似度缓降（锁定全局拓扑）；高频剧烈震荡（绑定局部外观）。')]
for i,(ft,fn,cap,ch,cb) in enumerate(panels5):
    px=X+i*4.13
    shape(s,px,1.18,3.97,3.26,WH,EDGE,rad=.06)
    text(s,px+.16,1.28,3.65,.26,ft,11.2,BLUE,True)
    imagefit(s,A/fn,px+.16,1.60,3.65,2.42)
    text(s,px+.16,4.08,3.65,.26,cap,9.8,MUT,False,'center')
    card(s,px,4.58,3.97,1.58,ch,cb,BLUE,11.3,13.0)
band(s,X,6.30,CW,.56,'**频段分工**　低频编码抗噪的粗粒度全局语义，高频携带小字笔画、精细边缘等局部证据——截去高频同时埋下细粒度掉分隐患。',BL,NAVY,11.8,border='BFDBFE')
footer(s,'Fourier-Compressor.pdf，pp.5–6，§3.2，Figs. 1f、2、3。频谱为跨通道幅值统计，扰动与形变以 Qwen2-VL 视觉特征余弦相似度衡量。')

# P6 · Fourier（2/4）方法与复杂度（精修公式字号、收紧右侧卡片对齐底部）
s=new(6,'Fourier 用无参低通截断压缩视觉网格','逐通道 2D-DCT 保留固定左上低频块，在小网格上逆变换，再将粗空间网格展平送入后续模块。')
shape(s,X,1.18,6.92,5.64,WH,EDGE,rad=.06)
label(s,X+.18,1.32,6.50,'Fig. 4　视觉编码器与投影层之间的 Fourier Compressor',BLUE)
imagefit(s,A/'fourier_fig4.png',X+.16,1.76,6.60,3.44)
rect(s,X+.18,5.32,6.56,.012,EDGE)
formula(s,'fourier_dct',r'F=\mathrm{DCT}_{2\mathrm{D}}(G),\qquad F_c=F[0:C_h,\,0:C_w,\,:]',X+.30,5.48,6.30,.40,fontsize=14)
formula(s,'fourier_idct',r'H_c=\mathrm{Flatten}\!\left(\mathrm{iDCT}_{C_h,C_w}(F_c)\right)\in\mathbb{R}^{(C_h C_w)\times h_v}',X+.22,6.04,6.46,.42,fontsize=14)
card(s,7.64,1.18,5.14,2.42,'固定的全图逐通道操作','同一截断规则支持方形与非方形网格，全部视觉通道共享左上角低频带。\n**0 个新增可学习参数**，压缩独立于当前文本问题。\n通过重排将 2D-DCT 转为 FFT，单通道复杂度降至 O(N² log N + C² log C)。',BLUE,11.8,13.4)
label(s,7.64,3.82,5.14,'Table 1　常见压缩模块的理论时间复杂度',INK)
table(s,7.64,4.20,5.14,2.24,tables(6)[0],[1.36,1.88,1.66],[.74,1,1,1,1],9.6,tints={4:BL})
text(s,7.64,6.52,5.14,.28,'输入张量 (B, N², hᵥ)，C² 为可学习 Query 数量。',9.8,MUT)
footer(s,'Fourier-Compressor.pdf，pp.7–9，Fig. 4、Algorithm 1、Eqs. (6)–(15)、Table 1。典型尺度为 hᵥ ≈ 10³、N² ≈ 10²、C² ≈ 10。')

# P7 · Fourier（3/4）双底座插入位置与微调配方
s=new(7,'无参 Fourier 算子在两类底座上都需要适配','LLaVA 把压缩器放在 Projector 前，Qwen 把压缩器放在 Merger 后；两者的更新范围与训练成本截然不同。')
def lane(y,title,budget,models,colors):
    shape(s,X,y,6.78,2.68,WH,EDGE,rad=.06)
    text(s,X+.18,y+.16,6.42,.28,title,12.2,INK,True)
    for k,((a,b),(bg,fg)) in enumerate(zip(models,colors)):
        xx=X+.18+k*1.64
        bx=shape(s,xx,y+.72,1.48,1.02,bg,rad=.07)
        typeset(bx.text_frame,a+'\n'+b,10.8,fg,True,'center',ls=1.12)
        if k<3:arr(s,xx+1.49,y+1.16,.15,.13,MUT)
    text(s,X+.18,y+2.02,6.42,.36,budget,11.6,GR,True)
lane(1.22,'LLaVA-1.5（7B / 13B）','插点：Pre-Proj　|　固定压缩 576 → 256 / 144 / 64 / 36 槽',
     [('ViT','冻结'),('Fourier','无参 · Pre-Proj'),('Projector','S1 + S2 更新'),('LLM','S1 冻结 / S2 LoRA')],[(LIGHT,GR),(AL,AM),(GL,GN),('DBEAFE',BLUE)])
lane(4.10,'Qwen2-VL-2B / Qwen2.5-VL-3B','插点：Post-Merger　|　每轴保留 2/3（平均 553 → 236 槽）',
     [('ViT','全参'),('2×2 Merger','全参'),('Fourier','无参 · Post-Merger'),('LLM','全参')],[(GL,GN),(GL,GN),(AL,AM),(GL,GN)])
card(s,7.52,1.22,5.26,2.82,'训练配方随底座变化','**LLaVA 两阶段**：S1 用 558k（1 ep）仅训 Proj（LR 1e-3）；S2 用 665k（2 ep）训 Proj（2e-5）+ LLM LoRA（r=128, α=256, LR 2e-4）。每个预算独立训练权重。\n\n**Qwen 单阶段续训**：600k LLaVA-NeXT 单图对话（2 ep），ViT、Merger、LLM 全参解冻，无 LoRA（LR 1e-6 / 1e-5）。',TEAL,11.8,13.5)
card(s,7.52,4.22,5.26,2.56,'Parameter-free ≠ Training-free','**v1 免训反例**：将 36 槽 Fourier 直接插入冻结 LLaVA-1.5-7B，模型输出严重幻觉（凭空编造玩具熊、纸杯蛋糕和玫瑰）。\n\n**源码线索**：compress.py 小网格正交 iDCT 未做 √(K/L) 面积重标定，特征幅值放大 √(L/K)，加剧了冻结模型的分布偏移。',RD,11.8,13.5)
footer(s,'Fourier-Compressor.pdf，p.10 Table 2；冻结免训反例见 Fourier-VLM v1 p.12 Fig. 4；源码核查 commit 3e30ffa8。')

# P8 · Fourier（4/4）通用稳健 vs 读字失血（保留原生重绘的截图 2 & 3，弱化右下过渡块营销感）
s=new(8,'Fourier 在读字任务上的劣势随压缩加深','LLaVA-1.5-7B 的 5 项共同指标中，Fourier 在两档预算均领先 4 项；TextVQA 差距从 −2.4 分扩大到 −5.0 分。')
band(s,X,1.12,CW,.44,'**576 → 36 槽（LLaVA-7B）**　视觉 Token −93.8%　｜　FLOPs 8.54T → 1.38T（−83.8%）　｜　TTFT 84.4 → 58.1 ms（−31.2%）　｜　KV 312.5 → 42.5 MB（−86.4%）',BL,NAVY,10.7,border='BFDBFE')
for j,(yy,caption) in enumerate([(1.68,'4× 压缩 · 保留 144 tokens'),(3.68,'16–18× 压缩 · 保留约 6% tokens（32 vs 36）')]):
    label(s,X,yy,6.1,caption,INK)
    table(s,X,yy+.32,6.05,1.56,tables(8)[j],[1.65,1.60,1.53,.94],[1]*6,9.65,centers=(1,2,3),tints={5:RL},delta=3)
shape(s,6.78,1.68,6.0,3.90,WH,EDGE,rad=.06)
label(s,6.95,1.80,5.68,'不同压缩程度下 Fourier 相对 PruMerge 的优势（Δ 分数）',INK)
for k,(bg,msg) in enumerate([('60A5FA','4× 压缩 (144)'),(BLUE,'16–18× 压缩 (36 vs 32)')]):
    rect(s,6.98+1.82*k,2.22,.16,.12,bg);text(s,7.20+1.82*k,2.13,1.75,.28,msg,9.5,GR)
cd=CategoryChartData();cd.categories=['VQAv2','ScienceQA','POPE','MMBench','TextVQA']
cd.add_series('4×（144）',[.9,.7,1,.7,-2.4]);cd.add_series('16–18×（36 vs 32）',[2.9,.5,7.7,3.4,-5])
chart=s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED,U(6.86),U(2.46),U(5.82),U(3.06),cd).chart
chart.has_legend=False;chart.has_title=False;chart.chart_style=2
chart.font.name='Segoe UI';chart.font.size=Pt(9)
va=chart.value_axis;va.minimum_scale=-6;va.maximum_scale=8;va.major_unit=2;va.tick_labels.number_format='+0;-0;0';va.tick_labels.font.size=Pt(9)
va.has_major_gridlines=True;va.major_gridlines.format.line.color.rgb=rgb('CBD5E1');va.major_gridlines.format.line.dash_style=MSO_LINE_DASH_STYLE.DASH
ca=chart.category_axis;ca.reverse_order=True;ca.tick_label_position=XL_TICK_LABEL_POSITION.LOW
ca.tick_labels.font.size=Pt(9);ca.tick_labels.font.name='Segoe UI';ca.format.line.color.rgb=rgb(INK);ca.format.line.width=Pt(1.5)
for ax in [ca,va]:ax.major_tick_mark=XL_TICK_MARK.NONE;ax.minor_tick_mark=XL_TICK_MARK.NONE
plot=chart.plots[0];plot.gap_width=40;plot.overlap=0;plot.has_data_labels=True
d=plot.data_labels;d.show_value=True;d.number_format='+0.0;-0.0;0.0';d.position=XL_LABEL_POSITION.OUTSIDE_END;d.font.size=Pt(8.5);d.font.bold=True;d.font.color.rgb=rgb(INK)
for i,ser in enumerate(chart.series):
    ser.invert_if_negative=False
    fill(ser.format,('60A5FA',BLUE)[i])
    dl=ser.data_labels;dl.show_value=True;dl.number_format='+0.0;-0.0;0.0';dl.number_format_is_linked=False
    dl.position=XL_LABEL_POSITION.OUTSIDE_END;dl.font.size=Pt(8.5);dl.font.bold=True;dl.font.color.rgb=rgb(INK)
    for j,pt in enumerate(ser.points):fill(pt.format,(('60A5FA','FCA5A5'),(BLUE,RD))[i][j==4])
    for dp in ser._element.xpath('./c:dPt'):
        flag=OxmlElement('c:invertIfNegative');flag.set('val','0');dp.insert(1,flag)
lab=chart.series[1].points[2].data_label;lab.position=XL_LABEL_POSITION.INSIDE_END;lab.font.color.rgb=rgb(WH);lab.font.bold=True;lab.font.size=Pt(8.5)
lab_fmt=OxmlElement('c:numFmt');lab_fmt.set('formatCode','+0.0;-0.0;0.0');lab_fmt.set('sourceLinked','0');lab._dLbl.insert(1,lab_fmt)
band(s,X,5.78,7.15,1.08,'**均分掩盖细节损失**　144 槽与 Dense 8 项均分同为 64.6，但 TextVQA 已由 58.2 降至 54.7；36 槽 TextVQA 仅剩 87.6%，SQA 却达 103.3%。另注 Qwen2.5 Table 4 作者 Avg 71.1 → 72.6 无法由 6 列等权复算（TextVQA 77.6 → 76.1）。',WH,GR,10.6,border=EDGE)
band(s,7.88,5.78,4.90,1.08,'**→ 过渡到 Braco**　纯低通在读字上越压掉分越重（−2.4 → −5.0）。极低预算下如何保住全局布局并补回局部细节？Braco 引入坐标重参数化与空间补槽。',BL,NAVY,11.2,border='93C5FD')
footer(s,'Fourier-Compressor.pdf，Tables 3–5。144 槽 PruMerge 实为 PruMerge+ 均值配额，分数转引原论文；低预算组为 PruMerge 32 对 Fourier 36。')

from report_more import braco_pages
from report_comparison import comparison_pages
from report_exploration import exploration_pages
braco_pages()
comparison_pages()
exploration_pages()
assert len(deck.slides)==TOTAL_SLIDES
deck.save(OUT)
print(OUT)
