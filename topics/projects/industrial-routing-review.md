# 工业异常检测的 Routing 复盘

[六条跨实验 Insight](#insights) · [六个待验证的想法](#potentials) · [两条新推论](#extensions) · [按方法查实验](#methods)

<a id="global"></a>

## 验收要求变了，模型需要看的地方也会变

**图里最显眼的异常，可能离决定产品是否合格的地方很远。** 同一张装配图，检查数量时数清零件就够了。检查零件有没有装错位置时，一个看起来很正常的空槽，可能就是最重要的线索。只保留最像缺陷的区域，很容易漏掉这个空槽。

Routing 决定把图里的哪些区域交给模型。发现划痕要看局部纹理，判断划痕在哪要看工件轮廓，区分划痕和接缝要有正常件作比较。最后能否放行，还取决于工艺标准允许在哪些部位出现划痕。

产品固定、正常样本充足时，[专用检测器][e006-rep]已经很擅长找异常。多模态大模型更值得研究的用途，是读懂新工单，据此选择检查部位、比较对象和复查方式。比如换了验收条款，同一处划痕就可能需要不同的处理。

<a id="insights"></a>

## 六条跨实验 Insight

### Insight 1｜选对了缺陷位置，模型仍可能认错缺陷类型

[选格实验][evtc-e002]里，删掉模型选中的缺陷区域，会让它更难答对位置。可即便把缺陷区域全部保留下来，模型还是经常答错类型。

用[专用检测器替 Qwen 挑位置][e006-trans]也有类似问题。检测器知道这块纹理和正常样本差在哪儿，Qwen 却只收到了位置，仍要凭自己的图像特征作判断。[视觉模型中间层][fad-e001-diag]能分辨的一些小缺陷，到了最后一层就很难分清。把同一块图[单独放进模型][e001-rf06]，有时又能看清。

**位置已经选对时，最值得查的是模型还缺哪种信息。** 看不清形状，可以保留中间层的细节。分不清划痕和接缝，可以提供工艺说明。连属性都读对了却[判错工单][e001-juice]，就该单独检查模型怎样执行验收规则。

### Insight 2｜删掉干扰能让小缺陷更显眼，删掉参照也会让模型漏检

同一排齿纹可能让一道细划痕更难找。可要判断有没有缺齿，旁边整齐排列的齿恰好提供了参照。

[E008][curves] 用 AP192 给图像区域排序，逐步减少交给模型的区域。VisA 上，保留得越少，检出的微小缺陷反而越多。随机删区域时，结果正好相反。在 MVTec 上，[用同一方法保留相同数量的区域][products]，模型区分好坏的能力在牙刷上提高，在晶体管上却下降。

压缩也会改变模型作判断的方式。[两路选格实验][P35]里，光调整报警分数就能重现大部分提升，分成三路后效果就差得多。让模型[更关注其中一件工件][e001-pi02]，它可能觉得这件更大。只让两张图中一张的[右侧码牌更清楚][nt-side]，它甚至更容易看错左侧两个码牌是否相同。

**筛选一张图时，除了疑点，还要留下能看出正常样子的部位。比较两张图时，对应部位最好一样清楚。**

### Insight 3｜模型可以先粗看整图，画框时再看细节

[同一个模型写检测报告][e001-pm01]时，可以先用较少的图像信息描述外观，到填写边框坐标时再看高清细节。这样比从头到尾只给粗略图像更容易框准。

不同模型也在不同阶段看图。[Qwen 到中间几层仍在用图像信息，LLaVA 在前几层用得更多][depth-both]。[视觉模型刚开始处理图片时][e001-win]，周围区域还会影响它怎样理解中间那一块。过早删掉背景，留下的细节也会变。[DINO 实验][e001-dino]还发现，想省时间时，可以多留一些区域，少跑几层。

**工件轮廓可以留给多个问题共用，画框时再补看局部细节。**工件返工重拍后，旧照片里的[原有读数][e001-re01]会干扰新判断，应该随照片一起换掉。

### Insight 4｜先缩图能省时间，也容易丢掉小缺陷

[单图短答实验][evtc-e001]里，先把图缩小，视觉模型每一层都能少算一些。可在[微小缺陷实验][fad-e003-s122]里，有些细节在缩图时就消失了，之后选格时就找不回来了。

先看高清图再挑出重点区域，有机会保住这些细节。这样做能省多少时间，取决于挑选区域的成本。[P61][e006-eff] 在第 8、16、24 层和特征合并后都查正常样本库。光是这三层的检索，耗时就超过了语言模型省下的时间。[R69][fad-e003-ta07] 仍然读这三层，缩小参考库、简化选法，再让检索和读图同时进行，最后比直接把全图交给语言模型更快。

**同一张图要回答多道题时，可以共用一次筛选的结果。** 全图也能缓存，所以还要看每次回答能少读多少内容，以及下一问会不会用到刚删掉的细节。回答越长，生成文字越费时，少读几块图带来的提速就越小。

### Insight 5｜两块区域得分接近时，一点计算误差就可能改变后面的一连串选择

假设两个区域得分几乎一样，模型先选了左边。为了少选重复内容，下一步它会降低左边附近区域的分数。如果四舍五入让右边先入选，下一步被压低分数的就换成了右边。这样选下去，最后交给模型的图像内容可能差很多。

[TA11][greedy] 只改了计算方式，就出现了这种情况。[把位置和数值分开比较][R144]后发现，平均来看，换一批区域对判断的影响，比同一区域的数值略有变化更大。

还有一种更直接的情况。许多工件的分数都挨着报警线时，光是[给报警线的数值做一次四舍五入][ivr-find]，就可能让一批工件一起改判。**第一种误差改变模型看的内容，第二种误差直接改变报警结果。** 固定选区再比较分数，就能看出两处各有多大影响。对得分接近的区域，也可以试着一次打完分，减少前一次选择对下一次的影响。

### Insight 6｜最可疑的工件，未必最值得复查

最明显的缺陷，模型往往第一次就能判对。**复查最值得花在那些补一条线索就能纠正判断的工件上。** 例如，分不清划痕和反光时，可以换个角度看。已经看清划痕却拿不准能否放行时，应该查工单上的公差。

[D98][fad-e003-d98] 里，异常分很擅长区分正常件和异常件，用它来选复查方法时，效果却随备选方法而变。[优先复查模型没把握的题][e001-ra01]能找到更多错题，也会把一些原本答对的题改错。

**复查的价值取决于它能纠正多少错误，又会引入多少新错误。** [先看小图再重读整张高清图][e001-dino12]能省平均时间，但需要复查的工件要等两次。若复查总比直接结束慢，且超过 5% 的工件要复查，第 95 百分位耗时（P95）就包含第二次读图。[只补看关键部位][fad-e003-u31]，或在[剩余信息已经改变不了判决时停止][e001-u]，还能缩短这批工件的等待时间。

<a id="potentials"></a>

## 六个待验证的想法

<a id="p1"></a>

### P1｜中间层可能更容易找到小缺陷，后面的层更容易认出部件

模型越往后处理，越多区域的信息会混在一起。小划痕可能被周围的正常纹理盖住。还有一种可能，线索仍在，只是换一种读法才看得出来。[合并特征后，部分缺陷又变得容易分辨][fad-e001-diag]，给了我们这个提示。

可以先比较各层判断位置和类型的能力，再逐步减弱第 24、32 层里背景对疑点的影响。若改变读法就能找回小缺陷，重点在怎样用好已有特征。若减少背景影响才有效，就值得让模型在后几层集中看疑点。同时要留意整片色差和部件错位，这类缺陷靠远处的参照才容易认出来。

<a id="p2"></a>

### P2｜删掉重复纹理可能有益，删掉轮廓可能影响定位

[E008 中不同产品的表现][products]可以从四个角度解释。每种解释都能用一个对照来检验。

- **背景太杂。** 保留同一处缺陷，补回同样多的背景。如果只有容易和缺陷混淆的纹理让模型更难判断，说明这些纹理确实在干扰它。
- **缺少位置参照。** 保留的区域一样多时，比较补回轮廓、空槽或同类部件与继续补缺陷细节的效果。再看不同产品保留相同数量的区域时，定位表现是否更接近。
- **有些内容重复出现，模型就更重视它。** 只重复同一块纹理，观察答案怎么变。再按重复次数降低每份的权重，看原来的判断能否恢复。
- **模型对正常外观的判断变了。** 分别补回本图的正常部位、另一件正常产品的对应部位，或只调整报警线。比较三种做法各自减少了哪些误报。

<a id="p3"></a>

### P3｜对照同一部位的细节，可能比看两张全图更容易找出差异

工件位置固定时，可以把待检件和正常件的对应部位成对展示，再留一张简略的全图标明位置。这样既能[比较两件工件][fbl-e009-m]，也能让[两边的细节一样清楚][e001-nt02]。

[正常件本身就有不同外观][fad-e003-d58]，摆放角度变化也会造成错位。先由人工找准对应部位，再让算法自动找。如果人工配对有效，自动配对却失效，问题很可能出在找错了对应部件。

<a id="p4"></a>

### P4｜模型读一次图，多条验收规则可以共用结果

工单改版时，先列出要检查的部位、要核对的关系和需要解释的例外。检查每件产品时，模型只处理一次图像。各条规则分开读取所需信息，以免[上一问影响下一问][e001-ne01]，或把[一件工件的属性记到另一件上][e001-batch]。同时保留全图概貌，方便发现工单没有列出的异常。

用同一张图换工单，检验模型能否按新规则改判。与缓存整张图的做法比较，检验筛选能省多少时间。固定报告格式，再检验[写坐标时补看细节][e001-pm01]能否画得更准。规则能完全写成公差表时，专用检测器加规则程序也能参加比较。

<a id="p5"></a>

### P5｜有了工艺说明，模型可能只看少量细节就能认出缺陷

同样一条细线，模型如果知道接缝应当出现在哪儿、形状应该怎样，就更容易判断它是不是划伤。

分别让原模型、附有简短工艺说明的模型、只训练过视觉与语言连接层的模型看全图和压缩图。如果工艺说明对压缩图的帮助更大，说明它可能让模型用更少的线索完成判断。再用[训练时没见过的产品][evtc-e003]检验它能否把判断方法用到新品上。

<a id="p6"></a>

### P6｜换个角度或光照，有时比把原图放大更有用

暗色污迹和凹坑正面看都像暗斑，换成侧光，凹坑的阴影可能就显出来了。检查被遮住的零件时，换个角度也比反复看同一张图更直接。

先比较不同光照下的原图和合成图，再给两种方法同样的计算时间。一种只看关键角度的高清图，另一种看所有角度的缩略图。如果某个角度确实多提供了有用信息，再检验模型能否根据眼前的疑点选中它。[复查得失][e001-ra01] · [重拍更新][e001-re01]

还有两种办法可以改善比较。缺少正常样本时，可以试着在[同一张图内][fad-e003-cont]寻找外观相同的正常部件。长期生产同一种产品时，可以[合并相邻区域的重复信息][fad-e003-rep]，同时[保留几件外观少见但合格的工件][fad-e003-d58]。

<a id="extensions"></a>

## 两条新增推论

### 推论一｜确认有缺陷后，下一步最值得看的是能改变验收结果的部位

假设工单允许普通表面有划痕，但要求密封面完好。确认有划痕后，**接下来最值得看的是划痕有没有伸进密封面。** 多看几段同样的划痕，只会让模型更确信有划痕。

两个实验都提示，答好前一问和答好后一问需要的线索不同。[S0 选格后][s0-choice]，模型更愿意回答有缺陷，定位题的总分也提高了。但只看四个方位的得分，正确方位反而更少排第一。[早餐盒实验][count-rel]里，模型更能数清两种水果各有几个，却更容易答错哪种更多。

### 推论二｜保留每件工件的检查记录，换工单时就能重新判定

[双码实验][nk-read]中，模型能抄对两个号码，直接核对时却会出错。把它抄出的号码按左右排好，[只给它读这份记录][nk-check]，它就能按两套相反的验收规则作答。[多瓶核对实验][e001-batch]又发现，把每瓶的信息完全隔开，整批核对反而变差。

一份能反复使用的记录，既要写清**哪件工件、哪个部位、哪次拍摄**，也要保留工件之间的关系。换了验收条款，可以直接用原记录重新判定。换了一件工件，就更新这件工件及相关的比较结果。[抄错一位号码][nk-bad]可能让多条判断一起出错，所以每条记录最好都能回到原图核对。

<a id="methods"></a>

## 按方法查实验

下表把图像中的小区域简称为“格”。点击实验名可以查看原记录。

[选格](#pick) · [判断缺陷](#detect) · [ViT 层与分辨率](#vit) · [正常库](#bank) · [频域](#freq) · [追加计算](#budget) · [多图与问答](#read) · [延迟与显存](#speed)

<a id="pick"></a>

<details>
<summary>选格与分路</summary>

| 做过什么 | 主要启发 |
|---|---|
| [轻量训练 E002 首轮](lightweight-training/experiments/E002-model-guided-routing/REPORT.md)固定同题比较 18 组读法 | 安排选格实验时分开计小批干预和主表增量。首轮余下 32 对双卡用 638 秒，新增参考条件和分层干预需要另计。 |
| 固定选法，逐档减少格子 [路由 E008][e008-rep] · [AP192][curves] | 适当筛选能让微小缺陷更突出。VisA 上选得越少，检出的微小缺陷越多。MVTec 上选得最少时反而漏得更多。 |
| 按风险和疑点分布切换选法 [路由 E006 · P61][p61] | 疑点集中时值得细看一处，分散时更需要逐处对照正常纹理。 |
| 删最高分格，或增加高分名额 [P17、D3][e006-ext] | 保留最明显的疑点很重要。反复选同一种纹理，可能挤掉有用的参照。 |
| 减去相似正常样本的特征再选格 [D1、A1][e006-rep] | 两块外观不同的纹理，偏离各自正常状态的方式可能相同。 |
| 优先选异常分高且外观不同的格 [D2][e006-rep] | 罕见的正常花纹也很容易同时满足这两个条件。 |
| 改选格顺序和邻域去重力度 [MMR、KEEP_GRID][e006-rep]、[P19][P19] | 过早去重可能拆散连续的裂纹，过晚去重又容易只盯住一处。 |
| 用多个峰和背景均值估计风险 [P9c、P37、P57、P62][e006-idx] | 第二处强响应能帮忙排除孤立噪点。读的峰越多，背景也越容易被重复计算。 |
| 每选一格，就根据剩余疑点调整下一格的打分方式 [R01、R04][fad-e003-dev] | 剩下的最高峰可能仍属于同一处缺陷，换个位置未必增加信息。 |
| 同时调异常权重和邻域抑制 [P25][e006-ext] | 加大异常权重后，同样的去重策略可能从增加误报变成减少误报。 |
| 打乱图片分组，重新组合各组的选法 [P14、P55、P60][e006-ext] | 先把容易判断的图挑走，剩下的图可能更适合另一种选法。 |
| 选区保持不变，给同一组图片的分数加上相同的数 [P24、P35][P35] | 分两组时，调整分数就能重现大部分提升。分三组后，具体选了哪些格也很重要。 |
| 低风险看与正常的差异，高风险看原特征 [R05、R06][fad-e003-dev] | 两组共用报警线。只改低风险图的选法，高风险图也可能改判。 |

</details>

<a id="detect"></a>

<details>
<summary>缺陷定位与识别</summary>

| 做过什么 | 主要启发 |
|---|---|
| 用 DINO 或 PatchCore 热图替 Qwen 选格 [路由 E006][e006-trans] | 只给模型位置，模型就看不到检测器用了哪个正常样本作比较，差异有多大。 |
| 加入正常模板的相似度 [AN16、AP192][ivr-find] | 多报出的缺陷可能来自更宽松的报警线。统一误报率后，两种选法的排名反转。 |
| 训练逐格、局部和全图打分头 [高效 VTC E003][evtc-e003] | 相邻格有助于看清缺陷边缘。训练更久，弱缺陷反而可能掉出前几名。 |
| 用缺陷标注训练选格，再问类型和位置 [高效 VTC E002 · S0][evtc-e002] | 模型能借缺陷格找到大致位置，却仍可能叫不出缺陷的名字。 |
| [删掉][S0]或[补回缺陷格][evtc-e002]，保持总数相同 | 定位靠少数关键格。漏选很多时补格有用，已经选得很全时再补反而会掉分。 |
| 按风险重排，或放大与正常特征的差异 [R26][R26]、[D115][d115] | 让疑点更显眼也可能放大正常纹理。检出取决于两者能否拉开差距。 |
| 固定位置，用正常内容替换缺陷 [R110、R111][fad-e003-cont] | 两套选法即使都选中了缺陷，周围保留的内容也可能改变模型对它的判断。 |
| 删掉直接命中的格，再改原图缺陷像素 [R114、D133][fad-e003-cont] | 视觉塔处理整图时，缺陷线索可能已经传到了标注范围外。 |
| 遮住模型指出的异常区域 [DINO23/35][e001-dino] | 模型标出的位置方便人复查，支撑它报警的线索可能还散在别处。 |
| 分别改变热点与外围特征 [R137、R142、D143][fad-e003-cont] | 两处线索合起来才报警，有时只是相加后刚好越过报警线。 |
| 让少量格尽量还原整幅图 [R68][fad-e003-r68]、[R104][fad-e003-part] | 占画面最多的纹理最容易得到保留，罕见的小缺陷反而容易被平均掉。 |
| 用对角线和条带铺开采样点 [D140][fad-e003-d140] | 采到一小块缺陷能提示位置，辨认形状还需要周围的轮廓。 |

</details>

<a id="vit"></a>

<details>
<summary>ViT 读层、剪枝与分辨率</summary>

| 做过什么 | 主要启发 |
|---|---|
| 比较单层与多层混合选格 [路由 E006 · A2、A3][e006-rep] | 中间层已经能指出疑点。最适合找缺陷的层随产品而变。 |
| 比较第 16、32 层和合并后的特征 [Fourier AD E001][fad-e001-diag] | 末层里难分的异常，经过特征合并又能认出一部分。线索可能还在，只是更难读出。 |
| 删掉部分查库层再校准 [Fourier AD E003 · R02、R50、R64][fad-e003-dev] | 单独判断较弱的一层，可能恰好能在其他层意见不一时帮忙选路。 |
| 错开各层热图的位置 [R32、G78][fad-e003-g78] | 多层在同一处反应强，可能指向缺陷，也可能只是共同认出了正常结构。 |
| 先缩到 532²，或用 672² 编完再剪 [高效 VTC E001][evtc-e001] | 短答时，先缩图让每层都少算一些，往往更快。代价是容易漏掉[微小缺陷][fad-e003-s122]。 |
| 改原图和参考图分辨率，加入先缩后放对照 [Fourier AD E001][fad-e001] | 高清也会放大正常纹理。参考图的清晰度会影响模型能否认出差异。 |
| 高清输入后取均值，或保留局部细节 [工业证据 E001 · MY01/03][e001-my01] | 高清多看见的纹理，可能在下一步求平均时就消失了。 |
| 拼入高清局部，再恢复原图坐标 [R97、R108][fad-e003-d108] | 更密的网格本身会提示位置。模型还靠原图坐标判断这块细节属于哪里。 |
| [窗口剪枝][e001-win]、[补背景缓存][e001-k10]、[合并再展开][e001-mn01] | 背景能帮助模型理解保留的格子。等各区域交换过信息再剪，更容易保住微小缺陷。 |
| 改每层保留的格数或提前结束 [DINO37/52/57/77][e001-dino] | 早期多留细节有助于找准位置。想省时间，也可以直接少跑几层。 |

</details>

<a id="bank"></a>

<details>
<summary>正常样本库</summary>

| 做过什么 | 主要启发 |
|---|---|
| 比较同机位和跨机位参考图 [高效 VTC E001][evtc-e001] | 正常库里的拍摄角度，决定了模型会把多大的视角差异当作正常变化。 |
| 每个 2×2 区域留一个代表，或减少参考图数量 [R69、ag16][fad-e003-rep] | 相邻格常有重复信息。删掉一整件工件，可能连一种少见的正常外观也删掉了。 |
| 单独和成对删除正常图 [D58][fad-e003-d58] | 两张图可能互为替补，单删任意一张都看不出它们的价值。 |
| 给特征降维或用 8 位数值检索 [R56、R79][fad-e003-bank] | 最接近的几个候选几乎并列时，微小误差就能让模型换一个正常参照。 |
| 给检索结果不稳定的产品增加正常样本 [D141][fad-e003-rep] | 结果不稳可能源于样本少，也可能源于产品本身变化大。 |
| 跨层复用候选位置或最近邻 [R10][fad-e003-dev]、[G84/G87][G84] | 不同层容易同意哪里可疑，却各有一套判断谁最相似的标准。 |
| 给正常特征降维，改变局部匹配范围 [A4、A5、SETS、ADoRe][e006-rep] | 工件姿态变化大时，正常部件也会偏离原位。扩大搜索范围更容易找到对应部件。 |
| 只仔细比对可能排在前两名的位置 [DINO5][e001-dino5] | 只问有没有异常时，查清最强的两处就能省下大量搜索。定位还用得上其余位置。 |

</details>

<a id="freq"></a>

<details>
<summary>频域与局部选窗</summary>

| 做过什么 | 主要启发 |
|---|---|
| 分频段寻找异常位置 [骨干 E010][fbl-e010] | 低频也能指向小缺陷。名额越少，越要压住最像缺陷的背景。 |
| 只保留低频，再重建视觉特征 [骨干 E009][fbl-e009] | 轮廓能帮忙指路，细小划痕的反差却容易在重建时被抹平。 |
| 减弱最强的频率成分，再选局部区域 [Fourier AD E002 · Q11][fad-e002-tr] | 一张图里最突出的地方，可能也是每件正常品里最突出的地方。 |
| 检查重复纹理 [倍频、相位打乱][fad-e002-val] | 有些边缘单看很正常，放回整排纹理才看得出间距错了。 |
| 对比按颜色选窗和固定位置取窗 [Q06][fad-e002-val] | 固定机位下，光凭构图就能猜中部分缺陷位置。 |
| 用外围纹理对齐，再比较中心 [R01–08、K4、K16][fad-e002-val] | 外围适合找对应部件，中心适合查差异。对齐偏了，正常边缘也像缺陷。 |
| [多种热图融合与自动选频][fad-e002-val] | 两种热图取平均，可能把共同偏好的背景排到各自找到的缺陷前面。 |

</details>

<a id="budget"></a>

<details>
<summary>复查与提前结束判断</summary>

| 做过什么 | 主要启发 |
|---|---|
| 用已知答案挑最佳分支，比较定阈顺序 [D95][fad-e003-d95] | 两种方法即使经常意见相反，也可能一起漏掉最难的那批图。 |
| 用异常分预测该换哪种选法 [D98][fad-e003-d98] | 最可疑的图可能早已判对。追加计算的价值取决于它能纠正哪些错误。 |
| 只压缩高风险组或低风险组 [D125、D130、D132][fad-e003-d125] | 两种做法都能降低平均用时，最慢的请求却可能仍要走完全部步骤。 |
| 极高分直接报警，极低分直接放行 [D112、D106、D134][fad-e003-rep] | 一个可靠疑点就能触发报警。安全放行还得覆盖那些容易漏看的区域。 |
| 从每张图扣掉背景中位数 [D101][D101] | 整件一起变色时，减去共同变化也可能把异常一起减掉。 |
| 在浅层决定后面保留多少格 [DINO43/50][e001-dino] | 细节还没显现时，最需要高清的工件也可能看起来很普通。 |
| 复查模型没把握或多个模型意见不同的题 [RA01、NN01][e001-ra01] | 看不清和缺知识都会让模型犹豫。再看一遍主要帮到前者。 |
| [DINO12b][e001-dino12] 低清后重读整图，或[只看局部][e001-focus] | 整图复查让难例承担两次读图的时间，局部复查则可能缺少判断所需的全图参照。 |
| [U31][fad-e003-u31] 只补查关键格，[U 系列][e001-u] 提前结束 | 只要算出剩余线索最多能改多少分，就能提前结束一部分判断。 |

</details>

<a id="read"></a>

<details>
<summary>多图比较、连续问答与工单</summary>

| 做过什么 | 主要启发 |
|---|---|
| 分别压缩参考图和待检图 [骨干 E009][fbl-e009-m]、[高效 VTC E001][evtc-e001] | 参考图能说明什么算异常，也可能让模型混淆异常究竟出现在什么位置。 |
| [R139、TA12][fad-e003-r139] 中途撤图，[PC、PH][e001-pc] 限制读图层 | Qwen 在中段仍需要看图，LLaVA 更依赖前段。 |
| [MU01][e001-mu01] 同题换图，[NE01][e001-ne01] 同图换题序 | 答案可能沿用题面或上一问的暗示。图变了，模型的判断却可能没跟着变。 |
| [NR02][e001-nr02] 合并重复缓存，[NW][e001-nw] 交换键和值 | 重复内容可以只存一份。缓存里的查找线索和对应内容必须成对保留。 |
| [PI02][e001-pi02] 单侧加权，[ND、NH][e001-nd] 恢复真实细节 | 重复一处纹理会让它更显眼，甚至显得更大。辨认细节还得读回原图。 |
| [PM01][e001-pm01] 写位置时恢复细节，[latecost][e001-late] 延后读图 | 模型描述缺陷时只需大致外观，到画框时才需要精确边界。 |
| 只给一侧码牌恢复清晰度 [NT02][e001-nt02] | 模型可能把清晰度差异当成工件差异，甚至把右侧差异错算到左侧。 |
| 对拼图局部改坐标或单独重新编码 [RF06r][e001-rf06] | 局部特征保留了拼图邻居的影响。单独看同一块像素，模型可能认得更准。 |
| [多件隔离][e001-batch]、[读出属性再按条款核对][e001-juice] | 多件一起看容易把属性归错对象。即使属性读对，模型也会偏向某种处置动作。 |
| 重拍后撤掉旧图缓存 [RE01/02][e001-re01] | 返工后，旧图里曾经正确的细节会干扰模型读取新状态。 |
| [学习合并与位置][e001-mn]、[用正常样本重建特征][e001-or] | 优先还原共同外观，可能抹掉区分两件工件的微小差别。 |

</details>

<a id="speed"></a>

<details>
<summary>延迟、显存与数值误差</summary>

| 做过什么 | 主要启发 |
|---|---|
| 只查第 16 层、只查 merger 或三层全查 [高效 VTC E001][evtc-e001] | 最终送入同样多的格子，筛选前查了多少次库，足以决定整套方案能否提速。 |
| 跑完整个 ViT，多层查库后只送 192 格 [路由 E006 · P61][e006-eff] | 删格只省后面的计算。查库和模型同时占用显存，峰值反而会升高。 |
| 缩库、简化分路、提前搬库和检索 [R69][fad-e003-ta07]、[R94][R94] | 搬库和检索能与读图并行。两项优化共用同一段空闲，合起来省的时间会打折。 |
| [TA10][TA10] 复用掩码，[TA11][greedy] 合并多个窗口一起计算 | 逐步选格会放大微小数值误差。一开始只换一格，后面一连串选择都可能变。 |
| 交叉交换所选位置和特征值 [R144][R144] | 换了哪些格，往往比同一区域内的数值变了多少更影响判断。 |
| 切换注意力实现、调整报警线精度 [路由 E004][ivr-find] | 样本分数扎堆时，报警线末位的舍入也会让多张图一起改判。 |

</details>

<details>
<summary>展开六条 Insight 的原文摘录</summary>

1. **“中层保真提取/独立重编 + 领域 SOP 语义注入 + 确定性工具核验”**的跨层协同。

2. 底层以**稀缺峰 + 稀疏 2D 骨架锚**守住信噪比与几何拓扑，上层以**对称编码与可控显式前缀标定**适配不同宽严工单。

3. 按**骨干实测读图窗**配置供给，按**输出字段（描述 vs `<bbox>`）**瞬时唤醒高精槽位，按**返工版本**物理撤回过期 KV，并以原生可选深度早退作塔内压缩的基准参照。

4. 解码拉长或路由变重后，收益即被完整 ViT 与权重访存带宽稀释。若部署从单卡 B1 7B 转向 **32B/72B 大模型**（LLM Prefill 占比大升）、**大 Batch 并发吞吐**（KV 显存成为主瓶颈）、**4K 多图超高分辨率**，或塔内早退大幅压缩 $T_{\text{ViT}}$，塔后压缩的盈亏平衡点将明显向有利侧移动。

5. 若废除多步贪心与单点硬阈值（转向连续软聚合 + 宽间隔对齐表征），并在 FP32 确定性算子与大样本校准池下复测，数值放大可能大幅消退。

6. 异常似然 $P(y=1\mid x)$、当前表征不确定度与动作切换的边际信息价值（EVOI）是三个不同目标。先核清固定校准下候选动作对的净互补空间，再仅在竞争假说需要关键判别证据时触发极轻局部增量补读（$T_2 \ll T_{\text{full}}$）或有界早停。

</details>

[e006-eff]: industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/efficiency/REPORT.md
[fad-e003-rep]: fourier-anomaly-detection/experiments/E003-recursive-routing/REPORT.md
[e008-rep]: industrial-visual-routing/experiments/E008-native-compression-ratios/results/REPORT.md
[curves]: industrial-visual-routing/experiments/E008-native-compression-ratios/results/curve.csv
[p61]: industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/extension/peak_prefix/RESULTS.md
[e006-ext]: industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/extension/REPORT.md
[e006-rep]: industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/REPORT.md
[P19]: industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/extension/spatial_coverage/RESULTS.md
[e006-idx]: industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/extension/INDEX.md
[fad-e003-dev]: fourier-anomaly-detection/experiments/E003-recursive-routing/results/DEVELOPMENT.md
[P35]: industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/extension/REPORT.md#L115-L116
[e006-trans]: industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/results/statistics/transitions.csv
[ivr-find]: industrial-visual-routing/FINDINGS.md
[evtc-e003]: efficient-industrial-vtc/experiments/E003-real-iad-scorer/REPORT.md
[evtc-e002]: efficient-industrial-vtc/experiments/E002-defect-context/REPORT.md
[S0]: efficient-industrial-vtc/experiments/E002-defect-context/results/decisions/deletion-01.csv
[R26]: fourier-anomaly-detection/experiments/E003-recursive-routing/results/D26h/branches.csv#L7-L71
[d115]: fourier-anomaly-detection/experiments/E003-recursive-routing/REPORT.md#L251-L253
[fad-e003-cont]: fourier-anomaly-detection/experiments/E003-recursive-routing/results/CONTENT.md
[e001-dino]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/results/review/DINO.md
[fad-e003-r68]: fourier-anomaly-detection/experiments/E003-recursive-routing/results/S68/quality.csv
[fad-e003-part]: fourier-anomaly-detection/experiments/E003-recursive-routing/results/PARTITION.md#L5-L21
[fad-e003-d140]: fourier-anomaly-detection/experiments/E003-recursive-routing/results/D140j/contact.csv
[fad-e001-diag]: fourier-anomaly-detection/experiments/E001-resolution-sensitivity/DIAGNOSTICS.md#L24-L37
[fad-e003-g78]: fourier-anomaly-detection/experiments/E003-recursive-routing/results/G78/dispatch.csv
[evtc-e001]: efficient-industrial-vtc/experiments/E001-lightweight-routing/REPORT.md
[fad-e003-s122]: fourier-anomaly-detection/experiments/E003-recursive-routing/results/S122/transfer.csv
[fad-e001]: fourier-anomaly-detection/experiments/E001-resolution-sensitivity/REPORT.md
[e001-my01]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/results/overview/MY01b-reading.csv#L3-L6
[fad-e003-d108]: fourier-anomaly-detection/experiments/E003-recursive-routing/results/D108j/attribution.csv
[e001-win]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/results/windows/REPORT.md#L5-L13
[e001-k10]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/results/earlywin/K10-cache.csv
[e001-mn01]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/results/overview/MN01r7-stages.csv#L3-L9
[fad-e003-d58]: fourier-anomaly-detection/experiments/E003-recursive-routing/results/D58/summary.csv#L770-L773
[fad-e003-bank]: fourier-anomaly-detection/experiments/E003-recursive-routing/results/bank/README.md
[G84]: fourier-anomaly-detection/experiments/E003-recursive-routing/results/DEVELOPMENT.md#L722-L750
[e001-dino5]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/results/overview/DINO5b-rgb.csv
[fbl-e010]: fourier-backbone-landscape/experiments/E010-defect-frequency-localization/REPORT.md
[fbl-e009]: fourier-backbone-landscape/experiments/E009-industrial-ad/REPORT.md
[fad-e002-tr]: https://github.com/Westlife-Engineering/VTC-Research/blob/ea3732f7b2be189f06b810ffdf6008bcfe5632db/topics/projects/fourier-anomaly-detection/experiments/E002-signal-localization/TRANSFER.md
[fad-e002-val]: https://github.com/Westlife-Engineering/VTC-Research/blob/ea3732f7b2be189f06b810ffdf6008bcfe5632db/topics/projects/fourier-anomaly-detection/experiments/E002-signal-localization/VALUE.md
[fad-e003-d95]: fourier-anomaly-detection/experiments/E003-recursive-routing/results/D95/real.csv#L2-L31
[fad-e003-d98]: fourier-anomaly-detection/experiments/E003-recursive-routing/results/D98/ranks.csv
[fad-e003-d125]: fourier-anomaly-detection/experiments/E003-recursive-routing/results/D125/rank.csv
[D101]: fourier-anomaly-detection/experiments/E003-recursive-routing/results/D101/quality.csv
[e001-ra01]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/results/overview/RA01-budget.csv#L2-L7
[e001-dino12]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/results/overview/DINO12b-rgb.csv#L6-L23
[e001-focus]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/results/focus/TIME.md#L24-L38
[fad-e003-u31]: fourier-anomaly-detection/experiments/E003-recursive-routing/results/U31/routes.csv
[e001-u]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/results/review/FOUNDATIONS.md#L49-L52
[fbl-e009-m]: fourier-backbone-landscape/experiments/E009-industrial-ad/MMAD7-REPORT.md
[fad-e003-r139]: fourier-anomaly-detection/experiments/E003-recursive-routing/results/D139j/pairs.csv
[e001-pc]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/results/overview/PC01a7-scores.csv
[e001-mu01]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/results/overview/MU01a7-effects.csv#L2-L6
[e001-ne01]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/results/overview/NE01-change.csv
[e001-nr02]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/results/overview/NR02a7-drift.csv#L10
[e001-nw]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/results/overview/NW01NO-counts.csv#L3-L6
[e001-pi02]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/results/overview/PI02m7-effects.csv#L13
[e001-nd]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/results/overview/ND01a7-guided.csv#L2-L10
[e001-pm01]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/results/overview/PM01-quality.csv#L2-L9
[e001-late]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/results/latecost/opening-quality.csv
[e001-nt02]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/results/overview/NT02-groups.csv
[e001-rf06]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/results/overview/RF06r-detail.csv#L2-L8
[e001-batch]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/results/batchisolate/index.csv#L2-L7
[e001-juice]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/results/juicerule/decisions.csv#L2-L25
[e001-re01]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/results/overview/RE01-groups.csv#L14-L18
[e001-mn]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/results/review/MULTIMODAL-MN.md
[e001-or]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/results/review/MULTIMODAL-OR.md
[fad-e003-ta07]: fourier-anomaly-detection/experiments/E003-recursive-routing/results/STA07/time.csv#L38-L55
[R94]: fourier-anomaly-detection/experiments/E003-recursive-routing/results/DTA05f/effects.csv
[TA10]: fourier-anomaly-detection/experiments/E003-recursive-routing/results/LATENCY.md
[greedy]: fourier-anomaly-detection/experiments/E003-recursive-routing/REPORT.md#L143-L145
[R144]: fourier-anomaly-detection/experiments/E003-recursive-routing/results/PACKING.md
[products]: industrial-visual-routing/experiments/E008-native-compression-ratios/results/products.csv#L1905-L3638
[depth-both]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/REPORT.md#L35
[nt-side]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/results/overview/NT02-questions.csv#L213-L217
[s0-choice]: efficient-industrial-vtc/experiments/E002-defect-context/results/review-choice/choices.csv#L43
[count-rel]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/results/overview/NO02a7-counts.csv#L3-L5
[nk-read]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/results/overview/NK01a7-success.csv#L2-L3
[nk-check]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/results/overview/NK02a7-recheck.csv#L44-L49
[nk-bad]: https://github.com/Westlife-Engineering/VTC-Research/blob/bc4ba26365990a17f94c081106171762d6063686/topics/projects/industrial-ad-evidence/experiments/E001-budgeted-evidence/results/overview/NK02a7-recheck.csv#L38-L43
