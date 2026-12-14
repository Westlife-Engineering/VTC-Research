# 用同图对照复查错误

本页给出 7B 私有图库的筛选路径。每行都取指定分组内按哈希排序的**第一张**，括号为该事件张数 / 该分组全部图数。分组是看到结果后为解释问题选取的，不能代表总体发生率。每个分组至多保留前五张，分母包含未展示的图。所有数字为 local-measurement，解释为 workspace-inference。原图、字符和缺陷掩码留在本人目录。

在 gpu41 本机按[复验入口](../../REPRODUCE.md)打开 cases7 下的 outputs/index.html。依次选库、类别、Subset、Compared with dense、Transition 和 Inspect alongside。第一栏始终是本机 D，第二栏决定事件，第三栏只作同图复查。Gain 指 D 错而第二栏对，Loss 指 D 对而第二栏错，Both wrong 指两者均错。可以切换原图比例、原生选点、真值、区域配额和缩放。选点按原图交叠面积计覆盖，汇聚臂只算全保细格。分数等于阈值时不报警。

## 读数在哪一步丢失

|TRODO 类别与分组|第二栏与事件|第三栏|第一张中发生的事|
|---|---|---|---|
|digital · Verified string|C · Both wrong （1,002 / 1,125）|B|D 和 B 都只比金标多一个末尾点，C 多了 .0。C 与 B 的字符面积覆盖为 92.7% 和 59.6%。覆盖差异没有消除格式错误。|
|digital · Decimal point|C · Gain （3 / 192）|L|三者字符覆盖均为 100%。D 格式无效，C、L 整串都正确。单看命中格无法区分此例。|
|digital · Decimal point|C · Loss （8 / 192）|L|D 和 L 正确，C 改错数字。C 和 L 共享配额，实际覆盖分别为 76.0% 和 90.1%。|
|analog · Leading zeros|Q · Loss （19 / 472）|N|Q 保留数字序列但点号有误，N 的数字也错。Q 比 N 覆盖多约 27 个百分点，两者均未重现 D 的正确整串。|

## 漏检与误报各看一遍

|库、类别与分组|第二栏与事件|第三栏|第一张中发生的事|
|---|---|---|---|
|KSDD2 · surface · Small defect|C · Both wrong （8 / 8）|B|C 的掩码覆盖 28.8%，B 只有 5.6%。两者分数同为 −0.125。B 的阈值 −0.25 使它检出，C 的阈值 −0.125 使它漏检。|
|KSDD2 · surface · High texture|C · Loss （1 / 91）|L|这张正常图中，响应最高的 9 区占网格 12.0%，拿走 C 和 L 的 19.3% 名额。D 的分数与阈值均为 −0.25。C、L 分数分别为 0、0.25，都超过 −0.125。另查 B 仅投 11.5% 仍误报，不能把原因单归给 C 的高响应配额。|
|KSDD2 · surface · Low contrast|Q · Gain （4 / 55）|N|Q 的覆盖从 N 的 45.8% 降到 29.6%，分数从 0 升到 0.125，越过共同阈值 0。D 漏检。|
|同上|Q · Loss （6 / 55）|N|Q 的覆盖从 N 的 29.3% 降到 9.9%，分数从 0.125 降到 0。D 和 N 检出，Q 漏检。|
|MVTec · screw · Small defect|A · Both wrong （18 / 40）|C|A 与 C 覆盖均为 100%。A 分数 −4.75 未过 −4.625，C 分数 −3.50 超过 −4.50。D 也漏检。|
|VisA · pcb1 · Small defect|N · Both wrong （64 / 67）|Q|N 保留 54.9% 的掩码面积，Q 未覆盖，D 为 100%。三者都未报警。应先检查宿主对该类微小缺陷的读出。|
|VisA · cashew · Defective|LD · Loss （21 / 100）|LP|全保块都没有覆盖缺陷。两种编码共用 −2.375 阈值。LP 为 −2.25，LD 为 −2.50，后者漏检。此例无法区分余块、上下文或阈值附近波动的贡献。|

第一张的具体键见私有目录 cases7 的 outputs/sampled.csv，在相同字段中过滤 within_event 为 1 即可。用 [trace](../../shared/trace.py) 加上第三栏或其他方法复查逐图分数。所有两向转移与共同错误的整库计数在各库的 transitions.csv。按相同操作也能浏览 cases3。
