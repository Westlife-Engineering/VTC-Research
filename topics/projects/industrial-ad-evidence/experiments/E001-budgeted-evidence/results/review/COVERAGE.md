# E001 · 按研究编号查运行登记

[分支回顾](README.md) · [登记合集](../runs.jsonl) · [全部登记](../runs/) · [Q20 终查](../integrity/README.md) · [生成与复核](../../integrity/coverage_index.py)

本表在仓内重建 Q20 的登记目录摘要。每条登记归入一行。通过包括建表、模拟、推理、计时和复核。同一批工件的重放、分片、重试和重新汇总没有产生新的独立样本。GPU·h 包含失败与中断的占用，中断按上界记，各行独立四舍五入。计数来自登记（local-measurement），分组仅作查找。

| 回顾 | 登记 | 通过 | 失败 | 未完成 | GPU·h |
|---|---:|---:|---:|---:|---:|
| [早期视觉、语言、预算与评测](FOUNDATIONS.md) | 1,245 | 1,207 | 38 | 0 | 22.20702 |
| [独立视觉与相关复核](DINO.md) | 1,278 | 1,211 | 67 | 0 | 27.62606 |
| [多模态 M、N](MULTIMODAL-MN.md) | 513 | 485 | 26 | 2 | 18.84214 |
| [多模态 O、P、R](MULTIMODAL-OR.md) | 610 | 575 | 30 | 5 | 20.09802 |
| **合计** | 3,646 | 3,478 | 161 | 7 | 88.77324 |

以 tag 的大写字母前缀查找。最初三份角色登记使用 node。AD 含 A 线的合成对照，M07 归 DINO2，V05、V06 归 DINO8，D32、D36 归 DINO32、36。DINO81 为流程模拟，DINO82 为文献核查，没有另造运行。Q20 是登记外的只读审计。ML 是研究树根节点。交叉引用、同一硬件上的其他视觉读出或同一标签的多次尝试均不改变登记归属。

## 早期视觉、语言、预算与评测

[早期视觉、语言、预算与评测](FOUNDATIONS.md)。编号链接到代表证据或对应回顾，按编号在全文查找延伸分支。

| 编号 | 登记 | 通过 | 失败 | 未完成 | GPU·h |
|---|---:|---:|---:|---:|---:|
| [AD](../synth/REPORT.md) | 24 | 24 | 0 | 0 | 0.32463 |
| [ALIAS](../samplingnull/REPORT.md) | 39 | 33 | 6 | 0 | 0.63268 |
| [B](../reference/REPORT.md) | 23 | 21 | 2 | 0 | 0.33006 |
| [C](../overview/C05-offset.csv) | 122 | 116 | 6 | 0 | 3.47098 |
| [D](../synth/SCALES.md) | 92 | 91 | 1 | 0 | 1.38717 |
| [DOSE](../dose/REPORT.md) | 84 | 80 | 4 | 0 | 1.36926 |
| [E](../runs/20261226T200440Z-gpu39-f93e660068244f3c835620c0cfdd32f6.json) | 20 | 20 | 0 | 0 | 0.37339 |
| [F](../frontend/REPORT.md) | 54 | 52 | 2 | 0 | 0.17377 |
| [FOV](../samplingnull/REPORT.md) | 7 | 7 | 0 | 0 | 0.08875 |
| [G](../overview/G02-visibility.csv) | 51 | 51 | 0 | 0 | 1.25651 |
| [H](../overview/H01-readout.csv) | 39 | 38 | 1 | 0 | 0.55857 |
| [HAAR](../haar/REPORT.md) | 6 | 5 | 1 | 0 | 0.00000 |
| [I](../firstblocks/REPORT.md) | 24 | 24 | 0 | 0 | 0.60884 |
| [J](../support/REPORT.md) | 23 | 23 | 0 | 0 | 0.16043 |
| [K](../earlywin/REPORT.md) | 66 | 64 | 2 | 0 | 0.93136 |
| [L](../windows/REPORT.md) | 104 | 102 | 2 | 0 | 1.31825 |
| [M](../runs/20261226T205430Z-gpu39-9c7ad26559574877a1c2e657db41c246.json) | 41 | 41 | 0 | 0 | 1.05103 |
| [N](../concordance/REPORT.md) | 5 | 5 | 0 | 0 | 0.00000 |
| [NORMAL](../normal/REPORT.md) | 6 | 5 | 1 | 0 | 0.03778 |
| [O](../overview/O01-ranking.csv) | 3 | 2 | 1 | 0 | 0.00000 |
| [P](../roles/README.md) | 23 | 22 | 1 | 0 | 0.15547 |
| [Q](Q5.md) | 14 | 14 | 0 | 0 | 0.00375 |
| [R](../focus/REPORT.md) | 66 | 65 | 1 | 0 | 0.93849 |
| [RANK](../rankgain/REPORT.md) | 8 | 8 | 0 | 0 | 0.00000 |
| [S](../overview/S01-contrast.csv) | 44 | 44 | 0 | 0 | 0.68764 |
| [T](../overview/T02-time.csv) | 70 | 69 | 1 | 0 | 3.73272 |
| [U](../stopping/REPORT.md) | 11 | 9 | 2 | 0 | 0.00000 |
| [V](../crossdata/REPORT.md) | 49 | 48 | 1 | 0 | 0.52786 |
| [W](../stability/REPORT.md) | 23 | 23 | 0 | 0 | 0.33783 |
| [X](../overview/X01-memory.csv) | 51 | 51 | 0 | 0 | 0.73088 |
| [Y](../susceptibility/REPORT.md) | 45 | 42 | 3 | 0 | 0.85917 |
| [Z](../warp/REPORT.md) | 8 | 8 | 0 | 0 | 0.15976 |

## 独立视觉与相关复核

[独立视觉与相关复核](DINO.md)。编号链接到代表证据或对应回顾，按编号在全文查找延伸分支。

| 编号 | 登记 | 通过 | 失败 | 未完成 | GPU·h |
|---|---:|---:|---:|---:|---:|
| [DINO1](../runs/20261226T224216Z-gpu39-c4c37cac83704fd79322110eeaf51ee0.json) | 2 | 2 | 0 | 0 | 0.00334 |
| [DINO2](../overview/DINO2-baseline.csv) | 22 | 21 | 1 | 0 | 0.39450 |
| [DINO3](../overview/DINO3a-scale.csv) | 11 | 10 | 1 | 0 | 0.24027 |
| [DINO4](../overview/DINO4-pairs.csv) | 1 | 1 | 0 | 0 | 0.00000 |
| [DINO5](../overview/DINO5-bound.csv) | 7 | 7 | 0 | 0 | 0.19903 |
| [DINO6](../normalshift/REPORT.md) | 3 | 3 | 0 | 0 | 0.00839 |
| [DINO7](../phasegrid/REPORT.md) | 7 | 7 | 0 | 0 | 0.06108 |
| [DINO8](../vfive/REPORT.md) | 9 | 8 | 1 | 0 | 0.09397 |
| [DINO9](../peakspace/REPORT.md) | 3 | 3 | 0 | 0 | 0.00000 |
| [DINO10](../overview/DINO10-rgb.csv) | 3 | 3 | 0 | 0 | 0.13891 |
| [DINO11](../overview/DINO11-fixed.csv) | 1 | 1 | 0 | 0 | 0.00000 |
| [DINO12](../multiscale/REPORT.md) | 12 | 12 | 0 | 0 | 0.23126 |
| [DINO13](../spatialzoom/REPORT.md) | 18 | 18 | 0 | 0 | 0.27008 |
| [DINO14](../normalshift/DINO14.md) | 4 | 4 | 0 | 0 | 0.00689 |
| [DINO15](../boundbank/all.csv) | 3 | 3 | 0 | 0 | 0.03710 |
| [DINO16](../overview/DINO16-by.csv) | 2 | 1 | 1 | 0 | 0.00000 |
| [DINO17](../overview/DINO17b-far-perturb.csv) | 4 | 3 | 1 | 0 | 0.00968 |
| [DINO18](../multiscale/REPORT.md) | 8 | 8 | 0 | 0 | 0.00000 |
| [DINO19](../flow/REPORT.md) | 5 | 5 | 0 | 0 | 0.00000 |
| [DINO20](../thincontext/REMOVE.md) | 8 | 8 | 0 | 0 | 0.31483 |
| [DINO21](../loadbound/REPORT.md) | 9 | 7 | 2 | 0 | 0.09608 |
| [DINO22](../flow/DINO22.md) | 7 | 7 | 0 | 0 | 0.11785 |
| [DINO23](../mapfusion/REPORT.md) | 23 | 19 | 4 | 0 | 0.20987 |
| [DINO24](../propagation/REPORT.md) | 15 | 15 | 0 | 0 | 0.07146 |
| [DINO25](../overview/DINO25-280-784.csv) | 4 | 4 | 0 | 0 | 0.00000 |
| [DINO26](../centroidstudy/REPORT.md) | 52 | 49 | 3 | 0 | 1.11075 |
| [DINO27](../frontier/REPORT.md) | 26 | 26 | 0 | 0 | 0.80858 |
| [DINO28](../reliability/REPORT.md) | 26 | 26 | 0 | 0 | 0.05797 |
| [DINO29](../reservoir/REPORT.md) | 81 | 73 | 8 | 0 | 0.64515 |
| [DINO30](../jointref/REPORT.md) | 14 | 14 | 0 | 0 | 0.00000 |
| [DINO31](../normalchoice/REPORT.md) | 9 | 8 | 1 | 0 | 0.00000 |
| [DINO32](../congestion/REPORT.md) | 12 | 12 | 0 | 0 | 0.19423 |
| [DINO33](../validationcost/REPORT.md) | 8 | 7 | 1 | 0 | 0.00000 |
| [DINO34](../reviewpath/REPORT.md) | 19 | 19 | 0 | 0 | 0.45507 |
| [DINO35](../intervention/REPORT.md) | 23 | 23 | 0 | 0 | 0.45574 |
| [DINO36](../depthbudget/REPORT.md) | 23 | 20 | 3 | 0 | 0.59027 |
| [DINO37](../reexpand/REPORT.md) | 104 | 98 | 6 | 0 | 2.46478 |
| [DINO38](../transfergeometry/REPORT.md) | 14 | 12 | 2 | 0 | 0.08584 |
| [DINO39](../actionvalue/REPORT.md) | 21 | 19 | 2 | 0 | 0.20968 |
| [DINO40](../ensemblebank/REPORT.md) | 10 | 9 | 1 | 0 | 0.07711 |
| [DINO41](../depthshift/REPORT.md) | 8 | 8 | 0 | 0 | 0.03260 |
| [DINO42](../residualtest/REPORT.md) | 18 | 18 | 0 | 0 | 0.26902 |
| [DINO43](../reexpand/CALIBRATION.md) | 26 | 26 | 0 | 0 | 1.35181 |
| [DINO44](../reexpand/COMPACT.md) | 17 | 15 | 2 | 0 | 0.21355 |
| [DINO45](../shiftlight/REPORT.md) | 8 | 8 | 0 | 0 | 0.17875 |
| [DINO46](../structuretest/REPORT.md) | 8 | 8 | 0 | 0 | 0.20427 |
| [DINO47](../mergeheads/REPORT.md) | 8 | 7 | 1 | 0 | 0.09130 |
| [DINO48](../reexpand/LARGE.md) | 44 | 41 | 3 | 0 | 0.82131 |
| [DINO49](../prodmapping/REPORT.md) | 12 | 9 | 3 | 0 | 0.19456 |
| [DINO50](../learnallocation/REPORT.md) | 9 | 8 | 1 | 0 | 0.00000 |
| [DINO51](../swapteacher/REPORT.md) | 18 | 17 | 1 | 0 | 0.20294 |
| [DINO52](../reexpand/LAYER.md) | 40 | 40 | 0 | 0 | 1.99344 |
| [DINO53](../nativerange/REPORT.md) | 17 | 16 | 1 | 0 | 0.27924 |
| [DINO54](../sealstage/REPORT.md) | 16 | 16 | 0 | 0 | 0.07314 |
| [DINO55](../continuity/REPORT.md) | 6 | 6 | 0 | 0 | 0.45694 |
| [DINO56](../marginunits/REPORT.md) | 4 | 3 | 1 | 0 | 0.00000 |
| [DINO57](../overview/DINO57d-all.csv) | 31 | 30 | 1 | 0 | 0.94506 |
| [DINO58](../reexpand/STOP.md) | 6 | 6 | 0 | 0 | 0.09186 |
| [DINO59](../lattice/REPORT.md) | 14 | 14 | 0 | 0 | 0.17797 |
| [DINO60](../lighttemplate/REPORT.md) | 14 | 13 | 1 | 0 | 0.02974 |
| [DINO61](../seekprefix/REPORT.md) | 11 | 11 | 0 | 0 | 0.07279 |
| [DINO62](../overview/DINO62d2-all.csv) | 31 | 31 | 0 | 0 | 0.64466 |
| [DINO63](../represent/REPORT.md) | 14 | 13 | 1 | 0 | 0.37405 |
| [DINO64](../overview/DINO64b-all.csv) | 25 | 25 | 0 | 0 | 0.86023 |
| [DINO65](../sealproof/REPORT.md) | 11 | 9 | 2 | 0 | 0.15512 |
| [DINO66](../peakbudget/REPORT.md) | 18 | 17 | 1 | 0 | 0.00000 |
| [DINO67](../overview/DINO67d-effects.csv) | 23 | 23 | 0 | 0 | 1.37563 |
| [DINO68](../overview/DINO68b-all.csv) | 19 | 18 | 1 | 0 | 0.95666 |
| [DINO69](../lateexit/REPORT.md) | 9 | 7 | 2 | 0 | 0.09251 |
| [DINO70](../thresholdsource/REPORT.md) | 4 | 4 | 0 | 0 | 0.00000 |
| [DINO71](../shiftphase/REPORT.md) | 18 | 16 | 2 | 0 | 0.55066 |
| [DINO72](../overview/DINO72b-effects.csv) | 26 | 25 | 1 | 0 | 1.58142 |
| [DINO73](../headscale/REPORT.md) | 16 | 14 | 2 | 0 | 0.18549 |
| [DINO74](../reexpand/AFTER.md) | 23 | 23 | 0 | 0 | 1.33340 |
| [DINO75](../selectioncost/REPORT.md) | 7 | 7 | 0 | 0 | 0.00000 |
| [DINO76](../allocationtest/REPORT.md) | 14 | 14 | 0 | 0 | 0.46728 |
| [DINO77](../overview/DINO77d2-both.csv) | 15 | 15 | 0 | 0 | 0.46942 |
| [DINO78](../phasetransfer/REPORT.md) | 8 | 7 | 1 | 0 | 0.00000 |
| [DINO79](../paircells/REPORT.md) | 15 | 14 | 1 | 0 | 0.68239 |
| [DINO80](../aperture/REPORT.md) | 13 | 13 | 0 | 0 | 0.55707 |
| [DINO81](../transfercheck/REPORT.md) | 1 | 1 | 0 | 0 | 0.00000 |

## 多模态 M、N

[多模态 M、N](MULTIMODAL-MN.md)。编号链接到代表证据或对应回顾，按编号在全文查找延伸分支。

| 编号 | 登记 | 通过 | 失败 | 未完成 | GPU·h |
|---|---:|---:|---:|---:|---:|
| [MA](../localwords/REPORT.md) | 15 | 15 | 0 | 0 | 0.41324 |
| [MB](../binding/REPORT.md) | 37 | 37 | 0 | 0 | 1.13878 |
| [MC](../spillover/REPORT.md) | 22 | 21 | 1 | 0 | 0.71988 |
| [MD](../sharedpair/BOUND.md) | 17 | 15 | 2 | 0 | 0.29160 |
| [ME](../binding/REPORT.md) | 9 | 6 | 3 | 0 | 0.63985 |
| [MF](../multitask/README.md) | 33 | 30 | 3 | 0 | 1.34044 |
| [MG](../workorder/REPORT.md) | 6 | 6 | 0 | 0 | 0.03087 |
| [MH](../mirrorqa/REPORT.md) | 9 | 8 | 1 | 0 | 0.07728 |
| [MI](../prefixreuse/REPORT.md) | 16 | 15 | 1 | 0 | 0.33509 |
| [MJ](../describepair/REPORT.md) | 9 | 8 | 1 | 0 | 0.07774 |
| [MK](../revisitqa/REPORT.md) | 4 | 4 | 0 | 0 | 0.11983 |
| [MN](../stageqa/REPORT.md) | 10 | 10 | 0 | 0 | 0.44942 |
| [MO](../referenceqa/REPORT.md) | 4 | 4 | 0 | 0 | 0.21288 |
| [MP](../carryqa/REPORT.md) | 5 | 5 | 0 | 0 | 0.07297 |
| [MQ](../attentionqa/REPORT.md) | 11 | 10 | 1 | 0 | 0.84225 |
| [MR](../responsefield/REPORT.md) | 9 | 9 | 0 | 0 | 0.81601 |
| [MS](../detailqa/REPORT.md) | 5 | 4 | 1 | 0 | 0.31168 |
| [MT](../textaccess/REPORT.md) | 5 | 5 | 0 | 0 | 0.08386 |
| [MU](../identical/REPORT.md) | 12 | 12 | 0 | 0 | 0.32280 |
| [MV](../crossmass/REPORT.md) | 2 | 2 | 0 | 0 | 0.19536 |
| [MW](../pairingqa/REPORT.md) | 4 | 4 | 0 | 0 | 0.13294 |
| [MX](../responsefield/DIFFERENTIAL.md) | 7 | 7 | 0 | 0 | 0.20983 |
| [MY](../scalespaceqa/REPORT.md) | 9 | 8 | 1 | 0 | 0.81294 |
| [MZ](../causalqa/REPORT.md) | 8 | 8 | 0 | 0 | 0.30231 |
| [NA](../normqa/REPORT.md) | 4 | 4 | 0 | 0 | 0.08830 |
| [NB](../offsetqa/REPORT.md) | 6 | 6 | 0 | 0 | 0.07195 |
| [NC](../prequestion/REPORT.md) | 6 | 6 | 0 | 0 | 0.05565 |
| [ND](../reallocateqa/REPORT.md) | 8 | 8 | 0 | 0 | 0.30831 |
| [NE](../jointqa/REPORT.md) | 4 | 4 | 0 | 0 | 0.20051 |
| [NF](../reallocateqa/WEIGHT.md) | 4 | 4 | 0 | 0 | 0.18095 |
| [NG](../lexicalqa/REPORT.md) | 6 | 5 | 1 | 0 | 0.03044 |
| [NH](../reallocateqa/AUTOMATIC.md) | 7 | 6 | 1 | 0 | 0.65372 |
| [NI](../crossdensity/REPORT.md) | 11 | 11 | 0 | 0 | 0.46689 |
| [NJ](../scaleclock/REPORT.md) | 8 | 6 | 2 | 0 | 0.33752 |
| [NK](../batchcode/REPORT.md) | 10 | 10 | 0 | 0 | 0.30916 |
| [NL](../pointqa/REPORT.md) | 14 | 14 | 0 | 0 | 1.25068 |
| [NM](../viewchoice/REPORT.md) | 20 | 20 | 0 | 0 | 0.74624 |
| [NN](../askbudget/REPORT.md) | 8 | 8 | 0 | 0 | 0.00000 |
| [NO](../fruitqa/REPORT.md) | 18 | 18 | 0 | 0 | 0.22020 |
| [NP](../liquidqa/REPORT.md) | 7 | 6 | 1 | 0 | 0.14747 |
| [NQ](../repairqa/REPORT.md) | 18 | 16 | 1 | 1 | 0.36663 |
| [NR](../kvreduce/REPORT.md) | 10 | 8 | 2 | 0 | 0.18716 |
| [NS](../linguaqa/REPORT.md) | 5 | 5 | 0 | 0 | 0.11312 |
| [NT](../specqa/REPORT.md) | 8 | 6 | 1 | 1 | 1.41546 |
| [NU](../learnmerge/REPORT.md) | 28 | 27 | 1 | 0 | 0.60851 |
| [NV](../targetpoint/REPORT.md) | 8 | 8 | 0 | 0 | 0.12990 |
| [NW](../kvbinding/REPORT.md) | 8 | 8 | 0 | 0 | 0.29177 |
| [NX](../transplant/REPORT.md) | 8 | 8 | 0 | 0 | 0.24749 |
| [NY](../trayread/REPORT.md) | 4 | 4 | 0 | 0 | 0.08558 |
| [NZ](../surround/REPORT.md) | 7 | 6 | 1 | 0 | 0.37870 |

## 多模态 O、P、R

[多模态 O、P、R](MULTIMODAL-OR.md)。编号链接到代表证据或对应回顾，按编号在全文查找延伸分支。

| 编号 | 登记 | 通过 | 失败 | 未完成 | GPU·h |
|---|---:|---:|---:|---:|---:|
| [OA](../balanceqa/REPORT.md) | 6 | 5 | 1 | 0 | 0.09591 |
| [OB](../dialogue/REPORT.md) | 12 | 12 | 0 | 0 | 0.54874 |
| [OC](../slotqa/REPORT.md) | 5 | 5 | 0 | 0 | 0.06661 |
| [OD](../firstlook/REPORT.md) | 21 | 21 | 0 | 0 | 0.70451 |
| [OE](../mqtqa/REPORT.md) | 6 | 5 | 1 | 0 | 0.26328 |
| [OF](../amend/REPORT.md) | 29 | 23 | 2 | 4 | 1.46881 |
| [OG](../anticipate/REPORT.md) | 5 | 5 | 0 | 0 | 0.12335 |
| [OH](../normaltray/REPORT.md) | 8 | 6 | 2 | 0 | 0.08361 |
| [OI](../wirepath/REPORT.md) | 10 | 9 | 0 | 1 | 0.38089 |
| [OJ](../unprompted/REPORT.md) | 13 | 13 | 0 | 0 | 0.46884 |
| [OK](../queryfields/REPORT.md) | 7 | 7 | 0 | 0 | 0.40831 |
| [OL](../matchref/REPORT.md) | 5 | 5 | 0 | 0 | 0.21995 |
| [OM](../gauge/REPORT.md) | 15 | 15 | 0 | 0 | 0.33007 |
| [ON](../temporalqa/REPORT.md) | 10 | 9 | 1 | 0 | 0.58888 |
| [OO](../retake/REPORT.md) | 10 | 10 | 0 | 0 | 0.48304 |
| [OP](../spectrumqa/REPORT.md) | 8 | 5 | 3 | 0 | 0.04286 |
| [OQ](../handbook/REPORT.md) | 12 | 12 | 0 | 0 | 0.25465 |
| [OR](../viewboundary/REPORT.md) | 5 | 4 | 1 | 0 | 0.25718 |
| [OS](../semanticbudget/REPORT.md) | 17 | 15 | 2 | 0 | 0.78454 |
| [OT](../trayproof/REPORT.md) | 6 | 6 | 0 | 0 | 0.12183 |
| [OU](../batchrule/REPORT.md) | 25 | 20 | 5 | 0 | 1.05682 |
| [OV](../leanlayout/REPORT.md) | 21 | 20 | 1 | 0 | 1.68565 |
| [OW](../rankwidth/REPORT.md) | 14 | 14 | 0 | 0 | 0.19898 |
| [OX](../captiontransfer/REPORT.md) | 8 | 7 | 1 | 0 | 0.03549 |
| [OY](../batchlogic/REPORT.md) | 7 | 7 | 0 | 0 | 0.18692 |
| [OZ](../qualitycue/REPORT.md) | 7 | 7 | 0 | 0 | 0.04410 |
| [PA](../referencecodec/REPORT.md) | 9 | 9 | 0 | 0 | 0.11998 |
| [PB](../batchname/REPORT.md) | 9 | 8 | 1 | 0 | 0.21281 |
| [PC](../layerbudget/REPORT.md) | 24 | 24 | 0 | 0 | 0.82302 |
| [PD](../contextinteraction/REPORT.md) | 5 | 5 | 0 | 0 | 0.00000 |
| [PE](../normalside/REPORT.md) | 8 | 8 | 0 | 0 | 0.04059 |
| [PF](../attributelearn/REPORT.md) | 29 | 29 | 0 | 0 | 0.46755 |
| [PG](../extentqa/REPORT.md) | 9 | 9 | 0 | 0 | 0.22141 |
| [PH](../llavadepth/REPORT.md) | 9 | 9 | 0 | 0 | 0.35232 |
| [PI](../extentmass/REPORT.md) | 12 | 12 | 0 | 0 | 0.56073 |
| [PJ](../reporttime/REPORT.md) | 11 | 10 | 1 | 0 | 0.18152 |
| [PK](../phrasebox/REPORT.md) | 6 | 5 | 1 | 0 | 0.24236 |
| [PL](../traceqa/REPORT.md) | 11 | 11 | 0 | 0 | 0.22299 |
| [PM](../reportbank/REPORT.md) | 9 | 8 | 1 | 0 | 0.40900 |
| [PN](../priordraft/REPORT.md) | 7 | 7 | 0 | 0 | 0.08605 |
| [PO](../headphase/REPORT.md) | 5 | 4 | 1 | 0 | 0.09992 |
| [PP](../batchisolate/REPORT.md) | 6 | 6 | 0 | 0 | 0.20839 |
| [PQ](../effectqa/REPORT.md) | 4 | 4 | 0 | 0 | 0.09969 |
| [PR](../codifference/REPORT.md) | 3 | 3 | 0 | 0 | 0.18191 |
| [PS](../latejoin/REPORT.md) | 15 | 14 | 1 | 0 | 0.48201 |
| [PT](../framecheck/REPORT.md) | 5 | 4 | 1 | 0 | 0.25294 |
| [PU](../latecost/REPORT.md) | 12 | 12 | 0 | 0 | 0.22132 |
| [PV](../composefields/REPORT.md) | 3 | 3 | 0 | 0 | 0.18239 |
| [PW](../absentchoice/REPORT.md) | 4 | 4 | 0 | 0 | 0.28179 |
| [PX](../latejoin/RELAY.md) | 8 | 8 | 0 | 0 | 0.25372 |
| [PY](../gaugeqa/REPORT.md) | 5 | 5 | 0 | 0 | 0.07121 |
| [PZ](../claimkey/REPORT.md) | 11 | 11 | 0 | 0 | 0.47789 |
| [RA](../choiceconfidence/REPORT.md) | 1 | 1 | 0 | 0 | 0.00000 |
| [RB](../valuebind/REPORT.md) | 8 | 7 | 1 | 0 | 0.09971 |
| [RC](../lightroute/REPORT.md) | 9 | 9 | 0 | 0 | 0.17688 |
| [RD](../traybalance/REPORT.md) | 4 | 4 | 0 | 0 | 0.05881 |
| [RE](../retakeupdate/REPORT.md) | 5 | 5 | 0 | 0 | 0.07464 |
| [RF](../referral/REPORT.md) | 21 | 20 | 1 | 0 | 1.35568 |
| [RG](../askfield/REPORT.md) | 4 | 4 | 0 | 0 | 0.11088 |
| [RH](../fixtureframe/REPORT.md) | 6 | 6 | 0 | 0 | 0.17084 |
| [RI](../claimkey/REPORT.md) | 1 | 1 | 0 | 0 | 0.00000 |
| [RJ](../juicerule/REPORT.md) | 8 | 7 | 1 | 0 | 0.15449 |
| [RK](../languageshift/REPORT.md) | 8 | 8 | 0 | 0 | 0.15161 |
| [RL](../localresponse/REPORT.md) | 4 | 4 | 0 | 0 | 0.08716 |
