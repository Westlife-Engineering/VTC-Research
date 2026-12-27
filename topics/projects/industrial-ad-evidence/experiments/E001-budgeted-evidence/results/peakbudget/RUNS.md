# DINO66 · 运行及局部审计

[报告](REPORT.md) · [设计](TREE.md) · [代码与表义](../../peakbudget/README.md) · [D50 原数据](../runs/20261227T033109Z-gpu39-2a8e9a0e8eb14fc4934e73368faca9de.json) · [D57d 对照](../runs/20261227T041813Z-gpu39-ed4042604bf2462c96101070466cc231.json)

全部运行在 gpu39 经 ./run 单独登记，均为 CPU。各原子任务限 1800 秒。表中记录程序墙钟。原命令、输入父本、源码和执行回执见每条登记。

| 项目 | 状态 | 墙钟秒 |
|---|---|---:|
| [DINO66a-input](../runs/20261227T043450Z-gpu39-65d1ef85294a4bb6957bc7a95144b869.json) | passed | 9.24 |
| [DINO66a-fit](../runs/20261227T043533Z-gpu39-1187391d512141d29acc540fc1ceb718.json) | failed | 5.22 |
| [DINO66a-fit-r1](../runs/20261227T043551Z-gpu39-493ad80c3cb04cf08dc4daa2b0093795.json) | passed | 23.99 |
| [DINO66a-verifyfit](../runs/20261227T043628Z-gpu39-01526c114073443d93bc4994b230ea50.json) | passed | 5.71 |
| [DINO66a-space](../runs/20261227T043707Z-gpu39-818f8c256b3649f1baaa2ea248fdded5.json) | passed | 7.56 |
| [DINO66a-score](../runs/20261227T043733Z-gpu39-9df026af8cd342f9bf0320382563972e.json) | passed | 15.58 |
| [DINO66a-audit](../runs/20261227T043900Z-gpu39-f9806bffa43d4309a712c500a8191c3f.json) | passed | 11.95 |
| [DINO66c-fit](../runs/20261227T044002Z-gpu39-f868a76f3d0642389fe66a46450db126.json) | passed | 24.90 |
| [DINO66c-score](../runs/20261227T044111Z-gpu39-0f4d8655fc3644dd9b5cb591be83c4f6.json) | passed | 11.33 |
| [DINO66c-fit-exact](../runs/20261227T044154Z-gpu39-7647f996f3c34fd897982d2dc965a295.json) | passed | 24.03 |
| [DINO66c-score-exact](../runs/20261227T044236Z-gpu39-70374d9639cc4efda2593e49a2f894b0.json) | passed | 11.30 |
| [DINO66b-fit](../runs/20261227T044357Z-gpu39-b1b1423e0e534cf6aa97ab8e4d4b88ef.json) | passed | 7.63 |
| [DINO66b-score](../runs/20261227T044513Z-gpu39-3f2d579b95b24b26b745cd4f95a4c8ed.json) | passed | 8.85 |
| [DINO66b-check](../runs/20261227T044627Z-gpu39-af718afa776f44f09af4624bf37995a2.json) | passed | 4.29 |
| [DINO66c-radial](../runs/20261227T044806Z-gpu39-64e71cdd51f64e10881a8bacc46b7720.json) | passed | 1.66 |
| [DINO66c-radialscore](../runs/20261227T044818Z-gpu39-762c432bb1c94436ac312cc749290288.json) | passed | 6.89 |
| [DINO66c-radial-r1](../runs/20261227T044842Z-gpu39-379d3e01fa57484b8b6cb217c9fe9793.json) | passed | 1.61 |
| [DINO66c-radialscore-r1](../runs/20261227T044859Z-gpu39-1d99f00c1c61488ea672ac6f3db478f5.json) | passed | 7.63 |

- 初次拟合在第二套库未通过求解器状态和梯度联合断言。无评分。fit-r1 保留原失败父，换牛顿法后 144 个模型梯度独立复核的最大绝对值为 9.80×10⁻⁸。与首库已算出的参数最大差 5.58×10⁻⁷，概率最大差 2.39×10⁻⁷，分配相同。
- a 评分核 224 组固定和原有动作，独立审计核 3072 个分组决策。组内工件身份和八库顺序固定。空间头只在其余五品 T16 上拟合。阶段性结果不读取其他支线的标注作为训练数据。
- c 首次浮点归约导致仅排名的恒量受微小舍入扰动。精确平局处理改变了八库逐件累计 1251 票和批次定额累计 1794 票。受影响的头只作平局对照。正式 c 表来自 score-exact，主头和其他臂逐票不变。
- c 径向扩展初次把全部输入分数放进逐件门槛，撤销初版逐件结果。radial-r1、radialscore-r1 保留原记录，门槛恢复为仅前 16 件训练正常。重跑时独立核对三套方法 288 个半组的所有逐件门和定额径向分配，后者与初版一致。正式径向表只来自重跑。
- b 复现原 D43d 的 192 项数字。独立核对 144 组回归系数，最大差 3.17×10⁻¹⁵。另核 9,936 项报警与联合结果。实际同一抽样下救回和丢失只用第二次审计的双侧计数。
- 所有仓内结果表保持原文件名，按各自通过任务的 artifacts.json 核 SHA256。逐件预测、候选门槛、每品每套表和完整中间文件保留在运行目录中。
