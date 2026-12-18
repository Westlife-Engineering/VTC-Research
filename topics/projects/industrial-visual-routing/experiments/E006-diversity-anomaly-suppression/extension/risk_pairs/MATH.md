# P15b 风险分档图对拆解

沿用 [P15 共同中心](../equal_support/MATH.md#逐图构造) 的 19 个固定端点。对同一产品，每张图的端点按各图概率独立抽取。$m=(1/19,\ldots,1/19)$，图 $i$ 的两侧概率为 $p_i^+=m+d_i$ 与 $p_i^-=m-d_i$。以原精度 FP64 分数比较同一正负图对。令正图 $i$、负图 $j$ 的胜率矩阵为

$$
W_{ij,ab}=\mathbf{1}[s_{ia}>s_{jb}]+\tfrac12\mathbf{1}[s_{ia}=s_{jb}].
$$

给定端点选择分布 $u_i,v_j$ 时，这一图对的期望胜率为 $u_i^\top W_{ij}v_j$。单产品全体 AUROC 是这些胜率在 $N=n_+n_-$ 个正负图对上的平均。

## 路径与分母

每个分层单元 $(r,s)$ 的行表示正图风险档，列表示负图风险档，两轴均按低、高排列。令 $N_{rs}=n_{+,r}n_{-,s}$，$V_{rs}$ 是该单元的期望胜数之和。条件 AUROC 为 $V_{rs}/N_{rs}$，对全产品 AUROC 的贡献为 $V_{rs}/N$。同一路径的四个贡献相加得到全产品 AUROC。

| 路径 | 低风险分布 | 高风险分布 |
| --- | --- | --- |
| `center` | $m$ | $m$ |
| `static_plus` | $p^+$ | $p^+$ |
| `static_minus` | $p^-$ | $p^-$ |
| `forward` | $p^-$ | $p^+$ |
| `reverse` | $p^+$ | $p^-$ |
| `high_plus` | $m$ | $p^+$ |
| `high_minus` | $m$ | $p^-$ |
| `low_plus` | $p^+$ | $m$ |
| `low_minus` | $p^-$ | $m$ |

高风险单侧差 $\Delta_H$ 是 `high_plus` 减 `high_minus`，低风险单侧差 $\Delta_L$ 是 `low_plus` 减 `low_minus`。每项可按条件 AUROC 或全产品贡献表达，比较时各项使用同一分母。空单元的条件值记为 `NaN`。有跨类图对时，空单元对全产品的贡献为零。整个产品缺少一个标签类别时，$N=0$，所有 AUROC 和全产品贡献均为 `NaN`。

## 成对恒等式

令 $h_i$ 为图 $i$ 的高风险指示，$\ell_i=1-h_i$。任意指定侧的对称切换均将两图分布从 $(m-a_i d_i,m-a_j d_j)$ 切换为 $(m+a_i d_i,m+a_j d_j)$，其期望胜率差为

$$
2a_i d_i^\top W_{ij}m+2a_jm^\top W_{ij}d_j.
$$

二次项 $a_i a_jd_i^\top W_{ij}d_j$ 在两侧相减时抵消。取 $a=h,\ell$ 分别得到高、低风险单侧差，取 $a=1$ 得到静态多减少等于 $\Delta_H+\Delta_L$，取 $a=h-\ell$ 得到正向减反向等于 $\Delta_H-\Delta_L$。恒等式逐图对成立，因而适用于四个风险单元和全产品。实现保留输入的两侧概率，按 P15 的 $10^{-10}$ 绝对容差验证概率归一与均匀中心，数值恒等式保留输入中心残差和 FP64 舍入误差。

## 风险置换与接口

在各图分数和选择概率固定时，可对每图计算其单侧切换对全产品 AUROC 的贡献。若图 $i$ 是正图，贡献为 $c_i=N^{-1}\sum_{j:y_j=0}(p_i^+-p_i^-)^\top W_{ij}m$。若图 $j$ 是负图，贡献为 $c_j=N^{-1}\sum_{i:y_i=1}m^\top W_{ij}(p_j^+-p_j^-)$。其他图保持中心时，各贡献可按风险布尔掩码相加，分别得到 $\Delta_H$ 与 $\Delta_L$。图对两端同档时，两端的一阶项都计入该档。置换抽样的单位、同频组、随机种子与多重检验由调用方固定，同一产品的风险掩码可同时用于多组概率法则。

`ProductAUROC(scores, y)` 接收有限 FP64 分数 `(images, 19)` 和布尔标签，恢复原分数同分块并预计算每个端点与对立标签在均匀中心下的胜数。`law = product.law(plus, minus)` 接收同形的选择概率，将每图贡献保存在 `law.image_delta`。`law.decompose(risk)` 计算一个风险分档下的 `pair_count`、每条路径的 `pair_auc`、`contribution`、`total`，以及按 `high`、`low` 键索引的 `single_sided_delta` 和 `single_sided_contribution`。`total_pair_count` 保存全产品分母。

`law.contributions(risk_masks)` 按最后一个维度返回 `[高风险贡献, 低风险贡献]`，`risk_masks` 可以为 `(images,)` 或 `(draws, images)`。批量调用 `risk_contributions(risk_masks, image_delta)` 可将多条概率法则的图级贡献叠成 `(images, laws)`，返回 `(draws, laws, 2)` 或 `(laws, 2)`。此处数组长度均按产品图像顺序对齐。

分数只分箱一次。观察分档通过同分块内的选择概率质量和带半同分的前缀和计算胜数。每次分档为每图贡献的线性求和，置换步骤无需枚举正负图对或再次计算端点胜率。若按 P15 计算宏 AUROC，从具备该指标的每个产品等权平均其全产品贡献。

## 合成核对

从 E006 目录执行以下检查。

```bash
source runtime.sh
"$PY" -B "$E6/extension/risk_pairs/test_decomposition.py" -v
```

五项测试覆盖全部路径和风险单元的逐图对端点枚举、所有同频小样本分档及 4,095 个抽样掩码的批量归约、确定分数的同分与 FP64 近同分、风险空档与单类别产品，以及概率和零剂量对照。核对仅用合成输入。
