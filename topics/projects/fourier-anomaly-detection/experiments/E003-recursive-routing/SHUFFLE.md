# R01s 产品内风险置换

[计划 §2](PLAN.md) · [R01 预设](records/R01.md) · [准备程序](shuffle_risk.py) · [合成测试](test_shuffle_risk.py)

2026-12-26 · gpu41 · Tier 3。下列规则为 workspace-inference。准备只用 CPU，生产入口仅接受通过验收的 R01。R01s 属于离线错配对照。整层图像的风险同时可用，无法据此估算在线时延。

## 只改变风险的图像归属

按数据库、产品、角色分别建层，只接收开发 A 和独立正常校准。输入为样本 ID、数据库、产品、角色和风险。ID 只用于排序和取回，程序不解析路径中的语义。标签、微小分层、掩码、报警结果与语言模型分数均不参与置换。以图为单位分派，同组图继续留在原分区。后续配对推断仍按原组重抽。

1. 对每层按 ID 字符串升序排列。将 `[42, dataset, product, role]` 序列化为无空格、无尾换行的 JSON，非 ASCII 字符使用 JSON 转义。以 SHA-256 摘要按大端无符号整数给出该层的 PCG64 子种子。
2. 调用 [minimal.shuffled_r](minimal.py) 对有序风险向量置换一次。用同种子独立生成来源下标，检查来源 ID 恰好使用一次、输出的每个值都来自该下标、层内风险多重集完全一致。所有层输出的 ID 并集必须等于本次两份清单的全部 ID。
3. 允许不动点及不同图风险相同。每层分别报告原 ID 不变数 `fixed_ids`、换图但同风险数 `tied_unmoved`、实际风险变化数 `changed` 及后者除以全层图数。禁止重抽以提高变化率。保留 ID、来源序列及多重集摘要，逐图分派只写入运行目录。
4. worker 用置换后的 r 运行与 ag 相同的逐步更新选择器和模型读出。置换后的正常校准分重新求阈值。比较对象为同图 ag，固定父阈值与各臂重校准分别解释。单个随机置换只能诊断本次错配的影响。

## 验收链和独立复算

[study.info 和 select_paths](study.py) 核对 R01 回执与预测分片。程序复核父 Run、配置、模型、样本哈希和缓存索引，逐图检查签名、角色、ID、图像身份、臂顺序及完整性。逐个验证缓存文件的 SHA-256、模型、库及 ID 元数据。只提取 FP32 的 a、layer8、layer16、layer24，用 a 单层与四层连续字节分别核对 merger-only 和 P61 的 maps_sha。

正常组来自 R01 所锁定的 certified.json，核对原支持 Run 的 products.json、每产品 verified.json 和 normal.npy。已认证的 normal.npy 第一层是排除整张支持图后的 merger 距离图。以独立排序取每图次大值，保留并列。对待检图的次大值，按 `(2 × 严格较小张数 + 同分张数) / (2 × 支持张数)` 计算 r。以相同分子给支持图打秩，先取分子中位数再除分母，得到固定权重。

逐图要求 ff、fg、af、ag 和 mean 的 original_r 与独立复算值完全相同，前两臂的实际权重取固定值，后三臂取逐图值。核对单分支、步数、预算、最大异常首格、同权重的冻结与更新前两格，以及逐图值恰好等于固定值时相同模式的完整轨迹。这里复核已验收的记录和留一距离图，不重新做视觉检索或语言模型前向。

## 调用约定

通过 study.py 启动，程序读取唯一位置参数 study.json。将以下字段加入 CPU 研究配置，另按 study.py 登记 name、kind、decision 和 reserve_bytes。代码只在自身 Run 下创建 out 目录和两个新文件。

```json
{
  "program": "shuffle_risk.py",
  "parents": ["R01"],
  "pred": ["R01"],
  "samples": ["A", "calibration"],
  "seed": 42,
  "code": ["minimal.py", "test_shuffle_risk.py"],
  "outputs": ["shuffle.json", "summary.json"]
}
```

`study.path_for(tag, "out/shuffle.json")` 核对结果哈希。后续 GPU 配置的 shuffle 和 assets 均登记该文件相对于运行根目录的路径。文件是 ID 到浮点数的映射。summary.json 保存全局及分库分角色变化率、各产品分层和验收信息。

在 E003 目录执行 `CUDA_VISIBLE_DEVICES='' ~/vtc-envs/block-local-official/s2prune/bin/python -B -m unittest -v test_shuffle_risk`，六项 CPU 合成测试通过，包含临时 safetensors、预测顺序与缺项、重复、角色隔离、并列、置换可复现及错配拒绝。真实数据和 GPU 对照待对应 Run 验收。
