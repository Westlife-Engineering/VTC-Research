# DScale5 选步与复查

2026-12-28 · gpu41 · Tier 3 CPU 检查。按[预注册比较](LARGE-EVAL.md)实现[评测入口](../lt/large_probe.py)和[选步与复查](../lt/large_choice.py)。训练链见[分叉记录](LARGE-FORK.md)。本次验收仅覆盖代码、预注册摘要和合成测试。真实训练链审计、评测和评分仍为 `unverified`。

## 选步与复查隔离

- 每种网络的三条轨迹共享同一 DScale3-new 第 672 步。复用该步原选步预测，逐项核对 DScale3 选步收据、来源表、训练存档 SHA-256、模型摘要和交叉熵。选步无需 DScale3 复查作业或复查预测。查找运行目录时只按派发索引中的请求标签匹配。
- 每条轨迹另评 768、864、960、1,056、1,152 步，共 30 个新配置。用 a6_select 的 576 件选步，另回放 warm 前 192 件。每件独立三问，重算候选交叉熵后先按件内、再按工件取均值，最小者入选，同分取早。核对第一正常参考、Global / DIV / Pool 循环、16 个参考视觉token 和 64 个待检视觉token、三个问题的实际首符号与位置。回放输入另与原训练输入核对。
- 选步必须核完六条完整训练链。允许从已登记为 incomplete 的前序分片读取正式候选，拒绝仅供恢复的中断点。按训练链记录逐步核对候选所属分片、输入、参数状态、累计曝光与父权重。
- `large_choices.json` 的 `required` 为去重后的完整复查名单，`evaluations` 是新复查作业标签到存档摘要的映射。新作业只含每分叉的 1,056、1,152 和所选步中未复用者，共 12 至 18 条。两种网络各自复用 DScale3-new 第 672 步一次。复查汇总先从选步原始证据重算完整收据，完全一致后读取 a6_recheck。其他 DScale3 步和 A6 的预测均不参与。
- `comparisons.csv` 的主读数取 `policy=1056, contrast=newnormal_minus_camera, metric=ce, subset=all`。差值按后项读数减前项读数，`interaction` 为 Transformer-320 的臂间差减 MLP-512 的臂间差。按 24 个产品配对重抽 2,000 次，种子 20261228，报告 2.5% 与 97.5% 分位点。AUROC 以可见件为正，分数为 Yes 减 No 的候选 logits，相同分数计半胜，按抽中产品的重数重新加权所有正负对。正常与不可见件的告警升高表示误报增加。重复使用的开发面板不作独立检验。
- `grid.csv` 和 `decisions.csv` 分别列 36 行与 6 行。`training.csv` 为固定 192 件回放，`exposure.csv` 列父代和新增训练步耗时、累计工件及图片等。`branches.json` 记录训练链，`sources.csv` 追溯到评测运行和证据，`cost.csv` 列评测进程成本和缓存，`metrics.csv` 列实际三问、属性、告警、分题交叉熵等。各阶段 `summary.json` 锁定输出摘要和代码版本。

## 接口

`lt.large_probe.plan(stage, arch, arm, step)` 返回单个待派发配置。补充 `init` 为该候选所在训练分片的绝对存档路径，`parents` 含该分片的运行编号。复查再填 `fit_choice` 为已核验收据的绝对路径和 `fit_choice_sha256` 为该文件摘要。通过 `lt.large_choice.audit_receipt(path)["evaluations"]` 取得新复查名单。

下面是真实汇总命令模板，状态为 `unverified`。SCALE_CHOICE 指向 DScale3 选步目录内的 scale_choices.json，SELECT_DIR 和 RECHECK_DIR 分别为 $LT_ROOT/scores 下尚不存在的直接子目录。两条命令分阶段使用，第二条须等复查名单中的评测全部登记后执行。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' TMPDIR="$LT_ROOT/tmp"
run_large_choice() { taskset -c 40-43 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 1450 "$LT_PY" -B "$@"; }
run_large_choice -m lt.large_choice --scale "$SCALE_CHOICE" --out "$SELECT_DIR"
run_large_choice -m lt.large_choice --scale "$SCALE_CHOICE" --out "$RECHECK_DIR" --recheck "$SELECT_DIR/large_choices.json"
```

## 合成验收

**local-measurement**　基线 `67c791f3f5a24d0a0986d26682d841d947ef2040` 加工作树，CPU 40–43。上面相同环境与函数下执行以下命令。证据目录为 `$LT_ROOT/scores/large-choice-5b5b85b9-983e-48f3-b036-d859420de42c`。复测时另建新目录。

```bash
dest="$LT_ROOT/scores/large-choice-$(cat /proc/sys/kernel/random/uuid)"
mkdir "$dest"
sha256sum lt/large_{probe,choice}.py tests/test_large_{probe,choice}.py records/LARGE-EVAL.md > "$dest/sha256.txt"
run_large_choice -m unittest discover -s tests -p 'test_large_[pc]*.py' -v 2>&1 | tee "$dest/tests.log"
run_large_choice -c 'from lt.large_probe import prereg,plan,STEPS,NETS,ARMS; prereg(); print(len({plan("select",a,m,t)["label"] for a in NETS for m in ARMS for t in STEPS[1:]}),"jobs, lock verified")' 2>&1 | tee "$dest/preflight.log"
```

[评测测试](../tests/test_large_probe.py)与[选步测试](../tests/test_large_choice.py)共 11 项通过。覆盖分片与错配拒绝、同分取早、复查隔离、原选步缓存与权重、首参考及路由、差中差符号、AUROC 逐对核验和 576 件合成面板的 2,000 次重抽。预检验证 30 个不同选步标签和预注册摘要。自查，未经独立复审。未启动 GPU，未读真实复查预测。

| 文件 | SHA-256 |
|---|---|
| sha256.txt | `57a99e96aab0345d5eee940b65dd58b30470a1b150f10098f2afa7b385b1e676` |
| tests.log | `8846a435503426e52288a1776c7fdc9c89442cd4eac7a4543858f5ae667396ce` |
| preflight.log | `2d6d3c2098157ed78245888acc2ea55f3763dd4e8ecc78ae564af686753fb357` |
