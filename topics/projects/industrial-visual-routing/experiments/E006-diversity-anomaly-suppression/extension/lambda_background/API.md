# P29d　证据与复验

Tier 3。执行目录是 E006，先 `source runtime.sh` 再进入 `extension/lambda_background`。用 `$PY` 的 Python 3.10 环境和同一已签收存储，CPU 运行。下列初始化命令在已有库上以复验模式运行。复验命令中的 `--verify` 要求现有证据逐字节一致。空白副本须先按 P29b、P29c 的依赖顺序建立父库，在新运行目录逐项去掉 `--verify` 生成，再复验。每个目录只注册一次。图形库只在最后一个进程加载。

```bash
cd "$E6/extension/lambda_background"
for test in test_lb.py test_lb_effects.py test_lb_stats.py
do
  "$PY" -B ../operations/control.py run "$test"
done
"$PY" -B ../operations/control.py run lb_run.py profile --verify
"$PY" -B ../operations/control.py run lb_run.py VisA --workers 8 --verify
"$PY" -B ../operations/control.py run lb_run.py MVTec --workers 5 --verify
"$PY" -B ../operations/control.py run lb_run.py KSDD2 --workers 3 --verify
"$PY" -B ../operations/control.py run lb_effects.py --verify
"$PY" -B ../operations/control.py run lb_stats.py --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B charts.py --verify
```

## 顺序及结构

- [配置 · gpu41](results/README.md#f1886)的 case 从 LB00001 起，CSV 数据行按 1 起算，替换、旧映射与矩阵列索引从 0 起算。每个 [切法](results/gates.csv)内按 L、U、B 的笛卡尔积排列。三位 λ 分别用于低风险、集中高风险和分散高风险。背景 ZO、FO、FR、LO、LR 依次为关闭、固定 0.1 配原 C、固定配秩 C、线性终点 0.2 配原 C、线性配秩 C。λ4 关闭抑制复用既有十近邻臂 `D1_neighbors_10`。
- `$R/extension/lambda_background/accepted.json` 绑定方法和 `paths.npz`。四条分配在 `branches` 中取 0/1/2，`stops` 是按库再按校准与测试排列的分界。每库选 `$R/runs/$(cat "$R/control/lambda-background-raw-$d-id")` 的 `accepted.json` 与 `readout.npz`，或将 raw 改成 paired 取重抽。前三组资料均固定来源哈希。每库原始矩阵保留最前 24 个参照及 12,825 个不同分数列，共 12,849 列。`slots` 将名义位置映射到真实分数列，按校准和测试每张原始 FP64 完全相同才合并。`quality` 列顺序为微小检出、误报、总检出、含等号的微小检出与误报、严格归并微小检出与误报、AUROC、AP、等 5% 微小召回、归并后的对应三个排名量。`products` 及 `omissions` 保留按产品与剔除一产品的读数。
- 重抽在 `batches/00000` 开始，每批至多 192 列，`draws.npy` 为六读数 × 2,001 × 列。读数为微小检出、误报、总检出、AUROC、AP、等 5% 微小召回，原样在第 0 行。1 至 2,000 的正常校准组和测试组按既定组级规则重新抽取，种子 42。只在同一库内比较同一次重抽，三库最小值取各库统计量中最小者。
- `$R/extension/lambda_background/effects` 包括替换后的阈值读数，顺序和情形见该层 `accepted.json`。同一位置的 U 可替成 λ8、λ2 或 B，`all_B` 始终是 (L,B,B)，`all_U` 是 (L,U,U)，`replace_U` 与 `replace_B` 分别是 (L,L,B) 与 (L,U,L)。另列只选 L/U/B 之一，以及两高端互换。`all_simpler_point_win` 覆盖前七个简化，交换单独记录。
- [全部表](results/statistics/)的每个逻辑表从无编号 CSV 开始，再接同名前缀的 `-002` 及以后分片。[overview · gpu41](results/README.md#f2133) 联结全部读数和胜出位。位图用十六进制，位 i 对应 `statistics/accepted.json` 的 `reference_bit_order` 第 i 项。原读数、归并后严格及含等号报警配两种 AUROC 和两种 AP，共 12 种读法。分库 `scores`、`control_readings`、`omit_product`、`structure`、`main_products`、`main` 及 `substitutions` 详列各项。主比较汇总按 L/U/B 的 β 与 C 背景是否一致分 common 和 mixed，另按门限分组。`joint_pass` 的 8 项判据见 [实现](lb_stats.py) 的 `main_group_rows`。涉及 β0 时 C 不可辨认，切换到使用秩 C 的情况作为组合变化单列。

## 签收

协议 `5cefef3e8cc5d5d73dfb3c73cad92c1bfaeebebcd902ed29c4825604191101b1`。`$R/extension/lambda_background/statistics/accepted.json` 的 SHA-256 为 `c3efc61d45c50c1f03dea1f235a7b7fc6fd0a359ba33e6129b43ba3839d5d681`，含 254 张表的行数与哈希。日志及返回码位于同一轮的 `profile-02`、`paired-库名-01`、`effects-01`、`stats-02`、`plots-01`。首次配置检查在推理前因零抑制别名未映射失败，改读项目正式配置表。首次统计在发布前发现回执格式变化，中止后用同一批重抽数据重启。两次记录均保留，成功轮的 108 个旧配置分数、阈值、逐次六读数、产品表和新表均重算通过。
