# P58 连续集中度门的原生扫描

[Tier 3 方案](PLAN.md)扫描三库校准和测试联合出现的 16,397 个有限 CP31 值及正无穷，共 16,398 状态。统一保留输入行的 FP64 值与一次回答的原始 FP64 分数。主风险和原始门限在扫描前应用，`Concentration` 列存原始 CP31。`u=0` 是恒真掩码。实际的集中度门由 `state` 取轴值。每个位置仅当 CP31 达到轴值时使用 `upper`，否则使用 `low`。两列按各自低侧和高侧门预选答案。

方向 `line=(risk_id*3+up_id)*6+kind_id`，依次为主风险、上档和规则。方向表给出 `signal,t,up_id,kind` 与前缀 `k,h`。规则顺序为 linked、low_fixed、high_fixed、LR、FO、reverse。平铺索引是 `16398*line+state`，`change` 为分段起点，`decisions` 的低 24 位和 `conditions` 的十位记录原样决策与压力条件。完整位置按照 `u,line,state` 定位。

P53 旧门投影至该 CP31 轴中第一个大于等于门值的状态，并检查原图和签收掩码上的谓词一致。固定高侧 FR 时核低侧中央门、固定 LR、固定 FO 与八个旧高侧门的组合。另外核低侧正反同门的 0.40 与中央门，以及高侧中央门与四个 P53 低侧 CP31 门的组合。每一对检查三库决策、完整支持、原样、余量和单删。

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/linked_concentration"
control=../operations/control.py
"$PY" -B -u "$control" run test_lk.py
"$PY" -B -u "$control" run test_lk.py --example
"$PY" -B -u "$control" run lk_run.py seal
"$PY" -B -u "$control" run lk_run.py run --workers 1
"$PY" -B -u "$control" run lk_run.py run --workers 1 --verify
~~~

gpu41 CPU，长任务使用 tmux。`lk_run.open_grid()` 返回目录、签收与轴，`lk_run.read(grid, ('Concentration', 0, 1))` 按签收读取单片。原生运行目录由 `$R/control/linked-concentration-id` 指向 `$R/runs`。复用 P47 原生循环，日志按运行目录与签名识别 P58。
