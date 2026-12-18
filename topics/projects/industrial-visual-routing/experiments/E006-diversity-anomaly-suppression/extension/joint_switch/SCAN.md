# P55 分支来源和执行

仅 CPU。两套规则都不读取答案或标注作路由。分别从 P53、P52 的 127、128 个动作中按[已列编号](PLAN.md)取出 16 个。按原产品、校准与测试顺序逐图比对两组重合分数与 P47 原始分数，按位一致才组装新矩阵。P52、P53 的 16,399 张图上比较风险列、两种 CP 及八个 CP31 判定，连同 P47 的原始实值风险校验所有 45 个门。每个位置独立重做产品正常校准与压力筛选，保留精确分数及 1/8 等分归并。

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/joint_switch"
control=../operations/control.py
"$PY" -B -u "$control" run test_js.py
"$PY" -B -u "$control" run test_js.py --example
"$PY" -B -u "$control" run js_run.py seal
"$PY" -B -u "$control" run js_run.py run --workers 10
"$PY" -B -u "$control" run js_run.py run --workers 10 --verify
~~~

gpu41，长任务在 tmux 中。执行记录由 `$R/control/joint-switch-id` 指向 `$R/runs`。以本轮协议和签名识别 P47 原生循环打印的记录。`js_run.open_grid()` 返回签收路径、回执及坐标，`js_run.read(grid,(risk,0,8))` 读取每片 92,160 处。`line = 16×低侧序号 + 高侧序号`，均在新动作清单中从零起。平铺坐标 `(256×u + line)×45 + state`。`change` 段首对应 `decisions` 低 24 位和 `conditions` 原生条件，完整点另列 `u/line/state`。历史比较各有 32 个方向，四条共用方向在两组中都保留。
