# P25 数据与复核入口

[设计](PLAN.md) · [选择器](SELECTORS.md) · [调度与签收](RUNNER.md) · [指标和数组](MEASURES.md) · [静态](STATIC.md) · [回答支持](SUPPORT.md) · [切换](SWITCH.md) · [代表点](WITNESS.md)

## 锁定与异常记录

三套独立签名绑定了实际数据映射、代码和设计。以下命令用于原机只读复验。在独立工作树的 E006 下加载 `runtime.sh`。正式运行的文档在封存前写成，旧文中“待运行”保留当时的状态。本页和结果页记录最终状态。

| 签收对象 | SHA-256 |
|---|---|
| 生产 | `810e1da05b0cebb0d5ae6009e12478a8c5c2f98f9c9ac91ad1b72c6afc537d88` |
| 静态评估 | `067c680e272bbdec5d0321fc4873d5f814947cb183625a9d118039851dee87b5` |
| 五信号切换 | `2acc8825f4e2e1c80c2dc0eeb078f4cd3d2233e42bab4bdb4baef2e84f0ee8f8` |

- 生产总计 508 个正式分片。VisA 校准第 0002 片首次进程在加载权重前，用非阻塞锁核实前序释放时与其他读回相遇，启动失败。暂停期 KSDD2 提交被挡在登记前。按原指纹重新检查，放行同一分片，随后原顺序继续。失败回执与最终成功都计入资源账。样本、选序和阈值口径未变。
- `process-01` 在正常库签收日志已被接管时退出。`process-02` 保留上述暂停，`process-03` 接续。旧的等候式读回 `readback-01` 在运行复验前退出，`readback-02` 已复核 smoke 和开发，在同一次锁竞争下中断。`readback-03` 从正常库开始错时复验。细节在 `$R/extension/residual_scale/*.reason`、`retry-cal-02-01.log`、各同名 `.log` 和 `.rc`，以及 `fleet/failed/`、`fleet/completed/`。
- [并行读回](../operations/parallel_rows.py)校验原签收程序的 SHA-256，分片独立检查，每行调用原验证函数，仍由原主程序按序组装。CPU 签收用至多 20 个工作进程，二次复验用至多 12 个。封存选择器、信号轴和指标实现保持原样。
- 三库静态汇总首次在写表前复核前序时返回失败。当时测试复验与支持表同在读回，代码用非阻塞独占锁，路径与首次暂停相同。错时原样执行 `check`、`summary`、`verify-summary`，三者均通过。保留 `summary-01.reason`、两次日志和退出码。没有跳过前序核查。

## 复验命令

在 gpu41 的 tmux 内运行长命令。此处只读签收，不调用训练或推理。请依次执行，避免多份前序释放检查争用同一把锁。

~~~bash
source ./runtime.sh
export RS="$E6/extension/residual_scale"
export PYTHONPATH="$R/expert/isolated:$E6/extension:$RS:$PYTHONPATH"
cd "$RS"
control=../operations/control.py
"$PY" -B -u "$control" run rs_assess.py check
"$PY" -B -u "$control" run rs_switch.py check
for phase in smoke dev normal cal test
do
    case "$phase" in
        smoke|dev) sets=KSDD2 ;;
        normal) sets=all ;;
        *) sets='VisA MVTec KSDD2' ;;
    esac
    for ds in $sets
    do
        "$PY" -B -u "$control" run ../operations/parallel_rows.py P25 12 verify "$phase" "$ds"
        if test "$phase" != smoke
        then
            "$PY" -B -u "$control" run rs_support.py "$phase" "$ds" --verify
        fi
    done
done
for ds in VisA MVTec KSDD2
do
    "$PY" -B -u "$control" run rs_assess.py verify "$ds" --workers 6
    "$PY" -B -u "$control" run rs_assess.py audit "$ds"
    "$TP" -B -u ../gpu_reports/export_assess.py P25 "$ds" --verify
done
"$PY" -B -u "$control" run rs_assess.py verify-summary
"$PY" -B -u -m extension.residual_scale.rs_curves --verify
"$TP" -B -u rs_digest.py --verify
"$PY" -B -u "$control" run rs_switch.py score --workers 10 --verify
"$PY" -B -u "$control" run rs_switch.py report --verify
"$PY" -B -u rs_witness.py --verify
"$TP" -B -u rs_crosscheck.py --verify
~~~

轻量测试分别见 `test_rs_routes.py`、`test_rs_runner.py`、`test_rs_assess.py`、`test_rs_support.py`、`test_rs_curves.py`、`test_rs_switch.py` 和 `test_rs_witness.py`。正式证据位于 `$R/runs/<Run ID>/` 与 `$R/extension/residual_scale/`，导出日志在 `$R/extension/gpu_reports/P25-*.log`。运行 ID 由 `$R/control/residual-scale-*-id` 定位。E005 原件只读。
