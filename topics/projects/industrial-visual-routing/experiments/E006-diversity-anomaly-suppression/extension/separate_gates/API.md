# P63 整片读数复验

gpu41，CPU。入口从 E006 独立工作树执行。原始和正式验收日志均在 `$R/extension/separate_gates/`，每一步以 tmux 运行。下列命令为原位复验，不启动新实验。

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/separate_gates"
c=../operations/control.py
"$PY" -B -u "$c" run test_sg.py
"$PY" -B -u "$c" run sg_dispatch.py seal --verify
for d in VisA MVTec KSDD2; do
    "$PY" -B -u "$c" run sg_dispatch.py "$d" --verify
done
"$PY" -B -u "$c" run sg_report.py --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B -u sg_chart.py --verify
~~~

- 首次 `sg_run.py seal` 写出只读协议后，回读 JSON 时数组与内存 tuple 比较失败，三库下游等待退出。保留原文件。在同进程调用 `sg_dispatch.py seal --verify` 前将记录按原 encode 函数规范为 JSON 列表，断言规范化前后 digest 恒等。原样和逐次重抽算法不变。见 `seal-01.log`、`seal-02.log` 和 `study-<库>-02.log`。三库正式运行去掉 `--verify`，随后均已复验。协议 `a433cb91ec3358caff78e5ff4a1b9e96852642ba4dc3f611b41d7e653186e487`，汇总 `ac924d5de8606407473f9341bd94b34f005c9d4e8f9a3b08e2b7fe957f7d757d`。
- [全轴映射](results/axis.csv) 按首个不小于给定门的 FP64 断点取状态，原 P58 序号 5394…6359。覆盖区间两端，最后一个状态只在计划范围内解释。目录由 `$R/control/separate-gates-<库>-id` 指向 `$R/runs/` 的相应记录，内有 00 或 01，再按 none、low、high、both 分层。后面三种只改 MVTec，其他库共用 none。
- [读取器](sg_run.py) 在程序中使用 `import sg_run as run`，执行 `run.s.lk_index.install()`，然后 `rec,a=run.read(dataset,g,run.check(),mode)`。g=0 为 TM0190，g=1 为 TM0177。对于低侧门 i、高侧门 j 的两个局部序号，压缩坐标为 `r=a['low_map'][i]`、`c=a['high_map'][j]`。在 `main[r,c]`，八列依次为微小、误报、AUROC、AP、主原样、公共原样、主胜次、公共胜次。主库仅用前三个性能量，KSDD2 仅用 AP。`bits[r,c]` 先主后公共，每行 250 字节、大端位序。`product_ids[p,r,c]` 在 `codesNN` 取该产品校准后接测试的逐图分数编码。`p58_position` 是三条重叠路线的历史完整点编号。所有统计量、失败和原始分数都有原始对应关系。
- [重算](sg_report.py) 对每库、每风险在原矩形内分别取两侧实际到达的坐标集合，取两者的直积。两映射只依赖各自的门，因此正好覆盖该库原矩形映射到的全部位置。按数据集对位图先跨坐标、再跨风险按位与。每库计位后再取最小。全网格重新展开核算原样和逐点过半分母、最低和最高值。恢复低侧或高侧时，对每个产品所有受影响的原始码本和目标分数逐图核回。
