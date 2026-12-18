# P46 核对入口

先按[同步抽样](DRAW.md)依次读取 P35、P43 每库位图，随后复验[子集](SUBSETS.md)。所有命令均在 gpu41 的 tmux 下，使用独立 E006 工作树。第一次生产不加 `--verify`。

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/fixed_static"
for stage in P35 P43; do
  for dataset in VisA MVTec KSDD2; do
    "$PY" -B -u ../operations/control.py run fs_draw.py "$stage" "$dataset" --verify
  done
  "$PY" -B -u ../operations/control.py run fs_subsets.py "$stage" --verify
done
"$PY" -B -u ../operations/control.py run fs_explain.py --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B -u fs_charts.py --verify
~~~

签收目录 `$R/extension/fixed_static`。`draw-<轮>-<库>-01.log`、`subsets-<轮>-01.log` 对应两份原始交集与 64 种子集。首版 `explain-01.log` 在复用 P43 公共函数前未初始化模块搜索路径，引发 `mp_shared` 导入错误。固定两份历史模块的装载次序，`explain-02.log` 按原输入重新生成。初版绘图预览不兼容现用的坐标字号参数，修复后第二版预览及正式 `plots-01.log` 使用同一制图脚本。`explain.json` 汇总签名 `6729841d616bdf137284695d197a2d378299799cf8a2b4ecf2016aad97f8b0ee`，含所有非空 CSV 的 SHA-256 及依赖签收。

- `*_subsets.csv` 的 `sample=all` 是各来源全集。位掩码 1、2、4、8、16、32 分别要求额外胜 X_RO_2_LR、X_RO_2_FO、X_OO_8_FR、X_OO_8_FO、A5_side_3、A5_side_5。0 为原 24 项。63 为全部。各子集以相同的候选与重抽计算，`complete_*` 同时要求额外原样与同抽过半。`_strong` 仅指原 24 项的加强单删余量。
- `*_pair_changes.csv` 在校准和测试两道选路位图相同的条件下做 RGD093 减 RGD341，`dataset=min` 对三库最低次数做差。`gate=own` 要求胜过候选自己的三支，`gate=common` 则两者共享基准。
- `*_facets.csv` 的事件互斥，按“分流 × 同库重抽”累计。只在本来同次通过 24 项的事件中拆分。`*_static.csv` 是静态读数及分布。`intervals.csv` 先按已选的风险轴与 CP31 分段，再枚举所有非空连续子段与两道实测门的重合子段。`witnesses.csv` 列全部 36 个公共六项过半点。P35 没有公共过半者，空表仅在原签收中保留。
