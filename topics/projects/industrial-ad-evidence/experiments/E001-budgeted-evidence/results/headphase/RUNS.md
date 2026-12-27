# PO · gpu39 运行记录

完整命令、清单、模型版本、父本、源码指纹、设备与原件目录见各条登记。单作业上限 1,800 秒。

|标签|Run|结果|秒|GPU·h|
|---|---|---|---:|---:|
|PO00-tests|[20261227T123424Z-gpu39-4bc9ee7672c24422a92be6b440459d26](../runs/20261227T123424Z-gpu39-4bc9ee7672c24422a92be6b440459d26.json)|failed|2.43|0.000000|
|PO00-tests-retry|[20261227T123438Z-gpu39-3b14bbd683cb490bbd4d7b7e9fe6faf6](../runs/20261227T123438Z-gpu39-3b14bbd683cb490bbd4d7b7e9fe6faf6.json)|passed|2.49|0.000000|
|PO01-qwen|[20261227T123531Z-gpu39-1384b618c5cf43b380d723e1fa8ede68](../runs/20261227T123531Z-gpu39-1384b618c5cf43b380d723e1fa8ede68.json)|passed|94.61|0.052559|
|PO01-llava|[20261227T123531Z-gpu39-79e41be3bf3b43cf8a49728fee94173d](../runs/20261227T123531Z-gpu39-79e41be3bf3b43cf8a49728fee94173d.json)|passed|85.25|0.047361|
|PO01-score|[20261227T123710Z-gpu39-01ce173c09d74b90b7428ca50d818a0a](../runs/20261227T123710Z-gpu39-01ce173c09d74b90b7428ca50d818a0a.json)|passed|3.43|0.000000|

共 0.099919 GPU·h。

PO00 首次两项单测通过，未写 summary.json，登记失败。该次 split 误写为 mmol-pilot-shape，实际只用合成张量。补存摘要后按 synthetic 重跑通过。

PO01 两组逐图原件为各自目录下的 phase.jsonl。PO01-score 读取审核过的原件，汇总 [phase.csv](phase.csv) 与 [paired.csv](paired.csv)，逐对中间记分 individual.csv 留在仓外。phase 表中 A0 至 C3 为固定起相，A、B、C 为四起相平均，mean 为旋转后 KV 均值。d_both、strong 分别要求两个顺序的换图分差都超过 0、.0625。d_abs、d_signed、d_mae 分别为平均幅度、有符号均值、相对全留绝对误差。saved、lost 分别为相对全留救回、丢失的首词正确数，d_ 与 four_ 前缀对应双正与四答。paired 表为 B 减各对照，误差取均值，其余为计数。positive、negative 表示差值正负的图对数。
