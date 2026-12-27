# PB · 登记

gpu39 E001。登记内有启动命令、父链、环境、原件及快照位置。

|阶段|编号|状态|墙钟秒|GPU·h|
|---|---|---|---:|---:|
|PB00-freeze|[20261227T114810Z-gpu39-ac1a9eeb932347569326c132d08b2607](../runs/20261227T114810Z-gpu39-ac1a9eeb932347569326c132d08b2607.json)|passed|0.90|0.00000|
|PB00t-records|[20261227T114829Z-gpu39-1641dc1649b244cd92f96c1c2385640b](../runs/20261227T114829Z-gpu39-1641dc1649b244cd92f96c1c2385640b.json)|passed|37.94|0.02108|
|PB01-yellow|[20261227T114917Z-gpu39-2858d6094ff3489b822e5db3d1c8dc50](../runs/20261227T114917Z-gpu39-2858d6094ff3489b822e5db3d1c8dc50.json)|passed|87.24|0.04847|
|PB01-score-y|[20261227T115048Z-gpu39-bf38eba325aa409384e011d3c8a87ace](../runs/20261227T115048Z-gpu39-bf38eba325aa409384e011d3c8a87ace.json)|passed|5.64|0.00000|
|PB01b-rest|[20261227T115212Z-gpu39-acc2f108717f4fc3a5078df4603aaa8f](../runs/20261227T115212Z-gpu39-acc2f108717f4fc3a5078df4603aaa8f.json)|passed|141.32|0.07851|
|PB00c-verify|[20261227T115329Z-gpu39-f34c2cd0075b49cabe5cc27758db83f0](../runs/20261227T115329Z-gpu39-f34c2cd0075b49cabe5cc27758db83f0.json)|failed|0.82|0.00000|
|PB00c-verify-r1|[20261227T115342Z-gpu39-96ff15f248224406a7c5a116980bb556](../runs/20261227T115342Z-gpu39-96ff15f248224406a7c5a116980bb556.json)|passed|5.73|0.00000|
|PB01b-score|[20261227T115437Z-gpu39-d5c7eab4616b452e9aba5e3a866b42a1](../runs/20261227T115437Z-gpu39-d5c7eab4616b452e9aba5e3a866b42a1.json)|passed|6.48|0.00000|
|PB02-exchange|[20261227T115457Z-gpu39-8e66b79e008147edadb4e5d0e2e663c2](../runs/20261227T115457Z-gpu39-8e66b79e008147edadb4e5d0e2e663c2.json)|passed|116.55|0.06475|

共 9 项，合计 0.21281 GPU·h。已复核登记、快照、产物摘要与全量内的先导行。

PB00c 首次扩展核对在测试前因脚本固定解包两个父记录退出。重试明确区分两个源记录与附加父链，并校验初始清单、题面和五项测试。没有用失败任务作评分。

PB00 冻结的名单在 `summary.json`，PB00t 文字输出在 `outputs.json`，视觉运行的逐题输出在 `outputs.jsonl`。按表序传入编号运行 [导出器](../../batchlogic/nameexport.py) 可重建本表及精简汇总。
