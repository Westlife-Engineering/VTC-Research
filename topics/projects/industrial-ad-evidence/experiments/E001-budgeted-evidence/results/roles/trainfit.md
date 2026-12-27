# P1c · 同一来源的正常拟合件

2026-12-27 · gpu39 CPU · Tier 3 · local-measurement · [登记](../runs/20261226T201437Z-gpu39-6c4b474c84114ddc9c5ec7f41560d56b.json) · [分母](trainfit.json) · [程序](../../roles/trainfit.py)

P0 的原 fit 从官方 test 正常抽取，P1 则来自官方 train。要隔离来源，可单列本对照。保留所有原角色与清单，以 [P1b](extra.md) 逐件审计表为准，按完全相同的 `IED/E001/extra/42/{group}` 哈希序取第 9–24 名。复核每产品前八名与 P1b 一致，新增 16 件共 192 件。五视角均为官方训练正常，旧 E003 角色为 train，工件、文件、ID 与既有四清单不重叠，跨产品全视角精确排重沿用 P1b。

仓外 `~/vtc-runs/industrial-ad-evidence/E001-budgeted-evidence/roles/trainfit.jsonl` 的 role=trainfit，p0_rank 为 9–24。未打开像素。迁移留出产品仍不得用于选型，冻结公式后方可估计正常统计。新取样不保证从未在其他项目训练中出现。首次[启动失败](../runs/20261226T201426Z-gpu39-f9900def8dba4cde8d57dec25cb84f5d.json)因临时快照无法按相对路径找到历史锁，改由 IED_EXP 解析项目根目录后重新核验通过。
