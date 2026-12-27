# P1b · 等量正常参考

2026-12-27 · gpu39 CPU · Tier 3 · local-measurement · [Run](../runs/20261226T200118Z-gpu39-14a08bd537714155a302a82f726c5737.json) · [逐类筛选](extra.json) · [构建程序](../../roles/extra.py)

12 个产品各有 8 件新的正常参考。仓外清单位于 `~/vtc-runs/industrial-ad-evidence/E001-budgeted-evidence/roles/extra.jsonl`，每行 role=extra，p0_rank=1–8。各产品的候选从 125 到 173 件。cohort=initial 对应 [P0](README.md) 两类，expand 和 transfer 对应 [P1](extension.md) 的四个进一步开发类和六个迁移留出类。原清单不变，toy_brick 的原始参考仍为零。等量参考对照单列，使用固定哈希前缀子集时各类同样取前 k 件。迁移六类的参考也保持封存。

- 每件均来自官方 train，五视角全部正常，只用 C1。先按整件排除 E003 非 train、原始支持池及本项目所有原清单身份。P0 两类排除原排序 1–48，含 E002 的 1–3、36–48 十六件正常库，原名次与[已发布开发输入的有序 RGB 摘要](../../../../../fourier-anomaly-detection/experiments/E002-signal-localization/results/migration/dev-inputs.csv)一致。扩展十类排除 E002 transfer 排序前 35 件，含前三件预留参考，另外排除本项目已用拟合底图。按 UTF-8 串 `IED/E001/extra/42/{group}` 的 SHA-256 升序逐类取前八件。
- 借用 P1 锁定的 [E002 源审计](https://github.com/Westlife-Engineering/VTC-Research/blob/ea3732f7b2be189f06b810ffdf6008bcfe5632db/topics/projects/fourier-anomaly-detection/experiments/E002-signal-localization/transfer/REAL.md)，归一为不带尺寸前缀的 RGB 摘要。核对 12 类 60,290 个视角的文件与解码摘要，各自无完全重复。逐件候选状态保存在仓外 Run 的 a1/audit.jsonl。计数按先排旧支持、再排 E003 角色、最后排本项目已用组的顺序互斥。
- 本次只读取索引和审计元数据。未打开原图，未评估检出质量，未穷尽近重复及历史训练暴露。实际调用时用 [load_rgb](../../roles/data.py) 回读源字节和原尺寸像素并校验。只对本项目工件角色隔离作结论。
