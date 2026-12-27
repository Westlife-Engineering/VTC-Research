# OW · 运行与证据

各条登记含精确命令、硬件、环境和源码摘要。原件在 gpu39 的 `~/vtc-runs/industrial-ad-evidence/E001-budgeted-evidence/runs/<run_id>/`。每次启动均经 `./run`。运行前检查空卡与空间，每个原子实验最多 1,800 秒。下列轻量 CSV 与原件按 SHA-256 核对，原始预测只保留在执行端。

|标签|UTC 登记|状态|GPU·h|本页附表|
|---|---|---|---:|---|
|OW00-codec|[20261227T112756Z … 27782472](../runs/20261227T112756Z-gpu39-0dd9277f84764149aeebd0ac27782472.json)|passed|0.000000||
|OW01-pilot7|[20261227T112833Z … ef928c71](../runs/20261227T112833Z-gpu39-47e4642addfd4b199bacff03ef928c71.json)|passed|0.059448||
|OW01-pilot3|[20261227T112833Z … 6a5e449f](../runs/20261227T112833Z-gpu39-cd94ee92c47d4ef0ab63a6816a5e449f.json)|passed|0.015384||
|OW01-score3|[20261227T112932Z … f91bcc9b](../runs/20261227T112932Z-gpu39-4b6ef456bcf4410bb1a51eaaf91bcc9b.json)|passed|0.000000|[tasks](OW01-score3-tasks.csv) · [joint](OW01-score3-joint.csv) · [pairs](OW01-score3-pairs.csv)|
|OW02-rest3-02|[20261227T113021Z … faf35650](../runs/20261227T113021Z-gpu39-ed77b3e7f25e44abbddeeb18faf35650.json)|passed|0.024032||
|OW02-rest3-13|[20261227T113034Z … 10091be9](../runs/20261227T113034Z-gpu39-888eb94a230e46f1b42b740110091be9.json)|passed|0.024663||
|OW01-score7|[20261227T113034Z … b87f0566](../runs/20261227T113034Z-gpu39-ca6643ba078843d3a0d257abb87f0566.json)|passed|0.000000|[tasks](OW01-score7-tasks.csv) · [joint](OW01-score7-joint.csv) · [pairs](OW01-score7-pairs.csv)|
|OW02b-rest7|[20261227T113150Z … 5e8f20dd](../runs/20261227T113150Z-gpu39-cadf61989b3c446798ff696b5e8f20dd.json)|passed|0.075448||
|OW02-3-rest-score|[20261227T113205Z … d9e3b1fb](../runs/20261227T113205Z-gpu39-a419a68ec50d4ebf8f02a4b5d9e3b1fb.json)|passed|0.000000|[tasks](OW02-3-rest-score-tasks.csv) · [joint](OW02-3-rest-score-joint.csv) · [pairs](OW02-3-rest-score-pairs.csv) · [location](OW02-3-rest-score-location.csv)|
|OW02-3-all-score|[20261227T113205Z … 523154a6](../runs/20261227T113205Z-gpu39-cfe14b7122f84f96a0848faf523154a6.json)|passed|0.000000|[tasks](OW02-3-all-score-tasks.csv) · [joint](OW02-3-all-score-joint.csv) · [pairs](OW02-3-all-score-pairs.csv) · [location](OW02-3-all-score-location.csv)|
|OW03-gap3|[20261227T113302Z … aa7f72fb](../runs/20261227T113302Z-gpu39-60b86cfc4e774554821a0e63aa7f72fb.json)|passed|0.000000|[gap](OW03-gap3-gap.csv)|
|OW03-gap7|[20261227T113407Z … 655225b9](../runs/20261227T113407Z-gpu39-04e0a9433d1742a1a316ed1a655225b9.json)|passed|0.000000|[gap](OW03-gap7-gap.csv)|
|OW02b-7-all-score|[20261227T113408Z … 132d4495](../runs/20261227T113408Z-gpu39-94bc2575cf0f4235bb9a29bb132d4495.json)|passed|0.000000|[tasks](OW02b-7-all-score-tasks.csv) · [joint](OW02b-7-all-score-joint.csv) · [pairs](OW02b-7-all-score-pairs.csv) · [location](OW02b-7-all-score-location.csv)|
|OW02b-7-rest-score|[20261227T113408Z … f90040d4](../runs/20261227T113408Z-gpu39-b5fc47c6ef7243f6b6e8c8f5f90040d4.json)|passed|0.000000|[tasks](OW02b-7-rest-score-tasks.csv) · [joint](OW02b-7-rest-score-joint.csv) · [pairs](OW02b-7-rest-score-pairs.csv) · [location](OW02b-7-rest-score-location.csv)|

经登记的 14 次工作合计 0.198975 GPU·h。此项仅作资源台账，质量实验允许并发。

tasks 为分题成败与分差。joint 按图记录重建误差、全答对及净变化。pairs 的方向为从 b 到 a，closer 与 farther 都相对完整图。location 按来源分层、整图配对重抽。gap 为余图四选题前两项分差诊断。先导 pilot 与余图 rest 无交集，all 为两者合并。
