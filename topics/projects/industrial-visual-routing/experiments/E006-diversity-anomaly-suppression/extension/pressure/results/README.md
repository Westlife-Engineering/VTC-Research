# P22 数据目录

[总索引](../../INDEX.md) · [归档说明](../../ARCHIVE.md) · [P22 结果](../RESULTS.md) · [P22 设计](../PLAN.md)

原件位于 gpu41 完整工作树的 `extension/pressure/results/`。本页列出随仓文件 26 项和仅保留在原机的文件 47 项。CSV 行数不含表头，SHA-256 显示前 16 位，[完整校验值](../../results/overview/inventory/files.csv)可按相对路径检索。

## 随仓文件

| 文件 | 数据行 | 字节 | SHA-256 前缀 |
|---|---:|---:|---|
| [`continuous/ap_roundoff.csv`](continuous/ap_roundoff.csv) | 8 | 590 | `7c30fde273fe08ff` |
| [`continuous/audit.csv`](continuous/audit.csv) | 168 | 12,248 | `d2507ce8b2b5ecd1` |
| [`continuous/fp_frontier.csv`](continuous/fp_frontier.csv) | 6 | 1,768 | `f4c45f1f6c676df2` |
| [`continuous/inputs.csv`](continuous/inputs.csv) | 3 | 3,601 | `ca2ab5b40aa946ac` |
| [`continuous/references.csv`](continuous/references.csv) | 72 | 7,330 | `abfe8091d86730ff` |
| [`continuous/routes.csv`](continuous/routes.csv) | 56 | 10,751 | `a5f3e1efabebf4c1` |
| [`grid/KSDD2/bands.csv`](grid/KSDD2/bands.csv) | 6 | 347 | `d7cee66d3e478fa1` |
| [`grid/KSDD2/directions.csv`](grid/KSDD2/directions.csv) | 3 | 258 | `76d1e0c03abba41d` |
| [`grid/KSDD2/sources.csv`](grid/KSDD2/sources.csv) | 63 | 12,940 | `3c31b0e751db099e` |
| [`grid/MVTec/alerts.csv`](grid/MVTec/alerts.csv) | 64 | 9,443 | `26e99c2a8b92dd42` |
| [`grid/MVTec/bands.csv`](grid/MVTec/bands.csv) | 6 | 382 | `fd66dad5f42d0e38` |
| [`grid/MVTec/directions.csv`](grid/MVTec/directions.csv) | 9 | 510 | `0e0c26c1f2554af2` |
| [`grid/MVTec/sources.csv`](grid/MVTec/sources.csv) | 63 | 12,940 | `0243312b3f1df97d` |
| [`grid/VisA/bands.csv`](grid/VisA/bands.csv) | 6 | 373 | `81dc8119e7ae380e` |
| [`grid/VisA/directions.csv`](grid/VisA/directions.csv) | 9 | 582 | `b3df1bb45c0fd25a` |
| [`grid/VisA/sources.csv`](grid/VisA/sources.csv) | 63 | 12,828 | `b2ff3d7a73eabc7f` |
| [`grid/bands.csv`](grid/bands.csv) | 18 | 984 | `fb059875bdaeb6a9` |
| [`grid/bottleneck.csv`](grid/bottleneck.csv) | 330 | 5,192 | `3fa40f1dc7f0ba26` |
| [`grid/controls.csv`](grid/controls.csv) | 72 | 4,925 | `d05939d6f8128d62` |
| [`grid/directions.csv`](grid/directions.csv) | 21 | 1,232 | `5bb617f7b264a3bf` |
| [`grid/envelope.csv`](grid/envelope.csv) | 9 | 488 | `84a761417ee2c01e` |
| [`grid/figures/frontier.svg`](grid/figures/frontier.svg) | — | 491,833 | `877d49846402b6c1` |
| [`grid/figures/transfer.svg`](grid/figures/transfer.svg) | — | 209,579 | `ffe9a89641ea32c8` |
| [`grid/profiles.csv`](grid/profiles.csv) | 29 | 2,840 | `354d39c3a97df57b` |
| [`grid/sources.csv`](grid/sources.csv) | 189 | 38,640 | `488ef2defdf4bcd8` |
| [`grid/stability.csv`](grid/stability.csv) | 66 | 2,181 | `3b5f78b78c8e0dae` |

## 仅保留在 gpu41

| 原件相对路径 | 数据行 | 字节 | SHA-256 前缀 |
|---|---:|---:|---|
| <a id="f3868"></a>`continuous/counts.csv` | 5824 | 480,693 | `4173a683d5e996ad` |
| <a id="f3871"></a>`continuous/ranges.csv` | 2183 | 528,162 | `410c56330de7bcc4` |
| <a id="f3875"></a>`grid/KSDD2/check_00.csv` | 15000 | 489,121 | `7c2136a4eeaebd88` |
| <a id="f3876"></a>`grid/KSDD2/check_01.csv` | 15000 | 495,020 | `18cdbdfcdf8a0d77` |
| <a id="f3877"></a>`grid/KSDD2/check_02.csv` | 7398 | 253,409 | `42bdcfa9cb4e73df` |
| <a id="f3879"></a>`grid/KSDD2/focus.csv` | 5376 | 478,487 | `cdf31054e0514461` |
| <a id="f3880"></a>`grid/KSDD2/focus_products.csv` | 60 | 7,669 | `fb650ffe2b36ba88` |
| <a id="f3881"></a>`grid/KSDD2/quality_00.csv` | 12000 | 1,076,341 | `bb382fde6ece9653` |
| <a id="f3882"></a>`grid/KSDD2/quality_01.csv` | 12000 | 1,064,003 | `f57f6c3551eef883` |
| <a id="f3883"></a>`grid/KSDD2/quality_02.csv` | 12000 | 1,072,107 | `25821de94b98b4bd` |
| <a id="f3884"></a>`grid/KSDD2/quality_03.csv` | 1398 | 126,711 | `643352cf79a672a4` |
| <a id="f3886"></a>`grid/MVTec/alert_index.csv` | 56 | 1,236 | `fbe8b887bd05752c` |
| <a id="f3889"></a>`grid/MVTec/check_00.csv` | 15000 | 832,188 | `3ed9363788a64351` |
| <a id="f3890"></a>`grid/MVTec/check_01.csv` | 15000 | 825,974 | `814b6c5ad121fb3a` |
| <a id="f3891"></a>`grid/MVTec/check_02.csv` | 7398 | 414,300 | `c3d21e09f54ff0af` |
| <a id="f3893"></a>`grid/MVTec/focus.csv` | 5376 | 509,164 | `53d0e40873b67c48` |
| <a id="f3894"></a>`grid/MVTec/focus_products.csv` | 900 | 101,659 | `7fb5a63c8b383b8e` |
| <a id="f3895"></a>`grid/MVTec/omission.csv` | 1440 | 97,240 | `b0e0e253468c847a` |
| <a id="f3896"></a>`grid/MVTec/quality_00.csv` | 12000 | 2,505,191 | `c1b042b0afe9013e` |
| <a id="f3897"></a>`grid/MVTec/quality_01.csv` | 12000 | 2,482,618 | `2f1c0816fea8f074` |
| <a id="f3898"></a>`grid/MVTec/quality_02.csv` | 12000 | 2,486,575 | `1d5991f7693b1b37` |
| <a id="f3899"></a>`grid/MVTec/quality_03.csv` | 1398 | 291,778 | `19bc64d865ae23d1` |
| <a id="f3901"></a>`grid/MVTec/switches.csv` | 11520 | 581,413 | `55e06d92f9b4a0f2` |
| <a id="f3902"></a>`grid/VisA/alert_index.csv` | 56 | 1,180 | `ce6528076180fa1d` |
| <a id="f3903"></a>`grid/VisA/alerts.csv` | 198 | 28,932 | `73475c57b5b945aa` |
| <a id="f3905"></a>`grid/VisA/check_00.csv` | 15000 | 839,303 | `a57c10be1985ef36` |
| <a id="f3906"></a>`grid/VisA/check_01.csv` | 15000 | 835,817 | `07cf83844cc5f803` |
| <a id="f3907"></a>`grid/VisA/check_02.csv` | 7398 | 420,521 | `525452934178e6bc` |
| <a id="f3909"></a>`grid/VisA/focus.csv` | 5376 | 503,949 | `31e6b953490225a7` |
| <a id="f3910"></a>`grid/VisA/focus_products.csv` | 720 | 78,777 | `e955217800cc8323` |
| <a id="f3911"></a>`grid/VisA/omission.csv` | 1152 | 76,766 | `e7e82b8879806833` |
| <a id="f3912"></a>`grid/VisA/quality_00.csv` | 12000 | 2,568,215 | `652163005528e071` |
| <a id="f3913"></a>`grid/VisA/quality_01.csv` | 12000 | 2,532,038 | `ee57926005afa261` |
| <a id="f3914"></a>`grid/VisA/quality_02.csv` | 12000 | 2,532,753 | `ed6a370b8410bcfe` |
| <a id="f3915"></a>`grid/VisA/quality_03.csv` | 1398 | 296,497 | `d5b5b33c7a56de2b` |
| <a id="f3917"></a>`grid/VisA/switches.csv` | 9216 | 460,744 | `122636bfe761f930` |
| <a id="f3920"></a>`grid/comparison_00.csv` | 16000 | 1,208,870 | `f2f70524fa85c3b0` |
| <a id="f3921"></a>`grid/comparison_01.csv` | 16000 | 1,234,656 | `a74b577122f466ea` |
| <a id="f3922"></a>`grid/comparison_02.csv` | 5398 | 424,774 | `cd7df32fb9424ecd` |
| <a id="f3928"></a>`grid/frontier_00.csv` | 1725 | 112,532 | `f6a37941783d850b` |
| <a id="f3929"></a>`grid/inventory_00.csv` | 18000 | 1,686,386 | `8961425d750f1b50` |
| <a id="f3930"></a>`grid/inventory_01.csv` | 18000 | 1,717,372 | `f84ca8be8e98a15d` |
| <a id="f3931"></a>`grid/inventory_02.csv` | 1398 | 136,465 | `b7560b5003d31831` |
| <a id="f3932"></a>`grid/product_conflicts.csv` | 648 | 47,946 | `59d13f56b03245fb` |
| <a id="f3934"></a>`grid/screens.csv` | 572 | 27,538 | `963757f9e08f92a4` |
| <a id="f3937"></a>`grid/subsets.csv` | 2300 | 70,399 | `45337f1255fd0c40` |
| <a id="f3938"></a>`grid/ties.csv` | 24 | 339 | `3673e404f17bb70c` |
