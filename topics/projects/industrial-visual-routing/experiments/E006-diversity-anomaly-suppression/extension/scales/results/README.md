# P8geo、P8 数据目录

[总索引](../../INDEX.md) · [归档说明](../../ARCHIVE.md) · [P8geo 结果](../GEOMETRY.md) · [P8geo 设计](../PLAN.md) · [P8 结果](../RESULTS.md) · [P8 设计](../PLAN.md)

原件位于 gpu41 完整工作树的 `extension/scales/results/`。本页列出随仓文件 36 项和仅保留在原机的文件 63 项。CSV 行数不含表头，SHA-256 显示前 16 位，[完整校验值](../../results/overview/inventory/files.csv)可按相对路径检索。

## 随仓文件

| 文件 | 数据行 | 字节 | SHA-256 前缀 |
|---|---:|---:|---|
| [`conditions.csv`](conditions.csv) | 57 | 4,130 | `be95aa509537320a` |
| [`density_global_mean.csv`](density_global_mean.csv) | 32 | 17,178 | `6b8824c298fa86c4` |
| [`density_pooled.csv`](density_pooled.csv) | 156 | 10,096 | `c438488204f35410` |
| [`density_reversal.csv`](density_reversal.csv) | 4 | 243 | `cc81f054b3259748` |
| [`evaluation/KSDD2/conditions.csv`](evaluation/KSDD2/conditions.csv) | 2 | 326 | `831307040c65d9d5` |
| [`evaluation/KSDD2/run_receipts.csv`](evaluation/KSDD2/run_receipts.csv) | 8 | 1,790 | `7f6c36045eb400a0` |
| [`evaluation/KSDD2/switch_families.csv`](evaluation/KSDD2/switch_families.csv) | 36 | 2,331 | `15ce38f852b3b389` |
| [`evaluation/KSDD2/switch_summary.csv`](evaluation/KSDD2/switch_summary.csv) | 39 | 1,918 | `f964af43df227edd` |
| [`evaluation/MVTec/conditions.csv`](evaluation/MVTec/conditions.csv) | 30 | 2,711 | `8a84a24260daa2d1` |
| [`evaluation/MVTec/run_receipts.csv`](evaluation/MVTec/run_receipts.csv) | 8 | 1,790 | `3a5eed3b0962239f` |
| [`evaluation/MVTec/switch_families.csv`](evaluation/MVTec/switch_families.csv) | 36 | 2,376 | `3251a3a4c8a83156` |
| [`evaluation/MVTec/switch_summary.csv`](evaluation/MVTec/switch_summary.csv) | 39 | 1,994 | `2aff949cd712dd30` |
| [`evaluation/VisA/conditions.csv`](evaluation/VisA/conditions.csv) | 24 | 2,241 | `5e3154e0f59b06d8` |
| [`evaluation/VisA/run_receipts.csv`](evaluation/VisA/run_receipts.csv) | 8 | 1,782 | `db96609f5d95263b` |
| [`evaluation/VisA/switch_families.csv`](evaluation/VisA/switch_families.csv) | 36 | 2,383 | `ffcf4d00e4f36150` |
| [`evaluation/VisA/switch_summary.csv`](evaluation/VisA/switch_summary.csv) | 39 | 1,948 | `35f79a18ee3fe056` |
| [`evaluation/cross_axes.csv`](evaluation/cross_axes.csv) | 1170 | 313,300 | `ff6e758e297c8a32` |
| [`evaluation/cross_families.csv`](evaluation/cross_families.csv) | 108 | 6,804 | `14fe1d0df0dc4148` |
| [`evaluation/cross_summary.csv`](evaluation/cross_summary.csv) | 39 | 2,365 | `e65f9da0ff86de5f` |
| [`evaluation/cross_switches.csv`](evaluation/cross_switches.csv) | 2356 | 690,894 | `c89261ac45c11d7a` |
| [`evaluation/figures/conditions.svg`](evaluation/figures/conditions.svg) | — | 206,691 | `35b3b2f79c8082d2` |
| [`evaluation/figures/static_axes_1.svg`](evaluation/figures/static_axes_1.svg) | — | 315,301 | `e9da67b677e69c42` |
| [`evaluation/figures/static_axes_2.svg`](evaluation/figures/static_axes_2.svg) | — | 306,571 | `49d87f78977c337c` |
| [`evaluation/figures/static_axes_3.svg`](evaluation/figures/static_axes_3.svg) | — | 271,498 | `1fa12aa968699d66` |
| [`evaluation/figures/static_backgrounds.svg`](evaluation/figures/static_backgrounds.svg) | — | 372,241 | `84a427738671fe10` |
| [`evaluation/figures/switch_outcomes.svg`](evaluation/figures/switch_outcomes.svg) | — | 184,598 | `729c7bbf2818c0e0` |
| [`figures/coverage.svg`](figures/coverage.svg) | — | 190,039 | `f957de90f1223f65` |
| [`figures/density.svg`](figures/density.svg) | — | 173,437 | `c6e2506b7822eb40` |
| [`figures/ends.svg`](figures/ends.svg) | — | 194,197 | `a9448b01c690dafb` |
| [`figures/prefix.svg`](figures/prefix.svg) | — | 157,448 | `5e428acf739f1fff` |
| [`figures/saturation.svg`](figures/saturation.svg) | — | 233,634 | `dfd52189f6018b3e` |
| [`levels.csv`](levels.csv) | 578 | 35,673 | `7228bc0958082bd4` |
| [`tails_anchors.csv`](tails_anchors.csv) | 160 | 12,864 | `a1d218d8d8819e5a` |
| [`tails_bounds.csv`](tails_bounds.csv) | 32 | 11,688 | `431c67292081fd58` |
| [`tails_support.csv`](tails_support.csv) | 32 | 11,958 | `cc0db9764945bb2b` |
| [`weight_anchors.csv`](weight_anchors.csv) | 96 | 7,894 | `529b8898de42f8ec` |

## 仅保留在 gpu41

| 原件相对路径 | 数据行 | 字节 | SHA-256 前缀 |
|---|---:|---:|---|
| <a id="f4646"></a>`certificate_levels.csv` | 9270 | 468,094 | `5272f5828a5bb121` |
| <a id="f4647"></a>`certificates.csv` | 206 | 96,840 | `b8cd88f91d99c400` |
| <a id="f4649"></a>`density_anchors.csv` | 96 | 24,201 | `711dfc7bff3e23fa` |
| <a id="f4650"></a>`density_compatibility.csv` | 1144 | 85,807 | `432c3f713ae67e11` |
| <a id="f4654"></a>`density_scan.csv` | 4916 | 1,780,534 | `90e508161e384eda` |
| <a id="f4655"></a>`density_suffix.csv` | 64 | 31,669 | `d4109658d8518a1f` |
| <a id="f4656"></a>`dev_levels.csv` | 1156 | 145,291 | `38cc2fa20f80196c` |
| <a id="f4657"></a>`dev_ranges.csv` | 390 | 48,680 | `68b2af16a2a5fd45` |
| <a id="f4658"></a>`dev_switches.csv` | 4712 | 769,102 | `8d860087c4f12b8a` |
| <a id="f4659"></a>`development.csv` | 2575 | 335,393 | `fcef2b315697f843` |
| <a id="f4660"></a>`evaluation/KSDD2/axis_levels.csv` | 3468 | 437,667 | `c5be51b548b8226e` |
| <a id="f4661"></a>`evaluation/KSDD2/axis_products.csv` | 390 | 38,148 | `90c8970419380667` |
| <a id="f4662"></a>`evaluation/KSDD2/axis_ranges.csv` | 1170 | 171,194 | `a1ff076ad7eb688c` |
| <a id="f4664"></a>`evaluation/KSDD2/endpoint_comparisons.csv` | 4712 | 1,420,867 | `00105f1b39caad94` |
| <a id="f4665"></a>`evaluation/KSDD2/quality.csv` | 2575 | 408,388 | `eedd8aa5570d93fb` |
| <a id="f4666"></a>`evaluation/KSDD2/reference_comparisons.csv` | 9424 | 1,136,736 | `43560770c44e90a5` |
| <a id="f4668"></a>`evaluation/KSDD2/source_tables.csv` | 10 | 3,613 | `d0dbe719a6e950d9` |
| <a id="f4671"></a>`evaluation/KSDD2/switches.csv` | 2356 | 458,352 | `0306a30a5ad3c88b` |
| <a id="f4672"></a>`evaluation/MVTec/axis_levels.csv` | 3468 | 461,667 | `27d479acb9714491` |
| <a id="f4673"></a>`evaluation/MVTec/axis_products.csv` | 5850 | 666,764 | `c862ecc53fedf529` |
| <a id="f4674"></a>`evaluation/MVTec/axis_ranges.csv` | 1170 | 200,518 | `325ac8599b1b991d` |
| <a id="f4676"></a>`evaluation/MVTec/endpoint_comparisons.csv` | 4712 | 1,460,585 | `cca8aadb4b4de8b4` |
| <a id="f4677"></a>`evaluation/MVTec/quality.csv` | 2575 | 461,209 | `61f94930260a5c5b` |
| <a id="f4678"></a>`evaluation/MVTec/reference_comparisons.csv` | 9424 | 1,236,539 | `f5a752a884b2ffc7` |
| <a id="f4680"></a>`evaluation/MVTec/source_tables.csv` | 10 | 3,620 | `98c4ef1096c2fdee` |
| <a id="f4683"></a>`evaluation/MVTec/switches.csv` | 2356 | 526,553 | `ca4036eda877a6ed` |
| <a id="f4684"></a>`evaluation/VisA/axis_levels.csv` | 3468 | 460,139 | `9b3caf1d3eef6361` |
| <a id="f4685"></a>`evaluation/VisA/axis_products.csv` | 4680 | 482,910 | `c9cfab3dd5f4af20` |
| <a id="f4686"></a>`evaluation/VisA/axis_ranges.csv` | 1170 | 198,921 | `74e2a8a0964e8dc8` |
| <a id="f4688"></a>`evaluation/VisA/endpoint_comparisons.csv` | 4712 | 1,538,171 | `cbe251d11608f403` |
| <a id="f4689"></a>`evaluation/VisA/quality.csv` | 2575 | 483,168 | `b4c93e6be833d5cd` |
| <a id="f4690"></a>`evaluation/VisA/reference_comparisons.csv` | 9424 | 1,240,701 | `4a4b9f353c424b5c` |
| <a id="f4692"></a>`evaluation/VisA/source_tables.csv` | 10 | 3,610 | `7484a7d13aada480` |
| <a id="f4695"></a>`evaluation/VisA/switches.csv` | 2356 | 528,611 | `c21df5ff7640aa5f` |
| <a id="f4696"></a>`evaluation/axis_inventory.csv` | 578 | 35,673 | `7228bc0958082bd4` |
| <a id="f4697"></a>`evaluation/control_overlap.csv` | 2356 | 54,556 | `004138a7a411892c` |
| <a id="f4698"></a>`evaluation/controls.csv` | 7068 | 1,024,895 | `173768924f734e30` |
| <a id="f4708"></a>`evaluation/figures/switch_ap_1.svg` | — | 228,779 | `b04683cd0d822c2c` |
| <a id="f4709"></a>`evaluation/figures/switch_ap_2.svg` | — | 221,322 | `6cadeb802fd660aa` |
| <a id="f4710"></a>`evaluation/figures/switch_ap_3.svg` | — | 222,826 | `e273268ca8c50d22` |
| <a id="f4711"></a>`evaluation/figures/switch_ap_4.svg` | — | 223,004 | `d849da9bc92146c8` |
| <a id="f4712"></a>`evaluation/figures/switch_ap_5.svg` | — | 212,565 | `496aa913dccee13a` |
| <a id="f4713"></a>`evaluation/figures/switch_ap_6.svg` | — | 198,410 | `d918d5a357ea25d7` |
| <a id="f4715"></a>`evaluation/switch_inventory.csv` | 2356 | 122,898 | `4d848d8be01fd0cc` |
| <a id="f4721"></a>`geometry_anchor.csv` | 341 | 55,026 | `0c401bbbaddbff76` |
| <a id="f4722"></a>`geometry_prefix.csv` | 279 | 377,484 | `f094c0a9be43e336` |
| <a id="f4723"></a>`geometry_trajectory.csv` | 6696 | 2,348,175 | `0fd8d58642acbd43` |
| <a id="f4724"></a>`grid_ends.csv` | 256 | 49,903 | `bde62721907ba298` |
| <a id="f4725"></a>`grid_reversals.csv` | 29 | 4,833 | `db395c590784a179` |
| <a id="f4727"></a>`limit_path_anchors.csv` | 160 | 34,919 | `16770661429343a6` |
| <a id="f4728"></a>`limit_path_bounds.csv` | 64 | 46,438 | `acaf385eff76e685` |
| <a id="f4729"></a>`limit_path_scan.csv` | 2240 | 245,957 | `19e3123013fb50f6` |
| <a id="f4730"></a>`neighbors_anchors.csv` | 96 | 22,737 | `8a194ecd1cff4313` |
| <a id="f4731"></a>`neighbors_geometry.csv` | 576 | 103,924 | `c46db432d434c0b8` |
| <a id="f4732"></a>`neighbors_global_mean.csv` | 32 | 16,887 | `f4669b42e462df50` |
| <a id="f4733"></a>`neighbors_scan.csv` | 1144 | 381,347 | `95cc9ffa26966b28` |
| <a id="f4734"></a>`rules.csv` | 2356 | 117,734 | `22414c4a6fd3a31e` |
| <a id="f4737"></a>`tails_category.csv` | 1088 | 399,968 | `29f53d3ba93994dc` |
| <a id="f4738"></a>`tails_cross.csv` | 4896 | 1,166,636 | `ed9e352e2e167cfd` |
| <a id="f4739"></a>`tails_scan.csv` | 3968 | 954,417 | `85160f4639991db5` |
| <a id="f4742"></a>`weight_bounds.csv` | 32 | 25,356 | `fb6d91f310384122` |
| <a id="f4743"></a>`weight_reversals.csv` | 345 | 62,760 | `6584cc73daa16ed3` |
| <a id="f4744"></a>`weight_scan.csv` | 2208 | 653,979 | `ea847d8114a73a61` |
