# R123 变长预算的质量与计时核验

Tier 2 静态实现，测试和实际路径均为 `unverified`。本模块只在读出完成后核对证据。执行路径见 [budget_online.py](budget_online.py)，原时序与字段见 [overlap_verify.py](overlap_verify.py) 和 [timing_path_overlap.py](timing_path_overlap.py)。

## 逐请求预算

格数均指从 672² 输入的 576 个原格中实际送入语言模型的视觉行数。另有 37 个文本行。逐图按原 G66 尺度判 `pool < cut` 为 L，等号归 H。L 用 `X_RO_2_FO` 和十邻居残差，H 用 `X_OO_8_FO`，不用残差。两个动作均为单轨。

| 臂 | L | H |
| --- | ---: | ---: |
| b109_Hnormal | 180 | 180 |
| b109_short | 72 | 72 |
| b109_H_short | 192 | 72 |
| b109_L_short | 72 | 192 |
| b109_Lnormal | 84 | 84 |

`expected_k(arm,branch,default=192)` 对旧臂返回传入的默认值。对新臂按表取值。外层检查每条记录时将此值传给 `check_row`，本模块还要由门信号重新判定分支，并核对实际的 `k`、`steps`、`tracks` 和选集长度。只有调用原时序和门指纹检查时才将臂名解释为 `r94_11`，不补齐选集或改写长度。

## 质量验收

1. 每产品每臂调用 `check_library(arm,product,metadata)`。核原 D22 与 G66 来源、四个固定页张量、单个 FP64 门槛、常驻量、冷启动和提前上传与查库开关。单臂请求的 `bank_bytes` 为四张量总字节，和选格预算无关。共用的物理主机存储由外层单独记账。
2. 每行调用 `check_quality(row,metadata,audit=...)` 和 `check_fit(product,row,metadata)`。两档质量记录都要有 R94 全部见证、独立读出的 `readout_arm == arm` 和 `active_sha`。原 `_inspect` 字段含场、Gram、L 侧方向和邻居、钩子时序与清理状态。H 的残差字段须全为空。小批额外重跑由外层的 `audit` 控制。门槛按原文件值逐项相等，再除以 8 复核产品拟合指纹。
3. 调用 `check_prefix(row,full)`。第二参数为同图原 `r94_11` 的 192 行质量记录。核原图、提示、门、动作、地图、方向与时序，核对新优先序等于原序列前 k 项，送模格号等于前缀排序。相同长度要求位置、读出和掩码证据全等。缩短后只允许丢掉后缀中的命中。R123 与原 R109 实际读出的 `active_sha`、原分、位置和覆盖率逐图对齐由外层独立完成。本模块只能核哈希格式，单独一条日志无法重建实际送模张量。

## 计时验收

新组优先使用 [timing_path_budget.py](timing_path_budget.py)，旧臂透传原核验。计时行禁带优先序、`active_sha` 和质量见证。四次发送与等待、三层搜索、单次 merger 查询、汇合及真实用量仍可从请求账目核回。质量见证的时间线只描述提交顺序，不证明设备执行时段真正重叠。

- 所有请求调用 `check_request(row,metadata,product=product,split="A")`。
- 正式首遍与 R123 同臂同图调用 `match_path(timed,quality)`。第二遍与首遍用 `match_path(second,first,repeat=True,split="A")`。小批无计时字段的在线重跑也可直接核对质量行。
- `check_same(bykey,arms)` 每次接受一遍的 `(id,arm)` 映射。含新臂时须有同场 `r94_11` 和 `r69_mad`。建议预热与首遍各核一次。相同预算要求选格、位置和三个读出值完全相同，跨预算要求选集严格嵌套且位置哈希各异。计时行无法区分相同选集内不同优先级，正式开发图的顺序证据来自已验 R123，预热和缩图池仅凭嵌套无法证明完整顺序。

外层继续负责清单与产品对应、时钟、配对顺序、设备健康、跨图完整性和原文件签名。合成用例见 [test_timing_path_budget.py](test_timing_path_budget.py)，复用 [test_overlap_verify.py](test_overlap_verify.py) 的模拟记录，实际产品来源读取由假对象替代。
