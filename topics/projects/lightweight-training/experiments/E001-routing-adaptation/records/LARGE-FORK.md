# DScale5 · 从同一份 672 步训练状态继续

2026-12-28 · gpu41 · Tier 3 CPU 准备。[配对与隔离](LARGE-VIEWS.md) · [父训练约定](SCALE-EVAL.md) · [续训和审计](../lt/large_fork.py) · [测试](../tests/test_large_fork.py) · [worker 入口](../lt/worker.py)

**准备状态为 static-ready。** 本次只检查了三份正式训练清单和合成训练链。未运行真实父状态加载、训练、质量评测或派发。下面的训练量是配置预期值。需在父训练与缓存登记完成后执行运行时检查。

## 协议与恢复

- MLP-512 和 Transformer-320 各取同架构唯一登记通过的 `DScale3-new-{arch}` 终端。生成配置和进入训练时均用 [DScale3 审计](../lt/scale_fork.py)追溯至 384 步父状态，验证父链全部训练分片、候选项、实际输入、更新、存档、5,376 个工件和 16,128 个单问题号。要求第 672 步属于正式候选。配置绑定该状态文件、终端登记和证据索引的 SHA-256。登记缺失、同标签多条通过记录、架构或父面板不符即拒绝。
- 从第 672 步复制 FP32 Adapter、AdamW 一二阶矩、恒定调度器和 Python、NumPy、Torch、CUDA 的随机状态。还原后逐项比较快照，检查权重、调度器步数和学习率。新存档绑定完整新训练流。全程仅训练 Adapter，宿主冻结，448² BF16 SDPA。每步 8 件，各取 3 问候选交叉熵，先按件内平均，再按件平均。学习率 10⁻⁴，权重衰减 0，无教师调用。每次 64 个待检视觉token、16 个参考视觉token，依次轮换 Global、DIV、Pool。
- 每个后缀 3,840 次曝光，共 480 步，保存绝对步 768、864、960、1,056 和 1,152。软限最多 1,580 秒，剩 30 秒时在本步结束后存档退出。硬限 1,740 秒。非候选退出点只用于恢复。续跑要求前序分片已登记为 incomplete，校验证据、配置、前序候选、损失、步数、训练流和恢复状态。拒绝从另一个分支或较早的中途存档跳转。
- replay 通过 384 步原序及 DScale3-new 所有分片，按图号核对实际路由特征、来源、长度、题号及支持。camera 和 newnormal 通过固定摘要核对共同机位、答案、支持、题面及异常行。三臂在每步和逐路的状态配额、原图路由与问题模板上共同受锁。所有输入须命中缓存，写入数为零。camera、newnormal 依赖 [8 条 camera 缓存](../configs/large-cache-camera.json)，newnormal 另依赖 [2 条正常件缓存](../configs/large-cache-normals.json)。自动按标签查登记，每份须完成 480 行。

## 记账

每个候选步单独核对已消费流和同一父链的累计曝光。单问题号按图号与题型计。下表为完整轨迹的不同工件 / 不同待检图，后者乘三即不同单问题号。三臂均为 24 件正常支持、120 张支持图。重放不增加独立图或路由视图，换机位会同时更换参考照片和部分象限真值。

|步|累计曝光|replay|camera|newnormal|
|---:|---:|---:|---:|---:|
|768|6,144|5,376 / 5,376|5,376 / 6,144|5,568 / 6,144|
|864|6,912|5,376 / 5,376|5,376 / 6,912|5,760 / 6,912|
|960|7,680|5,376 / 5,376|5,376 / 7,680|5,952 / 7,680|
|1,056|8,448|5,376 / 5,376|5,376 / 8,448|6,144 / 8,448|
|1,152|9,216|5,376 / 5,376|5,376 / 9,216|6,336 / 9,216|

`audit(job)` 接受已登记的完整终端 Run 绝对目录，返回 `summary, evidence, history, book, own`。summary 主计后缀，evidence.full_exposure 与 book 为累计，own 为后缀。history 包含继承的 672 步。末步须有 27,648 题次，分别核验三路各 3,072 次图曝光。继承成本与新增成本分开，full_gpu_s 不填估测值。检查点、实际输入、候选字母与语义顺序分别在 `fork_delta.json`、`inputs.jsonl.gz`、`candidates.jsonl.gz`。

## 使用与验收

`job(arch, arm, parents=(), resume=None, soft_limit=1580)` 返回一条待 [dispatch](../lt/dispatch.py) 解析的配置。parents 可加其他来源 Run ID，必需依赖自动添加。省略命令行的架构和分支参数输出六条。加 `--resume` 时须指定两者。以下生成配置及真实审计命令为 **unverified**，只向标准输出写 JSON，不派发作业。

```bash
source env.sh
export TMPDIR="$LT_ROOT/tmp" CUDA_VISIBLE_DEVICES=''
run_large_fork() { taskset -c 44-47 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 1460 "$LT_PY" -B "$@"; }
run_large_fork -m lt.large_fork plan
run_large_fork -m lt.large_fork plan --arch m512 --arm newnormal --resume "$LAST_SAVED_PT"
run_large_fork -m lt.large_fork audit "$FINAL_RUN_DIR"
```

**local-measurement**　基线 `67c791f3f5a24d0a0986d26682d841d947ef2040` 加工作树，程序 SHA-256 `5935f37381f847b8cc461da089da5929b636caf12bd4b9d5bb394ca30182e410`，测试 `2461d0065a0b468530c04496d819ef6941101b3175a05d47f7177a3f05f2af97`。证据目录为 `$LT_ROOT/scores/large-views-1aae2b40-1bf0-4b6a-8816-58b1fdaebe8b`。

- `tests-final.log` 记录六项合成测试。CPU 小网络以模拟 CUDA 接口运行，连续与分片恢复所得末状态逐项一致。实际训练登记、实际 GPU 随机状态均待核验。合成测试中只为微型网络替换真实登记及固定规模断言，另用完整协议预期值测试五个端点的计数拒绝条件。
- `panels.log` 记录正式清单的训练入口身份检查，按 replay、camera、newnormal 顺序与父链共享 3,840、3,840、2,880 个工件。A6 仅提取排除 ID 和摘要。`cache.log` 记录检查时尚未找到通过登记的八条 camera 缓存任务。此为当时状态，生成计划时重新检查。自查未作独立复审。

按上面相同 CPU 环境执行的测试和清单复核如下。复现时使用新的独立测试目录。

```bash
export DSCALE5_TMP="$LT_ROOT/scores/large-views-$(cat /proc/sys/kernel/random/uuid)"
mkdir "$DSCALE5_TMP"
run_large_fork -m unittest discover -s tests -p test_large_fork.py -v 2>&1 | tee "$DSCALE5_TMP/tests-final.log"
run_large_fork -u - <<'PY' 2>&1 | tee "$DSCALE5_TMP/panels.log"
from lt.large_fork import ROOT, SUFFIX, sf, identities
for name, lock in SUFFIX.items():
    path = ROOT/"manifests"/(name+".jsonl")
    print(name, identities(name, sf.manifest(path, lock, 3840)))
PY
```
