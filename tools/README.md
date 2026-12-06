# 仓库管理工具

需要 Python 3.11 和 tools/requirements.txt 中的两个依赖。工具在本地或 GitHub Actions 上运行，不连接实验服务器。

    python -m pip install -r tools/requirements.txt
    python tools/new_topic.py --topic example-direction --title "候选研究问题"
    python tools/new_experiment.py --topic fourier-backbone-landscape --name refcoco-position-mapping
    python tools/register_run.py --topic fourier-backbone-landscape --experiment E004 --record /path/to/manifest.json --host gpu39
    python tools/build_index.py
    python tools/validate_repository.py

已登记的 E004 示例会返回现有实验的路径。实验 ID 经 GitHub 合并确认后再用于运行。创建 Topic、Experiment 时工具更新索引。登记 Run 时只写单条记录。合入前统一运行索引生成工具。个人与 CI 的只读检查可用 python tools/build_index.py --check。

## 权威记录

- Topic 的 STATUS.md 使用 YAML Frontmatter。需要 topic_id、category、status、execution_milestone 和 updated。可用 title、started 和 next_step 补充索引信息。
- 实验 README.md 的 Frontmatter 使用 experiment_id、topic_id 和 title，stage、finding、next_step 各用一句话概括状态、核心结论和下一步。索引从这些字段生成，详细依据留在 REPORT.md。PLAN.md 记录获准的科研问题和对照。
- topics/README.md 和各课题的 experiments/README.md 用 BEGIN GENERATED INDEX 与 END GENERATED INDEX HTML 注释围起生成区。人工正文、关系图和依据留在区域外。
- 如需报告自动核对的数值表，用 BEGIN GENERATED METRICS 与 END GENERATED METRICS HTML 注释围住生成区。现有 GPU39 诊断报告使用自身的记录和校验脚本。

## 单次运行

每个 Run 在实验目录下以 results/runs/<run_id>.json 单独存放。运行前可先在服务器使用 UTC 时间、主机 slug 与随机 UUID 分配 ID。未提供 ID 时 register_run.py 也可以分配。工具保护同 ID 的有效记录，对完全相同的重试登记保持幂等。历史记录使用 legacy- 前缀和 historical_gap，说明原记录缺少哪些数据。

新 Run 至少填写 experiment_id、run_id、kind、status、parent_run_ids、artifact_uri、git_commit、config_hash、command、model_revision、dataset_revision、evaluator_revision、hardware、environment、gpu_hours。实验数据包含 split 与样本定位。脏工作树通过 working_tree_hash 和 snapshot_uri 定位。状态支持 passed、failed、incomplete、unknown。类型支持 inference、evaluation、score-only、replay、analysis 和 historical。score-only 关联原推理 Run。每次独立重试关联原 Run，断点续跑的各次尝试在同一记录中分开注明。

source_records 可列出仓内原始记录的根相对路径。可选的 metrics 数组每项包括 name 和数字 value，并可注明 task、split、arm、unit、source。可选的 acceptance 对象保留验收细节。生成文件 results/runs.jsonl、metrics.csv 和 acceptance.json 由独立记录重建。

可选 evidence 数组记录 uri、retention 和 state。retention 可为 key、reproducible 或 temporary。state 可为 pending、persisted、available、missing 或 cleaned。标记为 persisted 前应从独立于运行实例的存储回读并核对，记录 persistent_uri、sha256、size_bytes 和 verified_at。CI 检查这些字段的完整性。远端对象的可用性与哈希通过持久化时的回读验收。

将工具输出中的链接问题修正到对应 Markdown。受保护的外部 MLLM 链接会单列计数，在干净检出上不访问该知识库。

## Run 身份与续跑

在第一条作业命令前执行 `python tools/register_run.py --new-id --host gpu39`，把输出写入仓外运行 manifest。所有 attempt 复用这个逻辑 ID，各自记录开始、结束、失败原因和独立日志。到达最终验收或决定停止时，再向 GitHub 登记一份包含各 attempt 位置的终态记录。已登记的失败或未完成工作重新立项时，使用新 Run ID 和父 Run 引用。登记工具对相同内容重试是幂等的。

在同一检出中，创建、登记与生成索引采用短时操作系统文件锁；进程退出会释放。跨服务器协作继续以先合入实验编号、按 Run 独立提交和合并后重建索引为准。
