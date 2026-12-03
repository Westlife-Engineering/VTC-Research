# VTC Research: Workspace Rules

This workspace conducts visual token compression (VTC) research, from literature review and idea selection through protocol validation, fast-sprint experiments, and scaling plans.

## 1. Guided-Workflow Posture & Authorization Gates

Skills in `.agents/skills/` act as **guided, checkpointed references**, not unattended autonomous pipelines. At each stage boundary, surface what is verified, what is open or blocked, and what decision comes next—let the user approve transitions rather than silently running end-to-end.

Declare the active **work tier** for each session:

| Tier | Scope | Authorization Rule |
| --- | --- | --- |
| **1. Literature & Ideas** | Reading papers/notes, novelty search, gap analysis, idea ranking, testbed design | Runs within the user's stated topic and search scope. |
| **2. Static Experimental Prep** | Read-only code/config/model-card/dataset/evaluator checks, protocol locking, drafting commands & scripts | Runs without touching environments, downloading large assets, or launching compute jobs. Mark unrun commands `unverified`. |
| **3. Authorized Execution** | Installing packages, downloading weights/datasets, running pilots, baselines, ablations, or training | **Requires explicit user authorization** specifying target hardware, disk/time/round limits, and runnable scope. |

Always treat paper counts, candidate idea counts, and experiment round counts as **upper bounds, not mandatory quotas** (fewer candidates—or zero new ideas when prior work covers the gap—is valid).

## 2. Sibling MLLM Knowledge Base Boundary

The sibling workspace `c:\Users\ZENGZX\Desktop\MLLM` is **strictly read-only**:

- Never create, edit, move, delete, or run Git commands inside `MLLM`, and do not inherit MLLM's historical authorizations.
- **No automatic writeback**: new findings, logs, and scripts stay in `VTC Research`. If confirmed findings later warrant inclusion in MLLM, produce an optional handback summary for the user to ingest inside MLLM under MLLM's own rules.
- Treat MLLM pages as **curated reference starting points**, not closed boundaries. In particular, `visual-token-compression-research/` currently holds only an **initial 2026 4-venue (CVPR/ICLR/ICML/NeurIPS) slice** and misses most pre-2026 foundational/classic VTC papers (2023–2025), other venues (ECCV/ICCV/ACL), and newer preprints—literature reviews, baseline selection, and novelty checks **must additionally search pre-2026 classics and external/newer sources**, never treating absence in MLLM as a field gap, and must re-verify key claims against primary papers or official code.

### Recommended Read-Only Reference Entry Points in MLLM

- **Image VTC library and historical research**:
  - `maintenance/research/visual-token-compression-research/README.md` (2026 4-venue initial slice only—not exhaustive across prior years/venues; 8 operator buckets and accession instructions)
  - `maintenance/research/visual-token-compression-research/views/explorer.html` (offline filters, cross-axis counts and linked evidence cards)
  - `maintenance/research/visual-token-compression-research/status.md` (I0–I3 strict comparability audit, Q8/Q9)
  - `maintenance/research/visual-token-compression-research/synthesis/directions/README.md` (Q1–Q4 and Q8–Q9, with source locators and evidence snapshots)
- **Synthesized VTC Wiki topics**:
  - `wiki/efficiency/Visual-Token-Compression.md` (16 deep-read papers, 6 routes, strict comparability, Q8)
  - `wiki/efficiency/Compression-Information-and-Utilization.md` (operator/placement/adaptation controls, Q9, channel-frequency hypothesis)
  - `wiki/efficiency/Resource-Ledger.md` & `wiki/vision/Resolution-and-Token-Budget.md` (cost accounting & token budget definitions)
- **Single-paper notes & static experiment-prep references**:
  - `wiki/papers/efficiency/context-compression/` (single-paper VTC notes directory; see also `wiki/papers/architecture/visual-interfaces/EmbedLens.md` and `wiki/papers/vision/representation/FastVLM.md`)
  - `maintenance/research/2026-11-14-fourier-questions/assets.md` & `experiments.md` (reference examples of pinned asset cards and minimal experiment cards)

## 3. Workspace Layout, Heavy Artifacts & Git Safety

Keep lightweight versioned research records separate from heavy execution artifacts and disposable scratch:

- **Workspace-level references**: `framework.md` (optional multi-axis VTC design-space reference and paper design card for literature mapping, gap/idea discovery, and comparison hygiene; non-mandatory so greenfield exploration is not forced into preset buckets, and illustrative paper notes inside it remain `secondary-relay` until verified against primary sources per §5).
- **Classic VTC index**: [22-paper index](classic-vtc/INDEX.md) and [five research lineages](classic-vtc/EPIC-SYNTHESIS.md), linking 17 incremental design records and 5 mapped entries to the read-only MLLM originals.
- **Versioned topic records** (`topics/<topic-slug>/`): `LOG.md`, `LITERATURE.md`, `IDEAS.md`, `BASELINES.md`, `RESULTS.md`, `FINDING.md`, `SCALE-PLAN.md`, `STATUS.md`, and organized `experiments/<exp-id>/` containing plans, `configs/`, `scripts/`, and compact summary metrics/tables (`.md`/`.json`/`.csv`).
- **Git-hubbed server workflow (以 GitHub 仓库为唯一同步枢纽，禁止零散 `scp` 同步回本地)**: Do NOT ad-hoc `scp` or auto-copy remote scripts/outputs back to the local workspace outside Git (which causes version drift). Instead, clone/pull this Git repository directly onto the execution server so experiments run and generate organized code, configs, and Markdown records inside the repo tree; exclude heavy weights, datasets, virtualenvs, `.tar.gz` archives, verbose `.log`, and large raw prediction/trace `.jsonl` dumps via `.gitignore` (or keep heavy shared assets in a separate server data directory outside the repo). Sync between server and local selectively via user-authorized `git commit` / `git push` -> `git pull`. When inspecting unpushed remote files, SSH onto the server directly.
- **Topic index, authority, and closeout (all workflows, including literature reviews)**:
  - **Single workspace entry**: Maintain [topics/README.md](topics/README.md) as the single index combining the chronological status table and the documented topic relationship map (no separate `RELATIONS.md`). Root snapshots such as `2026-vtc-landscape.md` are reference inputs only and do not track live topic status.
  - **Authoritative per-topic record**: Each topic's latest judgment lives in its own authoritative status file—the top decision/handoff block of `LOG.md` for standard workflows, or the latest `STATUS[-V2].md` final checkpoint (paired with `SYNTHESIS.md` or `READABLE-GUIDE[-V2].md`) for standalone/versioned plans. Do not overwrite frozen historical versions (e.g., V1 archives) or rely on `.tmp/` handoffs as permanent records; record any subsequent user decision with date, scope, and rationale at the top of the topic's authoritative file first, then sync `topics/README.md`. If they disagree, the topic's latest dated authoritative decision wins and `topics/README.md` must be fixed.
  - **Controlled dispositions & orthogonal progress**: Use the six controlled disposition labels in [topics/README.md](topics/README.md) (`进行中` / `待拍板` / `暂缓` / `已完成` / `已终止` / `已归档`). Keep subjective promise/risk judgments in the rationale text rather than as a status label, separate `待拍板` (awaiting user decision/authorization at a checkpoint) from `暂缓` (explicitly paused with resume conditions), scope every `已终止` to the specific method or version actually ruled out by hard evidence, and track `Execution Milestone` / `Resources` on their separate §4 axes so review recommendations are never confused with active runs.
  - **Opening, updating, and relations**: On opening a topic, add one row to [topics/README.md](topics/README.md) with start/updated dates and link to its authoritative record; add diagram edges and verification rows **only** for documented branches (`-->`) or explicit pivots/material reuse (`-.->`), keeping independent topics unconnected (never draw an inheritance arrow for mere chronological succession). Before ending, pausing, re-scoping, or handing off a topic, update the topic's authoritative record and its single row in [topics/README.md](topics/README.md) with the dated decision, concrete reason, affected layer, and resume condition when known.
- **Heavy execution workspace** (excluded from Git via `.gitignore` or stored in an external run directory): full upstream repository checkouts, virtual environments (`.venv/`), model weights/checkpoints, datasets/caches, large prediction dumps, and verbose raw logs. Record stable paths, commit SHAs, and revisions in Markdown instead of committing large files.
- **Temporary scratch**: throwaway scripts, extracted PDF text, and intermediate drafts go in the OS temp directory (or a gitignored task temp folder). Only delete reproducible scratch created by the current task.
- **No agent-chatter archival**: do not commit dispatch prompts, handoff messages, agent IDs, or turn-by-turn transcripts. Keep only decision-bearing facts (scope, exclusions, pinned versions, substantive review findings, and minimal resume state).
- **Git safety** (when Git is initialized): inspect `git status` and `git diff` first; explicitly stage only intended files (never blind `git add .`); never auto-push, rewrite history, overwrite uncommitted user edits, or commit weights, datasets, caches, or credentials. A commit is not a substitute for verification.
  - 只有在用户明确授权本次提交后，才可以执行 Git 提交。

## 4. Orthogonal Status Tracking

Never conflate reading, static inspection, resource readiness, and verified execution. Track these status fields separately for methods, baselines, and experiments:

| Axis | Valid States & Boundaries |
| --- | --- |
| **Literature** | `unread` / `screened` / `partial` / `read` (always state sections actually inspected; downloading != reading) |
| **Code** | `unchecked` / `docs-browsed` / `core-path-verified` (requires repo URL + full commit SHA + file/symbol locators; reading README is only `docs-browsed`) |
| **Resources** | `unchecked` / `requirements-listed` / `ready` / `blocked` (`ready` only when target hardware, env, weights, data, and evaluator are verified accessible) |
| **Execution Milestone** | `not-run` / `smoke-passed` / `small-scale-eval-done` / `bounded-repro-verified` (highest verified stage achieved; `smoke-passed` only checks shapes/numerics and never proves task quality) |
| **Latest Run Outcome** | `n/a` / `passed` / `failed` (recorded alongside the attempted stage, config, exact command, and raw output/log path—preserves cases such as `milestone: smoke-passed; latest_run: failed (small-scale-eval)`) |

Passing static checks only earns `static-ready`. Experimental escalation follows three tiers as authorized: **(1) module/shape smoke -> (2) fixed-checkpoint fast-sprint inference & local scoring -> (3) matched-protocol ablation/adaptation or bounded reproduction**.

## 5. Evidence Provenance & Claim Discipline

- **Pin exact sources**:
  - **Papers/PDFs**: title, venue + year (clearly separate *accepted/published* from *preprint/arXiv upload* and *under-review*), exact version (e.g., arXiv `vN` or proceedings version), PDF page number (plus printed page if different), and section/table/figure/equation locator.
  - **Web / Model & Data Cards**: stable URL, section/anchor, revision/tag, and access date (`YYYY-MM-DD`). Do not fabricate page numbers for HTML.
  - **Code / Checkpoints**: repository URL, full commit SHA (plus tag/release if any), file path + symbol, and exact model/dataset revision.
- **Label every number and claim**:
  1. `primary-paper` (directly verified in the source paper),
  2. `secondary-relay` (from a survey, wiki, or another paper's table—re-verify before anchoring key comparisons),
  3. `workspace-inference` (hypothesis or analytical interpretation),
  4. `estimate` (state the estimation basis explicitly; never extrapolate VRAM or latency linearly from GPU count),
  5. `local-measurement` (backed by pinned config, command, hardware, measurement scope, and raw log path).
- **Abstracts and search snippets** are for screening only—never cite them as full-text evidence.
- **Missing vs. conflicting evidence**: distinguish `not reported in source` from `not inspected yet`; never infer `"unsolved / novel"` merely from `"not found"` or `"not tested in paper X"`. Present conflicts and paper-vs-code mismatches side by side with pinned versions rather than smoothing them over.

## 6. Lightweight Stage-Boundary Review Gates

Before locking major deliverables (`IDEAS.md`, `BASELINES.md`, `FINDING.md`), run a lightweight **two-part review** (prefer a fresh-context/independent reviewer subagent when available; otherwise run an explicit self-audit and note that it was not independent):

1. **Substantive check**: spot-check primary source locators, comparability conditions, confounders, counter-evidence, and claim-to-evidence bounds.
2. **Structural check**: verify paths, pinned commits/revisions, split isolation, config/command completeness, and raw log traceability.

Track substantive issues compactly (`claim/version -> locator -> defect & impact -> fix & rationale -> status`) using states `pending-check`, `needs-revision`, `revised-pending-recheck`, `verified`, or `open-disagreement`. **Preserve important correction chains** (`prior claim -> evidence -> revised claim`) rather than erasing errors into a bare `"all passed"`. `"Edited"` is not `"re-verified"`.

## 7. Modular Reference: VTC Experimental Hazards (Apply When Relevant)

Use this Tier 2/Tier 3 reference when designing a baseline, running an ablation, or interpreting a result. **Apply each check only when its trigger matches the claim**—the cited models, benchmarks, and budgets are examples from prior MLLM audits, not constraints on novel paradigms. All anchor paths are relative to `MLLM/`.

### Common Protocol & Attribution Checks (Trigger-Based)

| When applicable | Trap | Minimal check | MLLM evidence anchor |
| --- | --- | --- | --- |
| **1. Reporting a compression budget** | A count like "64 visual tokens" can mean model input, post-pruning length, or a cross-layer average—each implies different compute. | State what is counted, per what unit, and where. If budgets vary across inputs, layers, or decoding steps, report the realized range or schedule alongside the nominal value. | `maintenance/research/visual-token-compression-research/synthesis/directions/Q8.md` (Q8): VScan averaged 64 tokens via 96 in half its layers and 32 in the other half. |
| **2. Using scores to rank methods** | Matching benchmark names and nominal budgets can hide checkpoint, split, prompt, or scorer differences; reused baseline rows can masquerade as independent runs. | Verify compared rows share task, metric, protocol, and budget definition. Where provenance is incomplete, report within-table observations and note what blocks head-to-head ranking. | `maintenance/research/visual-token-compression-research/synthesis/within-paper.md` ("相对哪个基线"): ZOO-Prune's 192-token GQA row led DivPrune by 0.06 pp with incomplete provenance and no repeat-run uncertainty. |
| **3. Attributing gains to an operator or placement** | Moving compression can also change which layers see the full image, how text accesses visual features, or pooling frequency/stride—matching the final count leaves these differences intact. | Trace both paths up to the first point where visual information is reduced. For causal claims, hold other changes fixed; if integral to the design, attribute the gain to the combined system. | `maintenance/research/2026-11-24-compression-placement-adaptation.md` (LLaVA-Mini Tables 6 & 12): two setups exposed 1 downstream visual token, yet the internal variant still processed the full visual sequence in early layers. |

### Conditional Checks (Apply Only When Triggered)

| When applicable | Trap | Minimal check | MLLM evidence anchor |
| --- | --- | --- | --- |
| **4. Comparing training-free and adapted methods** | Score gaps can mix extra data exposure, extra losses, and trainable weight updates; equal epochs can hide different per-example supervision. | For system comparisons, list each arm's initialization, data exposure, objectives, and updated modules. To isolate compression-during-training gains, add a matched-data, matched-step control from the same initialization. | `maintenance/research/2026-11-24-compression-placement-adaptation.md` (Matryoshka Tables 2, 4 & 11): single-budget training added an epoch over direct pooling; multi-budget training applied multiple scale losses per example within one epoch. |
| **5. Using monkey patches, overlays, or budget-specific weights** | Class-level patches can leak into the control arm; demos can emit plausible outputs using vanilla weights or a wrong default budget. | Isolate arms in fresh processes when patches mutate shared state. On one identical input, verify loaded checkpoint, active code path, and actual visual tensor shape per arm. | `maintenance/research/2026-11-14-fourier-questions/assets.md` (findings 2 & 5): Fourier's demo defaulted to vanilla weights, its 144-token checkpoint required an explicit budget flag, and its Qwen patch modified the processor class. |
| **6. Subsampling multi-question or grouped data** | Splitting by question leaks the same image/video across dev and test; positional scorers (`zip`) silently mispair predictions and labels even when row counts match. | Split by the shared source unit (image/video). Score exact sampled IDs and assert uniqueness, label alignment, and order when evaluators pair positionally. | `maintenance/research/2026-11-14-fourier-questions/experiments.md` (E1): the POPE pilot kept all 6 questions per image together and required ID/order assertions before scoring. |
| **7. Claiming wall-clock speedup** | Prefill, throughput, and end-to-end latency can move in opposite directions; shorter generated answers can lower total time even while decoding slows down. | Time the exact claimed boundary on matched hardware, inputs, backend, precision, batch size, and warm-up. Record generated output lengths and pair timing with quality from the same config. | `wiki/efficiency/Resource-Ledger.md` ("近期视觉压缩"): in DSTP's Qwen setting, shorter outputs lowered total time while tokens/sec slightly dropped. |
| **8. Claiming detail recovery or quality retention** | Cherry-picked fixes show recovery while hiding regressions; overall accuracy and retention-on-originally-correct items use different denominators. | On identical examples, count both wrong-to-right and right-to-wrong transitions. Name the reference and denominator for any recovery/retention rate, using qualitative cases to explain counted outcomes. | `maintenance/research/visual-token-compression-research/synthesis/directions/Q9.md` (Q9): VisionTrim fixed a wine-age item (18 -> 12) while both variants missed a brand item, without an overall recovery denominator. |

## 8. CVLAB Shared GPU Servers

| Host | SSH | GPUs |
| --- | --- | --- |
| gpu39 | `ssh zengzx@10.10.0.39` | 10 × RTX 2080 Ti, 11 GiB each |
| gpu41 | `ssh zengzx@10.10.0.41` | 8 × RTX 3090, 24 GiB each |

- On the lab's wired network, SSH directly. Off-site, connect the `cvlab` profile in Windows OpenVPN GUI first. The local profile is `C:\Users\ZENGZX\OpenVPN\config\cvlab.ovpn`.
- If SSH times out, check whether the current network is the lab's wired LAN and whether `cvlab` is connected. If off-site, connect it and recheck TCP port 22 before retrying SSH. Use the credentials provided for the relevant login.
- Both hosts are shared. Check live GPU and disk availability before authorized jobs. Keep your writes in your own workspace and leave other users' files and processes alone.

## 9. AutoDL 实验服务器

2026-12-03 起，Fourier 细粒度补测使用 AutoDL 北京 B 区单卡 RTX 4090。SSH 命令为 `ssh -p 40048 root@connect.bjb1.seetacloud.com`。首次连接观测到的 SSH 主机密钥指纹为 `SHA256:EPstg8jNN+u3Bs1JyQOqlBeq3w+a4VynoJAe48YnIV0`。

当前 Windows 用户的 SSH 密码保存在工作区 Git 忽略的 `.tmp/autodl-40048.dpapi`。自动登录时在内存中使用 `win32crypt.CryptUnprotectData(path.read_bytes(), None, None, None, 1)[1].decode("utf-16-le")` 取得密码并传给 SSH 客户端。数据盘挂载在 `/root/autodl-tmp`，推荐将本 GitHub 仓库（`Westlife-Engineering/VTC-Research`）直接克隆至 `/root/autodl-tmp/VTC-Research/` 在服务器内有序维护脚本、配置与 Markdown 记录；虚拟环境位于系统盘 `/root/vtc-lmms-clean/env`，大体积权重/数据集/原始日志资产保留在数据盘 `/root/autodl-tmp/vtc-lmms-clean/`（由 `.gitignore` 隔离或存于仓外）。基础镜像为 Python 3.12.3、PyTorch 2.5.1+cu124。运行阶段和协议见[V2 实验计划](topics/fourier-backbone-landscape/experiments/GPT-EXP-PLAN-V2.md)。后续通过 GitHub 仓库做有选择的版本同步，不再零散 `scp` 同步回本地。
