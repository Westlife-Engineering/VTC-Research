# 两阶段训练数据

两档模型（256 / 64）共享同一份作者标注、对话顺序和图像树。Stage 1 与 Stage 2 的标注、图像目录和验收**完全解耦**：
- **Stage 1（558K）** 仅读 `$DATA_ROOT/LLaVA-Pretrain/blip_laion_cc_sbu_558k.json` 与 `$DATA_ROOT/LLaVA-Pretrain/images/`；
- **Stage 2（665K）** 仅读 `$DATA_ROOT/llava_v1_5_mix665k.json` 与 `$DATA_ROOT/{coco,gqa,ocr_vqa,textvqa,vg}/`（含纯文本 ShareGPT 和一图多条记录）。

**并行流水线**：优先完成 Stage 1（约 27.5 GB）下载、解压与独立验收；只要 Vicuna、训练环境和 Stage 1 数据就绪，即可启动 Stage 1 训练，同时在后台并行下载并解压 Stage 2 数据（暂存隔离在 `$DATA_ROOT/.e007-download`，与 `LLaVA-Pretrain/` 无写冲突）。训练目录固定 `DATA_ROOT=$HOME/vtc-assets/training/playground/data`。[上游 pretrain.sh](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/scripts/v1_5/pretrain.sh) · [上游图源与目录](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/README.md#visual-instruction-tuning)

## gpu41 静态与带宽核查（2026-12-10）

`local-measurement`。检查 `~/vtc-assets` 未见上述训练标注与整包图像。`gpu41` 到 `hf-mirror.com` 的固定快照 API 可读；对固定归档发 `curl -fsSL -r 0-65535 --max-filesize 65536 URL` 均返回 206：558K ZIP 首个图像成员为 `00001/000015879.jpg`（须解入 `LLaVA-Pretrain/images/`），五个 Stage 2 tar 均自带顶层目录（可直接解至 `DATA_ROOT`）。

| 原始训练图源 | 首选镜像归档（`sanaka87`） | 在成员头中读到的路径 | 大小 / SHA-256 |
|---|---|---|---|
| Stage 1 · LCS-558K | `liuhaotian/LLaVA-Pretrain` `images.zip` | `00001/000015879.jpg`（解入 `LLaVA-Pretrain/images/`） | 27.36 GB / `05459d8cb059bd32322b1c466c1cbd4568b09b1ce1db748425b7977236912660` |
| COCO train2017 | `coco.tar` | `coco/train2017/000000465545.jpg` | 19.41 GB / `26f6e4854fa8cf16c0b4b90383cba028f30cda1451366dc9a0a2e4a82602b32e` |
| GQA | `gqa.tar` | `gqa/images/n536881.jpg` | 22.09 GB / `c1ce800c5b6788d29d9c60b429099b11bf56a5f00b92736dda7cfffe9efa6a16` |
| OCR-VQA | `ocr_vqa.tar` | `ocr_vqa/images/810957310.jpg` | 8.05 GB / `dd3fde892994e0793e642f226f8985051038fbaa3325bdcf062698229d13fcf6` |
| TextVQA | `textvqa.tar` | `textvqa/train_images/3c4feae4abb40544.jpg` | 7.11 GB / `b02c8ad9bc3d215233a6f738d1c4a9d74756c34cbdccd0f1c7af5c97bed61d0e` |
| Visual Genome 两部分 | `vg.tar` | `vg/VG_100K/1159695.jpg`；包尾 64 KiB 含 `vg/VG_100K_2/2404815.jpg` | 15.41 GB / `2aba1a816b99f65d5171bc83519fe3167b9bac1f6b734a6c12f5f5243070b9c8` |

两份作者标注（必须单取作者原文件，勿用第三方镜像中 SHA 不同的同名 JSON）：
- Stage 1：`liuhaotian/LLaVA-Pretrain@70f9d1e5e1a697fe35830875cfc7de1dd590d727` `blip_laion_cc_sbu_558k.json`（0.18 GB，SHA-256 `fe0a999808f30dba5067297a1283d0937a0f519101298ad639d178d8564dfcd6`）
- Stage 2：`liuhaotian/LLaVA-Instruct-150K@011f884bcf152693aca1d531d067f31e748bea02` `llava_v1_5_mix665k.json`（1.03 GB，SHA-256 `ce959ce6e23073ee1cd1a8a2ef1c633768c10d4174327b8b2dc7113b91af6cf8`）

**带宽实测与下载策略参考**（`local-measurement`，2026-12-10 在 `gpu41` 6 秒有界测速）：
- **勿走论文原始官网直连**：COCO 官网 33 KB/s、Stanford GQA 官网 19 KB/s、Meta TextVQA 553 KB/s、`huggingface.co` 直连超时，且 OCR-VQA 原始外链大量失效。
- **`hf-mirror.com` 实测**：支持 HTTP 206 断点续传；单线程 `558K images.zip` ~3.17 MB/s、`ocr_vqa.tar` ~2.42 MB/s、`coco.tar` 波动至 0.35 MB/s；4 路并行 Range 拉 `coco.tar` 合计 ~4.0 MB/s（单路峰值 2.83 MB/s）。`modelscope.cn` 在 `gpu41` 亦直连可达。
- **不变量与执行自由度**：必须严格锁定的是**两份作者标注的 SHA-256、表内各归档文件的 SHA-256、目标目录树、以及最终每张引用图存在且可 PIL 解码**。切换下载工具（如并发 HTTP Range）或镜像源（如 ModelScope）时，**同一归档仍须精确匹配上表 SHA-256**——全路径存在且可解码仅能证明覆盖完整，不能证明图像内容逐字节相同。只有 OCR-VQA 出现少量缺图时，才按已锁定的 `kaiyuyue` 备用包逐项补齐并记录来源。下载并发度与断点续传工具由执行阶段按实时吞吐与限流灵活调整；若与 Stage 1 训练/测速并行，注意错开短跑测速时段并在日志注明是否有后台解包或多线程验图。

OCR-VQA 的目录名、扩展名和字符串 ID（含末尾 `X`，如 `ocr_vqa/images/187051811X.jpg`）须原样保留。若 `sanaka87/ocr_vqa.tar` 经全量覆盖检查出现少量缺图，备用 `kaiyuyue/llava-1.5-665k-instructions@f321f47bf67bf43969756ef22650e04ab367bcaa` 的 `train_split/ocr_vqa.tar.gz`（SHA-256 `f7e1d8b40dba44992ce60e97df3a6b3790a7eeaec6f47d8dedc53fbd8486fe2e`，内层顶目录为连字符 `ocr-vqa/`），仅在独立暂存目录解包后按原文件名补齐缺失项并记录来源。核查 API：[作者 558K](https://huggingface.co/api/datasets/liuhaotian/LLaVA-Pretrain/revision/70f9d1e5e1a697fe35830875cfc7de1dd590d727?blobs=true)、[作者 665K](https://huggingface.co/api/datasets/liuhaotian/LLaVA-Instruct-150K/revision/011f884bcf152693aca1d531d067f31e748bea02?blobs=true)、[sanaka 图像包](https://huggingface.co/api/datasets/sanaka87/LLaVA-Instruct-150K/revision/4a73daee7c0fd49c9fc92d3a46f80354bbdd6c16?blobs=true)、[kaiyuyue 后备包](https://huggingface.co/api/datasets/kaiyuyue/llava-1.5-665k-instructions/revision/f321f47bf67bf43969756ef22650e04ab367bcaa?blobs=true)。

## 分阶段下载、解压与独立验收（Tier 3，参考实现，`unverified`）

以下脚本给出 Stage 1 与 Stage 2 独立执行的参考路径（单流断点续传；执行时可替换为并发 Range 下载器以提速，但落盘后须过同一 SHA-256 校验与解包流程）。逐包解压成功后立即删除临时归档以控制磁盘峰值。

### Stage 1 数据（558K，优先交付）

```bash
set -euo pipefail
export DATA_ROOT=${DATA_ROOT:-$HOME/vtc-assets/training/playground/data}
scratch="$DATA_ROOT/.e007-download"
mkdir -p "$scratch" "$DATA_ROOT/LLaVA-Pretrain/images"
endpoint=${HF_ENDPOINT:-https://hf-mirror.com}
pre=liuhaotian/LLaVA-Pretrain/resolve/70f9d1e5e1a697fe35830875cfc7de1dd590d727

fetch() {
    local url=$1 target=$2 sha=$3
    if [[ -f "$target" ]]; then
        echo "$sha  $target" | sha256sum -c -
        return
    fi
    curl -fL --retry 6 --retry-delay 5 -C - "$endpoint/datasets/$url" -o "$target.part"
    echo "$sha  $target.part" | sha256sum -c -
    mv "$target.part" "$target"
}

j=blip_laion_cc_sbu_558k.json
fetch "$pre/$j" "$DATA_ROOT/LLaVA-Pretrain/$j" fe0a999808f30dba5067297a1283d0937a0f519101298ad639d178d8564dfcd6
fetch "$pre/images.zip" "$scratch/images.zip" 05459d8cb059bd32322b1c466c1cbd4568b09b1ce1db748425b7977236912660
unzip -oq "$scratch/images.zip" -d "$DATA_ROOT/LLaVA-Pretrain/images"
rm -- "$scratch/images.zip"
```

### Stage 2 数据（665K，可与 Stage 1 训练并行准备）

```bash
set -euo pipefail
export DATA_ROOT=${DATA_ROOT:-$HOME/vtc-assets/training/playground/data}
scratch="$DATA_ROOT/.e007-download"
mkdir -p "$scratch"
endpoint=${HF_ENDPOINT:-https://hf-mirror.com}
mix=liuhaotian/LLaVA-Instruct-150K/resolve/011f884bcf152693aca1d531d067f31e748bea02
imgs=sanaka87/LLaVA-Instruct-150K/resolve/4a73daee7c0fd49c9fc92d3a46f80354bbdd6c16

fetch() {
    local url=$1 target=$2 sha=$3
    if [[ -f "$target" ]]; then
        echo "$sha  $target" | sha256sum -c -
        return
    fi
    curl -fL --retry 6 --retry-delay 5 -C - "$endpoint/datasets/$url" -o "$target.part"
    echo "$sha  $target.part" | sha256sum -c -
    mv "$target.part" "$target"
}

j=llava_v1_5_mix665k.json
fetch "$mix/$j" "$DATA_ROOT/$j" ce959ce6e23073ee1cd1a8a2ef1c633768c10d4174327b8b2dc7113b91af6cf8
while read -r file digest; do
    fetch "$imgs/$file" "$scratch/$file" "$digest"
    tar --no-same-owner -xf "$scratch/$file" -C "$DATA_ROOT"
    rm -- "$scratch/$file"
done <<'PACKS'
coco.tar 26f6e4854fa8cf16c0b4b90383cba028f30cda1451366dc9a0a2e4a82602b32e
gqa.tar c1ce800c5b6788d29d9c60b429099b11bf56a5f00b92736dda7cfffe9efa6a16
textvqa.tar b02c8ad9bc3d215233a6f738d1c4a9d74756c34cbdccd0f1c7af5c97bed61d0e
vg.tar 2aba1a816b99f65d5171bc83519fe3167b9bac1f6b734a6c12f5f5243070b9c8
ocr_vqa.tar dd3fde892994e0793e642f226f8985051038fbaa3325bdcf062698229d13fcf6
PACKS
```

### 分阶段离线覆盖与全图解码验收

传参 `stage1`、`stage2` 或 `all`（按阶段独立验收，无需等另一阶段完成）。逐一验证每张唯一引用图像存在且可完整 PIL 解码，同时输出行数、纯文本数和唯一图数；可用多线程加速 CPU 解码。

```bash
python - stage1 <<'PY'  # 验收 Stage 2 时改为 stage2，全量改为 all
import concurrent.futures, json, os, sys
from pathlib import Path
from PIL import Image

stage = sys.argv[1]
root = Path(os.environ["DATA_ROOT"])
targets = {
    "stage1": [("LLaVA-Pretrain/blip_laion_cc_sbu_558k.json", root / "LLaVA-Pretrain/images")],
    "stage2": [("llava_v1_5_mix665k.json", root)],
}
selected = targets["stage1"] + targets["stage2"] if stage == "all" else targets[stage]

def check_one(item):
    images, rel = item
    try:
        with Image.open(images / rel) as im:
            im.load()
        return None
    except (OSError, ValueError) as err:
        return (rel, str(err))

for name, images in selected:
    rows = json.loads((root / name).read_bytes())
    paths = sorted({row["image"] for row in rows if "image" in row})
    print(name, "rows", len(rows), "text-only", sum("image" not in r for r in rows),
          "unique images", len(paths), flush=True)
    damaged = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        for err in pool.map(check_one, ((images, rel) for rel in paths), chunksize=256):
            if err is not None:
                damaged.append(err)
                if len(damaged) <= 20:
                    print("DAMAGED:", err[0], err[1], flush=True)
    if damaged:
        raise SystemExit(f"{len(damaged)} unresolved images in {name}")
    print("VERIFIED:", name, flush=True)
PY
```

## 数据磁盘预算

`estimate`。按发布对象字节：
- **Stage 1**：558K JSON（0.18 GB）+ `images.zip`（27.36 GB）≈ **27.54 GB（25.65 GiB）下载**；解压删包后留存约 **28–33 GiB**，解包峰值约 **60 GiB**。
- **Stage 2**：665K JSON（1.03 GB）+ 五个未压缩 tar（72.07 GB）≈ **73.10 GB（68.08 GiB）下载**；逐包解压删包后留存约 **72–82 GiB**，叠加最大单包 `gqa.tar`（20.58 GiB）暂存，单阶段峰值约 **105 GiB**。
- **两阶段合计**：首轮网络传输约 **100.64 GB（93.73 GiB）**，留存 **100–115 GiB**，逐包解包并及时删临时包预留 **145 GiB**（若同时保留全部原始归档则预留 **215 GiB**）。取得后用 `du -sh "$DATA_ROOT"` 记录实际占盘。gpu41 本次 `df -B1 /home` 余 1,220,262,092,800 字节（1.11 TiB）；该余量由共享用户共同使用。
## gpu41 实际落盘与验收（2026-12-10，`local-measurement`）

- **Stage 1（558K）**：`$DATA_ROOT/LLaVA-Pretrain` 实占 **28 GiB**；`stage1.pil.json` 验收 `558,128` 行、`0` 纯文本、`558,128` 唯一图、`0` 缺失、`0` 损坏。
- **Stage 2（665K）**：实占 **70 GiB**（`llava_v1_5_mix665k.json` 983 MiB + `coco` 19 GiB + `gqa` 21 GiB + `vg` 15 GiB + `ocr_vqa` 8.3 GiB + `textvqa` 6.7 GiB）；`$DATA_ROOT` 总占 **97 GiB**。`stage2.pil.json` 验收 `665,298` 行（纯文本 `40,688`）、`349,034` 唯一图（`coco` 88,524、`gqa` 72,140、`ocr_vqa` 80,000、`textvqa` 21,953、`vg` 86,417）、`0` 缺失、`0` 损坏。
- **OCR-VQA 备用包补图**：`sanaka87/ocr_vqa.tar` 解包后检出缺损项，按上文已锁定的 `kaiyuyue/llava-1.5-665k-instructions@f321f47bf67bf43969756ef22650e04ab367bcaa` `train_split/ocr_vqa.tar.gz` 补齐 **12,918** 张图，逐文件出处记录于 `$DATA_ROOT/.e007-download/ocr-fallback-provenance.jsonl`；验收凭证见同目录 `stage1.ready`、`stage2.ready`、`stage1.pil.json`、`stage2.pil.json`。
