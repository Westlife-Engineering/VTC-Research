"""E009's five arms on the pinned unpatched Qwen2.5-VL-3B host."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
INDUSTRIAL = HERE.parents[2] / "industrial-visual-routing/experiments"
E007 = INDUSTRIAL / "E007-native-resolution-routing"
E006 = INDUSTRIAL / "E006-diversity-anomaly-suppression"
EXPERT_ROOT = Path.home() / "VTC-Research-routing-E006/.tmp/e006/expert"
sys.path.insert(0, str(E007))

from e007 import select
from e007.common import ANSWER, D1_NEIGHBORS, EPSILON_FLOOR, IMAGE_TOKEN, digest, sha256_bytes
from e007.data import check_image
from e007.features import (
    leave_image_out, local_stats, loo_distances, normalize, patch_scores,
    residual_profile, stable_neighbors, tensor_hash, unit_rows,
)
from e007.replay import BRANCH, ROUTES, SIGNALS, carried, route
from e007.signals import SignalModel, concentration, fields, round_ratio

GRID = 24
CELLS = GRID * GRID
SIDE = 672
KEEP = 256
TAPS = (8, 16, 24)
BLOCK_DIM = 1280
MERGER_DIM = 2048
P61 = ROUTES["P61_160510"]
ACTIONS = {
    "L_LR": "X_RO_2_LR",
    "L_FO": "X_RO_2_FO",
    "U_FR": "X_OO_8_FR",
    "U_FO": "X_OO_8_FO",
    "B_A5_3": "A5_side_3",
}
REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"


def cp_pair(keep):
    return round_ratio(1, 4, keep), keep


def ordered_indices(indices, keep=KEEP):
    indices = np.asarray(indices)
    if (indices.shape != (keep,) or not np.issubdtype(indices.dtype, np.integer)
            or len(np.unique(indices)) != keep or indices.min() < 0 or indices.max() >= CELLS):
        raise ValueError("Invalid unique original raster index set")
    return np.sort(indices).astype(np.int64)


def p61_decision(signals, divergence, keep):
    class Query:
        cells = np.array([CELLS])
        sig = np.array([[signals[k] for k in SIGNALS]], dtype=np.float64)

        def x_at(self, k):
            return np.asarray(divergence)[k - 1]

    q = Query()
    q.keep = np.array([keep], dtype=np.int64)
    result = BRANCH[int(route(q, P61, variant="default")[0])]
    prefix, swap, _ = P61["swap"]
    prefix = int(carried(prefix, keep, "scaled"))
    return dict(branch=result, action=ACTIONS[result], pkb=float(signals["pkb"]),
                ms=float(signals["ms"]), cp31=float(signals["cp31"]),
                prefix_position=prefix, prefix_divergence=int(divergence[prefix - 1]),
                swap_threshold=int(carried(swap, keep, "scaled")), cp_pair=list(cp_pair(keep)))


def dino_map(raw):
    if raw.shape != (48, 48) or not np.isfinite(raw).all():
        raise ValueError("Expected a finite DINOv2 48 × 48 patch grid")
    # Exact E006 expert_maps.selection_maps DINO branch.
    return raw.reshape(GRID, 2, GRID, 2).max(axis=(1, 3))


def ap_map(layer16, first_reference_similarity):
    return layer16 * (np.float32(0.5) + np.float32(0.5) * first_reference_similarity)


def reference_binding(samples):
    if not 2 <= len(samples) <= 32:
        raise ValueError("A product requires 2 to 32 normal reference images")
    ids, products = {row["id"] for row in samples}, {(row["source"], row["category"]) for row in samples}
    if (len(ids) != len(samples) or len(products) != 1
            or any(row.get("gold", 0) or row.get("split", "dev") != "dev" for row in samples)):
        raise ValueError("Wrong or repeated reference image IDs, product, or split")
    return [dict(id=row["id"], sha256=row["sha256"], pixel_sha=row["pixel_sha"]) for row in samples]


def token_positions(input_ids, indices):
    ids = input_ids[0]
    visual = ids == IMAGE_TOKEN
    visual_positions = torch.nonzero(visual).flatten()
    text_positions = torch.nonzero(~visual).flatten()
    if len(visual_positions) != CELLS or not bool(torch.all(torch.diff(visual_positions) == 1)):
        raise ValueError("Expected 576 contiguous visual placeholders")
    if indices is None:
        return torch.arange(ids.numel(), device=ids.device)
    pick = torch.as_tensor(ordered_indices(indices), dtype=torch.long, device=ids.device)
    selected = visual_positions.index_select(0, pick)
    keep = torch.cat((selected, text_positions)).sort().values
    if not (torch.equal(keep[visual[keep]], selected) and torch.equal(keep[~visual[keep]], text_positions)):
        raise ValueError("Compaction changed original visual or text order")
    return keep


class Dino:
    """E006 AnomalyDINO preprocessing, frozen model and CPU exact FAISS retrieval."""

    def __init__(self, device, root):
        if str(E006) not in sys.path:
            sys.path.append(str(E006))
        if str(root / "isolated") not in sys.path:
            sys.path.append(str(root / "isolated"))
        from expert_assets import fingerprint, register_sources, verify_assets

        os.environ["XFORMERS_DISABLED"] = "1"
        self.assets = verify_assets(root)
        register_sources(root)
        from expert import dino_embedding, load_dino, make_index, protocol_info, runtime_info
        import faiss

        self.faiss = faiss
        self.pool = ThreadPoolExecutor(16, initializer=faiss.omp_set_num_threads, initargs=(1,))
        threads = min(4, int(os.environ.get("OMP_NUM_THREADS", "1")))
        faiss.omp_set_num_threads(threads)
        self.root = root
        self.embedding = dino_embedding
        self.make_index = make_index
        self.fingerprint = fingerprint
        self.protocol = protocol_info(self.assets, runtime_info(device, threads))
        self.model = load_dino(root, self.assets, device)

    def encode(self, image):
        began = perf_counter()
        features = self.embedding(self.model, image)
        elapsed = perf_counter() - began
        self.faiss.normalize_L2(features)
        if not np.isfinite(features).all():
            raise ValueError("Nonfinite DINOv2 patch features")
        return features, elapsed

    def query(self, image, index, smoke):
        features, seconds = self.encode(image)
        # All 48² queries scan the entire bank. Parallelize independent rows only.
        blocks = self.pool.map(lambda block: index.search(block, 1), np.split(features, 16))
        distance, ids = (np.concatenate(parts) for parts in zip(*blocks))
        if smoke:
            serial, serial_ids = index.search(features, 1)
            assert np.array_equal(serial, distance) and np.array_equal(serial_ids, ids)
        if (ids < 0).any():
            raise ValueError("DINOv2 search returned a missing reference index")
        return dino_map(distance.reshape(48, 48) / 2), seconds


class Engine:
    def __init__(self, cfg):
        from e007.vision import import_qwen, Engine as PriorEngine
        from transformers import AutoConfig

        if cfg["keep"] != KEEP:
            raise ValueError("E009 requires keep=256")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.q = import_qwen()
        self.vanilla = Path(cfg["vanilla"]).resolve(strict=True)
        config = AutoConfig.from_pretrained(self.vanilla, local_files_only=True)
        if (config.hidden_size, config.num_hidden_layers, config.vision_config.depth) != (MERGER_DIM, 36, 32):
            raise ValueError("Unexpected Qwen2.5-VL-3B model structure")
        self.model, self.processor, self.tokenizer = self.q.load_model(
            str(self.vanilla), attention_implementation="sdpa",
        )
        self.vi, self.lm = self.model.visual, self.model.model
        self.device = self.model.device
        self.factor = self.processor.image_processor.merge_size * self.processor.image_processor.patch_size
        self._order = {}
        self.raster_order = PriorEngine.raster_order.__get__(self)
        token_ids = tuple(self.tokenizer.encode(word, add_special_tokens=False) for word in ("Yes", "No"))
        if token_ids != tuple([token] for token in ANSWER):
            raise ValueError(f"Unexpected Yes/No tokenization {token_ids}")
        assert not getattr(type(self.processor), "_fourier_compressor_patched", False)
        assert not getattr(self.vi, "_fourier_compressor_patched", False)
        self.dino_root = Path(cfg.get("dino_root", EXPERT_ROOT))
        self.dino = None
        self.current = None
        self.library = None
        self.kernel_hash = select.kernel_sha()
        if (self.factor != 28 or self.model.config.image_token_id != IMAGE_TOKEN
                or self.model.training or self.model.dtype != torch.bfloat16
                or self.model.config._attn_implementation != "sdpa"
                or type(self.vi.blocks[0].attn).__name__ != "Qwen2_5_VLVisionSdpaAttention"
                or type(self.lm.layers[0].self_attn).__name__ != "Qwen2_5_VLSdpaAttention"):
            raise ValueError("Unexpected Qwen token or attention protocol")
        # Bind the E007 selector build cache to this E009 run, outside the source worktree.
        if cfg.get("root"):
            select.R = Path(cfg["root"]).resolve()

    def prepare(self, sample, image, smoke=False):
        resized = image.resize((SIDE, SIDE), Image.Resampling.BICUBIC)
        prompt = self.processor.apply_chat_template(
            [dict(role="user", content=[dict(type="image", image=resized),
                                        dict(type="text", text=sample["prompt"])])],
            tokenize=False, add_generation_prompt=True,
        )
        data = self.processor(text=[prompt], images=[resized], return_tensors="pt")
        if data["image_grid_thw"].tolist() != [[1, 48, 48]] or data["pixel_values"].shape != (4 * CELLS, 1176):
            raise ValueError("Processor changed the E009 image grid")
        pixels = data["pixel_values"].to(device=self.device, dtype=torch.bfloat16)
        ids = data["input_ids"].to(self.device)
        mask = data["attention_mask"].to(self.device)
        grid = data["image_grid_thw"].to(self.device)
        pos = self.q._build_position_ids(self.model, data, ids, mask, grid)
        if tuple(pos.shape) != (3, 1, ids.shape[1]) or int(mask.sum()) != ids.shape[1]:
            raise ValueError("Unexpected M-RoPE positions or B1 mask")
        order = token_positions(ids, None)
        if smoke:
            raw = self.tokenizer.encode(prompt, add_special_tokens=False)
            for word, token in zip(("Yes", "No"), ANSWER, strict=True):
                assert self.tokenizer.encode(prompt + word, add_special_tokens=False) == raw + [token]
        blocks = {}

        def tap(layer):
            def capture(module, args, output):
                blocks[layer] = output
            return capture

        capture_layers = (*TAPS, 32) if smoke else TAPS
        handles = [self.vi.blocks[i - 1].register_forward_hook(tap(i)) for i in capture_layers]
        try:
            visual = self.vi(pixels, grid_thw=grid)
        finally:
            for handle in handles:
                handle.remove()
        inv = self.raster_order(GRID, GRID)
        if visual.shape != (CELLS, MERGER_DIM) or visual.dtype != torch.bfloat16:
            raise ValueError("Unexpected merger features")
        if smoke and not torch.equal(self.vi.merger(blocks.pop(32)).index_select(0, inv), visual):
            raise ValueError("Vision window-to-raster order mismatch")
        if any(value.shape != (4 * CELLS, BLOCK_DIM) or value.dtype != torch.bfloat16
               for value in blocks.values()) or tuple(blocks) != TAPS:
            raise ValueError("Vision tap layer, dtype, or width drift")
        blocks = {layer: value.reshape(CELLS, 4, BLOCK_DIM).index_select(0, inv).reshape(-1, BLOCK_DIM)
                  for layer, value in blocks.items()}
        embeds = self.model.get_input_embeddings()(ids)
        embeds[ids == IMAGE_TOKEN] = visual
        return dict(ids=ids, mask=mask, grid=grid, pos=pos, pixels=pixels, embeds=embeds, blocks=blocks,
                    visual=visual, text=len(order) - CELLS, pixel_hash=tensor_hash(pixels),
                    prompt_hash=sha256_bytes(prompt.encode("utf-8")))

    @torch.inference_mode()
    def bank(self, samples):
        from e007.common import sha256_file

        began = perf_counter()
        binding = reference_binding(samples)
        source, category = samples[0]["source"], samples[0]["category"]
        self.current = self.library = None
        if self.dino is None:
            self.dino = Dino(self.device, self.dino_root)
        merger, layers, dino_rows = [], {layer: [] for layer in TAPS}, []
        cache_dir = self.dino_root / "banks/formal" / source / category
        dino_index, dino_evidence = self.cached_dino(cache_dir, binding, source, category)
        dino_seconds = 0.0
        for sample in samples:
            with check_image(sample) as image:
                prep = self.prepare(sample, image)
                merger.append(prep["visual"])
                for layer in TAPS:
                    layers[layer].append(prep["blocks"][layer])
                if dino_index is None:
                    rows, seconds = self.dino.encode(image)
                    dino_rows.append(rows)
                    dino_seconds += seconds
        raw_merger = torch.cat(merger)
        unit = unit_rows(raw_merger)
        loo = loo_distances(unit, rows=CELLS)
        raw_layers = {layer: torch.cat(values) for layer, values in layers.items()}
        normal_maps = [loo.cpu().numpy()]
        for layer in TAPS:
            layer_bank = normalize(raw_layers[layer]).reshape(len(samples), 4 * CELLS, BLOCK_DIM)
            normal_maps.append(leave_image_out(layer_bank))
            del layer_bank
        normal_maps = np.stack(normal_maps, axis=1).astype(np.float32)
        model = SignalModel(normal_maps, CELLS)
        window = local_stats(loo, 3, (GRID, GRID)).to(self.device)
        if dino_index is None:
            dino_index = self.dino.make_index(np.concatenate(dino_rows, axis=0))
            snapshot = self.dino.faiss.serialize_index(dino_index)
            dino_evidence = dict(cache_hit=False, sha256=sha256_bytes(memoryview(snapshot)),
                                 bytes=int(snapshot.nbytes))
        qwen_bytes = sum(v.numel() * v.element_size() for v in (unit, window, *raw_layers.values()))
        hashes = dict(merger=tensor_hash(raw_merger), **{f"layer{n}": tensor_hash(t) for n, t in raw_layers.items()})
        qwen_hash = digest(dict(revision=REVISION, references=binding, features=hashes,
                                normal_maps=sha256_bytes(normal_maps.tobytes()), window=tensor_hash(window)))
        self.library = dict(unit=unit, layers=raw_layers, model=model, window=window, dino=dino_index,
                            qwen_hash=qwen_hash, dino_hash=dino_evidence["sha256"])
        self.current = (source, category)
        return dict(seconds=perf_counter() - began, bytes=qwen_bytes + dino_evidence["bytes"],
                    qwen_bytes=qwen_bytes, qwen_sha256=qwen_hash,
                    dino_bytes=dino_evidence["bytes"], dino=dino_evidence, dino_seconds=dino_seconds,
                    references=binding, reference_sha256=digest(binding), taps=list(TAPS),
                    dimensions=dict(merger=MERGER_DIM, block=BLOCK_DIM, dino=384), signals=model.state())

    def cached_dino(self, path, binding, source, category):
        # Only manifests whose complete E006 protocol verifies against the current runtime
        # can source a bank. All other banks are recomputed from the pinned assets.
        import json
        from e007.common import sha256_file

        path = path.resolve()
        manifest = path / "bank.json"
        if not manifest.is_file():
            return None, None
        meta = json.loads(manifest.read_bytes())
        expected = dict(dataset=source, product=category, references=binding,
                        protocol_sha256=self.dino.fingerprint(self.dino.protocol))
        if meta["binding"] != expected or meta["binding_sha256"] != self.dino.fingerprint(expected):
            return None, None
        record = meta["files"]["dino.index"]
        index_file = path / "dino.index"
        if index_file.stat().st_size != record["bytes"] or sha256_file(index_file) != record["sha256"]:
            raise ValueError(f"DINO cached bank byte verification failed: {index_file}")
        bank = self.dino.faiss.read_index(str(index_file))
        if ([bank.ntotal, bank.d] != [len(binding) * 48 * 48, 384]
                or bank.metric_type != self.dino.faiss.METRIC_L2):
            raise ValueError("Unexpected DINO index geometry or distance metric")
        return bank, dict(cache_hit=True, sha256=record["sha256"], bytes=record["bytes"], path=str(index_file),
                          bank_manifest_sha256=sha256_file(manifest))

    def readout(self, prep, indices, smoke):
        keep = token_positions(prep["ids"], indices)
        pos = prep["pos"].index_select(2, keep)
        first = []

        def observe(module, args):
            first.append(int(args[0].shape[1]))

        h = self.lm.layers[0].register_forward_pre_hook(observe)
        try:
            logits = self.model(
                inputs_embeds=prep["embeds"].index_select(1, keep),
                attention_mask=prep["mask"].index_select(1, keep),
                position_ids=pos, use_cache=True,
            ).logits[0, -1]
        finally:
            h.remove()
        count = CELLS if indices is None else KEEP
        if first != [prep["text"] + count] or not bool(torch.isfinite(logits).all()):
            raise ValueError("Wrong first-layer sequence length or nonfinite logits")
        lp = torch.log_softmax(logits.float(), dim=-1)
        yes, no = [float(lp[i]) for i in ANSWER]
        evidence = {}
        if smoke and indices is None:
            direct = self.model(input_ids=prep["ids"], attention_mask=prep["mask"], pixel_values=prep["pixels"],
                                image_grid_thw=prep["grid"], use_cache=True).logits[0, -1]
            if not torch.equal(direct, logits):
                raise ValueError("Unpruned first-answer logits differ from the original model")
            evidence["dense_model_exact"] = True
        if indices is not None:
            evidence["selected"] = indices.tolist()
        return dict(yes=yes, no=no, score=yes - no, yes_id=ANSWER[0], no_id=ANSWER[1],
                    tokens=count, text_tokens=prep["text"], first_length=first[0],
                    position_hash=tensor_hash(pos), pixel_hash=prep["pixel_hash"],
                    prompt_hash=prep["prompt_hash"], **evidence)

    @torch.inference_mode()
    def infer(self, sample, smoke=False):
        if self.current != (sample["source"], sample["category"]):
            raise ValueError("Query product does not match the active reference bank")
        library = self.library
        started = perf_counter()
        with check_image(sample) as image:
            prep = self.prepare(sample, image, smoke=smoke)
            self.sync()
            shared_seconds = perf_counter() - started
            began = perf_counter()
            dino, dino_seconds = self.dino.query(image, library["dino"], smoke)
            dino_pick = ordered_indices(select.stable_top(dino.ravel(), KEEP))
            dino_elapsed = perf_counter() - began
        began = perf_counter()
        unit = normalize(prep["visual"])
        matrix = (unit @ unit.T).cpu().numpy()
        distance = np.float32(1) - matrix
        div_pick, _ = select.trajectory(GRID, GRID, distance, matrix, np.zeros(CELLS, dtype=np.float32), k=KEEP, lam=0.0)
        div_pick = ordered_indices(div_pick)
        div_elapsed = perf_counter() - began
        began = perf_counter()
        block16, ref16 = patch_scores(prep["blocks"][16], library["layers"][16], CELLS, template=True)
        block16, ref16 = block16.cpu().numpy(), ref16.cpu().numpy()
        ap = ap_map(block16, ref16)
        ap_pick = ordered_indices(select.stable_top(ap, KEEP))
        ap_elapsed = perf_counter() - began

        began = perf_counter()
        a0, _, nearest = stable_neighbors(unit, library["unit"])
        _, residual, fallback = residual_profile(unit, library["unit"], nearest, D1_NEIGHBORS)
        blocks = {layer: patch_scores(prep["blocks"][layer], library["layers"][layer], CELLS)[0].cpu().numpy()
                  for layer in (8, 24)}
        window = library["window"]
        a5 = ((a0 - window[0]) / window[1].clamp_min(EPSILON_FLOOR)).cpu().numpy()
        a0 = a0.cpu().numpy()
        maps = np.stack((a0, blocks[8], block16, blocks[24]))
        signal_model = library["model"]
        signals = signal_model(maps)
        three = fields(maps, signal_model.loc, signal_model.disp)[1]
        signals["cp31"] = concentration(three, cp_pair(KEEP))
        # E007 select_all also calculates A5_side_5; both map entries reference the
        # 3×3 map because default replay can only return A5_side_3.
        orders, _ = select.select_all(matrix, distance, a0, residual, block16, ref16,
                                      {3: a5, 5: a5}, (GRID, GRID), KEEP)
        divergence = select.divergence(orders["X_OO_8_FR"], orders["X_OO_8_FO"])
        decision = p61_decision(signals, divergence, KEEP)
        p61_pick = ordered_indices(orders[decision["action"]])
        p61_elapsed = perf_counter() - began
        out = {}
        for arm, pick, select_seconds in (("Vanilla", None, 0.0), ("DivPrune", div_pick, div_elapsed),
                                           ("AP", ap_pick, ap_elapsed), ("DINO", dino_pick, dino_elapsed),
                                           ("P61", p61_pick, p61_elapsed)):
            began = perf_counter()
            out[arm] = self.readout(prep, pick, smoke)
            self.sync()
            readout_seconds = perf_counter() - began
            out[arm].update(seconds=readout_seconds + select_seconds, readout_seconds=readout_seconds,
                            selector_seconds=select_seconds)
        out["Vanilla"].update(shared_seconds=shared_seconds, dino_seconds=dino_seconds)
        out["DivPrune"]["kernel_sha256"] = self.kernel_hash
        out["AP"].update(score_map=ap.reshape(GRID, GRID).tolist(), bank_sha256=library["qwen_hash"])
        out["DINO"].update(score_map=dino.tolist(), bank_sha256=library["dino_hash"], dino_seconds=dino_seconds)
        a5_input, _ = select.rank_scale(a5, np.sort(a0, kind="stable"), a0)
        chosen = a5_input if decision["action"] == "A5_side_3" else a0
        out["P61"].update(score_map=chosen.reshape(GRID, GRID).tolist(),
                          order=orders[decision["action"]].tolist(),
                          fr=orders["X_OO_8_FR"].tolist(), fo=orders["X_OO_8_FO"].tolist(),
                          score_maps=dict(a0=a0.reshape(GRID, GRID).tolist(), a5_3=a5.reshape(GRID, GRID).tolist(),
                                          block8=blocks[8].reshape(GRID, GRID).tolist(),
                                          block16=block16.reshape(GRID, GRID).tolist(),
                                          block24=blocks[24].reshape(GRID, GRID).tolist(),
                                          three=three.reshape(GRID, GRID).tolist()),
                          route=decision, residual_fallback_cells=fallback, bank_sha256=library["qwen_hash"],
                          kernel_sha256=self.kernel_hash)
        return out

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
