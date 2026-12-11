"""Record and verify the exact tensors passed to Qwen's safetensors serializer."""

import hashlib
import json
import sys

from safetensors import safe_open
import torch

FINGERPRINT = "weight-fingerprints.json"
TIED_EMBEDDING = "model.embed_tokens.weight"
TIED_HEAD = "lm_head.weight"


def fingerprint(tensor):
    if sys.byteorder != "little" or tensor.device.type != "cpu":
        raise RuntimeError("Weight fingerprints require little-endian CPU tensors")
    raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "sha256": hashlib.sha256(memoryview(raw)).hexdigest(),
    }


def state_fingerprints(state_dict, *, tied_word_embeddings):
    if not state_dict:
        raise RuntimeError("ZeRO-3 export requires the consolidated state on rank zero")
    expected = {key: fingerprint(tensor) for key, tensor in state_dict.items()}
    if tied_word_embeddings and TIED_HEAD in expected and expected.get(TIED_EMBEDDING) != expected[TIED_HEAD]:
        raise RuntimeError("Qwen's consolidated LM head and input embeddings differ")
    return {"format": "contiguous-little-endian-tensor-sha256-v1", "weights": expected}


def weight_map(folder):
    index_path = folder / "model.safetensors.index.json"
    if index_path.exists():
        result = json.loads(index_path.read_text())["weight_map"]
    else:
        with safe_open(folder / "model.safetensors", framework="pt", device="cpu") as shard:
            result = {key: "model.safetensors" for key in shard.keys()}
    for name in set(result.values()):
        with safe_open(folder / name, framework="pt", device="cpu") as shard:
            if set(shard.keys()) != {key for key, shard_name in result.items() if shard_name == name}:
                raise ValueError(f"Index and shard disagree for {name}")
    return result


def verify_fingerprints(folder, expected, *, tied_word_embeddings):
    if expected["format"] != "contiguous-little-endian-tensor-sha256-v1":
        raise ValueError("Unknown tensor fingerprint format")
    expected = dict(expected["weights"])
    saved = weight_map(folder)
    if tied_word_embeddings and TIED_HEAD not in saved and TIED_HEAD in expected:
        if expected.get(TIED_EMBEDDING) != expected.pop(TIED_HEAD):
            raise ValueError("The omitted tied LM head differs from the input embedding")
    if set(saved) != set(expected):
        raise ValueError("Safetensors key set differs from the consolidated training state")
    for name in set(saved.values()):
        with safe_open(folder / name, framework="pt", device="cpu") as shard:
            for key in shard.keys():
                if fingerprint(shard.get_tensor(key)) != expected[key]:
                    raise ValueError(f"Safetensors differs from the training state for {key}")
    return len(saved)
