"""VisionSelector scorer transplanted onto frozen Qwen2.5-VL-7B merger rows."""

from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn


INPUT_WIDTH = 3584
HIDDEN_WIDTH = 1792
PREFIX = "visual.importance_scorer."
TENSOR_SHAPES = {
    f"{PREFIX}{projection}.{parameter}": shape
    for projection in ("k_proj", "q_proj")
    for parameter, shape in (
        ("weight", (HIDDEN_WIDTH, INPUT_WIDTH)),
        ("bias", (HIDDEN_WIDTH,)),
    )
}


class VisionSelector(nn.Module):
    def __init__(self, state: dict[str, torch.Tensor], device: str | torch.device):
        super().__init__()
        self.k_proj = nn.Linear(INPUT_WIDTH, HIDDEN_WIDTH, device="meta")
        self.q_proj = nn.Linear(INPUT_WIDTH, HIDDEN_WIDTH, device="meta")
        self.load_state_dict(
            {key.removeprefix(PREFIX): value for key, value in state.items()},
            strict=True,
            assign=True,
        )
        self.requires_grad_(False).eval().to(device=device)

    @torch.inference_mode()
    def scores(self, merger_rows: torch.Tensor, *, implementation: str = "matrix") -> torch.Tensor:
        """Score one image after merger and restoration of its original row order."""
        if merger_rows.ndim != 2 or merger_rows.shape[1] != INPUT_WIDTH or len(merger_rows) == 0:
            raise ValueError(f"Expected one nonempty [N, {INPUT_WIDTH}] merger tensor")
        weight = self.k_proj.weight
        if merger_rows.dtype != weight.dtype or merger_rows.device != weight.device:
            raise ValueError("Expected merger rows on the same device and dtype as the scorer")
        if implementation not in {"official", "matrix", "mean_key"}:
            raise ValueError(f"Unknown VisionSelector implementation {implementation!r}")

        rows = merger_rows.unsqueeze(0)
        keys = self.k_proj(rows)
        queries = self.q_proj(rows)
        scale = HIDDEN_WIDTH ** 0.5
        if implementation == "mean_key":
            average_key = keys.mean(dim=1, keepdim=True)
            return (queries @ average_key.transpose(-2, -1)).flatten() / scale
        pairwise = (queries @ keys.transpose(-2, -1)) / scale
        return pairwise.mean(dim=-1).squeeze(0)

    @torch.inference_mode()
    def select_scores(
        self,
        scores: torch.Tensor,
        k: int,
        *,
        include_soft_branch: bool = True,
    ) -> torch.Tensor:
        """Return the sorted original row indices for an externally fixed budget."""
        if scores.ndim != 1 or not 0 < k <= scores.numel():
            raise ValueError("Expected 1-D scores and 0 < k <= N")
        indices = scores.topk(k, dim=0).indices.sort().values
        # The official compressed path executes the soft selection after selecting
        # the hard rows. The bisection is defined only for a strict compression.
        if include_soft_branch and k < scores.numel():
            soft_selection(scores, k)
        return indices

    @torch.inference_mode()
    def select(
        self,
        merger_rows: torch.Tensor,
        k: int,
        *,
        implementation: str = "official",
    ) -> torch.Tensor:
        """Score and select, with upstream soft-branch cost in the default path."""
        scores = self.scores(merger_rows, implementation=implementation)
        return self.select_scores(scores, k, include_soft_branch=implementation == "official")


@torch.inference_mode()
def soft_selection(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Evaluate the bisection used by the upstream inference forward."""
    scores = scores.unsqueeze(0)
    low = -scores.max(dim=1, keepdim=True).values - 10
    high = -scores.min(dim=1, keepdim=True).values + 10
    for _ in range(64):
        midpoint = (high + low) / 2
        below_target = (scores + midpoint).sigmoid().sum(dim=1) < k
        low[below_target] = midpoint[below_target]
        high[~below_target] = midpoint[~below_target]
    return (scores + (low + high) / 2).sigmoid().squeeze(0)


def load(path: str | Path, device: str | torch.device) -> VisionSelector:
    """Load the extracted four-tensor BF16 checkpoint."""
    state = load_file(path, device="cpu")
    if set(state) != set(TENSOR_SHAPES):
        raise ValueError("Checkpoint must contain exactly the four VisionSelector tensors")
    for key, shape in TENSOR_SHAPES.items():
        if tuple(state[key].shape) != shape or state[key].dtype != torch.bfloat16:
            raise ValueError(f"Expected a BF16 tensor of shape {shape} for {key}")
    return VisionSelector(state, device)
