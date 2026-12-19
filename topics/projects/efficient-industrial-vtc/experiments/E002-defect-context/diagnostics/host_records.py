"""Bind an E001 single-image host call to the frozen stimulus before inference."""
from dataclasses import asdict, dataclass
import hashlib
import json
import re
import struct
from typing import Mapping

from PIL import Image

from .geometry import Grid
from .operators import host_keep


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _digest(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


@dataclass(frozen=True)
class Request:
    image_id: str
    question_id: str
    source_hw: tuple[int, int]
    rgb_sha256: str
    prompt_sha256: str

    def __post_init__(self):
        if (not all(isinstance(x, str) and x.strip() for x in (self.image_id, self.question_id))
                or len(self.source_hw) != 2 or any(type(x) is not int or x < 1 for x in self.source_hw)
                or not _digest(self.rgb_sha256) or not _digest(self.prompt_sha256)):
            raise ValueError("Require frozen request IDs and image and prompt fingerprints")


def freeze_request(image_id: str, question_id: str, image: Image.Image, text: str) -> Request:
    """Compute the request key for a decoded RGB image and exact UTF-8 user prompt."""
    if not isinstance(image, Image.Image) or image.mode != "RGB" or not isinstance(text, str) or not text.strip():
        raise ValueError("Require a decoded RGB image and nonempty prompt")
    hw = (image.height, image.width)
    return Request(image_id, question_id, hw, _sha256(struct.pack(">II", *hw) + image.tobytes()),
                   _sha256(text.encode("utf-8")))


def _envelope(request: Request, arm: str, result: Mapping) -> dict:
    return {"request": asdict(request), "arm": arm, "result": result}


def _envelope_sha256(envelope: Mapping) -> str:
    serialized = json.dumps(envelope, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return _sha256(serialized.encode("utf-8"))


@dataclass(frozen=True)
class HostRecord:
    request: Request
    arm: str
    _result_json: str
    sha256: str

    def __post_init__(self):
        result = json.loads(self._result_json)
        if (not isinstance(self.request, Request) or not isinstance(self.arm, str) or not self.arm.strip()
                or not isinstance(result, dict)
                or any(not _digest(result.get(k)) for k in ("input_hash", "visual_hash", "pre_position_hash"))):
            raise ValueError("Require bound E001 Host.result with detail fingerprints")
        if self.sha256 != _envelope_sha256(_envelope(self.request, self.arm, result)):
            raise ValueError("Host record envelope checksum does not match its request and result")

    @classmethod
    def _capture(cls, request: Request, arm: str, result: Mapping) -> "HostRecord":
        return cls(request, arm, json.dumps(result, allow_nan=False),
                   _envelope_sha256(_envelope(request, arm, result)))

    @classmethod
    def from_dict(cls, row: Mapping) -> "HostRecord":
        request = dict(row["request"])
        request["source_hw"] = tuple(request["source_hw"])
        return cls(Request(**request), row["arm"], json.dumps(row["result"], allow_nan=False), row["sha256"])

    def to_dict(self) -> dict:
        return _envelope(self.request, self.arm, json.loads(self._result_json)) | {"sha256": self.sha256}

    def result_for(self, request: Request, arm: str) -> dict:
        if self.request != request or self.arm != arm:
            raise ValueError("Host record was captured for a different frozen request or arm")
        return json.loads(self._result_json)


@dataclass(frozen=True)
class PreparedQuery:
    request: Request
    grid: Grid
    prompt: object
    _host: object

    def answer(self, arm: str, rows: tuple[int, ...] | None, *, options=(), projection="last", limit=8) -> HostRecord:
        """Run E001 generation with an exact arm and preserve the original result envelope."""
        if not isinstance(arm, str) or not arm.strip():
            raise ValueError("An identified arm is required")
        keep = host_keep(self.prompt, self.grid, tuple(range(self.grid.n)) if rows is None else rows)
        option_ids = self._host.options(self.prompt, options) if options else []
        generated = self._host.answer(self.prompt, keep, projection, limit=limit, check=True)
        result = self._host.result(self.prompt, keep, generated, option_ids, detail=True)
        return HostRecord._capture(self.request, arm, result)


def prepare_query(host, request: Request, image: Image.Image, text: str, *, edge=672) -> PreparedQuery:
    """Verify the original image and prompt before passing them to E001 Host.prepare."""
    if freeze_request(request.image_id, request.question_id, image, text) != request:
        raise ValueError("Decoded image or prompt differs from the frozen request")
    prompt = host.prepare(image, text, edge=edge, check=True)
    grid = Grid(request.source_hw, tuple(28 * d for d in prompt.shape), prompt.shape)
    return PreparedQuery(request, grid, prompt, host)
