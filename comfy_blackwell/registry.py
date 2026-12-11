"""Model-aware capability registry.

Describes a checkpoint from its safetensors header only (no weights loaded) and derives the identity used by PrecisionMap.
Architecture facts (family, depth, widths) live in ArchProfile; per-checkpoint facts (fingerprint, dtype) in CheckpointProfile.
Formats listed as capabilities are what the code can try, not what is validated: validation state is kept in the sensitivity
map and compatibility matrix for each checkpoint, never inferred from the architecture.
"""
import hashlib
import json
import re
import struct
from collections import Counter
from dataclasses import dataclass

from comfy_blackwell.precision import MapIdentity

SAMPLE_BYTES = 1 << 16


@dataclass(frozen=True)
class ArchProfile:
    family: str
    blocks: int
    hidden: int
    mlp: int
    cross_dim: int

    @property
    def id(self):
        return f"{self.family}-{self.blocks}b-d{self.hidden}-m{self.mlp}-x{self.cross_dim}"


@dataclass(frozen=True)
class CheckpointProfile:
    arch: ArchProfile
    fingerprint: str
    dtype: str
    tensors: int

    def identity(self, quant_config=""):
        return MapIdentity(self.arch.id, self.fingerprint, quant_config)


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header, 8 + n


def fingerprint(path, header, data_start):
    """Header (names, shapes, dtypes) plus a sample of the first and last weight bytes: stable across renames, changes on retrain."""
    h = hashlib.sha256(json.dumps({k: (v["dtype"], v["shape"]) for k, v in sorted(header.items())}).encode())
    with open(path, "rb") as f:
        f.seek(data_start)
        h.update(f.read(SAMPLE_BYTES))
        f.seek(-SAMPLE_BYTES, 2) if _size(f) > data_start + 2 * SAMPLE_BYTES else f.seek(data_start)
        h.update(f.read(SAMPLE_BYTES))
    return h.hexdigest()[:16]


def _size(f):
    pos = f.tell()
    f.seek(0, 2)
    end = f.tell()
    f.seek(pos)
    return end


def _shape(header, pattern):
    for k, v in header.items():
        if re.search(pattern, k):
            return v["shape"]
    return None


def describe(path):
    """Return a CheckpointProfile, or raise ValueError when the file is not a recognized DiT layout."""
    header, start = read_header(path)
    block_ids = {int(m.group(1)) for k in header for m in [re.search(r"blocks\.(\d+)\.", k)] if m}
    q = _shape(header, r"blocks\.0\.self_attn\.q_proj\.weight$")
    mlp1 = _shape(header, r"blocks\.0\.mlp\.layer1\.weight$")
    xk = _shape(header, r"blocks\.0\.cross_attn\.k_proj\.weight$")
    if not (block_ids and q and mlp1 and xk and any("adaln_modulation" in k for k in header)):
        raise ValueError(f"{path}: not a recognized Anima/Cosmos-style checkpoint")
    dtype = Counter(v["dtype"] for v in header.values()).most_common(1)[0][0]
    arch = ArchProfile("anima", max(block_ids) + 1, q[1], mlp1[0], xk[1])
    return CheckpointProfile(arch, fingerprint(path, header, start), dtype, len(header))
