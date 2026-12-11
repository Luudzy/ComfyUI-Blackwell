import json
import os
import struct
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from comfy_blackwell.registry import describe  # noqa: E402


def write_st(path, blocks, hidden=8, dtype="F16", payload=0):
    header, off = {}, 0
    def add(name, shape):
        nonlocal off
        n = 1
        for s in shape:
            n *= s
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + n * 2]}
        off += n * 2
    for b in range(blocks):
        add(f"model.diffusion_model.blocks.{b}.self_attn.q_proj.weight", [hidden, hidden])
        add(f"model.diffusion_model.blocks.{b}.mlp.layer1.weight", [hidden * 4, hidden])
        add(f"model.diffusion_model.blocks.{b}.cross_attn.k_proj.weight", [hidden, hidden // 2])
        add(f"model.diffusion_model.blocks.{b}.adaln_modulation_mlp.1.weight", [4, hidden])
    raw = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw + bytes([payload]) * off)


def test_describe_reads_architecture(tmp_path):
    p = tmp_path / "a.safetensors"
    write_st(p, blocks=3, hidden=8)
    c = describe(p)
    assert (c.arch.family, c.arch.blocks, c.arch.hidden, c.arch.mlp, c.arch.cross_dim, c.dtype) == ("anima", 3, 8, 32, 4, "F16")
    assert c.arch.id == "anima-3b-d8-m32-x4"


def test_fingerprint_ignores_name_but_not_content(tmp_path):
    a, b, c = (tmp_path / n for n in ("a.safetensors", "renamed.safetensors", "other.safetensors"))
    write_st(a, 3, payload=1)
    write_st(b, 3, payload=1)
    write_st(c, 3, payload=2)
    assert describe(a).fingerprint == describe(b).fingerprint != describe(c).fingerprint


def test_different_depth_changes_identity(tmp_path):
    a, b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    write_st(a, 3)
    write_st(b, 5)
    assert describe(a).identity() != describe(b).identity()


def test_unrecognized_file_rejected(tmp_path):
    p = tmp_path / "x.safetensors"
    raw = json.dumps({"w": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 8]}}).encode()
    p.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(8))
    with pytest.raises(ValueError):
        describe(p)
