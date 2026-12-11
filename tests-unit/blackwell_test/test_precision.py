import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from comfy_blackwell.precision import Context, GemmSignature, LayerRule, Precision, PrecisionMap, select  # noqa: E402

ALL = set(Precision)
SIG = GemmSignature(2304, 2048, 8192)


def test_empty_map_is_bf16():
    assert select(PrecisionMap(), "blocks.0.mlp.layer1", SIG, Context(2304), ALL)[0] == Precision.BF16


def test_first_matching_rule_wins():
    m = PrecisionMap([LayerRule("blocks.*.mlp.*", Precision.NVFP4), LayerRule("blocks.0.*", Precision.FP16)])
    assert select(m, "blocks.0.mlp.layer1", SIG, Context(2304), ALL)[0] == Precision.NVFP4
    assert select(m, "blocks.0.self_attn.q_proj", SIG, Context(2304), ALL)[0] == Precision.FP16


def test_unavailable_backend_falls_back():
    m = PrecisionMap([LayerRule("*", Precision.NVFP4)])
    assert select(m, "x", SIG, Context(2304), {Precision.BF16})[0] == Precision.BF16


def test_min_tokens_keeps_small_crops_in_high_precision():
    m = PrecisionMap([LayerRule("*", Precision.NVFP4, min_tokens=1024)])
    assert select(m, "x", SIG, Context(256), ALL)[0] == Precision.BF16
    assert select(m, "x", SIG, Context(2304), ALL)[0] == Precision.NVFP4


def test_step_range():
    m = PrecisionMap([LayerRule("*", Precision.NVFP4, step_range=(0.2, 0.8))])
    assert select(m, "x", SIG, Context(2304, 0.0), ALL)[0] == Precision.BF16
    assert select(m, "x", SIG, Context(2304, 0.5), ALL)[0] == Precision.NVFP4


def test_vram_pressure_falls_back():
    m = PrecisionMap([LayerRule("*", Precision.NVFP4)], min_free_vram_gib=1.0)
    assert select(m, "x", SIG, Context(2304, free_vram_gib=0.5), ALL)[0] == Precision.BF16


def test_break_even_overrides_rule():
    m = PrecisionMap([LayerRule("*", Precision.NVFP4)], break_even={SIG.key(): "bf16"})
    assert select(m, "x", SIG, Context(2304), ALL) == (Precision.BF16, "break-even table")


def test_json_round_trip():
    m = PrecisionMap([LayerRule("blocks.1.*", Precision.W4A8, 512, (0.1, 0.9))], Precision.FP16, {"1x2x3": "nvfp4"}, 0.5)
    m2 = PrecisionMap.from_json(m.to_json())
    assert m2.to_json() == m.to_json()
