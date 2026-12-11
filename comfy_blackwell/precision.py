"""Per-layer precision selection for Blackwell Edition.

Pure Python policy layer: it decides which precision a linear layer should use and falls back when a
backend or a measured break-even says the quantized path does not pay off. It never quantizes anything
and enables nothing by default: an empty PrecisionMap resolves every layer to BF16.
"""
import fnmatch
import json
from dataclasses import dataclass, field
from enum import Enum


class Precision(str, Enum):
    BF16 = "bf16"
    FP16 = "fp16"
    FP8 = "fp8"
    NVFP4 = "nvfp4"
    W4A8 = "w4a8"
    W4A16 = "w4a16"
    SVDQUANT = "svdquant"
    CONVROT = "convrot"


HIGH_PRECISION = (Precision.BF16, Precision.FP16)


@dataclass(frozen=True)
class GemmSignature:
    tokens: int
    in_features: int
    out_features: int

    def key(self):
        return f"{self.tokens}x{self.in_features}x{self.out_features}"


@dataclass(frozen=True)
class Context:
    """What is known when a layer runs; step_fraction is 0 at the first step and 1 at the last."""
    tokens: int
    step_fraction: float = 0.0
    free_vram_gib: float = float("inf")


@dataclass
class LayerRule:
    pattern: str
    precision: Precision
    min_tokens: int = 0
    step_range: tuple = (0.0, 1.0)


@dataclass
class PrecisionMap:
    """Ordered rules; the first matching rule wins. Unmatched layers use default."""
    rules: list = field(default_factory=list)
    default: Precision = Precision.BF16
    # measured break-even: GemmSignature.key() -> fastest precision, filled from benchmarks
    break_even: dict = field(default_factory=dict)
    min_free_vram_gib: float = 0.0

    @classmethod
    def from_json(cls, text):
        d = json.loads(text)
        rules = [LayerRule(r["pattern"], Precision(r["precision"]), r.get("min_tokens", 0), tuple(r.get("step_range", (0.0, 1.0))))
                 for r in d.get("rules", [])]
        return cls(rules, Precision(d.get("default", "bf16")), d.get("break_even", {}), d.get("min_free_vram_gib", 0.0))

    def to_json(self):
        return json.dumps({"default": self.default.value, "min_free_vram_gib": self.min_free_vram_gib, "break_even": self.break_even,
                           "rules": [{"pattern": r.pattern, "precision": r.precision.value, "min_tokens": r.min_tokens,
                                      "step_range": list(r.step_range)} for r in self.rules]}, indent=1)


def select(pmap, name, sig, ctx, available):
    """Return (precision, reason). available is the set of Precision values whose backend works on this machine."""
    wanted, reason = pmap.default, "default"
    for r in pmap.rules:
        if fnmatch.fnmatchcase(name, r.pattern):
            wanted, reason = r.precision, "rule " + r.pattern
            if ctx.tokens < r.min_tokens:
                return _fallback(pmap, "tokens below rule minimum"), "tokens below rule minimum"
            if not r.step_range[0] <= ctx.step_fraction <= r.step_range[1]:
                return _fallback(pmap, "step outside rule range"), "step outside rule range"
            break
    if wanted in HIGH_PRECISION:
        return wanted, reason
    if wanted not in available:
        return _fallback(pmap, "backend unavailable"), "backend unavailable"
    if ctx.free_vram_gib < pmap.min_free_vram_gib:
        return _fallback(pmap, "vram pressure"), "vram pressure"
    best = pmap.break_even.get(sig.key())
    if best is not None and Precision(best) != wanted:
        return (Precision(best) if Precision(best) in available or Precision(best) in HIGH_PRECISION else _fallback(pmap, "break-even backend unavailable")), "break-even table"
    return wanted, reason


def _fallback(pmap, _why):
    return pmap.default if pmap.default in HIGH_PRECISION else Precision.BF16
