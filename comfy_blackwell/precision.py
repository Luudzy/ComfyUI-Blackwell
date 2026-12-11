"""Per-layer precision selection for Blackwell Edition.

Policy only: it decides which precision a linear layer should use and falls back when a backend or a measured
break-even says the quantized path does not pay off. It never quantizes anything. NATIVE means "leave the layer
exactly as the model loaded it" (bf16, fp16 or whatever the checkpoint uses), so an empty map changes nothing.
A map is bound to one architecture and checkpoint (MapIdentity) and refuses to apply to another.
"""
import fnmatch
import json
from dataclasses import dataclass, field
from enum import Enum


class Precision(str, Enum):
    NATIVE = "native"
    BF16 = "bf16"
    FP16 = "fp16"
    FP8 = "fp8"
    NVFP4 = "nvfp4"
    W4A8 = "w4a8"
    W4A16 = "w4a16"
    SVDQUANT = "svdquant"
    CONVROT = "convrot"


HIGH_PRECISION = (Precision.NATIVE, Precision.BF16, Precision.FP16)


class MapMismatch(ValueError):
    pass


@dataclass(frozen=True)
class MapIdentity:
    """What a map was measured on. arch is e.g. 'anima-28b-d2048'; checkpoint is a content fingerprint, not a file name."""
    arch: str
    checkpoint: str
    quant_config: str = ""

    def check(self, other):
        for field_name in ("arch", "checkpoint", "quant_config"):
            if getattr(self, field_name) != getattr(other, field_name):
                raise MapMismatch(f"precision map was built for {field_name}={getattr(self, field_name)!r}, model has {getattr(other, field_name)!r}")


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
    """Ordered rules; the first matching rule wins. Unmatched layers stay NATIVE."""
    rules: list = field(default_factory=list)
    identity: MapIdentity = None
    # measured break-even: GemmSignature.key() -> fastest precision, filled from benchmarks
    break_even: dict = field(default_factory=dict)
    min_free_vram_gib: float = 0.0

    def bind(self, model_identity):
        """Call once when the map is attached to a model. A map without identity may only be empty."""
        if self.identity is None:
            if self.rules:
                raise MapMismatch("a precision map with rules must declare the architecture and checkpoint it was measured on")
            return
        self.identity.check(model_identity)

    @classmethod
    def from_json(cls, text):
        d = json.loads(text)
        rules = [LayerRule(r["pattern"], Precision(r["precision"]), r.get("min_tokens", 0), tuple(r.get("step_range", (0.0, 1.0))))
                 for r in d.get("rules", [])]
        ident = MapIdentity(**d["identity"]) if d.get("identity") else None
        return cls(rules, ident, d.get("break_even", {}), d.get("min_free_vram_gib", 0.0))

    def to_json(self):
        return json.dumps({"identity": vars(self.identity) if self.identity else None, "min_free_vram_gib": self.min_free_vram_gib,
                           "break_even": self.break_even,
                           "rules": [{"pattern": r.pattern, "precision": r.precision.value, "min_tokens": r.min_tokens,
                                      "step_range": list(r.step_range)} for r in self.rules]}, indent=1)


def select(pmap, name, sig, ctx, available):
    """Return (precision, reason). available is the set of Precision values whose backend works on this machine."""
    wanted, reason = Precision.NATIVE, "default"
    for r in pmap.rules:
        if fnmatch.fnmatchcase(name, r.pattern):
            wanted, reason = r.precision, "rule " + r.pattern
            if ctx.tokens < r.min_tokens:
                return Precision.NATIVE, "tokens below rule minimum"
            if not r.step_range[0] <= ctx.step_fraction <= r.step_range[1]:
                return Precision.NATIVE, "step outside rule range"
            break
    if wanted in HIGH_PRECISION:
        return wanted, reason
    if wanted not in available:
        return Precision.NATIVE, "backend unavailable"
    if ctx.free_vram_gib < pmap.min_free_vram_gib:
        return Precision.NATIVE, "vram pressure"
    best = pmap.break_even.get(sig.key())
    if best is not None and Precision(best) != wanted:
        best = Precision(best)
        if best in HIGH_PRECISION or best in available:
            return best, "break-even table"
        return Precision.NATIVE, "break-even backend unavailable"
    return wanted, reason
