"""Write a derived Anima checkpoint with selected linear weights stored as NVFP4.

The source file is only read. Roles: mlp, self_attn, attn (self and cross q,k,v,output projections).
Usage: python make_nvfp4_anima.py <source.safetensors> <dest.safetensors> <role,role> [first_block last_block]
"""
import json
import re
import sys

import safetensors
import safetensors.torch
import torch

from comfy.quant_ops import QUANT_ALGOS, QuantizedTensor

ROLES = {
    "mlp": re.compile(r"(?:model\.diffusion_model\.)?blocks\.\d+\.mlp\.layer[12]\.weight"),
    "self_attn": re.compile(r"(?:model\.diffusion_model\.)?blocks\.\d+\.self_attn\.(?:q_proj|k_proj|v_proj|output_proj)\.weight"),
    "attn": re.compile(r"(?:model\.diffusion_model\.)?blocks\.\d+\.(?:self_attn|cross_attn)\.(?:q_proj|k_proj|v_proj|output_proj)\.weight"),
}


def main():
    src, dst, roles = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
    first, last = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, 10**6)
    patterns = [ROLES[r] for r in roles]
    layout = QUANT_ALGOS["nvfp4"]["comfy_tensor_layout"]
    with safetensors.safe_open(src, framework="pt") as f:
        metadata = f.metadata()
        sd = {k: f.get_tensor(k) for k in f.keys()}
    count = 0
    for key in [k for k in sd if any(p.fullmatch(k) for p in patterns) and first <= int(re.search(r"blocks\.(\d+)\.", k).group(1)) <= last]:
        w = sd[key].to(device="cuda")
        packed = QuantizedTensor.from_float(w, layout, scale="recalculate")
        sd.update({n: v.cpu() for n, v in packed.state_dict(key).items()})
        sd[key.removesuffix("weight") + "comfy_quant"] = torch.tensor(list(json.dumps({"format": "nvfp4"}).encode()), dtype=torch.uint8)
        count += 1
    safetensors.torch.save_file(sd, dst, metadata=metadata)
    print("quantized", count, "weights ->", dst)


main()
