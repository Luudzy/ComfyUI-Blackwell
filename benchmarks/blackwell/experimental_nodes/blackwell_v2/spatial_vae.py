"""Use cast weights in the native single-frame fast path. Leave temporal and cached calls intact."""
import copy
import logging

import torch.nn.functional as F


def specialize(layer, label):
    original = layer._conv_forward

    def spatial(x, weight, bias, autopad=None, *args, **kwargs):
        if (autopad != "causal_zero" or x.ndim != 5 or x.shape[2] != 1 or weight.ndim != 5
                or layer.padding_mode != "zeros" or layer.padding[0] != 0 or layer.stride[0] != 1
                or layer.dilation[0] != 1 or args or kwargs):
            return original(x, weight, bias, autopad, *args, **kwargs)
        result = F.conv2d(x.squeeze(2), weight[:, :, -1], bias, layer.stride[1:], layer.padding[1:],
                          layer.dilation[1:], layer.groups)
        if label in ("encoder.conv1", "decoder.conv1"):
            logging.info("Blackwell spatial VAE %s", label)
        return result.unsqueeze(2)
    return spatial


def spatial_vae(source):
    from comfy.ldm.wan.vae import CausalConv3d, WanVAE

    if type(source.first_stage_model) is not WanVAE or source.patcher.object_patches:
        raise ValueError("Expected an unpatched WanVAE")
    result = copy.copy(source)
    result.patcher = source.patcher.clone()
    for name, module in result.first_stage_model.named_modules():
        if type(module) is CausalConv3d:
            result.patcher.add_object_patch(name + "._conv_forward", specialize(module, name))
    return result
