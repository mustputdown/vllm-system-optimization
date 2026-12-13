"""Explicit opt-in, single-GPU BF16 unquantized Qwen MLP experiment."""
import torch
import torch.nn.functional as F
from vllm.utils import direct_register_custom_op
from application.experiments.source_bf16_gemm.fused_swiglu import fused
from application.experiments.source_bf16_fusion.dynamic_activation import compiled_activation
SHAPES = (32, 64)
CONFIG = (16, 64, 64, 4, 3)

def _impl(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    assert x.dtype == w.dtype == torch.bfloat16 and x.device == w.device
    flat = x.reshape(-1, x.shape[-1])
    if flat.shape[0] in SHAPES and flat.is_contiguous() and w.is_contiguous() and (tuple(w.shape) == (37888, 3584)):
        result = fused(flat, w, CONFIG)
    else:
        projection = F.linear(flat, w)
        result = flat.new_empty((flat.shape[0], w.shape[0] // 2))
        compiled_activation(result, projection)
    return result.view(*x.shape[:-1], w.shape[0] // 2)

def _fake(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], w.shape[0] // 2))
direct_register_custom_op('project_bf16_swiglu', _impl, [], _fake)

def fused_projection(x, w):
    return torch.ops.vllm.project_bf16_swiglu(x, w)
