"""Experimental BF16 gate/up GEMM + SwiGLU, never enabled in the service.

Preserve the BF16 projection rounding before evaluating the activation in FP32.
Two FP32 accumulators make the resource cost explicit; benchmark before adopting.
"""
import torch
import triton as tr
import triton.language as tl

@tr.jit
def kernel(X, W, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    gate = tl.full((BM, BN), 0, tl.float32)
    up = tl.full((BM, BN), 0, tl.float32)
    for start in range(tr.cdiv(K, BK)):
        kk = start * BK + rk
        a = tl.load(X + rm[:, None] * K + kk[None, :], (rm[:, None] < M) & (kk[None, :] < K), 0)
        g = tl.load(W + rn[None, :] * K + kk[:, None], (rn[None, :] < N) & (kk[:, None] < K), 0)
        u = tl.load(W + (rn[None, :] + N) * K + kk[:, None], (rn[None, :] < N) & (kk[:, None] < K), 0)
        gate = tl.dot(a, g, gate)
        up = tl.dot(a, u, up)
    g32 = gate.to(tl.bfloat16).to(tl.float32)
    u32 = up.to(tl.bfloat16).to(tl.float32)
    value = g32 * tl.sigmoid(g32) * u32
    tl.store(Y + rm[:, None] * N + rn[None, :], value, (rm[:, None] < M) & (rn[None, :] < N))

def fused(x, weight, config, out=None):
    assert x.is_cuda and weight.is_cuda and (x.device == weight.device)
    assert x.dtype == weight.dtype == torch.bfloat16
    assert x.ndim == weight.ndim == 2 and x.is_contiguous() and weight.is_contiguous()
    m, k = x.shape
    assert weight.shape[1] == k and weight.shape[0] % 2 == 0
    n = weight.shape[0] // 2
    if out is None:
        out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    bm, bn, bk, warps, stages = config
    kernel[tr.cdiv(m, bm), tr.cdiv(n, bn)](x, weight, out, m, n, k, bm, bn, bk, num_warps=warps, num_stages=stages, enable_fp_fusion=False)
    return out

@tr.jit
def activation_kernel(P, Y, TOTAL: tl.constexpr, N: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    row = i // N
    col = i % N
    gate = tl.load(P + row * (2 * N) + col, i < TOTAL, 0).to(tl.float32)
    up = tl.load(P + row * (2 * N) + N + col, i < TOTAL, 0).to(tl.float32)
    tl.store(Y + i, gate * tl.sigmoid(gate) * up, i < TOTAL)

def compiled_activation(out, projection):
    """Same arithmetic as the observed Inductor triton_poi_fused_mul_silu_1."""
    activation_kernel[tr.cdiv(out.numel(), 1024),](projection, out, out.numel(), out.shape[-1], 1024, num_warps=4, enable_fp_fusion=False)
