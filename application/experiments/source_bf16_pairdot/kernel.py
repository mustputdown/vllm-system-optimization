"""One-dot paired gate/up projection, native weights and dynamic M.

Experimental microbenchmark candidate. Preserve BF16 projection rounding;
do not specialize the request-dependent M or mutate/repack model weights.
"""
import torch
import triton as tr
import triton.language as tl

@tr.jit(do_not_specialize=['M'])
def pairdot_swiglu(X, W, Y, M, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BC: tl.constexpr, BK: tl.constexpr, LAYOUT: tl.constexpr):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    lc = tl.arange(0, BC)
    BN: tl.constexpr = BC // 2
    if LAYOUT == 0:
        semantic = tl.program_id(1) * BN + lc // 2
        weight_row = semantic + lc % 2 * N
    else:
        semantic = tl.program_id(1) * BN + lc % BN
        weight_row = semantic + lc // BN * N
    rk = tl.arange(0, BK)
    acc = tl.full((BM, BC), 0, tl.float32)
    for start in range(tr.cdiv(K, BK)):
        kk = start * BK + rk
        a = tl.load(X + rm[:, None] * K + kk[None, :], (rm[:, None] < M) & (kk[None, :] < K), 0)
        b = tl.load(W + weight_row[None, :] * K + kk[:, None], (semantic[None, :] < N) & (kk[:, None] < K), 0)
        acc = tl.dot(a, b, acc)
    rounded = acc.to(tl.bfloat16).to(tl.float32)
    if LAYOUT == 0:
        gate, up = tl.split(tl.reshape(rounded, (BM, BN, 2)))
    else:
        gate, up = tl.split(tl.permute(tl.reshape(rounded, (BM, 2, BN)), (0, 2, 1)))
    value = gate * tl.sigmoid(gate) * up
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    tl.store(Y + rm[:, None] * N + rn[None, :], value, (rm[:, None] < M) & (rn[None, :] < N))

def run(x, w, config, out=None):
    assert x.is_contiguous() and w.is_contiguous() and (x.ndim == w.ndim == 2)
    assert x.dtype == w.dtype == torch.bfloat16 and x.is_cuda and (w.device == x.device)
    m, k = x.shape
    n = w.shape[0] // 2
    assert w.shape[0] % 2 == 0 and w.shape[1] == k
    bm, bc, bk, nw, ns, layout = config
    if out is None:
        out = x.new_empty((m, n))
    compiled = pairdot_swiglu[tr.cdiv(m, bm), tr.cdiv(n, bc // 2)](x, w, out, m, n, k, bm, bc, bk, layout, num_warps=nw, num_stages=ns, enable_fp_fusion=False)
    return (out, compiled)
