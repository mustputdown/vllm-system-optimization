"""Avoid compiling a pointwise kernel for every live prefill token count."""
import triton as tr
import triton.language as tl

@tr.jit(do_not_specialize=['TOTAL'])
def activation_kernel(P, Y, TOTAL, N: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    row = i // N
    col = i % N
    gate = tl.load(P + row * (2 * N) + col, i < TOTAL, 0).to(tl.float32)
    up = tl.load(P + row * (2 * N) + N + col, i < TOTAL, 0).to(tl.float32)
    tl.store(Y + i, gate * tl.sigmoid(gate) * up, i < TOTAL)

def compiled_activation(out, projection):
    activation_kernel[tr.cdiv(out.numel(), 1024),](projection, out, out.numel(), out.shape[-1], 1024, num_warps=4, enable_fp_fusion=False)
