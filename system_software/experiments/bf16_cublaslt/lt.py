"""Minimal version-pinned cuBLASLt binding: BF16 inputs/output, FP32 reductions."""
import ctypes as C
import importlib.metadata
import torch
P = C.c_void_p
S = C.c_size_t

class Algo(C.Structure):
    _fields_ = [('data', C.c_uint64 * 8)]

class Result(C.Structure):
    _fields_ = [('algo', Algo), ('workspace', S), ('state', C.c_int), ('waves', C.c_float), ('reserved', C.c_int * 4)]

def check(status):
    if status:
        raise RuntimeError(f'cuBLASLt status {status}')

class Lt:

    def __init__(self, workspace_bytes=32 * 1024 * 1024):
        d = importlib.metadata.distribution('nvidia-cublas-cu12')
        self.path = str(d.locate_file('nvidia/cublas/lib/libcublasLt.so.12'))
        self.lib = C.CDLL(self.path)
        self.workspace_bytes = workspace_bytes
        signatures = {'cublasLtCreate': [C.POINTER(P)], 'cublasLtMatmulDescCreate': [C.POINTER(P), C.c_int, C.c_int], 'cublasLtMatmulDescSetAttribute': [P, C.c_int, P, S], 'cublasLtMatrixLayoutCreate': [C.POINTER(P), C.c_int, C.c_uint64, C.c_uint64, C.c_int64], 'cublasLtMatmulPreferenceCreate': [C.POINTER(P)], 'cublasLtMatmulPreferenceSetAttribute': [P, C.c_int, P, S], 'cublasLtMatmulAlgoGetHeuristic': [P, P, P, P, P, P, P, C.c_int, C.POINTER(Result), C.POINTER(C.c_int)], 'cublasLtMatmulAlgoConfigGetAttribute': [C.POINTER(Algo), C.c_int, P, S, C.POINTER(S)], 'cublasLtMatmul': [P] * 14 + [S, P]}
        for name, args in signatures.items():
            fn = getattr(self.lib, name)
            fn.argtypes = args
            fn.restype = C.c_int
        self.lib.cublasLtGetVersion.restype = S
        self.handle = P()
        check(self.lib.cublasLtCreate(C.byref(self.handle)))
        self.descriptors = {}
        self.workspaces = {}

    def desc(self, x, w):
        assert x.dtype == w.dtype == torch.bfloat16 and x.is_cuda and w.is_cuda
        assert x.ndim == 2 and w.ndim == 2 and x.is_contiguous() and (x.shape[1] == w.shape[1])
        n, k = w.shape
        m = x.shape[0]
        col = w.stride() == (1, n)
        assert col or w.is_contiguous()
        key = (m, n, k, col)
        if key not in self.descriptors:
            op = P()
            check(self.lib.cublasLtMatmulDescCreate(C.byref(op), 68, 0))
            trans = C.c_int(0 if col else 1)
            check(self.lib.cublasLtMatmulDescSetAttribute(op, 3, C.byref(trans), C.sizeof(trans)))
            layouts = []
            for rows, cols, ld in ([(n, k, n)] if col else [(k, n, k)]) + [(k, m, k), (n, m, n)]:
                value = P()
                check(self.lib.cublasLtMatrixLayoutCreate(C.byref(value), 14, rows, cols, ld))
                layouts.append(value)
            self.descriptors[key] = (op, *layouts)
        return self.descriptors[key]

    def candidates(self, x, w, count=32):
        op, a, b, out = self.desc(x, w)
        pref = P()
        check(self.lib.cublasLtMatmulPreferenceCreate(C.byref(pref)))
        ws = S(self.workspace_bytes)
        mask = C.c_uint32(2)
        check(self.lib.cublasLtMatmulPreferenceSetAttribute(pref, 1, C.byref(ws), C.sizeof(ws)))
        check(self.lib.cublasLtMatmulPreferenceSetAttribute(pref, 3, C.byref(mask), C.sizeof(mask)))
        values = (Result * count)()
        returned = C.c_int()
        check(self.lib.cublasLtMatmulAlgoGetHeuristic(self.handle, op, a, b, out, out, pref, count, values, C.byref(returned)))
        records = []
        for r in list(values)[:returned.value]:
            if r.state:
                continue
            attrs = {}
            for name, index in [('id', 0), ('split_k', 2), ('reduction', 3)]:
                v = C.c_int()
                written = S()
                check(self.lib.cublasLtMatmulAlgoConfigGetAttribute(C.byref(r.algo), index, C.byref(v), C.sizeof(v), C.byref(written)))
                attrs[name] = v.value
            assert attrs['reduction'] in (0, 2), attrs
            records.append({'data': list(r.algo.data), 'workspace_bytes': int(r.workspace), **attrs})
        return records

    def run(self, x, w, record, out=None):
        op, a, b, layout = self.desc(x, w)
        if out is None:
            out = torch.empty((x.shape[0], w.shape[0]), dtype=x.dtype, device=x.device)
        stream = torch.cuda.current_stream(x.device).cuda_stream
        key = (x.device.index, stream)
        if key not in self.workspaces:
            self.workspaces[key] = torch.empty(self.workspace_bytes, dtype=torch.uint8, device=x.device)
        workspace = self.workspaces[key]
        algo = Algo((C.c_uint64 * 8)(*record['data']))
        alpha = C.c_float(1)
        beta = C.c_float(0)
        check(self.lib.cublasLtMatmul(self.handle, op, C.byref(alpha), P(w.data_ptr()), a, P(x.data_ptr()), b, C.byref(beta), P(out.data_ptr()), layout, P(out.data_ptr()), layout, C.byref(algo), P(workspace.data_ptr()), record['workspace_bytes'], P(stream)))
        return out
