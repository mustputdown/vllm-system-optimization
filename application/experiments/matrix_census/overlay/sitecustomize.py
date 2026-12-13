import importlib.abc,importlib.util,os,sys
from pathlib import Path
if os.environ.get('VLLM_MATRIX_CENSUS')=='1':
    class DiagnosticOverlay(importlib.abc.MetaPathFinder):
        def find_spec(self,fullname,path=None,target=None):
            names={'vllm.v1.worker.gpu_model_runner':'gpu_model_runner.py','vllm.v1.worker.gpu_worker':'gpu_worker.py'}
            if fullname in names:
                return importlib.util.spec_from_file_location(fullname,Path(__file__).with_name(names[fullname]))
            if fullname=='vllm.model_executor.layers.linear' and os.environ.get('VLLM_LOCAL_BF16_GEMM')=='1':
                source=Path(__file__).resolve().parents[2]/'source_bf16_gemm/overlay/linear.py'
                return importlib.util.spec_from_file_location(fullname,source)
            if fullname=='vllm.model_executor.models.qwen2' and os.environ.get('VLLM_LOCAL_BF16_FUSION')=='1':
                choice='source_bf16_pairdot' if os.environ.get('VLLM_CENSUS_MODEL')=='pairdot' else 'source_bf16_fusion_dynamic'
                source=Path(__file__).resolve().parents[2]/choice/'overlay/qwen2.py'
                return importlib.util.spec_from_file_location(fullname,source)
    sys.meta_path.insert(0,DiagnosticOverlay())
