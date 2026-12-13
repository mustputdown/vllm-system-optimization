import importlib.abc
import importlib.util
import os
from pathlib import Path
import sys
if os.environ.get('VLLM_LOCAL_BF16_GEMM')=='1':
    class LocalBF16Linear(importlib.abc.MetaPathFinder):
        def find_spec(self,fullname,path=None,target=None):
            if fullname=='vllm.model_executor.layers.linear':
                source=Path(__file__).with_name('linear.py')
                sys.stderr.write('LOCAL_SOURCE_BF16_LINEAR='+str(source)+'\n')
                return importlib.util.spec_from_file_location(fullname,source)
    sys.meta_path.insert(0,LocalBF16Linear())
