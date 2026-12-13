import importlib.abc
import importlib.util
import os
from pathlib import Path
import sys
if os.environ.get('VLLM_LOCAL_BF16_FUSION')=='1':
    class LocalFusion(importlib.abc.MetaPathFinder):
        def find_spec(self,fullname,path=None,target=None):
            if fullname=='vllm.model_executor.models.qwen2':
                source=Path(__file__).with_name('qwen2.py')
                sys.stderr.write('LOCAL_SOURCE_BF16_FUSION='+str(source)+'\n')
                return importlib.util.spec_from_file_location(fullname,source)
    sys.meta_path.insert(0,LocalFusion())
