import importlib.abc
import importlib.util
import os
from pathlib import Path
import sys
if os.environ.get('VLLM_LOCAL_METADATA') == '1':
    class LocalMetadata(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == 'vllm.v1.worker.gpu_model_runner':
                source = Path(__file__).with_name('gpu_model_runner.py')
                sys.stderr.write('LOCAL_SOURCE_METADATA=' + str(source) + '\n')
                return importlib.util.spec_from_file_location(fullname, source)
    sys.meta_path.insert(0, LocalMetadata())
