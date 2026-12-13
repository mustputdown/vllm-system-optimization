import importlib.abc
import importlib.util
import os
from pathlib import Path
import sys
if os.environ.get('VLLM_CHANNEL_FP8')=='1':
    class ChannelFP8(importlib.abc.MetaPathFinder):
        def find_spec(self,fullname,path=None,target=None):
            if fullname=='vllm.model_executor.layers.quantization.fp8':
                p=Path(__file__).with_name('fp8.py')
                sys.stderr.write('LOCAL_SOURCE_CHANNEL_FP8='+str(p)+'\n')
                return importlib.util.spec_from_file_location(fullname,p)
    sys.meta_path.insert(0,ChannelFP8())
