import importlib.abc
import importlib.util
import os
from pathlib import Path
import sys
if os.environ.get('VLLM_LOCAL_BLOCK_TABLE')=='1':
    class LocalBlockTable(importlib.abc.MetaPathFinder):
        def find_spec(self,fullname,path=None,target=None):
            if fullname=='vllm.v1.worker.block_table':
                p=Path(__file__).with_name('block_table.py')
                sys.stderr.write('LOCAL_SOURCE_BLOCK_TABLE='+str(p)+'\n')
                return importlib.util.spec_from_file_location(fullname,p)
    sys.meta_path.insert(0,LocalBlockTable())
