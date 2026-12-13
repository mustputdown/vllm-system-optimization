"""Opt-in source-module substitution for this experiment's subprocesses only."""
import importlib.abc
import importlib.util
import os
from pathlib import Path
import sys

if os.environ.get('VLLM_LOCAL_SAMPLER') == '1':
    class LocalSampler(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == 'vllm.v1.sample.sampler':
                source = Path(__file__).with_name('sampler.py')
                sys.stderr.write('LOCAL_SOURCE_SAMPLER=' + str(source) + '\n')
                return importlib.util.spec_from_file_location(fullname, source)
    sys.meta_path.insert(0, LocalSampler())
