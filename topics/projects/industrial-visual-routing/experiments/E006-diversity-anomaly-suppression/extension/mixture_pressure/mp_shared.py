"""Isolate mutable P35 and P33 stage state for P43."""
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import os
import sys
from types import FunctionType, SimpleNamespace

HERE = Path(__file__).resolve().parent
P35 = HERE.parent / 'structure_pressure'
P39 = HERE.parent / 'tail_mixture'
for directory in (P35, P39):
    sys.path.insert(0, str(directory))

import sp_positions as structure
import tm_results as mixture

R = structure.R
ROOT = R / 'extension' / 'mixture_pressure'
SCRATCH = R / 'tmp' / 'mixture-pressure'
MAX_WORKERS = 16


def reuse(function, namespace):
    bound = FunctionType(function.__code__, namespace, function.__name__, function.__defaults__,
                         function.__closure__)
    bound.__kwdefaults__ = function.__kwdefaults__
    return bound


@lru_cache(maxsize=None)
def private(directory, stem):
    """Load a separate stage instance so its worker, kernel and output globals stay local."""
    name = '_mp_' + stem
    spec = spec_from_file_location(name, directory / (stem + '.py'))
    module = module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


def prepare_cpu(workers=1):
    structure.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and 1 <= workers <= MAX_WORKERS,
                      f'P43 CPU execution requires 1 to {MAX_WORKERS} workers and hidden GPUs')
    structure.install()
    SCRATCH.mkdir(exist_ok=True, parents=True)


def kernel_os(variable, value):
    """Replace only the environment consulted by a private legacy kernel loader."""
    return SimpleNamespace(environ={**os.environ, variable: str(value)},
                           getuid=os.getuid, link=os.link, replace=os.replace)
