"""U20: one-layer CPU BF16 cosine maxima, loaded only from a prebuilt library."""

import argparse
import ctypes
from functools import cache
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch

from control import R, lock, sha


HERE = Path(__file__).resolve().parent
SO = R / "build/two_cell_host_v1.so"
FLAGS = ("-std=c++17", "-O3", "-fPIC", "-shared", "-mavx2", "-mfma", "-pthread",
         "-fno-fast-math", "-ffp-contract=off", "-fno-math-errno", "-Wall", "-Wextra", "-Werror")


@cache
def native():
    """Cold load only. Never run the compiler during an online request."""
    lib = ctypes.CDLL(str(SO))
    lib.two_cell_maxima.argtypes = (ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p,
                                    ctypes.c_void_p, ctypes.c_void_p)
    lib.two_cell_maxima.restype = ctypes.c_int
    lib.two_cell_threads.argtypes = ()
    lib.two_cell_threads.restype = ctypes.c_int
    return lib


def thread_count():
    """Thread budget including the caller, evaluated on the calling thread."""
    n = native().two_cell_threads()
    if not 1 <= n <= 8:
        raise RuntimeError("cannot determine CPU affinity")
    return n


def maxima(query, raw):
    """Contiguous CPU BF16 [2 or 8,1280] x [n,1280] -> unclamped FP32 [2 or 8]."""
    for x in (query, raw):
        if not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16:
            raise TypeError("expected raw torch.bfloat16 tensors")
        if (x.device.type != "cpu" or x.layout != torch.strided or
                x.ndim != 2 or x.shape[1] != 1280 or not len(x) or
                not x.is_contiguous() or x.is_neg()):
            raise ValueError("expected nonempty contiguous CPU rows of width 1280")
    if len(query) not in (2, 8):
        raise ValueError("expected 2 or 8 query rows")
    out = np.empty(len(query), dtype=np.float32)
    status = native().two_cell_maxima(len(query), len(raw), query.data_ptr(),
                                      raw.data_ptr(), out.ctypes.data)
    if status == -2:
        raise ValueError("nonfinite feature or FP32 norm overflow")
    if status:
        raise RuntimeError(f"two-cell CPU search failed ({status})")
    return out


def _build():
    # Publish only a fully linked binary. A second build verifies the frozen
    # artifact byte for byte and cannot overwrite a loaded library.
    with lock("timing", shared=True):
        with tempfile.TemporaryDirectory(dir=SO.parent) as temp:
            path = Path(temp) / SO.name
            subprocess.run(["g++", *FLAGS, "two_cell_host.cpp", "-o", str(path)],
                           cwd=HERE, check=True)
            try:
                os.link(path, SO)
            except FileExistsError:
                if sha(path) != sha(SO):
                    raise RuntimeError("different artifact already exists at " + str(SO))
        print(SO, sha(SO))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", required=True, action="store_true")
    parser.parse_args()
    _build()
