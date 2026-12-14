"""Use the fixed-clock event solver distributed with this manuscript, without an external installation."""

import ctypes as ct, subprocess, tempfile, os, sys
from pathlib import Path
import numpy as np

p = Path(__file__).resolve().parent
D = p
tmp = tempfile.TemporaryDirectory()
lib = Path(tmp.name) / "events.so"
subprocess.run(
    [
        "g++",
        "-O3",
        "-fPIC",
        "-shared",
        "-std=c++17",
        str(D / "lif.cpp"),
        "-o",
        str(lib),
    ],
    check=True,
)
calc = ct.CDLL(str(lib)).run
iv = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
dv = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
I = ct.c_int
calc.argtypes = [I, I, I, I, iv, dv, I, iv, iv, iv, I] + [ct.c_double] * 7 + [dv]
calc.restype = None


def arr(x):
    return np.ascontiguousarray(x, dtype=np.int32)


def stim(seed, n, hz, dt, nt):
    rng = np.random.default_rng(seed)
    # Common marked Poisson trains. Same times for every mask and graph for this hemisphere.
    seen = []
    starts = [0]
    for t in range(nt):
        for i in range(n):
            times = rng.uniform(size=rng.poisson(200))
            keep = rng.uniform(size=len(times)) < hz / 200
            for k in (times[keep] * 1000 / dt).astype(int):
                seen.append((k, i))
        starts.append(len(seen))
    return arr(starts), arr(seen)
