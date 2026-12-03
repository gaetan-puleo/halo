import numpy as np, sys
from aie.iron import Kernel, ObjectFifo, Program, Runtime, Worker
from aie.iron.device import NPU2
n = 4096; line = n
lt = np.ndarray[(line,), np.dtype[np.uint8]]; vt = np.ndarray[(n,), np.dtype[np.uint8]]
of_in = ObjectFifo(lt, name="in"); of_out = ObjectFifo(lt, name="out")
k = Kernel("mb", "mb.o", [lt, lt, np.int32])
def core_fn(of_in, of_out, k):
    eo = of_out.acquire(1); ei = of_in.acquire(1); k(ei, eo, line); of_in.release(1); of_out.release(1)
w = Worker(core_fn, [of_in.cons(), of_out.prod(), k])
rt = Runtime()
with rt.sequence(vt, vt) as (a, b):
    rt.start(w); rt.fill(of_in.prod(), a); rt.drain(of_out.cons(), b, wait=True)
print(Program(NPU2(), rt).resolve_program())
