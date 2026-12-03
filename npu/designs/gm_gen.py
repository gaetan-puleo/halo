import numpy as np, sys
from aie.iron import Kernel, ObjectFifo, Program, Runtime, Worker
from aie.iron.device import NPU2
calls = int(sys.argv[1]); ni = 24576; no = 8192
ti = np.ndarray[(ni,), np.dtype[np.uint8]]; to = np.ndarray[(no,), np.dtype[np.uint8]]
vi = np.ndarray[(ni * calls,), np.dtype[np.uint8]]; vo = np.ndarray[(no * calls,), np.dtype[np.uint8]]
of_in = ObjectFifo(ti, name="in", depth=1); of_out = ObjectFifo(to, name="out", depth=1)
k = Kernel("gm", "gm.o", [ti, to, np.int32])
def core_fn(of_in, of_out, k):
    eo = of_out.acquire(1); ei = of_in.acquire(1); k(ei, eo, ni); of_in.release(1); of_out.release(1)
w = Worker(core_fn, [of_in.cons(), of_out.prod(), k])
rt = Runtime()
with rt.sequence(vi, vo) as (a, b):
    rt.start(w); rt.fill(of_in.prod(), a); rt.drain(of_out.cons(), b, wait=True)
print(Program(NPU2(), rt).resolve_program())
