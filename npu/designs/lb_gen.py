import numpy as np, sys
from aie.iron import ObjectFifo, Program, Runtime
from aie.iron.device import NPU2
n = int(sys.argv[1]); line = 1024
lt = np.ndarray[(line,), np.dtype[np.uint8]]; vt = np.ndarray[(n,), np.dtype[np.uint8]]
of_in = ObjectFifo(lt, name="in"); of_out = of_in.cons().forward(name="out")
rt = Runtime()
with rt.sequence(vt, vt) as (a, b):
    rt.fill(of_in.prod(), a); rt.drain(of_out.cons(), b, wait=True)
print(Program(NPU2(), rt).resolve_program())
