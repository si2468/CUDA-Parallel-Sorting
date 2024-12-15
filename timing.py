import pycuda.driver as cuda
from functools import wraps
import contextlib
from time import time

# This file is taken entirely from the Heterogeneous Computing assignments from the class E4750 at Columbia University, Fall 2024. 

# decorator to compute execution time
def time_it(f):
    @wraps(f)
    def wrap(*args, **kw):
        ts = time()
        result = f(*args, **kw)
        te = time()
        return result, (te - ts)
    return wrap

# to compute cuda execution time
@contextlib.contextmanager
def cuda_sync(stats):
    start = cuda.Event()
    end = cuda.Event()
    start.record()
    yield
    end.record()
    end.synchronize()
    stats['elapsed'] += start.time_till(end) * 1e-3