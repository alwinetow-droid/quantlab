import os

# scikit-learn's gradient boosting uses OpenMP. The app runs several analyses in parallel, and letting every one of them
# grab every core oversubscribes the CPU (measured: ~3x slower). One thread per analysis is faster in aggregate.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
