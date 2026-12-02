#!/bin/sh
# Build libfitlocal.so against numpy's own OpenBLAS (the library numpy calls, so the numbers are the same).
#     sh fast/build.sh
set -e
cd "$(dirname "$0")"
L=$(python3 -c "import numpy, os, glob; print(glob.glob(os.path.join(os.path.dirname(numpy.__file__), '..', 'numpy.libs', 'libopenblas64_*'))[0])")
gcc -O2 -ffp-contract=off -fopenmp -Wall -fPIC -shared -o libfitlocal.so fit_local.c -L"$(dirname "$L")" -l:"$(basename "$L")" -Wl,-rpath,"$(dirname "$L")"
echo "built fast/libfitlocal.so against $(basename "$L")"
