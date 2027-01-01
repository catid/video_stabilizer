#!/bin/bash
# From the project root on Linux with CMake and a C++ compiler in /usr/bin.
# The temporary build directory is retained for inspection.
set -eu -o pipefail
export PATH=/usr/bin:/bin
unset CUDACXX CUDA_HOME CUDA_PATH CUDAToolkit_ROOT CMAKE_CUDA_COMPILER CMAKE_PREFIX_PATH
if command -v nvcc >/dev/null; then
    echo "Use a CPU-only PATH with no nvcc" >&2
    exit 2
fi
build=$(mktemp -d "${TMPDIR:-/tmp}/vstab-cpu.XXXXXXXX")
echo "PATH=$PATH"
cmake -S . -B "$build"
grep -Fx 'VSTAB_ENABLE_CUDA:BOOL=OFF' "$build/CMakeCache.txt"
if grep -Ei '^(CMAKE_CUDA_COMPILER|CUDAToolkit|[[:alnum:]_]+_DIR:(PATH|UNINITIALIZED)=)' "$build/CMakeCache.txt"; then
    exit 1
fi
cmake --build "$build" -j 2
(cd "$build" && ctest --output-on-failure)
test -s "$build/libvstab.a"
test -s "$build/libvstab_core.a"
test ! -e "$build/libvstab_cuda.a"
(cd "$build" && nm -Cu libvstab.a libvstab_core.a > undefined.txt)
for exe in core smoother gaussian_smoother alignment phase crop stream; do
    readelf -d "$build/${exe}_regression" | grep NEEDED
done | tee "$build/needed.txt"
# The test executables should depend only on compiler and system runtimes.
if grep -Ev '\[lib(c|m|pthread|dl|rt|stdc\+\+|gcc_s|c\+\+|c\+\+abi|unwind|atomic)([.-][^]]*)?\]' "$build/needed.txt"; then
    exit 1
fi
if grep -Ei 'opencv|cv::|eigen::|cuda|nvidia|vulkan|libGL[.X]' "$build/undefined.txt" "$build/needed.txt"; then
    exit 1
fi
echo "Default CPU-only build passed without a CUDA compiler, toolkit or GPU links."
