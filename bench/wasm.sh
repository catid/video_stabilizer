#!/bin/bash
# Set SYS to the unpacked wasi-libc / libc++ / compiler-rt sysroot.
set -eu
: "${SYS:=$PWD/../deps/sys/usr}"
export PATH="$SYS/bin:$SYS/lib/llvm-20/bin:$PATH"
test_args=()
if [[ -n "${TEST_CORE:-}" ]]; then test_args+=(-DVSTAB_TEST_CORE tests/core_regression.cpp -Wl,--export=testCore); fi
clang++-20 "${test_args[@]}" ${PROFILE:+-DVSTAB_WASM_CLOCK} --target=wasm32-wasi --sysroot="$SYS" -msimd128 -O3 -std=c++17 -ffp-contract=off \
    '-D_LIBCPP_VERBOSE_ABORT(...)=__builtin_trap()' -fno-exceptions -fno-rtti -fno-math-errno -nostdlib -nostdinc++ -isystem "$SYS/include/wasm32-wasi/c++/v1" -I. \
    -Wl,--strip-all,--no-entry,--export=profile,--export=setup,--export=step,--export=output,--export=footprint,--export=params,--export-memory,-z,stack-size=1048576 \
    src/{align,phase,stream,motion,warp}.cpp smoother.cpp bench/wasm.cpp \
    -L"$SYS/lib/wasm32-wasi" -lc "$SYS"/lib/llvm-18/lib/clang/18/lib/wasi/libclang_rt.builtins-wasm32.a -o "${1:-../vstab.wasm}"
