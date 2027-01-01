#!/bin/bash
# Optional rebuild from the repository root with the WASI sysroot in docs/usage.md.
set -eu
: "${SYS:=$PWD/../deps/sys/usr}"
export PATH="$SYS/bin:$SYS/lib/llvm-20/bin:$PATH"
clang++-20 --target=wasm32-wasi --sysroot="$SYS" -msimd128 -O3 -std=c++17 -ffp-contract=off \
    '-D_LIBCPP_VERBOSE_ABORT(...)=__builtin_trap()' -fno-exceptions -fno-rtti -fno-math-errno \
    -nostdlib -nostdinc++ -isystem "$SYS/include/wasm32-wasi/c++/v1" -I. \
    -Wl,--strip-all,--no-entry,--export=setup,--export=setupRGBA,--export=step,--export=output,--export=params,--export-memory,-z,stack-size=1048576 \
    -DVSTAB_TEST_CORE tests/core_regression.cpp -Wl,--export=testCore \
    src/{align,phase,stream,motion,warp}.cpp smoother.cpp web/wasm.cpp \
    -L"$SYS/lib/wasm32-wasi" -lc "$SYS"/lib/llvm-18/lib/clang/18/lib/wasi/libclang_rt.builtins-wasm32.a -o web/vstab.wasm
chmod 644 web/vstab.wasm
