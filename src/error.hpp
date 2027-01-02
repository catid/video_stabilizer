#pragma once
// WebAssembly builds with no exception runtime trap on contract violations.
// The native API keeps the original exception types.
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
#define VSTAB_INVALID(error) throw error
#define VSTAB_TRY try
#define VSTAB_DOMAIN_ERROR catch (const std::domain_error&)
#else
#ifdef _MSC_VER
#include <cstdlib>
#define VSTAB_INVALID(error) std::abort()
#else
#define VSTAB_INVALID(error) __builtin_trap()
#endif
#define VSTAB_TRY if (true)
#define VSTAB_DOMAIN_ERROR else
#endif
