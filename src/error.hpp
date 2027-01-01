#pragma once
// WebAssembly builds with no exception runtime trap on contract violations.
// The native API keeps the original exception types.
#if defined(__cpp_exceptions)
#define VSTAB_INVALID(error) throw error
#define VSTAB_TRY try
#define VSTAB_DOMAIN_ERROR catch (const std::domain_error&)
#else
#define VSTAB_INVALID(error) __builtin_trap()
#define VSTAB_TRY if (true)
#define VSTAB_DOMAIN_ERROR else
#endif
