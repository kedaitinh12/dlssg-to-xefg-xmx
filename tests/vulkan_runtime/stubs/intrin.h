// Minimal MSVC intrinsics stub for Linux syntax checks (tests/vulkan_runtime/check_syntax.sh).
#pragma once

// clang with -fms-extensions already provides _ReturnAddress as a builtin
#if !defined(__clang__)
inline void* _ReturnAddress() noexcept
{
	return __builtin_return_address(0);
}
#endif
