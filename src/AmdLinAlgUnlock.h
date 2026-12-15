#pragma once

#include <Windows.h>
#include <string>

// Built-in AMD RDNA 3 SM 6.10 Linear Algebra unlock (v17r90) + shared LoadLibraryExW MinHook dispatcher.
// Must be initialized from XeFgEarlyBootstrap (outside DllMain / Loader Lock).
namespace AmdLinAlgUnlock
{
	using LoadLibraryObserver = void(*)(LPCWSTR name, HMODULE module);

	// Called once from XeFgEarlyBootstrap (outside DllMain).
	// Yields automatically if standalone AmdLinAlgUnlock.asi is present in plugins/, and latches off
	// after 2 consecutive unclean sessions (Log::PreviousSessionUnclean()).
	void Start(const char* caller);

	// Registers a post-LoadLibraryExW observer (used by VulkanHost to share the single kernelbase!LoadLibraryExW
	// MinHook detour without colliding with AmdLinAlgUnlock). Installs and enables the hook once if not yet active.
	bool RegisterLoadLibraryObserver(LoadLibraryObserver observer, std::string& why);
} // namespace AmdLinAlgUnlock
