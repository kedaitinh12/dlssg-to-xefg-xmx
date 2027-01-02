// D3D12's types on Linux, from Microsoft's own headers (third_party/DirectX-Headers), and the few functions of Windows that the code shared
// with the Windows version calls. Included in place of Windows.h and d3d12.h
#pragma once

#include <wsl/winadapter.h>

#include <directx/d3d12.h>
#include <wrl/client.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <thread>

inline ULONGLONG GetTickCount64()
{
	using namespace std::chrono;
	return ULONGLONG(duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count());
}

inline void Sleep(DWORD ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

// Full path of this library, and the same with another extension where it can be written to: next to the library, or where that
// isn't allowed in ~/.local/state/XeMFG
std::filesystem::path ThisModulePath();
std::filesystem::path WritablePath(const char* extension);

// Keeps this library loaded for good: a thread of its own runs its code
void PinThisModule();

// What d3d12.dll has for it, for the root signature in a DXIL container (RootSignature.cpp)
extern "C" HRESULT D3D12CreateVersionedRootSignatureDeserializer(LPCVOID blob, SIZE_T size, REFIID riid, void** deserializer);
