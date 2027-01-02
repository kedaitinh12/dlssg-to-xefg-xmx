#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// XeFG shows its frames from a queue of its own, on the graphics card that the game draws with. Reflex counts presents, and takes these for the game's: with the card at its limit it
// doesn't hold the game back as it should then, and what the player does waits longer. NVIDIA's driver can be told which queue presents generated frames, as Streamline does for
// DLSS's. The mGPU-Optiscaler-Plugin (Alan Horta, GPL-3.0, src/adapters/d3d12/reflex_queue.cpp) measured it on an RTX 3080: about 50 ms from the game to the screen in place of 75.
//
// The two functions' numbers are of NVIDIA's nvapi_interface.h (MIT, Copyright (c) 2019-2024 NVIDIA Corporation).

#include <Windows.h>

#include <d3d12.h>

#include <cstdint>

namespace xemfg_reflex
{

// Where a function of a loaded dll is, or null. A test has one of its own
using FindFn = void* (*)(const wchar_t* module, const char* name) noexcept;
inline void* FindLoaded(const wchar_t* module, const char* name) noexcept
{
	const HMODULE at = GetModuleHandleW(module);
	return at ? reinterpret_cast<void*>(GetProcAddress(at, name)) : nullptr;
}

enum class Told : int
{
	Yes,
	NotHere,  // NVAPI isn't in the game, so there's no Reflex either
	GamesOwn, // the frames are shown from the game's queue, which has to stay the game's
	Refused,
};

// shows: the queue that the swap chain with the generated frames was made for. games: the one that the game presents with
inline Told TellOfQueue(ID3D12CommandQueue* shows, ID3D12CommandQueue* games, int32_t& error, FindFn find = &FindLoaded) noexcept
{
	error = 0;
	if (!shows || shows == games)
		return Told::GamesOwn;
	using Query = void*(__cdecl*)(uint32_t);
	using Initialize = int32_t(__cdecl*)();
	using Notify = int32_t(__cdecl*)(ID3D12CommandQueue*, int32_t); // NvAPI_D3D12_NotifyOutOfBandCommandQueue
	constexpr uint32_t kInitialize = 0x0150e828u, kNotify = 0x03d6e8cbu;
	constexpr int32_t kPresents = 1; // OUT_OF_BAND_PRESENT
	const auto query = reinterpret_cast<Query>(find(L"nvapi64.dll", "nvapi_QueryInterface"));
	const auto initialize = query ? reinterpret_cast<Initialize>(query(kInitialize)) : nullptr;
	const auto notify = query ? reinterpret_cast<Notify>(query(kNotify)) : nullptr;
	if (!initialize || !notify)
		return Told::NotHere;
	if ((error = initialize()) != 0 || (error = notify(shows, kPresents)) != 0)
		return Told::Refused;
	return Told::Yes;
}

} // namespace xemfg_reflex
