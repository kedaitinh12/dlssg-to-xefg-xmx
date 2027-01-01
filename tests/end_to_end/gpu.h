#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// What end_to_end.cpp asks of a graphics API: textures by their numbers, what goes into them and comes out of them, and the mod's dll called on them.

#include "../../src/NGX.h"

#include <windows.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

enum class Kind
{
	Picture,
	Hudless, // the picture without the interface
	Motion,  // two half floats
	Depth,   // a float
	DepthBits, // the same as an integer of its bits, as Streamline gives it in some games. Direct3D
	Output,  // what a generated frame goes into
};

class Gpu
{
public:
	virtual ~Gpu() = default;
	// The device, and the mod's dll. Which of them is first depends on the API; init is called once the dll is there
	virtual HMODULE Start(const char* dll, const std::function<bool(HMODULE)>& init) = 0;
	virtual uint32_t Texture(uint32_t w, uint32_t h, Kind kind, bool eight) = 0;

	// Commands go into a list from Begin to Run
	virtual void Begin() = 0;
	virtual void Upload(uint32_t texture, const void* data) = 0;
	virtual void Run() = 0;
	virtual void Wait() = 0; // until the queue is done

	virtual void Give(NGXParameter& parameters, const char* name, uint32_t texture) = 0;
	// Four bytes, 0 at first, that the mod writes into: DLSSG.OutputDisableInterpolation. Given to it within a list and taken back in the same one
	virtual uint32_t Word() = 0;
	virtual void GiveWord(NGXParameter& parameters, const char* name, uint32_t word) = 0;
	virtual void TakeWord(uint32_t word) = 0;
	virtual uint32_t ReadWord(uint32_t word) = 0; // after Wait
	virtual NGXResult Create(NGXParameter& parameters) = 0;
	virtual NGXResult Evaluate(NGXParameter& parameters) = 0;
	virtual void Release() = 0;

	virtual std::vector<uint32_t> Read(uint32_t texture) = 0;
	// The GPU's time at this place in the list. Stamps() waits and gives them all, in milliseconds
	virtual void Stamp() {}
	virtual std::vector<double> Stamps() { return {}; }
	// Errors that the API's own checks found, if they are on. Says what they are
	virtual uint64_t Complaints() = 0;

protected:
	[[noreturn]] static void Stop(const char* what, long code)
	{
		std::printf("FAIL: %s 0x%08lx\n", what, static_cast<unsigned long>(code));
		std::exit(3);
	}
	template <class F> static F Export(HMODULE mod, const char* name)
	{
		const auto f = reinterpret_cast<F>(reinterpret_cast<void*>(GetProcAddress(mod, name)));
		if (!f) Stop(name, static_cast<long>(GetLastError()));
		return f;
	}
	static HMODULE Load(const char* dll)
	{
		const HMODULE mod = LoadLibraryExA(dll, nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
		if (!mod) Stop(dll, static_cast<long>(GetLastError()));
		return mod;
	}
};
