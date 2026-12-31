// SPDX-License-Identifier: GPL-3.0-or-later

#include "WarpTimes.h"

#include "AdapterArch.h"
#include "Cuda/cuda_route.h"
#include "KernelTimes.h"
#include "KernelTrialPolicy.h"

#include <wrl/client.h>

#include <atomic>
#include <bitset>
#include <cstdio>
#include <memory>
#include <mutex>

using Microsoft::WRL::ComPtr;

namespace xefg_warp_times
{
namespace
{
using Trial = xefg_dp4a_perf::KernelTrial;
using Times = xefg_dp4a_perf::KernelTimes;

// {5B0C0C0E-9B1D-4C0B-9C57-3E1F0C3D7A41}: XeFG's pipeline on the rewritten one, which goes with it
constexpr GUID kXeFGs = { 0x5b0c0c0e, 0x9b1d, 0x4c0b, { 0x9c, 0x57, 0x3e, 0x1f, 0x0c, 0x3d, 0x7a, 0x41 } };
// {5B0C0C0E-9B1D-4C0B-9C57-3E1F0C3D7A42}: which of XeFG's programs that is
constexpr GUID kProgram = { 0x5b0c0c0e, 0x9b1d, 0x4c0b, { 0x9c, 0x57, 0x3e, 0x1f, 0x0c, 0x3d, 0x7a, 0x42 } };

struct State
{
	std::mutex mutex;
	Trial trial;
	std::unique_ptr<Times> times;
	std::bitset<Trial::kTurns> rewritten; // whose turn each was
	uint64_t of = 0u;                     // the program and the size that it's about
	bool said = false;
};
State& gState = *new State; // the game may still draw while the process ends
std::atomic<bool> gWants{ false };

void Say(uint32_t program, const char* route)
{
	const Trial& trial = gState.trial;
	const Trial::State is = trial.Is();
	if (gState.said || is == Trial::State::Running)
		return;
	gState.said = true;
	char text[192]{};
	if (is == Trial::State::NoTimes)
		std::snprintf(text, sizeof(text), "\"program\":%u,\"runs\":\"rewritten\",\"reason\":\"no_times\",\"route\":\"%s\"", program, route);
	else
		std::snprintf(text, sizeof(text), "\"program\":%u,\"runs\":\"%s\",\"less_time_percent\":%.1f,\"give_or_take\":%.1f,\"compared\":%u,\"route\":\"%s\"", program,
			is == Trial::State::Ordinary ? "xefg" : "rewritten", 100.0 * trial.Gain(), 100.0 * trial.Spread(), trial.Compared(), route);
	xefg_cuda::Report("delta_warp_timed", text);
}
} // namespace

int Test() noexcept
{
	static const int asked = [] {
		wchar_t text[4]{};
		return GetEnvironmentVariableW(L"XEFG_WARP_TIMES_TEST", text, 4u) == 1u && (text[0] == L'1' || text[0] == L'2') ? text[0] - L'0' : 0;
	}();
	return asked;
}

bool IsTest(ID3D12Device* device) noexcept
{
	return Test() != 0 && device && adapter_arch::ClassifyAdapterInfo(device->GetAdapterLuid()).vendorId == 0x1414u;
}

void Add(ID3D12PipelineState* rewritten, ID3D12PipelineState* xefgs, uint32_t program) noexcept
{
	if (rewritten && xefgs && SUCCEEDED(rewritten->SetPrivateData(kProgram, sizeof(program), &program)) &&
		SUCCEEDED(rewritten->SetPrivateDataInterface(kXeFGs, xefgs)))
		gWants.store(true, std::memory_order_release); // until the first Dispatch says what's known already
}

bool Wants() noexcept
{
	return gWants.load(std::memory_order_acquire);
}

bool Dispatch(ID3D12GraphicsCommandList* list, BindFn bind, DispatchFn dispatch, ID3D12PipelineState* bound, UINT x, UINT y, UINT z, bool mayTime,
	const char* route) noexcept
{
	if (!bound || !list || !bind || !dispatch)
		return false;
	uint32_t program = 0u;
	UINT bytes = sizeof(program);
	if (FAILED(bound->GetPrivateData(kProgram, &bytes, &program)) || bytes != sizeof(program))
		return false;
	ComPtr<ID3D12PipelineState> xefgs;
	bytes = sizeof(ID3D12PipelineState*);
	if (FAILED(bound->GetPrivateData(kXeFGs, &bytes, reinterpret_cast<void*>(xefgs.GetAddressOf()))) || !xefgs)
		return false;
	try
	{
		std::scoped_lock lock(gState.mutex);
		if (const uint64_t of = uint64_t{ program } << 32u | uint64_t{ x & 0xffffu } << 16u | (y & 0xffffu); gState.of != of)
		{
			gState.trial.For(of);
			gState.of = of;
			gState.said = false;
		}
		Trial::Turn turn{ gState.trial.Is() != Trial::State::Ordinary, 0u };
		uint32_t place = Times::kNone;
		if (mayTime)
		{
			if (gState.trial.Is() == Trial::State::Running)
			{
				if (!gState.times)
				{
					gState.times = std::make_unique<Times>();
					ComPtr<ID3D12Device> device;
					ComPtr<ID3D12CommandQueue> queue; // only asked how fast its clock runs
					const D3D12_COMMAND_QUEUE_DESC desc{ list->GetType() };
					if (SUCCEEDED(list->GetDevice(IID_PPV_ARGS(&device))) && SUCCEEDED(device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue))))
						gState.times->Start(device.Get(), queue.Get());
				}
				const double takes = Test() == 1 ? 0.5 : Test() == 2 ? 2.0 : 1.0;
				for (const Times::Time& time : gState.times->Read())
					gState.trial.Took(time.tag, time.seconds * (gState.rewritten[((time.tag & 0xffffu) - 1u) % Trial::kTurns] ? takes : 1.0));
			}
			turn = gState.trial.Next();
			Say(program, route);
			if (turn.tag != 0u)
			{
				gState.rewritten[((turn.tag & 0xffffu) - 1u) % Trial::kTurns] = turn.fast;
				place = gState.times->Begin(list, turn.tag);
				if (place == Times::kNone)
					gState.trial.Took(turn.tag, 0.0);
			}
		}
		if (!turn.fast)
			bind(list, xefgs.Get());
		dispatch(list, x, y, z);
		if (place != Times::kNone)
			gState.times->End(list, place);
		if (!turn.fast)
			bind(list, bound);
		const Trial::State is = gState.trial.Is();
		gWants.store(is == Trial::State::Running || is == Trial::State::Ordinary, std::memory_order_release);
		return true;
	}
	catch (...)
	{
		return false;
	}
}

void Release() noexcept
{
	std::scoped_lock lock(gState.mutex);
	gState.times.reset();
	if (gState.trial.Is() == Trial::State::Running) // the times that it waits for don't come any more
	{
		gState.trial = {};
		gState.of = 0u;
	}
}

bool Seen() noexcept
{
	std::scoped_lock lock(gState.mutex);
	return gState.of != 0u;
}

std::string Says() noexcept
{
	try
	{
		std::scoped_lock lock(gState.mutex);
		if (gState.trial.Compared() == 0u && gState.trial.Is() == Trial::State::Running)
			return {};
		switch (gState.trial.Is())
		{
		case Trial::State::Running: return ", being timed against XeFG's";
		case Trial::State::Fast: return ", less time on this card";
		case Trial::State::Ordinary: return ", but not faster on this card: XeFG's own runs";
		case Trial::State::NoTimes: return {};
		}
	}
	catch (...)
	{
	}
	return {};
}

} // namespace xefg_warp_times
