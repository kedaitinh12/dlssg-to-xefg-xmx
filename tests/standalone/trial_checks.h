// SPDX-License-Identifier: GPL-3.0-or-later
//
// src/MfgPort/KernelTimes.h and KernelTrialPolicy.h together, on Windows' software renderer: two ways of doing the same, of which one has twice the
// work, take turns until it's known which one is quicker. Included by standalone_test.cpp, after upscale_checks.h.

#include "../../src/MfgPort/KernelTimes.h"
#include "../../src/MfgPort/KernelTrialPolicy.h"

namespace trial_checks
{
using upscale_checks::Bench;

inline void Run()
{
	using xefg_dp4a_perf::KernelTimes;
	using xefg_dp4a_perf::KernelTrial;
	constexpr UINT64 kBytes = 24u << 20u;
	Bench bench;
	KernelTimes times;
	if (!bench.Open() || !times.Start(bench.device.Get(), bench.queue.Get()))
	{
		Check("Kernel trial: the bench opens", false);
		return;
	}
	const auto from = bench.Make(D3D12_HEAP_TYPE_DEFAULT, 0u, 0u, DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_SOURCE, kBytes);
	const auto to = bench.Make(D3D12_HEAP_TYPE_DEFAULT, 0u, 0u, DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, kBytes);
	KernelTrial trial;
	int timed = 0;
	// which: the size it is told. fastBytes, bytes: what each of the two has to copy
	const auto play = [&](uint64_t which, UINT64 fastBytes, UINT64 bytes) {
		trial.For(which);
		int pictures = 0;
		for (; pictures < 1000 && trial.Is() == KernelTrial::State::Running; ++pictures)
		{
			for (const auto& t : times.Read())
			{
				timed += t.seconds > 0.0;
				trial.Took(t.tag, t.seconds);
			}
			const auto turn = trial.Next();
			const uint32_t place = times.Begin(bench.list.Get(), turn.tag);
			bench.list->CopyBufferRegion(to.Get(), 0u, from.Get(), 0u, turn.fast ? fastBytes : bytes);
			times.End(bench.list.Get(), place);
			if (!bench.Run())
				break;
		}
		return std::to_string(pictures) + " pictures, " + std::to_string(trial.Gain() * 100.0) + " % quicker, " + std::to_string(timed) + " times";
	};
	const std::string half = play(1u, kBytes / 2u, kBytes);
	const bool fast = trial.Is() == KernelTrial::State::Fast && trial.Next().fast;
	Check("Kernel trial: the kernel that is quicker stays", fast && timed > 0, half);
	const std::string twice = play(2u, kBytes, kBytes / 2u);
	Check("Kernel trial: one that is slower goes", trial.Is() == KernelTrial::State::Ordinary && !trial.Next().fast, twice);

	// Commands that are never carried out have no time, and hold nothing up
	uint32_t given = 0u, none = 0u;
	for (uint32_t i = 0; i < KernelTimes::kPlaces + 4u; ++i)
	{
		const uint32_t place = times.Begin(bench.list.Get(), i + 1u);
		given += place != KernelTimes::kNone;
		times.End(bench.list.Get(), place);
	}
	bench.list->Close();
	bench.allocator->Reset();
	bench.list->Reset(bench.allocator.Get(), nullptr);
	for (uint32_t i = 0; i < 8u * KernelTimes::kGone; ++i)
		for (const auto& t : times.Read())
			none += t.seconds == 0.0;
	const uint32_t again = times.Begin(bench.list.Get(), 7u);
	times.End(bench.list.Get(), again);
	const bool ran = bench.Run();
	const auto& read = times.Read();
	Check("Kernel trial: commands that are never carried out are given up", given == KernelTimes::kPlaces && none == given && ran && read.size() == 1u && read[0].tag == 7u,
		std::to_string(given) + " begun, " + std::to_string(none) + " given up, " + std::to_string(read.size()) + " after that");
}
} // namespace trial_checks
