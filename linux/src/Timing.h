// GPU time of the dll's evaluations per real frame, for the OptiScaler tab
#pragma once

#include "Platform.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>

namespace Timing
{
	// Someone reads the times: the tab was drawn a moment ago, or its test runs
	bool Wanted();
	void TabDrawn();

	// A real frame's first evaluation is about to be recorded
	void RealFrame();
	uint64_t CurrentFrame();

	// What an evaluation's GPU time is split into, where that is asked for
	enum Pass : uint32_t
	{
		Rest, // all the others
		FlowNets,
		UNet,
		Splat,
		MotionMap,
		Stem,
		Blend, // the sharp one or XeFG's
		StillUi, // Cleaner UI's own, the rest of it is in the stem and the blend
		Passes,
	};

	// What this thread records into list from here on is pass's. Does nothing in an evaluation that isn't split
	void Enter(ID3D12GraphicsCommandList* list, Pass pass);

	// GPU time of one evaluation of real frame, or of what its first one recorded into a capture list
	void Add(uint64_t frame, float ms, bool evaluation);

	// The average over the last real frames, generated 0 while there is none yet
	struct Times
	{
		float perGenerated = 0.0f;
		float perReal = 0.0f;
		uint32_t generated = 0; // frames between two real frames
	};

	Times Get();
} // namespace Timing

// Times what is recorded into a command list between Begin and End with timestamp queries, and hands the result to Timing
// some evaluations later, when the GPU is surely done with it. Two lists can be timed at once: an evaluation's and the
// capture list that runs before it, maybe on another queue
class GpuTimer
{
public:
	static constexpr uint32_t None = ~0u; // a slot where nothing is timed

	// Gives what End takes. evaluation: list is the evaluation's own, not a capture list. split: by pass too, for SpeedTest, with
	// a timestamp wherever another pass begins. Those may cost some time themselves
	uint32_t Begin(ID3D12Device* device, ID3D12GraphicsCommandList* list, bool evaluation, bool split = false);
	void End(ID3D12GraphicsCommandList* list, uint32_t slot);

private:
	// Lists between recording one and reading its timestamps: DeferredDestroy's 32 evaluations, each with a capture list
	static constexpr uint32_t Slots = 64;
	// An evaluation has about 15 passes in a row, one that goes over this isn't split
	static constexpr uint32_t Stamps = 32;

	struct Slot
	{
		uint64_t frame = 0;
		bool pending = false;
		bool evaluation = false;
		uint32_t count = 0;            // timestamps
		uint8_t passes[Stamps]{};      // what ran before each but the first, only of a split one
		bool split = false;
	};

	friend void Timing::Enter(ID3D12GraphicsCommandList* list, Timing::Pass pass);
	bool Create(ID3D12Device* device);
	void Read(uint32_t index);

	Microsoft::WRL::ComPtr<ID3D12QueryHeap> heap;
	Microsoft::WRL::ComPtr<ID3D12Resource> readback;
	uint64_t frequency = 0;
	Slot slots[Slots];
	uint32_t next = 0;
	bool failed = false;
	Timing::Pass pass = Timing::Rest; // of the split evaluation being recorded, now
};

// How far the GPU is through the lists of the evaluations: each ends with a write of its number to a buffer the CPU reads.
// For objects that may only go once the GPU is done with them, the dll isn't told the queue its lists run on
class GpuProgress : public std::enable_shared_from_this<GpuProgress>
{
public:
	// At the end of an evaluation's list. Records nothing where the list can't do the write
	void Record(ID3D12Device* device, ID3D12GraphicsCommandList* list);

	// Says whether the GPU is through all evaluations so far, or through the one being recorded too (current). Also true
	// where nothing is recorded and once the device is gone
	std::function<bool()> Reached(bool current);

	// Something is recorded, so what Reached says is more than a guess
	bool Tracks() const { return finished != nullptr; }

private:
	bool Passed(uint32_t evaluation) const;

	Microsoft::WRL::ComPtr<ID3D12Device> device;
	Microsoft::WRL::ComPtr<ID3D12Resource> readback;
	std::atomic<const volatile uint32_t*> finished = nullptr;
	std::atomic<uint32_t> recorded = 0;
	bool failed = false;
};
