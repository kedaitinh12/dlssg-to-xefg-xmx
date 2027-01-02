// The tab's test: what each part of the dll costs or saves on this GPU, in two lines to post. While the game runs every few
// real frames get another variant of the settings, in turns, and the GPU is timed around everything the dll records.
// Then for some seconds the settings as they are run with a timestamp around every pass
#pragma once

#include "NetworkPort.h"
#include "Timing.h"
#include "WaveMatrix.h"

#include <cstdint>
#include <string>
#include <vector>

namespace SpeedTest
{
	// What a set (a real frame and the frames generated after it) runs with. FrameGenerator asks once per set. Without a
	// test they are the tab's and Plugin::options', the rest stays as here
	struct Tweaks
	{
		bool sharpBlend = true;
		bool cleanUi = true;
		bool halfInputs = true;
		bool motionMap = true;
		bool shareFlows = true;
		// The port's kernels, on the path the context was created for
		bool kernels = true;
		bool paddedSplat = true;
		// Where the flow nets run at 0.5 the generated frames of a pair share them
		bool share = true;
		// XeFG's flow nets get each frame's own time, whatever it is, and its flow upsample is its own shader
		bool ownFlows = false;
		// What was only tried so far, or is only on for the GPUs it's known to be faster on
		NetworkPort::Choice choice;
		// Its evaluations are timed by pass (GpuTimer::Begin)
		bool split = false;

		bool operator==(const Tweaks&) const = default;
	};

	// Plain XeFG on the context there is: tweaks without anything of the dll's. The test's variant of that name, and all of a
	// session with DLSSG_TO_XEFG_STOCK=1
	Tweaks XeFGAlone(Tweaks tweaks);

	// Beside NetworkPort::Ran in what EndSet gets: depth and motion vectors were lowered
	constexpr uint32_t RanLowered = 1u << 16;

	// Something is timed: a test is waiting for generated frames or under way
	bool Running();

	// A set's first evaluation of real frame (Timing::CurrentFrame), before anything is recorded
	Tweaks BeginSet(const void* generator, ID3D12Device* device, uint64_t frame);

	// What the set runs on, once its real frame is captured
	struct Situation
	{
		ID3D12Device* device = nullptr;
		const void* context = nullptr; // null: XeFG has none
		uint32_t width = 0;
		uint32_t height = 0;
		uint32_t frames = 0; // generated
		WaveMatrix::Path path = WaveMatrix::Path::None;
		bool hdr16 = false;
		bool multiFrame = false; // model 16
	};
	void Captured(const void* generator, const Situation& situation);

	// The set's last evaluation is recorded. complete: all its frames were generated. failure: what went wrong where they
	// weren't, empty for a cut. ran: what ran in any of them. intervals: what Timing gets of it, one per timed command list
	void EndSet(const void* generator, bool complete, const std::string& failure, uint32_t ran, uint32_t intervals);

	// The generator is about to go
	void Gone(const void* generator);
	// and the whole feature, the game may be closing
	void Shutdown();

	// Timing has all the GPU times of a real frame. True: it's one of the test's, not for the tab's average
	bool Timed(uint64_t frame, float ms, uint32_t intervals);
	// Before that, for each of its evaluations that was split
	void TimedPasses(uint64_t frame, const float (&ms)[Timing::Passes]);

	// The tab's side
	enum class State
	{
		Idle,
		Waiting,   // for generated frames
		Preparing, // every variant runs until it's steady, with all of its kernels there
		Measuring,
		Splitting, // the settings as they are once more, timed by pass. What was measured is a result from here on
		Reading, // the last times are on their way
	};

	struct Row
	{
		std::string name;
		float ms = 0.0f;        // 0: it wasn't measured, difference says why
		std::string difference; // empty for the settings as they are
	};

	struct View
	{
		State state = State::Idle;
		float progress = 0.0f; // of all from Measuring on, 0 to 1
		uint32_t seconds = 0;  // left, about. 0: not known yet
		std::string message;   // why the last test ended without a result
		std::vector<Row> rows; // the last result
		std::string what;      // what it was measured on
		std::string noise;     // how far the same settings are apart
		bool noisy = false;    // too far to tell small differences
		std::string line;
		std::string passes; // the second line, the frame's time by pass
	};

	void Start();
	void Stop();
	View Get();
} // namespace SpeedTest
