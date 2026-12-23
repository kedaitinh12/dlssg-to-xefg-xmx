#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from upstream dlssg-to-xefg (src/XmxUploads.h, FakeMichau, GPL-3.0), see NOTICE.md.

#include "XeFG.h"

#include <d3d12.h>
#include <wrl/client.h>

#include <cstdint>
#include <map>
#include <mutex>
#include <vector>

// XeFG's XMX networks (17 and 15) give each layer its constants through a CBV of a small GPU buffer with 10 slots of 256
// bytes. When constants change, on a context's first pair, with the frame count and with every new interpolation time,
// Execute moves on to the next slot: it writes the slot's CBV, writes the constants to the same offset of an upload buffer
// and copies them over in the evaluation's list, between barriers that only name NON_PIXEL_SHADER_RESOURCE. All but one
// of the testers' GPU hangs on XMX were in the first lists with such copies, any other list has none. The default network
// has its constants in the root signature and never copies.
//
// The barriers don't name VERTEX_AND_CONSTANT_BUFFER, the state constants are read in, and Intel's driver only invalidates its constant cache
// for one that does. The hooks this takes are only installed for a context of those networks, and only act on the list, the device and the
// thread its Execute runs with
namespace XmxUploads
{
	enum class Mode : int32_t
	{
		XeFG,     // XeFG's own copies, nothing is hooked
		States,   // its copies, between barriers that name a state constants can be read in
		Redirect, // no copies: the CBVs read the upload buffer. What doesn't look as expected is recorded as States does
		Probe,    // a test: Redirect, with a copy that nothing reads where XeFG would copy and in front of every evaluation
	};

	const char* Name(Mode mode);

	// The setting ("XmxUploads" in the ini, 0 to 3), or XEFG_XMX_UPLOADS / DLSSG_TO_XEFG_XMX_UPLOADS where one of those is set
	Mode ModeOf(int32_t setting) noexcept;

	// What became of a set's copies
	struct Counts
	{
		uint32_t redirected = 0;
		uint32_t corrected = 0;
		uint32_t passed = 0; // recorded as XeFG did
		uint32_t probes = 0; // the test's own
	};

	struct Recorder;

	// Of one XeFG context, to be destroyed with it: it goes by the addresses of the context's buffers
	class Context
	{
	public:
		Context(ID3D12Device* device, Mode mode) : device(device), mode(mode) {}

	private:
		// A pair's first evaluation is about to be recorded
		void BeginSet();
		// Its last one was, with frameCount generated frames: logs the counts of the first set and after a new count
		void EndSet(uint32_t frameCount);

		friend class Scope;
		friend struct Recorder;

		std::mutex busy; // an evaluation at a time: the DIRECT queue's bridge records on the game's submitting thread
		ID3D12Device* device;
		Mode mode;
		Counts counts;
		uint64_t set = 0;
		uint32_t loggedFrames = 0;
		int32_t listType = -1; // of the last evaluation's list

		// The test copy's buffers
		Microsoft::WRL::ComPtr<ID3D12Resource> probeSource, probeDestination;

		// Address of a slot of XeFG's -> the upload buffer's that holds its constants, for the redirected ones
		std::map<D3D12_GPU_VIRTUAL_ADDRESS, D3D12_GPU_VIRTUAL_ADDRESS> slots;

		// The set each buffer was last redirected in. A slot is written again 10 changes after it was, and is read until
		// the change after its own: with at most one change per set, no earlier than 9 sets after its last reader was
		// recorded. XeFG reuses a set's descriptors after 10. A buffer that changes twice in a set isn't redirected again
		static constexpr uint64_t Never = ~0ull;
		std::map<ID3D12Resource*, uint64_t> changed;
	};

	// Around XeFG::Execute
	class Scope
	{
	public:
		// context: null for a network without uploads
		Scope(Context* context, ID3D12GraphicsCommandList* list, const xefgd_exec_params_t& params);
		~Scope();
		Scope(const Scope&) = delete;
		Scope& operator=(const Scope&) = delete;

	private:
		Context* context;
		std::unique_lock<std::mutex> lock;
		uint32_t last = 0; // generated frames, at the pair's last evaluation
	};
} // namespace XmxUploads
