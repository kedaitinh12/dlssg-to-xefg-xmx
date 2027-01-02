#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The U-Net's last step and the composition in one of ACO's kernels (AcoUNetPolicy.h, ComposePass), once ACO's kernels run the U-Net. The option is off by
// default, and then nothing here runs. After DeferTail, LateTail and MeasureCompose of Valarck's builds (src/TunedNative.inl, GPL-3.0). See NOTICE.md.
//
// The two are recorded in different places. The U-Net's chain (MfgUNetChainRuntime.h) gets to step 11 first and offers it here. The composition by quads
// (OpticalD3d12.cpp) comes some barriers later:
//
//   1. The pipeline is made, as the U-Net's are (AcoUNetD3d12.h, Way). If AMD's driver refuses it, the two stay apart for the session.
//   2. Step 11 and the composition are recorded as ever. After that both ways make the picture once more in images of their own, and pieces of the two are compared
//      on the CPU, at first the corners and the middle. The first time is in a list where no kernel of the U-Net's runs for the first time (AcoFirstRun.h).
//   3. The two ways take turns in those images, and the graphics card's clock says which is faster (KernelTrialPolicy.h). None of it is shown.
//   4. Where it's the one, step 11 is left out and the kernel makes the picture. If what comes after isn't the composition that was expected, step 11 is recorded
//      then and there, before anything can read what it writes, with the textures back in the states that it had (Late).
//
// All of the commands of one Execute are recorded by one thread. Others only ask for the state.

#include "AcoFirstRun.h"
#include "AcoUNetD3d12.h"
#include "../KernelTimes.h"
#include "../KernelTrialPolicy.h"

#include <array>
#include <atomic>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <vector>

namespace xefg_aco
{

enum class Mode : uint8_t
{
	Off,
	Trial, // compare, then take turns
	Keep,  // compare, then use them whatever the clock says. Only for tests, XEFG_ACO_UNET=2
};

enum class Stage : uint8_t { Off, Waiting, Making, Comparing, Measuring, On, Slower, NoTimes, Refused }; // Waiting: for the U-Net's chain, or its last step's composition
enum class Refusal : uint8_t { None, Card, Files, Crashed, Driver, Memory, Clock, Different, Composition };

struct Status
{
	Stage stage = Stage::Off;
	Refusal refusal = Refusal::None;
	uint8_t done = 0u, of = 0u; // Making, Comparing
	float gain = 0.0f;          // 0.1: a tenth less time than the ordinary ones
};
static_assert(sizeof(Status) == 8u && std::atomic<Status>::is_always_lock_free);

constexpr const char* NameOf(Refusal r) noexcept
{
	constexpr const char* names[]{ "none", "card", "files", "crashed_before", "driver", "memory", "clock", "different", "composition" };
	return names[static_cast<size_t>(r)];
}

// The list's own methods, past any hook
struct ListCalls
{
	void (STDMETHODCALLTYPE* setRootSig)(ID3D12GraphicsCommandList*, ID3D12RootSignature*) = nullptr;
	void (STDMETHODCALLTYPE* setPso)(ID3D12GraphicsCommandList*, ID3D12PipelineState*) = nullptr;
	void (STDMETHODCALLTYPE* setRootTable)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_DESCRIPTOR_HANDLE) = nullptr;
	void (STDMETHODCALLTYPE* setRootConsts)(ID3D12GraphicsCommandList*, UINT, UINT, const void*, UINT) = nullptr;
	void (STDMETHODCALLTYPE* resourceBarrier)(ID3D12GraphicsCommandList*, UINT, const D3D12_RESOURCE_BARRIER*) = nullptr;
	void (STDMETHODCALLTYPE* dispatch)(ID3D12GraphicsCommandList*, UINT, UINT, UINT) = nullptr;
	void (STDMETHODCALLTYPE* copyTextureRegion)(ID3D12GraphicsCommandList*, const D3D12_TEXTURE_COPY_LOCATION*, UINT, UINT, UINT, const D3D12_TEXTURE_COPY_LOCATION*, const D3D12_BOX*) = nullptr;
};

// Step 11, as the chain has it for ACO's kernel of its own
struct Tail
{
	ID3D12GraphicsCommandList* list = nullptr;
	Pass pass; // LastPass
	ID3D12RootSignature* root = nullptr;
	ID3D12PipelineState* pipeline = nullptr;
	D3D12_GPU_DESCRIPTOR_HANDLE skip{}, made{}; // what it reads and writes of XeFG's
	uint32_t width = 0u, height = 0u;           // of what it writes
	Tensor in;
	Memory weights, params;
};

// The composition that has come after it
struct Composition
{
	ID3D12Device* device = nullptr;
	uint32_t numbers[64]{}; // of D12ComposeQuads
	ComposeMemory memory;
	D3D12_GPU_DESCRIPTOR_HANDLE picture{}, older{}, newer{}, motion{}, noise{};
	uint32_t format = 0u;   // the DXGI_FORMAT of the picture's view, of 32 bits a pixel
	uint64_t skip = 0u;     // the texture that step 11 adds. 0: it isn't known
	// Descriptors of this mod's own in the heap that is set, for the two images. Each set of two is only written again after the others
	bool (*own)(void* user, uint32_t index, D3D12_CPU_DESCRIPTOR_HANDLE& cpu, D3D12_GPU_DESCRIPTOR_HANDLE& gpu) noexcept = nullptr;
	void* user = nullptr;
};

class Compose
{
public:
	static constexpr uint32_t kPieceW = 256u, kPieceH = 64u, kPieces = 5u; // the corners and the middle
	static constexpr uint32_t kOwnSets = 4u;      // of two descriptors
	static constexpr uint32_t kRests = 2u;        // pictures until what was copied is read
	static constexpr uint32_t kPause = 20u;       // pictures from one piece to the next
	static constexpr uint32_t kMostLooks = 60u;   // pieces of an empty picture, after which they count
	static constexpr uint32_t kMostLost = 8u;     // pieces in a row that never came
	static constexpr uint32_t kMostLate = 8u, kStandsDown = 120u; // how often step 11 was late until it's never left out again, and the pictures until it is once more
	static constexpr uint32_t kLongEnough = 600u; // pictures with the kernel, until a crash isn't taken for its
	static constexpr size_t kMostBarriers = 64u;

	struct Hooks
	{
		bool (*begin)() noexcept = nullptr;   // before the pipeline. False: a game crashed on it before
		bool (*alone)() noexcept = nullptr;   // after it. True: the pipeline is made without its root signature, as after such a crash
		void (*settled)() noexcept = nullptr; // it has run for a while
		void (*retire)(ComPtr<ID3D12Resource>&&) noexcept = nullptr;
		void (*log)(const char*, const std::string&) noexcept = nullptr;
	};
	void Install(const Hooks& hooks) noexcept
	{
		std::scoped_lock lock(mutex_);
		ResetLocked();
		hooks_ = hooks;
	}
	// For another device
	void Reset() noexcept
	{
		std::scoped_lock lock(mutex_);
		ResetLocked();
	}

	void Want(Mode mode) noexcept { wanted_.store(mode, std::memory_order_release); }
	Mode Wanted() const noexcept { return wanted_.load(std::memory_order_acquire); }
	// Only for tests, XEFG_ACO_COMPOSE_TEST=late: every other composition is taken for another one than was expected
	void TestLate(bool on) noexcept { testLate_.store(on, std::memory_order_release); }
	void Again() noexcept { again_.store(true, std::memory_order_release); }
	Status Is() const noexcept
	{
		const Status s = status_.load(std::memory_order_acquire);
		return Wanted() == Mode::Off ? Status{} : s.stage == Stage::Off ? Status{ Stage::Waiting } : s;
	}

	// ---- Where the U-Net is recorded

	// Before the chain's last step: whether the composition by quads that this kernel can stand in for is likely to come after it
	void Expect(ID3D12GraphicsCommandList* list, bool plain) noexcept
	{
		std::scoped_lock lock(mutex_);
		expects_ = plain ? list : nullptr;
	}
	bool Expected(ID3D12GraphicsCommandList* list) const noexcept
	{
		if (Wanted() == Mode::Off)
			return false;
		std::scoped_lock lock(mutex_);
		return list != nullptr && expects_ == list;
	}

	// ACO's kernels run the U-Net and have got to step 11. make, object: the driver's way (Way, or a function as its make) and the kernel, for the first time.
	// True: the step isn't to be recorded
	template<typename Make>
	bool Offer(ID3D12Device* device, const Chip& chip, Make make, const Pack::Object& object, const Tail& tail) noexcept
	{
		std::scoped_lock lock(mutex_);
		if (leftOut_ && tail_.list != tail.list)
			return false; // another list's, which isn't through with it
		tail_ = {};
		leftOut_ = false;
		barriers_.clear();
		if (Wanted() == Mode::Off || tail.list == nullptr || expects_ != tail.list)
			return false;
		expects_ = nullptr;
		if (again_.exchange(false, std::memory_order_acq_rel) && refusal_ != Refusal::None)
		{
			refusal_ = Refusal::None;
			begun_ = settled_ = false;
			used_ = lates_ = 0u;
			AnewLocked(0u);
		}
		if (refusal_ != Refusal::None || !MakeLocked(device, chip, make, object))
			return false;
		tail_ = tail;
		if (holds_ != 0u)
			--holds_;
		leftOut_ = on_ && holds_ == 0u;
		return leftOut_;
	}

	// ---- After it, in the same list

	bool LeftOut(ID3D12GraphicsCommandList* list) const noexcept
	{
		if (Wanted() == Mode::Off && !leftOut_.load(std::memory_order_acquire))
			return false;
		std::scoped_lock lock(mutex_);
		return leftOut_ && tail_.list == list;
	}

	// XeFG's descriptors for what the last step reads and writes, if it's one of this list's that a composition can take
	bool Textures(ID3D12GraphicsCommandList* list, D3D12_GPU_DESCRIPTOR_HANDLE& skip, D3D12_GPU_DESCRIPTOR_HANDLE& made) const noexcept
	{
		if (Wanted() == Mode::Off && !leftOut_.load(std::memory_order_acquire))
			return false;
		std::scoped_lock lock(mutex_);
		skip = tail_.skip, made = tail_.made;
		return list != nullptr && tail_.list == list;
	}

	// XeFG's barriers, before they are recorded. True: step 11 has been recorded first, because one of them says that other textures use the same memory from here
	// on. The caller sets XeFG's state again
	bool OnBarriers(ID3D12GraphicsCommandList* list, const ListCalls& calls, UINT count, const D3D12_RESOURCE_BARRIER* barriers) noexcept
	{
		if (Wanted() == Mode::Off && !leftOut_.load(std::memory_order_acquire))
			return false;
		std::scoped_lock lock(mutex_);
		if (tail_.list != list || list == nullptr || barriers == nullptr)
			return false;
		bool fits = barriers_.size() + count <= kMostBarriers;
		for (UINT i = 0u; i < count; ++i)
			fits = fits && barriers[i].Type != D3D12_RESOURCE_BARRIER_TYPE_ALIASING && barriers[i].Flags == D3D12_RESOURCE_BARRIER_FLAG_NONE;
		if (fits)
		{
			try
			{
				barriers_.insert(barriers_.end(), barriers, barriers + count);
				return false;
			}
			catch (...)
			{
			}
		}
		const bool late = leftOut_;
		if (late)
			LateLocked(calls, "barrier");
		tail_ = {}; // its textures can't be had back
		return late;
	}

	// Something else than the composition that was expected comes next. The caller sets XeFG's state again
	void Late(ID3D12GraphicsCommandList* list, const ListCalls& calls, const char* why) noexcept
	{
		std::scoped_lock lock(mutex_);
		if (leftOut_ && tail_.list == list)
			LateLocked(calls, why);
	}
	// The list has no more passes of XeFG's, or gets another heap. True: as Late
	bool End(ID3D12GraphicsCommandList* list, const ListCalls& calls, const char* why) noexcept
	{
		if (Wanted() == Mode::Off && !leftOut_.load(std::memory_order_acquire))
			return false;
		std::scoped_lock lock(mutex_);
		if (expects_ == list)
			expects_ = nullptr;
		if (list == nullptr || tail_.list != list)
			return false;
		const bool late = leftOut_;
		if (late)
			LateLocked(calls, why);
		tail_ = {};
		barriers_.clear();
		return late;
	}

	// The composition. c: null where it isn't the one by quads. True: this has recorded the picture. False: the caller has to, and Try after it
	bool Record(ID3D12GraphicsCommandList* list, const ListCalls& calls, const Composition* c) noexcept
	{
		if (Wanted() == Mode::Off && !leftOut_.load(std::memory_order_acquire))
			return false;
		std::scoped_lock lock(mutex_);
		both_ = {};
		if (tail_.list != list || list == nullptr)
			return false;
		if (c != nullptr && Fits(*c) && !(testLate_.load(std::memory_order_acquire) && leftOut_ && ++tested_ % 2u == 0u))
			both_ = ComposePass(tail_.width, tail_.height, tail_.in, tail_.weights, tail_.params, c->numbers, c->memory);
		const uint64_t key = c != nullptr && both_.Valid() ? uint64_t(c->numbers[12]) << 32u | uint64_t(c->numbers[13]) << 8u | (c->format & 0xffu) : 0u;
		if (key == 0u || key != key_)
		{
			if (leftOut_)
				LateLocked(calls, key == 0u ? "composition" : "size");
			if (key == 0u)
				tail_ = {};
			else
				AnewLocked(key);
			return false;
		}
		if (!leftOut_)
			return false;
		RunBoth(calls, *c, c->picture);
		leftOut_ = false;
		tail_ = {};
		lates_ = 0u;
		Used();
		return true;
	}

	// After the ordinary composition, whose picture stays. ordinary(D3D12_GPU_DESCRIPTOR_HANDLE): records it once more into another image
	template<typename Ordinary>
	void Try(ID3D12GraphicsCommandList* list, const ListCalls& calls, const Composition* c, Ordinary&& ordinary) noexcept
	{
		if (Wanted() == Mode::Off)
			return;
		std::scoped_lock lock(mutex_);
		if (tail_.list != list || list == nullptr || c == nullptr || !both_.Valid() || refusal_ != Refusal::None)
			return;
		if (on_)
		{
			LetGo();
			tail_ = {};
			return;
		}
		if (!times_ && !StartClock(c->device))
			return;
		for (const auto& time : times_->Read())
			Arrive(time);
		if (!Judge())
			return;
		const Mode mode = Wanted();
		using State = xefg_dp4a_perf::KernelTrial::State;
		if (passed_ && (mode == Mode::Keep || trial_.Is() != State::Running))
		{
			on_ = mode == Mode::Keep || trial_.Is() == State::Fast;
			Tell(mode);
			if (!on_)
				LetGo();
			return;
		}
		if (!passed_)
		{
			if (pause_ != 0u)
				--pause_;
			else if (!sent_ && MayRun() && Images(*c))
			{
				Uav(calls);
				ordinary(gpu_[0]);
				RunBoth(calls, *c, gpu_[1]);
				Uav(calls);
				Send(calls, *c);
				Used();
			}
			Tell(mode);
			return;
		}
		if (!Images(*c))
			return;
		const auto turn = trial_.Next();
		Uav(calls);
		const uint32_t place = Begin(turn.tag);
		if (turn.fast)
			RunBoth(calls, *c, gpu_[1]);
		else
		{
			Repeat(calls); // the same bytes once more
			ordinary(gpu_[0]);
		}
		times_->End(tail_.list, turn.tag != 0u ? place : xefg_dp4a_perf::KernelTimes::kNone);
		Uav(calls);
		Used();
		Tell(mode);
	}

private:
	void ResetLocked() noexcept
	{
		root_.Reset();
		pipeline_.Reset();
		given_.Reset();
		EndFirst(false);
		ran_ = rooted_ = alone_ = false;
		if (back_ && read_)
			back_->Unmap(0u, nullptr);
		read_ = nullptr;
		back_.Reset();
		for (auto& i : images_)
			i.Reset();
		imageW_ = imageH_ = imageFormat_ = 0u;
		times_.reset();
		tail_ = {};
		expects_ = nullptr;
		leftOut_ = false;
		barriers_.clear();
		refusal_ = Refusal::None;
		begun_ = settled_ = false;
		used_ = lates_ = holds_ = 0u;
		AnewLocked(0u);
		Publish({});
	}
	// Another size, or another kind of picture
	void AnewLocked(uint64_t key) noexcept
	{
		key_ = key;
		on_ = passed_ = sent_ = arrived_ = false;
		done_ = looks_ = lost_ = pause_ = furthest_ = 0u;
		trial_.For(key);
		if (key == 0u)
			trial_ = {};
	}

	void Say(const std::string& fields) const noexcept
	{
		if (hooks_.log)
			hooks_.log("aco_compose", fields);
	}
	void Publish(Status s) noexcept { status_.store(s, std::memory_order_release); }
	void Settle() noexcept
	{
		if (begun_ && !settled_ && hooks_.settled)
			hooks_.settled();
		settled_ = true;
	}
	void Used() noexcept
	{
		if (++used_ >= kLongEnough)
			Settle();
	}
	void Refuse(Refusal why, const std::string& more = {}) noexcept
	{
		if (refusal_ != Refusal::None)
			return;
		refusal_ = why;
		on_ = false;
		EndFirst(false);
		Say("\"state\":\"refused\",\"reason\":\"" + std::string(NameOf(why)) + "\"" + more);
		if (why != Refusal::Crashed)
			Settle();
		LetGo();
		Publish({ Stage::Refused, why });
	}
	void LetGo() noexcept
	{
		for (auto& i : images_)
			if (i && hooks_.retire)
				hooks_.retire(std::move(i));
		for (auto& i : images_)
			i.Reset();
		imageW_ = imageH_ = imageFormat_ = 0u;
	}

	template<typename Make>
	bool MakeLocked(ID3D12Device* device, const Chip& chip, Make make, const Pack::Object& object) noexcept
	{
		if (pipeline_)
			return true;
		if (!begun_)
		{
			if (hooks_.begin && !hooks_.begin())
				return Refuse(Refusal::Crashed), false;
			begun_ = true;
			Say("\"state\":\"making\",\"chip\":\"" + std::string(chip.name) + "\"");
			Publish({ Stage::Making, Refusal::None, 1u, 1u });
		}
		if (object.elf.empty())
			return Refuse(Refusal::Files), false;
		HRESULT hr = root_ ? S_OK : MakeRoot(device, root_, kComposeTables, kComposeWritten);
		if constexpr (std::is_same_v<Make, Way>)
		{
			if (alone_ || (hooks_.alone && hooks_.alone()))
				make.withRoot = nullptr;
			if (SUCCEEDED(hr))
				hr = make(device, chip, root_.Get(), object.elf, object.threads, pipeline_.ReleaseAndGetAddressOf());
			rooted_ = make.withRoot != nullptr;
		}
		else if (SUCCEEDED(hr))
			hr = make(device, chip, object.elf, object.threads, pipeline_.ReleaseAndGetAddressOf());
		if (FAILED(hr) || !pipeline_)
		{
			char number[16];
			std::snprintf(number, sizeof(number), "0x%08lX", static_cast<unsigned long>(hr));
			return Refuse(Refusal::Driver, ",\"hr\":\"" + std::string(number) + "\""), false;
		}
		Say(std::string("\"state\":\"made\",\"with_root_signature\":") + (rooted_ ? "true" : "false"));
		return false; // that was enough for one picture
	}

	// What this kernel reads has to be there still: nobody may have taken the texture that step 11 adds away since
	bool Fits(const Composition& c) const noexcept
	{
		if (c.skip == 0u || c.device == nullptr || c.picture.ptr == 0u || c.older.ptr == 0u || c.newer.ptr == 0u || c.motion.ptr == 0u || c.noise.ptr == 0u)
			return false;
		bool there = true;
		for (const auto& b : barriers_)
			if (b.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION && reinterpret_cast<uint64_t>(b.Transition.pResource) == c.skip)
				there = (static_cast<uint32_t>(b.Transition.StateAfter) & static_cast<uint32_t>(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)) != 0u;
		return there;
	}

	static void Uav(ID3D12GraphicsCommandList* list, const ListCalls& calls) noexcept
	{
		D3D12_RESOURCE_BARRIER b{};
		b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
		calls.resourceBarrier(list, 1u, &b);
	}
	void Uav(const ListCalls& calls) const noexcept { Uav(tail_.list, calls); }

	void RunBoth(const ListCalls& calls, const Composition& c, D3D12_GPU_DESCRIPTOR_HANDLE target) const noexcept
	{
		ID3D12GraphicsCommandList* const list = tail_.list;
		calls.setRootSig(list, root_.Get());
		calls.setPso(list, pipeline_.Get());
		calls.setRootConsts(list, 0u, both_.used, both_.words, 0u);
		const D3D12_GPU_DESCRIPTOR_HANDLE tables[kComposeTables]{ tail_.skip, target, c.older, c.newer, c.motion, c.noise };
		for (UINT i = 0u; i < kComposeTables; ++i)
			calls.setRootTable(list, i + 1u, tables[i]);
		calls.dispatch(list, both_.x, both_.y, both_.z);
	}

	// Step 11 by itself, between XeFG's barriers taken back and given again
	void Repeat(const ListCalls& calls) const noexcept
	{
		ID3D12GraphicsCommandList* const list = tail_.list;
		for (size_t i = barriers_.size(); i-- > 0u;)
			if (D3D12_RESOURCE_BARRIER b = barriers_[i]; b.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION)
			{
				std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
				calls.resourceBarrier(list, 1u, &b);
			}
		calls.setRootSig(list, tail_.root);
		calls.setPso(list, tail_.pipeline);
		calls.setRootConsts(list, 0u, tail_.pass.used, tail_.pass.words, 0u);
		calls.setRootTable(list, 1u, tail_.skip);
		calls.setRootTable(list, 4u, tail_.made);
		calls.dispatch(list, tail_.pass.x, tail_.pass.y, tail_.pass.z);
		Uav(calls);
		for (const auto& b : barriers_)
			if (b.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION)
				calls.resourceBarrier(list, 1u, &b);
	}
	void LateLocked(const ListCalls& calls, const char* why) noexcept
	{
		Repeat(calls);
		leftOut_ = false;
		holds_ = kStandsDown;
		if (testLate_.load(std::memory_order_acquire))
			holds_ = lates_ = 0u;
		if (++lates_ <= 1u || lates_ == kMostLate)
			Say("\"state\":\"last_step_late\",\"why\":\"" + std::string(why) + "\",\"times\":" + std::to_string(lates_));
		if (lates_ >= kMostLate)
			Refuse(Refusal::Composition);
	}

	bool StartClock(ID3D12Device* device) noexcept
	{
		// Only for its clock. The lists go to the game's
		D3D12_COMMAND_QUEUE_DESC desc{};
		ComPtr<ID3D12CommandQueue> queue;
		try
		{
			times_ = std::make_unique<xefg_dp4a_perf::KernelTimes>();
		}
		catch (...)
		{
			return Refuse(Refusal::Memory), false;
		}
		if (device == nullptr || FAILED(device->CreateCommandQueue(&desc, IID_PPV_ARGS(queue.GetAddressOf()))) || !times_->Start(device, queue.Get()))
			return Refuse(Refusal::Clock), false;
		return true;
	}
	bool Images(const Composition& c) noexcept
	{
		const uint32_t w = c.numbers[12], h = c.numbers[13];
		if (images_[1] && imageW_ == w && imageH_ == h && imageFormat_ == c.format)
			return true;
		if (w < kPieceW || h < kPieceH || c.own == nullptr)
			return Refuse(Refusal::Composition), false;
		LetGo();
		const uint32_t set = made_++ % kOwnSets;
		for (uint32_t i = 0u; i < 2u; ++i)
		{
			D3D12_HEAP_PROPERTIES heap{};
			heap.Type = D3D12_HEAP_TYPE_DEFAULT;
			D3D12_RESOURCE_DESC d{};
			d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
			d.Width = w;
			d.Height = h;
			d.DepthOrArraySize = d.MipLevels = 1u;
			d.Format = static_cast<DXGI_FORMAT>(c.format);
			d.SampleDesc.Count = 1u;
			d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
			D3D12_CPU_DESCRIPTOR_HANDLE cpu{};
			if (!c.own(c.user, 2u * set + i, cpu, gpu_[i]))
				return Refuse(Refusal::Composition, ",\"why\":\"descriptors\""), false;
			if (FAILED(c.device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
					IID_PPV_ARGS(images_[i].ReleaseAndGetAddressOf()))) || !images_[i])
				return Refuse(Refusal::Memory), false;
			(void)images_[i]->SetName(L"xefg_aco_compose");
			D3D12_UNORDERED_ACCESS_VIEW_DESC v{};
			v.Format = d.Format;
			v.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
			c.device->CreateUnorderedAccessView(images_[i].Get(), nullptr, &v, cpu);
		}
		imageW_ = w, imageH_ = h, imageFormat_ = c.format;
		return true;
	}

	static constexpr uint32_t kPitch = kPieceW * 4u, kPieceBytes = kPitch * kPieceH;
	static_assert(kPitch % D3D12_TEXTURE_DATA_PITCH_ALIGNMENT == 0u && kPieceBytes % 512u == 0u);

	void Send(const ListCalls& calls, const Composition& c) noexcept
	{
		if (!back_)
		{
			D3D12_HEAP_PROPERTIES heap{};
			heap.Type = D3D12_HEAP_TYPE_READBACK;
			D3D12_RESOURCE_DESC d{};
			d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
			d.Width = 2u * kPieceBytes;
			d.Height = d.DepthOrArraySize = d.MipLevels = 1u;
			d.SampleDesc.Count = 1u;
			d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
			void* at = nullptr;
			if (FAILED(c.device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(back_.GetAddressOf()))) || !back_ ||
				FAILED(back_->Map(0u, nullptr, &at)))
				return Refuse(Refusal::Memory);
			read_ = static_cast<uint8_t*>(at);
		}
		// Should nothing be copied after all, these differ
		std::memset(read_, 0x00, kPieceBytes);
		std::memset(read_ + kPieceBytes, 0xFF, kPieceBytes);
		ID3D12GraphicsCommandList* const list = tail_.list;
		const uint32_t at = looks_ % 5u, w = imageW_ - kPieceW, h = imageH_ - kPieceH;
		const uint32_t x = at == 4u ? w / 2u : at & 1u ? w : 0u, y = at == 4u ? h / 2u : at & 2u ? h : 0u;
		const D3D12_BOX box{ x, y, 0u, x + kPieceW, y + kPieceH, 1u };
		const uint32_t place = Begin(kPiece);
		if (first_ != 0u && firstSerial_ == 0u)
			firstSerial_ = serial_;
		for (uint32_t i = 0u; i < 2u; ++i)
		{
			D3D12_RESOURCE_BARRIER b{};
			b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
			b.Transition.pResource = images_[i].Get();
			b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
			b.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
			b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
			calls.resourceBarrier(list, 1u, &b);
			D3D12_TEXTURE_COPY_LOCATION from{}, to{};
			from.pResource = images_[i].Get();
			from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
			to.pResource = back_.Get();
			to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
			to.PlacedFootprint.Offset = uint64_t(i) * kPieceBytes;
			to.PlacedFootprint.Footprint.Format = static_cast<DXGI_FORMAT>(imageFormat_);
			to.PlacedFootprint.Footprint.Width = kPieceW;
			to.PlacedFootprint.Footprint.Height = kPieceH;
			to.PlacedFootprint.Footprint.Depth = 1u;
			to.PlacedFootprint.Footprint.RowPitch = kPitch;
			calls.copyTextureRegion(list, &to, 0u, 0u, 0u, &from, &box);
			std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
			calls.resourceBarrier(list, 1u, &b);
		}
		times_->End(list, place);
		sent_ = true;
		arrived_ = false;
		sentX_ = x, sentY_ = y;
		sentKey_ = key_;
	}

	// tag: the trial's, 0 for none, or kPiece
	static constexpr uint32_t kPiece = ~0u;
	uint32_t Begin(uint32_t tag) noexcept
	{
		if (tag == 0u)
			return xefg_dp4a_perf::KernelTimes::kNone;
		if (++serial_ == 0u)
			++serial_;
		tickets_[serial_ % tickets_.size()] = { key_, serial_, tag };
		return times_->Begin(tail_.list, serial_);
	}
	// Whether the kernel can be recorded in this picture: it has run before, or no other one runs for the first time
	bool MayRun() noexcept
	{
		if (ran_)
			return true;
		const uint32_t who = TheFirstRun().Begin();
		if (who == 0u)
			return false;
		first_ = who, firstSerial_ = 0u;
		Say("\"state\":\"first_run\"");
		return true;
	}
	void EndFirst(bool ran) noexcept
	{
		ran_ = ran_ || (ran && first_ != 0u);
		TheFirstRun().Done(first_);
		first_ = firstSerial_ = 0u;
	}
	void Arrive(const xefg_dp4a_perf::KernelTimes::Time& time) noexcept
	{
		const Ticket t = tickets_[time.tag % tickets_.size()];
		if (first_ != 0u && t.serial == time.tag && t.serial == firstSerial_)
			EndFirst(time.seconds > 0.0); // whatever became of its size
		if (t.serial != time.tag || t.key != key_)
			return;
		if (t.tag != kPiece)
			trial_.Took(t.tag, time.seconds);
		else if (time.seconds > 0.0)
			arrived_ = true, rests_ = kRests;
		else // its commands never ran: once more
			sent_ = false, ++lost_;
	}

	// False: it's refused
	bool Judge() noexcept
	{
		if (lost_ >= kMostLost)
			return Refuse(Refusal::Clock), false;
		if (!sent_ || !arrived_ || rests_-- != 0u)
			return true;
		sent_ = false;
		lost_ = 0u;
		if (sentKey_ != key_)
			return true;
		std::array<uint32_t, kPieceW> a, b;
		Likeness all;
		for (uint32_t y = 0u; y < kPieceH; ++y)
		{
			std::memcpy(a.data(), read_ + y * kPitch, kPitch);
			std::memcpy(b.data(), read_ + kPieceBytes + y * kPitch, kPitch);
			const Likeness l = Alike(a.data(), b.data(), kPieceW, imageFormat_ == static_cast<uint32_t>(DXGI_FORMAT_R10G10B10A2_UNORM));
			all.pixels += l.pixels, all.apart += l.apart;
			all.furthest = (std::max)(all.furthest, l.furthest), all.least = (std::min)(all.least, l.least), all.most = (std::max)(all.most, l.most);
		}
		++looks_;
		if (!all.Fine())
		{
			const std::string more = ",\"size\":\"" + std::to_string(imageW_) + "x" + std::to_string(imageH_) + "\",\"x\":" + std::to_string(sentX_) + ",\"y\":" + std::to_string(sentY_) +
				",\"apart\":" + std::to_string(all.apart) + ",\"of\":" + std::to_string(all.pixels) + ",\"furthest\":" + std::to_string(all.furthest);
			if (!rooted_ || given_)
				return Refuse(Refusal::Different, more), false;
			// The driver may have made something of the empty shader that the root signature came with. Once more without, from the start
			Say("\"state\":\"different_with_root_signature\"" + more);
			given_ = std::move(pipeline_); // the graphics card may not be through with it
			pipeline_.Reset();
			EndFirst(false);
			ran_ = rooted_ = false;
			alone_ = true;
			AnewLocked(0u);
			return false;
		}
		furthest_ = (std::max)(furthest_, all.furthest);
		pause_ = kPause;
		if ((all.Says() || looks_ >= kMostLooks) && ++done_ >= kPieces)
		{
			passed_ = true;
			Say("\"state\":\"alike\",\"size\":\"" + std::to_string(imageW_) + "x" + std::to_string(imageH_) + "\",\"furthest_of_1023\":" + std::to_string(furthest_));
		}
		return true;
	}

	void Tell(Mode mode) noexcept
	{
		using State = xefg_dp4a_perf::KernelTrial::State;
		const State is = trial_.Is();
		const Status now = !passed_ ? Status{ Stage::Comparing, Refusal::None, static_cast<uint8_t>(done_), static_cast<uint8_t>(kPieces) } :
			mode == Mode::Keep   ? Status{ Stage::On } :
			is == State::Running ? Status{ Stage::Measuring } :
			is == State::NoTimes ? Status{ Stage::NoTimes } :
								   Status{ is == State::Fast ? Stage::On : Stage::Slower, Refusal::None, 0u, 0u, static_cast<float>(trial_.Gain()) };
		const Stage before = status_.load(std::memory_order_acquire).stage;
		Publish(now);
		if (now.stage == before || now.stage == Stage::Comparing)
			return;
		char numbers[96];
		std::snprintf(numbers, sizeof(numbers), ",\"less_time_percent\":%.1f,\"give_or_take\":%.1f,\"compared\":%u", 100.0 * trial_.Gain(), 100.0 * trial_.Spread(), trial_.Compared());
		Say(std::string("\"state\":\"") + (now.stage == Stage::Measuring ? "measuring" : now.stage == Stage::On ? "on" : now.stage == Stage::Slower ? "apart_faster" : "no_times") + "\"" +
			(now.stage == Stage::Measuring || mode == Mode::Keep ? "" : numbers));
		if (now.stage == Stage::Slower || now.stage == Stage::NoTimes)
			Settle();
	}

	struct Ticket
	{
		uint64_t key = 0u;
		uint32_t serial = 0u, tag = 0u;
	};

	mutable std::mutex mutex_;
	Hooks hooks_{};
	std::atomic<Mode> wanted_{ Mode::Off };
	std::atomic<Status> status_{};
	std::atomic<bool> again_{ false }, testLate_{ false }, leftOut_{ false };
	ComPtr<ID3D12RootSignature> root_;
	ComPtr<ID3D12PipelineState> pipeline_, given_; // given_: the one with the root signature, which made another picture
	bool rooted_ = false, alone_ = false;
	bool ran_ = false;                       // the graphics card has been through with it at least once
	uint32_t first_ = 0u, firstSerial_ = 0u; // FirstRun's number, 0: it isn't on its way. Its ticket, 0: not recorded yet
	// Of the picture that is recorded
	ID3D12GraphicsCommandList* expects_ = nullptr;
	Tail tail_;
	std::vector<D3D12_RESOURCE_BARRIER> barriers_; // of XeFG's since step 11
	Pass both_;
	// Of this size
	uint64_t key_ = 0u;
	bool on_ = false, passed_ = false, sent_ = false, arrived_ = false;
	uint32_t done_ = 0u, looks_ = 0u, lost_ = 0u, pause_ = 0u, rests_ = 0u, furthest_ = 0u, sentX_ = 0u, sentY_ = 0u;
	uint64_t sentKey_ = 0u;
	xefg_dp4a_perf::KernelTrial trial_;

	std::unique_ptr<xefg_dp4a_perf::KernelTimes> times_;
	std::array<Ticket, 64> tickets_{};
	uint32_t serial_ = 0u;
	ComPtr<ID3D12Resource> images_[2], back_; // the ordinary way's and this one's
	D3D12_GPU_DESCRIPTOR_HANDLE gpu_[2]{};
	uint8_t* read_ = nullptr;
	uint32_t imageW_ = 0u, imageH_ = 0u, imageFormat_ = 0u, made_ = 0u;

	Refusal refusal_ = Refusal::None;
	bool begun_ = false, settled_ = false;
	uint32_t used_ = 0u, lates_ = 0u, holds_ = 0u, tested_ = 0u;
};

// Never destroyed: Direct3D can be gone by the time that this dll goes
inline Compose& TheCompose() noexcept
{
	static Compose& one = *new Compose;
	return one;
}

} // namespace xefg_aco
