#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// ACO's kernels in MfgUNetChainRuntime.h: what each picture does with them. The option is off by default, and then nothing here runs.
//
//   1. The pipelines are made, one a picture, with their root signature if the driver takes that (AcoUNetD3d12.h, Way). One that it refuses both ways, and the
//      whole U-Net stays on the ordinary kernels for the session.
//   2. The ordinary kernels make the picture. Beside them ACO's run one step a picture, into a buffer of their own, and a piece of what both wrote is
//      compared on the CPU once the graphics card is through with it, until every byte of every step was (AcoUNetPolicy.h, Check). A difference: once more from 1
//      without the root signature if they had it, or else as 1. A kernel's first run is only ever in a list without another one's (AcoFirstRun.h).
//   3. They take turns, and the graphics card's clock says which are faster (KernelTrialPolicy.h).
//   4. ACO's make the picture where they are faster. A step is compared again now and then.
//   5. Two of the steps have another kernel of ACO's yet, which goes row by row (SweepOf). Now each of these does 2 and 3 for itself, one behind the other, against
//      the ordinary kernel's bytes and the time of the one that runs. A card that isn't quicker with it, or a driver that refuses it, and all stays as it was.
//
// Steps have the same tensors either way, so any of them can run on either kernel. Each size that the chain runs at does 2 to 4 for itself. The chain
// records the commands, and calls this with its mutex held.

#include "AcoCompose.h" // Mode, Status
#include "AcoFirstRun.h"
#include "AcoUNetD3d12.h"
#include "../KernelTimes.h"
#include "../KernelTrialPolicy.h"
#include "../Sha256.h"

#include <array>
#include <atomic>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace xefg_aco
{

struct Hooks
{
	Chip chip{};
	HRESULT (*make)(ID3D12Device*, const Chip&, std::span<const uint8_t>, uint32_t, ID3D12PipelineState**) noexcept = &MakeFromElf;
	HRESULT (*withRoot)(ID3D12Device*, const Chip&, ID3D12RootSignature*, std::span<const uint8_t>, uint32_t, ID3D12PipelineState**) noexcept = &MakeWithRoot;
	bool (*begin)() noexcept = nullptr;   // before the first pipeline. False: a game crashed on them before
	bool (*alone)() noexcept = nullptr;   // after it. True: the pipelines are made without their root signature, as after such a crash
	void (*settled)() noexcept = nullptr; // they have run for a while
	bool bare = false;                    // Vulkan's (src/vulkan/AcoVulkan.h): no root signature, and nothing that has to be written over
};

// What a picture does. compare: the step whose output is compared, kSteps for none
struct Turn
{
	bool fast = false;
	uint32_t first = 0u, last = kLastStep;
	uint32_t compare = kSteps;
	bool proving = false;   // it's the step's other kernel that is compared (SweepOf): the ordinary one makes the step for the picture
	uint32_t swept = 0u;    // a bit for each step that runs on its other kernel
	uint32_t tag = 0u;      // for its time
	uint32_t timed = kSteps; // the step that is timed alone. kSteps: all of them are
	bool wantsSnap = false; // the kernel that copies XeFG's texture to a buffer has to be made
};

// Of one size that the chain runs at
struct Size
{
	uint64_t id = 0u; // 0: new
	Check check;
	xefg_dp4a_perf::KernelTrial trial;
	ComPtr<ID3D12Resource> scratch, back;
	const uint8_t* read = nullptr;
	struct
	{
		bool on = false, arrived = false;
		uint32_t rests = 0u, step = 0u;
		uint32_t sweep = 0u; // 1 and up: for sweeps, the one before
		Shape shape;
		Window window;
	} sent;
	struct Sweep // of kSwept
	{
		Check check;
		xefg_dp4a_perf::KernelTrial trial;
		bool over = false;
	};
	std::array<Sweep, kSwept.size()> sweeps;
	uint32_t proof = 0u; // what this picture compares, as sent.sweep
	bool due = false;
	uint32_t lost = 0u;
	uint64_t seen = 0u;
	Status status;
};

class Route
{
public:
	static constexpr uint32_t kLongEnough = 600u; // pictures with them, until a crash isn't taken for theirs
	static constexpr uint32_t kRests = 2u;        // more pictures until what was copied is read
	static constexpr uint32_t kMostLost = 8u;     // pieces in a row that never came
	static constexpr uint32_t kPlacesAPicture = 4u; // of KernelTimes: what two sizes and the composition begin at most

	void Install(const Hooks& hooks, std::filesystem::path file, void (*log)(const char*, const std::string&) noexcept) noexcept
	{
		Reset();
		hooks_ = hooks;
		file_ = std::move(file);
		log_ = log;
	}
	// For another device, as the chain's own Reset
	void Reset() noexcept
	{
		times_.reset();
		poison_.Reset();
		pipelines_ = {};
		EndFirst(false);
		ran_ = {};
		given_.clear();
		way_ = {};
		rooted_ = 0u;
		root_.Reset();
		live_.clear();
		pack_ = {};
		bytes_.clear();
		opened_ = begun_ = settled_ = false;
		sweeps_ = true;
		refusal_ = Refusal::None;
		pictures_ = closest_ = 0u;
		used_ = 0u;
		Publish({});
	}

	void Want(Mode mode) noexcept { wanted_.store(mode, std::memory_order_release); }
	Mode Wanted() const noexcept { return wanted_.load(std::memory_order_acquire); }
	bool Refused() const noexcept { return refusal_ != Refusal::None; }
	// After a refusal once more from the start, as when the player turns the option on again
	void Again() noexcept { again_.store(true, std::memory_order_release); }
	// Once a picture, before Take
	bool Willing() noexcept
	{
		if (Wanted() == Mode::Off)
			return false;
		if (again_.exchange(false, std::memory_order_acq_rel) && Refused())
		{
			refusal_ = Refusal::None;
			begun_ = settled_ = false;
			sweeps_ = true;
			used_ = 0u;
			for (Size* const s : live_)
				s->id = 0u;
			live_.clear();
		}
		return !Refused();
	}
	Status Is() const noexcept
	{
		const Status s = status_.load(std::memory_order_acquire);
		return Wanted() == Mode::Off ? Status{} : s.stage == Stage::Off ? Status{ Stage::Waiting } : s;
	}

	ID3D12RootSignature* Root() const noexcept { return root_.Get(); }
	ID3D12PipelineState* Pipeline(Kernel kernel) const noexcept { return pipelines_[static_cast<size_t>(kernel)].Get(); }
	const Chip& Card() const noexcept { return hooks_.chip; }
	// The step whose pipeline is being made, which is one of its other kernels where the bit 16 is set. For a test that has something else to make
	uint32_t Making() const noexcept { return making_; }
	// Step 11 of this picture may go with the composition (AcoCompose.h): all steps are these kernels' and stay it. True: it's left out
	bool Offer(ID3D12Device* device, const Size& s, const Tail& tail) const noexcept
	{
		return s.status.stage == Stage::On && TheCompose().Offer(device, hooks_.chip, way_, pack_.Find(Kernel::TailCompose, hooks_.chip.machine), tail);
	}
	// Parameters with which every byte that an ordinary kernel writes is kUnwritten: the scales, then the biases
	D3D12_GPU_VIRTUAL_ADDRESS PoisonScales() const noexcept { return poison_->GetGPUVirtualAddress(); }
	D3D12_GPU_VIRTUAL_ADDRESS PoisonBiases() const noexcept { return PoisonScales() + kMostChannels * sizeof(float); }

	void Refuse(Refusal why, const std::string& more = {}) noexcept
	{
		if (Refused())
			return;
		refusal_ = why;
		EndFirst(false);
		Say("\"state\":\"refused\",\"reason\":\"" + std::string(NameOf(why)) + "\",\"chip\":\"" + hooks_.chip.name + "\"" + more);
		if (why != Refusal::Crashed)
			Settle();
		Publish({ Stage::Refused, why });
	}

	// Once a picture, with the U-Net's input width, the steps that they'd run, the bytes that a comparison needs (0: the caller has them), and whether the inner layers come from
	// another picture (DeepReusePolicy.h)
	Turn Take(ID3D12Device* device, Size& s, uint32_t width, uint32_t first, uint32_t last, uint64_t scratch, bool taken, uint32_t takenFirst, uint32_t takenLast,
		bool snap) noexcept
	{
		Turn t;
		t.first = first, t.last = last;
		const Mode mode = Wanted();
		if (!Open(device))
			return t;
		++pictures_;
		if (s.id == 0u)
		{
			s.id = ++ids_;
			s.sent = {};
			s.due = false;
			s.lost = 0u;
			s.status = {};
			s.check.Begin(first, last);
			s.trial.For(s.id);
			for (size_t k = 0u; k < kSwept.size(); ++k)
			{
				s.sweeps[k] = {};
				s.sweeps[k].check.Begin(kSwept[k], kSwept[k]);
				s.sweeps[k].trial.For(s.id);
			}
			live_.push_back(&s);
		}
		s.seen = pictures_;
		s.proof = 0u;
		for (const auto& time : times_->Read())
			Arrive(time);
		if (first_.who != 0u && first_.serial == 0u)
			EndFirst(false); // nothing was recorded after all
		if (!Make(device, s, width, first, last, snap, t) || !Buffers(device, s, scratch) || !Judge(s))
			return t;

		using State = xefg_dp4a_perf::KernelTrial::State;
		const bool passed = s.check.Passed(), used = passed && (mode == Mode::Keep || s.trial.Is() == State::Fast);
		// Lists that are thrown away keep their places for a while
		const bool room = times_->Room(kPlacesAPicture);
		if (!s.sent.on && room && (!passed || used))
		{
			s.due = s.due || s.check.Due(used);
			if (s.due && !(taken && s.check.Step() >= takenFirst && s.check.Step() <= takenLast) && MayRun(KernelOf(hooks_.chip.family, s.check.Step(), width), s.check.Step(), width))
				t.compare = s.check.Step();
		}
		t.fast = used;
		if (passed && mode == Mode::Trial && s.trial.Is() == State::Running && !taken)
		{
			const auto turn = s.trial.Next();
			t.fast = turn.fast && s.trial.Is() != State::NoTimes;
			t.tag = turn.tag;
		}
		if (used)
			Sweep(device, s, width, taken || !room, t);
		Tell(s, mode);
		if ((t.fast || t.compare < kSteps) && ++used_ >= kLongEnough)
			Settle();
		return t;
	}

	// A time, or that a piece has arrived. Around the commands. step: of one step's other kernel
	uint32_t BeginTime(ID3D12GraphicsCommandList* list, const Size& s, uint32_t trialTag, uint32_t step = kSteps) noexcept
	{
		if (++serial_ == 0u)
			++serial_;
		const uint32_t place = times_->Begin(list, serial_);
		tickets_[serial_ % tickets_.size()] = { s.id, serial_, trialTag, step };
		if (trialTag == 0u && first_.who != 0u && first_.serial == 0u)
			first_.serial = serial_;
		return place;
	}
	void EndTime(ID3D12GraphicsCommandList* list, uint32_t place) noexcept { times_->End(list, place); }

	// What will be compared, with its place in both buffers. The caller copies it to back, the ordinary kernel's first and ACO's kPiece behind it
	Window Send(Size& s, uint32_t step, const Shape& shape) noexcept
	{
		s.sent = { true, false, 0u, step, s.proof, shape, (s.proof != 0u ? s.sweeps[s.proof - 1u].check : s.check).Next(shape) };
		s.due = false;
		// Should nothing be copied after all, these differ
		auto* const at = const_cast<uint8_t*>(s.read);
		std::memset(at, 0x5A, static_cast<size_t>(s.sent.window.bytes));
		std::memset(at + Check::kPiece, 0xA5, static_cast<size_t>(s.sent.window.bytes));
		return s.sent.window;
	}

	// Before a size's tensors go. The two buffers are the caller's to retire
	void Drop(Size& s) noexcept
	{
		if (s.back && s.read)
			s.back->Unmap(0u, nullptr);
		s.read = nullptr;
		std::erase(live_, &s);
		auto scratch = std::move(s.scratch), back = std::move(s.back);
		s = {};
		s.scratch = std::move(scratch), s.back = std::move(back);
	}

private:
	static constexpr uint32_t kMostChannels = 128u;

	void Say(const std::string& fields) const noexcept
	{
		if (log_)
			log_("aco_unet", fields);
	}
	void Publish(Status s) noexcept { status_.store(s, std::memory_order_release); }
	void Settle() noexcept
	{
		if (begun_ && !settled_ && hooks_.settled)
			hooks_.settled();
		settled_ = true;
	}

	bool Open(ID3D12Device* device) noexcept
	{
		if (opened_)
			return true;
		if (!hooks_.chip || hooks_.make == nullptr)
			return Refuse(Refusal::Card), false;
		try
		{
			std::error_code ec;
			const auto size = std::filesystem::file_size(file_, ec);
			if (ec || size > kMostPack)
				return Refuse(Refusal::Files), false;
			bytes_.resize(static_cast<size_t>(size));
			std::ifstream in(file_, std::ios::binary);
			PackHead head;
			sha256_util::Digest sum;
			if (!in.read(reinterpret_cast<char*>(bytes_.data()), static_cast<std::streamsize>(size)) || !Pack::Head(bytes_, head) ||
				!sha256_util::Compute(Pack::Summed(bytes_).data(), Pack::Summed(bytes_).size(), sum) || std::memcmp(sum.data(), head.sha256, sum.size()) != 0 ||
				!pack_.Open(bytes_) || !pack_.Complete(hooks_.chip))
				return Refuse(Refusal::Files), false;
			times_ = std::make_unique<xefg_dp4a_perf::KernelTimes>();
		}
		catch (...)
		{
			return Refuse(Refusal::Files), false;
		}
		// Only for its clock. The lists go to the game's
		D3D12_COMMAND_QUEUE_DESC desc{};
		ComPtr<ID3D12CommandQueue> queue;
		if (FAILED(device->CreateCommandQueue(&desc, IID_PPV_ARGS(queue.GetAddressOf()))) || !times_->Start(device, queue.Get()))
			return Refuse(Refusal::Clock), false;
		if (hooks_.bare)
			return opened_ = true;
		if (FAILED(MakeRoot(device, root_)))
			return Refuse(Refusal::Driver, ",\"kernel\":\"root\""), false;
		void* at = nullptr;
		if (!Buffer(device, 2u * kMostChannels * sizeof(float), D3D12_HEAP_TYPE_UPLOAD, L"xefg_aco_poison", poison_) || FAILED(poison_->Map(0u, nullptr, &at)))
			return Refuse(Refusal::Memory), false;
		for (uint32_t i = 0u; i < 2u * kMostChannels; ++i)
			static_cast<float*>(at)[i] = i < kMostChannels ? 0.0f : static_cast<float>(kUnwritten);
		poison_->Unmap(0u, nullptr);
		opened_ = true;
		return true;
	}

	static std::string Number(HRESULT hr)
	{
		char number[16];
		std::snprintf(number, sizeof(number), "0x%08lX", static_cast<unsigned long>(hr));
		return number;
	}

	// Their output is another one, and the driver had them with their root signature: it may have made something of the empty shader. Once more without. True: so it is
	bool Alone() noexcept
	{
		if (rooted_ == 0u)
			return false;
		for (const Size* const s : live_)
			if (s->check.Passed())
				return false; // at another size they were right
		try
		{
			for (auto& p : pipelines_) // the graphics card may not be through with them
				if (p)
					given_.push_back(std::move(p));
		}
		catch (...)
		{
			return false;
		}
		pipelines_ = {};
		EndFirst(false);
		ran_ = {};
		hooks_.withRoot = way_.withRoot = nullptr;
		rooted_ = 0u;
		for (Size* const s : live_)
			s->id = 0u;
		live_.clear();
		return true;
	}

	static bool Buffer(ID3D12Device* device, uint64_t bytes, D3D12_HEAP_TYPE heap, const wchar_t* name, ComPtr<ID3D12Resource>& made) noexcept
	{
		D3D12_HEAP_PROPERTIES properties{};
		properties.Type = heap;
		D3D12_RESOURCE_DESC d{};
		d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		d.Width = bytes;
		d.Height = d.DepthOrArraySize = d.MipLevels = 1u;
		d.SampleDesc.Count = 1u;
		d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		d.Flags = heap == D3D12_HEAP_TYPE_DEFAULT ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
		const auto state = heap == D3D12_HEAP_TYPE_DEFAULT ? D3D12_RESOURCE_STATE_COMMON : heap == D3D12_HEAP_TYPE_UPLOAD ? D3D12_RESOURCE_STATE_GENERIC_READ : D3D12_RESOURCE_STATE_COPY_DEST;
		if (FAILED(device->CreateCommittedResource(&properties, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, IID_PPV_ARGS(made.ReleaseAndGetAddressOf()))) || !made)
			return false;
		(void)made->SetName(name);
		return true;
	}

	// The steps that go row by row in this picture, and what there is to find out about the next of them
	void Sweep(ID3D12Device* device, Size& s, uint32_t width, bool taken, Turn& t) noexcept
	{
		using State = xefg_dp4a_perf::KernelTrial::State;
		if (!sweeps_)
			return;
		Size::Sweep* next = nullptr;
		uint32_t at = 0u;
		for (uint32_t k = 0u; k < kSwept.size(); ++k)
		{
			auto& w = s.sweeps[k];
			if (kSwept[k] < t.first || kSwept[k] > t.last)
				continue;
			if (w.check.Passed() && w.trial.Is() == State::Fast)
				t.swept |= 1u << kSwept[k];
			if (!w.over && !next)
				next = &w, at = k;
		}
		if (!next || taken || t.compare < kSteps)
			return;
		const uint32_t step = kSwept[at];
		if (!Pipeline(SweepOf(step)))
			return MakeSweep(device, step);
		if (!next->check.Passed())
		{
			if (!s.sent.on && next->check.Due(false) && MayRun(SweepOf(step), step, width))
				t.compare = step, t.proving = true, s.proof = at + 1u, t.swept |= 1u << step;
			return;
		}
		const auto turn = next->trial.Next();
		const State is = next->trial.Is();
		if (is == State::Running)
		{
			t.swept |= turn.fast ? 1u << step : 0u;
			t.tag = turn.tag, t.timed = step;
			return;
		}
		next->over = true;
		char numbers[112];
		std::snprintf(numbers, sizeof(numbers), ",\"less_time_percent\":%.1f,\"give_or_take\":%.1f,\"compared\":%u", 100.0 * next->trial.Gain(), 100.0 * next->trial.Spread(), next->trial.Compared());
		Say("\"state\":\"row_by_row\",\"step\":" + std::to_string(step) + ",\"answer\":\"" + (is == State::Fast ? "faster" : is == State::NoTimes ? "no_times" : "not_faster") + "\"" + numbers);
	}
	void MakeSweep(ID3D12Device* device, uint32_t step) noexcept
	{
		const std::string at = ",\"step\":" + std::to_string(step);
		// The crash latch has to know of these too, also where the others have run for long
		if (settled_)
		{
			settled_ = false;
			used_ = 0u;
			if (hooks_.begin && !hooks_.begin())
				return NoSweeps("crashed_before", at);
		}
		const Kernel kernel = SweepOf(step);
		const auto object = pack_.Find(kernel, hooks_.chip.machine);
		if (object.elf.empty())
			return NoSweeps("no_kernel", at);
		making_ = step | 1u << 16u;
		const HRESULT hr = way_(device, hooks_.chip, root_.Get(), object.elf, object.threads, pipelines_[static_cast<size_t>(kernel)].ReleaseAndGetAddressOf());
		if (FAILED(hr) || !Pipeline(kernel))
			NoSweeps("driver", at + ",\"hr\":\"" + Number(hr) + "\"");
	}
	void NoSweeps(const char* why, const std::string& more) noexcept
	{
		sweeps_ = false;
		Say(std::string("\"state\":\"row_by_row_off\",\"reason\":\"") + why + "\"" + more);
	}

	// One pipeline at most. True once all of them are there
	bool Make(ID3D12Device* device, Size& s, uint32_t width, uint32_t first, uint32_t last, bool snap, Turn& t) noexcept
	{
		uint32_t done = 0u, missing = kSteps;
		for (uint32_t step = first; step <= last; ++step)
			if (Pipeline(KernelOf(hooks_.chip.family, step, width)) != nullptr)
				++done;
			else if (missing == kSteps)
				missing = step;
		const uint32_t of = last + 1u - first;
		if (missing == kSteps)
		{
			t.wantsSnap = last == kLastStep && !snap;
			return !t.wantsSnap;
		}
		if (!begun_)
		{
			if (hooks_.begin && !hooks_.begin())
				return Refuse(Refusal::Crashed), false;
			begun_ = true;
			way_ = { hooks_.make, hooks_.alone && hooks_.alone() ? nullptr : hooks_.withRoot };
			Say("\"state\":\"making\",\"chip\":\"" + std::string(hooks_.chip.name) + "\"");
		}
		const Kernel kernel = KernelOf(hooks_.chip.family, missing, width);
		const auto object = pack_.Find(kernel, hooks_.chip.machine);
		const bool asked = way_.withRoot != nullptr;
		making_ = missing;
		const HRESULT hr = way_(device, hooks_.chip, root_.Get(), object.elf, object.threads, pipelines_[static_cast<size_t>(kernel)].ReleaseAndGetAddressOf());
		if (asked && way_.withRoot == nullptr)
			hooks_.withRoot = nullptr, Say("\"state\":\"without_root_signature\",\"kernel\":" + std::to_string(static_cast<uint32_t>(kernel)) + ",\"hr\":\"" + Number(way_.refused) + "\"");
		if (FAILED(hr) || Pipeline(kernel) == nullptr)
			return Refuse(Refusal::Driver, ",\"kernel\":" + std::to_string(static_cast<uint32_t>(kernel)) + ",\"hr\":\"" + Number(hr) + "\""), false;
		rooted_ += way_.withRoot != nullptr;
		if (done + 1u == of)
			Say("\"state\":\"made\",\"pipelines\":" + std::to_string(of) + ",\"with_root_signature\":" + (way_.withRoot ? "true" : "false") + ",\"machine\":" +
				std::to_string(gTakenAs.load(std::memory_order_relaxed)) + ",\"own_machine\":" + std::to_string(hooks_.chip.machine));
		s.status = { Stage::Making, Refusal::None, static_cast<uint8_t>(done + 1u), static_cast<uint8_t>(of) };
		Show();
		return false;
	}

	bool Buffers(ID3D12Device* device, Size& s, uint64_t scratch) noexcept
	{
		if (s.read)
			return true;
		void* at = nullptr;
		if ((scratch != 0u && !Buffer(device, scratch, D3D12_HEAP_TYPE_DEFAULT, L"xefg_aco_scratch", s.scratch)) ||
			!Buffer(device, 2u * Check::kPiece, D3D12_HEAP_TYPE_READBACK, L"xefg_aco_back", s.back) || FAILED(s.back->Map(0u, nullptr, &at)))
			return Refuse(Refusal::Memory), false;
		s.read = static_cast<const uint8_t*>(at);
		return true;
	}

	// Whether a kernel of this step can be recorded in this picture: it has run before, or no other one runs for the first time
	bool MayRun(Kernel kernel, uint32_t step, uint32_t width) noexcept
	{
		if (ran_[static_cast<size_t>(kernel)])
			return true;
		const uint32_t who = TheFirstRun().Begin();
		if (who == 0u)
			return false;
		first_ = { who, 0u, kernel };
		// Should the graphics card hang in it, this is the log's last line of these
		Say("\"state\":\"first_run\",\"kernel\":" + std::to_string(static_cast<uint32_t>(kernel)) + ",\"step\":" + std::to_string(step) + ",\"width\":" + std::to_string(width));
		return true;
	}
	void EndFirst(bool ran) noexcept
	{
		if (first_.who == 0u)
			return;
		if (ran)
			ran_[static_cast<size_t>(first_.kernel)] = true;
		TheFirstRun().Done(first_.who);
		first_ = {};
	}

	void Arrive(const xefg_dp4a_perf::KernelTimes::Time& time) noexcept
	{
		const Ticket ticket = tickets_[time.tag % tickets_.size()];
		if (ticket.serial != time.tag)
			return;
		if (first_.who != 0u && ticket.serial == first_.serial)
			EndFirst(time.seconds > 0.0); // whatever became of its size
		for (Size* const s : live_)
		{
			if (s->id != ticket.size)
				continue;
			if (ticket.trial != 0u)
			{
				if (ticket.step == kSteps)
					s->trial.Took(ticket.trial, time.seconds);
				for (size_t k = 0u; k < kSwept.size(); ++k)
					if (ticket.step == kSwept[k])
						s->sweeps[k].trial.Took(ticket.trial, time.seconds);
			}
			else if (time.seconds > 0.0)
				s->sent.arrived = true, s->sent.rests = kRests;
			else // its commands never ran: once more
			{
				s->sent.on = false;
				s->due = s->due || s->sent.sweep == 0u;
				++s->lost;
			}
		}
	}

	// False: they are refused
	bool Judge(Size& s) noexcept
	{
		if (s.lost >= kMostLost)
			return Refuse(Refusal::Clock), false;
		if (!s.sent.on || !s.sent.arrived || s.sent.rests-- != 0u)
			return true;
		s.sent.on = false;
		s.lost = 0u;
		const bool sweep = s.sent.sweep != 0u;
		Check& check = sweep ? s.sweeps[s.sent.sweep - 1u].check : s.check;
		const bool was = check.Passed();
		const Found f = Compare(s.read, s.read + Check::kPiece, s.sent.shape, s.sent.window);
		const auto answer = check.Read(f, s.sent.shape, s.sent.window);
		closest_ += f.close;
		if (answer != Check::Answer::Fine)
		{
			const std::string more = ",\"step\":" + std::to_string(s.sent.step) + ",\"size\":\"" + std::to_string(s.sent.shape.width) + "x" + std::to_string(s.sent.shape.height) +
				"\",\"wrong\":" + std::to_string(f.wrong) + ",\"one_apart\":" + std::to_string(f.close) + ",\"outside\":" + std::to_string(f.outside) + ",\"not_written\":" +
				std::to_string(f.missing) + ",\"of\":" + std::to_string(f.bytes) + ",\"x\":" + std::to_string(static_cast<int32_t>(f.x)) + ",\"y\":" +
				std::to_string(static_cast<int32_t>(f.y)) + ",\"channel\":" + std::to_string(f.channel) + ",\"ordinary\":" + std::to_string(f.ordinary) + ",\"aco\":" + std::to_string(f.aco) +
				",\"in_use\":" + (was ? "true" : "false");
			if (sweep)
				return answer == Check::Answer::Wrong ? NoSweeps("different", more) : Say("\"state\":\"different_once\",\"row_by_row\":true" + more), true;
			if (answer == Check::Answer::Wrong && !was && Alone())
				return Say("\"state\":\"different_with_root_signature\"" + more), false;
			if (answer == Check::Answer::Wrong)
				return Refuse(Refusal::Different, more), false;
			s.due = true;
			Say("\"state\":\"different_once\"" + more);
		}
		else if (!was && check.Passed())
			Say(std::string("\"state\":\"same\"") + (sweep ? ",\"row_by_row\":true" : "") + ",\"steps\":" + std::to_string(check.Of()) + ",\"last_step_size\":\"" + std::to_string(s.sent.shape.width) + "x" + std::to_string(s.sent.shape.height) +
				"\",\"one_apart\":" + std::to_string(closest_));
		return true;
	}

	void Tell(Size& s, Mode mode) noexcept
	{
		using State = xefg_dp4a_perf::KernelTrial::State;
		const State is = s.trial.Is();
		Status now{ Stage::Comparing, Refusal::None, static_cast<uint8_t>(s.check.Done()), static_cast<uint8_t>(s.check.Of()) };
		if (s.check.Passed())
			now = mode == Mode::Keep  ? Status{ Stage::On } :
				is == State::Running  ? Status{ Stage::Measuring } :
				is == State::NoTimes  ? Status{ Stage::NoTimes } :
										Status{ is == State::Fast ? Stage::On : Stage::Slower, Refusal::None, 0u, 0u, static_cast<float>(s.trial.Gain()) };
		if (now.stage == Stage::On && sweeps_)
			for (const auto& w : s.sweeps)
				now.done += w.over && w.trial.Is() == State::Fast;
		if (now.stage != s.status.stage && now.stage > Stage::Comparing)
		{
			char numbers[96];
			std::snprintf(numbers, sizeof(numbers), ",\"less_time_percent\":%.1f,\"give_or_take\":%.1f,\"compared\":%u", 100.0 * s.trial.Gain(), 100.0 * s.trial.Spread(), s.trial.Compared());
			Say(std::string("\"state\":\"") + (now.stage == Stage::Measuring ? "measuring" : now.stage == Stage::On ? "on" : now.stage == Stage::Slower ? "ordinary_faster" : "no_times") + "\"" +
				(now.stage == Stage::Measuring || mode == Mode::Keep ? "" : numbers));
			if (now.stage != Stage::Measuring && now.stage != Stage::On)
				Settle();
		}
		s.status = now;
		Show();
	}

	// Of the sizes that ran lately, the one that is the least far
	void Show() noexcept
	{
		const Status* least = nullptr;
		for (const Size* const s : live_)
			if (s->seen + 64u > pictures_ && s->status.stage != Stage::Off && (!least || s->status.stage < least->stage))
				least = &s->status;
		if (least)
			Publish(*least);
	}

	struct Ticket
	{
		uint64_t size = 0u;
		uint32_t serial = 0u, trial = 0u; // 0: a piece
		uint32_t step = kSteps;           // of a trial of one step's
	};

	Hooks hooks_{};
	std::filesystem::path file_;
	void (*log_)(const char*, const std::string&) noexcept = nullptr;
	std::atomic<Mode> wanted_{ Mode::Off };
	std::atomic<Status> status_{};
	std::vector<uint8_t> bytes_;
	Pack pack_;
	ComPtr<ID3D12RootSignature> root_;
	std::array<ComPtr<ID3D12PipelineState>, kKernels> pipelines_;
	std::array<bool, kKernels> ran_{}; // the graphics card has been through with each at least once
	struct
	{
		uint32_t who = 0u, serial = 0u; // FirstRun's number, 0: none is on its way. Its ticket, 0: not recorded yet
		Kernel kernel = Kernel::Count;
	} first_;
	std::vector<ComPtr<ID3D12PipelineState>> given_; // up: kept until the device goes
	Way way_;
	uint32_t rooted_ = 0u; // pipelines that the driver has with their root signature
	ComPtr<ID3D12Resource> poison_;
	std::unique_ptr<xefg_dp4a_perf::KernelTimes> times_;
	std::array<Ticket, 128> tickets_{};
	std::vector<Size*> live_;
	uint64_t ids_ = 0u, pictures_ = 0u, closest_ = 0u;
	uint32_t serial_ = 0u, used_ = 0u;
	Refusal refusal_ = Refusal::None;
	uint32_t making_ = 0u;
	bool opened_ = false, begun_ = false, settled_ = false, sweeps_ = true;
	std::atomic<bool> again_{ false };
};

} // namespace xefg_aco
