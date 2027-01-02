// SPDX-License-Identifier: GPL-3.0-or-later
//
// That no two of ACO's kernels run for the first time in one command list, or before the graphics card is through with the one before (AcoFirstRun.h). The U-Net's
// chain as it asks AcoUNetRuntime.h, with a device made up here that carries its lists out some pictures later: one size, a whole U-Net beside two at a part of
// the size in one list, lists that are thrown away, and pipelines that are made again. And that it takes AcoFirstRun.h for it.
//
// C++20, no Windows: with the stubs of tests/vulkan_runtime. usage: aco_first_run_test <aco_unet.bin>
#include "../../src/MfgPort/Aco/AcoUNetRuntime.h"

#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <random>
#include <set>

namespace aco = xefg_aco;

namespace
{
[[noreturn]] void Fail(const std::string& what)
{
	std::printf("FAIL %s\n", what.c_str());
	std::exit(1);
}
void Expect(bool good, const std::string& what)
{
	if (!good)
		Fail(what);
}

// ---- A device ------------------------------------------------------------------------------------------------------------------------------------

template<typename Base>
struct Counted : Base
{
	unsigned long count = 1;
	unsigned long AddRef() override { return ++count; }
	unsigned long Release() override
	{
		const unsigned long left = --count;
		if (left == 0)
			delete this;
		return left;
	}
	HRESULT QueryInterface(REFIID, void**) override { return E_FAIL; }
	virtual ~Counted() = default;
};
struct Memory : Counted<ID3D12Resource>
{
	std::vector<uint64_t> words;
	HRESULT Map(UINT, const D3D12_RANGE*, void** at) override { return *at = words.data(), S_OK; }
};
struct Pipeline : Counted<ID3D12PipelineState>
{
	aco::Kernel kernel{};
};
struct Queue : Counted<ID3D12CommandQueue>
{
	void ExecuteCommandLists(UINT, ID3D12CommandList* const*) override {}
	HRESULT Signal(ID3D12Fence*, UINT64) override { return S_OK; }
	HRESULT Wait(ID3D12Fence*, UINT64) override { return S_OK; }
	HRESULT GetTimestampFrequency(UINT64* f) override { return *f = 1000000u, S_OK; }
};
struct Queries : Counted<ID3D12QueryHeap>
{
	std::vector<uint64_t> numbers;
};
uint64_t clock_ = 1000u;

struct List : Counted<ID3D12GraphicsCommandList>
{
	std::vector<std::function<void()>> commands;
	std::set<Pipeline*> runs;
	HRESULT Close() override { return S_OK; }
	HRESULT Reset(ID3D12CommandAllocator*, void*) override { return S_OK; }
	void ResourceBarrier(UINT, const D3D12_RESOURCE_BARRIER*) override {}
	void CopyResource(ID3D12Resource*, ID3D12Resource*) override {}
	void EndQuery(ID3D12QueryHeap* q, D3D12_QUERY_TYPE, UINT i) override
	{
		commands.push_back([q, i] { static_cast<Queries*>(q)->numbers[i] = clock_ += 7u; });
	}
	void ResolveQueryData(ID3D12QueryHeap* q, D3D12_QUERY_TYPE, UINT from, UINT count, ID3D12Resource* to, UINT64 at) override
	{
		commands.push_back([=] { std::copy_n(static_cast<Queries*>(q)->numbers.begin() + from, count, static_cast<Memory*>(to)->words.begin() + static_cast<ptrdiff_t>(at / 8u)); });
	}
};
struct Device : Counted<ID3D12Device>
{
	HRESULT CreateCommandQueue(const D3D12_COMMAND_QUEUE_DESC*, REFIID, void** made) override { return *made = static_cast<ID3D12CommandQueue*>(new Queue), S_OK; }
	HRESULT CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE, REFIID, void**) override { return E_FAIL; }
	HRESULT CreateCommandList(UINT, D3D12_COMMAND_LIST_TYPE, ID3D12CommandAllocator*, void*, REFIID, void**) override { return E_FAIL; }
	HRESULT CreateQueryHeap(const D3D12_QUERY_HEAP_DESC* d, REFIID, void** made) override
	{
		auto* const q = new Queries;
		q->numbers.resize(d->Count);
		return *made = static_cast<ID3D12QueryHeap*>(q), S_OK;
	}
	HRESULT CreateCommittedResource(const D3D12_HEAP_PROPERTIES*, D3D12_HEAP_FLAGS, const D3D12_RESOURCE_DESC* d, D3D12_RESOURCE_STATES, const D3D12_CLEAR_VALUE*, REFIID, void** made) override
	{
		auto* const m = new Memory;
		m->words.resize(static_cast<size_t>(d->Width / 8u + 1u));
		return *made = static_cast<ID3D12Resource*>(m), S_OK;
	}
};

aco::Pack pack;
std::vector<uint8_t> file;
uint32_t made = 0u, said = 0u;

HRESULT Make(ID3D12Device*, const aco::Chip& chip, std::span<const uint8_t> elf, uint32_t, ID3D12PipelineState** to) noexcept
{
	for (uint32_t k = 0u; k < aco::kKernels; ++k)
		if (pack.Find(static_cast<aco::Kernel>(k), chip.machine).elf.data() != nullptr && pack.Find(static_cast<aco::Kernel>(k), chip.machine).elf.size() == elf.size() &&
			std::memcmp(pack.Find(static_cast<aco::Kernel>(k), chip.machine).elf.data(), elf.data(), elf.size()) == 0)
		{
			auto* const p = new Pipeline;
			p->kernel = static_cast<aco::Kernel>(k);
			*to = p;
			++made;
			return S_OK;
		}
	Fail("an ELF that isn't in the file");
}

} // namespace

// No driver is asked here
HMODULE WINAPI GetModuleHandleW(LPCWSTR) { return nullptr; }
FARPROC WINAPI GetProcAddress(HMODULE, LPCSTR) { return nullptr; }
// Windows' own sums aren't what this is about: the file's is the one in its head
NTSTATUS BCryptOpenAlgorithmProvider(BCRYPT_ALG_HANDLE*, LPCWSTR, LPCWSTR, ULONG) { return 0; }
NTSTATUS BCryptCloseAlgorithmProvider(BCRYPT_ALG_HANDLE, ULONG) { return 0; }
NTSTATUS BCryptCreateHash(BCRYPT_ALG_HANDLE, BCRYPT_HASH_HANDLE*, PUCHAR, ULONG, PUCHAR, ULONG, ULONG) { return 0; }
NTSTATUS BCryptHashData(BCRYPT_HASH_HANDLE, PUCHAR, ULONG, ULONG) { return 0; }
NTSTATUS BCryptDestroyHash(BCRYPT_HASH_HANDLE) { return 0; }
NTSTATUS BCryptFinishHash(BCRYPT_HASH_HANDLE, PUCHAR output, ULONG size, ULONG)
{
	aco::PackHead head;
	std::memcpy(&head, file.data(), sizeof(head));
	std::memcpy(output, head.sha256, size);
	return 0;
}

namespace
{
// ---- The game ------------------------------------------------------------------------------------------------------------------------------------

struct UNet
{
	aco::Size* size;
	uint32_t width, first, last;
};

struct Game
{
	Device device;
	aco::Route route;
	std::deque<List*> sent;
	std::set<Pipeline*> through;      // what the graphics card has been through with
	std::vector<aco::ComPtr<ID3D12PipelineState>> kept; // so that no pipeline gets another one's address
	size_t behind = 3u;               // so many lists later they are carried out
	uint32_t throwAway = 0u;          // every so many-th list never is
	bool withoutIt = false;           // as if nobody asked AcoFirstRun.h
	uint32_t number = 1u;
	size_t mostInList = 0u, mostOnTheirWay = 0u;
	uint32_t lists = 0u, both = 0u;   // lists in which two sizes were compared
	std::mt19937 random{ 7u };

	void Install(const std::filesystem::path& path)
	{
		aco::Hooks hooks;
		hooks.chip = aco::ChipOf(0x1002u, 0x7550u);
		hooks.make = &Make;
		hooks.bare = true;
		route.Install(hooks, path, [](const char*, const std::string& fields) noexcept { said += fields.find("\"first_run\"") != std::string::npos; });
		route.Want(aco::Mode::Keep);
	}
	~Game() { Finish(); }
	void Finish()
	{
		while (!sent.empty())
			Carry(sent.front()), sent.pop_front();
	}
	// Whoever has AcoFirstRun.h's turn loses it. Its numbers go up by one
	void Free()
	{
		for (uint32_t mine = 0u; mine == 0u; ++number)
			if (aco::TheFirstRun().Done(number); (mine = aco::TheFirstRun().Begin()) != 0u)
				aco::TheFirstRun().Done(number = mine);
	}
	void Carry(List* l)
	{
		for (const auto& c : l->commands)
			c();
		through.insert(l->runs.begin(), l->runs.end());
		l->Release();
	}
	void Picture(const std::vector<UNet>& nets)
	{
		List* const list = new List;
		uint32_t compared = 0u;
		for (const UNet& n : nets)
		{
			Expect(route.Willing(), "refused: " + std::string(aco::NameOf(route.Is().refusal)));
			if (withoutIt)
				Free();
			const auto turn = route.Take(&device, *n.size, n.width, n.first, n.last, 0u, false, 0u, 0u, true);
			const auto run = [&](uint32_t step) {
				const aco::Kernel kernel = (turn.swept >> step & 1u) != 0u ? aco::SweepOf(step) : aco::KernelOf(aco::Family::Rdna4, step, n.width);
				auto* const p = static_cast<Pipeline*>(route.Pipeline(kernel));
				Expect(p != nullptr && p->kernel == kernel, "a step without its kernel");
				list->runs.insert(p);
				kept.emplace_back(p);
				return p;
			};
			const uint32_t timed = turn.tag != 0u ? route.BeginTime(list, *n.size, turn.tag, turn.timed) : 0u;
			if (turn.fast)
				for (uint32_t step = n.first; step <= n.last; ++step)
					if (!(turn.proving && step == turn.compare)) // the ordinary kernel makes that one
						Expect(through.contains(run(step)), "the whole U-Net goes by them before each of them has run");
			if (turn.tag != 0u)
				route.EndTime(list, timed);
			if (turn.compare < aco::kSteps)
			{
				++compared;
				Expect(turn.compare >= n.first && turn.compare <= n.last, "a step that this size doesn't have");
				run(turn.compare);
				const auto shape = aco::ShapeOfPicture(64u, 40u);
				const auto w = route.Send(*n.size, turn.compare, shape);
				const uint32_t place = route.BeginTime(list, *n.size, 0u);
				list->commands.push_back([this, back = n.size->back, bytes = size_t(w.bytes)] {
					auto* const at = reinterpret_cast<uint8_t*>(static_cast<Memory*>(back.Get())->words.data());
					for (size_t i = 0u; i < bytes; ++i)
						at[i] = at[aco::Check::kPiece + i] = static_cast<uint8_t>(random() % 127u);
				});
				route.EndTime(list, place);
			}
		}
		both += compared > 1u;
		size_t fresh = 0u;
		for (Pipeline* const p : list->runs)
			fresh += !through.contains(p);
		std::set<Pipeline*> waiting = list->runs;
		for (const List* const l : sent)
			waiting.insert(l->runs.begin(), l->runs.end());
		std::erase_if(waiting, [&](Pipeline* p) { return through.contains(p); });
		mostInList = (std::max)(mostInList, fresh), mostOnTheirWay = (std::max)(mostOnTheirWay, waiting.size());
		if (throwAway != 0u && ++lists % throwAway == 0u)
			list->Release();
		else
			sent.push_back(list);
		while (sent.size() > behind)
			Carry(sent.front()), sent.pop_front();
	}
	uint32_t Until(const std::vector<UNet>& nets, const std::string& what, uint32_t most = 4000u)
	{
		for (uint32_t i = 1u; i <= most; ++i)
		{
			Picture(nets);
			if (std::all_of(nets.begin(), nets.end(), [](const UNet& n) {
					return n.size->status.stage == aco::Stage::On && std::all_of(n.size->sweeps.begin(), n.size->sweeps.end(), [](const auto& w) { return w.over; });
				}))
				return i;
		}
		Fail(what + ": not in use after " + std::to_string(most) + " pictures");
	}
	// The sizes' memory goes, as when the output's size changes
	void Drop(const std::vector<UNet>& nets)
	{
		for (const UNet& n : nets)
			route.Drop(*n.size);
	}
};

void Alone()
{
	aco::FirstRun one;
	const uint32_t a = one.Begin();
	Expect(a != 0u && one.Begin() == 0u, "two at once");
	one.Done(a + 1u), one.Done(0u);
	Expect(one.Begin() == 0u, "another one's end");
	one.Done(a);
	const uint32_t b = one.Begin();
	Expect(b != 0u && b != a, "the next one");
	one.Done(a); // late
	uint32_t asks = 0u, c = 0u;
	while ((c = one.Begin()) == 0u)
		Expect(++asks < 10000u, "it waits for ever");
	Expect(asks == aco::FirstRun::kMostAsks - 1u, "how long it waits for one that never comes");
	one.Done(b);
	Expect(one.Begin() == 0u, "one that came after all ends the next one's");
	one.Done(c);
	Expect(one.Begin() != 0u, "free again");
	std::printf("PASS one at a time\n");
}

void Runs(const std::filesystem::path& path)
{
	std::array<aco::Size, 4> s;
	Game game;
	// The kernels at 1440p are others than at 4K, for which the first size is, and at a part of the size the first and the last step aren't theirs
	const std::vector<UNet> whole{ { &s[0], 1920u, 0u, 11u } }, three{ { &s[1], 1920u, 0u, 11u }, { &s[2], 960u, 1u, 10u }, { &s[3], 960u, 1u, 10u } };
	const auto anew = [&](const std::vector<UNet>& nets) {
		game.Finish();
		game.Drop(nets);
		game.Install(path); // a new device, and with it new pipelines
		game.mostInList = game.mostOnTheirWay = 0u;
		game.both = made = said = 0u;
	};
	const auto fine = [&](const std::string& what, uint32_t after, uint32_t kernels) {
		Expect(game.mostInList == 1u, what + ": " + std::to_string(game.mostInList) + " kernels in one list that never ran");
		Expect(game.mostOnTheirWay == 1u, what + ": " + std::to_string(game.mostOnTheirWay) + " kernels on their way that never ran");
		Expect(made == kernels && said >= kernels, what + ": " + std::to_string(made) + " kernels, " + std::to_string(said) + " first runs");
		std::printf("PASS %s: in use after %u pictures\n", what.c_str(), after);
	};
	anew({});
	fine("one size", game.Until(whole, "one size"), 12u + 2u);

	anew(whole);
	uint32_t after = game.Until(three, "three in a list");
	Expect(game.both > 0u, "the sizes aren't compared beside each other any more"); // a kernel that has run doesn't wait
	fine("three in a list, of two sizes", after, 12u + 3u + 2u);

	// What the test sees without it. Whether two sizes get to a new kernel in the same picture goes by how long the first one has been there, as where the game
	// goes from 2x to 4x
	size_t most = 0u;
	for (const bool without : { true, false })
		for (uint32_t before = 0u; before < 40u; ++before)
		{
			anew(three);
			game.withoutIt = without;
			for (uint32_t i = 0u; i < before; ++i)
				game.Picture({ three[0] });
			game.Until(three, "a second size after " + std::to_string(before) + " pictures");
			if (without)
				most = (std::max)(most, game.mostInList);
			else
				Expect(game.mostInList == 1u && game.mostOnTheirWay == 1u, "a second size after " + std::to_string(before) + " pictures: two that never ran");
		}
	Expect(most > 1u, "without it there are no two in a list either, and this test shows nothing");
	std::printf("PASS a second size after 0 to 39 pictures. Without it there are up to %zu kernels in one list that never ran\n", most);

	// Another size while the first one is in use, as when the game's output gets larger, and as many pictures as the graphics card is behind at most
	anew(three);
	game.behind = 0u;
	game.Until(whole, "not behind");
	after = game.Until({ whole[0], three[1] }, "a second size later on");
	fine("a second size later on", after, 12u + 3u + 2u);

	// Lists that are never carried out: their kernels are still new, and the next one comes only once they are given up
	anew({ whole[0], three[1] });
	game.behind = 2u, game.throwAway = 5u;
	after = game.Until(three, "lists that are thrown away", 20000u);
	Expect(game.mostInList == 1u, "lists that are thrown away: two in one list");
	std::printf("PASS lists that are thrown away: in use after %u pictures\n", after);
	game.throwAway = 0u;

	// The composition's kernel is on its way (AcoCompose.h), and nobody says that it's through
	anew(three);
	Expect(aco::TheFirstRun().Begin() != 0u, "it's still taken");
	for (uint32_t i = 0u; i < 12u + aco::FirstRun::kMostAsks / 2u; ++i)
		game.Picture(whole);
	Expect(game.mostInList == 0u && made == 12u, "a kernel runs beside the composition's");
	fine("after another one's that never ends", game.Until(whole, "after another one's that never ends"), 12u + 2u);
}
} // namespace

int main(int argc, char** argv)
{
	Expect(argc == 2, "usage: aco_first_run_test <aco_unet.bin>");
	std::ifstream in(argv[1], std::ios::binary);
	file.assign(std::istreambuf_iterator<char>(in), {});
	Expect(pack.Open(file), "aco_unet.bin");
	Alone();
	Runs(argv[1]);
	std::printf("PASS all of it\n");
}
