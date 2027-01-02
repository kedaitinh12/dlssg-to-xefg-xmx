// SPDX-License-Identifier: GPL-3.0-or-later
//
// How a kernel gets to AMD's driver (src/MfgPort/Aco/AcoUNetD3d12.h) on Windows' software renderer, with a dll in the place of amdxc64.dll. It says what it was
// given, and refuses what it's told to. What AMD's own makes of a kernel this doesn't show. What is real: Direct3D takes the empty shader with both root signatures.
//
// This file is both: with FAKE_DRIVER the dll, which has to be amdxc64.dll in the test's folder.
// usage: aco_way_test <aco_unet.bin>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include "../../src/MfgPort/Aco/AcoUNetD3d12.h"

#include <cstdio>
#include <string>

// What the driver knows and was asked. The test reads and writes it by the dll's Told
struct Told
{
	bool takesElf = true;             // what CheckExtFeatureSupport says
	bool root = true, alone = true;   // which way it takes
	uint8_t knows[4]{};               // the machines. Another one is refused
	struct Call
	{
		bool root = false;
		uint8_t machine = 0u;
		uint32_t threads = 0u;
		size_t bytes = 0u;
		uint64_t sum = 0u;            // of the ELF without its machine
		ID3D12RootSignature* signature = nullptr;
	} calls[16];
	uint32_t count = 0u;
};
inline uint64_t SumOf(const uint8_t* p, size_t n)
{
	uint64_t h = 14695981039346656037ull;
	for (size_t i = 0u; i < n; ++i)
		h = (h ^ (i == xefg_aco::Pack::kMachineAt ? 0u : p[i])) * 1099511628211ull;
	return h;
}

#ifdef FAKE_DRIVER

namespace
{
Told told;

struct Device final : xefg_aco::IAmdExtDevice5
{
	explicit Device(ID3D12Device* d) : device(d) {}
	virtual ~Device() = default;
	xefg_aco::ComPtr<ID3D12Device> device;
	ULONG references = 1u;

	HRESULT STDMETHODCALLTYPE QueryInterface(REFIID, void** out) override { *out = nullptr; return E_NOINTERFACE; }
	ULONG STDMETHODCALLTYPE AddRef() override { return ++references; }
	ULONG STDMETHODCALLTYPE Release() override
	{
		const ULONG left = --references;
		if (left == 0u)
			delete this;
		return left;
	}
	HRESULT STDMETHODCALLTYPE CreateGraphicsPipelineState(const void*, const void*, REFIID, void**) override { return E_NOTIMPL; }
	void STDMETHODCALLTYPE PushMarker(ID3D12GraphicsCommandList*, const char*) override {}
	void STDMETHODCALLTYPE PopMarker(ID3D12GraphicsCommandList*) override {}
	void STDMETHODCALLTYPE SetMarker(ID3D12GraphicsCommandList*, const char*) override {}
	HRESULT STDMETHODCALLTYPE CheckExtFeatureSupport(uint32_t type, void* data, size_t bytes) const override
	{
		if (type != 0u || bytes != 4u)
			return E_INVALIDARG;
		*static_cast<uint32_t*>(data) = told.takesElf ? xefg_aco::kFlagPalElf : 0u;
		return S_OK;
	}
	HRESULT STDMETHODCALLTYPE CreateComputePipelineState(const void* info, const void* desc, REFIID riid, void** made) override
	{
		const auto* const d = static_cast<const D3D12_COMPUTE_PIPELINE_STATE_DESC*>(desc);
		if (!Note(static_cast<const xefg_aco::ElfInfo*>(info), d->pRootSignature) || !told.root)
			return E_INVALIDARG;
		return device->CreateComputePipelineState(d, riid, made);
	}
	HRESULT STDMETHODCALLTYPE CreatePipelineState(const void*, const void*, REFIID, void**) override { return E_NOTIMPL; }
	void STDMETHODCALLTYPE SetPrimitiveTopology(ID3D12GraphicsCommandList*, uint32_t) override {}
	HRESULT STDMETHODCALLTYPE CreateComputePipelineFromElf(const xefg_aco::ElfInfo* info, REFIID riid, void** made) override
	{
		if (!Note(info, nullptr) || !told.alone)
			return E_INVALIDARG;
		// Some pipeline
		xefg_aco::ComPtr<ID3D12RootSignature> root;
		if (const HRESULT hr = xefg_aco::MakeRoot(device.Get(), root); FAILED(hr))
			return hr;
		D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
		d.pRootSignature = root.Get();
		d.CS = { xefg_aco::kShell, sizeof(xefg_aco::kShell) };
		return device->CreateComputePipelineState(&d, riid, made);
	}

	static bool Note(const xefg_aco::ElfInfo* info, ID3D12RootSignature* signature)
	{
		if (info == nullptr || info->type != 2u || info->next != nullptr || info->elf == nullptr || info->threads[1] != 1u || info->threads[2] != 1u || told.count >= 16u)
			return false;
		const auto* const elf = static_cast<const uint8_t*>(info->elf);
		const uint8_t machine = elf[xefg_aco::Pack::kMachineAt];
		told.calls[told.count++] = { signature != nullptr, machine, info->threads[0], info->bytes, SumOf(elf, info->bytes), signature };
		for (const uint8_t known : told.knows)
			if (known != 0u && known == machine)
				return true;
		return false;
	}
};

struct Factory final : xefg_aco::IAmdExtFactory
{
	HRESULT STDMETHODCALLTYPE QueryInterface(REFIID, void** out) override { *out = nullptr; return E_NOINTERFACE; }
	ULONG STDMETHODCALLTYPE AddRef() override { return 2u; }
	ULONG STDMETHODCALLTYPE Release() override { return 1u; }
	HRESULT STDMETHODCALLTYPE CreateInterface(IUnknown* outer, REFIID riid, void** made) override
	{
		*made = nullptr;
		if (!IsEqualGUID(riid, xefg_aco::kIidAmdExtDevice5))
			return E_NOINTERFACE;
		*made = new Device(static_cast<ID3D12Device*>(outer));
		return S_OK;
	}
} factory;
} // namespace

extern "C" __declspec(dllexport) HRESULT WINAPI AmdExtD3DCreateInterface(IUnknown*, REFIID riid, void** made)
{
	*made = IsEqualGUID(riid, xefg_aco::kIidAmdExtFactory) ? &factory : nullptr;
	return *made ? S_OK : E_NOINTERFACE;
}
extern "C" __declspec(dllexport) Told* WhatItWasTold() { return &told; }

#else

#include "../../tools/D3D12Dynamic.h"

#include <d3d12sdklayers.h>
#include <dxgi1_6.h>

#include <fstream>
#include <iterator>

using namespace xefg_aco;

namespace
{
void Expect(bool ok, const std::string& what)
{
	if (ok)
		return;
	std::printf("FAIL %s\n", what.c_str());
	std::fflush(stdout);
	std::_Exit(1);
}
} // namespace

int wmain(int argc, wchar_t** argv)
{
	Expect(argc == 2, "usage: aco_way_test <aco_unet.bin>");
	std::ifstream in(argv[1], std::ios::binary);
	const std::vector<uint8_t> file((std::istreambuf_iterator<char>(in)), {});
	Pack pack;
	Expect(pack.Open(file), "aco_unet.bin");

	ComPtr<ID3D12Debug> debug;
	ComPtr<IDXGIFactory4> dxgi;
	ComPtr<IDXGIAdapter> warp;
	ComPtr<ID3D12Device> device;
	ComPtr<ID3D12InfoQueue> messages;
	const auto getDebug = reinterpret_cast<PFN_D3D12_GET_DEBUG_INTERFACE>(reinterpret_cast<void*>(d3d12dyn::Module() ? GetProcAddress(d3d12dyn::Module(), "D3D12GetDebugInterface") : nullptr));
	Expect(getDebug && SUCCEEDED(getDebug(IID_PPV_ARGS(debug.GetAddressOf()))), "the debug layer isn't there");
	debug->EnableDebugLayer();
	Expect(SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(dxgi.GetAddressOf()))) && SUCCEEDED(dxgi->EnumWarpAdapter(IID_PPV_ARGS(warp.GetAddressOf()))) &&
		SUCCEEDED(d3d12dyn::CreateDevice(warp.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(device.GetAddressOf()))), "the device");
	Expect(SUCCEEDED(device.As(&messages)), "the debug layer's messages");

	// Both root signatures with the empty shader, as Direct3D sees them
	ComPtr<ID3D12RootSignature> root, composeRoot;
	Expect(SUCCEEDED(MakeRoot(device.Get(), root)) && SUCCEEDED(MakeRoot(device.Get(), composeRoot, kComposeTables, kComposeWritten)), "the root signatures");
	for (ID3D12RootSignature* const r : { root.Get(), composeRoot.Get() })
	{
		D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
		d.pRootSignature = r;
		d.CS = { kShell, sizeof(kShell) };
		ComPtr<ID3D12PipelineState> made;
		Expect(SUCCEEDED(device->CreateComputePipelineState(&d, IID_PPV_ARGS(made.GetAddressOf()))) && made, "Direct3D doesn't take the empty shader");
	}
	std::printf("PASS Direct3D takes the empty shader with both root signatures\n");

	const auto make = [&](const Chip& chip, Way way, HRESULT& hr, Way* after = nullptr, uint32_t threads = 0u) {
		const auto object = pack.Find(Kernel::Conv4, chip.machine);
		Expect(!object.elf.empty(), "a kernel");
		ComPtr<ID3D12PipelineState> made;
		hr = way(device.Get(), chip, root.Get(), object.elf, threads ? threads : object.threads, made.GetAddressOf());
		if (after)
			*after = way;
		return made;
	};
	const Way both{ &MakeFromElf, &MakeWithRoot }, alone{ &MakeFromElf, nullptr };
	HRESULT hr = S_OK;
	Way after;
	Expect(!make(ChipOf(0x1002u, 0x7550u), both, hr, &after) && hr == E_NOINTERFACE && after.refused == E_NOINTERFACE, "a card that has no driver of AMD's");

	const HMODULE dll = LoadLibraryW(L"amdxc64.dll");
	const auto what = dll ? reinterpret_cast<Told* (*)()>(reinterpret_cast<void*>(GetProcAddress(dll, "WhatItWasTold"))) : nullptr;
	Expect(what != nullptr, "the dll in the driver's place isn't there");
	Told& told = *what();
	const auto anew = [&](std::initializer_list<uint8_t> knows, bool withRoot = true, bool withoutRoot = true) {
		told = {};
		told.root = withRoot, told.alone = withoutRoot;
		std::copy(knows.begin(), knows.end(), told.knows);
	};
	const auto calls = [&] { // as "r43 a4a": with a root signature as 0x43, then alone as 0x4a
		std::string s;
		for (uint32_t i = 0u; i < told.count; ++i)
		{
			char one[8];
			std::snprintf(one, sizeof(one), "%s%c%02x", i ? " " : "", told.calls[i].root ? 'r' : 'a', told.calls[i].machine);
			s += one;
		}
		return s;
	};

	// Each chip: with the root signature, and the driver gets the chip's own kernel
	for (const uint32_t pci : { 0x744cu, 0x747eu, 0x7480u, 0x15bfu, 0x150eu, 0x1586u, 0x1114u, 0x1902u, 0x7590u, 0x7550u })
	{
		const Chip chip = ChipOf(0x1002u, pci);
		const auto object = pack.Find(Kernel::Conv4, chip.machine);
		anew({ chip.machine });
		const auto made = make(chip, both, hr, &after);
		const auto& c = told.calls[0];
		Expect(made && SUCCEEDED(hr) && told.count == 1u && c.root && c.signature == root.Get() && c.machine == chip.machine && c.threads == object.threads && c.bytes == object.elf.size() &&
			c.sum == SumOf(object.elf.data(), object.elf.size()) && after.withRoot != nullptr && gTakenAs.load() == chip.machine, std::string(chip.name) + ": " + calls());
	}
	std::printf("PASS ten chips: the driver gets the chip's own kernel with its root signature\n");

	struct Case
	{
		uint32_t pci;
		uint8_t knows;
		bool root, alone;
		const char* asked;
		bool made, withRoot; // what comes of it
		const char* name;
	};
	for (const Case& c : {
			 Case{ 0x1114u, 0x43u, true, true, "r55 r43", true, true, "Krackan, and the driver only knows Strix" },
			 Case{ 0x1902u, 0x43u, true, true, "r58 r55 r43", true, true, "Krackan 2, and the driver only knows Strix" },
			 Case{ 0x1586u, 0x43u, false, true, "r4a r43 a4a a43", true, false, "Strix Halo as Strix, without the root signature" },
			 Case{ 0x150eu, 0x43u, false, true, "r43 a43", true, false, "a driver that doesn't take a root signature" },
			 Case{ 0x150eu, 0x41u, true, true, "r43 a43", false, false, "a driver that doesn't know RDNA 3.5" },
			 Case{ 0x7590u, 0x4eu, true, true, "r48 r4e", true, true, "Navi 44 as Navi 48" },
			 Case{ 0x744cu, 0x41u, false, false, "r41 a41", false, false, "a driver that takes no kernel" } })
	{
		anew({ c.knows }, c.root, c.alone);
		const auto made = make(ChipOf(0x1002u, c.pci), both, hr, &after);
		Expect(calls() == c.asked && (made != nullptr) == c.made && SUCCEEDED(hr) == c.made && (after.withRoot != nullptr) == c.withRoot && FAILED(after.refused) == !c.withRoot,
			std::string(c.name) + ": " + calls());
		std::printf("PASS %s: %s\n", c.name, c.asked);
	}

	anew({ 0x4eu });
	Expect(make(ChipOf(0x1002u, 0x7550u), alone, hr) && calls() == "a4e", "only without the root signature: " + calls());
	anew({ 0x4eu });
	Expect(make(ChipOf(0x1002u, 0x7550u), both, hr, nullptr, 64u) && calls() == "a4e", "a kernel whose threads aren't the empty shader's: " + calls());
	anew({ 0x4eu });
	told.takesElf = false;
	Expect(!make(ChipOf(0x1002u, 0x7550u), both, hr) && hr == DXGI_ERROR_UNSUPPORTED && told.count == 0u, "a driver that takes no ELF files");

	for (UINT64 i = 0u, n = messages->GetNumStoredMessages(); i < n; ++i)
	{
		SIZE_T bytes = 0u;
		messages->GetMessage(i, nullptr, &bytes);
		std::vector<uint8_t> memory(bytes);
		auto* const m = reinterpret_cast<D3D12_MESSAGE*>(memory.data());
		if (SUCCEEDED(messages->GetMessage(i, m, &bytes)) && m->Severity <= D3D12_MESSAGE_SEVERITY_ERROR)
			Expect(false, std::string("Direct3D's debug layer: ") + m->pDescription);
	}
	std::printf("PASS all of it\n");
	std::fflush(stdout);
	std::_Exit(0);
}

#endif
