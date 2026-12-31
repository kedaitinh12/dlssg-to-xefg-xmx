// SPDX-License-Identifier: GPL-3.0-or-later

#include "WarpTimes.h"

#include "AdapterArch.h"
#include "Cuda/cuda_route.h"
#include "KernelTimes.h"
#include "WarpTrialPolicy.h"

#include <d3dcompiler.h>
#include <wrl/client.h>

#include <atomic>
#include <cstdio>
#include <memory>
#include <mutex>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace xefg_warp_times
{
namespace
{
using Trial = WarpTrial;
using State = Trial::State;
using Program = Trial::Program;
using Times = xefg_dp4a_perf::KernelTimes;

// {5B0C0C0E-9B1D-4C0B-9C57-3E1F0C3D7A41}: XeFG's pipeline on the rewritten one, which goes with it
constexpr GUID kXeFGs = { 0x5b0c0c0e, 0x9b1d, 0x4c0b, { 0x9c, 0x57, 0x3e, 0x1f, 0x0c, 0x3d, 0x7a, 0x41 } };
// {5B0C0C0E-9B1D-4C0B-9C57-3E1F0C3D7A42}: which of XeFG's programs that is
constexpr GUID kProgram = { 0x5b0c0c0e, 0x9b1d, 0x4c0b, { 0x9c, 0x57, 0x3e, 0x1f, 0x0c, 0x3d, 0x7a, 0x42 } };

// {5B0C0C0E-9B1D-4C0B-9C57-3E1F0C3D7A43} to 45: the pipeline with constant weights on the rewritten one, its root signature, and how many warps the
// generator of that pipeline has made so far (uint32_t, up to WarpTrial::kWritten)
constexpr GUID kConstant = { 0x5b0c0c0e, 0x9b1d, 0x4c0b, { 0x9c, 0x57, 0x3e, 0x1f, 0x0c, 0x3d, 0x7a, 0x43 } };
constexpr GUID kConstantRoot = { 0x5b0c0c0e, 0x9b1d, 0x4c0b, { 0x9c, 0x57, 0x3e, 0x1f, 0x0c, 0x3d, 0x7a, 0x44 } };
constexpr GUID kWarps = { 0x5b0c0c0e, 0x9b1d, 0x4c0b, { 0x9c, 0x57, 0x3e, 0x1f, 0x0c, 0x3d, 0x7a, 0x45 } };

struct Known
{
	std::mutex mutex;
	Trial trial;
	std::unique_ptr<Times> times;
	bool said = false, saidConstant = false;
};
Known& gState = *new Known; // the game may still draw while the process ends
std::atomic<bool> gWants{ false };
std::atomic<const char*> gConstantOff{ "no_rewritten_warp" }; // why there is none with constant weights. nullptr: there is

// What the times of each count in the workflow's tests (Test in WarpTimes.h)
double Counts(Program program) noexcept
{
	constexpr double kCounts[6][2] = { { 1.0, 1.0 }, { 0.5, 0.5 }, { 2.0, 2.0 }, { 0.5, 0.25 }, { 0.5, 1.0 }, { 2.0, 0.5 } };
	return program == Program::XeFGs ? 1.0 : kCounts[Test()][program == Program::Constant ? 1 : 0];
}

// The one of the graphics card's interfaces that hangs on a pipeline
template<class T>
ComPtr<T> On(ID3D12PipelineState* pipeline, REFGUID what) noexcept
{
	ComPtr<T> found;
	UINT bytes = sizeof(T*);
	if (FAILED(pipeline->GetPrivateData(what, &bytes, reinterpret_cast<void*>(found.GetAddressOf()))))
		return nullptr;
	return found;
}

void Say(uint32_t program, const char* route)
{
	const Trial& trial = gState.trial;
	const bool constant = trial.AboutConstants();
	const State is = constant ? trial.Constants() : trial.First();
	bool& said = constant ? gState.saidConstant : gState.said;
	if (said || is == State::Running)
		return;
	said = true;
	const char* const usual = trial.First() == State::Ordinary ? "xefg" : "rewritten";
	const char* const runs = constant && is == State::Fast ? "constant_weights" : usual;
	char text[256]{}, against[40]{};
	if (constant)
		std::snprintf(against, sizeof(against), ",\"against\":\"%s\"", usual);
	if (is == State::NoTimes)
		std::snprintf(text, sizeof(text), "\"program\":%u,\"runs\":\"%s\"%s,\"reason\":\"no_times\",\"route\":\"%s\"", program, runs, against, route);
	else
		std::snprintf(text, sizeof(text), "\"program\":%u,\"runs\":\"%s\"%s,\"less_time_percent\":%.1f,\"give_or_take\":%.1f,\"compared\":%u,\"route\":\"%s\"",
			program, runs, against, 100.0 * trial.Trial().Gain(), 100.0 * trial.Trial().Spread(), trial.Trial().Compared(), route);
	xefg_cuda::Report(constant ? "delta_warp_constant_timed" : "delta_warp_timed", text);
}

void SayConstant(uint32_t program, const char* reason)
{
	gConstantOff.store(reason, std::memory_order_release);
	char text[128]{};
	std::snprintf(text, sizeof(text), "\"program\":%u,\"state\":\"%s\",\"reason\":\"%s\"", program, reason ? "off" : "made", reason ? reason : "ok");
	xefg_cuda::Report("delta_warp_constant", text);
}

// The rewritten program's own root signature, and in it the weights, their factors and what is added to them (b2 to b4) as data that doesn't change from
// when their table is set. nullptr and why: it isn't as expected
const char* ConstantRootSignature(ID3D12Device* device, const D3D12_COMPUTE_PIPELINE_STATE_DESC& desc, CreateRootSignatureFn create,
	ComPtr<ID3D12RootSignature>& out)
{
	D3D12_FEATURE_DATA_ROOT_SIGNATURE has{ D3D_ROOT_SIGNATURE_VERSION_1_1 };
	if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_ROOT_SIGNATURE, &has, sizeof(has))) || has.HighestVersion < D3D_ROOT_SIGNATURE_VERSION_1_1)
		return "root_signature_1_0";
	ComPtr<ID3D12VersionedRootSignatureDeserializer> reader;
	const D3D12_VERSIONED_ROOT_SIGNATURE_DESC* is = nullptr;
	if (FAILED(D3D12CreateVersionedRootSignatureDeserializer(desc.CS.pShaderBytecode, desc.CS.BytecodeLength, IID_PPV_ARGS(&reader))) ||
		FAILED(reader->GetRootSignatureDescAtVersion(D3D_ROOT_SIGNATURE_VERSION_1_1, &is)) || !is || is->Desc_1_1.NumParameters != Root::kConstants + 1u)
		return "root_signature_unread";

	const D3D12_ROOT_SIGNATURE_DESC1& of = is->Desc_1_1;
	std::vector<D3D12_ROOT_PARAMETER1> parameters(of.pParameters, of.pParameters + of.NumParameters);
	std::vector<std::vector<D3D12_DESCRIPTOR_RANGE1>> ranges(of.NumParameters);
	uint32_t constant = 0u;
	for (UINT i = 0u; i < of.NumParameters; ++i)
	{
		if ((parameters[i].ParameterType == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE) != (i < Root::kTables))
			return "root_signature_differs";
		if (i >= Root::kTables)
			continue;
		auto& table = parameters[i].DescriptorTable;
		ranges[i].assign(table.pDescriptorRanges, table.pDescriptorRanges + table.NumDescriptorRanges);
		for (auto& range : ranges[i])
			if (range.RangeType == D3D12_DESCRIPTOR_RANGE_TYPE_CBV && range.BaseShaderRegister >= 2u && range.BaseShaderRegister <= 4u)
			{
				if (range.NumDescriptors != 1u || range.Flags != D3D12_DESCRIPTOR_RANGE_FLAG_NONE)
					return "root_signature_differs";
				range.Flags = D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC;
				++constant;
			}
		table.pDescriptorRanges = ranges[i].data();
	}
	if (constant != 3u || parameters[Root::kConstants].ParameterType != D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS)
		return "root_signature_differs";
	D3D12_VERSIONED_ROOT_SIGNATURE_DESC to{};
	to.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
	to.Desc_1_1 = of;
	to.Desc_1_1.pParameters = parameters.data();
	ComPtr<ID3DBlob> blob, error;
	if (FAILED(D3D12SerializeVersionedRootSignature(&to, &blob, &error)) || !blob ||
		FAILED(create(device, desc.NodeMask, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&out))) || !out)
		return "root_signature_failed";
	return nullptr;
}

// The program with constant weights in place of the one that is bound, and back again
void DispatchConstant(ID3D12GraphicsCommandList* list, const Commands& commands, ID3D12PipelineState* constant, ID3D12RootSignature* signature,
	ID3D12PipelineState* bound, const Root& root, UINT x, UINT y, UINT z) noexcept
{
	const auto set = [&](ID3D12RootSignature* to, ID3D12PipelineState* pipeline) {
		commands.signature(list, to);
		for (UINT i = 0u; i < Root::kTables; ++i)
			commands.table(list, i, root.tables[i]);
		for (uint32_t at = 0u; at < Root::kMost;)
		{
			uint32_t end = at;
			while (end < Root::kMost && (root.wordsSet >> end & 1u) != 0u)
				++end;
			if (end != at)
				commands.constants(list, Root::kConstants, end - at, &root.words[at], at);
			at = end + 1u;
		}
		commands.bind(list, pipeline);
	};
	set(signature, constant);
	commands.dispatch(list, x, y, z);
	set(root.signature, bound);
}
} // namespace

int Test() noexcept
{
	static const int asked = [] {
		wchar_t text[4]{};
		return GetEnvironmentVariableW(L"XEFG_WARP_TIMES_TEST", text, 4u) == 1u && text[0] >= L'1' && text[0] <= L'5' ? text[0] - L'0' : 0;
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

void AddConstant(ID3D12Device* device, ID3D12PipelineState* rewritten, const D3D12_COMPUTE_PIPELINE_STATE_DESC& desc, uint32_t program,
	CreateRootSignatureFn createRootSignature, CreatePipelineFn createPipeline) noexcept
{
	if (!device || !rewritten || !createRootSignature || !createPipeline)
		return;
	try
	{
		if (!IsTest(device) && adapter_arch::ClassifyAdapterInfo(device->GetAdapterLuid()).vendorId != 0x10deu)
			return SayConstant(program, "not_nvidia");
		ComPtr<ID3D12RootSignature> signature;
		if (const char* why = ConstantRootSignature(device, desc, createRootSignature, signature))
			return SayConstant(program, why);
		D3D12_COMPUTE_PIPELINE_STATE_DESC to = desc;
		to.pRootSignature = signature.Get();
		to.CachedPSO = {};
		ComPtr<ID3D12PipelineState> constant;
		if (FAILED(createPipeline(device, &to, IID_PPV_ARGS(&constant))) || !constant)
			return SayConstant(program, "pipeline_failed");
		if (FAILED(rewritten->SetPrivateDataInterface(kConstantRoot, signature.Get())) || FAILED(rewritten->SetPrivateDataInterface(kConstant, constant.Get())))
			return SayConstant(program, "private_data");
		SayConstant(program, nullptr);
	}
	catch (...)
	{
	}
}

bool Wants() noexcept
{
	return gWants.load(std::memory_order_acquire);
}

bool Dispatch(ID3D12GraphicsCommandList* list, const Commands& commands, ID3D12PipelineState* bound, const Root& root, UINT x, UINT y, UINT z, bool mayTime,
	const char* route) noexcept
{
	if (!bound || !list || !commands.bind || !commands.dispatch)
		return false;
	uint32_t program = 0u;
	UINT bytes = sizeof(program);
	if (FAILED(bound->GetPrivateData(kProgram, &bytes, &program)) || bytes != sizeof(program))
		return false;
	const auto xefgs = On<ID3D12PipelineState>(bound, kXeFGs);
	if (!xefgs)
		return false;
	const auto constant = On<ID3D12PipelineState>(bound, kConstant);
	const auto signature = constant ? On<ID3D12RootSignature>(bound, kConstantRoot) : nullptr;
	bool ready = false;
	if (signature && commands.signature && commands.table && commands.constants)
	{
		uint32_t warps = 0u;
		bytes = sizeof(warps);
		if (FAILED(bound->GetPrivateData(kWarps, &bytes, &warps)) || bytes != sizeof(warps))
			warps = 0u;
		const uint32_t written = Test() >= 4 ? Trial::kWritten / 4u : Trial::kWritten; // the other tests wait as long as a game does
		ready = warps >= written && root.Whole();
		if (warps >= written && !ready && !gConstantOff.load(std::memory_order_acquire))
			try { SayConstant(program, "root_unknown"); } catch (...) {}
		if (warps < Trial::kWritten)
		{
			++warps;
			bound->SetPrivateData(kWarps, sizeof(warps), &warps);
		}
	}
	try
	{
		std::scoped_lock lock(gState.mutex);
		if (const uint64_t of = uint64_t{ program } << 32u | uint64_t{ x & 0xffffu } << 16u | (y & 0xffffu); gState.trial.Of() != of)
		{
			gState.trial.For(of);
			gState.said = gState.saidConstant = false;
		}
		if (mayTime && gState.trial.Trial().Is() == State::Running)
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
			for (const Times::Time& time : gState.times->Read())
				gState.trial.Took(time.tag, time.seconds * Counts(gState.trial.Whose(time.tag)));
			Say(program, route); // before it goes on to the constant weights
		}
		const Trial::Turn turn = gState.trial.Next(ready, mayTime);
		Say(program, route);
		uint32_t place = Times::kNone;
		if (turn.tag != 0u)
		{
			place = gState.times ? gState.times->Begin(list, turn.tag) : Times::kNone;
			if (place == Times::kNone)
				gState.trial.Took(turn.tag, 0.0);
		}
		if (turn.program == Program::Constant)
			DispatchConstant(list, commands, constant.Get(), signature.Get(), bound, root, x, y, z);
		else
		{
			if (turn.program == Program::XeFGs)
				commands.bind(list, xefgs.Get());
			commands.dispatch(list, x, y, z);
		}
		if (place != Times::kNone)
			gState.times->End(list, place);
		if (turn.program == Program::XeFGs)
			commands.bind(list, bound);
		gWants.store(gState.trial.Wants(signature != nullptr), std::memory_order_release);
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
	gState.trial.Stop();
}

bool Seen() noexcept
{
	std::scoped_lock lock(gState.mutex);
	return gState.trial.Of() != 0u;
}

std::string Says() noexcept
{
	try
	{
		std::scoped_lock lock(gState.mutex);
		switch (gState.trial.First())
		{
		case State::Running: return gState.trial.Trial().Compared() == 0u ? "" : ", being timed against XeFG's";
		case State::Fast: return ", less time on this card";
		case State::Ordinary: return ", but not faster on this card: XeFG's own runs";
		case State::NoTimes: return {};
		}
	}
	catch (...)
	{
	}
	return {};
}

std::string SaysConstant() noexcept
{
	try
	{
		if (const char* const why = gConstantOff.load(std::memory_order_acquire))
			return std::string("off: ") + why;
		std::scoped_lock lock(gState.mutex);
		const Trial& trial = gState.trial;
		if (trial.First() == State::NoTimes)
			return "off: no_times";
		if (!trial.AboutConstants())
			return "waiting: the rewritten warp is timed first";
		switch (trial.Constants())
		{
		case State::Running: return "being timed";
		case State::Fast: return "on, less time on this card";
		case State::Ordinary: return "off: not faster on this card";
		case State::NoTimes: return "off: no_times";
		}
	}
	catch (...)
	{
	}
	return {};
}

} // namespace xefg_warp_times
