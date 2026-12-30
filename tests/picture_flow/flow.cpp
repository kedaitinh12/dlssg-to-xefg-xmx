// Trial, not to be merged: two ways to find the motion between two pictures without a game's help, against made scenes whose motion is known
#include "../../third_party/optical_f5low/OpticalFlow_Dx12.h"
#include "../end_to_end/scene.h"
#include "truth_scene.h"
#include <d3d12.h>
#include <d3d12shader.h>
#include <d3dcompiler.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
using Microsoft::WRL::ComPtr;
#define OK(x) do { const HRESULT hr_ = (x); if (FAILED(hr_)) { std::printf("%s: %08lx\n", #x, static_cast<unsigned long>(hr_)); std::fflush(stdout); std::exit(1); } } while (0)
constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr auto kWrite = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

struct Gpu
{
	ComPtr<ID3D12Device> device; ComPtr<ID3D12CommandQueue> queue; ComPtr<ID3D12CommandAllocator> pool; ComPtr<ID3D12GraphicsCommandList> list;
	ComPtr<ID3D12Fence> fence; HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr); UINT64 value = 0;
	void Start()
	{
		ComPtr<ID3D12Debug> debug; if (GetEnvironmentVariableA("D3D_DEBUG", nullptr, 0) && SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)))) debug->EnableDebugLayer();
		ComPtr<IDXGIFactory4> f; ComPtr<IDXGIAdapter> a;
		OK(CreateDXGIFactory2(0, IID_PPV_ARGS(&f))); OK(f->EnumWarpAdapter(IID_PPV_ARGS(&a)));
		OK(D3D12CreateDevice(a.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device)));
		D3D12_COMMAND_QUEUE_DESC q{}; OK(device->CreateCommandQueue(&q, IID_PPV_ARGS(&queue)));
		OK(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&pool)));
		OK(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, pool.Get(), nullptr, IID_PPV_ARGS(&list)));
		OK(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
	}
	double Run()
	{
		OK(list->Close()); ID3D12CommandList* l[] = { list.Get() }; const auto from = std::chrono::steady_clock::now(); queue->ExecuteCommandLists(1, l);
		OK(queue->Signal(fence.Get(), ++value)); OK(fence->SetEventOnCompletion(value, event)); WaitForSingleObject(event, INFINITE);
		const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
		OK(device->GetDeviceRemovedReason()); OK(pool->Reset()); OK(list->Reset(pool.Get(), nullptr)); return ms;
	}
	ComPtr<ID3D12Resource> Make(D3D12_HEAP_TYPE heap, DXGI_FORMAT f, UINT w, UINT h, D3D12_RESOURCE_STATES s, D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE, UINT mips = 1)
	{
		D3D12_HEAP_PROPERTIES p{}; p.Type = heap; D3D12_RESOURCE_DESC d{};
		d.Dimension = f == DXGI_FORMAT_UNKNOWN ? D3D12_RESOURCE_DIMENSION_BUFFER : D3D12_RESOURCE_DIMENSION_TEXTURE2D; d.Width = w; d.Height = h;
		d.DepthOrArraySize = 1; d.MipLevels = static_cast<UINT16>(mips); d.Format = f; d.SampleDesc.Count = 1; d.Flags = flags;
		d.Layout = f == DXGI_FORMAT_UNKNOWN ? D3D12_TEXTURE_LAYOUT_ROW_MAJOR : D3D12_TEXTURE_LAYOUT_UNKNOWN;
		ComPtr<ID3D12Resource> r; OK(device->CreateCommittedResource(&p, D3D12_HEAP_FLAG_NONE, &d, s, nullptr, IID_PPV_ARGS(&r))); return r;
	}
	void Move(ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b)
	{
		D3D12_RESOURCE_BARRIER t{}; t.Transition = { r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, a, b }; list->ResourceBarrier(1, &t);
	}
};

// The other way
struct PictureFlow
{
	enum T { Flow, FlowHQ, FineA, FineB, Before, Luma, Luma5, Chroma, F128, F64A, F64B, F32A, F32B, F16A, F16B, F8, Sure, Given, kTextures };
	static constexpr UINT kSrvs = 17, kUavs = 6;
	struct Pass { const char* entry; int out[2]; };
	static constexpr Pass kPasses[] = { { "PackLuma", { Luma, Chroma } }, { "Luma5", { Luma5, -1 } }, { "Flow128", { F128, -1 } }, { "Flow64", { F64A, -1 } }, { "Median64", { F64B, -1 } },
		{ "Flow32", { F32A, -1 } }, { "Median32", { F32B, -1 } }, { "Flow16", { F16A, -1 } }, { "Median16", { F16B, -1 } }, { "Flow8", { Flow, -2 } }, { "Median8", { F8, -1 } },
		{ "Refine4", { FineA, -1 } }, { "Filter4", { FineB, -1 } }, { "Filter4M", { FineA, -1 } }, { "Filter4A1", { FineB, -1 } }, { "Filter4A2", { FineA, -1 } }, { "Filter4B", { FineB, -1 } },
		{ "Export", { FlowHQ, Sure } }, { "Store", { Before, -1 } }, { "Give", { Given, -1 } } };
	static constexpr size_t kCount = std::size(kPasses);
	Gpu* g = nullptr; ComPtr<ID3D12RootSignature> root; ComPtr<ID3D12PipelineState> pso[kCount]; ComPtr<ID3D12DescriptorHeap> heap; UINT step = 0;
	ComPtr<ID3D12Resource> tex[kTextures], quality; UINT w = 0, h = 0, frame = 0, slot = 0; bool valid = false; UINT slots[kCount]{};
	void Start(Gpu& gpu, const wchar_t* file, bool high)
	{
		g = &gpu;
		D3D12_DESCRIPTOR_RANGE r[3] = { { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 0, 0, 0 }, { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, kSrvs, 2, 0, 0 }, { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, kUavs, 0, 0, 0 } };
		D3D12_ROOT_PARAMETER p[4]{}; p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; p[0].Constants = { 0, 0, 8 };
		for (int i = 0; i < 3; ++i) { p[i + 1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; p[i + 1].DescriptorTable = { 1, &r[i] }; }
		D3D12_STATIC_SAMPLER_DESC s[2]{};
		for (int i = 0; i < 2; ++i)
		{
			s[i].Filter = i ? D3D12_FILTER_MIN_MAG_MIP_LINEAR : D3D12_FILTER_MIN_MAG_MIP_POINT; s[i].AddressU = s[i].AddressV = s[i].AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
			s[i].MaxLOD = D3D12_FLOAT32_MAX; s[i].ShaderRegister = i;
		}
		D3D12_ROOT_SIGNATURE_DESC d{ 4, p, 2, s, D3D12_ROOT_SIGNATURE_FLAG_NONE }; ComPtr<ID3DBlob> blob, says;
		OK(D3D12SerializeRootSignature(&d, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &says)); OK(g->device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root)));
		bool wrong[kCount]{};
		truth::InRows(static_cast<uint32_t>(kCount), [&](uint32_t i)
		{
			const D3D_SHADER_MACRO m[] = { { "HIGH", high ? "1" : "0" }, { i == 0 ? "PACK" : "REST", "1" }, {} }; ComPtr<ID3DBlob> code, error;
			if (FAILED(D3DCompileFromFile(file, m, nullptr, kPasses[i].entry, "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &error)))
			{
				std::printf("%s: %s\n", kPasses[i].entry, error ? static_cast<const char*>(error->GetBufferPointer()) : "?"); std::fflush(stdout); wrong[i] = true; return;
			}
			ComPtr<ID3D12ShaderReflection> about; if (SUCCEEDED(D3DReflect(code->GetBufferPointer(), code->GetBufferSize(), IID_PPV_ARGS(&about)))) { D3D12_SHADER_DESC sd{}; about->GetDesc(&sd); slots[i] = sd.InstructionCount; }
			D3D12_COMPUTE_PIPELINE_STATE_DESC c{}; c.pRootSignature = root.Get(); c.CS = { code->GetBufferPointer(), code->GetBufferSize() }; OK(g->device->CreateComputePipelineState(&c, IID_PPV_ARGS(&pso[i])));
		});
		for (const bool b : wrong) if (b) std::exit(1);
		D3D12_DESCRIPTOR_HEAP_DESC hd{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8 * 2 + kSrvs + kUavs * UINT(kCount), D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE };
		OK(g->device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap))); step = g->device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	}
	D3D12_CPU_DESCRIPTOR_HANDLE Cpu(UINT i) const { auto a = heap->GetCPUDescriptorHandleForHeapStart(); a.ptr += SIZE_T(i) * step; return a; }
	D3D12_GPU_DESCRIPTOR_HANDLE At(UINT i) const { auto a = heap->GetGPUDescriptorHandleForHeapStart(); a.ptr += UINT64(i) * step; return a; }
	void Size(UINT W, UINT H)
	{
		w = W; h = H; frame = 0; valid = false; const auto up = [](UINT v, UINT by) { return (v + by - 1) / by; }; const auto most = [](UINT v) { return (std::max)(v, 1u); };
		constexpr auto F2 = DXGI_FORMAT_R16G16_FLOAT, F4 = DXGI_FORMAT_R16G16B16A16_FLOAT, F1 = DXGI_FORMAT_R16_FLOAT;
		const struct { UINT w, h; DXGI_FORMAT f; UINT mips; } all[kTextures] = { { W / 8, H / 8, F2, 1 }, { W / 2, H / 2, F2, 1 }, { W / 4, H / 4, F4, 1 }, { W / 4, H / 4, F4, 1 }, { 1, 1, DXGI_FORMAT_R32G32B32A32_FLOAT, 1 },
			{ W, up(H, 32) * 32 * 2, F1, 5 }, { W / 32, H / 32 * 2, F1, 1 }, { up(W, 4), up(H, 4) * 2, DXGI_FORMAT_R8G8_UNORM, 1 }, { W / 128, H / 128, F2, 1 }, { W / 64, H / 64, F2, 1 }, { W / 64, H / 64, F2, 1 },
			{ W / 32, H / 32, F2, 1 }, { W / 32, H / 32, F2, 1 }, { W / 16, H / 16, F2, 1 }, { W / 16, H / 16, F2, 1 }, { W / 8, H / 8, F2, 1 }, { W / 2, H / 2, F1, 1 }, { up(W, 2), up(H, 2), F4, 1 } };
		for (int i = 0; i < kTextures; ++i) tex[i] = g->Make(D3D12_HEAP_TYPE_DEFAULT, all[i].f, most(all[i].w), most(all[i].h), kRead, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, all[i].mips);
		quality = g->Make(D3D12_HEAP_TYPE_DEFAULT, F1, most(W / 8), most(H / 8), kWrite, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
		for (UINT i = 0; i < kSrvs; ++i) g->device->CreateShaderResourceView(tex[i].Get(), nullptr, Cpu(16 + i));
		for (UINT p = 0; p < kCount; ++p) for (UINT u = 0; u < kUavs; ++u)
		{
			ID3D12Resource* r = nullptr; D3D12_UNORDERED_ACCESS_VIEW_DESC v{}; v.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D; v.Format = F1;
			if (p == 0) { r = tex[u < 5 ? Luma : Chroma].Get(); v.Texture2D.MipSlice = u < 5 ? u : 0; }
			else if (u < 2) { const int o = kPasses[p].out[u]; r = o == -2 ? quality.Get() : o >= 0 ? tex[o].Get() : nullptr; }
			if (r) v.Format = r->GetDesc().Format;
			g->device->CreateUnorderedAccessView(r, nullptr, &v, Cpu(16 + kSrvs + p * kUavs + u));
		}
	}
	void Dispatch(ID3D12Resource* picture, ID3D12Resource* cut)
	{
		const auto d = picture->GetDesc(); if (d.Width != w || d.Height != h) Size(UINT(d.Width), d.Height);
		auto* l = g->list.Get(); slot = (slot + 1) % 8;
		g->device->CreateShaderResourceView(picture, nullptr, Cpu(slot * 2)); D3D12_SHADER_RESOURCE_VIEW_DESC v{ DXGI_FORMAT_R32_UINT, D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING }; v.Texture2D.MipLevels = 1;
		g->device->CreateShaderResourceView(cut, &v, Cpu(slot * 2 + 1));
		ID3D12DescriptorHeap* hs[] = { heap.Get() }; l->SetDescriptorHeaps(1, hs); l->SetComputeRootSignature(root.Get()); l->SetComputeRootDescriptorTable(1, At(slot * 2)); l->SetComputeRootDescriptorTable(2, At(16));
		for (UINT p = 0; p < kCount; ++p)
		{
			for (const int o : kPasses[p].out) if (o >= 0) g->Move(tex[o].Get(), kRead, kWrite);
			const auto t = tex[kPasses[p].out[0]]->GetDesc(); const UINT c[8] = { w, h, frame, cut ? 1u : 0u, UINT(t.Width), t.Height, 0, 0 };
			l->SetPipelineState(pso[p].Get()); l->SetComputeRoot32BitConstants(0, 8, c, 0); l->SetComputeRootDescriptorTable(3, At(16 + kSrvs + p * kUavs));
			if (p == 0) l->Dispatch((w + 15) / 16, (h + 15) / 16, 1); else l->Dispatch((c[4] + 7) / 8, (c[5] + 7) / 8, 1);
			for (const int o : kPasses[p].out) if (o >= 0) g->Move(tex[o].Get(), kWrite, kRead);
		}
		valid = frame != 0; ++frame;
	}
};

float Half(uint16_t h) { const int e = (h >> 10) & 31, m = h & 1023; const float v = e ? std::ldexp(float(m + 1024), e - 25) : std::ldexp(float(m), -24); return (h & 0x8000) ? -v : v; }
struct V { float x, y, sure; };
struct Tally { std::vector<float> off; void Say(const char* who, const char* where, const char* scene) {
	if (off.empty()) return; double s = 0, one = 0, half = 0; for (float v : off) { s += (std::min)(v, 200.0f); one += v <= 1.0f; half += v <= 0.25f; } std::sort(off.begin(), off.end());
	std::printf("FLOW %-34s %-10s %-7s off %7.3f nine_of_ten %7.2f quarter %5.1f%% one %5.1f%%\n", scene, where, who, s / off.size(), off[off.size() * 9 / 10], half * 100 / off.size(), one * 100 / off.size()); } };

struct Reader
{
	ComPtr<ID3D12Resource> down; UINT w = 0, h = 0, pitch = 0;
	void Take(Gpu& g, ID3D12Resource* from, D3D12_RESOURCE_STATES state)
	{
		const auto d = from->GetDesc(); if (w != d.Width || h != d.Height) { w = UINT(d.Width); h = d.Height; pitch = (w * 8 + 255) & ~255u; down = g.Make(D3D12_HEAP_TYPE_READBACK, DXGI_FORMAT_UNKNOWN, pitch * h, 1, D3D12_RESOURCE_STATE_COPY_DEST); }
		D3D12_TEXTURE_COPY_LOCATION to{}, a{}; to.pResource = down.Get(); to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; to.PlacedFootprint.Footprint = { DXGI_FORMAT_R16G16B16A16_FLOAT, w, h, 1, pitch }; a.pResource = from;
		g.Move(from, state, D3D12_RESOURCE_STATE_COPY_SOURCE); g.list->CopyTextureRegion(&to, 0, 0, 0, &a, nullptr); g.Move(from, D3D12_RESOURCE_STATE_COPY_SOURCE, state);
	}
	std::vector<V> Read() const
	{
		std::vector<V> out(size_t(w) * h); const uint8_t* m = nullptr; OK(down->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint8_t**>(&m))));
		for (UINT y = 0; y < h; ++y) for (UINT x = 0; x < w; ++x) { const auto* t = reinterpret_cast<const uint16_t*>(m + size_t(y) * pitch + x * 8); out[size_t(y) * w + x] = { Half(t[0]), Half(t[1]), Half(t[2]) }; }
		down->Unmap(0, nullptr); return out;
	}
};

int main()
{
	setvbuf(stdout, nullptr, _IONBF, 0);
	Gpu g; g.Start(); const wchar_t* file = L"tests\\picture_flow\\PictureFlow.hlsl";
	const auto start = std::chrono::steady_clock::now(); PictureFlow ways[2]; ways[0].Start(g, file, false); ways[1].Start(g, file, true);
	std::printf("compiled in %.1f s:", std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()); for (size_t i = 0; i < PictureFlow::kCount; ++i) std::printf(" %s %u", PictureFlow::kPasses[i].entry, ways[0].slots[i]); std::printf("\n");
	std::map<std::string, double> times; std::map<std::string, int> counts;
	// At: the true motion to the picture before at a place, and where it is counted; false for nowhere
	const auto Try = [&](const std::string& name, UINT W, UINT H, int frames, auto&& picture, auto&& at)
	{
		OpticalFlowDx12 f5; if (!f5.Init(g.device.Get())) { std::printf("flow: %s\n", f5.Error().c_str()); std::exit(1); }
		OpticalFlowDx12 keep; if (!keep.Init(g.device.Get())) std::exit(1); keep.KeepOnly(true);
		PictureFlow& mine = ways[H > 1200]; mine.w = 0;
		const auto tex = g.Make(D3D12_HEAP_TYPE_DEFAULT, DXGI_FORMAT_R8G8B8A8_UNORM, W, H, kRead); const UINT pitch = (W * 4 + 255) & ~255u; const auto up = g.Make(D3D12_HEAP_TYPE_UPLOAD, DXGI_FORMAT_UNKNOWN, pitch * H, 1, D3D12_RESOURCE_STATE_GENERIC_READ);
		uint8_t* to = nullptr; OK(up->Map(0, nullptr, reinterpret_cast<void**>(&to))); Reader r[2]; std::map<std::string, std::array<Tally, 2>> all; double ms[2]{}; int n = 0;
		for (int i = 0; i < frames; ++i)
		{
			const std::vector<uint32_t> p = picture(i); for (UINT y = 0; y < H; ++y) std::memcpy(to + size_t(y) * pitch, &p[size_t(y) * W], W * 4);
			D3D12_TEXTURE_COPY_LOCATION a{}, b{}; a.pResource = tex.Get(); b.pResource = up.Get(); b.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; b.PlacedFootprint.Footprint = { DXGI_FORMAT_R8G8B8A8_UNORM, W, H, 1, pitch };
			g.Move(tex.Get(), kRead, D3D12_RESOURCE_STATE_COPY_DEST); g.list->CopyTextureRegion(&a, 0, 0, 0, &b, nullptr); g.Move(tex.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kRead); g.Run();
			double t[2]{};
			for (int k = 0; k < 2; ++k) if ((k ^ (i & 1)) == 0) { if (!f5.Dispatch(g.list.Get(), tex.Get(), DXGI_FORMAT_R8G8B8A8_UNORM)) std::exit(1); t[0] = g.Run(); }
				else { if (!keep.Dispatch(g.list.Get(), tex.Get(), DXGI_FORMAT_R8G8B8A8_UNORM)) std::exit(1); mine.Dispatch(tex.Get(), keep.SceneCutFlag()); t[1] = g.Run(); }
			if (i < 6) continue;
			ms[0] += t[0]; ms[1] += t[1]; ++n;
			r[0].Take(g, f5.Flow(), kRead | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE); r[1].Take(g, mine.tex[PictureFlow::Given].Get(), kRead); g.Run();
			const auto fa = r[0].Read(), fb = r[1].Read(); const UINT w2 = r[0].w, h2 = r[0].h;
			for (UINT y = 0; y < h2; ++y) for (UINT x = 0; x < w2; ++x)
			{
				float m[2]; const char* where = at(i, x * 2 + 1.0, y * 2 + 1.0, m); if (!where) continue; const size_t k = size_t(y) * w2 + x;
				for (int q = 0; q < 2; ++q) { const V& v = q ? fb[k] : fa[k]; const float o = std::hypot(v.x - m[0], v.y - m[1]); all[where][q].off.push_back(std::isfinite(o) ? o : 1000.0f); }
			}
		}
		for (auto& [where, t] : all) { t[0].Say("f5low", where.c_str(), name.c_str()); t[1].Say("picture", where.c_str(), name.c_str()); }
		std::printf("TIME %-34s f5low %.2f ms, picture %.2f ms on the software renderer\n", name.c_str(), ms[0] / n, ms[1] / n); up->Unmap(0, nullptr);
	};
	[[maybe_unused]] const auto Made = [&](const char* name, Scene s, bool with, int frames = 14)
	{
		const auto picture = [&](int i) { return Picture(s, i, true, with); };
		Try(std::string(name) + " " + std::to_string(s.H), s.W, s.H, frames, picture, [&](int t, double x, double y, float* m) -> const char* {
			double by[2]; if (x < 4 || y < 4 || x > s.W - 4 || y > s.H - 4) return nullptr;
			const int part = with ? s.Part(int(x), int(y), t) : 0; if (part == 1 || part == 3) { m[0] = m[1] = 0; return "interface"; } if (part) return nullptr;
			const bool own = s.InDisc(x, y, t); if (own) { by[0] = s.disc[0]; by[1] = s.disc[1]; } else s.Motion(x, y, by);
			m[0] = float(-by[0]); m[1] = float(-by[1]); if (x + m[0] < 0 || y + m[1] < 0 || x + m[0] >= s.W || y + m[1] >= s.H) return "came in";
			if (own) return "own"; if (s.BesideDisc(x, y, t)) return "beside"; return "scene"; });
	};
	// As a picture of a game: detail of every size that doesn't repeat, in three colors
	const auto noise = [](double x, double y, uint32_t seed) {
		const auto at = [seed](int64_t i, int64_t j) { uint32_t h = uint32_t(i) * 374761393u + uint32_t(j) * 668265263u + seed * 2246822519u; h = (h ^ (h >> 13)) * 1274126177u; return ((h ^ (h >> 16)) & 0xFFFFu) / 65535.0; };
		const double i = std::floor(x), j = std::floor(y), u = x - i, v = y - j, a = u * u * (3 - 2 * u), b = v * v * (3 - 2 * v); const int64_t p = int64_t(i), q = int64_t(j);
		return (at(p, q) * (1 - a) + at(p + 1, q) * a) * (1 - b) + (at(p, q + 1) * (1 - a) + at(p + 1, q + 1) * a) * b;
	};
	const auto Natural = [&](const char* name, Scene s, bool with, int frames = 14)
	{
		std::vector<uint32_t> seen;
		const auto picture = [&, s](int t) {
			std::vector<uint32_t> out = with ? Picture(s, t, true, true) : std::vector<uint32_t>(size_t(s.W) * s.H);
			truth::InRows(uint32_t(s.H), [&](uint32_t y) { for (int x = 0; x < s.W; ++x) {
				float ui[3]; if (with && s.Interface(x, int(y), t, ui) > 0.0f) continue;
				const double px = x + 0.5, py = y + 0.5; const bool own = s.InDisc(px, py, t); double u = px - (own ? s.disc[0] : s.pan[0]) * t, v = py - (own ? s.disc[1] : s.pan[1]) * t;
				if (s.Turns() && !own) { const auto m = s.Camera(t); const double f = s.Focal(), p[3] = { (px - s.W * 0.5) / f, (py - s.H * 0.5) / f, 1.0 }; double d[3]; for (int i = 0; i < 3; ++i) d[i] = m[0][i] * p[0] + m[1][i] * p[1] + m[2][i] * p[2];
					u = f * std::atan2(d[0], d[2]); v = f * std::atan2(d[1], std::sqrt(d[0] * d[0] + d[2] * d[2])); }
				float c[3]; const double by = s.H / 720.0; u /= by; v /= by;
				for (int i = 0; i < 3; ++i) { double sum = 0.0, part = 0.42; for (double size = 160.0, k = 0.0; size > 2.0; size *= 0.5, ++k, part *= 0.72) sum += part * (noise(u / size, v / size, uint32_t(k) * 3u + (k < 3 ? uint32_t(i) : 0u) + (own ? 77u : 0u)) - 0.5); c[i] = s.light * float(std::clamp(0.45 + sum + (own ? 0.1 : 0.0), 0.0, 1.0)); }
				out[size_t(y) * s.W + x] = Pack(c, true); } });
			return out; };
		Try(std::string("detail, ") + name + " " + std::to_string(s.H), s.W, s.H, frames, picture, [&](int t, double x, double y, float* m) -> const char* {
			double by[2]; if (x < 4 || y < 4 || x > s.W - 4 || y > s.H - 4) return nullptr;
			const int part = with ? s.Part(int(x), int(y), t) : 0; if (part == 1 || part == 3) { m[0] = m[1] = 0; return "interface"; } if (part) return nullptr;
			const bool own = s.InDisc(x, y, t); if (own) { by[0] = s.disc[0]; by[1] = s.disc[1]; } else s.Motion(x, y, by);
			m[0] = float(-by[0]); m[1] = float(-by[1]); if (x + m[0] < 0 || y + m[1] < 0 || x + m[0] >= s.W || y + m[1] >= s.H) return "came in";
			if (own) return "own"; if (s.BesideDisc(x, y, t)) return "beside"; return "scene"; });
	};
	Scene a; a.W = 1280; a.H = 720; Scene b = a;
	b.pan[0] = 1.3; b.pan[1] = 0.4; b.disc[0] = -0.7; b.disc[1] = 0.2; Natural("pan 1.3", b, false);
	Natural("pan 12", a, false); Natural("pan 12, interface", a, true);
	b = a; b.pan[0] = 24; b.pan[1] = 8; b.disc[0] = -32; b.disc[1] = 8; Natural("pan 24", b, false);
	b.pan[0] = 48; b.pan[1] = 16; b.disc[0] = -30; b.disc[1] = 10; Natural("pan 48", b, false);
	b.pan[0] = 96; b.pan[1] = 20; Natural("pan 96", b, false);
	b = a; b.pan[0] = 40; b.pan[1] = 0; b.disc[0] = b.disc[1] = 0; Natural("followed, 40", b, false); Natural("followed, 40, interface", b, true);
	b = a; b.turn[1] = -2.0 * 3.14159265 / 180.0; b.disc[0] = 6; b.disc[1] = 0; Natural("turn 2 degrees", b, false); b.turn[1] *= 3; Natural("turn 6 degrees", b, false);
	b = a; b.light = 0.15f; Natural("dark, pan 12", b, false);
	b = a; b.pan[0] = b.pan[1] = 0; b.disc[0] = -9; b.disc[1] = 3; Natural("still scene", b, false);
	b = a; b.W = 2560; b.H = 1440; b.pan[0] = 24; b.pan[1] = 8; b.disc[0] = -32; b.disc[1] = 8; Natural("pan 24", b, false, 10);
	b.pan[0] = 96; b.pan[1] = 32; b.disc[0] = -60; b.disc[1] = 20; Natural("pan 96", b, false, 10);
	truth::Scene scene; scene.Make();
	Try("a street of depth", truth::kWidth, truth::kHeight, 60, [&](int i) { const truth::Frame& f = scene.At(i + 1); std::vector<uint32_t> p(f.grey.size()); for (size_t k = 0; k < p.size(); ++k) p[k] = f.grey[k] * 0x01010101u; return p; },
		[&](int i, double x, double y, float* m) -> const char* { const truth::Frame& f = scene.At(i + 1); const size_t k = size_t(y - 1) * truth::kWidth + size_t(x - 1); if (f.region[k] >= truth::kRegions) return nullptr; m[0] = float(f.MotionX(k)); m[1] = float(f.MotionY(k)); return truth::RegionName(f.region[k]); });
	return 0;
}
