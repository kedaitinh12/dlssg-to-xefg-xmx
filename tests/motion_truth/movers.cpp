// A measurement: the motion that the standalone gives a generator when a game has depth and a camera but no motion vectors, against a made scene whose
// motion is known (MFG-Unlocker's tests/scene_feed/truth_scene.h, MIT)
#include "../../third_party/optical_f5low/OpticalFlow_Dx12.h"
#include "../../src/standalone/Movers.h"
#include "truth_scene.h"
#include <d3d12.h>
#include <d3dcompiler.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
using Microsoft::WRL::ComPtr;
using truth::kWidth; using truth::kHeight;
constexpr uint32_t W = kWidth / 2, H = kHeight / 2;
#define OK(x) do { const HRESULT hr_ = (x); if (FAILED(hr_)) { std::printf("%s: %08lx\n", #x, static_cast<unsigned long>(hr_)); std::exit(1); } } while (0)

struct Gpu
{
	ComPtr<ID3D12Device> device; ComPtr<ID3D12CommandQueue> queue; ComPtr<ID3D12CommandAllocator> pool; ComPtr<ID3D12GraphicsCommandList> list;
	ComPtr<ID3D12Fence> fence; HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr); UINT64 value = 0;
	void Start()
	{
		ComPtr<IDXGIFactory4> f; ComPtr<IDXGIAdapter> a;
		OK(CreateDXGIFactory2(0, IID_PPV_ARGS(&f))); OK(f->EnumWarpAdapter(IID_PPV_ARGS(&a)));
		OK(D3D12CreateDevice(a.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device)));
		D3D12_COMMAND_QUEUE_DESC q{}; OK(device->CreateCommandQueue(&q, IID_PPV_ARGS(&queue)));
		OK(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&pool)));
		OK(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, pool.Get(), nullptr, IID_PPV_ARGS(&list)));
		OK(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
	}
	void Run()
	{
		OK(list->Close()); ID3D12CommandList* l[] = { list.Get() }; queue->ExecuteCommandLists(1, l);
		OK(queue->Signal(fence.Get(), ++value)); OK(fence->SetEventOnCompletion(value, event)); WaitForSingleObject(event, INFINITE);
		OK(pool->Reset()); OK(list->Reset(pool.Get(), nullptr));
	}
	ComPtr<ID3D12Resource> Make(D3D12_HEAP_TYPE heap, DXGI_FORMAT f, UINT w, UINT h, D3D12_RESOURCE_STATES s, D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE)
	{
		D3D12_HEAP_PROPERTIES p{}; p.Type = heap; D3D12_RESOURCE_DESC d{};
		d.Dimension = f == DXGI_FORMAT_UNKNOWN ? D3D12_RESOURCE_DIMENSION_BUFFER : D3D12_RESOURCE_DIMENSION_TEXTURE2D; d.Width = w; d.Height = h;
		d.DepthOrArraySize = 1; d.MipLevels = 1; d.Format = f; d.SampleDesc.Count = 1; d.Flags = flags;
		d.Layout = f == DXGI_FORMAT_UNKNOWN ? D3D12_TEXTURE_LAYOUT_ROW_MAJOR : D3D12_TEXTURE_LAYOUT_UNKNOWN;
		ComPtr<ID3D12Resource> r; OK(device->CreateCommittedResource(&p, D3D12_HEAP_FLAG_NONE, &d, s, nullptr, IID_PPV_ARGS(&r))); return r;
	}
	void Move(ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b)
	{
		D3D12_RESOURCE_BARRIER t{}; t.Transition = { r, 0, a, b }; list->ResourceBarrier(1, &t);
	}
};
constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
D3D12_TEXTURE_COPY_LOCATION Tex(ID3D12Resource* r) { D3D12_TEXTURE_COPY_LOCATION l{}; l.pResource = r; return l; }
D3D12_TEXTURE_COPY_LOCATION Buf(ID3D12Resource* r, DXGI_FORMAT f, UINT w, UINT h, UINT pitch)
{
	D3D12_TEXTURE_COPY_LOCATION l{}; l.pResource = r; l.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; l.PlacedFootprint.Footprint = { f, w, h, 1, pitch }; return l;
}
float Half(uint16_t h)
{
	const int e = (h >> 10) & 31, m = h & 1023; const float v = e ? std::ldexp(float(m + 1024), e - 25) : std::ldexp(float(m), -24); return (h & 0x8000) ? -v : v;
}
struct V { float x = 0, y = 0; };
using Field = std::vector<V>;
struct Half2 { std::vector<float> luma, near_; };

// The two pictures' brightness and depth at half their size
Half2 Reduce(const truth::Frame& f)
{
	Half2 r; r.luma.resize(W * H); r.near_.resize(W * H);
	for (uint32_t y = 0; y < H; ++y) for (uint32_t x = 0; x < W; ++x)
	{
		const size_t a = size_t(y) * 2 * kWidth + x * 2;
		r.luma[y * W + x] = (f.grey[a] + f.grey[a + 1] + f.grey[a + kWidth] + f.grey[a + kWidth + 1]) / 4.0f; // steps of 255
		r.near_[y * W + x] = (std::max)((std::max)(f.depth[a], f.depth[a + 1]), (std::max)(f.depth[a + kWidth], f.depth[a + kWidth + 1]));
	}
	return r;
}
float At(const std::vector<float>& t, float x, float y) // in texels, from the first one's middle
{
	if (!std::isfinite(x) || !std::isfinite(y)) return 1000.0f; // no motion that can be looked at
	x = (std::min)((std::max)(x, 0.0f), W - 1.0f); y = (std::min)((std::max)(y, 0.0f), H - 1.0f);
	const int i = (std::min)(int(x), int(W) - 2), j = (std::min)(int(y), int(H) - 2); const float u = x - i, v = y - j; const float* p = &t[size_t(j) * W + i];
	return (p[0] * (1 - u) + p[1] * u) * (1 - v) + (p[W] * (1 - u) + p[W + 1] * u) * v;
}
struct Pair { const Half2 *now, *before; const Field *flow, *camera; const truth::Frame* f; };
// How much a window changes when the picture before is moved by v (pixels of the picture). own: only what is as near as the middle counts
float Change(const Pair& p, int x, int y, V v, int r, bool own, bool light)
{
	float s = 0, n = 0, d = 0; const float z = p.now->near_[size_t(y) * W + x]; float a[128], b[128]; int k = 0;
	for (int j = -r; j <= r; ++j) for (int i = -r; i <= r; ++i)
	{
		const int u = (std::min)((std::max)(x + i, 0), int(W) - 1), w = (std::min)((std::max)(y + j, 0), int(H) - 1); const size_t at = size_t(w) * W + u;
		if (own && std::fabs(p.now->near_[at] - z) > 0.06f * z + 1e-6f) continue;
		a[k] = p.now->luma[at]; b[k] = At(p.before->luma, u + v.x * 0.5f, w + v.y * 0.5f); d += a[k] - b[k]; ++k; ++n;
	}
	d = light && k ? d / k : 0;
	for (int i = 0; i < k; ++i) s += (std::min)(std::fabs(a[i] - b[i] - d), 12.0f);
	return n ? s / n + std::fabs(d) * 0.25f : 0;
}
using Tallies = std::array<truth::Tally, truth::kRegions>;
void Show(const char* name, const Tallies& t)
{
	double within = 0; uint64_t all = 0; double miss = 0;
	for (uint32_t r = 0; r < truth::kRegions; ++r)
	{
		std::printf("SCORE ours %-22s %-9s off=%6.2f nine_of_ten=%6.2f within_1px=%5.1f%% within_2px=%5.1f%%\n", name, truth::RegionName(r), t[r].Mean(), t[r].Ninth(),
			t[r].Within(1.0) * 100.0, t[r].Within(2.0) * 100.0);
		within += t[r].Within(1.0) * double(t[r].places); miss += t[r].miss; all += t[r].places;
	}
	std::printf("SCORE ours %-22s all       off=%6.2f within_1px=%5.1f%%\n", name, miss / double(all), within * 100.0 / double(all));
}
const char* gAt = "the scene";
LONG WINAPI Crashed(EXCEPTION_POINTERS* e)
{
	char name[MAX_PATH] = "?"; HMODULE in = nullptr;
	if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, static_cast<LPCSTR>(e->ExceptionRecord->ExceptionAddress), &in)) GetModuleFileNameA(in, name, MAX_PATH);
	std::printf("crashed: 0x%08lx in %s at +0x%llx, during %s\n", e->ExceptionRecord->ExceptionCode, name,
		static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(e->ExceptionRecord->ExceptionAddress) - reinterpret_cast<uintptr_t>(in)), gAt);
	return EXCEPTION_EXECUTE_HANDLER;
}
ComPtr<ID3DBlob> Compile(const wchar_t* file, const char* entry, UINT flags)
{
	ComPtr<ID3DBlob> code, says;
	if (FAILED(D3DCompileFromFile(file, nullptr, D3D_COMPILE_STANDARD_FILE_INCLUDE, entry, "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3 | flags, 0, &code, &says)))
	{
		std::printf("%s: %s\n", entry, says ? static_cast<const char*>(says->GetBufferPointer()) : "no shader"); std::exit(1);
	}
	return code;
}
enum : uint32_t { kFlow = 1u, kDepth = 2u, kVectors = 4u, kReversed = 8u, kCamera = 16u, kBefore = 32u, kHalves = 64u, kSearched = 128u }; // SceneMotion.hlsl's
// src/standalone/shaders/SceneMotion.hlsl as the host runs it for a game with depth and a camera, but without motion vectors
struct SceneMotion
{
	ComPtr<ID3D12RootSignature> root; ComPtr<ID3D12PipelineState> pso; ComPtr<ID3D12DescriptorHeap> heap; uint32_t run = 0;
	void Start(Gpu& g, const wchar_t* file)
	{
		const auto code = Compile(file, "main", 0);
		OK(xemfg_standalone::MakeRootSignature(g.device.Get(), 24, 5, 2, root));
		D3D12_COMPUTE_PIPELINE_STATE_DESC c{}; c.pRootSignature = root.Get(); c.CS = { code->GetBufferPointer(), code->GetBufferSize() }; OK(g.device->CreateComputePipelineState(&c, IID_PPV_ARGS(&pso)));
		D3D12_DESCRIPTOR_HEAP_DESC h{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 7 * 16, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE }; OK(g.device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&heap)));
	}
	// Both outputs are written from kRead, and are there again after it
	void Record(Gpu& g, OpticalFlowDx12& flow, uint32_t flags, ID3D12Resource* depth, ID3D12Resource* vectors, uint32_t sceneW, uint32_t sceneH, float toPicture, const float (&camera)[16],
		ID3D12Resource* motion, ID3D12Resource* near_)
	{
		struct { uint32_t size[2], scene[2]; float toPicture[2]; uint32_t flags, unused; float m[16]; } c{ { W, H }, { sceneW, sceneH }, { toPicture, toPicture }, flags, 0u, {} };
		std::memcpy(c.m, camera, sizeof(c.m));
		ID3D12Resource* const in[5] = { flow.Flow(), depth, vectors, flow.LumaOfLastFrame(), flow.LumaOfFrameBefore() };
		const DXGI_FORMAT f[5] = { DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R16G16_FLOAT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_FLOAT };
		const UINT step = g.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV), first = run++ % 16 * 7 * step;
		auto at = heap->GetCPUDescriptorHandleForHeapStart(); at.ptr += first;
		for (int i = 0; i < 5; ++i, at.ptr += step)
		{
			D3D12_SHADER_RESOURCE_VIEW_DESC v{}; v.Format = f[i]; v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D; v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; v.Texture2D.MipLevels = 1;
			g.device->CreateShaderResourceView(in[i], &v, at);
		}
		g.device->CreateUnorderedAccessView(motion, nullptr, nullptr, at); at.ptr += step; g.device->CreateUnorderedAccessView(near_, nullptr, nullptr, at);
		ID3D12DescriptorHeap* heaps[] = { heap.Get() }; g.list->SetDescriptorHeaps(1, heaps); g.list->SetComputeRootSignature(root.Get()); g.list->SetPipelineState(pso.Get());
		auto table = heap->GetGPUDescriptorHandleForHeapStart(); table.ptr += first;
		g.Move(motion, kRead, D3D12_RESOURCE_STATE_UNORDERED_ACCESS); g.Move(near_, kRead, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		g.list->SetComputeRoot32BitConstants(0, 24, &c, 0); g.list->SetComputeRootDescriptorTable(1, table); g.list->Dispatch((W + 7) / 8, (H + 7) / 8, 1);
		g.Move(motion, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kRead); g.Move(near_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kRead);
	}
};
// One way from the pictures to the motion: that shader alone, or with the search for what moves by itself (src/standalone/Movers.h) between its two runs
struct Made
{
	const char* name; uint32_t start; bool search, camera, stands = false; // start: the flags of its first run beside the depth's. stands: a camera that says it stands still
	ComPtr<ID3D12Resource> motion, near_, down; Field field = Field(W * H); xemfg_standalone::Movers movers; uint64_t last = 0;
	void Start(Gpu& g, const D3D12_SHADER_BYTECODE* codes)
	{
		motion = g.Make(D3D12_HEAP_TYPE_DEFAULT, DXGI_FORMAT_R16G16_FLOAT, W, H, kRead, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
		near_ = g.Make(D3D12_HEAP_TYPE_DEFAULT, DXGI_FORMAT_R32_FLOAT, W, H, kRead, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
		down = g.Make(D3D12_HEAP_TYPE_READBACK, DXGI_FORMAT_UNKNOWN, W * 4 * H, 1, D3D12_RESOURCE_STATE_COPY_DEST);
		if (search) movers.Offer(g.device.Get(), 1, codes);
	}
	void Record(Gpu& g, SceneMotion& shader, OpticalFlowDx12& flow, ID3D12Resource* depth, const float (&right)[16], uint64_t number)
	{
		constexpr float still[16] = { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 };
		const float (&m)[16] = stands ? still : right;
		constexpr uint32_t scene = kDepth | kReversed;
		if (!search)
			shader.Record(g, flow, scene | kBefore | start, depth, nullptr, kWidth, kHeight, 0, m, motion.Get(), near_.Get());
		else
		{
			while (!movers.Ensure(W, H))
			{
				if (movers.Failed()) { std::printf("%s: the search can't be made\n", name); std::exit(1); }
				Sleep(20);
			}
			shader.Record(g, flow, scene | kHalves | start, depth, nullptr, kWidth, kHeight, 0, m, movers.Motion(), movers.Near());
			float model[11];
			if (!xemfg_standalone::CameraModel(m, true, model)) { std::printf("no camera\n"); std::exit(1); }
			movers.Record(g.list.Get(), 0, number, last + 1 == number, flow.LumaOfLastFrame(), DXGI_FORMAT_R32_FLOAT, camera ? &model : nullptr);
			last = number;
			shader.Record(g, flow, scene | kBefore | kVectors | kSearched, movers.Near(), movers.Motion(), W, H, 2, m, motion.Get(), near_.Get());
		}
		g.Move(motion.Get(), kRead, D3D12_RESOURCE_STATE_COPY_SOURCE);
		const auto to = Buf(down.Get(), DXGI_FORMAT_R16G16_FLOAT, W, H, W * 4), from = Tex(motion.Get()); g.list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
		g.Move(motion.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, kRead);
	}
	void Read()
	{
		const uint16_t* m = nullptr; OK(down->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint16_t**>(&m))));
		for (size_t i = 0; i < field.size(); ++i) field[i] = { Half(m[i * 2]), Half(m[i * 2 + 1]) };
		down->Unmap(0, nullptr);
	}
};
int main()
{
	setvbuf(stdout, nullptr, _IONBF, 0);
	SetUnhandledExceptionFilter(Crashed);
	truth::Scene scene; scene.Make();
	gAt = "the device"; Gpu g; g.Start();
	OpticalFlowDx12 flow;
	gAt = "the flow's start"; if (!flow.Init(g.device.Get())) { std::printf("flow: %s\n", flow.Error().c_str()); return 1; }
	SceneMotion shader; shader.Start(g, L"src\\standalone\\shaders\\SceneMotion.hlsl");
	gAt = "the search's shaders";
	using scene_feed::movers::Stage;
	ComPtr<ID3DBlob> blobs[Stage::kCodes]; D3D12_SHADER_BYTECODE codes[Stage::kCodes]{};
	truth::InRows(Stage::kCodes, [&](uint32_t i) { blobs[i] = Compile(L"third_party\\scene_feed\\scene_feed\\shaders\\movers.hlsl", Stage::kEntries[i], D3DCOMPILE_IEEE_STRICTNESS); });
	for (uint32_t i = 0; i < Stage::kCodes; ++i) codes[i] = { blobs[i]->GetBufferPointer(), blobs[i]->GetBufferSize() };
	Made made[] = { { "the shader", kFlow | kCamera, false, true }, { "search from the camera", kCamera, true, true }, { "search from the shader", kFlow | kCamera, true, true },
		{ "search from flow alone", kFlow, true, false }, { "the shader, a wrong camera", kFlow | kCamera, false, true, true }, { "search, a wrong camera", kCamera, true, true, true } };
	for (Made& way : made) way.Start(g, codes);
	const UINT pitch = (kWidth * 4 + 255) & ~255u, back = (W * 8 + 255) & ~255u;
	const auto picture = g.Make(D3D12_HEAP_TYPE_DEFAULT, DXGI_FORMAT_R8G8B8A8_UNORM, kWidth, kHeight, kRead), depth = g.Make(D3D12_HEAP_TYPE_DEFAULT, DXGI_FORMAT_R32_FLOAT, kWidth, kHeight, kRead);
	const auto up = g.Make(D3D12_HEAP_TYPE_UPLOAD, DXGI_FORMAT_UNKNOWN, pitch * kHeight * 2, 1, D3D12_RESOURCE_STATE_GENERIC_READ);
	const auto down = g.Make(D3D12_HEAP_TYPE_READBACK, DXGI_FORMAT_UNKNOWN, back * H, 1, D3D12_RESOURCE_STATE_COPY_DEST);
	const auto up2 = g.Make(D3D12_HEAP_TYPE_UPLOAD, DXGI_FORMAT_UNKNOWN, pitch * kHeight, 1, D3D12_RESOURCE_STATE_GENERIC_READ);
	uint8_t *a = nullptr, *b = nullptr; OK(up->Map(0, nullptr, reinterpret_cast<void**>(&a))); OK(up2->Map(0, nullptr, reinterpret_cast<void**>(&b)));

	struct Way { std::string name; std::function<V(const Pair&, int, int)> pick; Tallies t; };
	std::vector<Way> ways;
	for (const Made& way : made) ways.push_back({ way.name, [&way](const Pair&, int x, int y) { return way.field[size_t(y) * W + x]; } });
	ways.push_back({ "flow", [](const Pair& p, int x, int y) { return (*p.flow)[size_t(y) * W + x]; } });
	ways.push_back({ "camera", [](const Pair& p, int x, int y) { return (*p.camera)[size_t(y) * W + x]; } });
	for (const int r : { 2 }) for (const bool own : { true }) for (const float more : { 0.5f })
	{
		char n[64]; std::snprintf(n, sizeof(n), "w%d %s +%.1f", 2 * r + 1, own ? "own" : "all", more);
		ways.push_back({ n, [=](const Pair& p, int x, int y) {
			const V f = (*p.flow)[size_t(y) * W + x], c = (*p.camera)[size_t(y) * W + x];
			return Change(p, x, y, c, r, own, false) <= Change(p, x, y, f, r, own, false) * 1.25f + more ? c : f; } });
	}
	// Whatever is nearer the truth of the two: the most that a choice between them can give
	ways.push_back({ "the better of the two", [](const Pair& p, int x, int y) {
		const V f = (*p.flow)[size_t(y) * W + x], c = (*p.camera)[size_t(y) * W + x]; const size_t at = size_t(y) * 2 * kWidth + x * 2;
		const float tx = p.f->MotionX(at), ty = p.f->MotionY(at); return std::hypot(f.x - tx, f.y - ty) < std::hypot(c.x - tx, c.y - ty) ? f : c; } });

	Half2 before;
	Field found(W * H), camera(W * H);
	for (uint32_t frame = 1; frame <= 88; ++frame)
	{
		const truth::Frame& now = scene.At(frame);
		for (uint32_t y = 0; y < kHeight; ++y)
		{
			for (uint32_t x = 0; x < kWidth; ++x) std::memset(a + size_t(y) * pitch + x * 4, now.grey[size_t(y) * kWidth + x], 4);
			std::memcpy(b + size_t(y) * pitch, &now.depth[size_t(y) * kWidth], kWidth * 4);
		}
		g.Move(picture.Get(), kRead, D3D12_RESOURCE_STATE_COPY_DEST); g.Move(depth.Get(), kRead, D3D12_RESOURCE_STATE_COPY_DEST);
		auto to = Tex(picture.Get()); auto from = Buf(up.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, kWidth, kHeight, pitch); g.list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
		to = Tex(depth.Get()); from = Buf(up2.Get(), DXGI_FORMAT_R32_FLOAT, kWidth, kHeight, pitch); g.list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
		g.Move(picture.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kRead); g.Move(depth.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kRead);
		gAt = "the flow"; if (!flow.Dispatch(g.list.Get(), picture.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, depth.Get(), DXGI_FORMAT_R32_FLOAT, true)) { std::printf("dispatch: %s\n", flow.Error().c_str()); return 1; }
		const bool valid = flow.FlowValid();
		if (valid)
		{
			const auto kShown = kRead | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
			g.Move(flow.Flow(), kShown, D3D12_RESOURCE_STATE_COPY_SOURCE);
			to = Buf(down.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, W, H, back); from = Tex(flow.Flow()); g.list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
			g.Move(flow.Flow(), D3D12_RESOURCE_STATE_COPY_SOURCE, kShown);
			const float* const k = now.camera;
			const float m[16] = { k[0], k[4], 0, k[8], k[1], k[5], 0, k[9], k[2], k[6], 0, k[10], k[3], k[7], 0, 1 };
			for (Made& way : made) way.Record(g, shader, flow, depth.Get(), m, frame);
		}
		gAt = "the GPU's work"; g.Run(); gAt = "the comparison";
		Half2 half = Reduce(now);
		if (valid && frame > 24 && !(frame & 1))
		{
			const uint8_t* m = nullptr; OK(down->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint8_t**>(&m))));
			for (uint32_t y = 0; y < H; ++y) for (uint32_t x = 0; x < W; ++x)
			{
				const auto* t = reinterpret_cast<const uint16_t*>(m + size_t(y) * back + x * 8); found[size_t(y) * W + x] = { Half(t[0]), Half(t[1]) };
				double cx = 0, cy = 0; // of the texel's middle, which lies between four pixels
				const double z = half.near_[size_t(y) * W + x]; double sx = 0, sy = 0;
				for (int k = 0; k < 4; ++k) { truth::CameraMotion(now.camera, x * 2 + (k & 1), y * 2 + (k >> 1), z, sx, sy); cx += sx / 4; cy += sy / 4; }
				camera[size_t(y) * W + x] = { float(cx), float(cy) };
			}
			down->Unmap(0, nullptr);
			for (Made& way : made) way.Read();
			const Pair pair{ &half, &before, &found, &camera, &now };
			for (Way& way : ways)
			{
				Field out(W * H);
				truth::InRows(H, [&](uint32_t y) { for (uint32_t x = 0; x < W; ++x) out[size_t(y) * W + x] = way.pick(pair, int(x), int(y)); });
				for (uint32_t y = 0; y < kHeight; y += 2) for (uint32_t x = 0; x < kWidth; x += 2)
				{
					const size_t at = size_t(y) * kWidth + x; if (now.region[at] >= truth::kRegions) continue;
					const V v = out[size_t(y / 2) * W + x / 2]; const double tx = now.MotionX(at), ty = now.MotionY(at);
					way.t[now.region[at]].Add(std::hypot(v.x - tx, v.y - ty), std::hypot(tx, ty));
				}
			}
		}
		before = std::move(half);
	}
	for (const Way& way : ways) Show(way.name.c_str(), way.t);
	gAt = "the end";
	return 0;
}
