// SPDX-License-Identifier: GPL-3.0-or-later
//
// Super resolution by itself (src/standalone/front/Upscaler.h), the way the scene feed calls it: a picture that is known at every point is drawn
// at the render size with the jitter of each frame, and what comes out is compared with the same picture drawn at the output's size. Included
// by standalone_test.cpp.
//
// XeSS and FSR go through the same if their dlls are there. They are Intel's and AMD's, so this repository has none, and each set is loaded in
// a process of its own (standalone_test sr_xess ...): sr\xess beside the test: libxess.dll; sr\fsr3: amd_fidelityfx_dx12.dll; sr\fsr4 and
// sr\fsr4shaders: amd_fidelityfx_loader_dx12.dll and amd_fidelityfx_upscaler_dx12.dll, the second one with replaced shaders

#include "../../src/standalone/Dx12.h"
#include "../../src/standalone/front/UpscalerDlss.h"
#include "../../src/standalone/front/UpscalerOpenSr.h"
#include "../../src/standalone/front/UpscalerXess.h"

#include <cstdarg>
#include <cstring>
#include <filesystem>
#include <map>

namespace xemfg_standalone
{
std::string gInstead; // why DittoSR does it although another one was asked for
int gMade = 0;        // upscalers
void FrontLog(const char* format, ...) noexcept // the standalone's own is in its dll
{
	va_list list;
	va_start(list, format);
	char text[512];
	std::vsnprintf(text, sizeof(text), format, list);
	va_end(list);
	std::printf("log: %s\n", text);
	if (std::strstr(text, "instead"))
		gInstead = text;
	if (std::strstr(text, " to "))
		++gMade;
}
} // namespace xemfg_standalone

namespace upscale_checks
{
using xemfg_standalone::Transition;

// Thin lines in every direction, an edge and soft shading. x and y in the output's pixels, 0 to 1 comes out
double Scene(double x, double y)
{
	const double r = std::hypot(x - 170.0, y - 95.0), rings = 0.5 + 0.5 * std::cos(r * r / 190.0);
	const double line = std::fabs(std::fmod(std::fabs(0.31 * x - 0.95 * y), 9.0) - 4.5) < 0.6 ? 1.0 : 0.0;
	const double shade = 0.35 + 0.25 * std::sin(x / 41.0) * std::cos(y / 29.0);
	return x + 0.4 * y < 250.0 ? 0.1 + 0.7 * (r < 80.0 ? rings : shade) : (line > 0.5 ? 0.9 : shade);
}

struct Bench
{
	ComPtr<ID3D12Device> device;
	ComPtr<ID3D12CommandQueue> queue;
	ComPtr<ID3D12CommandAllocator> allocator;
	ComPtr<ID3D12GraphicsCommandList> list;
	ComPtr<ID3D12Fence> fence;
	ComPtr<ID3D12InfoQueue> messages;
	HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
	UINT64 done = 0u;

	~Bench() { CloseHandle(event); }
	bool Open()
	{
		ComPtr<IDXGIFactory4> factory;
		D3D12_COMMAND_QUEUE_DESC q{};
		const bool ok = SUCCEEDED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))) && SUCCEEDED(D3D12CreateDevice(Warp(factory.Get()).Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device))) &&
			SUCCEEDED(device->CreateCommandQueue(&q, IID_PPV_ARGS(&queue))) && SUCCEEDED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator))) &&
			SUCCEEDED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr, IID_PPV_ARGS(&list))) &&
			SUCCEEDED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
		if (ok)
			device.As(&messages);
		return ok;
	}
	bool Run()
	{
		ID3D12CommandList* lists[] = { list.Get() };
		if (FAILED(list->Close()))
			return false;
		queue->ExecuteCommandLists(1, lists);
		queue->Signal(fence.Get(), ++done);
		if (fence->GetCompletedValue() < done && SUCCEEDED(fence->SetEventOnCompletion(done, event)))
			WaitForSingleObject(event, 60000);
		return SUCCEEDED(device->GetDeviceRemovedReason()) && SUCCEEDED(allocator->Reset()) && SUCCEEDED(list->Reset(allocator.Get(), nullptr));
	}
	ComPtr<ID3D12Resource> Make(D3D12_HEAP_TYPE where, UINT w, UINT h, DXGI_FORMAT format, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state, UINT64 bytes = 0u)
	{
		D3D12_HEAP_PROPERTIES heap{};
		heap.Type = where;
		D3D12_RESOURCE_DESC d{};
		d.Dimension = bytes ? D3D12_RESOURCE_DIMENSION_BUFFER : D3D12_RESOURCE_DIMENSION_TEXTURE2D;
		d.Width = bytes ? bytes : w;
		d.Height = bytes ? 1u : h;
		d.DepthOrArraySize = d.MipLevels = 1;
		d.Format = bytes ? DXGI_FORMAT_UNKNOWN : format;
		d.SampleDesc.Count = 1;
		d.Layout = bytes ? D3D12_TEXTURE_LAYOUT_ROW_MAJOR : D3D12_TEXTURE_LAYOUT_UNKNOWN;
		d.Flags = flags;
		ComPtr<ID3D12Resource> r;
		device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, IID_PPV_ARGS(&r));
		return r;
	}
};

struct Result
{
	double upscaled = 0.0, plain = 0.0; // decibels against the picture at the output's size. plain: the last frame, stretched
	bool ran = false;
	double edges = 0.0; // how much a pixel differs from the one beside it, on average
	int made = 0; // upscalers, for all of the frames
	std::string name;
};

struct Which
{
	xemfg_standalone::Sr sr = xemfg_standalone::Sr::Ditto;
	std::wstring folder;
	uint32_t sharpness = 0u;
	DWORD pause = 0u; // ms before the last frame
	xemfg_standalone::SrExtras extras{};
	uint32_t kind = 0u; // of FSR's shaders
	int endAt = 0; // the process ends behind that many frames, as a game does that an upscaler takes down
};

// frames of the scene, which moves by `speed` of the output's pixels a frame. sign: of the jitter that the upscaler is told. changing: every
// eight frames it is drawn with fewer pixels, or with all of them again, into the same textures, as games do it that keep to a frame rate
Result Upscaled(Bench& bench, UINT fullW, UINT fullH, UINT ow, UINT oh, int frames, double speed, double sign, const Which& which = {}, bool changing = false)
{
	Result result;
	UINT rw = fullW, rh = fullH;
	double ratio = static_cast<double>(ow) / rw;
	constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	const auto color = bench.Make(D3D12_HEAP_TYPE_DEFAULT, rw, rh, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
	const auto depth = bench.Make(D3D12_HEAP_TYPE_DEFAULT, rw, rh, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
	const auto motion = bench.Make(D3D12_HEAP_TYPE_DEFAULT, rw, rh, DXGI_FORMAT_R32G32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
	const auto output = bench.Make(D3D12_HEAP_TYPE_DEFAULT, ow, oh, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
	const UINT pitch = (rw * 8u + 255u) & ~255u, out = (ow * 4u + 255u) & ~255u;
	const auto up = bench.Make(D3D12_HEAP_TYPE_UPLOAD, 0, 0, DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, UINT64{ 3u } * pitch * rh);
	const auto back = bench.Make(D3D12_HEAP_TYPE_READBACK, 0, 0, DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, UINT64{ out } * oh);
	if (!color || !depth || !motion || !output || !up || !back)
		return result;
	const UINT full = rh;
	const int before = xemfg_standalone::gMade;
	xemfg_standalone::Upscaler upscaler;
	upscaler.Open(bench.device.Get(), which.folder, which.sr, which.kind, which.sharpness, which.extras);

	const auto halton = [](int i, int base) {
		double f = 1.0, r = 0.0;
		for (; i > 0; i /= base)
			r += (f /= base) * (i % base);
		return r - 0.5;
	};
	std::vector<double> last(static_cast<size_t>(rw) * rh);
	double at = 0.0;
	for (int n = 0; n < frames; ++n)
	{
		const double jx = halton(n % 32 + 1, 2), jy = halton(n % 32 + 1, 3);
		at = speed * n;
		if (n + 1 == frames)
			Sleep(which.pause);
		if (changing)
		{
			rw = n / 8 % 2 ? fullW * 5u / 6u : fullW;
			rh = n / 8 % 2 ? fullH * 5u / 6u : fullH;
			ratio = static_cast<double>(ow) / rw;
		}
		BYTE* bytes = nullptr;
		if (FAILED(up->Map(0, nullptr, reinterpret_cast<void**>(&bytes))))
			return result;
		for (UINT y = 0u; y < rh; ++y)
			for (UINT x = 0u; x < rw; ++x)
			{
				// The jitter moves the picture by that much, so a pixel sees what is as far the other way
				const double v = Scene((x + 0.5 - jx) * ratio - at, (y + 0.5 - jy) * ratio);
				last[static_cast<size_t>(y) * rw + x] = v;
				BYTE* const c = bytes + static_cast<size_t>(y) * pitch + x * 4u;
				c[0] = c[1] = c[2] = static_cast<BYTE>(std::lround(v * 255.0));
				c[3] = 255;
				reinterpret_cast<float*>(bytes + static_cast<size_t>(full + y) * pitch)[x] = 0.5f;
				float* const m = reinterpret_cast<float*>(bytes + static_cast<size_t>(2u * full + y) * pitch) + x * 2u;
				m[0] = static_cast<float>(-speed / ratio); // from here to where it was
				m[1] = 0.0f;
			}
		up->Unmap(0, nullptr);
		ID3D12Resource* const inputs[3] = { color.Get(), depth.Get(), motion.Get() };
		const DXGI_FORMAT formats[3] = { DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32G32_FLOAT };
		D3D12_RESOURCE_BARRIER b[4]{};
		for (UINT i = 0u; i < 3u; ++i)
		{
			D3D12_TEXTURE_COPY_LOCATION to{}, from{};
			to.pResource = inputs[i];
			to.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
			from.pResource = up.Get();
			from.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
			from.PlacedFootprint.Offset = UINT64{ i } * pitch * full;
			from.PlacedFootprint.Footprint = { formats[i], fullW, fullH, 1u, pitch };
			bench.list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
			b[i] = Transition(inputs[i], D3D12_RESOURCE_STATE_COPY_DEST, i == 0u ? D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE : kRead);
		}
		b[3] = Transition(output.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		bench.list->ResourceBarrier(4, b);
		OptiUpscale u{};
		u.size = sizeof(u);
		u.flags = OptiUpscale_AutoExposure | (n == 0 ? OptiUpscale_Reset : 0u);
		u.commandList = bench.list.Get();
		u.color = { color.Get(), static_cast<uint32_t>(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE), fullW, fullH };
		u.depth = { depth.Get(), static_cast<uint32_t>(kRead), fullW, fullH };
		u.motion = { motion.Get(), static_cast<uint32_t>(kRead), fullW, fullH };
		u.output = { output.Get(), static_cast<uint32_t>(D3D12_RESOURCE_STATE_UNORDERED_ACCESS), ow, oh };
		u.renderWidth = rw;
		u.renderHeight = rh;
		u.motionScaleX = u.motionScaleY = 1.0f;
		u.jitterX = static_cast<float>(jx * sign);
		u.jitterY = static_cast<float>(jy * sign);
		u.preExposure = 1.0f;
		u.cameraNear = 0.1f;
		u.cameraFar = 1000.0f;
		u.cameraVerticalFov = 1.0f;
		u.frameTimeMs = 16.7f;
		OptiUpscaleInfo info{};
		info.size = sizeof(info);
		result.ran = upscaler.Upscale(&upscaler, &u, &info) == OptiUpscaleResult_Evaluated;
		result.name = info.upscaler;
		result.made = xemfg_standalone::gMade - before;
		if (!result.ran)
			std::printf("the upscaler says: %s\n", info.why);
		for (auto& t : b)
			std::swap(t.Transition.StateBefore, t.Transition.StateAfter);
		bench.list->ResourceBarrier(4, b);
		if (n + 1 == frames)
		{
			D3D12_TEXTURE_COPY_LOCATION to{}, from{};
			from.pResource = output.Get();
			from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
			to.pResource = back.Get();
			to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
			to.PlacedFootprint.Footprint = { DXGI_FORMAT_R8G8B8A8_UNORM, ow, oh, 1u, out };
			bench.list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
		}
		if (!bench.Run() || !result.ran)
		{
			result.ran = false;
			return result;
		}
		if (n + 1 == which.endAt)
		{
			std::fflush(stdout);
			TerminateProcess(GetCurrentProcess(), 0u);
		}
	}

	BYTE* bytes = nullptr;
	if (FAILED(back->Map(0, nullptr, reinterpret_cast<void**>(&bytes))))
		return result;
	const double jx = halton((frames - 1) % 32 + 1, 2), jy = halton((frames - 1) % 32 + 1, 3);
	const auto stretched = [&](double x, double y) { // linear, with the last frame's jitter taken into account
		const double u = std::clamp(x / ratio - 0.5 + jx, 0.0, rw - 1.0), v = std::clamp(y / ratio - 0.5 + jy, 0.0, rh - 1.0);
		const auto x0 = static_cast<size_t>(u), y0 = static_cast<size_t>(v);
		const size_t x1 = (std::min)(x0 + 1u, size_t{ rw } - 1u), y1 = (std::min)(y0 + 1u, size_t{ rh } - 1u);
		const double fx = u - static_cast<double>(x0), fy = v - static_cast<double>(y0);
		return (last[y0 * rw + x0] * (1.0 - fx) + last[y0 * rw + x1] * fx) * (1.0 - fy) + (last[y1 * rw + x0] * (1.0 - fx) + last[y1 * rw + x1] * fx) * fy;
	};
	double off = 0.0, offPlain = 0.0;
	int count = 0;
	for (UINT y = 12u; y + 12u < oh; ++y)
		for (UINT x = 12u; x + 12u < ow; ++x)
		{
			double want = 0.0; // a pixel is what lies within it
			for (int s = 0; s < 16; ++s)
				want += Scene(x + (s % 4 + 0.5) * 0.25 - at, y + (s / 4 + 0.5) * 0.25) / 16.0;
			const double got = bytes[static_cast<size_t>(y) * out + x * 4u] / 255.0, plain = stretched(x + 0.5, y + 0.5);
			off += (got - want) * (got - want);
			offPlain += (plain - want) * (plain - want);
			result.edges += std::fabs(got - bytes[static_cast<size_t>(y) * out + (x + 1u) * 4u] / 255.0);
			++count;
		}
	back->Unmap(0, nullptr);
	result.edges /= count;
	result.upscaled = 10.0 * std::log10(count / (std::max)(off, 1e-9));
	result.plain = 10.0 * std::log10(count / (std::max)(offPlain, 1e-9));
	return result;
}

// OpenSR's functions, which need a Radeon and NVIDIA's dll
namespace osr
{
struct State
{
	OsrCreateInfo info{};
	OsrFrame frame{};
	std::wstring dlss;
	HANDLE go = CreateEventW(nullptr, TRUE, FALSE, nullptr); // it is made as long as this isn't set
	int32_t make = OSR_OK, run = OSR_OK;
	bool onlyK = false;
	std::atomic<int> made{ 0 }, ended{ 0 }, ran{ 0 };
} state;
int32_t Check(const void* card, const wchar_t* dlss) { return card && dlss ? OSR_OK : OSR_INVALID_ARGUMENT; }
int32_t Create(const OsrCreateInfo* info, void** context)
{
	WaitForSingleObject(state.go, 20000u);
	state.info = *info;
	state.dlss = info->dlss_path;
	if (state.make != OSR_OK)
		return state.make;
	if (state.onlyK && info->preset != OSR_PRESET_K)
		return OSR_INVALID_ARGUMENT;
	++state.made;
	*context = &state;
	return OSR_OK;
}
int32_t Destroy(void*) { return ++state.ended, OSR_OK; }
int32_t Evaluate(void* context, const OsrFrame* frame, void* list)
{
	state.frame = *frame;
	++state.ran;
	return context == &state && list ? state.run : OSR_INVALID_ARGUMENT;
}
int32_t Info(void*, OsrInfo*) { return OSR_OK; }
int32_t Error(char* text, uint32_t size) { return std::snprintf(text, size, "that is why"), OSR_OK; }
} // namespace osr

void OpenSr(Bench& bench)
{
	using namespace xemfg_standalone;
	const OsrApi api{ OSR_ABI_VERSION, &osr::Check, &osr::Create, &osr::Destroy, &osr::Evaluate, &osr::Info, &osr::Error };
	constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	constexpr auto kWrite = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
	const auto texture = [&](UINT w, UINT h, DXGI_FORMAT f, D3D12_RESOURCE_STATES s) { return bench.Make(D3D12_HEAP_TYPE_DEFAULT, w, h, f, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, s); };
	const auto color = texture(192u, 108u, DXGI_FORMAT_R16G16B16A16_FLOAT, kRead), depth = texture(192u, 108u, DXGI_FORMAT_R32_FLOAT, kRead),
		motion = texture(192u, 108u, DXGI_FORMAT_R16G16_FLOAT, kRead), output = texture(288u, 162u, DXGI_FORMAT_R16G16B16A16_FLOAT, kWrite);
	OptiUpscale u{};
	u.size = sizeof(u);
	u.flags = OptiUpscale_InvertedDepth | OptiUpscale_Hdr;
	u.commandList = bench.list.Get();
	u.color = { color.Get(), static_cast<uint32_t>(kRead), 192u, 108u };
	u.depth = { depth.Get(), static_cast<uint32_t>(kRead), 192u, 108u };
	u.motion = { motion.Get(), static_cast<uint32_t>(kRead), 192u, 108u };
	u.output = { output.Get(), static_cast<uint32_t>(kWrite), 288u, 162u };
	u.renderWidth = 192u;
	u.renderHeight = 108u;
	u.motionScaleX = 192.0f;
	u.motionScaleY = -108.0f;
	u.jitterX = 0.25f;
	u.jitterY = -0.125f;
	u.preExposure = 2.0f;
	u.frameTimeMs = 8.0f;
	std::string why;
	const auto& s = osr::state;
	const auto until = [&](SrBackend& b, const auto& what) {
		for (int i = 0; i < 200 && !what(); ++i)
		{
			if (b.Record(u, why) != OptiUpscaleResult_Evaluated || !bench.Run())
				return false;
			Sleep(10);
		}
		return what();
	};
	{
		const auto one = MakeOpenSr(bench.device.Get(), u, api, L"C:\\there\\", 12u, why);
		const bool first = one && one->Record(u, why) == OptiUpscaleResult_Evaluated && bench.Run() && s.ran == 0;
		Check("OpenSR: DittoSR does it until it is made", first && std::strstr(one->Name(), "DittoSR"), one ? one->Name() : why);
		SetEvent(s.go);
		const bool ran = one && until(*one, [&] { return s.ran == 1; });
		Check("OpenSR: made for the picture's sizes, depth, colours and preset", ran && s.info.preset == OSR_PRESET_L && s.info.backend == OSR_BACKEND_D3D12 && s.info.max_render_width == 192u &&
			s.info.max_render_height == 108u && s.info.output_width == 288u && s.info.output_height == 162u && s.dlss == L"C:\\there\\nvngx_dlss.dll" &&
			s.info.flags == (OSR_CREATE_HDR | OSR_CREATE_MV_LOW_RES | OSR_CREATE_DEPTH_INVERTED | OSR_CREATE_AUTO_EXPOSURE), one ? one->Name() : why);
		const OsrFrame& f = s.frame;
		Check("OpenSR: a picture goes to it with its jitter, motion and size, and the first one starts anew", ran && f.flags == OSR_FRAME_RESET && f.render_width == 192u && f.render_height == 108u &&
			f.jitter_x == 0.25f && f.jitter_y == -0.125f && f.mv_scale_x == 192.0f && f.mv_scale_y == -108.0f && f.pre_exposure == 2.0f && f.color.resource == color.Get() &&
			f.depth.resource == depth.Get() && f.motion.resource == motion.Get() && f.output.resource == output.Get() && !f.exposure.resource && f.color.state == static_cast<uint32_t>(kRead) &&
			f.output.state == static_cast<uint32_t>(kWrite));
		const bool second = ran && one->Record(u, why) == OptiUpscaleResult_Evaluated && f.flags == 0u && s.ran == 2;
		OptiUpscale fewer = u;
		fewer.renderWidth = 160u;
		fewer.renderHeight = 90u;
		const bool within = second && one->Fits(fewer);
		fewer.renderWidth = 200u;
		Check("OpenSR: the next one goes on from it, and fewer pixels are no reason for another", within && !one->Fits(fewer));
		osr::state.run = OSR_FAILED;
		Check("OpenSR: a picture that it can't do is DittoSR's", ran && one->Record(u, why) == OptiUpscaleResult_Evaluated && std::strcmp(one->Name(), "DittoSR") == 0 && bench.Run());
		osr::state.run = OSR_OK;
	}
	{
		osr::state.make = OSR_UNSUPPORTED;
		const auto two = MakeOpenSr(bench.device.Get(), u, api, L"", 0u, why);
		const bool told = two && until(*two, [&] { return std::strcmp(two->Name(), "DittoSR") == 0; });
		Check("OpenSR: where it doesn't run DittoSR does it", told && s.info.preset == OSR_PRESET_K && two->Record(u, why) == OptiUpscaleResult_Evaluated && bench.Run());
	}
	{
		// As on an RX 6000, and with an older nvngx_dlss.dll
		osr::state.make = OSR_OK;
		osr::state.onlyK = true;
		const int ran = s.ran;
		const auto three = MakeOpenSr(bench.device.Get(), u, api, L"", 13u, why);
		const bool done = three && until(*three, [&] { return s.ran > ran; });
		Check("OpenSR: K where M can't be made", done && s.info.preset == OSR_PRESET_K && std::strcmp(three->Name(), "DLSS K by OpenSR") == 0, three ? three->Name() : why);
	}
	for (int i = 0; i < 100 && s.ended != s.made; ++i)
		Sleep(10);
	Check("OpenSR: each is ended", s.made == 2 && s.ended == 2, std::to_string(s.made) + " made, " + std::to_string(s.ended) + " ended");
}

// Intel's dll for Direct3D 11 only runs on their graphics cards, so here are functions that write down what they are called with
namespace xess11
{
using namespace xemfg_standalone::xess;
struct State
{
	InitParams11 madeWith{};
	ExecuteParams11 ranWith{};
	float scale[2]{};
	int32_t create = 0, run = 0;
	int made = 0, ended = 0, ran = 0;
} state;
const Handle kOne = reinterpret_cast<Handle>(uintptr_t{ 0x11 });
int32_t VersionOf(Version* v) { return *v = { 2u, 1u, 0u, 0u }, 0; }
int32_t Create(ID3D11Device* device, Handle* made)
{
	if (state.create < 0 || !device)
		return state.create;
	*made = kOne;
	return ++state.made, 1; // a warning, as of an old driver
}
int32_t Init(Handle one, const InitParams11* p) { return state.madeWith = *p, one == kOne ? 0 : -5; }
int32_t Execute(Handle one, const ExecuteParams11* p) { return state.ranWith = *p, ++state.ran, one == kOne ? state.run : -5; }
int32_t Destroy(Handle) { return ++state.ended, 0; }
int32_t Scale(Handle, float x, float y) { return state.scale[0] = x, state.scale[1] = y, 0; }
int32_t InputSize(Handle, const Size* output, int32_t quality, Size* size)
{
	const float share = quality == UltraPerformance ? 1.0f / 3.0f : quality == Performance ? 1.0f / 2.3f : quality == Balanced ? 0.5f : quality == QualityMode ? 1.0f / 1.7f : 1.0f / 1.5f;
	*size = { static_cast<uint32_t>(output->x * share + 0.5f), static_cast<uint32_t>(output->y * share + 0.5f) };
	return 0;
}
} // namespace xess11

void Xess11()
{
	using namespace xemfg_standalone;
	auto& s = xess11::state;
	xess::Api11 api;
	api.version = &xess11::VersionOf;
	api.create = &xess11::Create;
	api.init = &xess11::Init;
	api.execute = &xess11::Execute;
	api.destroy = &xess11::Destroy;
	api.motionScale = &xess11::Scale;
	api.inputSize = &xess11::InputSize;
	const auto at = [](uintptr_t n) { return reinterpret_cast<ID3D11Resource*>(n); };
	auto* const device = reinterpret_cast<ID3D11Device*>(uintptr_t{ 0x1000 }); // none of these is looked into
	const Textures11 t{ at(1u), at(2u), at(3u), at(4u), at(5u) };
	OptiUpscale u{};
	u.size = sizeof(u);
	u.flags = OptiUpscale_InvertedDepth | OptiUpscale_Hdr | OptiUpscale_Reset;
	u.output.width = 384u;
	u.output.height = 216u;
	u.renderWidth = 192u;
	u.renderHeight = 108u;
	u.motionScaleX = 192.0f;
	u.motionScaleY = -108.0f;
	u.jitterX = 0.25f;
	u.jitterY = -0.125f;
	std::string why;
	{
		const auto one = MakeXess11(device, u, true, api, why);
		Check("XeSS in Direct3D 11: made for the picture's sizes, depth, colours and exposure", one && s.madeWith.output.x == 384u && s.madeWith.output.y == 216u &&
			s.madeWith.quality == xess::Balanced && s.madeWith.flags == (xess::InvertedDepth | xess::ExposureTexture) && std::strcmp(one->Name(), "XeSS 2.1.0 in Direct3D 11") == 0, why);
		const auto& p = s.ranWith;
		Check("XeSS in Direct3D 11: a picture goes to it with its jitter, motion and size", one && one->Run(u, t, why) && s.ran == 1 && p.color == t.color && p.depth == t.depth &&
			p.motion == t.motion && p.exposure == t.exposure && !p.responsive && p.output == t.output && p.jitterX == 0.25f && p.jitterY == -0.125f && p.exposureScale == 1.0f &&
			p.reset == 1u && p.width == 192u && p.height == 108u && s.scale[0] == 192.0f && s.scale[1] == -108.0f, why);
		OptiUpscale other = u;
		other.renderWidth = 160u;
		const bool size = one && !one->Fits(other, true);
		other = u;
		other.flags = 0u;
		Check("XeSS in Direct3D 11: another size, colour range or exposure needs another one", size && one->Fits(u, true) && !one->Fits(u, false) && !one->Fits(other, true));
		s.run = -6;
		Check("XeSS in Direct3D 11: it says what went wrong", one && !one->Run(u, t, why) && why.find("xessD3D11Execute gave -6") != std::string::npos, why);
	}
	s.create = -1;
	Check("XeSS in Direct3D 11: other makers' graphics cards don't have it", !MakeXess11(device, u, true, api, why) && why.find("doesn't run on this graphics card") != std::string::npos, why);
	Check("XeSS in Direct3D 11: each is ended", s.made == 1 && s.ended == 1, std::to_string(s.made) + " made, " + std::to_string(s.ended) + " ended");
}

// The sharpening by itself, over light that goes past 1: a bright sky whose color turns, one bright point, a bright flat wall and an edge
void SharpensLight(Bench& bench)
{
	using namespace xemfg_standalone;
	constexpr UINT kWidth = 128u, kHeight = 48u, kPitch = kWidth * 16u;
	static_assert(kPitch % 256u == 0u);
	const auto scene = [](UINT x, UINT y, UINT c) -> float {
		const float turned = static_cast<float>(x) / 63.0f;
		return y >= 32u ? (x < 64u ? 1.0f : 2.0f) : x >= 96u ? 100.0f : x >= 64u ? (x == 80u && y == 16u ? 5.0f : 0.5f) :
			c == 0u ? 12.0f - 9.0f * turned : c == 1u ? 7.0f : 3.0f + 9.0f * turned;
	};
	constexpr auto kWrite = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
	for (const uint32_t strength : { 60u, 100u })
	{
		const std::string name = "super resolution: light that goes past 1 is sharpened at " + std::to_string(strength);
		const auto picture = bench.Make(D3D12_HEAP_TYPE_DEFAULT, kWidth, kHeight, DXGI_FORMAT_R32G32B32A32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
		const auto up = bench.Make(D3D12_HEAP_TYPE_UPLOAD, 0, 0, DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, UINT64{ kPitch } * kHeight);
		const auto back = bench.Make(D3D12_HEAP_TYPE_READBACK, 0, 0, DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, UINT64{ kPitch } * kHeight);
		float* values = nullptr;
		if (!picture || !up || !back || FAILED(up->Map(0, nullptr, reinterpret_cast<void**>(&values))))
		{
			Check(name.c_str(), false, "its textures couldn't be made");
			return;
		}
		for (UINT y = 0u; y < kHeight; ++y)
			for (UINT x = 0u; x < kWidth; ++x)
				for (UINT c = 0u; c < 4u; ++c)
					values[(y * kWidth + x) * 4u + c] = c == 3u ? 0.25f : scene(x, y, c);
		up->Unmap(0, nullptr);
		D3D12_TEXTURE_COPY_LOCATION texture{}, buffer{};
		texture.pResource = picture.Get();
		texture.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
		buffer.pResource = up.Get();
		buffer.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
		buffer.PlacedFootprint.Footprint = { DXGI_FORMAT_R32G32B32A32_FLOAT, kWidth, kHeight, 1u, kPitch };
		bench.list->CopyTextureRegion(&texture, 0, 0, 0, &buffer, nullptr);
		D3D12_RESOURCE_BARRIER b = Transition(picture.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kWrite);
		bench.list->ResourceBarrier(1, &b);
		OptiUpscale u{};
		u.size = sizeof(u);
		u.flags = OptiUpscale_Hdr;
		u.commandList = bench.list.Get();
		u.output = { picture.Get(), static_cast<uint32_t>(kWrite), kWidth, kHeight };
		std::string why;
		const auto sharpener = MakeSharpener(bench.device.Get(), u, why);
		if (sharpener)
			sharpener->Strength(strength / 100.0f);
		const bool recorded = sharpener && sharpener->Record(u, why) == OptiUpscaleResult_Evaluated;
		b = Transition(picture.Get(), kWrite, D3D12_RESOURCE_STATE_COPY_SOURCE);
		bench.list->ResourceBarrier(1, &b);
		buffer.pResource = back.Get();
		bench.list->CopyTextureRegion(&buffer, 0, 0, 0, &texture, nullptr);
		if (!bench.Run() || !recorded || FAILED(back->Map(0, nullptr, reinterpret_cast<void**>(&values))))
		{
			Check(name.c_str(), false, why);
			return;
		}
		double sky = 0.0, wall = 0.0, alpha = 0.0;
		const auto off = [&](UINT from, UINT to) { // from what was there, away from the parts beside it
			double most = 0.0;
			for (UINT y = 4u; y < 28u; ++y)
				for (UINT x = from; x < to; ++x)
					for (UINT c = 0u; c < 3u; ++c)
						most = (std::max)(most, std::fabs(values[(y * kWidth + x) * 4u + c] / static_cast<double>(scene(x, y, c)) - 1.0));
			return most;
		};
		sky = off(4u, 60u);
		wall = off(100u, 124u);
		const double point = values[(16u * kWidth + 80u) * 4u], edge = values[(40u * kWidth + 64u) * 4u] - values[(40u * kWidth + 63u) * 4u];
		for (UINT i = 0u; i < kWidth * kHeight; ++i)
			alpha = (std::max)(alpha, std::fabs(values[i * 4u + 3u] - 0.25));
		back->Unmap(0, nullptr);
		char text[200];
		std::snprintf(text, sizeof(text), "the sky is %.3f %% off, a wall of 100 %.3f %%, a point of 5 is %.2f, an edge of 1 is %.2f", sky * 100.0, wall * 100.0, point, edge);
		Check(name.c_str(), sky < 0.004 && wall < 0.002 && point > 5.5 && point < 8.4 && edge > 1.2 && alpha == 0.0, text);
	}
}

void Messages(Bench& bench)
{
	if (!bench.messages)
	{
		NotRun("super resolution: Direct3D 12 has nothing to say", "the debug layer isn't there");
		return;
	}
	int errors = 0;
	std::string first;
	for (UINT64 i = 0u; i < bench.messages->GetNumStoredMessages(); ++i)
	{
		SIZE_T bytes = 0u;
		bench.messages->GetMessage(i, nullptr, &bytes);
		std::vector<BYTE> storage(bytes);
		auto* const m = reinterpret_cast<D3D12_MESSAGE*>(storage.data());
		if (FAILED(bench.messages->GetMessage(i, m, &bytes)) || m->Severity > D3D12_MESSAGE_SEVERITY_ERROR)
			continue;
		if (errors++ == 0)
			first = m->pDescription;
	}
	Check("super resolution: Direct3D 12 has nothing to say", errors == 0, errors ? std::to_string(errors) + ", the first: " + first : "");
}
std::string Say(const Result& r)
{
	char text[120];
	std::snprintf(text, sizeof(text), "%.1f dB, the last frame stretched has %.1f%s", r.upscaled, r.plain, r.ran ? "" : ", it didn't run");
	return text;
}

// DLSS itself runs on NVIDIA's cards alone. What it is called with can be looked at everywhere: this NGX only writes it down
namespace ngx
{
class Parameters final : public NGXParameter
{
public:
	void Set(const char* name, unsigned long long v) override { numbers[name] = static_cast<double>(v); }
	void Set(const char* name, float v) override { numbers[name] = v; }
	void Set(const char* name, double v) override { numbers[name] = v; }
	void Set(const char* name, unsigned int v) override { numbers[name] = v; }
	void Set(const char* name, int v) override { numbers[name] = v; }
	void Set(const char* name, ID3D11Resource* v) override { objects[name] = v; }
	void Set(const char* name, ID3D12Resource* v) override { objects[name] = v; }
	void Set(const char* name, void* v) override { objects[name] = v; }
	NGXResult Get(const char* name, unsigned long long* v) const override { return Number(name, v); }
	NGXResult Get(const char* name, float* v) const override { return Number(name, v); }
	NGXResult Get(const char* name, double* v) const override { return Number(name, v); }
	NGXResult Get(const char* name, unsigned int* v) const override { return Number(name, v); }
	NGXResult Get(const char* name, int* v) const override { return Number(name, v); }
	NGXResult Get(const char* name, ID3D11Resource** v) const override { return Object(name, v); }
	NGXResult Get(const char* name, ID3D12Resource** v) const override { return Object(name, v); }
	NGXResult Get(const char* name, void** v) const override { return Object(name, v); }
	void Reset() override { numbers.clear(); objects.clear(); }

	std::map<std::string, double> numbers;
	std::map<std::string, void*> objects;

private:
	template <class T> NGXResult Number(const char* name, T* v) const
	{
		const auto it = numbers.find(name);
		return it == numbers.end() ? NGX_FAIL_INVALID_PARAMETER : (*v = static_cast<T>(it->second), NGX_SUCCESS);
	}
	template <class T> NGXResult Object(const char* name, T** v) const
	{
		const auto it = objects.find(name);
		return it == objects.end() ? NGX_FAIL_INVALID_PARAMETER : (*v = static_cast<T*>(it->second), NGX_SUCCESS);
	}
};

struct State
{
	int started = 0, ended = 0, given = 0, taken = 0, made = 0, released = 0, evaluated = 0;
	NGXResult start = NGX_SUCCESS, make = NGX_SUCCESS;
	bool available = true, oldDriver = false;
	std::wstring folder;
	std::map<std::string, double> madeWith, ranWith;
	std::string wrong; // states that a texture wasn't in
} state;

NGXResult Init(const char*, int32_t, const char*, const wchar_t*, ID3D12Device*, uint32_t, const xemfg_standalone::NgxFeatureInfo* info)
{
	++state.started;
	state.folder = info->dlls.count == 1u ? info->dlls.paths[0] : L"";
	return state.start;
}
NGXResult Shutdown(ID3D12Device*) { return ++state.ended, NGX_SUCCESS; }
// By what NVIDIA's guide says: two thirds of the output are the best for quality, and half to all of it can be drawn
NGXResult Sizes(NGXParameter* p)
{
	const uint32_t w = p->GetOr("Width", 0u), h = p->GetOr("Height", 0u);
	p->Set("DLSS.Get.Dynamic.Min.Render.Width", w / 2u);
	p->Set("DLSS.Get.Dynamic.Min.Render.Height", h / 2u);
	p->Set("DLSS.Get.Dynamic.Max.Render.Width", w);
	p->Set("DLSS.Get.Dynamic.Max.Render.Height", h);
	return NGX_SUCCESS;
}
NGXResult Capabilities(NGXParameter** out)
{
	auto* const p = new Parameters;
	p->Set("SuperSampling.Available", state.available ? 1 : 0);
	p->Set("SuperSampling.NeedsUpdatedDriver", state.oldDriver ? 1 : 0);
	p->Set("DLSSOptimalSettingsCallback", reinterpret_cast<void*>(&Sizes));
	++state.given;
	*out = p;
	return NGX_SUCCESS;
}
NGXResult Destroy(NGXParameter* p) { return ++state.taken, delete static_cast<Parameters*>(p), NGX_SUCCESS; }
NGXResult Create(ID3D12GraphicsCommandList* list, uint32_t feature, NGXParameter* p, void** handle)
{
	if (state.make != NGX_SUCCESS)
		return state.make;
	++state.made;
	state.madeWith = static_cast<Parameters*>(p)->numbers;
	*handle = &state;
	return list && feature == 1u ? NGX_SUCCESS : NGX_FAIL_INVALID_PARAMETER;
}
NGXResult Evaluate(ID3D12GraphicsCommandList* list, const void*, const NGXParameter* parameters, void*)
{
	const auto& p = *static_cast<const Parameters*>(parameters);
	++state.evaluated;
	state.ranWith = p.numbers;
	ComPtr<ID3D12DebugCommandList> look;
	list->QueryInterface(IID_PPV_ARGS(&look));
	for (const char* const name : { "Color", "Depth", "MotionVectors", "Output" })
	{
		ID3D12Resource* r = nullptr;
		p.Get(name, &r);
		const bool output = std::strcmp(name, "Output") == 0;
		if (!r || (look && !look->AssertResourceState(r, 0u, static_cast<UINT>(output ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE))))
			state.wrong += std::string(name) + " ";
	}
	return NGX_SUCCESS;
}
NGXResult Release(void*) { return ++state.released, NGX_SUCCESS; }
} // namespace ngx

void Dlss(Bench& bench)
{
	using namespace xemfg_standalone;
	const NgxCalls calls{ &ngx::Init, &ngx::Shutdown, &ngx::Capabilities, &ngx::Destroy, &ngx::Create, &ngx::Evaluate, &ngx::Release };
	constexpr auto kPixel = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
	const auto texture = [&](UINT w, UINT h, DXGI_FORMAT f, D3D12_RESOURCE_STATES s) {
		return bench.Make(D3D12_HEAP_TYPE_DEFAULT, w, h, f, s == kPixel ? D3D12_RESOURCE_FLAG_NONE : D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, s);
	};
	const auto color = texture(192u, 108u, DXGI_FORMAT_R8G8B8A8_UNORM, kPixel), depth = texture(192u, 108u, DXGI_FORMAT_R32_FLOAT, kPixel),
		motion = texture(192u, 108u, DXGI_FORMAT_R16G16_FLOAT, kPixel), output = texture(288u, 162u, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_COPY_SOURCE);
	OptiUpscale u{};
	u.size = sizeof(u);
	u.flags = OptiUpscale_InvertedDepth | OptiUpscale_Reset;
	u.commandList = bench.list.Get();
	u.color = { color.Get(), static_cast<uint32_t>(kPixel), 192u, 108u };
	u.depth = { depth.Get(), static_cast<uint32_t>(kPixel), 192u, 108u };
	u.motion = { motion.Get(), static_cast<uint32_t>(kPixel), 192u, 108u };
	u.output = { output.Get(), static_cast<uint32_t>(D3D12_RESOURCE_STATE_COPY_SOURCE), 288u, 162u };
	u.renderWidth = 192u;
	u.renderHeight = 108u;
	u.motionScaleX = 192.0f;
	u.motionScaleY = -108.0f;
	u.jitterX = 0.25f;
	u.jitterY = -0.125f;
	u.frameTimeMs = 8.0f;
	const auto is = [](const std::map<std::string, double>& in, const char* name, double value) {
		const auto it = in.find(name);
		return it != in.end() && it->second == value;
	};

	std::string why;
	{
		const auto one = MakeDlss(bench.device.Get(), u, calls, L"C:\\there\\", 11u, why);
		const auto& m = ngx::state.madeWith;
		Check("DLSS: made for the picture's sizes, depth, colours and preset", one && is(m, "Width", 192.0) && is(m, "Height", 108.0) && is(m, "OutWidth", 288.0) && is(m, "OutHeight", 162.0) &&
			is(m, "PerfQualityValue", 2.0) && is(m, "DLSS.Feature.Create.Flags", 2.0 + 8.0) && is(m, "DLSS.Hint.Render.Preset.Quality", 11.0) && ngx::state.folder == L"C:\\there\\", why);
		const bool ran = one && one->Record(u, why) == OptiUpscaleResult_Evaluated;
		const auto& r = ngx::state.ranWith;
		Check("DLSS: a picture goes to it with its jitter, motion and size", ran && is(r, "Jitter.Offset.X", 0.25) && is(r, "Jitter.Offset.Y", -0.125) && is(r, "MV.Scale.X", 192.0) &&
			is(r, "MV.Scale.Y", -108.0) && is(r, "Reset", 1.0) && is(r, "DLSS.Render.Subrect.Dimensions.Width", 192.0) && is(r, "DLSS.Render.Subrect.Dimensions.Height", 108.0) &&
			is(r, "FrameTimeDeltaInMsec", 8.0) && is(r, "DLSS.Pre.Exposure", 1.0), why);
		Check("DLSS: the textures are in the states it reads and writes them in", ran && ngx::state.wrong.empty(), "not " + ngx::state.wrong);
		OptiUpscale other = u;
		other.renderWidth = 160u;
		other.renderHeight = 90u;
		const bool fewer = one && one->Fits(other) && one->Record(other, why) == OptiUpscaleResult_Evaluated && is(ngx::state.ranWith, "DLSS.Render.Subrect.Dimensions.Width", 160.0);
		other.renderWidth = 96u;
		other.renderHeight = 54u;
		const bool beyond = one && !one->Fits(other);
		other = u;
		other.flags = OptiUpscale_Hdr;
		Check("DLSS: another size within what it takes keeps it, and others and HDR don't", fewer && beyond && one && !one->Fits(other));
		const auto two = MakeDlss(bench.device.Get(), other, calls, L"C:\\there\\", 0u, why);
		Check("DLSS: HDR without an exposure picture brings its own", two && is(ngx::state.madeWith, "DLSS.Feature.Create.Flags", 1.0 + 2.0 + 64.0) &&
			is(ngx::state.madeWith, "DLSS.Hint.Render.Preset.Quality", 0.0), why);
		Check("DLSS: NGX is started once for two of them", ngx::state.started == 1 && ngx::state.ended == 0, std::to_string(ngx::state.started) + " times");
	}
	const auto fails = [&](const char* expected) {
		why.clear();
		return !MakeDlss(bench.device.Get(), u, calls, L"", 0u, why) && why.find(expected) != std::string::npos;
	};
	ngx::state.available = false;
	bool said = fails("doesn't run on this graphics card");
	ngx::state.oldDriver = true;
	said = said && fails("driver is too old");
	ngx::state.available = true;
	ngx::state.make = NGX_FAIL_FEATURE_NOT_SUPPORTED;
	said = said && fails("0xBAD00001, it doesn't run on this graphics card");
	ngx::state.start = NGX_FAIL_PLATFORM_ERROR;
	said = said && fails("NGX's start gave 0xBAD00002");
	Check("DLSS: it says why it can't be used", said, why);
	const auto& s = ngx::state;
	Check("DLSS: everything that it got is given back", s.given == s.taken && s.made == s.released && s.ended == s.started - 1, std::to_string(s.given) + " and " + std::to_string(s.taken) + ", " +
		std::to_string(s.made) + " and " + std::to_string(s.released) + ", " + std::to_string(s.started) + " and " + std::to_string(s.ended));
	bench.Run(); // the debug layer sees whether the textures were left in the states that they came in

	// A package for OptiScaler's folder "custom": found where it is, started its own way, and given parameters of the standalone's
	static int populated = 0, starts = 0, releases = 0;
	static double ranWithWidth = 0.0;
	NgxPackage package;
	package.init = [](unsigned long long application, const wchar_t* data, ID3D12Device* on, uint32_t, const NgxFeatureInfo* info) -> NGXResult {
		starts += application != 0u && on && data && std::wstring(data) == L"C:\\package\\" && info;
		return NGX_SUCCESS;
	};
	package.populate = [](NGXParameter* p) -> NGXResult { return ++populated, p->Set("DLSSOptimalSettingsCallback", reinterpret_cast<void*>(&ngx::Sizes)), NGX_SUCCESS; };
	package.shutdown = [](ID3D12Device*) -> NGXResult { return NGX_SUCCESS; };
	package.create = [](ID3D12GraphicsCommandList*, uint32_t, NGXParameter* p, void** handle) -> NGXResult {
		return *handle = &populated, p->GetOr("Width", 0u) == 192u && p->GetOr("DLSS.Feature.Create.Flags", 0) == 10 ? NGX_SUCCESS : NGX_FAIL_INVALID_PARAMETER;
	};
	package.evaluate = [](ID3D12GraphicsCommandList*, const void*, const NGXParameter* p, void*) -> NGXResult {
		ID3D12Resource* r = nullptr;
		ranWithWidth = p->Get("Color", &r) == NGX_SUCCESS && r ? p->GetOr("DLSS.Render.Subrect.Dimensions.Width", 0.0f) : 0.0;
		return NGX_SUCCESS;
	};
	package.release = [](void*) -> NGXResult { return ++releases, NGX_SUCCESS; };
	why.clear();
	{
		const auto packed = MakeDlss(bench.device.Get(), u, CallsOf(package), L"C:\\package\\", 0u, why);
		Check("DLSS: a package for OptiScaler runs with the standalone's parameters", packed && packed->Record(u, why) == OptiUpscaleResult_Evaluated && starts == 1 && populated == 1 && ranWithWidth == 192.0, why);
	}
	Check("DLSS: and is given back", releases == 1);
	bench.Run();
	wchar_t temp[MAX_PATH]{};
	GetTempPathW(MAX_PATH, temp);
	const std::wstring sr = std::wstring(temp) + L"XeMFG-SR-test\\";
	for (const wchar_t* const f : { L"", L"custom", L"custom\\another", L"custom\\some-sr", L"custom\\some-sr\\dlss", L"custom\\some-sr\\dlssd" })
		CreateDirectoryW((sr + f).c_str(), nullptr);
	const bool none = FindDlssPackage(sr).empty();
	for (const wchar_t* const f : { L"custom\\some-sr\\dlss\\some_sr_nvngx.dll", L"custom\\some-sr\\dlss\\other.dll", L"custom\\some-sr\\dlssd\\some_rr_nvngx.dll" })
		if (const HANDLE file = CreateFileW((sr + f).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, 0, nullptr); file != INVALID_HANDLE_VALUE)
			CloseHandle(file);
	Check("DLSS: such a package is found in its folder", none && FindDlssPackage(sr) == sr + L"custom\\some-sr\\dlss\\some_sr_nvngx.dll");
}

// src/ChoiceTrial.h: what a game that ended leaves for the next one. Each Trial here stands for a game
void Tried()
{
	using choice_trial::Trial;
	namespace fs = std::filesystem;
	const fs::path folder = fs::path(Folder()) / L"tried";
	std::error_code error;
	fs::remove_all(folder, error);
	fs::create_directories(folder / L"one", error);
	const auto put = [&](const wchar_t* name, const char* text) {
		std::FILE* f = nullptr;
		if (_wfopen_s(&f, (folder / name).c_str(), L"wb") == 0 && f)
		{
			std::fputs(text, f);
			std::fclose(f);
		}
	};
	put(L"a.dll", "1");
	put(L"one\\b.DLL", "22");
	uint64_t ended = 0u;
	const auto run = [](Trial& t, uint64_t choice, uint32_t pictures) {
		t.Begin(choice);
		for (uint32_t i = 0u; i < pictures; ++i)
			t.Ran(choice);
	};
	bool first, worked, refused, last, again, later, other, left;
	{
		Trial t;
		t.Open(folder, ended);
		t.Wanted(5u);
		first = ended == 0u && t.Instead(5u) == 5u;
		run(t, 5u, Trial::kPictures);
		t.Wanted(6u);
		run(t, 6u, Trial::kPictures - 1u); // and there the game ends
	}
	{
		Trial t;
		t.Open(folder, ended);
		t.Wanted(6u);
		refused = ended == 6u && t.Instead(6u) == 5u; // the one that worked
		worked = t.Instead(5u) == 5u;
		t.Wanted(6u); // the menu says the same every second
		refused = refused && t.Instead(6u) == 5u;
	}
	{
		Trial t;
		t.Open(folder, ended);
		t.Wanted(6u);
		last = ended == 0u && t.Instead(6u) == 5u; // still, at every start
		t.Wanted(0u);
		t.Wanted(6u);
		again = t.Instead(6u) == 6u; // the player picked it anew
		run(t, 6u, 3u);
		t.End(); // let go of, as when the player leaves the level
	}
	{
		Trial t;
		t.Open(folder, ended);
		left = ended == 0u && t.Instead(6u) == 6u;
		run(t, 5u, 1u); // has worked: no mark
	}
	{
		Trial t;
		t.Open(folder, ended);
		left = left && ended == 0u;
		run(t, 7u, 1u);
	}
	put(L"a.dll", "333"); // another version
	{
		Trial t;
		t.Open(folder, ended);
		later = ended == 0u && t.Instead(7u) == 7u;
		run(t, 7u, 1u);
	}
	{
		Trial t;
		t.Open(folder / L"not there", ended);
		other = ended == 0u && t.Instead(7u) == 7u;
		run(t, 7u, 99u);
	}
	char text[160];
	std::snprintf(text, sizeof(text), "%d%d%d%d%d%d%d%d", first, worked, refused, last, again, left, later, other);
	Check("a choice that ended a game: the one that worked last comes instead, until it is picked anew or its files change", first && worked && refused && last && again && left && later && other, text);
	const auto round = choice_trial::Record::From("files 12 0\nworked 0 0\nbroken\nworked 200000001 0\ntrying 400000000 1f\nfailed");
	Check("a choice that ended a game: its file is read as it was written, and what is broken in it is left out", round.files == 0x12u && round.worked.size() == 1u && round.failed.empty() &&
		round.trying == 0x400000000u && round.process == 0x1fu && choice_trial::Record::From(round.Text()).Text() == round.Text());
	fs::remove_all(folder, error);
}

void Run()
{
	Bench bench;
	if (!bench.Open())
	{
		Check("super resolution: the bench opens", false);
		return;
	}
	Tried();
	const Result still = Upscaled(bench, 192u, 108u, 384u, 216u, 48, 0.0, 1.0), wrong = Upscaled(bench, 192u, 108u, 384u, 216u, 48, 0.0, -1.0);
	Check("DittoSR: twice the size, standing still", still.ran && still.upscaled > still.plain + 3.0, still.name + ", " + Say(still));
	Check("DittoSR: the jitter is taken the right way round", still.ran && wrong.ran && still.upscaled > wrong.upscaled + 2.0, Say(wrong) + " the other way");
	const Result moving = Upscaled(bench, 192u, 108u, 384u, 216u, 48, 1.7, 1.0), astray = Upscaled(bench, 192u, 108u, 384u, 216u, 48, -1.7, 1.0);
	Check("DittoSR: twice the size, moving", moving.ran && moving.upscaled > moving.plain + 1.0 && astray.upscaled > astray.plain + 1.0, Say(moving) + ". The other way " + Say(astray));
	const Result third = Upscaled(bench, 128u, 72u, 384u, 216u, 64, 0.0, 1.0);
	Check("DittoSR: three times the size", third.ran && third.upscaled > third.plain + 3.0, Say(third));
	const Result native = Upscaled(bench, 384u, 216u, 384u, 216u, 32, 0.0, 1.0);
	Check("DittoSR: the same size, as anti-aliasing", native.ran && native.upscaled > native.plain + 2.0, Say(native));
	const Result changing = Upscaled(bench, 192u, 108u, 384u, 216u, 40, 0.0, 1.0, {}, true); // made again each time, so the picture has eight frames
	Check("DittoSR: the size changes while it runs", changing.ran && changing.upscaled > changing.plain, Say(changing));
	const Result paused = Upscaled(bench, 192u, 108u, 384u, 216u, 48, 0.0, 1.0, { xemfg_standalone::Sr::Ditto, {}, 0u, 600u });
	Check("super resolution: behind a pause it starts anew", paused.ran && paused.upscaled < still.upscaled - 1.0, Say(paused) + ", and " + Say(still) + " without one");
	char text[120];
	const Result sharp = Upscaled(bench, 192u, 108u, 384u, 216u, 48, 0.0, 1.0, { xemfg_standalone::Sr::Ditto, {}, 60u });
	std::snprintf(text, sizeof(text), "edges %.4f, and %.4f without. %.1f dB and %.1f", sharp.edges, still.edges, sharp.upscaled, still.upscaled);
	Check("super resolution: what it makes is sharpened", sharp.ran && sharp.edges > still.edges * 1.03 && sharp.upscaled > still.plain, text);
	SharpensLight(bench);
	// The scene is one flat wall, on which there is no light from anywhere else, and no shade
	xemfg_standalone::SrExtras extras;
	extras.light.on = true;
	extras.light.light = 200;
	const Result lit = Upscaled(bench, 192u, 108u, 384u, 216u, 48, 0.0, 1.0, { xemfg_standalone::Sr::Ditto, {}, 0u, 0u, extras });
	std::snprintf(text, sizeof(text), "%.1f dB, and %.1f without", lit.upscaled, still.upscaled);
	Check("super resolution: with light from surface to surface, a flat wall stays as it is", lit.ran && std::fabs(lit.upscaled - still.upscaled) < 1.0, text);
	extras.light.show = 1;
	const Result shade = Upscaled(bench, 192u, 108u, 384u, 216u, 24, 0.0, 1.0, { xemfg_standalone::Sr::Ditto, {}, 0u, 0u, extras });
	std::snprintf(text, sizeof(text), "edges %.4f, and %.4f in the picture", shade.edges, still.edges);
	Check("super resolution: only its shade is shown, and the wall has none", shade.ran && shade.edges < still.edges * 0.2, text);
	extras.light.show = 0;
	const Result sizes = Upscaled(bench, 192u, 108u, 384u, 216u, 40, 0.0, 1.0, { xemfg_standalone::Sr::Ditto, {}, 0u, 0u, extras }, true);
	Check("super resolution: with it, the size changes while it runs", sizes.ran && std::fabs(sizes.upscaled - changing.upscaled) < 1.0, Say(sizes) + ", and " + Say(changing) + " without");
	Dlss(bench);
	OpenSr(bench);
	Xess11();
	Messages(bench);
}

// XeSS asks for at least a third of the output each way. The standalone's "a third each way" rounds to the nearest pixel, which is a little under it in a
// window whose width isn't a multiple of three: 853 for 2560, where a third is 853.33. What Intel's dll says to that, and that it makes the picture
void ThirdForXess(Bench& bench, const Which& which)
{
	using namespace xemfg_standalone;
	const HMODULE dll = LoadLibraryW((which.folder + L"libxess.dll").c_str());
	const auto create = reinterpret_cast<int32_t (*)(ID3D12Device*, xess::Handle*)>(reinterpret_cast<void*>(dll ? GetProcAddress(dll, "xessD3D12CreateContext") : nullptr));
	const auto destroy = reinterpret_cast<int32_t (*)(xess::Handle)>(reinterpret_cast<void*>(dll ? GetProcAddress(dll, "xessDestroyContext") : nullptr));
	const auto sizes = reinterpret_cast<int32_t (*)(xess::Handle, const xess::Size*, int32_t, xess::Size*, xess::Size*, xess::Size*)>(
		reinterpret_cast<void*>(dll ? GetProcAddress(dll, "xessGetOptimalInputResolution") : nullptr));
	xess::Handle context = nullptr;
	if (!create || !destroy || !sizes || create(bench.device.Get(), &context) < 0)
	{
		Check("XeSS: it says which sizes it takes", false);
		return;
	}
	for (const xess::Size output : { xess::Size{ 2560u, 1440u }, xess::Size{ 1366u, 768u }, xess::Size{ 1600u, 900u }, xess::Size{ 1024u, 576u }, xess::Size{ 1920u, 1080u } })
	{
		xess::Size best{}, least{}, most{};
		const int32_t r = sizes(context, &output, xess::UltraPerformance, &best, &least, &most);
		std::printf("   XeSS, %u x %u at a third: gave %d, best %u x %u, from %u x %u to %u x %u\n", output.x, output.y, r, best.x, best.y, least.x, least.y, most.x, most.y);
	}
	destroy(context);
	for (const auto& [w, h, ow, oh] : { std::array{ 341u, 192u, 1024u, 576u }, std::array{ 342u, 192u, 1024u, 576u }, std::array{ 853u, 480u, 2560u, 1440u } })
	{
		const Result r = Upscaled(bench, w, h, ow, oh, ow > 2000u ? 3 : 40, 0.0, 1.0, which);
		const std::string name = "XeSS: " + std::to_string(w) + " x " + std::to_string(h) + " to " + std::to_string(ow) + " x " + std::to_string(oh);
		Check(name.c_str(), r.ran && r.name.rfind("XeSS", 0) == 0, r.name + ", " + Say(r) + (r.name.rfind("XeSS", 0) == 0 ? "" : ", " + gInstead));
	}
}

// FSR 4 for older Radeons, from the folders of its archive, while AMD's loader has another upscaler already
void FsrFolders(Bench& bench, const std::wstring& folder)
{
	using namespace xemfg_standalone;
	std::string names[2];
	for (const uint32_t kind : { 1u, 2u })
	{
		Which which{ Sr::Fsr, folder };
		which.kind = kind;
		const Result r = Upscaled(bench, 192u, 108u, 384u, 216u, 40, 0.0, 1.0, which);
		names[kind - 1u] = r.name;
		Check(kind == 1u ? "FSR 4 from the folder exact" : "FSR 4 from the folder lossy", r.ran && r.name.rfind("FSR", 0) == 0 && r.upscaled > r.plain + 3.0,
			r.name + ", " + Say(r) + (r.name.rfind("FSR", 0) == 0 ? "" : ", " + gInstead));
	}
	Check("FSR 4: the two folders have different ones", names[0] != names[1], names[0] + " and " + names[1]);
	Which none{ Sr::Fsr, folder + L"none\\" };
	none.kind = 1u;
	const Result r = Upscaled(bench, 192u, 108u, 384u, 216u, 8, 0.0, 1.0, none);
	Check("FSR 4: without its folder DittoSR does it, and why is said", r.ran && r.name.rfind("DittoSR", 0) == 0 && gInstead.find("XeMFG-SR\\exact") != std::string::npos, r.name + ", " + gInstead);
}

// XeSS or FSR, by the dlls in that folder
// end: this is the game before, which ends with it
void Other(const std::string& name, const wchar_t* folder, xemfg_standalone::Sr sr, bool end = false)
{
	const Which which{ sr, Folder() + L"sr\\" + folder + L"\\" };
	const bool xess = sr == xemfg_standalone::Sr::Xess;
	if (GetFileAttributesW((which.folder + (xess ? L"libxess.dll" : L"amd_fidelityfx_dx12.dll")).c_str()) == INVALID_FILE_ATTRIBUTES &&
		GetFileAttributesW((which.folder + (xess ? L"libxess.dll" : L"amd_fidelityfx_loader_dx12.dll")).c_str()) == INVALID_FILE_ATTRIBUTES)
	{
		NotRun(name.c_str(), "its dlls aren't here");
		return;
	}
	Bench bench;
	if (!bench.Open())
	{
		Check((name + ": the bench opens").c_str(), false);
		return;
	}
	if (end) // in the middle of its first pictures
	{
		// CI keeps the folder of the dlls for its next run, and with it what was tried there: a choice that has worked once is never marked again
		DeleteFileW((which.folder + L"XeMFG-tried.txt").c_str());
		Which short_ = which;
		short_.endAt = 5;
		(void)Upscaled(bench, 192u, 108u, 384u, 216u, 40, 0.0, 1.0, short_);
		return;
	}
	const Result behind = Upscaled(bench, 192u, 108u, 384u, 216u, 4, 0.0, 1.0, which);
	const std::string said = xemfg_standalone::gInstead;
	(void)Upscaled(bench, 192u, 108u, 384u, 216u, 2, 0.0, 1.0, { xemfg_standalone::Sr::Ditto, which.folder }); // the player picks DittoSR, and then it again
	xemfg_standalone::gInstead.clear();
	const Result still = Upscaled(bench, 192u, 108u, 384u, 216u, 40, 0.0, 1.0, which);
	if (still.name.rfind(xess ? "XeSS" : "FSR", 0) == 0)
		Check((name + ": a game that ended in its first pictures has DittoSR the next time, until it is picked anew").c_str(),
			behind.ran && behind.name.rfind("DittoSR", 0) == 0 && said.find("ended the last game") != std::string::npos && still.name.find("ended") == std::string::npos, behind.name + ", then " + still.name);
	if (still.name.rfind(xess ? "XeSS" : "FSR", 0) != 0) // DittoSR did it instead
	{
		const std::string& why = xemfg_standalone::gInstead;
		if (why.find("doesn't run on this graphics card") != std::string::npos)
			NotRun(name.c_str(), why);
		else
			Check((name + ": it runs").c_str(), false, why);
		return;
	}
	const Result wrong = Upscaled(bench, 192u, 108u, 384u, 216u, 40, 0.0, -1.0, which);
	Check((name + ": twice the size, standing still").c_str(), still.ran && still.upscaled > still.plain + 1.0, still.name + ", " + Say(still));
	Check((name + ": the jitter is taken the right way round").c_str(), still.ran && wrong.ran && still.upscaled > wrong.upscaled + 1.0, Say(wrong) + " the other way");
	const Result moving = Upscaled(bench, 192u, 108u, 384u, 216u, 40, 1.7, 1.0, which), astray = Upscaled(bench, 192u, 108u, 384u, 216u, 40, -1.7, 1.0, which);
	Check((name + ": twice the size, moving").c_str(), moving.ran && astray.ran && moving.upscaled > moving.plain && astray.upscaled > astray.plain,
		Say(moving) + ". The other way " + Say(astray));
	const Result changing = Upscaled(bench, 192u, 108u, 384u, 216u, 40, 0.0, 1.0, which, true);
	Check((name + ": the size changes while it runs, without making it again").c_str(), changing.ran && changing.upscaled > changing.plain + 1.0 && changing.made <= 2,
		Say(changing) + ", made " + std::to_string(changing.made) + " times");
	if (xess)
		ThirdForXess(bench, which);
	if (std::wcscmp(folder, L"fsr4shaders") == 0)
		FsrFolders(bench, which.folder);
	Messages(bench);
}
} // namespace upscale_checks
