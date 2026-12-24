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
#include "../../src/standalone/front/Upscaler.h"

#include <cstdarg>
#include <cstring>

namespace xemfg_standalone
{
std::string gInstead; // why DittoSR does it although another one was asked for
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
	std::string name;
};

struct Which
{
	xemfg_standalone::Sr sr = xemfg_standalone::Sr::Ditto;
	std::wstring folder;
};

// frames of the scene, which moves by `speed` of the output's pixels a frame. sign: of the jitter that the upscaler is told
Result Upscaled(Bench& bench, UINT rw, UINT rh, UINT ow, UINT oh, int frames, double speed, double sign, const Which& which = {})
{
	Result result;
	const double ratio = static_cast<double>(ow) / rw;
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
	xemfg_standalone::Upscaler upscaler;
	upscaler.Open(bench.device.Get(), which.folder, which.sr);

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
				reinterpret_cast<float*>(bytes + static_cast<size_t>(rh + y) * pitch)[x] = 0.5f;
				float* const m = reinterpret_cast<float*>(bytes + static_cast<size_t>(2u * rh + y) * pitch) + x * 2u;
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
			from.PlacedFootprint.Offset = UINT64{ i } * pitch * rh;
			from.PlacedFootprint.Footprint = { formats[i], rw, rh, 1u, pitch };
			bench.list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
			b[i] = Transition(inputs[i], D3D12_RESOURCE_STATE_COPY_DEST, i == 0u ? D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE : kRead);
		}
		b[3] = Transition(output.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		bench.list->ResourceBarrier(4, b);
		OptiUpscale u{};
		u.size = sizeof(u);
		u.flags = OptiUpscale_AutoExposure | (n == 0 ? OptiUpscale_Reset : 0u);
		u.commandList = bench.list.Get();
		u.color = { color.Get(), static_cast<uint32_t>(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE), rw, rh };
		u.depth = { depth.Get(), static_cast<uint32_t>(kRead), rw, rh };
		u.motion = { motion.Get(), static_cast<uint32_t>(kRead), rw, rh };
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
			++count;
		}
	back->Unmap(0, nullptr);
	result.upscaled = 10.0 * std::log10(count / (std::max)(off, 1e-9));
	result.plain = 10.0 * std::log10(count / (std::max)(offPlain, 1e-9));
	return result;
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

void Run()
{
	Bench bench;
	if (!bench.Open())
	{
		Check("super resolution: the bench opens", false);
		return;
	}
	const Result still = Upscaled(bench, 192u, 108u, 384u, 216u, 48, 0.0, 1.0), wrong = Upscaled(bench, 192u, 108u, 384u, 216u, 48, 0.0, -1.0);
	Check("DittoSR: twice the size, standing still", still.ran && still.upscaled > still.plain + 3.0, still.name + ", " + Say(still));
	Check("DittoSR: the jitter is taken the right way round", still.ran && wrong.ran && still.upscaled > wrong.upscaled + 2.0, Say(wrong) + " the other way");
	const Result moving = Upscaled(bench, 192u, 108u, 384u, 216u, 48, 1.7, 1.0), astray = Upscaled(bench, 192u, 108u, 384u, 216u, 48, -1.7, 1.0);
	Check("DittoSR: twice the size, moving", moving.ran && moving.upscaled > moving.plain + 1.0 && astray.upscaled > astray.plain + 1.0, Say(moving) + ". The other way " + Say(astray));
	const Result third = Upscaled(bench, 128u, 72u, 384u, 216u, 64, 0.0, 1.0);
	Check("DittoSR: three times the size", third.ran && third.upscaled > third.plain + 3.0, Say(third));
	const Result native = Upscaled(bench, 384u, 216u, 384u, 216u, 32, 0.0, 1.0);
	Check("DittoSR: the same size, as anti-aliasing", native.ran && native.upscaled > native.plain + 2.0, Say(native));
	Messages(bench);
}

// XeSS or FSR, by the dlls in that folder
void Other(const std::string& name, const wchar_t* folder, xemfg_standalone::Sr sr)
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
	const Result still = Upscaled(bench, 192u, 108u, 384u, 216u, 40, 0.0, 1.0, which);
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
	Messages(bench);
}
} // namespace upscale_checks
