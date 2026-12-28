// SPDX-License-Identifier: GPL-3.0-or-later
#include "Bridge11.h"

#include "Hooks.h"

#include <dxgi1_6.h>

#include <algorithm>
#include <cstring>

using Microsoft::WRL::ComPtr;

namespace xemfg_standalone
{

bool Bridge11::Start(const LUID* adapter) noexcept
{
	if (device && (!adapter || (adapter->LowPart == luid.LowPart && adapter->HighPart == luid.HighPart)) && SUCCEEDED(device->GetDeviceRemovedReason()))
		return true;
	Close();
	device.Reset();
	context.Reset();
	const auto createFactory = Export<HRESULT(WINAPI*)(UINT, REFIID, void**)>(SystemDll(L"dxgi.dll"), "CreateDXGIFactory2");
	const auto createDevice = Export<PFN_D3D11_CREATE_DEVICE>(SystemDll(L"d3d11.dll"), "D3D11CreateDevice");
	if (!createFactory || !createDevice)
		return false;
	ComPtr<IDXGIFactory4> factory;
	ComPtr<IDXGIFactory6> six;
	ComPtr<IDXGIAdapter1> found;
	HRESULT hr = createFactory(0, IID_PPV_ARGS(&factory));
	if (SUCCEEDED(hr) && adapter)
		hr = factory->EnumAdapterByLuid(*adapter, IID_PPV_ARGS(&found));
	else if (SUCCEEDED(hr) && SUCCEEDED(factory.As(&six)))
		hr = six->EnumAdapterByGpuPreference(0u, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&found));
	else if (SUCCEEDED(hr))
		hr = factory->EnumAdapters1(0u, &found);
	ComPtr<ID3D11DeviceContext> immediate;
	const D3D_FEATURE_LEVEL levels[] = { D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0 };
	if (SUCCEEDED(hr))
		hr = createDevice(found.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, D3D11_CREATE_DEVICE_BGRA_SUPPORT, levels, 2u, D3D11_SDK_VERSION, &device, nullptr, &immediate);
	if (SUCCEEDED(hr))
		hr = immediate.As(&context);
	DXGI_ADAPTER_DESC1 d{};
	if (SUCCEEDED(hr))
		hr = found->GetDesc1(&d);
	if (FAILED(hr))
	{
		FrontLog("the bridge's Direct3D 11 device%s: 0x%08lx", adapter ? " on the game's adapter" : "", static_cast<unsigned long>(hr));
		device.Reset();
		context.Reset();
		return false;
	}
	luid = d.AdapterLuid;
	FrontLog("the bridge: Direct3D 11 on %ls", d.Description);
	return true;
}

bool Bridge11::Open(const Shared& s) noexcept
{
	Close();
	ComPtr<ID3D11Device5> five;
	HRESULT hr = device ? device.As(&five) : E_POINTER;
	for (uint32_t i = 0; SUCCEEDED(hr) && i < kSlots; ++i)
	{
		hr = five->OpenSharedResource1(s.slot[i], IID_PPV_ARGS(&slots[i]));
		if (SUCCEEDED(hr) && s.without[i])
			hr = five->OpenSharedResource1(s.without[i], IID_PPV_ARGS(&without[i]));
	}
	if (SUCCEEDED(hr))
		hr = five->OpenSharedFence(s.readyFence, IID_PPV_ARGS(&ready));
	if (SUCCEEDED(hr))
		hr = five->OpenSharedFence(s.takenFence, IID_PPV_ARGS(&taken));
	if (SUCCEEDED(hr))
		return true;
	FrontLog("the bridge: opening the host's textures: 0x%08lx", static_cast<unsigned long>(hr));
	Close();
	return false;
}

void Bridge11::Close() noexcept
{
	for (auto& t : slots)
		t.Reset();
	for (auto& t : uploads)
		t.Reset();
	for (auto& t : without)
		t.Reset();
	for (auto& t : uploadsWithout)
		t.Reset();
	ready.Reset();
	taken.Reset();
}

void Bridge11::Drawn(uint64_t number, uint32_t ms) const noexcept { WaitForFence(ready.Get(), number, ms); }

static int Trial() noexcept
{
	static const int trial = [] { wchar_t v[8]{}; GetEnvironmentVariableW(L"XEMFG_RACE", v, 8); return _wtoi(v); }();
	return trial;
}

void Bridge11::Give(uint64_t number) noexcept
{
	if (!ready)
		return;
	if (Trial() == 6)
		context->Flush();
	if (Trial() == 5)
	{
		ComPtr<ID3D11Query> q;
		const D3D11_QUERY_DESC qd{ D3D11_QUERY_EVENT, 0u };
		if (SUCCEEDED(device->CreateQuery(&qd, &q)))
		{
			context->End(q.Get());
			context->Flush();
			while (context->GetData(q.Get(), nullptr, 0u, 0u) == S_FALSE)
				Sleep(0);
		}
	}
	context->Signal(ready.Get(), number);
	context->Flush();
}

bool Bridge11::Copy(ID3D11Texture2D* from, uint32_t slot, uint64_t number, const D3D11_BOX* part) noexcept
{
	if (!ready || !from || FAILED(device->GetDeviceRemovedReason()))
		return false;
	if (part)
		context->CopySubresourceRegion(slots[slot].Get(), 0u, 0u, 0u, 0u, from, 0u, part);
	else
		context->CopyResource(slots[slot].Get(), from);
	Give(number);
	return true;
}

bool Bridge11::Write(const void* rows, uint32_t pitch, uint32_t slot, uint64_t number) noexcept
{
	if (!ready || !rows || !Fill(slots[slot].Get(), uploads[slot], rows, pitch))
		return false;
	Give(number);
	return true;
}

bool Bridge11::CopyWithout(ID3D11Texture2D* from, uint32_t slot) noexcept
{
	if (!ready || !from || !without[slot])
		return false;
	context->CopyResource(without[slot].Get(), from);
	return true;
}

bool Bridge11::WriteWithout(const void* rows, uint32_t pitch, uint32_t slot) noexcept
{
	return ready && rows && without[slot] && Fill(without[slot].Get(), uploadsWithout[slot], rows, pitch);
}

bool Bridge11::Fill(ID3D11Texture2D* to, ComPtr<ID3D11Texture2D>& upload, const void* rows, uint32_t pitch) noexcept
{
	D3D11_TEXTURE2D_DESC d{};
	to->GetDesc(&d);
	if (!upload)
	{
		d.Usage = D3D11_USAGE_DYNAMIC;
		d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
		d.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
		d.MiscFlags = 0u;
		if (FAILED(device->CreateTexture2D(&d, nullptr, &upload)))
			return false;
	}
	D3D11_MAPPED_SUBRESOURCE m{};
	if (FAILED(context->Map(upload.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &m)))
		return false;
	// A picture that comes this way has 4 bytes a pixel
	const size_t row = (std::min)({ static_cast<size_t>(d.Width) * 4u, static_cast<size_t>(pitch), static_cast<size_t>(m.RowPitch) });
	for (UINT y = 0; y < d.Height; ++y)
		std::memcpy(static_cast<char*>(m.pData) + static_cast<size_t>(m.RowPitch) * y, static_cast<const char*>(rows) + static_cast<size_t>(pitch) * y, row);
	context->Unmap(upload.Get(), 0u);
	context->CopyResource(to, upload.Get());
	return true;
}

void Bridge11::Look(ID3D11Texture2D* a, ID3D11Texture2D* b, uint32_t slot, uint64_t number) noexcept
{
	ID3D11Texture2D* const of[4] = { a, b, slots[slot].Get(), without[slot].Get() };
	int says[4]{ -1, -1, -1, -1 };
	for (int i = 0; i < 4; ++i)
	{
		if (!of[i])
			continue;
		D3D11_TEXTURE2D_DESC d{};
		of[i]->GetDesc(&d);
		const bool bgr = d.Format == DXGI_FORMAT_B8G8R8A8_UNORM || d.Format == DXGI_FORMAT_B8G8R8A8_TYPELESS || d.Format == DXGI_FORMAT_B8G8R8X8_UNORM;
		d.Width = d.Height = 1u;
		d.Usage = D3D11_USAGE_STAGING;
		d.BindFlags = d.MiscFlags = 0u;
		d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
		ComPtr<ID3D11Texture2D> s;
		if (FAILED(device->CreateTexture2D(&d, nullptr, &s)))
			continue;
		const D3D11_BOX box{ 5u, 5u, 0u, 6u, 6u, 1u };
		context->CopySubresourceRegion(s.Get(), 0u, 0u, 0u, 0u, of[i], 0u, &box);
		D3D11_MAPPED_SUBRESOURCE m{};
		if (FAILED(context->Map(s.Get(), 0u, D3D11_MAP_READ, 0u, &m)))
			continue;
		const auto* const c = static_cast<const uint8_t*>(m.pData);
		const auto bits = [](double v) { const int n = static_cast<int>((v / 0.75 - 16.0) / 32.0 + 0.5); return n < 0 ? 0 : n > 7 ? 7 : n; };
		says[i] = bits(c[bgr ? 2 : 0] - 63.75) | bits(c[1]) << 3 | bits(c[bgr ? 0 : 2]) << 6;
		context->Unmap(s.Get(), 0u);
	}
	if (std::FILE* r = nullptr; _wfopen_s(&r, L"race_front.txt", L"a") == 0 && r)
	{
		std::fprintf(r, "front %llu in %u: %d %d, %d %d, taken %llu\n", static_cast<unsigned long long>(number), slot, says[0], says[1], says[2], says[3], static_cast<unsigned long long>(Taken()));
		std::fclose(r);
	}
	if (says[0] != says[1] || says[2] != says[3] || says[0] != says[2])
		FrontLog("race: picture %llu in slot %u: from the game %d and %d, in the slot %d and %d", static_cast<unsigned long long>(number), slot, says[0], says[1], says[2], says[3]);
}

} // namespace xemfg_standalone
