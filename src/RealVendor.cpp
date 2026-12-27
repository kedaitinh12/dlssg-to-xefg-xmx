// Ported from upstream dlssg-to-xefg (src/RealVendor.cpp, GPLv3).
#include "RealVendor.h"
#include "RealVendorPolicy.h"
#include "Log.h"
#include "MfgKernels.h"
#include "Util.h"
#include "XeFG.h"

#include <Windows.h>
#include <dxgi1_6.h>
#include <intrin.h>
#include <wrl/client.h>

#include <array>
#include <atomic>
#include <mutex>

static_assert(RealVendorPolicy::kDp4aModel == MfgKernels::Dp4aModel);

using Microsoft::WRL::ComPtr;

namespace
{
	// vtable slots: IDXGIAdapter::GetDesc 8, IDXGIAdapter1::GetDesc1 10, IDXGIAdapter2::GetDesc2 11,
	// IDXGIAdapter4::GetDesc3 16
	enum Slot : size_t { GetDesc = 8, GetDesc1 = 10, GetDesc2 = 11, GetDesc3 = 16 };

	// What a patched vtable slot held before. Entries are only ever added, readers need no lock.
	struct Original
	{
		void** vtable;
		size_t slot;
		void* function;
	};

	std::array<Original, 64> originals{};
	std::atomic<size_t> originalCount{ 0 };
	std::mutex installMutex;
	// What the thread's Scope shows, VendorId << 16 | DeviceId, for the adapter with this LUID. 0: no Scope
	thread_local uint32_t scopeIds = 0;
	thread_local LUID scopeLuid{};

	bool EnvDisablesRealVendor(const char* name) noexcept
	{
		char setting[16]{};
		const DWORD len = GetEnvironmentVariableA(name, setting, static_cast<DWORD>(sizeof(setting)));
		if (len == 0 || len >= sizeof(setting))
			return false;
		if (setting[0] == '0' && setting[1] == '\0')
			return true;
		auto lower = [](char c) noexcept -> char {
			return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
		};
		auto eq = [&](const char* lit) noexcept -> bool {
			size_t i = 0;
			while (lit[i] != '\0' && setting[i] != '\0')
			{
				if (lower(setting[i]) != lit[i])
					return false;
				++i;
			}
			return lit[i] == '\0' && setting[i] == '\0';
		};
		return eq("off") || eq("false");
	}

	void* OriginalOf(void* adapter, size_t slot) noexcept
	{
		auto vtable = *reinterpret_cast<void***>(adapter);
		const size_t n = originalCount.load(std::memory_order_acquire);
		for (size_t i = 0; i < n; i++)
		{
			if (originals[i].vtable == vtable && originals[i].slot == slot)
				return originals[i].function;
		}
		return nullptr;
	}

	// libxess_fg asks on the thread that creates its context, and so does Intel's extension below its calls: that looks for the first
	// adapter with Intel's VendorId. The game's and OptiScaler's calls, on that thread or others, and XeFG contexts outside an active
	// Scope pass through unchanged.
	bool ForXeFG(void* returnAddress) noexcept
	{
		if (!scopeIds)
			return false;
		if (scopeIds >> 16 == RealVendorPolicy::kIntelVendorId)
			if (const HMODULE extension = GetModuleHandleW(L"igdext64.dll"); extension && CalledFrom(extension, returnAddress))
				return true;
		// AMD's own, for ray reconstruction (rr/RayReconstruction.cpp)
		if (scopeIds >> 16 == RealVendorPolicy::kAmdVendorId)
			for (const wchar_t* const name : { L"amd_fidelityfx_denoiser_dx12.dll", L"amd_fidelityfx_upscaler_dx12_rr.dll", L"amdxcffx64.dll" })
				if (const HMODULE amd = GetModuleHandleW(name); amd && CalledFrom(amd, returnAddress))
					return true;

		HMODULE xefgModule = XeFG::Module();
		if (!xefgModule)
			return false;

		bool viaStack = false;
		HMODULE intervening = nullptr;
		if (!CalledFrom(xefgModule, returnAddress, &viaStack, &intervening))
			return false;
		if (viaStack)
		{
			static std::atomic_flag sLoggedLayered = ATOMIC_FLAG_INIT;
			if (!sLoggedLayered.test_and_set(std::memory_order_acq_rel))
				Log::Info("real_vendor \"state\":\"layered\",\"via\":\"{}\"", ModuleLeafNameAscii(intervening));
		}
		return true;
	}

	template <class Desc, class Adapter>
#if defined(_MSC_VER)
	__declspec(noinline)
#else
	__attribute__((noinline))
#endif
	HRESULT DescribeForXeFG(Adapter* self, Desc* desc, HRESULT(STDMETHODCALLTYPE* original)(Adapter*, Desc*))
	{
		const HRESULT hr = original(self, desc);
		// Another GPU of the machine stays what it is
		if (SUCCEEDED(hr) && desc && desc->AdapterLuid.LowPart == scopeLuid.LowPart && desc->AdapterLuid.HighPart == scopeLuid.HighPart)
		{
			desc->VendorId = scopeIds >> 16;
			// AMD's stays as DXGI has it, XeFG only looks a driver up by it for Intel
			if (desc->VendorId == RealVendorPolicy::kIntelVendorId && (scopeIds & 0xFFFFu))
				desc->DeviceId = scopeIds & 0xFFFFu;
		}
		return hr;
	}

	template <class Desc, class Adapter, size_t SlotIndex>
	HRESULT STDMETHODCALLTYPE Describe(Adapter* self, Desc* desc)
	{
		void* const returnAddress = _ReturnAddress();
		auto original = reinterpret_cast<HRESULT(STDMETHODCALLTYPE*)(Adapter*, Desc*)>(OriginalOf(self, SlotIndex));
		if (!original)
			return E_FAIL;
		if (!desc || !ForXeFG(returnAddress))
			return original(self, desc);
		return DescribeForXeFG(self, desc, original);
	}

	// Hooks the method behind interface pointer object, once per vtable.
	template <class Interface, class Desc, size_t SlotIndex>
	void Patch(IUnknown* adapter)
	{
		ComPtr<Interface> object;
		if (FAILED(adapter->QueryInterface(IID_PPV_ARGS(&object))))
			return;

		auto vtable = *reinterpret_cast<void***>(object.Get());
		const size_t count = originalCount.load(std::memory_order_relaxed);
		if (OriginalOf(object.Get(), SlotIndex) || count >= originals.size())
			return;

		auto hook = reinterpret_cast<void*>(&Describe<Desc, Interface, SlotIndex>);
		if (vtable[SlotIndex] == hook)
			return;

		PinThisModule();
		DWORD protection = 0;
		if (!VirtualProtect(&vtable[SlotIndex], sizeof(void*), PAGE_READWRITE, &protection))
			return;

		originals[count] = { vtable, SlotIndex, vtable[SlotIndex] };
		originalCount.store(count + 1, std::memory_order_release);

		vtable[SlotIndex] = hook;
		DWORD ignored = 0;
		VirtualProtect(&vtable[SlotIndex], sizeof(void*), protection, &ignored);
	}

	void PatchAdapter(IUnknown* adapter)
	{
		Patch<IDXGIAdapter, DXGI_ADAPTER_DESC, GetDesc>(adapter);
		Patch<IDXGIAdapter1, DXGI_ADAPTER_DESC1, GetDesc1>(adapter);
		Patch<IDXGIAdapter2, DXGI_ADAPTER_DESC2, GetDesc2>(adapter);
		Patch<IDXGIAdapter4, DXGI_ADAPTER_DESC3, GetDesc3>(adapter);
	}

	// The adapter objects a caller gets from the device's LUID and from plain enumeration, as XeFG would.
	void Install(ID3D12Device* device)
	{
		std::lock_guard lock(installMutex);
		ComPtr<IDXGIFactory1> factory;

		if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))))
			return;

		ComPtr<IDXGIFactory4> factory4;
		ComPtr<IDXGIAdapter1> adapter;

		if (SUCCEEDED(factory.As(&factory4)) &&
			SUCCEEDED(factory4->EnumAdapterByLuid(device->GetAdapterLuid(), IID_PPV_ARGS(&adapter))))
			PatchAdapter(adapter.Get());

		adapter.Reset();
		for (UINT i = 0; factory->EnumAdapters1(i, &adapter) == S_OK; i++, adapter.Reset())
			PatchAdapter(adapter.Get());

		ComPtr<IDXGIFactory6> factory6;
		if (SUCCEEDED(factory.As(&factory6)))
		{
			adapter.Reset();
			for (UINT i = 0; factory6->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_UNSPECIFIED,
				IID_PPV_ARGS(&adapter)) == S_OK; i++, adapter.Reset())
				PatchAdapter(adapter.Get());
		}
	}
} // namespace

bool RealVendor::IsDisabledByEnv() noexcept
{
	static const bool disabled = EnvDisablesRealVendor("XEFG_REAL_VENDOR") ||
		EnvDisablesRealVendor("DLSSG_TO_XEFG_REAL_VENDOR");
	return disabled;
}

RealVendor::Scope::Scope(ID3D12Device* device, bool enabled, uint32_t ids, uint32_t dxgiVendorId)
{
	if (!enabled || !device || !(ids >> 16))
		return;

	static std::once_flag logged;
	std::call_once(logged, [ids, dxgiVendorId] {
		Log::Info("XeFG is shown the real adapter (VendorId 0x{:04X}, DeviceId 0x{:04X}; DXGI reports VendorId 0x{:04X})",
			ids >> 16, ids & 0xFFFFu, dxgiVendorId & 0xFFFFu);
	});

	Install(device);
	previousIds = scopeIds;
	previousLuid = scopeLuid;
	scopeIds = ids;
	scopeLuid = device->GetAdapterLuid();
	active = true;
}

RealVendor::Scope::~Scope()
{
	if (!active)
		return;
	scopeIds = previousIds;
	scopeLuid = previousLuid;
}
