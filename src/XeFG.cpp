#include "XeFG.h"
#include "InterpolationTimePolicy.h"
#include "XeFGLoaderPolicy.h"
#include "Log.h"
#include "Util.h"
#include "MfgPort/FallbackFlowScalePolicy.h"
#include "MfgPort/Cuda/cuda_route.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <array>
#include <vector>

namespace
{
	using PfnCreateContext = xefgd_result_t(*)(ID3D12Device*, xefgd_handle_t*);
	using PfnInit = xefgd_result_t(*)(xefgd_handle_t, const xefgd_init_params_t*);
	using PfnExecute = xefgd_result_t(*)(xefgd_handle_t, ID3D12GraphicsCommandList*, const xefgd_exec_params_t*);
	using PfnDestroy = xefgd_result_t(*)(xefgd_handle_t);
	using PfnSetLoggingCallback = xefgd_result_t(*)(xefgd_handle_t, uint32_t, xefgd_log_callback_t, void*);
	using PfnSettingsInstance = uint8_t * (*) ();

	struct SettingsLayout;

	struct Api
	{
		PfnCreateContext createContext = nullptr;
		PfnInit init = nullptr;
		PfnExecute execute = nullptr;
		PfnDestroy destroy = nullptr;
		PfnSetLoggingCallback setLoggingCallback = nullptr;
		PfnSettingsInstance settingsInstance = nullptr;

		HMODULE module = nullptr;

		// XefgSettings singleton
		uint8_t* settings = nullptr;
		const SettingsLayout* layout = nullptr;

		// 22-byte interpolation step calculation inside XeFG::Execute (for DLSSG.InterpolationTime)
		uint8_t* interpolationTimeSite = nullptr;
		bool interpolationTimePatched = false;
		bool residencyPriorityPatched = false;
	} api;

	// XeFG raises the residency priority of every heap it creates and aborts with "Failed to create heap" if that
	// fails. AMD's driver rejects SetResidencyPriority with E_INVALIDARG for small heaps in some game profiles
	// (e.g. Cyberpunk2077.exe). NOPing the trailing `mov r15d, eax` keeps CreateHeap's S_OK (same in 1.3.1 & 1.3.4).
	constexpr const char* ResidencySitePattern =
		"C7 45 ?? 00 00 01 A0 48 8B 4D ?? 48 8B 01 4C 8D 4D ?? 4C 8D 45 ?? BA 01 00 00 00 48 8B 80 70 01 00 00 "
		"FF 15 ?? ?? ?? ?? 44 8B F8";

	struct InterpolationTimeOverride
	{
		const void* outputBasesKey = &None; // matches [r14 + 0x238] (xefgd_exec_params_t::pOutputBases), which can be null
		float step = 0.0f;                  // interpolationTime / (firstFrameIndex + 1)

		static constexpr char None = 0; // no frame has these
	};
	static_assert(offsetof(InterpolationTimeOverride, outputBasesKey) == 0);
	static_assert(offsetof(InterpolationTimeOverride, step) == 8);

	InterpolationTimeOverride gInterpTimeOverride{};
	std::mutex gInterpTimePatchMutex;

	bool PatchInterpolationTime()
	{
		if (api.interpolationTimePatched)
			return true;

		std::lock_guard lock(gInterpTimePatchMutex);
		if (api.interpolationTimePatched)
			return true;
		if (!api.interpolationTimeSite)
			return false;

		constexpr size_t kSiteBytes = 0x16; // 22 bytes

		// Preflight the target code region (committed image page with executable protection and full bounds)
		MEMORY_BASIC_INFORMATION mbi{};
		const auto siteAddr = reinterpret_cast<uintptr_t>(api.interpolationTimeSite);
		const auto validExecProtect = [](DWORD p) noexcept {
			return p == PAGE_EXECUTE_READ || p == PAGE_EXECUTE_WRITECOPY || p == PAGE_EXECUTE_READWRITE;
		};
		if (VirtualQuery(api.interpolationTimeSite, &mbi, sizeof(mbi)) != sizeof(mbi) ||
			mbi.State != MEM_COMMIT || mbi.Type != MEM_IMAGE || !validExecProtect(mbi.Protect) ||
			siteAddr + kSiteBytes > reinterpret_cast<uintptr_t>(mbi.BaseAddress) + mbi.RegionSize)
		{
			Log::Warn("PatchInterpolationTime preflight rejected site (state={:#x}, type={:#x}, protect={:#x})",
				mbi.State, mbi.Type, mbi.Protect);
			return false;
		}

		// Trampoline replays the original 1.0f / (numInterpolatedFrames + 1) computation using an immediate 1.0f
		// (avoiding RIP-relative displacement), then overrides xmm7 if [r14 + 0x238] matches outputBasesKey.
		constexpr uint8_t kHead[] = {
			0xFF, 0xC1,                         // inc ecx
			0x0F, 0x57, 0xC0,                   // xorps xmm0, xmm0
			0xF3, 0x48, 0x0F, 0x2A, 0xC1,       // cvtsi2ss xmm0, rcx
			0xB8, 0x00, 0x00, 0x80, 0x3F,       // mov eax, 0x3f800000 (1.0f)
			0x66, 0x0F, 0x6E, 0xF8,             // movd xmm7, eax
			0xF3, 0x0F, 0x5E, 0xF8,             // divss xmm7, xmm0
			0x48, 0xB8,                         // movabs rax, &gInterpTimeOverride
		};
		constexpr uint8_t kTail[] = {
			0x49, 0x8B, 0x8E, 0x38, 0x02, 0x00, 0x00, // mov rcx, [r14 + 0x238] (params.pOutputBases)
			0x48, 0x3B, 0x08,                         // cmp rcx, [rax]
			0x75, 0x05,                               // jne +5
			0xF3, 0x0F, 0x10, 0x78, 0x08,             // movss xmm7, [rax + 8]
			0xFF, 0x25, 0x00, 0x00, 0x00, 0x00,       // jmp qword ptr [rip + 0]
		};
		constexpr size_t kTrampSize = sizeof(kHead) + sizeof(uint64_t) + sizeof(kTail) + sizeof(uint64_t);
		std::array<uint8_t, kTrampSize> tramp{};
		size_t off = 0;
		memcpy(tramp.data() + off, kHead, sizeof(kHead));
		off += sizeof(kHead);
		const uint64_t overrideAddr = reinterpret_cast<uint64_t>(&gInterpTimeOverride);
		memcpy(tramp.data() + off, &overrideAddr, sizeof(overrideAddr));
		off += sizeof(overrideAddr);
		memcpy(tramp.data() + off, kTail, sizeof(kTail));
		off += sizeof(kTail);
		const uint64_t resumeAddr = reinterpret_cast<uint64_t>(api.interpolationTimeSite + kSiteBytes);
		memcpy(tramp.data() + off, &resumeAddr, sizeof(resumeAddr));

		// W^X allocation: write as RW, then seal as RX and flush instruction cache before publishing the detour.
		void* mem = VirtualAlloc(nullptr, tramp.size(), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
		if (!mem)
			return false;
		memcpy(mem, tramp.data(), tramp.size());
		DWORD trampOldProtect = 0;
		if (!VirtualProtect(mem, tramp.size(), PAGE_EXECUTE_READ, &trampOldProtect) ||
			!FlushInstructionCache(GetCurrentProcess(), mem, tramp.size()))
		{
			VirtualFree(mem, 0, MEM_RELEASE);
			return false;
		}

		std::array<uint8_t, kSiteBytes> detour{};
		detour.fill(0x90);
		constexpr uint8_t kJmpIndirect[6] = { 0xFF, 0x25, 0x00, 0x00, 0x00, 0x00 };
		memcpy(detour.data(), kJmpIndirect, sizeof(kJmpIndirect));
		const uint64_t memAddr = reinterpret_cast<uint64_t>(mem);
		memcpy(detour.data() + sizeof(kJmpIndirect), &memAddr, sizeof(memAddr));

		std::array<uint8_t, kSiteBytes> original{};
		memcpy(original.data(), api.interpolationTimeSite, kSiteBytes);

		DWORD oldProtect = 0;
		if (!VirtualProtect(api.interpolationTimeSite, kSiteBytes, PAGE_EXECUTE_READWRITE, &oldProtect))
		{
			VirtualFree(mem, 0, MEM_RELEASE);
			return false;
		}
		memcpy(api.interpolationTimeSite, detour.data(), detour.size());
		const bool flushed = FlushInstructionCache(GetCurrentProcess(), api.interpolationTimeSite, kSiteBytes) != FALSE;
		// On Wine/Proton, writing a copy-on-write PAGE_EXECUTE_WRITECOPY page privatizes it; restore as RX.
		const DWORD restoreProtect = (oldProtect == PAGE_EXECUTE_WRITECOPY) ? PAGE_EXECUTE_READ : oldProtect;
		DWORD unusedProtect = 0;
		const bool restored = VirtualProtect(api.interpolationTimeSite, kSiteBytes, restoreProtect, &unusedProtect) != FALSE;
		if (!flushed || !restored)
		{
			// Roll back original bytes cleanly if sealing/flushing failed.
			DWORD rollbackOld = 0;
			if (VirtualProtect(api.interpolationTimeSite, kSiteBytes, PAGE_EXECUTE_READWRITE, &rollbackOld))
			{
				memcpy(api.interpolationTimeSite, original.data(), original.size());
				FlushInstructionCache(GetCurrentProcess(), api.interpolationTimeSite, kSiteBytes);
				VirtualProtect(api.interpolationTimeSite, kSiteBytes, restoreProtect, &unusedProtect);
			}
			VirtualFree(mem, 0, MEM_RELEASE);
			return false;
		}

		api.interpolationTimePatched = true;
		Log::Info("Patched XeFG's interpolation time");
		return true;
	}

	// Offsets into the XefgSettings singleton
	struct SettingsLayout
	{
		size_t allowModelOverride; // byte, the library never sets it itself
		size_t modelOverrideSet;   // byte
		size_t modelOverride;      // int32
		size_t sanityFloat;        // float, initialized to 0.7, the scene change threshold
		size_t debugLines;         // uint32, read by the output shaders' constants
		size_t maxFramesSet;       // byte
		size_t maxFrames;          // uint32, only used when above the default of 3
	};

	constexpr SettingsLayout Layout_1_3_1{ 77, 100, 104, 112, 120, 360, 364 };

	// A std::string was added at 64, so most fields moved by 32. The model override flag didn't: it's at 110, 109 is new
	constexpr SettingsLayout Layout_1_3_4{ 110, 132, 136, 144, 152, 392, 396 };

	constexpr const SettingsLayout* Layouts[] = { &Layout_1_3_4, &Layout_1_3_1 };

	struct KnownBuild
	{
		uint32_t timeDateStamp;
		uint32_t sizeOfImage;
		uint32_t createContext, init, execute, destroy, setLoggingCallback, settingsInstance;
		const SettingsLayout* layout;
		const char* version;
	};

	const KnownBuild knownBuilds[] = {
		// libxess_fg.dll 1.3.1 from XeSS SDK 3.0.2
		{ 0x69CB0F4D, 0x015ED000, 0x1853B0, 0x1871C0, 0x185800, 0x1874C0, 0x188060, 0x1A4610, &Layout_1_3_1, "1.3.1.78" },
		// libxess_fg.dll 1.3.4.95 (22,866,056 bytes, SHA-256 752b1491350a2983...); tools/CheckXeFgBuild.py checks a file
		// against this row, and against everything else this dll relies on
		{ 0x6A95ED0F, 0x015D7000, 0x1856A0, 0x1874B0, 0x185AF0, 0x1877B0, 0x188350, 0x1A4EA0, &Layout_1_3_4, "1.3.4.95" },
	};

	// Builds other than the known ones are scanned for, only accepted when the struct layouts are likely unchanged
	constexpr uint16_t CompatibleMajor = 1;
	constexpr uint16_t CompatibleMinor = 3;

	struct Range
	{
		const uint8_t* begin;
		const uint8_t* end;
	};

	struct Image
	{
		const uint8_t* base;
		const IMAGE_NT_HEADERS64* nt;
		Range text;
		std::vector<Range> data; // readable, non executable sections
	};

	Image ParseImage(HMODULE module)
	{
		Image image{};
		image.base = reinterpret_cast<const uint8_t*>(module);
		image.nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(
			image.base + reinterpret_cast<const IMAGE_DOS_HEADER*>(image.base)->e_lfanew);

		auto section = IMAGE_FIRST_SECTION(image.nt);

		for (WORD i = 0; i < image.nt->FileHeader.NumberOfSections; i++, section++)
		{
			Range range{ image.base + section->VirtualAddress,
						  image.base + section->VirtualAddress + section->Misc.VirtualSize };

			if (section->Characteristics & IMAGE_SCN_MEM_EXECUTE)
			{
				if (!image.text.begin)
					image.text = range;
			}
			else if ((section->Characteristics & IMAGE_SCN_MEM_READ) &&
				(section->Characteristics & IMAGE_SCN_CNT_INITIALIZED_DATA))
			{
				image.data.push_back(range);
			}
		}

		return image;
	}

	// IDA style pattern, "48 8B ?? 18"
	std::vector<const uint8_t*> FindPattern(Range range, const char* pattern)
	{
		std::vector<int> bytes;

		for (const char* c = pattern; *c;)
		{
			if (*c == ' ')
			{
				c++;
			}
			else if (*c == '?')
			{
				bytes.push_back(-1);
				c += c[1] == '?' ? 2 : 1;
			}
			else
			{
				bytes.push_back(static_cast<int>(strtoul(c, nullptr, 16)));
				c += 2;
			}
		}

		std::vector<const uint8_t*> hits;

		if (!range.begin || !range.end || range.end <= range.begin || bytes.empty())
			return hits;
		for (const uint8_t* p = range.begin; static_cast<size_t>(range.end - p) >= bytes.size(); p++)
		{
			size_t i = 0;
			while (i < bytes.size() && (bytes[i] < 0 || p[i] == bytes[i]))
				i++;

			if (i == bytes.size())
				hits.push_back(p);
		}

		return hits;
	}

	// Start of the function containing address, from the image's .pdata. Chained unwind entries (a function's cold
	// parts) are followed back to the primary one
	const uint8_t* FunctionStart(const uint8_t* address)
	{
		DWORD64 imageBase = 0;
		auto function = RtlLookupFunctionEntry(reinterpret_cast<DWORD64>(address), &imageBase, nullptr);

		while (function)
		{
			auto unwind = reinterpret_cast<const uint8_t*>(imageBase + function->UnwindData);

			if (((unwind[0] >> 3) & UNW_FLAG_CHAININFO) == 0)
				return reinterpret_cast<const uint8_t*>(imageBase + function->BeginAddress);

			uint8_t codeCount = unwind[2];
			function = reinterpret_cast<PRUNTIME_FUNCTION>(const_cast<uint8_t*>(unwind) + 4 + ((codeCount + 1) & ~1) * 2);
		}

		return nullptr;
	}

	// Functions with a RIP relative reference to the NUL terminated string text
	std::vector<const uint8_t*> FunctionsReferencing(const Image& image, const char* text)
	{
		std::vector<const uint8_t*> functions;
		const size_t size = strlen(text) + 1;

		for (const Range& range : image.data)
		{
			for (const uint8_t* string = range.begin; string + size <= range.end; string++)
			{
				if (memcmp(string, text, size) != 0)
					continue;

				// A disp32 that ends its instruction
				for (const uint8_t* p = image.text.begin; p + 4 <= image.text.end; p++)
				{
					int32_t displacement;
					memcpy(&displacement, p, 4);

					if (p + 4 + displacement != string)
						continue;

					const uint8_t* function = FunctionStart(p);

					if (function && std::ranges::find(functions, function) == functions.end())
						functions.push_back(function);
				}
			}
		}

		return functions;
	}

	const uint8_t* UniqueFunctionByPattern(const Image& image, const char* pattern)
	{
		auto hits = FindPattern(image.text, pattern);
		return hits.size() == 1 ? FunctionStart(hits[0]) : nullptr;
	}

	template <class T> T As(const uint8_t* address) { return reinterpret_cast<T>(const_cast<uint8_t*>(address)); }

	// The hidden C API lives in one translation unit, so functions that need disambiguation are picked relative to
	// CreateContext
	void Scan(const Image& image)
	{
		auto create = FunctionsReferencing(image, "phContext is null.");

		if (create.size() != 1)
			return;

		const uint8_t* anchor = create[0];
		api.createContext = As<PfnCreateContext>(anchor);

		auto nearAnchor = [anchor](std::vector<const uint8_t*> functions)
			{
				std::erase_if(functions, [anchor](const uint8_t* f) { return llabs(f - anchor) >= 0x10000; });
				return functions;
			};

		if (auto execute = nearAnchor(FunctionsReferencing(image, "pCommandList is null.")); execute.size() == 1)
			api.execute = As<PfnExecute>(execute[0]);

		// Referenced by xefgD3D12GetInitParams and xefgD3D12Init, the sources are alphabetical so Init comes last
		if (auto init = nearAnchor(FunctionsReferencing(image, "pInitParams is null.")); !init.empty())
			api.init = As<PfnInit>(*std::ranges::max_element(init));

		auto logging = nearAnchor(FunctionsReferencing(image, "Unsupported loggingLevel ({}) value."));
		if (!logging.empty())
		{
			api.setLoggingCallback = As<PfnSetLoggingCallback>(*std::ranges::min_element(
				logging, {}, [anchor](const uint8_t* f) { return llabs(f - anchor); }));
		}

		// vtable->shutdown(); vtable->deleting_dtor(1); free(handle, 0x10)
		api.destroy = As<PfnDestroy>(UniqueFunctionByPattern(
			image, "48 8B 41 18 48 8B CA FF 15 ?? ?? ?? ?? 48 8B CB E8 ?? ?? ?? ?? 48 8B C8 48 85 C0 74 ?? "
			"48 8B 10 48 8B 02 BA 01 00 00 00 FF 15 ?? ?? ?? ?? BA 10 00 00 00 48 8B CB E8"));

		// The settings getter is the magic static that runs XefgSettings' constructor, the only function referencing
		// "Inside libxess_fg.dll". It's called directly or through a jmp thunk:
		//   lea rbx, [singleton]; mov rcx, rbx; call constructor_or_thunk
		auto constructors = FunctionsReferencing(image, "Inside libxess_fg.dll");

		if (constructors.size() != 1)
			return;

		std::vector<const uint8_t*> targets{ constructors[0] };

		for (const uint8_t* p : FindPattern(image.text, "E9 ?? ?? ?? ??"))
		{
			int32_t relative;
			memcpy(&relative, p + 1, 4);

			if (p + 5 + relative == constructors[0])
				targets.push_back(p);
		}

		for (const uint8_t* p : FindPattern(image.text, "48 8D 1D ?? ?? ?? ?? 48 8B CB E8"))
		{
			int32_t relative;
			memcpy(&relative, p + 11, 4);

			if (std::ranges::find(targets, p + 15 + relative) != targets.end())
			{
				api.settingsInstance = As<PfnSettingsInstance>(FunctionStart(p));
				break;
			}
		}
	}

	// Fills library's version, false when there's none
	bool GetVersion(HMODULE module, XeFG::LibraryInfo& library)
	{
		struct Version
		{
			uint16_t major, minor, patch, reserved;
		} version{};

		using PfnGetVersion = int32_t(*)(Version*);
		auto getVersion = reinterpret_cast<PfnGetVersion>(GetProcAddress(module, "xefgSwapChainGetVersion"));

		if (!getVersion || getVersion(&version) != XEFGD_RESULT_SUCCESS)
		{
			Log::Warn("Couldn't get the XeFG version");
			return false;
		}

		Log::Info("XeFG version {}.{}.{}", version.major, version.minor, version.patch);
		library.major = version.major;
		library.minor = version.minor;
		library.patch = version.patch;
		return true;
	}

	const uint8_t* InterpolationSite(const Image& image)
	{
		if (!image.text.begin || image.text.end <= image.text.begin)
			return nullptr;
		auto timeHits = FindPattern(image.text,
			"41 8B 8E 40 02 00 00 44 8B C1 89 4C 24 ?? 41 8B 86 64 02 00 00 85 C0 74 ?? "
			"41 8B 96 60 02 00 00 89 54 24 ?? 44 8D 04 10 44 89 44 24 ?? "
			"FF C1 0F 57 C0 F3 48 0F 2A C1 F3 0F 10 3D ?? ?? ?? ?? F3 0F 5E F8");
		return timeHits.size() == 1 ? timeHits[0] + 0x2d : nullptr;
	}

	XeFG::LibraryInfo library;
	std::mutex gBindMutex;
	std::atomic<HMODULE> gBoundModule{ nullptr };

	// Caller must hold gBindMutex and verify gBoundModule == nullptr before calling.
	bool ResolveInternal(HMODULE module)
	{
		api = {};
		api.module = module;
		library = { ModulePath(module) };

	const bool hasVersion = GetVersion(module, library);
	const Image image = ParseImage(module);
	const KnownBuild* known = nullptr;

	for (const KnownBuild& build : knownBuilds)
	{
		if (build.timeDateStamp == image.nt->FileHeader.TimeDateStamp &&
			build.sizeOfImage == image.nt->OptionalHeader.SizeOfImage)
		{
			known = &build;
		}
	}

	if (known)
	{
		api.createContext = As<PfnCreateContext>(image.base + known->createContext);
		api.init = As<PfnInit>(image.base + known->init);
		api.execute = As<PfnExecute>(image.base + known->execute);
		api.destroy = As<PfnDestroy>(image.base + known->destroy);
		api.setLoggingCallback = As<PfnSetLoggingCallback>(image.base + known->setLoggingCallback);
		api.settingsInstance = As<PfnSettingsInstance>(image.base + known->settingsInstance);
		api.layout = known->layout;
		library.knownBuild = true;
	}
	else
	{
		Log::Info("Unknown libxess_fg.dll build {:08X}, scanning for the API", image.nt->FileHeader.TimeDateStamp);

		if (!hasVersion || library.major != CompatibleMajor || library.minor != CompatibleMinor)
		{
			api = {};
			library = {};
			return false;
		}

		Scan(image);
	}

	// Without the settings there's no multi frame generation, the default model has no multi frame variant.
	// A scanned build gets the first layout whose scene change threshold is where it should be
	if (api.settingsInstance)
	{
		uint8_t* settings = api.settingsInstance();

		for (const SettingsLayout* layout : Layouts)
		{
			float sanity;
			memcpy(&sanity, settings + layout->sanityFloat, sizeof(sanity));

			if ((!api.layout || api.layout == layout) && sanity == 0.7f)
			{
				api.settings = settings;
				api.layout = layout;
				break;
			}
		}
	}

	// Locate the 22-byte interpolation step calculation inside XeFG::Execute for DLSSG.InterpolationTime
	// (OptiScaler FlipMeter TargetFps + VRR fractional timestamps).
	api.interpolationTimeSite = const_cast<uint8_t*>(InterpolationSite(image));

	auto rva = [&image](const void* function)
		{ return function ? static_cast<uint32_t>(static_cast<const uint8_t*>(function) - image.base) : 0; };

	Log::Info("XeFG API ({}): create {:X}, init {:X}, execute {:X}, destroy {:X}, logging {:X}, settings {:X}, time {:X}",
		known ? "known build" : "scanned", rva(api.createContext), rva(api.init), rva(api.execute),
		rva(api.destroy), rva(api.setLoggingCallback), rva(api.settingsInstance), rva(api.interpolationTimeSite));

	if (!api.createContext || !api.init || !api.execute || !api.destroy || !api.settings)
	{
		api = {};
		library = {};
		return false;
	}

	// Log upstream-parity diagnostic toggles once at startup when any is active.
	{
		const auto& parity = GetUpstreamParityFlags();
		static std::once_flag parityLogOnce;
		if (parity.AnyDisabled())
			std::call_once(parityLogOnce, [&] { Log::Info("{}", VulkanPolicy::FormatUpstreamParityLog(parity)); });
	}

	// Patch XeFG's residency priority error check unless explicitly disabled via env.
	{
		const bool disabled = GetUpstreamParityFlags().disableResidencyPatch;
		if (!disabled && !api.residencyPriorityPatched)
		{
			auto residency = FindPattern(image.text, ResidencySitePattern);
			bool patched = false;
			if (residency.size() == 1)
			{
				auto* target = const_cast<uint8_t*>(residency[0] + FallbackFlowScale::kResidencySiteOffset);
				MEMORY_BASIC_INFORMATION mbi{};
				const auto targetAddr = reinterpret_cast<uintptr_t>(target);
				const auto validExec = [](DWORD p) noexcept {
					return p == PAGE_EXECUTE_READ || p == PAGE_EXECUTE_WRITECOPY || p == PAGE_EXECUTE_READWRITE;
				};
				if (VirtualQuery(target, &mbi, sizeof(mbi)) == sizeof(mbi) &&
					mbi.State == MEM_COMMIT && mbi.Type == MEM_IMAGE && validExec(mbi.Protect) &&
					targetAddr + FallbackFlowScale::kResidencyNopOpcode.size() <=
						reinterpret_cast<uintptr_t>(mbi.BaseAddress) + mbi.RegionSize &&
					FallbackFlowScale::ValidateResidencySiteOpcode(target, FallbackFlowScale::kResidencyNopOpcode.size()))
				{
					DWORD oldProtect = 0;
					if (VirtualProtect(target, FallbackFlowScale::kResidencyNopOpcode.size(), PAGE_EXECUTE_READWRITE, &oldProtect))
					{
						memcpy(target, FallbackFlowScale::kResidencyNopOpcode.data(), FallbackFlowScale::kResidencyNopOpcode.size());
						FlushInstructionCache(GetCurrentProcess(), target, FallbackFlowScale::kResidencyNopOpcode.size());
						DWORD ignored = 0;
						VirtualProtect(target, FallbackFlowScale::kResidencyNopOpcode.size(), oldProtect, &ignored);
						patched = true;
						api.residencyPriorityPatched = true;
						Log::Info("Patched XeFG residency priority check (offset {:X})", rva(target));
					}
				}
			}
			if (!patched)
				Log::Warn("Couldn't patch XeFG residency priority check; small heap creation may fail on AMD");
		}
	}

	return true;
	}
} // namespace

const XeFG::LibraryInfo& XeFG::Library() { return library; }

bool XeFG::BindOrMatch(HMODULE module)
{
	std::lock_guard lock(gBindMutex);
	const HMODULE current = gBoundModule.load(std::memory_order_acquire);
	switch (XeFGLoaderPolicy::DecideModuleBind(
		reinterpret_cast<uintptr_t>(current),
		reinterpret_cast<uintptr_t>(module)))
	{
	case XeFGLoaderPolicy::ModuleBindDecision::AlreadyBoundSame:
		return true;
	case XeFGLoaderPolicy::ModuleBindDecision::BindNew:
		if (ResolveInternal(module))
		{
			gBoundModule.store(module, std::memory_order_release);
			return true;
		}
		return false;
	case XeFGLoaderPolicy::ModuleBindDecision::InvalidCandidate:
	case XeFGLoaderPolicy::ModuleBindDecision::RejectConflict:
	default:
		return false;
	}
}

void XeFG::SetMaxInterpolatedFrames(uint32_t maxFrames)
{
	api.settings[api.layout->maxFramesSet] = 1;
	memcpy(api.settings + api.layout->maxFrames, &maxFrames, sizeof(maxFrames));
}

void XeFG::ClearMaxInterpolatedFrames()
{
	if (api.settings && api.layout)
		api.settings[api.layout->maxFramesSet] = 0;
}

void XeFG::OverrideModel(int32_t modelId)
{
	api.settings[api.layout->allowModelOverride] = 1;
	api.settings[api.layout->modelOverrideSet] = 1;
	memcpy(api.settings + api.layout->modelOverride, &modelId, sizeof(modelId));
}

void XeFG::ClearModelOverride()
{
	if (api.settings && api.layout)
		api.settings[api.layout->modelOverrideSet] = 0;
}

int32_t XeFG::ContextModel(xefgd_handle_t handle)
{
	// XefgContext::model, the same in 1.3.1 and 1.3.4.
	constexpr size_t ContextModelOffset = 76;
	if (!handle)
		return 0;

	const uint8_t* context = *reinterpret_cast<uint8_t* const*>(reinterpret_cast<const uint8_t*>(handle) + 8);
	if (!context)
		return 0;

	int32_t model = 0;
	memcpy(&model, context + ContextModelOffset, sizeof(model));
	return model;
}

int32_t XeFG::AutoModel(ID3D12Device* device)
{
	// CreateContext only stores its pick once the device passed XeFG's checks,
	// one of them failing Intel GPUs with driver extensions but without XMX.
	api.settings[api.layout->modelOverrideSet] = 0;

	xefgd_handle_t probe = nullptr;
	api.createContext(device, &probe);

	if (!probe)
		return 0;

	const int32_t model = ContextModel(probe);
	api.destroy(probe);
	return model;
}

void XeFG::SetDebugLines(bool enable)
{
	uint32_t value = enable ? 1 : 0;
	memcpy(api.settings + api.layout->debugLines, &value, sizeof(value));
}

xefgd_result_t XeFG::CreateContext(ID3D12Device* device, xefgd_handle_t* context)
{
	return api.createContext(device, context);
}

void XeFG::SetLoggingCallback(xefgd_handle_t context, xefgd_logging_level_t level, xefgd_log_callback_t callback)
{
	if (api.setLoggingCallback)
		api.setLoggingCallback(context, level, callback, nullptr);
}

xefgd_result_t XeFG::Init(xefgd_handle_t context, const xefgd_init_params_t& params)
{
	xefg_cuda::ScopedXeFgInit initScope;
	return api.init(context, &params);
}

bool XeFG::ImageSupportsInterpolationTime(HMODULE imageBase)
{
	// Inspect the offline mapping only. Reject truncated headers and sections
	// instead of depending on C++ exception handling for invalid memory access.
	const auto base = reinterpret_cast<const uint8_t*>(imageBase);
	auto readable = [base](const uint8_t* address, size_t bytes) {
		while (bytes)
		{
			MEMORY_BASIC_INFORMATION mbi{};
			if (VirtualQuery(address, &mbi, sizeof(mbi)) != sizeof(mbi) ||
				mbi.AllocationBase != base || mbi.State != MEM_COMMIT ||
				(mbi.Protect & (PAGE_GUARD | PAGE_NOACCESS)) ||
				!(mbi.Protect & (PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY |
					PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY)))
				return false;
			const auto offset = reinterpret_cast<uintptr_t>(address) - reinterpret_cast<uintptr_t>(mbi.BaseAddress);
			if (offset >= mbi.RegionSize)
				return false;
			const auto available = mbi.RegionSize - offset;
			if (bytes <= available)
				return true;
			bytes -= available;
			address += available;
		}
		return true;
	};
	if (!base || !readable(base, sizeof(IMAGE_DOS_HEADER)))
		return false;
	const auto dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
	if (dos->e_magic != IMAGE_DOS_SIGNATURE || dos->e_lfanew < static_cast<LONG>(sizeof(*dos)) ||
		dos->e_lfanew > 0x100000 || !readable(base + dos->e_lfanew, sizeof(IMAGE_NT_HEADERS64)))
		return false;
	const auto nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
	const auto& file = nt->FileHeader;
	const auto& opt = nt->OptionalHeader;
	if (nt->Signature != IMAGE_NT_SIGNATURE || file.Machine != IMAGE_FILE_MACHINE_AMD64 ||
		file.SizeOfOptionalHeader != sizeof(IMAGE_OPTIONAL_HEADER64) ||
		opt.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC || opt.SizeOfHeaders > opt.SizeOfImage ||
		!IsKnownBuildHeader(file.TimeDateStamp, opt.SizeOfImage))
		return false;
	const auto table = static_cast<unsigned>(dos->e_lfanew) + static_cast<unsigned>(sizeof(*nt));
	const auto bytes = static_cast<unsigned>(file.NumberOfSections * sizeof(IMAGE_SECTION_HEADER));
	if (!xefg_time::FitsImage(table, bytes, opt.SizeOfHeaders) || !readable(base + table, bytes))
		return false;
	auto section = reinterpret_cast<const IMAGE_SECTION_HEADER*>(base + table);
	for (unsigned i = 0; i < file.NumberOfSections; ++i, ++section)
	{
		if (!(section->Characteristics & IMAGE_SCN_MEM_EXECUTE))
			continue;
		const auto size = section->Misc.VirtualSize;
		const auto start = section->VirtualAddress;
		if (start < opt.SizeOfHeaders || !xefg_time::FitsImage(start, size, opt.SizeOfImage) ||
			!readable(base + start, size))
			return false;
		Image image{};
		image.text = { base + start, base + start + size };
		return InterpolationSite(image) != nullptr;
	}
	return false;
}

bool XeFG::SupportsInterpolationTime() { return Module() != nullptr && api.interpolationTimeSite != nullptr; }

xefgd_result_t XeFG::Execute(xefgd_handle_t context, ID3D12GraphicsCommandList* cmdList,
	const xefgd_exec_params_t& params, float interpolationTime)
{
	const FrameTime time(params, interpolationTime);
	return api.execute(context, cmdList, &params);
}

XeFG::FrameTime::FrameTime(const xefgd_exec_params_t& params, float time)
{
	if (!(time > 0.0f && time < 1.0f) || !PatchInterpolationTime())
		return;
	gInterpTimeOverride.outputBasesKey = params.pOutputBases;
	gInterpTimeOverride.step = time / static_cast<float>(params.firstFrameIndex + 1);
}

XeFG::FrameTime::~FrameTime() { gInterpTimeOverride.outputBasesKey = &InterpolationTimeOverride::None; }

xefgd_result_t XeFG::Destroy(xefgd_handle_t context) { return api.destroy(context); }

HMODULE XeFG::Module() { return gBoundModule.load(std::memory_order_acquire); }

void* XeFG::ExecuteAddress() noexcept { return reinterpret_cast<void*>(api.execute); }

uint32_t XeFG::ExecuteRva() noexcept
{
	if (!api.module || !api.execute)
		return 0u;
	return static_cast<uint32_t>(
		reinterpret_cast<const uint8_t*>(api.execute) - reinterpret_cast<const uint8_t*>(api.module));
}

bool XeFG::IsKnownBuildHeader(uint32_t timeDateStamp, uint32_t sizeOfImage, const char** versionOut) noexcept
{
	for (const KnownBuild& build : knownBuilds)
	{
		if (build.timeDateStamp == timeDateStamp && build.sizeOfImage == sizeOfImage)
		{
			if (versionOut)
				*versionOut = build.version;
			return true;
		}
	}
	return false;
}
