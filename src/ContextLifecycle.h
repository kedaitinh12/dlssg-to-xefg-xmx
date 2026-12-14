#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>

// Synchronizes ownership of process-wide D3D12/Vulkan/CUDA bridge state across FrameGenerator::Context
// lifecycles (including deferred destruction after NVSDK_NGX_D3D12_ReleaseFeature -> CreateFeature transitions).
//
// Invariants:
// 1. A new context claims ownership ONLY AFTER XeFG::CreateContext() and XeFG::Init() both succeed.
//    A failed context stays unowned (generation == 0) and never resets an active context's bridge/cache.
// 2. Ownership transfer (Commit) and global teardown (ResetIfOwner / ResetBeforeReplacement) are strictly
//    serialized under the same mutex, preventing a stale context or deferred destructor from resetting a newer owner.
class ContextOwnershipCoordinator
{
public:
	// Claim ownership for a newly initialized context; returns its non-zero generation token.
	// Optional onCommitted runs under the ownership lock immediately after ownership is transferred.
	template <class Fn>
	uint64_t Commit(Fn&& onCommitted) noexcept
	{
		std::lock_guard lock(mutex_);
		const uint64_t gen = ++nextGeneration_;
		activeGeneration_ = gen;
		onCommitted(gen);
		return gen;
	}

	uint64_t Commit() noexcept
	{
		std::lock_guard lock(mutex_);
		activeGeneration_ = ++nextGeneration_;
		return activeGeneration_;
	}

	// Explicitly reset global state before replacing an active context (e.g. settings/format change).
	// Runs `resetGlobal()` ONLY if `generation` is non-zero and still the current active owner.
	template <class ResetFn>
	bool ResetBeforeReplacement(uint64_t generation, ResetFn&& resetGlobal) noexcept
	{
		std::lock_guard lock(mutex_);
		if (generation == 0 || generation != activeGeneration_)
			return false;
		activeGeneration_ = 0;
		resetGlobal();
		return true;
	}

	// Called from Context::~Context(). Runs `resetGlobal()` ONLY if this context is NOT retired-for-replacement
	// AND is still the active owner. Serialized with Commit() so a stale destructor can never reset a newer context.
	template <class ResetFn>
	bool ResetIfOwner(uint64_t generation, bool retiredForReplacement, ResetFn&& resetGlobal) noexcept
	{
		std::lock_guard lock(mutex_);
		if (retiredForReplacement || generation == 0 || generation != activeGeneration_)
			return false;
		activeGeneration_ = 0;
		resetGlobal();
		return true;
	}

	uint64_t ActiveGeneration() const noexcept
	{
		std::lock_guard lock(mutex_);
		return activeGeneration_;
	}

	// For unit tests only.
	void ResetForTests() noexcept
	{
		std::lock_guard lock(mutex_);
		nextGeneration_ = 0;
		activeGeneration_ = 0;
	}

private:
	mutable std::mutex mutex_;
	uint64_t nextGeneration_ = 0;
	uint64_t activeGeneration_ = 0;
};

enum class ContextReuseNetworkPath : uint8_t
{
	XmxPort = 0,
	Cuda = 1,
	Fallback = 2,
	XmxNative = 3,
	Wmma = 4,
	Dp4aPerformance = 5,
};

struct ContextReuseKey
{
	uintptr_t devicePtr = 0;
	uint64_t adapterLuid = 0;
	uint32_t width = 0;
	uint32_t height = 0;
	uint32_t format = 0;
	uint32_t initFlags = 0;
	uint32_t uiMode = 0;
	uint32_t maxFrames = 0;
	int32_t model = 0;
	ContextReuseNetworkPath networkPath = ContextReuseNetworkPath::XmxPort;
	uint64_t bridgeGeneration = 0;
	// The rest of FrameGenerator::Settings that recreates a context: kContextReuseUnjitter, kContextReuseMvEdgeFix
	uint32_t settingFlags = 0;
};

constexpr uint32_t kContextReuseUnjitter = 1u << 0;
constexpr uint32_t kContextReuseMvEdgeFix = 1u << 1;

constexpr uint64_t kParkedContextMaxAgeMs = 10000;

inline bool ContextReuseKeyMatches(const ContextReuseKey& a, const ContextReuseKey& b) noexcept
{
	return a.devicePtr != 0 &&
		a.devicePtr == b.devicePtr &&
		a.adapterLuid == b.adapterLuid &&
		a.width == b.width &&
		a.height == b.height &&
		a.format == b.format &&
		a.initFlags == b.initFlags &&
		a.uiMode == b.uiMode &&
		a.maxFrames == b.maxFrames &&
		a.model == b.model &&
		a.networkPath == b.networkPath &&
		a.bridgeGeneration == b.bridgeGeneration &&
		a.settingFlags == b.settingFlags;
}

inline const char* ContextReuseDropReason(bool shuttingDown, bool deviceRemoved, bool vramGuardActive,
	bool expired, bool resized) noexcept
{
	if (shuttingDown) return "shutdown";
	if (deviceRemoved) return "device_removed";
	if (vramGuardActive) return "vram_guard";
	if (expired) return "expired";
	if (resized) return "resize";
	return "key_mismatch";
}

inline bool ShouldDropParked(uint64_t nowMs, uint64_t parkedAtMs, bool vramGuardActive,
	bool deviceRemoved = false, bool shuttingDown = false, uint64_t maxAgeMs = kParkedContextMaxAgeMs) noexcept
{
	if (shuttingDown || deviceRemoved || vramGuardActive)
		return true;
	const uint64_t elapsed = (nowMs >= parkedAtMs) ? (nowMs - parkedAtMs) : 0;
	return elapsed >= maxAgeMs;
}

struct OverlayUnwrapStats
{
	static void Record(const char* wrapper) noexcept
	{
		Count().fetch_add(1, std::memory_order_relaxed);
		if (wrapper && *wrapper)
			Wrapper().store(wrapper, std::memory_order_relaxed);
	}

	static uint64_t TotalCount() noexcept
	{
		return Count().load(std::memory_order_relaxed);
	}

	static const char* LastWrapper() noexcept
	{
		return TotalCount() > 0 ? Wrapper().load(std::memory_order_relaxed) : "none";
	}

private:
	static std::atomic<uint64_t>& Count() noexcept
	{
		static std::atomic<uint64_t> c{ 0 };
		return c;
	}

	static std::atomic<const char*>& Wrapper() noexcept
	{
		static std::atomic<const char*> w{ "none" };
		return w;
	}
};
