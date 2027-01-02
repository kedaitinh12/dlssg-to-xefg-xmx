#pragma once

#include <d3d12.h>
#include <cstdint>
#include <string>

namespace QueueHooks
{
	using ExecuteCommandListsFn = void (STDMETHODCALLTYPE*)(
		ID3D12CommandQueue*, UINT, ID3D12CommandList* const*);

	// Intel DIRECT bridge callback invoked from the unified ExecuteCommandLists hook.
	// Return true if the handler forwarded `orig` itself; return false to let QueueHooks call `orig`.
	using ExecuteBridgeHandlerFn = bool (*)(
		ID3D12CommandQueue* self, UINT numCommandLists, ID3D12CommandList* const* ppCommandLists,
		ExecuteCommandListsFn orig) noexcept;

	// Registers the Intel DIRECT bridge handler and patches ExecuteCommandLists on `queue`'s vtable.
	void SetExecuteBridgeHandler(ExecuteBridgeHandlerFn handler) noexcept;
	bool HookQueueExecuteForBridge(ID3D12CommandQueue* queue) noexcept;

	// Is told of the game's command lists in the order in which the GPU gets them, just before each call goes on (src/hudless/FindHudless.cpp). It stays,
	// whatever else the hook is for, and never submits anything itself. False: queue can't be hooked
	using ExecuteObserverFn = void (*)(ID3D12CommandQueue* queue, UINT count, ID3D12CommandList* const* lists) noexcept;
	bool ObserveExecute(ID3D12CommandQueue* queue, ExecuteObserverFn observer) noexcept;

	// O0 Queue Probe (env-gated via XEFG_QUEUE_PROBE=1, default off).
	bool IsProbeEnabled() noexcept;
	bool IsProbeCapturing() noexcept;

	// O1a D3D12 Queue Overlap (host and DLSS-G routes on by default; Overlap=0 / XEFG_OVERLAP=0 turns both off, Overlap=1 keeps host only,
	// XEFG_OVERLAP_DLSSG=0 turns off only the DLSS-G route).
	bool IsOverlapEnabled(bool isHost = true) noexcept;
	bool IsOverlapRuntimeAvailable(bool isHost, std::string& reason) noexcept;
	bool IsProbeOrOverlapActive(bool isHost = true) noexcept;
	void SetEvalInputsCaptured(ID3D12GraphicsCommandList* cmdList, bool inputsCaptured) noexcept;
	// History reset: skip the early release of the current pair only (stays armed).
	void NotifyOverlapSkipPair() noexcept;
	void NotifyOverlapDisarm(const char* reason) noexcept;
	// P0: OptiScaler provided CaptureList on the DLSS-G path; yield O1a DLSS-G to OptiScaler overlap (Host unaffected).
	void NotifyOptiScalerCaptureList() noexcept;
	// v17r123 teardown rule: waitThread=true only from NVSDK_NGX_D3D12_Shutdown / context destroy;
	// waitThread=false from DllMain / ~LogSession (sets stopEvent and intentionally leaks D3D12 objects).
	void ShutdownOverlap(bool waitThread) noexcept;
	const char* OverlapLatchHint() noexcept;

	// O1b: even frames while the overlap releases the game's queue early (OverlapPacerPolicy.h). Off by default, takes effect at once.
	struct OverlapPacingStatus
	{
		bool active = false;
		std::string reason; // Empty when active
	};
	bool IsOverlapPacingEnabled() noexcept; // OverlapPacing, or XEFG_OVERLAP_PACING over it
	OverlapPacingStatus GetOverlapPacingStatus() noexcept;
	void RetryOverlapNextLaunch() noexcept;

	// O0b: optional host callback invoked when the host probe window closes.
	using HostProbeSummaryCallbackFn = void (*)(std::string& outTagValidityJson, std::string& outHostReadsDoneLine) noexcept;
	void SetHostProbeSummaryCallback(HostProbeSummaryCallbackFn cb) noexcept;
	bool EnsureProbeInstalled(
		ID3D12Device* device, bool isHost, ID3D12CommandQueue* knownGameQueue = nullptr) noexcept;

	// Called at the start and end of FrameGenerator::Evaluate (or Host XeFG::Execute).
	void OnEvalStart(
		ID3D12GraphicsCommandList* cmdList, ID3D12GraphicsCommandList* unwrappedCmdList,
		uint32_t frameIndex, uint32_t frameCount, bool isHost, bool inputsCaptured = false) noexcept;
	void OnEvalEnd(
		ID3D12GraphicsCommandList* cmdList, uint32_t frameIndex, uint32_t frameCount) noexcept;

	// Called from existing Present hooks (e.g. HostPresentWait).
	void OnPresent(ID3D12CommandQueue* queue) noexcept;

	class ScopedEvalProbe
	{
	public:
		ScopedEvalProbe(
			ID3D12GraphicsCommandList* cmdList, ID3D12GraphicsCommandList* unwrappedCmdList,
			uint32_t frameIndex, uint32_t frameCount, bool isHost, bool active,
			bool inputsCaptured = false) noexcept
			: m_cmdList(cmdList), m_frameIndex(frameIndex), m_frameCount(frameCount), m_active(active)
		{
			if (m_active)
				OnEvalStart(m_cmdList, unwrappedCmdList, m_frameIndex, m_frameCount, isHost, inputsCaptured);
		}

		~ScopedEvalProbe()
		{
			if (m_active)
				OnEvalEnd(m_cmdList, m_frameIndex, m_frameCount);
		}

		ScopedEvalProbe(const ScopedEvalProbe&) = delete;
		ScopedEvalProbe& operator=(const ScopedEvalProbe&) = delete;

	private:
		ID3D12GraphicsCommandList* m_cmdList = nullptr;
		uint32_t m_frameIndex = 0;
		uint32_t m_frameCount = 0;
		bool m_active = false;
	};
} // namespace QueueHooks
