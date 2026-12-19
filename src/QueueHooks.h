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

	// O0 Queue Probe (env-gated via XEFG_QUEUE_PROBE=1, default off).
	bool IsProbeEnabled() noexcept;
	bool IsProbeCapturing() noexcept;
	// O0b: optional host callback invoked when the host probe window closes.
	using HostProbeSummaryCallbackFn = void (*)(std::string& outTagValidityJson, std::string& outHostReadsDoneLine) noexcept;
	void SetHostProbeSummaryCallback(HostProbeSummaryCallbackFn cb) noexcept;
	bool EnsureProbeInstalled(
		ID3D12Device* device, bool isHost, ID3D12CommandQueue* knownGameQueue = nullptr) noexcept;

	// Called at the start and end of FrameGenerator::Evaluate (or Host XeFG::Execute).
	void OnEvalStart(
		ID3D12GraphicsCommandList* cmdList, ID3D12GraphicsCommandList* unwrappedCmdList,
		uint32_t frameIndex, uint32_t frameCount, bool isHost) noexcept;
	void OnEvalEnd(
		ID3D12GraphicsCommandList* cmdList, uint32_t frameIndex, uint32_t frameCount) noexcept;

	// Called from existing Present hooks (e.g. HostPresentWait).
	void OnPresent(ID3D12CommandQueue* queue) noexcept;

	class ScopedEvalProbe
	{
	public:
		ScopedEvalProbe(
			ID3D12GraphicsCommandList* cmdList, ID3D12GraphicsCommandList* unwrappedCmdList,
			uint32_t frameIndex, uint32_t frameCount, bool isHost, bool active) noexcept
			: m_cmdList(cmdList), m_frameIndex(frameIndex), m_frameCount(frameCount), m_active(active)
		{
			if (m_active)
				OnEvalStart(m_cmdList, unwrappedCmdList, m_frameIndex, m_frameCount, isHost);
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
