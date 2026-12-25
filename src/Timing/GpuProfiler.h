#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Zero-stall 16-real-frame D3D12 GPU timestamp ring profiler with WriteBufferImmediate
// completion-stamp verification (v17r56a).

#include "AbPolicy.h"
#include "../Util.h"

#include <d3d12.h>
#include <wrl/client.h>

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace xefg_ab
{

struct CompletedPassSample
{
	const char* name{ nullptr };
	uint32_t frameIndex{ 1u }; // 1-based generated frame index (execIdx + 1)
	double ms{ 0.0 };
};

struct CompletedFrameSample
{
	static constexpr uint32_t kMaxCompletedPasses = kMaxExecsPerRealFrame * kMaxPassesPerExec;

	uint64_t realFrameId{ 0u };
	uint32_t setId{ 0u };
	uint32_t frameCount{ 1u };
	bool counting{ false };
	double realFrameMs{ 0.0 };
	uint32_t genFrameCount{ 0u };
	std::array<double, kMaxExecsPerRealFrame> genFrameMs{};
	uint32_t passCount{ 0u };
	uint32_t passOverflow{ 0u };
	std::array<CompletedPassSample, kMaxCompletedPasses> passes{};
};

class GpuProfiler
{
public:
	using SampleCallback = std::function<void(const CompletedFrameSample&)>;

	GpuProfiler() = default;
	~GpuProfiler();

	GpuProfiler(const GpuProfiler&) = delete;
	GpuProfiler& operator=(const GpuProfiler&) = delete;

	// Initializes query heap and persistently mapped readback buffer. Returns false if unavailable.
	// Passing the actual executing queue is preferred for GetTimestampFrequency; if null, falls back
	// to creating a temporary queue matching cmdListType.
	bool Initialize(ID3D12Device* device, ID3D12CommandQueue* execQueue, D3D12_COMMAND_LIST_TYPE cmdListType) noexcept;
	void Shutdown() noexcept;
	// Retires queryHeap_ and readbackBuf_ via DeferredDestroy::Add after GPU signals complete.
	void ShutdownDeferred(std::vector<std::shared_ptr<DeferredDestroy::FenceSignal>> signals) noexcept;

	bool IsActive() const noexcept { return active_; }
	uint64_t CurrentRealFrameId() const noexcept { return curRealFrameId_; }
	uint64_t StaleCount() const noexcept { return staleCount_; }
	uint64_t PassOverflowCount() const noexcept { return passOverflowTotal_; }

	// Called at frameIndex == 1 (start of a real-frame pair). Harvests the ring slot being reused.
	void BeginRealFrame(uint64_t realFrameId, uint32_t setId, uint32_t frameCount, bool counting,
	                    const SampleCallback& onSample = {}) noexcept;
	void UpdateRealFrameMeta(uint32_t setId, uint32_t frameCount, bool counting) noexcept;

	// Wraps one XeFG::Execute call (execIdx = frameIndex - 1, 0..4).
	void BeginExecute(ID3D12GraphicsCommandList* cmdList, uint32_t execIdx, bool recordPasses) noexcept;
	void BeginPass(ID3D12GraphicsCommandList* cmdList, const char* passName) noexcept;
	void EndPass(ID3D12GraphicsCommandList* cmdList) noexcept;
	void EndExecute(ID3D12GraphicsCommandList* cmdList) noexcept;

	// Wraps outer Evaluate() stage spans (output_real_copy, capture, hud, generated_copy).
	void BeginStage(ID3D12GraphicsCommandList* cmdList, uint32_t execIdx, StageSpan stage) noexcept;
	void EndStage(ID3D12GraphicsCommandList* cmdList, uint32_t execIdx, StageSpan stage) noexcept;
	void EndEvalStages(ID3D12GraphicsCommandList* cmdList, uint32_t execIdx) noexcept;

private:
	struct ExecSlot
	{
		bool recorded{ false };
		bool stamped{ false };
		uint32_t passCount{ 0u };
		uint32_t passOverflow{ 0u };
		std::array<const char*, kMaxPassesPerExec> passNames{};
		std::array<bool, kStageSpansPerExec> stageBegan{};
		std::array<bool, kStageSpansPerExec> stageRecorded{};
	};

	struct RealFrameSlot
	{
		uint64_t realFrameId{ 0u };
		uint32_t setId{ 0u };
		uint32_t frameCount{ 1u };
		bool counting{ false };
		std::array<ExecSlot, kMaxExecsPerRealFrame> execs{};
	};

	void HarvestSlot(uint32_t ringSlot, uint64_t currentRealFrameId, const SampleCallback& onSample) noexcept;

	bool active_{ false };
	bool disabledLogged_{ false };
	bool cmdList2Checked_{ false };
	bool hasWriteBufferImmediate_{ false };
	uint64_t freqHz_{ 0u };
	uint64_t staleCount_{ 0u };
	uint64_t passOverflowTotal_{ 0u };

	void EmitCompletionStamp(ID3D12GraphicsCommandList* cmdList, uint32_t execIdx) noexcept;

	// Rolling 60-real-frame average log
	uint32_t avgCount_{ 0u };
	double avgSumRealMs_{ 0.0 };
	double avgSumGenMs_{ 0.0 };
	uint32_t avgGenCount_{ 0u };
	std::array<double, kStageSpansPerExec> avgSumStageMs_{};

	// Current recording state
	uint64_t curRealFrameId_{ 0u };
	uint32_t curRingSlot_{ 0u };
	uint32_t curExecIdx_{ 0u };
	bool inExecute_{ false };
	bool recordPasses_{ false };
	int32_t activePassIdx_{ -1 };

	Microsoft::WRL::ComPtr<ID3D12QueryHeap> queryHeap_;
	Microsoft::WRL::ComPtr<ID3D12Resource> readbackBuf_;
	uint64_t* rbTimestamps_{ nullptr };
	uint32_t* rbStamps_{ nullptr };
	uint64_t stampBufferOffsetBytes_{ 0u };
	std::array<RealFrameSlot, kRingRealFrames> ring_{};
};

} // namespace xefg_ab
