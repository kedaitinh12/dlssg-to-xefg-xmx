// SPDX-License-Identifier: GPL-3.0-or-later
//
// Zero-stall 16-real-frame D3D12 GPU timestamp ring profiler with WriteBufferImmediate
// completion-stamp verification (v17r56a).

#include "GpuProfiler.h"
#include "../Log.h"

#include <cstring>

namespace xefg_ab
{

using Microsoft::WRL::ComPtr;

GpuProfiler::~GpuProfiler()
{
	Shutdown();
}

bool GpuProfiler::Initialize(ID3D12Device* device, ID3D12CommandQueue* execQueue, D3D12_COMMAND_LIST_TYPE cmdListType) noexcept
{
	if (active_)
		return true;
	if (!device)
		return false;

	if (cmdListType == D3D12_COMMAND_LIST_TYPE_COPY)
	{
		if (!disabledLogged_)
		{
			disabledLogged_ = true;
			Log::Info("GPU profiler disabled: copy command list does not support compute/direct timestamps");
		}
		return false;
	}

	freqHz_ = 0u;
	if (execQueue)
		(void)execQueue->GetTimestampFrequency(&freqHz_);
	if (freqHz_ == 0u)
	{
		D3D12_COMMAND_QUEUE_DESC qd{};
		qd.Type = (cmdListType == D3D12_COMMAND_LIST_TYPE_COMPUTE)
			? D3D12_COMMAND_LIST_TYPE_COMPUTE
			: D3D12_COMMAND_LIST_TYPE_DIRECT;
		ComPtr<ID3D12CommandQueue> tmpQueue;
		if (SUCCEEDED(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&tmpQueue))) && tmpQueue)
			(void)tmpQueue->GetTimestampFrequency(&freqHz_);
	}
	if (freqHz_ == 0u)
	{
		if (!disabledLogged_)
		{
			disabledLogged_ = true;
			Log::Warn("GPU profiler disabled: GetTimestampFrequency returned 0");
		}
		return false;
	}

	D3D12_QUERY_HEAP_DESC qhd{};
	qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
	qhd.Count = kTotalRingQueries;
	if (FAILED(device->CreateQueryHeap(&qhd, IID_PPV_ARGS(&queryHeap_))) || !queryHeap_)
	{
		if (!disabledLogged_)
		{
			disabledLogged_ = true;
			Log::Warn("GPU profiler disabled: CreateQueryHeap(TIMESTAMP, {}) failed", kTotalRingQueries);
		}
		return false;
	}

	stampBufferOffsetBytes_ = uint64_t(kTotalRingQueries) * sizeof(uint64_t);
	const uint64_t totalBytes = stampBufferOffsetBytes_ + uint64_t(kTotalRingStamps) * sizeof(uint32_t);

	D3D12_HEAP_PROPERTIES hp{};
	hp.Type = D3D12_HEAP_TYPE_READBACK;
	D3D12_RESOURCE_DESC rd{};
	rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
	rd.Width = totalBytes;
	rd.Height = 1u;
	rd.DepthOrArraySize = 1u;
	rd.MipLevels = 1u;
	rd.SampleDesc.Count = 1u;
	rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
	if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
	                                           D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
	                                           IID_PPV_ARGS(&readbackBuf_))) || !readbackBuf_)
	{
		queryHeap_.Reset();
		if (!disabledLogged_)
		{
			disabledLogged_ = true;
			Log::Warn("GPU profiler disabled: readback buffer allocation failed");
		}
		return false;
	}

	void* mapped = nullptr;
	if (FAILED(readbackBuf_->Map(0, nullptr, &mapped)) || !mapped)
	{
		readbackBuf_.Reset();
		queryHeap_.Reset();
		return false;
	}
	std::memset(mapped, 0, static_cast<size_t>(totalBytes));
	rbTimestamps_ = static_cast<uint64_t*>(mapped);
	rbStamps_ = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(mapped) + stampBufferOffsetBytes_);

	for (auto& slot : ring_)
		slot = {};
	staleCount_ = 0u;
	passOverflowTotal_ = 0u;
	avgCount_ = 0u;
	avgSumRealMs_ = 0.0;
	avgSumGenMs_ = 0.0;
	avgGenCount_ = 0u;
	avgSumStageMs_ = {};
	cmdList2Checked_ = false;
	hasWriteBufferImmediate_ = false;
	active_ = true;
	Log::Info("GPU profiler active: {} real-frame ring ({} timestamp queries, freq={} Hz)",
		kRingRealFrames, kTotalRingQueries, freqHz_);
	return true;
}

void GpuProfiler::Shutdown() noexcept
{
	if (readbackBuf_ && rbTimestamps_)
	{
		readbackBuf_->Unmap(0, nullptr);
		rbTimestamps_ = nullptr;
		rbStamps_ = nullptr;
	}
	readbackBuf_.Reset();
	queryHeap_.Reset();
	active_ = false;
	inExecute_ = false;
	activePassIdx_ = -1;
}

void GpuProfiler::ShutdownDeferred(std::vector<std::shared_ptr<DeferredDestroy::FenceSignal>> signals) noexcept
{
	if (readbackBuf_ && rbTimestamps_)
	{
		readbackBuf_->Unmap(0, nullptr);
		rbTimestamps_ = nullptr;
		rbStamps_ = nullptr;
	}
	if (readbackBuf_)
	{
		auto holder = std::make_shared<ComPtr<ID3D12Resource>>(std::move(readbackBuf_));
		DeferredDestroy::Add(std::move(holder), false, signals);
	}
	if (queryHeap_)
	{
		auto holder = std::make_shared<ComPtr<ID3D12QueryHeap>>(std::move(queryHeap_));
		DeferredDestroy::Add(std::move(holder), false, std::move(signals));
	}
	active_ = false;
	inExecute_ = false;
	activePassIdx_ = -1;
}

void GpuProfiler::HarvestSlot(uint32_t ringSlot, uint64_t currentRealFrameId, const SampleCallback& onSample) noexcept
{
	const auto& slot = ring_[ringSlot];
	if (slot.realFrameId == 0u || !rbTimestamps_ || !rbStamps_ || freqHz_ == 0u)
		return;

	CompletedFrameSample out{};
	out.realFrameId = slot.realFrameId;
	out.setId = slot.setId;
	out.frameCount = slot.frameCount;
	out.counting = slot.counting;

	bool anyReady = false;
	std::array<double, kStageSpansPerExec> frameStageMs{};
	for (uint32_t e = 0; e < kMaxExecsPerRealFrame; ++e)
	{
		const auto& ex = slot.execs[e];
		bool anyStage = false;
		for (uint32_t st = 0u; st < kStageSpansPerExec; ++st)
			anyStage = anyStage || ex.stageRecorded[st];
		if (!ex.recorded && !anyStage)
			continue;

		const uint32_t sIdx = StampIndex(slot.realFrameId, e);
		const uint32_t observed = rbStamps_[sIdx];
		const auto chk = VerifyRingSlotStamp(observed, slot.realFrameId, hasWriteBufferImmediate_, currentRealFrameId);
		if (chk != StampCheckResult::Ready)
		{
			if (chk == StampCheckResult::Stale)
				++staleCount_;
			continue;
		}

		if (ex.recorded)
		{
			const uint32_t qStart = SlotIndex(slot.realFrameId, e, -1, false);
			const uint32_t qEnd = SlotIndex(slot.realFrameId, e, -1, true);
			const uint64_t t0 = rbTimestamps_[qStart];
			const uint64_t t1 = rbTimestamps_[qEnd];
			if (t1 >= t0)
			{
				const double ms = static_cast<double>(t1 - t0) * 1.0e3 / static_cast<double>(freqHz_);
				out.realFrameMs += ms;
				if (out.genFrameCount < kMaxExecsPerRealFrame)
					out.genFrameMs[out.genFrameCount++] = ms;
				anyReady = true;

				out.passOverflow += ex.passOverflow;
				for (uint32_t p = 0; p < ex.passCount; ++p)
				{
					const uint32_t pq0 = SlotIndex(slot.realFrameId, e, static_cast<int32_t>(p), false);
					const uint32_t pq1 = SlotIndex(slot.realFrameId, e, static_cast<int32_t>(p), true);
					const uint64_t pt0 = rbTimestamps_[pq0];
					const uint64_t pt1 = rbTimestamps_[pq1];
					if (pt1 >= pt0 && ex.passNames[p] && out.passCount < CompletedFrameSample::kMaxCompletedPasses)
					{
						const double pms = static_cast<double>(pt1 - pt0) * 1.0e3 / static_cast<double>(freqHz_);
						out.passes[out.passCount++] = { ex.passNames[p], e + 1u, pms };
					}
				}
			}
		}

		for (uint32_t st = 0u; st < kStageSpansPerExec; ++st)
		{
			if (!ex.stageRecorded[st])
				continue;
			const uint32_t sq0 = StageSlotIndex(slot.realFrameId, e, static_cast<StageSpan>(st), false);
			const uint32_t sq1 = StageSlotIndex(slot.realFrameId, e, static_cast<StageSpan>(st), true);
			const uint64_t st0 = rbTimestamps_[sq0];
			const uint64_t st1 = rbTimestamps_[sq1];
			if (st1 >= st0)
				frameStageMs[st] += static_cast<double>(st1 - st0) * 1.0e3 / static_cast<double>(freqHz_);
		}
	}

	if (!anyReady)
		return;

	// Rolling 60-real-frame average log for quick tester inspection
	++avgCount_;
	avgSumRealMs_ += out.realFrameMs;
	for (uint32_t gi = 0; gi < out.genFrameCount; ++gi)
	{
		avgSumGenMs_ += out.genFrameMs[gi];
		++avgGenCount_;
	}
	for (uint32_t st = 0u; st < kStageSpansPerExec; ++st)
		avgSumStageMs_[st] += frameStageMs[st];

	if (avgCount_ >= 60u)
	{
		const double inv = 1.0 / static_cast<double>(avgCount_);
		const double avgReal = avgSumRealMs_ * inv;
		const double avgGen = (avgGenCount_ > 0u) ? (avgSumGenMs_ / static_cast<double>(avgGenCount_)) : 0.0;
		const double avgOutReal = avgSumStageMs_[static_cast<uint32_t>(StageSpan::OutputRealCopy)] * inv;
		const double avgCapture = avgSumStageMs_[static_cast<uint32_t>(StageSpan::Capture)] * inv;
		const double avgHud = avgSumStageMs_[static_cast<uint32_t>(StageSpan::Hud)] * inv;
		const double avgGenCopy = avgSumStageMs_[static_cast<uint32_t>(StageSpan::GeneratedCopy)] * inv;
		Log::Info("GPU time (60-frame avg): {:.3f} ms/real frame, {:.3f} ms/gen frame (stale={}) "
			"[interp_ms={:.3f} hud_ms={:.3f} output_real_copy={:.3f} capture={:.3f} generated_copy={:.3f}]",
			avgReal, avgGen, staleCount_, avgReal, avgHud, avgOutReal, avgCapture, avgGenCopy);
		avgCount_ = 0u;
		avgSumRealMs_ = 0.0;
		avgSumGenMs_ = 0.0;
		avgGenCount_ = 0u;
		avgSumStageMs_ = {};
	}

	if (onSample)
		onSample(out);
}

void GpuProfiler::BeginRealFrame(uint64_t realFrameId, uint32_t setId, uint32_t frameCount, bool counting,
                                 const SampleCallback& onSample) noexcept
{
	if (!active_ || realFrameId == 0u)
		return;

	curRealFrameId_ = realFrameId;
	curRingSlot_ = static_cast<uint32_t>(realFrameId % kRingRealFrames);
	HarvestSlot(curRingSlot_, realFrameId, onSample);

	auto& slot = ring_[curRingSlot_];
	slot = {};
	slot.realFrameId = realFrameId;
	slot.setId = setId;
	slot.frameCount = frameCount > 0u ? frameCount : 1u;
	slot.counting = counting;
}

void GpuProfiler::UpdateRealFrameMeta(uint32_t setId, uint32_t frameCount, bool counting) noexcept
{
	if (!active_ || curRealFrameId_ == 0u)
		return;
	auto& slot = ring_[curRingSlot_];
	if (slot.realFrameId != curRealFrameId_)
		return;
	slot.setId = setId;
	slot.frameCount = frameCount > 0u ? frameCount : 1u;
	slot.counting = counting;
}

void GpuProfiler::BeginExecute(ID3D12GraphicsCommandList* cmdList, uint32_t execIdx, bool recordPasses) noexcept
{
	inExecute_ = false;
	activePassIdx_ = -1;
	if (!active_ || !cmdList || !queryHeap_ || curRealFrameId_ == 0u || execIdx >= kMaxExecsPerRealFrame)
		return;
	if (cmdList->GetType() == D3D12_COMMAND_LIST_TYPE_COPY)
		return;

	curExecIdx_ = execIdx;
	recordPasses_ = recordPasses;
	inExecute_ = true;

	auto& ex = ring_[curRingSlot_].execs[execIdx];
	// Preserve any stage spans recorded earlier in Evaluate() (e.g. OutputRealCopy, Capture).
	ex.recorded = true;
	ex.passCount = 0u;
	ex.passOverflow = 0u;

	const uint32_t qStart = SlotIndex(curRealFrameId_, execIdx, -1, false);
	cmdList->EndQuery(queryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qStart);
}

void GpuProfiler::BeginPass(ID3D12GraphicsCommandList* cmdList, const char* passName) noexcept
{
	if (!inExecute_ || !recordPasses_ || !cmdList || !queryHeap_)
		return;
	auto& ex = ring_[curRingSlot_].execs[curExecIdx_];
	if (ex.passCount >= kMaxPassesPerExec)
	{
		++ex.passOverflow;
		++passOverflowTotal_;
		return;
	}

	activePassIdx_ = static_cast<int32_t>(ex.passCount);
	ex.passNames[ex.passCount] = passName ? passName : "unnamed";
	++ex.passCount;
	const uint32_t qStart = SlotIndex(curRealFrameId_, curExecIdx_, activePassIdx_, false);
	cmdList->EndQuery(queryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qStart);
}

void GpuProfiler::EndPass(ID3D12GraphicsCommandList* cmdList) noexcept
{
	if (!inExecute_ || activePassIdx_ < 0 || !cmdList || !queryHeap_)
		return;
	const uint32_t qEnd = SlotIndex(curRealFrameId_, curExecIdx_, activePassIdx_, true);
	cmdList->EndQuery(queryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qEnd);
	activePassIdx_ = -1;
}

void GpuProfiler::EndExecute(ID3D12GraphicsCommandList* cmdList) noexcept
{
	if (!inExecute_ || !cmdList || !queryHeap_ || !readbackBuf_)
		return;
	inExecute_ = false;
	activePassIdx_ = -1;

	const uint32_t qEnd = SlotIndex(curRealFrameId_, curExecIdx_, -1, true);
	cmdList->EndQuery(queryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qEnd);

	const auto& ex = ring_[curRingSlot_].execs[curExecIdx_];
	const uint32_t qBase = SlotIndex(curRealFrameId_, curExecIdx_, -1, false);
	const uint32_t qCount = 2u + 2u * ex.passCount;
	cmdList->ResolveQueryData(queryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qBase, qCount,
		readbackBuf_.Get(), uint64_t(qBase) * sizeof(uint64_t));

	// Completion stamp is emitted in EndEvalStages() after HUD and GeneratedCopy resolve.
}

void GpuProfiler::BeginStage(ID3D12GraphicsCommandList* cmdList, uint32_t execIdx, StageSpan stage) noexcept
{
	const uint32_t st = static_cast<uint32_t>(stage);
	if (!active_ || !cmdList || !queryHeap_ || curRealFrameId_ == 0u ||
		execIdx >= kMaxExecsPerRealFrame || st >= kStageSpansPerExec)
		return;
	if (cmdList->GetType() == D3D12_COMMAND_LIST_TYPE_COPY)
		return;

	auto& ex = ring_[curRingSlot_].execs[execIdx];
	if (ex.stageBegan[st] || ex.stageRecorded[st])
		return;
	ex.stageBegan[st] = true;
	const uint32_t qStart = StageSlotIndex(curRealFrameId_, execIdx, stage, false);
	cmdList->EndQuery(queryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qStart);
}

void GpuProfiler::EndStage(ID3D12GraphicsCommandList* cmdList, uint32_t execIdx, StageSpan stage) noexcept
{
	const uint32_t st = static_cast<uint32_t>(stage);
	if (!active_ || !cmdList || !queryHeap_ || curRealFrameId_ == 0u ||
		execIdx >= kMaxExecsPerRealFrame || st >= kStageSpansPerExec)
		return;
	auto& ex = ring_[curRingSlot_].execs[execIdx];
	if (!ex.stageBegan[st])
		return;
	ex.stageBegan[st] = false;
	ex.stageRecorded[st] = true;
	const uint32_t qEnd = StageSlotIndex(curRealFrameId_, execIdx, stage, true);
	cmdList->EndQuery(queryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qEnd);
}

void GpuProfiler::EmitCompletionStamp(ID3D12GraphicsCommandList* cmdList, uint32_t execIdx) noexcept
{
	ComPtr<ID3D12GraphicsCommandList2> cmdList2;
	if (SUCCEEDED(cmdList->QueryInterface(IID_PPV_ARGS(&cmdList2))) && cmdList2)
	{
		if (!cmdList2Checked_)
		{
			cmdList2Checked_ = true;
			hasWriteBufferImmediate_ = true;
		}
		const uint32_t sIdx = StampIndex(curRealFrameId_, execIdx);
		D3D12_WRITEBUFFERIMMEDIATE_PARAMETER wp{};
		wp.Dest = readbackBuf_->GetGPUVirtualAddress() + stampBufferOffsetBytes_ + uint64_t(sIdx) * sizeof(uint32_t);
		wp.Value = static_cast<UINT>(curRealFrameId_ & 0xFFFFFFFFull);
		const D3D12_WRITEBUFFERIMMEDIATE_MODE mode = D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT;
		cmdList2->WriteBufferImmediate(1u, &wp, &mode);
	}
	else if (!cmdList2Checked_)
	{
		cmdList2Checked_ = true;
		hasWriteBufferImmediate_ = false;
		Log::Info("GPU profiler: ID3D12GraphicsCommandList2 unavailable; using {}-frame ring-age fallback", kRingRealFrames);
	}
}

void GpuProfiler::EndEvalStages(ID3D12GraphicsCommandList* cmdList, uint32_t execIdx) noexcept
{
	if (!active_ || !cmdList || !queryHeap_ || !readbackBuf_ || curRealFrameId_ == 0u ||
		execIdx >= kMaxExecsPerRealFrame)
		return;
	if (cmdList->GetType() == D3D12_COMMAND_LIST_TYPE_COPY)
		return;

	auto& ex = ring_[curRingSlot_].execs[execIdx];
	bool anyStage = false;
	for (uint32_t st = 0u; st < kStageSpansPerExec; ++st)
	{
		if (!ex.stageRecorded[st])
			continue;
		anyStage = true;
		const uint32_t qBase = StageSlotIndex(curRealFrameId_, execIdx, static_cast<StageSpan>(st), false);
		cmdList->ResolveQueryData(queryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, qBase, 2u,
			readbackBuf_.Get(), uint64_t(qBase) * sizeof(uint64_t));
	}
	if ((ex.recorded || anyStage) && !ex.stamped)
	{
		ex.stamped = true;
		EmitCompletionStamp(cmdList, execIdx);
	}
}

} // namespace xefg_ab
