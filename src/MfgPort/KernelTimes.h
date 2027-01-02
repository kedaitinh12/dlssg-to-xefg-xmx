#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// How long a part of the networks takes the graphics card, for KernelTrialPolicy.h: a timestamp before it and one behind it, on Direct3D 12. Nothing
// is waited for. A time is there once both of its numbers are others than the ones that were in their place, which is some pictures later, and one
// whose commands were never carried out is given up after a while.
//
//   times.Start(device, queue);                       // the queue that the lists go to, for its clock
//   for (const auto& t : times.Read()) trial.Took(t.tag, t.seconds);
//   const auto turn = trial.Next();
//   const auto place = times.Begin(list, turn.tag);   // tag 0: isn't timed
//   record the part
//   times.End(list, place);
//
// The caller keeps this until the graphics card is through with the lists, and calls it from one thread at a time.

#include <d3d12.h>
#include <wrl/client.h>

#include <array>
#include <cstdint>
#include <vector>

namespace xefg_dp4a_perf
{

class KernelTimes
{
public:
	struct Time
	{
		uint32_t tag;
		double seconds; // 0: there is none
	};
	static constexpr uint32_t kPlaces = 32u, kNone = ~0u;
	static constexpr uint32_t kGone = 64u; // reads after which a time doesn't come any more

	~KernelTimes()
	{
		if (numbers_)
			back_->Unmap(0u, nullptr);
	}
	KernelTimes() = default;
	KernelTimes(const KernelTimes&) = delete;
	KernelTimes& operator=(const KernelTimes&) = delete;

	bool Start(ID3D12Device* device, ID3D12CommandQueue* queue) noexcept
	{
		if (numbers_)
			return true;
		if (!device || !queue || FAILED(queue->GetTimestampFrequency(&perSecond_)) || perSecond_ == 0u)
			return false;
		const D3D12_QUERY_HEAP_DESC q{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2u * kPlaces, 0u };
		D3D12_HEAP_PROPERTIES heap{};
		heap.Type = D3D12_HEAP_TYPE_READBACK;
		D3D12_RESOURCE_DESC d{};
		d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		d.Width = 2u * kPlaces * sizeof(uint64_t);
		d.Height = d.DepthOrArraySize = d.MipLevels = 1u;
		d.SampleDesc.Count = 1u;
		d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		void* at = nullptr;
		if (FAILED(device->CreateQueryHeap(&q, IID_PPV_ARGS(queries_.ReleaseAndGetAddressOf()))) ||
			FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(back_.ReleaseAndGetAddressOf()))) ||
			FAILED(back_->Map(0u, nullptr, &at)))
			return false;
		numbers_ = static_cast<const volatile uint64_t*>(at);
		return true;
	}

	// Whether so many more can begin now. For what has to know when it's through, which one without a place never would
	bool Room(uint32_t many) const noexcept
	{
		uint32_t free = 0u;
		for (const Place& p : places_)
			free += p.tag == 0u && p.rests == 0u;
		return free >= many;
	}

	// kNone: it isn't timed, or every place is still waited for
	uint32_t Begin(ID3D12GraphicsCommandList* list, uint32_t tag) noexcept
	{
		if (!numbers_ || tag == 0u)
			return kNone;
		for (uint32_t i = 0; i < kPlaces; ++i)
		{
			const uint32_t at = (next_ + i) % kPlaces;
			if (places_[at].tag != 0u || places_[at].rests != 0u)
				continue;
			next_ = at + 1u;
			places_[at].tag = tag;
			places_[at].reads = 0u;
			places_[at].was = { numbers_[2u * at], numbers_[2u * at + 1u] };
			list->EndQuery(queries_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2u * at);
			return at;
		}
		return kNone;
	}
	void End(ID3D12GraphicsCommandList* list, uint32_t place) noexcept
	{
		if (place >= kPlaces)
			return;
		list->EndQuery(queries_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2u * place + 1u);
		list->ResolveQueryData(queries_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2u * place, 2u, back_.Get(), 2u * place * sizeof(uint64_t));
	}

	// Those that came since the last call. Once a picture
	const std::vector<Time>& Read() noexcept
	{
		read_.clear();
		if (!numbers_)
			return read_;
		if (read_.capacity() < kPlaces)
		{
			try
			{
				read_.reserve(kPlaces);
			}
			catch (...)
			{
				return read_;
			}
		}
		for (uint32_t i = 0; i < kPlaces; ++i)
		{
			Place& p = places_[i];
			p.rests -= p.rests != 0u;
			if (p.tag == 0u)
				continue;
			const std::array<uint64_t, 2> now{ numbers_[2u * i], numbers_[2u * i + 1u] };
			if (now[0] != p.was[0] && now[1] != p.was[1])
			{
				read_.push_back({ p.tag, now[1] > now[0] ? static_cast<double>(now[1] - now[0]) / static_cast<double>(perSecond_) : 0.0 });
				p.was = now;
			}
			else if (++p.reads >= kGone) // it could still come: another one in its place would be taken for it
			{
				read_.push_back({ p.tag, 0.0 });
				p.rests = 4u * kGone;
			}
			else
				continue;
			p.tag = 0u;
		}
		return read_;
	}

private:
	struct Place
	{
		uint32_t tag = 0u, reads = 0u, rests = 0u;
		std::array<uint64_t, 2> was{};
	};
	Microsoft::WRL::ComPtr<ID3D12QueryHeap> queries_;
	Microsoft::WRL::ComPtr<ID3D12Resource> back_;
	const volatile uint64_t* numbers_ = nullptr;
	std::array<Place, kPlaces> places_{};
	std::vector<Time> read_;
	uint64_t perSecond_ = 0u;
	uint32_t next_ = 0u;
};

} // namespace xefg_dp4a_perf
