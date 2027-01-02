// SPDX-License-Identifier: GPL-3.0-only
#include "CameraRows.h"

#include "CurvedFrames.h"
#include "Log.h"
#include "Util.h"

#include <memory>

namespace
{
	DXGI_FORMAT Typed(DXGI_FORMAT format) noexcept
	{
		switch (format)
		{
		case DXGI_FORMAT_R32G32B32A32_TYPELESS: return DXGI_FORMAT_R32G32B32A32_FLOAT;
		case DXGI_FORMAT_R16G16B16A16_TYPELESS: return DXGI_FORMAT_R16G16B16A16_FLOAT;
		case DXGI_FORMAT_R32G32_TYPELESS: return DXGI_FORMAT_R32G32_FLOAT;
		case DXGI_FORMAT_R16G16_TYPELESS: return DXGI_FORMAT_R16G16_FLOAT;
		default: return format;
		}
	}
	void Go(ID3D12GraphicsCommandList* list, ID3D12Resource* resource, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) noexcept
	{
		D3D12_RESOURCE_BARRIER b{};
		b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
		b.Transition = { resource, 0u, before, after };
		list->ResourceBarrier(1u, &b);
	}
}

void CameraRows::Reset() noexcept
{
	try
	{
		if (back_)
			DeferredDestroy::Add(std::make_shared<Microsoft::WRL::ComPtr<ID3D12Resource>>(std::move(back_))); // the GPU may still write into it
	}
	catch (...)
	{
	}
	back_.Reset();
	watch_.Drop();
	device_ = nullptr;
	bytes_ = 0u;
}

Microsoft::WRL::ComPtr<ID3D12Resource> CameraRows::Readback(ID3D12Device* device, uint64_t bytes) noexcept
{
	D3D12_HEAP_PROPERTIES heap{};
	heap.Type = D3D12_HEAP_TYPE_READBACK;
	D3D12_RESOURCE_DESC buffer{};
	buffer.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
	buffer.Width = bytes;
	buffer.Height = 1u;
	buffer.DepthOrArraySize = 1u;
	buffer.MipLevels = 1u;
	buffer.SampleDesc.Count = 1u;
	buffer.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
	Microsoft::WRL::ComPtr<ID3D12Resource> made;
	if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&made))))
		return {};
	return made;
}

void CameraRows::Tell(const CameraWatch& watch) noexcept
{
	CurvedFrames::gWrong.store(watch.Wrong(), std::memory_order_relaxed);
	const CameraFit::Fit& fit = watch.Last();
	const char* const says = watch.Is() == CameraFit::Camera::Unknown ? "was looked at for the first time" : watch.Is() == CameraFit::Camera::Fits ? "is its picture's" : watch.Is() == CameraFit::Camera::TurnedRound
		? "has its axes the wrong way round. Nothing goes along its turn any more" : "isn't its picture's. Nothing goes along its turn any more";
	try
	{
		Log::Info("The game's camera {} (camera_fit: of {:.1f} pixels of motion its turn leaves {:.2f}, mirrored {:.2f}, upside down {:.2f}, both {:.2f}, at {} places)", says, fit.seen, fit.left[0], fit.left[1],
			fit.left[2], fit.left[3], fit.places);
	}
	catch (...)
	{
	}
}

void CameraRows::Frame(ID3D12Device* device, ID3D12GraphicsCommandList* list, ID3D12Resource* vectors, const float (&view)[16], const float (&projection)[16], CameraWatch::Vectors of, bool follows) noexcept
{
	try
	{
		if (watch_.Due())
		{
			const D3D12_RANGE read{ 0u, static_cast<SIZE_T>(bytes_) }, nothing{};
			void* data = nullptr;
			if (!back_ || FAILED(back_->Map(0u, &read, &data)))
				watch_.Drop();
			else
			{
				const bool news = watch_.Look(static_cast<const uint8_t*>(data), pitch_);
				back_->Unmap(0u, &nothing);
				if (news)
					Tell(watch_);
			}
		}
		const D3D12_RESOURCE_DESC desc = vectors ? vectors->GetDesc() : D3D12_RESOURCE_DESC{};
		of.format = static_cast<uint32_t>(desc.Format);
		of.usable = of.usable && device && list && vectors && desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.SampleDesc.Count == 1u && uint64_t{ of.base[0] } + of.size[0] <= desc.Width &&
			of.base[1] + of.size[1] <= desc.Height;
		if (!watch_.Next(view, projection, of, follows))
			return;
		const uint32_t pitch = Pitch(watch_.RowBytes());
		const uint64_t bytes = uint64_t{ pitch } * CameraFit::kRows;
		if (device_ != device || bytes_ != bytes)
		{
			if (back_)
				DeferredDestroy::Add(std::make_shared<Microsoft::WRL::ComPtr<ID3D12Resource>>(std::move(back_)));
			back_ = Readback(device, bytes);
			device_ = device;
			bytes_ = bytes;
			pitch_ = pitch;
		}
		if (!back_)
			return watch_.Drop();
		Go(list, vectors, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE);
		for (uint32_t i = 0u; i < CameraFit::kRows; ++i)
		{
			D3D12_TEXTURE_COPY_LOCATION from{}, to{};
			from.pResource = vectors;
			from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
			to.pResource = back_.Get();
			to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
			to.PlacedFootprint.Footprint = { Typed(desc.Format), watch_.Width(), CameraFit::kRows, 1u, pitch };
			const D3D12_BOX row{ watch_.Left(), watch_.Top(i), 0u, watch_.Left() + watch_.Width(), watch_.Top(i) + 1u, 1u };
			list->CopyTextureRegion(&to, 0u, i, 0u, &from, &row);
		}
		Go(list, vectors, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
	}
	catch (...)
	{
		watch_.Drop();
	}
}
