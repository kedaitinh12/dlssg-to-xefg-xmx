// SPDX-License-Identifier: GPL-3.0-or-later
#include "StepWatch.h"

#include "Util.h"
#include "Log.h"

#include <algorithm>
#include <cmath>
#include <cwchar>
#include <iterator>
#include <memory>
#include <string>
#include <utility>

namespace
{
	uint32_t Typed(DXGI_FORMAT format) noexcept
	{
		switch (format)
		{
		case DXGI_FORMAT_R10G10B10A2_TYPELESS: return DXGI_FORMAT_R10G10B10A2_UNORM;
		case DXGI_FORMAT_R8G8B8A8_TYPELESS: return DXGI_FORMAT_R8G8B8A8_UNORM;
		case DXGI_FORMAT_B8G8R8A8_TYPELESS: return DXGI_FORMAT_B8G8R8A8_UNORM;
		case DXGI_FORMAT_B8G8R8X8_TYPELESS: return DXGI_FORMAT_B8G8R8X8_UNORM;
		case DXGI_FORMAT_R16G16B16A16_TYPELESS: return DXGI_FORMAT_R16G16B16A16_FLOAT;
		default: return format;
		}
	}
	bool Same(const D3D12_RESOURCE_DESC& a, const D3D12_RESOURCE_DESC& b) noexcept
	{
		return a.Width == b.Width && a.Height == b.Height && Typed(a.Format) == Typed(b.Format) && a.SampleDesc.Count == b.SampleDesc.Count;
	}
	void Go(ID3D12GraphicsCommandList* list, ID3D12Resource* resource, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) noexcept
	{
		D3D12_RESOURCE_BARRIER b{};
		b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
		b.Transition = { resource, 0u, before, after };
		list->ResourceBarrier(1u, &b);
	}
} // namespace

void StepWatch::Reset() noexcept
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
	device_ = nullptr;
	of_ = {};
	due_ = 0u;
	steps_ = {};
}

void StepWatch::Take(ID3D12GraphicsCommandList* list, ID3D12Resource* frame, D3D12_RESOURCE_STATES state, uint32_t place) noexcept
{
	Go(list, frame, state, D3D12_RESOURCE_STATE_COPY_SOURCE);
	const uint32_t width = static_cast<uint32_t>(of_.Width);
	for (uint32_t i = 0u; i < EvenSteps::kRows; ++i)
	{
		D3D12_TEXTURE_COPY_LOCATION from{}, to{};
		from.pResource = frame;
		from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
		to.pResource = back_.Get();
		to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
		to.PlacedFootprint.Offset = 0u;
		to.PlacedFootprint.Footprint = { frame->GetDesc().Format, width, (EvenSteps::kGenerated + 2u) * EvenSteps::kRows, 1u, rowBytes_ };
		const uint32_t y = EvenSteps::Row(i, of_.Height);
		const D3D12_BOX row{ 0u, y, 0u, width, y + 1u, 1u };
		list->CopyTextureRegion(&to, 0u, place * EvenSteps::kRows + i, 0u, &from, &row);
	}
	Go(list, frame, D3D12_RESOURCE_STATE_COPY_SOURCE, state);
}

void StepWatch::Read() noexcept
{
	const uint32_t frames = count_ + 2u, format = Typed(of_.Format), bytes = EvenSteps::Bytes(format);
	const D3D12_RANGE read{ 0u, size_t{ rowBytes_ } * EvenSteps::kRows * frames }, nothing{};
	void* data = nullptr;
	if (FAILED(back_->Map(0u, &read, &data)))
		return;
	try
	{
		constexpr uint32_t kApart = 2u; // pixels: every second one tells enough
		const size_t across = static_cast<size_t>(of_.Width) / kApart, pixels = across * EvenSteps::kRows;
		light_.resize(pixels * frames);
		float* to = light_.data();
		for (uint32_t row = 0u; row < frames * EvenSteps::kRows; ++row)
			for (size_t x = 0u; x < across; ++x)
				*to++ = EvenSteps::Light(format, static_cast<const uint8_t*>(data) + size_t{ row } * rowBytes_ + x * kApart * bytes);
		steps_.Add(light_.data(), pixels, count_);
	}
	catch (...)
	{
	}
	back_->Unmap(0u, &nothing);
	if (!steps_.Ready(How().pairs))
		return;
	try
	{
		std::string shares;
		for (uint32_t s = 0u; s <= steps_.Generated(); ++s)
			shares += (s ? "," : "") + std::to_string(static_cast<int>(std::lround(steps_.Share(s))));
		Log::Info("picture_steps \"multiplier\":{},\"percent\":[{}],\"worst\":{:.2f},\"pairs\":{}", steps_.Generated() + 1u, shares, steps_.Worst(), steps_.Pairs());
	}
	catch (...)
	{
	}
	steps_ = {};
}

const StepWatch::Often& StepWatch::How() noexcept
{
	static const Often how = [] {
		Often often;
		wchar_t text[12]{};
		const DWORD length = GetEnvironmentVariableW(L"XEFG_STEPS", text, static_cast<DWORD>(std::size(text)));
		if (length > 0u && length < std::size(text) && text[0] >= L'0' && text[0] <= L'9')
		{
			wchar_t* end = text;
			often.every = static_cast<uint32_t>(std::wcstoul(text, &end, 10));
			if (*end == L',')
				often.pairs = (std::max)(1u, static_cast<uint32_t>(std::wcstoul(end + 1, nullptr, 10)));
		}
		return often;
	}();
	return how;
}

void StepWatch::Next() noexcept
{
	++pair_;
	taken_ = 0u;
	if (due_ && pair_ >= due_)
	{
		due_ = 0u;
		Read();
	}
	if (next_ == 0u)
		next_ = pair_ + How().every;
	wants_ = !due_ && How().every != 0u && pair_ >= next_ && Log::IsEnabled();
}

bool StepWatch::Ready(ID3D12Device* device, const D3D12_RESOURCE_DESC& desc) noexcept
{
	if (device_ == device && Same(of_, desc))
		return true;
	Reset();
	rowBytes_ = (static_cast<uint32_t>(desc.Width) * EvenSteps::Bytes(Typed(desc.Format)) + D3D12_TEXTURE_DATA_PITCH_ALIGNMENT - 1u) & ~(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT - 1u);
	D3D12_HEAP_PROPERTIES heap{};
	heap.Type = D3D12_HEAP_TYPE_READBACK;
	D3D12_RESOURCE_DESC buffer{};
	buffer.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
	buffer.Width = uint64_t{ rowBytes_ } * EvenSteps::kRows * (EvenSteps::kGenerated + 2u);
	buffer.Height = 1u;
	buffer.DepthOrArraySize = 1u;
	buffer.MipLevels = 1u;
	buffer.SampleDesc.Count = 1u;
	buffer.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
	if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&back_))))
		return false;
	device_ = device;
	of_ = desc;
	return true;
}

void StepWatch::Frame(ID3D12Device* device, ID3D12GraphicsCommandList* list, uint32_t index, uint32_t count, ID3D12Resource* generated, ID3D12Resource* older, ID3D12Resource* newer) noexcept
{
	if (!wants_)
		return;
	const auto give_up = [this] {
		wants_ = false;
		next_ = pair_ + How().every;
	};
	if (index != taken_ + 1u || index > count || count > EvenSteps::kGenerated || !device || !list || !generated || !older || !newer)
		return give_up();
	const D3D12_RESOURCE_DESC desc = generated->GetDesc();
	if (index == 1u)
	{
		if (!Same(desc, older->GetDesc()) || !Same(desc, newer->GetDesc()) || desc.SampleDesc.Count != 1u || desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D ||
			!EvenSteps::Bytes(Typed(desc.Format)) || !Ready(device, desc))
			return give_up();
		count_ = count;
		Take(list, older, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, 0u);
		Take(list, newer, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, count + 1u);
	}
	else if (count != count_ || !Same(of_, desc))
		return give_up();
	Take(list, generated, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, index);
	taken_ = index;
	if (taken_ < count)
		return;
	give_up();
	due_ = pair_ + kLatency;
}
