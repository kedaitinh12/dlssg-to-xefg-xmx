#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The motion of what moves by itself, in a game that has depth and a camera but no motion vectors. The camera's motion is right for what stands
// still. MFG-Unlocker's search in the two pictures (third_party/scene_feed/scene_feed/movers.h) finds the motion of the rest and writes it over
// the camera's, at half the picture's size and in pixels of that size.

#include "Dx12.h"
#include "../../third_party/scene_feed/scene_feed/movers.h"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace xemfg_standalone
{

// The camera's part of the search's buffer (compose_layout.hlsli): where a still point was in the picture before, by where it is now and how near
// it is. clipToPrevClip is for row vectors. False: nothing can be said by it
inline bool CameraModel(const float (&m)[16], bool reversed, float (&out)[11]) noexcept
{
	// Nearness is the depth, or what it lacks to 1
	const auto at = [&](int row, int column) { return static_cast<double>(m[row * 4 + column]); };
	const double sign = reversed ? 1.0 : -1.0;
	const auto rest = [&](int column) { return at(3, column) + (reversed ? 0.0 : at(2, column)); };
	const double w = rest(3);
	if (!std::isfinite(w) || std::fabs(w) < 1e-6)
		return false;
	const double all[11] = { at(0, 0), at(1, 0), at(2, 0) * sign, rest(0), at(0, 1), at(1, 1), at(2, 1) * sign, rest(1), at(0, 3), at(1, 3), at(2, 3) * sign };
	for (int i = 0; i < 11; ++i)
	{
		out[i] = static_cast<float>(all[i] / w);
		if (!std::isfinite(out[i]))
			return false;
	}
	return true;
}

class Movers
{
public:
	static constexpr DXGI_FORMAT kMotion = DXGI_FORMAT_R16G16_FLOAT, kNear = DXGI_FORMAT_R32_FLOAT;
	static constexpr D3D12_RESOURCE_STATES kRest = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE; // of the two textures

	// codes: scene_feed::movers::Stage's programs, which stay. blocks: how many pictures the graphics card may have at once
	void Offer(ID3D12Device* device, uint32_t blocks, const D3D12_SHADER_BYTECODE* codes) noexcept
	{
		device_ = device;
		blocks_ = blocks;
		stage_.Offer(device, &D3D12SerializeRootSignature, blocks, codes);
	}

	// Everything for pictures of this size, before the first command. The caller has waited for the graphics card when that changes. False: not yet, its
	// programs are still being made, or never
	bool Ensure(uint32_t width, uint32_t height)
	{
		if (failed_ || !device_)
			return false;
		if (!stage_.Ensure(width, height, [](const auto&) {}))
		{
			failed_ = stage_.TakeRefusal();
			return false;
		}
		if (motion_ && width == width_ && height == height_)
			return true;
		if (!cameras_)
		{
			void* data = nullptr;
			const D3D12_RANGE nothing{};
			if (FAILED(MakeResource(device_, BufferDesc(uint64_t{ blocks_ } * kCameraBytes, D3D12_RESOURCE_FLAG_NONE), D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_NONE,
					D3D12_RESOURCE_STATE_COMMON, cameras_)) ||
				FAILED(MakeResource(device_, BufferDesc(uint64_t{ blocks_ } * kCameraBytes, D3D12_RESOURCE_FLAG_NONE), D3D12_HEAP_TYPE_UPLOAD, D3D12_HEAP_FLAG_NONE,
					D3D12_RESOURCE_STATE_GENERIC_READ, upload_)) ||
				FAILED(upload_->Map(0, &nothing, &data)))
			{
				failed_ = true;
				return false;
			}
			mapped_ = static_cast<uint8_t*>(data);
		}
		if (FAILED(MakeResource(device_, TextureDesc(width, height, kMotion, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_NONE,
				kRest, motion_)) ||
			FAILED(MakeResource(device_, TextureDesc(width, height, kNear, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_NONE,
				kRest, near_)))
		{
			motion_.Reset();
			failed_ = true;
			return false;
		}
		width_ = width;
		height_ = height;
		return true;
	}
	bool Failed() const noexcept { return failed_; }

	// What it starts from, and what it leaves: the motion in pixels of this size to where a point was, and how near it is, 1 at the near plane
	ID3D12Resource* Motion() const noexcept { return motion_.Get(); }
	ID3D12Resource* Near() const noexcept { return near_.Get(); }

	// After Ensure, with both textures written. luma: the picture's, in the red channel. number: the picture's. follows: the one before it is the last one that was
	// given here. It has a descriptor heap and a root signature of its own
	void Record(ID3D12GraphicsCommandList* list, uint32_t block, uint64_t number, bool follows, ID3D12Resource* luma, DXGI_FORMAT lumaFormat, const float (*camera)[11]) noexcept
	{
		uint32_t words[kCameraWords]{};
		if (camera)
		{
			std::memcpy(words + kModelWord, *camera, sizeof(*camera));
			words[kFillOnWord] = 1u;
		}
		std::memcpy(mapped_ + size_t{ block } * kCameraBytes, words, sizeof(words));
		// The stage reads its first words, so there is only one place in the buffer. Pictures follow each other on one queue
		list->CopyBufferRegion(cameras_.Get(), 0u, upload_.Get(), uint64_t{ block } * kCameraBytes, kCameraBytes);
		auto barrier = Transition(cameras_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kRest);
		list->ResourceBarrier(1, &barrier);

		scene_feed::movers::Frame in{};
		in.depth = near_.Get();
		in.motion = motion_.Get();
		in.luma = luma;
		in.lumaFormat = lumaFormat;
		in.models = cameras_.Get();
		in.modelWords = kCameraWords;
		in.width = in.lumaWidth = width_;
		in.height = in.lumaHeight = height_;
		in.reversed = true;
		in.follows = follows;
		in.block = block;
		in.number = number;
		stage_.Record(list, in);

		std::swap(barrier.Transition.StateBefore, barrier.Transition.StateAfter);
		list->ResourceBarrier(1, &barrier);
	}
	void Forget() noexcept { stage_.Forget(); }

	// The graphics card is through with it
	void Destroy() noexcept
	{
		if (upload_ && mapped_)
			upload_->Unmap(0, nullptr);
		stage_.Destroy();
		*this = Movers{};
	}

private:
	// compose_layout.hlsli: (FIT_ROUNDS - 1) * MODEL_WORDS, and movers.hlsl's FILL_ON
	static constexpr uint32_t kModelWord = 48u, kFillOnWord = 70u, kCameraWords = 128u, kCameraBytes = kCameraWords * 4u;

	scene_feed::movers::Stage stage_;
	ID3D12Device* device_ = nullptr;
	Microsoft::WRL::ComPtr<ID3D12Resource> motion_, near_, cameras_, upload_;
	uint8_t* mapped_ = nullptr;
	uint32_t blocks_ = 0u, width_ = 0u, height_ = 0u;
	bool failed_ = false;
};

} // namespace xemfg_standalone
