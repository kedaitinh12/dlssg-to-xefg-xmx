#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The motion that the host finds in the pictures by itself: V Motion, or Optical F5Low where that is asked for or V Motion can't be made here. What they give out is alike.

#include "VMotion.h"
#include "../../third_party/optical_f5low/OpticalFlow_Dx12.h"

#include <string>

namespace xemfg_standalone
{

class PictureMotion
{
public:
	// False: Optical F5Low can't be made, which everything falls back on. why: V Motion's reason where that can't, or nothing
	bool Init(ID3D12Device* device, std::string& why)
	{
		made = vMotion.Init(device, why);
		return f5Low.Init(device);
	}
	// Which of them it is from the next picture on. False: it can't be
	bool Use(bool v) noexcept
	{
		if (v && !made)
			return false;
		if (v != std::exchange(on, v))
			Reset(); // the last picture that this one had is an old one
		return true;
	}
	bool IsVMotion() const noexcept { return on; }

	void Reset()
	{
		vMotion.Reset();
		f5Low.Reset();
	}
	void KeepOnly(bool keep)
	{
		vMotion.KeepOnly(keep);
		f5Low.KeepOnly(keep);
	}
	// flow: for XeFG, and what the host does with a frame. pairs: for Frayxel's frames, which only V Motion has
	void Want(bool flow, bool pairs) noexcept { vMotion.Want(flow, pairs); }
	bool Dispatch(ID3D12GraphicsCommandList* list, ID3D12Resource* picture, DXGI_FORMAT format, ID3D12Resource* depth, DXGI_FORMAT depthFormat, bool reversed, OpticalFlowDx12::Encoding encoding)
	{
		return on ? vMotion.Dispatch(list, picture, format, static_cast<VMotion::Encoding>(encoding)) : f5Low.Dispatch(list, picture, format, depth, depthFormat, reversed, encoding);
	}
	static_assert(static_cast<int>(OpticalFlowDx12::Encoding::Srgb) == static_cast<int>(VMotion::Encoding::Srgb) &&
		static_cast<int>(OpticalFlowDx12::Encoding::ScRgb) == static_cast<int>(VMotion::Encoding::ScRgb) && static_cast<int>(OpticalFlowDx12::Encoding::Pq) == static_cast<int>(VMotion::Encoding::Pq));

	bool FlowValid() const noexcept { return on ? vMotion.FlowValid() : f5Low.FlowValid(); }
	ID3D12Resource* Flow() const noexcept { return on ? vMotion.Flow() : f5Low.Flow(); }
	ID3D12Resource* Pairs() const noexcept { return on && vMotion.FlowValid() ? vMotion.Pairs() : nullptr; }
	ID3D12Resource* LumaOfLastFrame() const noexcept { return on ? vMotion.LumaOfLastFrame() : f5Low.LumaOfLastFrame(); }
	ID3D12Resource* LumaOfFrameBefore() const noexcept { return on ? vMotion.LumaOfFrameBefore() : f5Low.LumaOfFrameBefore(); }
	DXGI_FORMAT LumaFormat() const noexcept { return on ? VMotion::kLightFormat : DXGI_FORMAT_R32_FLOAT; }
	const std::string& Error() const noexcept { return on ? vMotion.Error() : f5Low.Error(); }

private:
	VMotion vMotion;
	OpticalFlowDx12 f5Low;
	bool made = false, on = false;
};

} // namespace xemfg_standalone
