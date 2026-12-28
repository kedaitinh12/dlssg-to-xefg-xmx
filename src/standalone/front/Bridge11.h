#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// A Direct3D 11 device of the front's own, for an API that can't open the host's textures and fences itself: what that API has, as a
// texture of this device or as rows in memory, goes into a slot from here. For one thread at a time.

#include "Front.h"

#include <d3d11_4.h>
#include <wrl/client.h>

namespace xemfg_standalone
{

class Bridge11
{
public:
	// The device, on this adapter or on the fastest one there is (null). A device that is there already is kept
	bool Start(const LUID* adapter) noexcept;
	bool Open(const Shared& s) noexcept;
	void Close() noexcept; // the slots, not the device

	ID3D11Device* Device() const noexcept { return device.Get(); }
	LUID Adapter() const noexcept { return luid; }
	uint64_t Taken() const noexcept { return taken ? taken->GetCompletedValue() : 0u; }

	bool Given(uint64_t number) const noexcept { return !ready || ready->GetCompletedValue() >= number; } // copied, and the copy is done
	void Drawn(uint64_t number, uint32_t ms) const noexcept;

	bool Copy(ID3D11Texture2D* from, uint32_t slot, uint64_t number, const D3D11_BOX* part = nullptr) noexcept; // of the slot's size
	bool Write(const void* rows, uint32_t pitch, uint32_t slot, uint64_t number) noexcept;
	// The picture without the game's interface, before the picture itself is copied or written
	bool CopyWithout(ID3D11Texture2D* from, uint32_t slot) noexcept;
	void Look(ID3D11Texture2D* a, ID3D11Texture2D* b, uint32_t slot, uint64_t number) noexcept; // trial: what the corners of the four say
	void CopyFirst(ID3D11Texture2D* from, uint32_t slot) noexcept { context->CopyResource(slots[slot].Get(), from); }
	bool WriteWithout(const void* rows, uint32_t pitch, uint32_t slot) noexcept;
	void Give(uint64_t number) noexcept; // the picture is in its slot

private:
	LUID luid{};
	Microsoft::WRL::ComPtr<ID3D11Device> device;
	Microsoft::WRL::ComPtr<ID3D11DeviceContext4> context;
	bool Fill(ID3D11Texture2D* to, Microsoft::WRL::ComPtr<ID3D11Texture2D>& upload, const void* rows, uint32_t pitch) noexcept;
	Microsoft::WRL::ComPtr<ID3D11Texture2D> slots[kSlots], uploads[kSlots], without[kSlots], uploadsWithout[kSlots];
	Microsoft::WRL::ComPtr<ID3D11Fence> ready, taken;
};

} // namespace xemfg_standalone
