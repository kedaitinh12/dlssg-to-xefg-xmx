// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// Set around the feed's own DXGI and Direct3D 12 work. Nothing of the standalone's looks at it.
namespace single_overlay
{
struct InternalScope
{
	InternalScope() noexcept {}
	~InternalScope() {}
};
}
