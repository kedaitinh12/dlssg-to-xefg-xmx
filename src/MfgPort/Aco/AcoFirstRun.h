#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// No two of ACO's kernels run for the first time in one command list. An RX 9070 (gfx1201) is said to hang, 0x887A0006, where two kernels that it never ran
// before come one behind the other in a list, while each of them alone is fine. The U-Net's chain compares one step a picture at each of its sizes
// (AcoUNetRuntime.h), but two sizes can be in one list, as with side frames at a part of the size, and the kernel with the composition (AcoCompose.h) goes by
// itself. So both ask here before a kernel's first run, and the next one's waits until the graphics card is through with it.

#include <cstdint>
#include <mutex>

namespace xefg_aco
{

class FirstRun
{
public:
	// So many times it's said no, and then the one before isn't waited for any longer: its list was thrown away, or nobody asks for its time any more
	static constexpr uint32_t kMostAsks = 256u;

	// 0: another one is on its way, and this kernel can't run in this picture. Else it may, and none besides it until Done with this number
	uint32_t Begin() noexcept
	{
		std::scoped_lock lock(mutex_);
		if (who_ != 0u && ++asks_ < kMostAsks)
			return 0u;
		asks_ = 0u;
		if (++last_ == 0u)
			++last_;
		return who_ = last_;
	}
	void Done(uint32_t who) noexcept
	{
		std::scoped_lock lock(mutex_);
		if (who != 0u && who == who_)
			who_ = asks_ = 0u;
	}

private:
	std::mutex mutex_;
	uint32_t who_ = 0u, last_ = 0u, asks_ = 0u;
};

// Of this process. Never destroyed: Direct3D can be gone by the time that this dll goes
inline FirstRun& TheFirstRun() noexcept
{
	static FirstRun& one = *new FirstRun;
	return one;
}

} // namespace xefg_aco
