// What the network port's kernels run on, and which pipelines are XeFG's
#pragma once

#include <atomic>
#include <cstdint>

namespace WaveMatrix
{
	enum class Path : int32_t
	{
		None, // XeFG's own shaders
		CooperativeMatrix, // VK_KHR_cooperative_matrix
		DotProduct,        // int8 dot products
		Cuda,              // NVIDIA's tensor cores through CUDA kernels in the command buffer (NvCuda.h): the convolutions, the rest as on
		                   // dot products
	};

	// AMD's RDNA2 GPUs by PCI device id: Navi 21 to 24, and the APUs Van Gogh and Sephiroth
	// (Steam Deck), Rembrandt, Raphael, Granite Ridge and Mendocino
	constexpr bool IsRdna2(uint32_t id)
	{
		return (id >= 0x73A0 && id <= 0x73EF) || id == 0x73FF || (id >= 0x7420 && id <= 0x743F) || id == 0x163F || id == 0x1435 ||
			id == 0x1681 || id == 0x164E || id == 0x13C0 || id == 0x1506;
	}

	// Around the creation of XeFG's pipelines: the network port learns them (NetworkPort::OnPipeline)
	inline std::atomic_uint32_t scopes = 0;
	class Scope
	{
	public:
		Scope() { scopes++; }
		~Scope() { scopes--; }
		Scope(const Scope&) = delete;
		Scope& operator=(const Scope&) = delete;
	};
	inline bool InScope() { return scopes != 0; }
} // namespace WaveMatrix
