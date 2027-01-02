#pragma once

#include "Platform.h"

#include <cstdint>
#include <span>

// CUDA kernels in the game's command buffer on NVIDIA GPUs, the way NVIDIA's DLSS runs its own: through its Vulkan extension
// VK_NVX_binary_import, which takes a module built with NVIDIA's CUDA tools and records a launch of one of its kernels like a
// dispatch (D3D12OnVk::CreateCudaKernel and LaunchCudaKernel). No CUDA context, no interop, any driver that runs DLSS. The kernels
// reach buffers by their device addresses, passed as arguments. The network port runs a kernel with a known answer before it uses
// any (NetworkPort.cpp).
//
// The kernels are shaders/PortCuda.cu's, as modules in shaders/PortCuda.h: the network port's 3x3 convolutions on the
// tensor cores' int8 matrix multiply. Where they're supported they are what Auto runs (FrameGenerator.cpp
// PickWaveMatrix); DLSSG_TO_XEFG_CUDA=0 turns them off for good
namespace NvCuda
{
	// Whether device is of an NVIDIA GPU with tensor cores (RTX 20 and later, not the GTX 16 chips) whose driver has the extension
	bool Supported(ID3D12Device* device);

	// The address a kernel reaches buffer at, for its arguments. 0 if there is none
	uint64_t Address(ID3D12Resource* buffer);

	// A kernel created on a device, destroyed with this
	class Kernel
	{
	public:
		Kernel() = default;
		Kernel(Kernel&& other) noexcept;
		Kernel& operator=(Kernel&& other) noexcept;
		~Kernel();
		explicit operator bool() const { return handle != nullptr; }

	private:
		friend Kernel Create(ID3D12Device*, const char*, uint32_t);
		friend bool Launch(ID3D12GraphicsCommandList*, const Kernel&, uint32_t, uint32_t, std::span<const uint64_t>);
		Microsoft::WRL::ComPtr<ID3D12Device> device;
		void* handle = nullptr;
	};

	// The kernel name of shaders/PortCuda.cu (an extern "C" entry point) with blocks of threads threads. Empty if the
	// driver doesn't take it. Takes a few tenths of a millisecond; the first one of a process much longer
	Kernel Create(ID3D12Device* device, const char* name, uint32_t threads);

	// Records a launch of gridX x gridY blocks of kernel into list. arguments: the kernel's, all 64 bits wide; they
	// are copied. What the kernel reads has to be written and what it writes read behind UAV barriers, as with a
	// Dispatch. False if the driver refused it
	bool Launch(ID3D12GraphicsCommandList* list, const Kernel& kernel, uint32_t gridX, uint32_t gridY,
		std::span<const uint64_t> arguments);
} // namespace NvCuda
