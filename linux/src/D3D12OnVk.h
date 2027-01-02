// A D3D12 device on top of a Vulkan device, with just enough of D3D12 for XeFG, FrameGenerator and the network port:
// compute work, copies, timestamps and the resources they use. Compute shaders are translated from DXIL to SPIR-V with
// dxil-spirv, linked in statically.
//
// Our own images always stay in VK_IMAGE_LAYOUT_GENERAL and every barrier is a full memory barrier. Wrapped images
// take the layouts matching the D3D12 states their barriers name.
//
// Nothing is submitted to the game's queues: every command list records into the wrapped command buffer of the
// evaluation in progress, queues and fences complete right away.
#pragma once

#include "Vk.h"

#include "Platform.h"

#include <functional>
#include <span>
#include <string>

namespace D3D12OnVk
{
	// PCI vendors
	constexpr uint32_t Amd = 0x1002;
	constexpr uint32_t Nvidia = 0x10DE;

	struct DeviceInfo
	{
		PFN_vkGetInstanceProcAddr getInstanceProcAddr = nullptr;
		PFN_vkGetDeviceProcAddr getDeviceProcAddr = nullptr; // optional
		VkInstance instance = VK_NULL_HANDLE;
		VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
		VkDevice device = VK_NULL_HANDLE;
		// The device enabled VK_KHR_maintenance8, whose copies go between depth and color images
		bool depthColorCopies = false;
		// The device enabled shaderFloat16
		bool halfFloats = false;
	};

	// nullptr on failure, the log says why
	ID3D12Device* CreateDevice(const DeviceInfo& info);

	// A command list recording into commandBuffer, which must be in the recording state. It can't be closed or reset.
	// Command lists the device creates record into it too while it's alive
	ID3D12GraphicsCommandList* WrapCommandBuffer(ID3D12Device* device, VkCommandBuffer commandBuffer);

	bool IsDevice(ID3D12Device* device);

	// Shaders can take 16-bit floats: the device is known to have enabled them, or is RADV's, which compiles SPIR-V by
	// what the GPU can do
	bool HalfFloats(ID3D12Device* device);

	// and 16-bit integers, on RADV alone
	bool ShortIntegers(ID3D12Device* device);

	// The driver's name and version, like "radv, Mesa 26.3.2"
	std::string DriverInfo(ID3D12Device* device);

	// The PCI vendor of the device's GPU, as Vulkan reports it
	uint32_t VendorId(ID3D12Device* device);
	// The same vendor << 16 | the PCI device
	uint32_t PciIds(ID3D12Device* device);
	// and its name, empty for another device
	const char* DeviceName(ID3D12Device* device);

	// The device takes compute shaders as SPIR-V too, for the dll's own kernels: binding N of set 0 is root parameter N
	// of the pipeline's root signature, push constants its root constants, subgroups are of the kernel's
	// NetworkPort::SubgroupSize. Whether those can use int8 16x16x16 cooperative matrices (VK_KHR_cooperative_matrix)
	// and their element coordinates (VK_EXT_cooperative_matrix_maintenance1). DLSSG_TO_XEFG_COOPERATIVE_MATRIX=0 says no
	bool CooperativeMatrices(ID3D12Device* device);

	// Whether the network port's int8 dot product kernels run on the device: packed 4x8-bit signed dot products the GPU
	// accelerates (VK_KHR_shader_integer_dot_product) and compute subgroups of DotSubgroupSize. Preferred: they are
	// what the port runs unless told otherwise, on RDNA2 (GFX10.3), where they were made for; other GPUs only run them
	// when picked. Fallback: faster than XeFG's own shaders, so also where nothing better runs, on RDNA3 and RDNA4
	// (measured on an RX 9070 XT), but only on RADV: with AMD's Windows driver nobody has timed them there.
	// DLSSG_TO_XEFG_DOT=1 prefers them wherever they run, over cooperative matrices and CUDA kernels too, =0 says
	// they don't
	enum class DotProducts { None, Usable, Fallback, Preferred };
	constexpr const char* Name(DotProducts dots)
	{
		return dots == DotProducts::Preferred ? "preferred" : dots == DotProducts::Fallback ? "usable, better than XeFG's shaders"
			: dots == DotProducts::Usable ? "usable" : "no";
	}
	DotProducts IntegerDotProducts(ID3D12Device* device);

	// The subgroup size of the dot product kernels the port runs on the device: 64 on AMD's GFX11 on (RDNA3, RDNA4:
	// faster there), 32 on the others, among them the older AMD ones that run wave64 in two passes.
	// DLSSG_TO_XEFG_DOT_WAVE=32 or 64 picks one, as far as the GPU has it
	uint32_t DotSubgroupSize(ID3D12Device* device);

	struct DotSupport
	{
		DotProducts dots = DotProducts::None;
		uint32_t subgroupSize = 32;
	};

	// IntegerDotProducts and DotSubgroupSize by what the GPU of physicalDevice has, whatever a device of it enabled
	DotSupport GpuDotProducts(PFN_vkGetInstanceProcAddr getInstanceProcAddr, VkInstance instance,
		VkPhysicalDevice physicalDevice);

	// DLSSG_TO_XEFG_DOT and DLSSG_TO_XEFG_DOT_WAVE applied to a GPU's dot products (dots), which run with subgroups of
	// minSize to maxSize: Preferred with DOT=1, None with DOT=0; subgroups of DOT_WAVE, else size, as far as the GPU has
	// them
	DotSupport DotSettings(DotProducts dots, uint32_t size, uint32_t minSize, uint32_t maxSize);

	// CUDA kernels can be created on the device and launched in its command buffers, as NVAPI's cubin calls do on
	// D3D12 (NvCuda.h), through VK_NVX_binary_import: the GPU is NVIDIA's, lists the extension and has
	// bufferDeviceAddress, and the device enabled both. Enabled: what DeviceInfo::cudaKernels says; where that is
	// Unknown, that the device resolves the commands (vkGetDeviceProcAddr has none of an extension that isn't
	// enabled), which is all Vulkan tells about a device someone else created
	bool CudaKernels(ID3D12Device* device);

	// The kernel name of module, a fatbin as NVAPI takes it, with blocks of threads threads. Null if the driver doesn't
	// take it, the log says why. Destroyed with DestroyCudaKernel, before the device is
	void* CreateCudaKernel(ID3D12Device* device, const void* module, size_t size, const char* name, uint32_t threads);
	void DestroyCudaKernel(ID3D12Device* device, void* kernel);

	// Records a launch of gridX x gridY blocks of kernel into list, between two full memory barriers: all that was
	// recorded before it is done and visible to it, what it writes is to all that comes after it. arguments: the
	// kernel's, 64 bits each, handed to the driver while this records
	void LaunchCudaKernel(ID3D12GraphicsCommandList* list, void* kernel, uint32_t gridX, uint32_t gridY,
		std::span<const uint64_t> arguments);

	bool IsResource(ID3D12Resource* resource);

	// The address a CUDA kernel reaches buffer at (VK_KHR_buffer_device_address), on a device with CudaKernels; 0 if
	// there is none. GetGPUVirtualAddress is another one, made up for this layer's root descriptors
	uint64_t KernelAddress(ID3D12Resource* buffer);

	// Releases what the device kept alive for command buffers the GPU may still run, once it's idle
	void ReleaseHeld(ID3D12Device* device);

	// A 2D image the caller owns, in layout. Barriers have to say the D3D12 state for it: StateLayout in D3D12OnVk.cpp
	ID3D12Resource* WrapImage(ID3D12Device* device, VkImage image, VkFormat format, uint32_t width, uint32_t height,
		bool unorderedAccess, VkImageLayout layout);

	// Sets a buffer of the caller's to value, size bytes from its start, visible to all that comes after it
	void FillBuffer(ID3D12GraphicsCommandList* list, VkBuffer buffer, VkDeviceSize size, uint32_t value);
} // namespace D3D12OnVk
