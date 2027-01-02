#include "NvCuda.h"

#include "D3D12OnVk.h"
#include "Log.h"
#include "Settings.h"
#include "shaders/PortCuda.h"

#include <atomic>
#include <cstring>
#include <string>
#include <string_view>
#include <type_traits>

namespace
{
	// Turing without tensor cores, where the matrix multiply runs but far slower than what it replaces: TU117
	// (GTX 1650, MX450 ..), TU116 (GTX 1650 SUPER to 1660 Ti), and the GTX cards on TU106, which aren't known to
	// have theirs enabled. pci: the GPU's PCI device id
	constexpr bool NoTensorCores(uint32_t pci)
	{
		return (pci >= 0x1F80 && pci <= 0x1FFF) || (pci >= 0x2180 && pci <= 0x21FF) || pci == 0x1F09 || pci == 0x1F0A ||
			pci == 0x1F0B;
	}

} // namespace

bool NvCuda::Supported(ID3D12Device* device)
{
	static const bool off = []
		{
			if (!Settings::Off("CUDA"))
				return false;
			Log::Info("CUDA kernels: off (DLSSG_TO_XEFG_CUDA=0)");
			return true;
		}();
	if (off)
		return false;

	// Which architecture's kernels the driver picks the self-test tells
	const uint32_t pci = D3D12OnVk::PciIds(device) & 0xFFFF;
	const bool kernels = D3D12OnVk::CudaKernels(device), ok = kernels && !NoTensorCores(pci);
	static std::atomic<ID3D12Device*> said = nullptr;
	if (said.exchange(device) != device)
		Log::Info("CUDA kernels: {} (PCI device {:04X}{})", ok ? "available on this device" : kernels
			? "not for this GPU" : "not on this device", pci, kernels && !ok ? ", no tensor cores" : "");
	return ok;
}

uint64_t NvCuda::Address(ID3D12Resource* buffer) { return D3D12OnVk::KernelAddress(buffer); }

NvCuda::Kernel::Kernel(Kernel&& other) noexcept : device(std::move(other.device)), handle(other.handle)
{
	other.handle = nullptr;
}

NvCuda::Kernel& NvCuda::Kernel::operator=(Kernel&& other) noexcept
{
	if (this != &other)
	{
		if (handle)
			D3D12OnVk::DestroyCudaKernel(device.Get(), handle);
		device = std::move(other.device);
		handle = other.handle;
		other.handle = nullptr;
	}
	return *this;
}

NvCuda::Kernel::~Kernel()
{
	if (handle)
		D3D12OnVk::DestroyCudaKernel(device.Get(), handle);
}

NvCuda::Kernel NvCuda::Create(ID3D12Device* device, const char* name, uint32_t threads)
{
	// A conv kernel has a module of its own, the others share "util"
	const auto find = [](std::string_view wanted) -> const PortCudaModule*
		{
			for (const auto& m : PortCudaModules)
				if (wanted == m.name)
					return &m;
			return nullptr;
		};
	const PortCudaModule* module = find(name);
	if (!module)
		module = find("util");

	Kernel kernel;
	// D3D12OnVk logs what the driver says to it
	if (void* const created = module ? D3D12OnVk::CreateCudaKernel(device, module->fatbin, module->size, name, threads) : nullptr)
	{
		kernel.device = device;
		kernel.handle = created;
	}
	return kernel;
}

bool NvCuda::Launch(ID3D12GraphicsCommandList* list, const Kernel& kernel, uint32_t gridX, uint32_t gridY,
	std::span<const uint64_t> arguments)
{
	if (!kernel.handle || !gridX || !gridY)
		return false;
	D3D12OnVk::LaunchCudaKernel(list, kernel.handle, gridX, gridY, arguments);
	return true;
}
