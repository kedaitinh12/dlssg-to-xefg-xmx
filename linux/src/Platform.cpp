#include "Platform.h"

#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <system_error>

std::filesystem::path ThisModulePath()
{
	Dl_info info{};
	if (!dladdr(reinterpret_cast<void*>(&ThisModulePath), &info) || !info.dli_fname)
		return {};
	std::error_code error;
	// Not canonical: a link in custom/<name>/dlssg has its libxess_fg.dll next to it
	const auto path = std::filesystem::absolute(info.dli_fname, error);
	return error ? std::filesystem::path(info.dli_fname) : path;
}

std::filesystem::path WritablePath(const char* extension)
{
	auto path = ThisModulePath().replace_filename(std::string("XeMFG") + extension);
	if (access(path.parent_path().c_str(), W_OK) == 0)
		return path;

	const char* state = std::getenv("XDG_STATE_HOME");
	const char* home = std::getenv("HOME");
	const auto folder = (state && *state == '/' ? std::filesystem::path(state) : std::filesystem::path(home ? home : "/tmp") / ".local/state") /
		"XeMFG";
	std::error_code error;
	std::filesystem::create_directories(folder, error);
	return folder / path.filename();
}

void PinThisModule()
{
	// The handle is never closed
	static void* const pinned = dlopen(ThisModulePath().c_str(), RTLD_NOW | RTLD_NOLOAD | RTLD_NODELETE);
	(void)pinned;
}

// The interfaces' ids, which __uuidof stands for
#define ID_OF(i) template <> const GUID& __wsl_stub_uuidof<i>() { return IID_##i; }
ID_OF(ID3D12Object) ID_OF(ID3D12DeviceChild) ID_OF(ID3D12Pageable) ID_OF(ID3D12Heap) ID_OF(ID3D12Resource) ID_OF(ID3D12DescriptorHeap)
ID_OF(ID3D12RootSignature) ID_OF(ID3D12PipelineState) ID_OF(ID3D12Fence) ID_OF(ID3D12QueryHeap) ID_OF(ID3D12CommandAllocator)
ID_OF(ID3D12CommandList) ID_OF(ID3D12GraphicsCommandList) ID_OF(ID3D12GraphicsCommandList1) ID_OF(ID3D12GraphicsCommandList2)
ID_OF(ID3D12CommandQueue) ID_OF(ID3D12Device) ID_OF(ID3D12Device1) ID_OF(ID3D12VersionedRootSignatureDeserializer)
