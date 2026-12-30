// Trial, not to be merged: F5Low's Smooth as bytecode, and whether this compiler makes the ones that are there
#include "../third_party/optical_f5low/F5LowShaderBytecode.h"
#include "../third_party/optical_f5low/OpticalFlow_Hlsl.h"
#include <d3dcompiler.h>
#include <cstdio>
#include <cstring>
#include <initializer_list>
int main()
{
	FILE* out = std::fopen("smooth.txt", "wb");
	for (const char* entry : { "Down", "Match", "Median", "Global", "CameraModel", "Validate", "FloodStep", "FloodApply", "Smooth" })
	{
		ID3DBlob *code = nullptr, *says = nullptr;
		if (FAILED(D3DCompile(OpticalFlowHlsl::kSource, std::strlen(OpticalFlowHlsl::kSource), "OpticalFlow", nullptr, nullptr, entry, "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &says)))
		{ std::printf("%s\n", says ? static_cast<const char*>(says->GetBufferPointer()) : "?"); return 1; }
		const auto* had = F5LowShaderBytecode::Find("OpticalFlow", entry);
		const auto* bytes = static_cast<const unsigned char*>(code->GetBufferPointer());
		std::printf("%s: %zu bytes, %s\n", entry, code->GetBufferSize(), had && had->size == code->GetBufferSize() && !std::memcmp(had->code, bytes, had->size) ? "the same" : "another");
		if (std::strcmp(entry, "Smooth") == 0) std::fwrite(bytes, 1, code->GetBufferSize(), out);
	}
	std::fclose(out);
	return 0;
}
