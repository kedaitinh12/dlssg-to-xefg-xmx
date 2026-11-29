// Minimal D3DCompiler stub for Linux syntax checks (tests/vulkan_runtime/check_syntax.sh).
#pragma once
#include "d3d12.h"

struct ID3DBlob : IUnknown
{
	virtual void* GetBufferPointer() = 0;
	virtual SIZE_T GetBufferSize() = 0;
};
using ID3D10Blob = ID3DBlob;

struct D3D_SHADER_MACRO
{
	LPCSTR Name;
	LPCSTR Definition;
};

struct ID3DInclude;

#define D3DCOMPILE_OPTIMIZATION_LEVEL3 (1 << 15)

extern "C++"
{
	HRESULT D3DCompile(LPCVOID pSrcData, SIZE_T SrcDataSize, LPCSTR pSourceName,
		const D3D_SHADER_MACRO* pDefines, ID3DInclude* pInclude, LPCSTR pEntrypoint,
		LPCSTR pTarget, UINT Flags1, UINT Flags2, ID3DBlob** ppCode, ID3DBlob** ppErrorMsgs);
}
