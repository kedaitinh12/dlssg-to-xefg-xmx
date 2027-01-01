// The subset of D3D12 and DXGI the Windows-only sources and the headers they include use, with the real layouts
// where the sources build a structure by position (tests/vulkan_runtime/check_syntax.sh).
#pragma once
#include "Windows.h"

#include <cstdint>

using UINT64 = uint64_t;
using UINT32 = uint32_t;
using UINT16 = uint16_t;
using UINT8 = uint8_t;
using INT64 = int64_t;
using INT32 = int32_t;
using D3D12_GPU_VIRTUAL_ADDRESS = UINT64;

enum DXGI_FORMAT : UINT
{
	DXGI_FORMAT_UNKNOWN = 0,
	DXGI_FORMAT_R32G32B32A32_TYPELESS = 1,
	DXGI_FORMAT_R32G32B32A32_FLOAT = 2,
	DXGI_FORMAT_R32G32B32A32_UINT = 3,
	DXGI_FORMAT_R32G32B32A32_SINT = 4,
	DXGI_FORMAT_R16G16B16A16_TYPELESS = 9,
	DXGI_FORMAT_R16G16B16A16_FLOAT = 10,
	DXGI_FORMAT_R16G16B16A16_UNORM = 11,
	DXGI_FORMAT_R16G16B16A16_UINT = 12,
	DXGI_FORMAT_R16G16B16A16_SNORM = 13,
	DXGI_FORMAT_R16G16B16A16_SINT = 14,
	DXGI_FORMAT_R32G32_TYPELESS = 15,
	DXGI_FORMAT_R32G32_FLOAT = 16,
	DXGI_FORMAT_R32G32_UINT = 17,
	DXGI_FORMAT_R32G32_SINT = 18,
	DXGI_FORMAT_R32G8X24_TYPELESS = 19,
	DXGI_FORMAT_D32_FLOAT_S8X24_UINT = 20,
	DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS = 21,
	DXGI_FORMAT_R10G10B10A2_TYPELESS = 23,
	DXGI_FORMAT_R10G10B10A2_UNORM = 24,
	DXGI_FORMAT_R10G10B10A2_UINT = 25,
	DXGI_FORMAT_R11G11B10_FLOAT = 26,
	DXGI_FORMAT_R8G8B8A8_TYPELESS = 27,
	DXGI_FORMAT_R8G8B8A8_UNORM = 28,
	DXGI_FORMAT_R8G8B8A8_UNORM_SRGB = 29,
	DXGI_FORMAT_R8G8B8A8_UINT = 30,
	DXGI_FORMAT_R8G8B8A8_SNORM = 31,
	DXGI_FORMAT_R8G8B8A8_SINT = 32,
	DXGI_FORMAT_R16G16_TYPELESS = 33,
	DXGI_FORMAT_R16G16_FLOAT = 34,
	DXGI_FORMAT_R16G16_UNORM = 35,
	DXGI_FORMAT_R16G16_UINT = 36,
	DXGI_FORMAT_R16G16_SNORM = 37,
	DXGI_FORMAT_R16G16_SINT = 38,
	DXGI_FORMAT_R32_TYPELESS = 39,
	DXGI_FORMAT_D32_FLOAT = 40,
	DXGI_FORMAT_R32_FLOAT = 41,
	DXGI_FORMAT_R32_UINT = 42,
	DXGI_FORMAT_R32_SINT = 43,
	DXGI_FORMAT_R24G8_TYPELESS = 44,
	DXGI_FORMAT_D24_UNORM_S8_UINT = 45,
	DXGI_FORMAT_R24_UNORM_X8_TYPELESS = 46,
	DXGI_FORMAT_R8G8_TYPELESS = 48,
	DXGI_FORMAT_R8G8_UNORM = 49,
	DXGI_FORMAT_R8G8_UINT = 50,
	DXGI_FORMAT_R8G8_SNORM = 51,
	DXGI_FORMAT_R8G8_SINT = 52,
	DXGI_FORMAT_R16_TYPELESS = 53,
	DXGI_FORMAT_R16_FLOAT = 54,
	DXGI_FORMAT_D16_UNORM = 55,
	DXGI_FORMAT_R16_UNORM = 56,
	DXGI_FORMAT_R16_UINT = 57,
	DXGI_FORMAT_R16_SNORM = 58,
	DXGI_FORMAT_R16_SINT = 59,
	DXGI_FORMAT_R8_TYPELESS = 60,
	DXGI_FORMAT_R8_UNORM = 61,
	DXGI_FORMAT_R8_UINT = 62,
	DXGI_FORMAT_R8_SNORM = 63,
	DXGI_FORMAT_R8_SINT = 64,
	DXGI_FORMAT_B8G8R8A8_UNORM = 87,
	DXGI_FORMAT_B8G8R8A8_TYPELESS = 90,
	DXGI_FORMAT_B8G8R8A8_UNORM_SRGB = 91,
	DXGI_FORMAT_B8G8R8X8_UNORM = 88,
	DXGI_FORMAT_B8G8R8X8_TYPELESS = 92,
	DXGI_FORMAT_B8G8R8X8_UNORM_SRGB = 93,
};

struct DXGI_SAMPLE_DESC
{
	UINT Count;
	UINT Quality;
};

struct IUnknown
{
	virtual unsigned long AddRef() = 0;
	virtual unsigned long Release() = 0;
	virtual HRESULT QueryInterface(REFIID, void**) = 0;
};

enum D3D12_RESOURCE_DIMENSION
{
	D3D12_RESOURCE_DIMENSION_UNKNOWN = 0,
	D3D12_RESOURCE_DIMENSION_BUFFER = 1,
	D3D12_RESOURCE_DIMENSION_TEXTURE1D = 2,
	D3D12_RESOURCE_DIMENSION_TEXTURE2D = 3,
	D3D12_RESOURCE_DIMENSION_TEXTURE3D = 4,
};

enum D3D12_TEXTURE_LAYOUT
{
	D3D12_TEXTURE_LAYOUT_UNKNOWN = 0,
	D3D12_TEXTURE_LAYOUT_ROW_MAJOR = 1,
};

enum D3D12_RESOURCE_FLAGS
{
	D3D12_RESOURCE_FLAG_NONE = 0,
	D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET = 0x1,
	D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL = 0x2,
	D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS = 0x4,
	D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE = 0x8,
	D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS = 0x20,
};
inline constexpr D3D12_RESOURCE_FLAGS operator|(D3D12_RESOURCE_FLAGS a, D3D12_RESOURCE_FLAGS b) { return static_cast<D3D12_RESOURCE_FLAGS>(static_cast<UINT>(a) | static_cast<UINT>(b)); }
inline constexpr D3D12_RESOURCE_FLAGS& operator|=(D3D12_RESOURCE_FLAGS& a, D3D12_RESOURCE_FLAGS b) { a = a | b; return a; }
inline constexpr D3D12_RESOURCE_FLAGS operator&(D3D12_RESOURCE_FLAGS a, D3D12_RESOURCE_FLAGS b) { return static_cast<D3D12_RESOURCE_FLAGS>(static_cast<UINT>(a) & static_cast<UINT>(b)); }
inline constexpr D3D12_RESOURCE_FLAGS& operator&=(D3D12_RESOURCE_FLAGS& a, D3D12_RESOURCE_FLAGS b) { a = a & b; return a; }
inline constexpr D3D12_RESOURCE_FLAGS operator~(D3D12_RESOURCE_FLAGS a) { return static_cast<D3D12_RESOURCE_FLAGS>(~static_cast<UINT>(a)); }

enum D3D12_RESOURCE_STATES
{
	D3D12_RESOURCE_STATE_COMMON = 0,
	D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER = 0x1,
	D3D12_RESOURCE_STATE_INDEX_BUFFER = 0x2,
	D3D12_RESOURCE_STATE_RENDER_TARGET = 0x4,
	D3D12_RESOURCE_STATE_UNORDERED_ACCESS = 0x8,
	D3D12_RESOURCE_STATE_DEPTH_WRITE = 0x10,
	D3D12_RESOURCE_STATE_DEPTH_READ = 0x20,
	D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE = 0x40,
	D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE = 0x80,
	D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT = 0x200,
	D3D12_RESOURCE_STATE_COPY_DEST = 0x400,
	D3D12_RESOURCE_STATE_COPY_SOURCE = 0x800,
	D3D12_RESOURCE_STATE_GENERIC_READ = 0x1 | 0x2 | 0x40 | 0x80 | 0x200 | 0x800,
	D3D12_RESOURCE_STATE_PRESENT = 0,
	D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE = 0x40 | 0x80,
};
constexpr D3D12_RESOURCE_STATES operator|(D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b)
{
	return static_cast<D3D12_RESOURCE_STATES>(static_cast<int>(a) | static_cast<int>(b));
}


enum D3D12_HEAP_TYPE
{
	D3D12_HEAP_TYPE_DEFAULT = 1,
	D3D12_HEAP_TYPE_UPLOAD = 2,
	D3D12_HEAP_TYPE_READBACK = 3,
	D3D12_HEAP_TYPE_CUSTOM = 4,
};

enum D3D12_HEAP_FLAGS
{
	D3D12_HEAP_FLAG_NONE = 0,
	D3D12_HEAP_FLAG_SHARED = 0x1,
};

enum D3D12_FENCE_FLAGS
{
	D3D12_FENCE_FLAG_NONE = 0,
	D3D12_FENCE_FLAG_SHARED = 0x1,
};

enum D3D12_COMMAND_LIST_TYPE
{
	D3D12_COMMAND_LIST_TYPE_DIRECT = 0,
	D3D12_COMMAND_LIST_TYPE_BUNDLE = 1,
	D3D12_COMMAND_LIST_TYPE_COMPUTE = 2,
	D3D12_COMMAND_LIST_TYPE_COPY = 3,
};

struct D3D12_COMMAND_QUEUE_DESC
{
	D3D12_COMMAND_LIST_TYPE Type;
	INT Priority;
	UINT Flags;
	UINT NodeMask;
};

#define D3D12_COMMAND_QUEUE_FLAG_NONE 0
#define D3D12_COMMAND_QUEUE_PRIORITY_NORMAL 0

struct D3D12_HEAP_PROPERTIES
{
	D3D12_HEAP_TYPE Type;
	int CPUPageProperty;
	int MemoryPoolPreference;
	UINT CreationNodeMask;
	UINT VisibleNodeMask;
};

struct D3D12_RESOURCE_DESC
{
	D3D12_RESOURCE_DIMENSION Dimension;
	UINT64 Alignment;
	UINT64 Width;
	UINT Height;
	UINT16 DepthOrArraySize;
	UINT16 MipLevels;
	DXGI_FORMAT Format;
	DXGI_SAMPLE_DESC SampleDesc;
	D3D12_TEXTURE_LAYOUT Layout;
	D3D12_RESOURCE_FLAGS Flags;
};

struct D3D12_CLEAR_VALUE;

enum D3D12_RESOURCE_BARRIER_TYPE
{
	D3D12_RESOURCE_BARRIER_TYPE_TRANSITION = 0,
	D3D12_RESOURCE_BARRIER_TYPE_ALIASING = 1,
	D3D12_RESOURCE_BARRIER_TYPE_UAV = 2,
};

enum D3D12_RESOURCE_BARRIER_FLAGS
{
	D3D12_RESOURCE_BARRIER_FLAG_NONE = 0,
};

#define D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES 0xffffffffu
#define D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING 5768u
#define D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND 0xffffffffu
#define D3D12_TEXTURE_DATA_PITCH_ALIGNMENT 256u
#define D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT 512u

struct ID3D12Resource;

struct D3D12_RESOURCE_TRANSITION_BARRIER
{
	ID3D12Resource* pResource;
	UINT Subresource;
	D3D12_RESOURCE_STATES StateBefore;
	D3D12_RESOURCE_STATES StateAfter;
};

struct D3D12_RESOURCE_UAV_BARRIER
{
	ID3D12Resource* pResource;
};

struct D3D12_RESOURCE_BARRIER
{
	D3D12_RESOURCE_BARRIER_TYPE Type;
	D3D12_RESOURCE_BARRIER_FLAGS Flags;
	union
	{
		D3D12_RESOURCE_TRANSITION_BARRIER Transition;
		D3D12_RESOURCE_UAV_BARRIER UAV;
	};
};

enum D3D12_DESCRIPTOR_RANGE_TYPE
{
	D3D12_DESCRIPTOR_RANGE_TYPE_SRV = 0,
	D3D12_DESCRIPTOR_RANGE_TYPE_UAV = 1,
	D3D12_DESCRIPTOR_RANGE_TYPE_CBV = 2,
	D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER = 3,
};

struct D3D12_DESCRIPTOR_RANGE
{
	D3D12_DESCRIPTOR_RANGE_TYPE RangeType;
	UINT NumDescriptors;
	UINT BaseShaderRegister;
	UINT RegisterSpace;
	UINT OffsetInDescriptorsFromTableStart;
};

enum D3D12_ROOT_PARAMETER_TYPE
{
	D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE = 0,
	D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS = 1,
	D3D12_ROOT_PARAMETER_TYPE_CBV = 2,
	D3D12_ROOT_PARAMETER_TYPE_SRV = 3,
	D3D12_ROOT_PARAMETER_TYPE_UAV = 4,
};

enum D3D12_SHADER_VISIBILITY
{
	D3D12_SHADER_VISIBILITY_ALL = 0,
};

struct D3D12_ROOT_DESCRIPTOR_TABLE
{
	UINT NumDescriptorRanges;
	const D3D12_DESCRIPTOR_RANGE* pDescriptorRanges;
};

struct D3D12_ROOT_CONSTANTS
{
	UINT ShaderRegister;
	UINT RegisterSpace;
	UINT Num32BitValues;
};

struct D3D12_ROOT_DESCRIPTOR
{
	UINT ShaderRegister;
	UINT RegisterSpace;
};

struct D3D12_ROOT_PARAMETER
{
	D3D12_ROOT_PARAMETER_TYPE ParameterType;
	union
	{
		D3D12_ROOT_DESCRIPTOR_TABLE DescriptorTable;
		D3D12_ROOT_CONSTANTS Constants;
		D3D12_ROOT_DESCRIPTOR Descriptor;
	};
	D3D12_SHADER_VISIBILITY ShaderVisibility;
};

enum D3D12_ROOT_SIGNATURE_FLAGS
{
	D3D12_ROOT_SIGNATURE_FLAG_NONE = 0,
};

enum D3D12_FILTER { D3D12_FILTER_MIN_MAG_MIP_LINEAR = 0x15 };
enum D3D12_TEXTURE_ADDRESS_MODE { D3D12_TEXTURE_ADDRESS_MODE_CLAMP = 3 };
enum D3D12_COMPARISON_FUNC { D3D12_COMPARISON_FUNC_NEVER = 1 };
enum D3D12_STATIC_BORDER_COLOR { D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK = 0 };
#define D3D12_FLOAT32_MAX (3.402823466e+38f)

struct D3D12_STATIC_SAMPLER_DESC
{
	D3D12_FILTER Filter;
	D3D12_TEXTURE_ADDRESS_MODE AddressU;
	D3D12_TEXTURE_ADDRESS_MODE AddressV;
	D3D12_TEXTURE_ADDRESS_MODE AddressW;
	FLOAT MipLODBias;
	UINT MaxAnisotropy;
	D3D12_COMPARISON_FUNC ComparisonFunc;
	D3D12_STATIC_BORDER_COLOR BorderColor;
	FLOAT MinLOD;
	FLOAT MaxLOD;
	UINT ShaderRegister;
	UINT RegisterSpace;
	D3D12_SHADER_VISIBILITY ShaderVisibility;
};

struct D3D12_ROOT_SIGNATURE_DESC
{
	UINT NumParameters;
	const D3D12_ROOT_PARAMETER* pParameters;
	UINT NumStaticSamplers;
	const D3D12_STATIC_SAMPLER_DESC* pStaticSamplers;
	D3D12_ROOT_SIGNATURE_FLAGS Flags;
};

enum D3D_ROOT_SIGNATURE_VERSION
{
	D3D_ROOT_SIGNATURE_VERSION_1 = 0x1,
	D3D_ROOT_SIGNATURE_VERSION_1_0 = 0x1,
	D3D_ROOT_SIGNATURE_VERSION_1_1 = 0x2,
};

struct D3D12_DESCRIPTOR_RANGE1
{
	D3D12_DESCRIPTOR_RANGE_TYPE RangeType;
	UINT NumDescriptors;
	UINT BaseShaderRegister;
	UINT RegisterSpace;
	UINT Flags;
	UINT OffsetInDescriptorsFromTableStart;
};

struct D3D12_ROOT_DESCRIPTOR_TABLE1
{
	UINT NumDescriptorRanges;
	const D3D12_DESCRIPTOR_RANGE1* pDescriptorRanges;
};

struct D3D12_ROOT_DESCRIPTOR1
{
	UINT ShaderRegister;
	UINT RegisterSpace;
	UINT Flags;
};

struct D3D12_ROOT_PARAMETER1
{
	D3D12_ROOT_PARAMETER_TYPE ParameterType;
	union
	{
		D3D12_ROOT_DESCRIPTOR_TABLE1 DescriptorTable;
		D3D12_ROOT_CONSTANTS Constants;
		D3D12_ROOT_DESCRIPTOR1 Descriptor;
	};
	D3D12_SHADER_VISIBILITY ShaderVisibility;
};

struct D3D12_ROOT_SIGNATURE_DESC1
{
	UINT NumParameters;
	const D3D12_ROOT_PARAMETER1* pParameters;
	UINT NumStaticSamplers;
	const void* pStaticSamplers;
	D3D12_ROOT_SIGNATURE_FLAGS Flags;
};

struct D3D12_VERSIONED_ROOT_SIGNATURE_DESC
{
	D3D_ROOT_SIGNATURE_VERSION Version;
	union
	{
		D3D12_ROOT_SIGNATURE_DESC Desc_1_0;
		D3D12_ROOT_SIGNATURE_DESC1 Desc_1_1;
	};
};

struct ID3D12VersionedRootSignatureDeserializer : IUnknown
{
	virtual HRESULT STDMETHODCALLTYPE GetRootSignatureDescAtVersion(
		D3D_ROOT_SIGNATURE_VERSION convertToVersion,
		const D3D12_VERSIONED_ROOT_SIGNATURE_DESC** ppDesc) = 0;
	virtual const D3D12_VERSIONED_ROOT_SIGNATURE_DESC* STDMETHODCALLTYPE GetUnconvertedRootSignatureDesc() = 0;
};

struct D3D12_SHADER_BYTECODE
{
	const void* pShaderBytecode;
	SIZE_T BytecodeLength;
};

struct D3D12_CACHED_PIPELINE_STATE
{
	const void* pCachedBlob;
	SIZE_T CachedBlobSizeInBytes;
};

enum D3D12_PIPELINE_STATE_FLAGS
{
	D3D12_PIPELINE_STATE_FLAG_NONE = 0,
};

struct ID3D12RootSignature;

struct D3D12_COMPUTE_PIPELINE_STATE_DESC
{
	ID3D12RootSignature* pRootSignature;
	D3D12_SHADER_BYTECODE CS;
	UINT NodeMask;
	D3D12_CACHED_PIPELINE_STATE CachedPSO;
	D3D12_PIPELINE_STATE_FLAGS Flags;
};

enum D3D12_FEATURE
{
	D3D12_FEATURE_D3D12_OPTIONS = 0,
	D3D12_FEATURE_ARCHITECTURE = 1,
	D3D12_FEATURE_FEATURE_LEVELS = 2,
	D3D12_FEATURE_FORMAT_SUPPORT = 3,
	D3D12_FEATURE_SHADER_MODEL = 7,
	D3D12_FEATURE_D3D12_OPTIONS1 = 8,
	D3D12_FEATURE_D3D12_OPTIONS4 = 23,
	D3D12_FEATURE_D3D12_OPTIONS9 = 37,
};

enum D3D_SHADER_MODEL
{
	D3D_SHADER_MODEL_5_1 = 0x51,
	D3D_SHADER_MODEL_6_0 = 0x60,
	D3D_SHADER_MODEL_6_1 = 0x61,
	D3D_SHADER_MODEL_6_2 = 0x62,
	D3D_SHADER_MODEL_6_3 = 0x63,
	D3D_SHADER_MODEL_6_4 = 0x64,
	D3D_SHADER_MODEL_6_5 = 0x65,
	D3D_SHADER_MODEL_6_6 = 0x66,
	D3D_SHADER_MODEL_6_7 = 0x67,
	D3D_SHADER_MODEL_6_8 = 0x68,
	D3D_SHADER_MODEL_6_9 = 0x69,
};

enum D3D12_WAVE_MMA_TIER
{
	D3D12_WAVE_MMA_TIER_NOT_SUPPORTED = 0,
	D3D12_WAVE_MMA_TIER_1_0 = 10,
};

struct D3D12_FEATURE_DATA_ARCHITECTURE
{
	UINT NodeIndex;
	BOOL TileBasedRenderer;
	BOOL UMA;
	BOOL CacheCoherentUMA;
};

struct D3D12_FEATURE_DATA_SHADER_MODEL
{
	D3D_SHADER_MODEL HighestShaderModel;
};

struct D3D12_FEATURE_DATA_D3D12_OPTIONS1
{
	BOOL WaveOps;
	UINT WaveLaneCountMin;
	UINT WaveLaneCountMax;
	UINT TotalLaneCount;
	BOOL ExpandedComputeResourceStates;
	BOOL Int64ShaderOps;
};

struct D3D12_FEATURE_DATA_D3D12_OPTIONS4
{
	BOOL MSAA64KBAlignedTextureSupported;
	UINT SharedResourceCompatibilityTier;
	BOOL Native16BitShaderOpsSupported;
};

struct D3D12_FEATURE_DATA_D3D12_OPTIONS9
{
	BOOL MeshShaderPipelineStatsSupported;
	BOOL MeshShaderSupportsFullRangeRenderTargetArrayIndex;
	BOOL AtomicInt64OnTypedResourceSupported;
	BOOL AtomicInt64OnGroupSharedSupported;
	BOOL DerivativesInMeshAndAmplificationShadersSupported;
	D3D12_WAVE_MMA_TIER WaveMMATier;
};

struct D3D12_FEATURE_DATA_D3D12_OPTIONS
{
	BOOL DoublePrecisionFloatShaderOps;
	BOOL OutputMergerLogicOp;
	int MinPrecisionSupport;
	int TiledResourcesTier;
	int ResourceBindingTier;
	BOOL PSSpecifiedStencilRefSupported;
	BOOL TypedUAVLoadAdditionalFormats;
	BOOL ROVsSupported;
	int ConservativeRasterizationTier;
	UINT MaxGPUVirtualAddressBitsPerResource;
	BOOL StandardSwizzle64KBSupported;
	int CrossNodeSharingTier;
	BOOL CrossAdapterRowMajorTextureSupported;
	BOOL VPAndRTArrayIndexFromAnyShaderFeedingRasterizerSupportedWithoutGSEmulation;
	int ResourceHeapTier;
};

enum D3D12_FORMAT_SUPPORT1 : UINT
{
	D3D12_FORMAT_SUPPORT1_NONE = 0,
	D3D12_FORMAT_SUPPORT1_SHADER_LOAD = 0x100,
	D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW = 0x10000,
};

enum D3D12_FORMAT_SUPPORT2 : UINT
{
	D3D12_FORMAT_SUPPORT2_NONE = 0,
	D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD = 0x40,
	D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE = 0x80,
};
inline constexpr D3D12_FORMAT_SUPPORT2 operator|(D3D12_FORMAT_SUPPORT2 a, D3D12_FORMAT_SUPPORT2 b) { return static_cast<D3D12_FORMAT_SUPPORT2>(static_cast<UINT>(a) | static_cast<UINT>(b)); }

struct D3D12_FEATURE_DATA_FORMAT_SUPPORT
{
	DXGI_FORMAT Format;
	D3D12_FORMAT_SUPPORT1 Support1;
	D3D12_FORMAT_SUPPORT2 Support2;
};

enum D3D12_DESCRIPTOR_HEAP_TYPE
{
	D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV = 0,
	D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER = 1,
	D3D12_DESCRIPTOR_HEAP_TYPE_RTV = 2,
	D3D12_DESCRIPTOR_HEAP_TYPE_DSV = 3,
};

enum D3D12_DESCRIPTOR_HEAP_FLAGS
{
	D3D12_DESCRIPTOR_HEAP_FLAG_NONE = 0,
	D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE = 0x1,
};

struct D3D12_DESCRIPTOR_HEAP_DESC
{
	D3D12_DESCRIPTOR_HEAP_TYPE Type;
	UINT NumDescriptors;
	D3D12_DESCRIPTOR_HEAP_FLAGS Flags;
	UINT NodeMask;
};

struct D3D12_CPU_DESCRIPTOR_HANDLE
{
	SIZE_T ptr;
};

struct D3D12_GPU_DESCRIPTOR_HANDLE
{
	UINT64 ptr;
};

enum D3D12_SRV_DIMENSION
{
	D3D12_SRV_DIMENSION_UNKNOWN = 0,
	D3D12_SRV_DIMENSION_BUFFER = 1,
	D3D12_SRV_DIMENSION_TEXTURE2D = 4,
	D3D12_SRV_DIMENSION_TEXTURE2DARRAY = 5,
};

struct D3D12_TEX2D_SRV
{
	UINT MostDetailedMip;
	UINT MipLevels;
	UINT PlaneSlice;
	FLOAT ResourceMinLODClamp;
};

enum D3D12_BUFFER_SRV_FLAGS : UINT { D3D12_BUFFER_SRV_FLAG_NONE = 0, D3D12_BUFFER_SRV_FLAG_RAW = 1 };

struct D3D12_BUFFER_SRV
{
	UINT64 FirstElement;
	UINT NumElements;
	UINT StructureByteStride;
	D3D12_BUFFER_SRV_FLAGS Flags;
};

struct D3D12_TEX2D_ARRAY_SRV
{
	UINT MostDetailedMip;
	UINT MipLevels;
	UINT FirstArraySlice;
	UINT ArraySize;
	UINT PlaneSlice;
	FLOAT ResourceMinLODClamp;
};

struct D3D12_SHADER_RESOURCE_VIEW_DESC
{
	DXGI_FORMAT Format;
	D3D12_SRV_DIMENSION ViewDimension;
	UINT Shader4ComponentMapping;
	union
	{
		D3D12_BUFFER_SRV Buffer;
		D3D12_TEX2D_SRV Texture2D;
		D3D12_TEX2D_ARRAY_SRV Texture2DArray;
	};
};

enum D3D12_UAV_DIMENSION
{
	D3D12_UAV_DIMENSION_UNKNOWN = 0,
	D3D12_UAV_DIMENSION_BUFFER = 1,
	D3D12_UAV_DIMENSION_TEXTURE2D = 4,
	D3D12_UAV_DIMENSION_TEXTURE2DARRAY = 5,
};

enum D3D12_BUFFER_UAV_FLAGS : UINT { D3D12_BUFFER_UAV_FLAG_NONE = 0, D3D12_BUFFER_UAV_FLAG_RAW = 1 };

struct D3D12_BUFFER_UAV
{
	UINT64 FirstElement;
	UINT NumElements;
	UINT StructureByteStride;
	UINT64 CounterOffsetInBytes;
	D3D12_BUFFER_UAV_FLAGS Flags;
};

struct D3D12_TEX2D_UAV
{
	UINT MipSlice;
	UINT PlaneSlice;
};

struct D3D12_TEX2D_ARRAY_UAV
{
	UINT MipSlice;
	UINT FirstArraySlice;
	UINT ArraySize;
	UINT PlaneSlice;
};

struct D3D12_UNORDERED_ACCESS_VIEW_DESC
{
	DXGI_FORMAT Format;
	D3D12_UAV_DIMENSION ViewDimension;
	union
	{
		D3D12_BUFFER_UAV Buffer;
		D3D12_TEX2D_UAV Texture2D;
		D3D12_TEX2D_ARRAY_UAV Texture2DArray;
	};
};

struct D3D12_SUBRESOURCE_FOOTPRINT
{
	DXGI_FORMAT Format;
	UINT Width;
	UINT Height;
	UINT Depth;
	UINT RowPitch;
};

struct D3D12_PLACED_SUBRESOURCE_FOOTPRINT
{
	UINT64 Offset;
	D3D12_SUBRESOURCE_FOOTPRINT Footprint;
};

enum D3D12_TEXTURE_COPY_TYPE
{
	D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX = 0,
	D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT = 1,
};

struct D3D12_TEXTURE_COPY_LOCATION
{
	ID3D12Resource* pResource;
	D3D12_TEXTURE_COPY_TYPE Type;
	union
	{
		D3D12_PLACED_SUBRESOURCE_FOOTPRINT PlacedFootprint;
		UINT SubresourceIndex;
	};
};

struct D3D12_RECT { long left; long top; long right; long bottom; };
struct D3D12_BOX
{
	UINT left;
	UINT top;
	UINT front;
	UINT right;
	UINT bottom;
	UINT back;
};

enum D3D12_QUERY_HEAP_TYPE
{
	D3D12_QUERY_HEAP_TYPE_TIMESTAMP = 1,
};

enum D3D12_QUERY_TYPE
{
	D3D12_QUERY_TYPE_TIMESTAMP = 2,
};

struct D3D12_QUERY_HEAP_DESC
{
	D3D12_QUERY_HEAP_TYPE Type;
	UINT Count;
	UINT NodeMask;
};

struct ID3D12Object : IUnknown
{
	virtual HRESULT GetPrivateData(REFGUID, UINT*, void*) { return E_FAIL; }
	virtual HRESULT SetPrivateData(REFGUID, UINT, const void*) { return E_FAIL; }
	virtual HRESULT SetPrivateDataInterface(REFGUID, const IUnknown*) { return E_FAIL; }
	virtual HRESULT SetName(LPCWSTR) { return S_OK; }
};

struct ID3D12DeviceChild : ID3D12Object
{
	virtual HRESULT GetDevice(REFIID, void**) { return E_FAIL; }
};

struct ID3D12Pageable : ID3D12DeviceChild
{
};

struct D3D12_RANGE
{
	SIZE_T Begin;
	SIZE_T End;
};

struct ID3D12Resource : ID3D12Pageable
{
	virtual HRESULT Map(UINT, const D3D12_RANGE*, void**) { return E_FAIL; }
	virtual void Unmap(UINT, const D3D12_RANGE*) {}
	virtual D3D12_RESOURCE_DESC GetDesc() { return D3D12_RESOURCE_DESC{}; }
	virtual D3D12_GPU_VIRTUAL_ADDRESS GetGPUVirtualAddress() { return 0; }
	virtual HRESULT GetHeapProperties(D3D12_HEAP_PROPERTIES*, D3D12_HEAP_FLAGS*) { return E_FAIL; }
};

struct ID3D12Fence : ID3D12Pageable
{
	virtual UINT64 GetCompletedValue() = 0;
	virtual HRESULT SetEventOnCompletion(UINT64 Value, HANDLE hEvent) = 0;
	virtual HRESULT Signal(UINT64 Value) = 0;
};

struct ID3D12CommandList : ID3D12DeviceChild
{
	virtual D3D12_COMMAND_LIST_TYPE GetType() { return D3D12_COMMAND_LIST_TYPE_DIRECT; }
};

struct ID3D12CommandQueue : ID3D12Pageable
{
	virtual void ExecuteCommandLists(UINT NumCommandLists, ID3D12CommandList* const* ppCommandLists) = 0;
	virtual HRESULT Signal(ID3D12Fence* pFence, UINT64 Value) = 0;
	virtual HRESULT Wait(ID3D12Fence* pFence, UINT64 Value) = 0;
	virtual HRESULT GetTimestampFrequency(UINT64*) { return E_FAIL; }
	virtual D3D12_COMMAND_QUEUE_DESC GetDesc() { return D3D12_COMMAND_QUEUE_DESC{}; }
};

struct ID3D12QueryHeap : ID3D12Pageable {};
struct ID3D12Heap : ID3D12Pageable {};
struct ID3D12PipelineLibrary : ID3D12DeviceChild {};
struct ID3D12RootSignature : ID3D12DeviceChild {};
struct ID3D12PipelineState : ID3D12Pageable {};
struct ID3D12CommandSignature : ID3D12Pageable {};

struct D3D12_DISPATCH_ARGUMENTS
{
	UINT ThreadGroupCountX;
	UINT ThreadGroupCountY;
	UINT ThreadGroupCountZ;
};

enum D3D12_INDIRECT_ARGUMENT_TYPE { D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH = 2 };

struct D3D12_INDIRECT_ARGUMENT_DESC
{
	D3D12_INDIRECT_ARGUMENT_TYPE Type;
	UINT Union[3];
};

struct D3D12_COMMAND_SIGNATURE_DESC
{
	UINT ByteStride;
	UINT NumArgumentDescs;
	const D3D12_INDIRECT_ARGUMENT_DESC* pArgumentDescs;
	UINT NodeMask;
};

struct ID3D12DescriptorHeap : ID3D12Pageable
{
	virtual D3D12_DESCRIPTOR_HEAP_DESC GetDesc() { return D3D12_DESCRIPTOR_HEAP_DESC{}; }
	virtual D3D12_CPU_DESCRIPTOR_HANDLE GetCPUDescriptorHandleForHeapStart() { return {}; }
	virtual D3D12_GPU_DESCRIPTOR_HANDLE GetGPUDescriptorHandleForHeapStart() { return {}; }
};

struct ID3D12CommandAllocator : ID3D12Pageable
{
	virtual HRESULT Reset() = 0;
};

struct ID3D12GraphicsCommandList : ID3D12CommandList
{
	virtual HRESULT Close() = 0;
	virtual HRESULT Reset(ID3D12CommandAllocator* allocator, void* initialState) = 0;
	virtual void ResourceBarrier(UINT numBarriers, const D3D12_RESOURCE_BARRIER* barriers) = 0;
	virtual void CopyBufferRegion(ID3D12Resource*, UINT64, ID3D12Resource*, UINT64, UINT64) {}
	virtual void CopyTextureRegion(const D3D12_TEXTURE_COPY_LOCATION*, UINT, UINT, UINT, const D3D12_TEXTURE_COPY_LOCATION*, const D3D12_BOX*) {}
	virtual void CopyResource(ID3D12Resource* destination, ID3D12Resource* source) = 0;
	virtual void SetPipelineState(ID3D12PipelineState*) {}
	virtual void SetComputeRootSignature(ID3D12RootSignature*) {}
	virtual void SetDescriptorHeaps(UINT, ID3D12DescriptorHeap* const*) {}
	virtual void SetComputeRootDescriptorTable(UINT, D3D12_GPU_DESCRIPTOR_HANDLE) {}
	virtual void SetComputeRootShaderResourceView(UINT, D3D12_GPU_VIRTUAL_ADDRESS) {}
	virtual void SetComputeRootUnorderedAccessView(UINT, D3D12_GPU_VIRTUAL_ADDRESS) {}
	virtual void SetComputeRoot32BitConstant(UINT, UINT, UINT) {}
	virtual void SetComputeRoot32BitConstants(UINT, UINT, const void*, UINT) {}
	virtual void SetComputeRootConstantBufferView(UINT, D3D12_GPU_VIRTUAL_ADDRESS) {}
	virtual void Dispatch(UINT, UINT, UINT) {}
	virtual void ExecuteIndirect(ID3D12CommandSignature*, UINT, ID3D12Resource*, UINT64, ID3D12Resource*, UINT64) {}
	virtual void EndQuery(ID3D12QueryHeap*, D3D12_QUERY_TYPE, UINT) {}
	virtual void ResolveQueryData(ID3D12QueryHeap*, D3D12_QUERY_TYPE, UINT, UINT, ID3D12Resource*, UINT64) {}
	virtual void SetMarker(UINT, const void*, UINT) {}
	virtual void BeginEvent(UINT, const void*, UINT) {}
	virtual void EndEvent() {}
};

struct D3D12_RESOURCE_ALLOCATION_INFO
{
	UINT64 SizeInBytes = 0;
	UINT64 Alignment = 0;
};

struct D3D12_CONSTANT_BUFFER_VIEW_DESC
{
	UINT64 BufferLocation;
	UINT SizeInBytes;
};
constexpr UINT D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT = 256;

struct ID3D12Device : ID3D12Object
{
	virtual HRESULT CreateCommandQueue(const D3D12_COMMAND_QUEUE_DESC*, REFIID, void**) { return E_FAIL; }
	virtual HRESULT CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE type, REFIID riid, void** allocator) = 0;
	virtual HRESULT CreateComputePipelineState(const D3D12_COMPUTE_PIPELINE_STATE_DESC*, REFIID, void**) { return E_FAIL; }
	virtual HRESULT CreateCommandList(UINT nodeMask, D3D12_COMMAND_LIST_TYPE type, ID3D12CommandAllocator* allocator,
		void* initialState, REFIID riid, void** list) = 0;
	virtual HRESULT CheckFeatureSupport(D3D12_FEATURE, void*, UINT) { return E_FAIL; }
	virtual HRESULT CreateDescriptorHeap(const D3D12_DESCRIPTOR_HEAP_DESC*, REFIID, void**) { return E_FAIL; }
	virtual UINT GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE) { return 0; }
	virtual HRESULT CreateRootSignature(UINT, const void*, SIZE_T, REFIID, void**) { return E_FAIL; }
	virtual void CreateConstantBufferView(const D3D12_CONSTANT_BUFFER_VIEW_DESC*, D3D12_CPU_DESCRIPTOR_HANDLE) {}
	virtual void CreateShaderResourceView(ID3D12Resource*, const D3D12_SHADER_RESOURCE_VIEW_DESC*, D3D12_CPU_DESCRIPTOR_HANDLE) {}
	virtual void CreateUnorderedAccessView(ID3D12Resource*, ID3D12Resource*, const D3D12_UNORDERED_ACCESS_VIEW_DESC*, D3D12_CPU_DESCRIPTOR_HANDLE) {}
	virtual HRESULT CreateCommittedResource(const D3D12_HEAP_PROPERTIES* heap, D3D12_HEAP_FLAGS flags,
		const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES state, const D3D12_CLEAR_VALUE* clear, REFIID riid,
		void** resource) = 0;
	virtual HRESULT CreateFence(UINT64, D3D12_FENCE_FLAGS, REFIID, void**) { return E_FAIL; }
	virtual HRESULT CreateQueryHeap(const D3D12_QUERY_HEAP_DESC*, REFIID, void**) { return E_FAIL; }
	virtual HRESULT CreateSharedHandle(ID3D12DeviceChild*, const SECURITY_ATTRIBUTES*, DWORD, LPCWSTR, HANDLE*) { return E_FAIL; }
	virtual HRESULT OpenSharedHandle(HANDLE, REFIID, void**) { return E_FAIL; }
	virtual void GetCopyableFootprints(const D3D12_RESOURCE_DESC*, UINT, UINT, UINT64, D3D12_PLACED_SUBRESOURCE_FOOTPRINT*, UINT*, UINT64*, UINT64*) {}
	virtual D3D12_RESOURCE_ALLOCATION_INFO GetResourceAllocationInfo(UINT, UINT, const D3D12_RESOURCE_DESC*) { return D3D12_RESOURCE_ALLOCATION_INFO{}; }
	virtual LUID GetAdapterLuid() { return LUID{}; }
	virtual HRESULT CreateCommandSignature(const D3D12_COMMAND_SIGNATURE_DESC*, ID3D12RootSignature*, REFIID, void**) { return E_FAIL; }
	virtual HRESULT GetDeviceRemovedReason() { return S_OK; }
};

struct ID3DBlob : IUnknown
{
	virtual void* GetBufferPointer() = 0;
	virtual SIZE_T GetBufferSize() = 0;
};
extern "C++" HRESULT D3D12SerializeRootSignature(const D3D12_ROOT_SIGNATURE_DESC* pRootSignature,
	D3D_ROOT_SIGNATURE_VERSION Version, ID3DBlob** ppBlob, ID3DBlob** ppErrorBlob);
using PFN_D3D12_SERIALIZE_VERSIONED_ROOT_SIGNATURE = HRESULT(WINAPI*)(const D3D12_VERSIONED_ROOT_SIGNATURE_DESC* pRootSignature, ID3DBlob** ppBlob, ID3DBlob** ppErrorBlob);
extern "C++" HRESULT D3D12CreateVersionedRootSignatureDeserializer(const void* pSrcData, SIZE_T SrcDataSizeInBytes,
	REFIID pRootSignatureDeserializerInterface, void** ppRootSignatureDeserializer);

// DRED
enum D3D12_DRED_ENABLEMENT { D3D12_DRED_ENABLEMENT_FORCED_ON };

enum D3D12_AUTO_BREADCRUMB_OP
{
	D3D12_AUTO_BREADCRUMB_OP_SETMARKER = 0,
	D3D12_AUTO_BREADCRUMB_OP_BEGINEVENT = 1,
	D3D12_AUTO_BREADCRUMB_OP_ENDEVENT = 2,
	D3D12_AUTO_BREADCRUMB_OP_DRAWINSTANCED = 3,
	D3D12_AUTO_BREADCRUMB_OP_DRAWINDEXEDINSTANCED = 4,
	D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT = 5,
	D3D12_AUTO_BREADCRUMB_OP_DISPATCH = 6,
	D3D12_AUTO_BREADCRUMB_OP_COPYBUFFERREGION = 7,
	D3D12_AUTO_BREADCRUMB_OP_COPYTEXTUREREGION = 8,
	D3D12_AUTO_BREADCRUMB_OP_COPYRESOURCE = 9,
	D3D12_AUTO_BREADCRUMB_OP_COPYTILES = 10,
	D3D12_AUTO_BREADCRUMB_OP_RESOLVESUBRESOURCE = 11,
	D3D12_AUTO_BREADCRUMB_OP_CLEARRENDERTARGETVIEW = 12,
	D3D12_AUTO_BREADCRUMB_OP_CLEARUNORDEREDACCESSVIEW = 13,
	D3D12_AUTO_BREADCRUMB_OP_CLEARDEPTHSTENCILVIEW = 14,
	D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER = 15,
	D3D12_AUTO_BREADCRUMB_OP_EXECUTEBUNDLE = 16,
	D3D12_AUTO_BREADCRUMB_OP_PRESENT = 17,
	D3D12_AUTO_BREADCRUMB_OP_RESOLVEQUERYDATA = 18,
	D3D12_AUTO_BREADCRUMB_OP_BEGINSUBMISSION = 19,
	D3D12_AUTO_BREADCRUMB_OP_ENDSUBMISSION = 20,
	D3D12_AUTO_BREADCRUMB_OP_BUILDRAYTRACINGACCELERATIONSTRUCTURE = 34,
	D3D12_AUTO_BREADCRUMB_OP_DISPATCHRAYS = 38,
};

struct D3D12_DRED_BREADCRUMB_CONTEXT
{
	UINT BreadcrumbIndex;
	const wchar_t* pContextString;
};

struct D3D12_AUTO_BREADCRUMB_NODE
{
	const char* pCommandListDebugNameA;
	const wchar_t* pCommandListDebugNameW;
	const char* pCommandQueueDebugNameA;
	const wchar_t* pCommandQueueDebugNameW;
	ID3D12GraphicsCommandList* pCommandList;
	ID3D12CommandQueue* pCommandQueue;
	UINT32 BreadcrumbCount;
	const UINT32* pLastBreadcrumbValue;
	const D3D12_AUTO_BREADCRUMB_OP* pCommandHistory;
	const D3D12_AUTO_BREADCRUMB_NODE* pNext;
};

struct D3D12_AUTO_BREADCRUMB_NODE1
{
	const char* pCommandListDebugNameA;
	const wchar_t* pCommandListDebugNameW;
	const char* pCommandQueueDebugNameA;
	const wchar_t* pCommandQueueDebugNameW;
	ID3D12GraphicsCommandList* pCommandList;
	ID3D12CommandQueue* pCommandQueue;
	UINT BreadcrumbCount;
	const UINT* pLastBreadcrumbValue;
	const D3D12_AUTO_BREADCRUMB_OP* pCommandHistory;
	const D3D12_AUTO_BREADCRUMB_NODE1* pNext;
	UINT BreadcrumbContextsCount;
	D3D12_DRED_BREADCRUMB_CONTEXT* pBreadcrumbContexts;
};

struct D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT
{
	const D3D12_AUTO_BREADCRUMB_NODE* pHeadAutoBreadcrumbNode;
};

struct D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT1
{
	const D3D12_AUTO_BREADCRUMB_NODE1* pHeadAutoBreadcrumbNode;
};

struct D3D12_DRED_ALLOCATION_NODE
{
	const char* ObjectNameA;
	const wchar_t* ObjectNameW;
	int AllocationType;
	const D3D12_DRED_ALLOCATION_NODE* pNext;
};

struct D3D12_DRED_ALLOCATION_NODE1
{
	const char* ObjectNameA;
	const wchar_t* ObjectNameW;
	int AllocationType;
	const D3D12_DRED_ALLOCATION_NODE1* pNext;
	const IUnknown* pObject;
};

struct D3D12_DRED_PAGE_FAULT_OUTPUT
{
	D3D12_GPU_VIRTUAL_ADDRESS PageFaultVA;
	const D3D12_DRED_ALLOCATION_NODE* pHeadExistingAllocationNode;
	const D3D12_DRED_ALLOCATION_NODE* pHeadRecentFreedAllocationNode;
};

struct D3D12_DRED_PAGE_FAULT_OUTPUT1
{
	D3D12_GPU_VIRTUAL_ADDRESS PageFaultVA;
	const D3D12_DRED_ALLOCATION_NODE1* pHeadExistingAllocationNode;
	const D3D12_DRED_ALLOCATION_NODE1* pHeadRecentFreedAllocationNode;
};

struct ID3D12DeviceRemovedExtendedDataSettings : IUnknown
{
	virtual void SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT) = 0;
	virtual void SetPageFaultEnablement(D3D12_DRED_ENABLEMENT) = 0;
};

struct ID3D12DeviceRemovedExtendedDataSettings1 : ID3D12DeviceRemovedExtendedDataSettings
{
	virtual void SetBreadcrumbContextEnablement(D3D12_DRED_ENABLEMENT) = 0;
};

struct ID3D12DeviceRemovedExtendedData : IUnknown
{
	virtual HRESULT GetAutoBreadcrumbsOutput(D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT* pOutput) = 0;
	virtual HRESULT GetPageFaultAllocationOutput(D3D12_DRED_PAGE_FAULT_OUTPUT* pOutput) = 0;
};

struct ID3D12DeviceRemovedExtendedData1 : ID3D12DeviceRemovedExtendedData
{
	virtual HRESULT GetAutoBreadcrumbsOutput1(D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT1* pOutput) = 0;
	virtual HRESULT GetPageFaultAllocationOutput1(D3D12_DRED_PAGE_FAULT_OUTPUT1* pOutput) = 0;
};

enum D3D12_RESIDENCY_PRIORITY : unsigned int
{
	D3D12_RESIDENCY_PRIORITY_MINIMUM = 0x28000000u,
	D3D12_RESIDENCY_PRIORITY_LOW = 0x50000000u,
	D3D12_RESIDENCY_PRIORITY_NORMAL = 0x78000000u,
	D3D12_RESIDENCY_PRIORITY_HIGH = 0xA0010000u,
	D3D12_RESIDENCY_PRIORITY_MAXIMUM = 0xC8000000u,
};

struct ID3D12Device1 : ID3D12Device
{
	virtual HRESULT SetResidencyPriority(UINT NumObjects, ID3D12Pageable* const* ppObjects, const D3D12_RESIDENCY_PRIORITY* pPriorities) = 0;
};

enum D3D12_BACKGROUND_PROCESSING_MODE
{
	D3D12_BACKGROUND_PROCESSING_MODE_ALLOWED = 0,
	D3D12_BACKGROUND_PROCESSING_MODE_ALLOW_INTRUSIVE_MEASUREMENTS = 1
};
enum D3D12_MEASUREMENTS_ACTION
{
	D3D12_MEASUREMENTS_ACTION_KEEP_ALL = 0
};
struct ID3D12Device6 : ID3D12Device1
{
	virtual HRESULT STDMETHODCALLTYPE SetBackgroundProcessingMode(D3D12_BACKGROUND_PROCESSING_MODE, D3D12_MEASUREMENTS_ACTION, HANDLE, BOOL*) = 0;
};

// v17r56a: ID3D12GraphicsCommandList2::WriteBufferImmediate stub for Linux syntax checks
struct D3D12_WRITEBUFFERIMMEDIATE_PARAMETER
{
	D3D12_GPU_VIRTUAL_ADDRESS Dest;
	UINT32 Value;
};

enum D3D12_WRITEBUFFERIMMEDIATE_MODE
{
	D3D12_WRITEBUFFERIMMEDIATE_MODE_DEFAULT = 0,
	D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN = 1,
	D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT = 2,
};

#define __ID3D12GraphicsCommandList1_INTERFACE_DEFINED__
struct ID3D12GraphicsCommandList1 : ID3D12GraphicsCommandList {};

#define __ID3D12GraphicsCommandList2_INTERFACE_DEFINED__
struct ID3D12GraphicsCommandList2 : ID3D12GraphicsCommandList1
{
	virtual void WriteBufferImmediate(UINT Count, const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER* pParams,
		const D3D12_WRITEBUFFERIMMEDIATE_MODE* pModes) = 0;
};

#define __ID3D12GraphicsCommandList3_INTERFACE_DEFINED__
struct ID3D12GraphicsCommandList3 : ID3D12GraphicsCommandList2 {};
#define __ID3D12GraphicsCommandList4_INTERFACE_DEFINED__
struct ID3D12GraphicsCommandList4 : ID3D12GraphicsCommandList3 {};
#define __ID3D12GraphicsCommandList5_INTERFACE_DEFINED__
struct ID3D12GraphicsCommandList5 : ID3D12GraphicsCommandList4 {};
#define __ID3D12GraphicsCommandList6_INTERFACE_DEFINED__
struct ID3D12GraphicsCommandList6 : ID3D12GraphicsCommandList5 {};
#define __ID3D12GraphicsCommandList7_INTERFACE_DEFINED__
struct ID3D12GraphicsCommandList7 : ID3D12GraphicsCommandList6 {};
#define __ID3D12GraphicsCommandList8_INTERFACE_DEFINED__
struct ID3D12GraphicsCommandList8 : ID3D12GraphicsCommandList7 {};
#define __ID3D12GraphicsCommandList9_INTERFACE_DEFINED__
struct ID3D12GraphicsCommandList9 : ID3D12GraphicsCommandList8 {};
#define __ID3D12GraphicsCommandList10_INTERFACE_DEFINED__
struct ID3D12GraphicsCommandList10 : ID3D12GraphicsCommandList9 {};
