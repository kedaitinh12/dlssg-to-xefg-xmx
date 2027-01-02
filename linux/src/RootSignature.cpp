// Root signatures out of DXIL containers, versions 1.0 and 1.1: their RTS0 part is the description with offsets for pointers
#include "Platform.h"

#include <atomic>
#include <deque>
#include <vector>

namespace
{
	struct Deserializer final : ID3D12VersionedRootSignatureDeserializer
	{
		std::atomic<ULONG> references = 1;
		D3D12_VERSIONED_ROOT_SIGNATURE_DESC desc{};
		std::vector<D3D12_ROOT_PARAMETER1> parameters;
		std::deque<std::vector<D3D12_DESCRIPTOR_RANGE1>> ranges;
		std::vector<D3D12_STATIC_SAMPLER_DESC> samplers;

		HRESULT STDMETHODCALLTYPE QueryInterface(REFIID, void**) override { return E_NOINTERFACE; }
		ULONG STDMETHODCALLTYPE AddRef() override { return ++references; }
		ULONG STDMETHODCALLTYPE Release() override
		{
			const ULONG left = --references;
			if (!left)
				delete this;
			return left;
		}

		// Always as 1.1, nobody here asks for another
		HRESULT STDMETHODCALLTYPE GetRootSignatureDescAtVersion(D3D_ROOT_SIGNATURE_VERSION version,
			const D3D12_VERSIONED_ROOT_SIGNATURE_DESC** out) override
		{
			if (version != D3D_ROOT_SIGNATURE_VERSION_1_1)
				return E_INVALIDARG;
			*out = &desc;
			return S_OK;
		}

		const D3D12_VERSIONED_ROOT_SIGNATURE_DESC* STDMETHODCALLTYPE GetUnconvertedRootSignatureDesc() override { return &desc; }
		virtual ~Deserializer() = default;
	};

	// Reads 32-bit words of a block of memory, 0 past its end, which then says so
	struct Words
	{
		const uint8_t* data;
		size_t size;
		bool failed = false;

		uint32_t At(uint64_t offset, uint32_t word = 0)
		{
			uint32_t value = 0;
			offset += uint64_t(word) * 4;
			if (offset + 4 > size)
				failed = true;
			else
				memcpy(&value, data + offset, 4);
			return value;
		}
	};
} // namespace

extern "C" HRESULT D3D12CreateVersionedRootSignatureDeserializer(LPCVOID blob, SIZE_T size, REFIID, void** out)
{
	constexpr uint32_t Dxbc = 0x43425844, Rts0 = 0x30535452, Most = 64; // parameters a root signature can have
	Words file{ static_cast<const uint8_t*>(blob), size };
	if (!blob || !out || file.At(0) != Dxbc)
		return E_INVALIDARG;

	Words part{};
	for (uint32_t i = 0, count = file.At(28); i < count && !file.failed; i++)
		if (const uint32_t at = file.At(32, i); file.At(at) == Rts0 && uint64_t(at) + 8 + file.At(at, 1) <= size)
			part = { file.data + at + 8, file.At(at, 1) };
	if (!part.data)
		return E_INVALIDARG;

	const uint32_t version = part.At(0), parameterCount = part.At(0, 1), parameters = part.At(0, 2), samplerCount = part.At(0, 3),
		samplers = part.At(0, 4);
	if (version < 1 || version > 2 || parameterCount > Most || samplerCount > Most)
		return E_INVALIDARG;

	Microsoft::WRL::ComPtr<Deserializer> made;
	made.Attach(new Deserializer);
	for (uint32_t i = 0; i < parameterCount; i++)
	{
		const uint64_t header = uint64_t(parameters) + i * 12, body = part.At(header, 2);
		D3D12_ROOT_PARAMETER1 parameter{};
		parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE(part.At(header, 0));
		parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY(part.At(header, 1));

		if (parameter.ParameterType == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE)
		{
			auto& ranges = made->ranges.emplace_back();
			// 1.1 has the flags before the offset
			const uint32_t words = version == 2 ? 6 : 5, first = part.At(body, 1);
			for (uint32_t k = 0, count = part.At(body); k < count && !part.failed; k++)
			{
				const uint64_t range = uint64_t(first) + k * words * 4;
				ranges.push_back({ D3D12_DESCRIPTOR_RANGE_TYPE(part.At(range, 0)), part.At(range, 1), part.At(range, 2), part.At(range, 3),
					D3D12_DESCRIPTOR_RANGE_FLAGS(words == 6 ? part.At(range, 4) : 0), part.At(range, words - 1) });
			}
			parameter.DescriptorTable = { UINT(ranges.size()), ranges.data() };
		}
		else if (parameter.ParameterType == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS)
			parameter.Constants = { part.At(body, 0), part.At(body, 1), part.At(body, 2) };
		else
			parameter.Descriptor = { part.At(body, 0), part.At(body, 1) };
		made->parameters.push_back(parameter);
	}

	static_assert(sizeof(D3D12_STATIC_SAMPLER_DESC) == 52);
	for (uint32_t i = 0; i < samplerCount; i++)
	{
		uint32_t words[13];
		for (uint32_t k = 0; k < 13; k++)
			words[k] = part.At(uint64_t(samplers) + i * sizeof(words), k);
		memcpy(&made->samplers.emplace_back(), words, sizeof(words));
	}

	if (part.failed)
		return E_INVALIDARG;
	made->desc.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
	made->desc.Desc_1_1 = { UINT(made->parameters.size()), made->parameters.data(), UINT(made->samplers.size()), made->samplers.data(),
		D3D12_ROOT_SIGNATURE_FLAGS(part.At(0, 5)) };
	*out = made.Detach();
	return S_OK;
}
