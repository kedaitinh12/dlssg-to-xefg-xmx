#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Pure, cross-platform policy, SPIR-V interface reflection, binding-map builder,
// manifest parser, and In64Small CPU reference for Vulkan DP4A Performance (V2, v17r116).
// Kept free of Windows / Vulkan SDK headers so unit tests run natively on Linux and Windows.

#include "../MfgPort/Dp4aPerformancePolicy.h"
#include "VulkanPolicy.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace VulkanDp4aPolicy
{
constexpr uint32_t kSpirvMagic = 0x07230203u;
constexpr uint32_t kDxbcMagic = 0x43425844u; // "DXBC"
constexpr uint32_t kSrvBase = 0u;
constexpr uint32_t kUavBase = 64u;
constexpr uint32_t kCbvBase = 128u;
constexpr uint32_t kSamplerBase = 192u;
constexpr uint32_t kMaxRootParams = 64u;
constexpr uint32_t kMaxPushConstantDwords = 64u;

inline bool IsRawSpirvBytecode(const void* data, size_t bytes) noexcept
{
	if (!data || bytes < 20u || (bytes % 4u) != 0u)
		return false;
	uint32_t magic = 0u;
	std::memcpy(&magic, data, sizeof(magic));
	return magic == kSpirvMagic;
}

inline bool IsDxbcBlob(const void* data, size_t bytes) noexcept
{
	if (!data || bytes < 32u)
		return false;
	uint32_t magic = 0u;
	std::memcpy(&magic, data, sizeof(magic));
	return magic == kDxbcMagic;
}

// ---- Root descriptor offset alignment --------------------------------------------------------------

struct AlignmentCheckResult
{
	bool ok = false;
	uint64_t range = 0u;
	const char* reason = "ok";
};

inline constexpr AlignmentCheckResult CheckRootOffsetAlignment(
	uint64_t offset, uint64_t resourceSize, uint64_t minAlignment) noexcept
{
	if (resourceSize == 0u || offset >= resourceSize)
		return { false, 0u, "offset_out_of_range" };
	const uint64_t align = (minAlignment == 0u) ? 1u : minAlignment;
	if ((offset % align) != 0u)
		return { false, 0u, "misaligned_offset" };
	return { true, resourceSize - offset, "ok" };
}

// ---- Descriptor & Root Parameter abstraction -------------------------------------------------------

enum class DescriptorType : uint8_t
{
	Unknown = 0,
	StorageBuffer = 1,
	UniformBuffer = 2,
	SampledImage = 3,
	StorageImage = 4,
	Sampler = 5,
};

enum class RootParamKind : uint8_t
{
	DescriptorTable = 0,
	RootConstants = 1,
	RootCbv = 2,
	RootSrv = 3,
	RootUav = 4,
};

enum class RangeKind : uint8_t
{
	Srv = 0,
	Uav = 1,
	Cbv = 2,
	Sampler = 3,
};

struct RootRangeSpec
{
	RangeKind kind = RangeKind::Srv;
	uint32_t count = 0u;
	uint32_t baseRegister = 0u;
	uint32_t space = 0u;
	uint32_t offset = 0u;
};

struct RootParamSpec
{
	RootParamKind kind = RootParamKind::DescriptorTable;
	std::vector<RootRangeSpec> ranges;
	uint32_t shaderRegister = 0u;
	uint32_t space = 0u;
	uint32_t num32 = 0u;
};

struct StaticSamplerSpec
{
	uint32_t shaderRegister = 0u;
	uint32_t space = 0u;
};

struct SpirvBinding
{
	uint32_t binding = 0u;
	DescriptorType type = DescriptorType::Unknown;
	bool arrayed = false; // an image that is read or written as an array of layers: Vulkan wants a view of that kind
};

struct SpirvInterface
{
	bool valid = false;
	bool hasPushConstant = false;
	std::vector<SpirvBinding> bindings;
};

// Lightweight SPIR-V 1.x interface inspector: extracts descriptor-set 0 bindings & push-constant usage.
inline SpirvInterface InspectSpirvInterface(const uint32_t* words, size_t wordCount)
{
	SpirvInterface out;
	if (!words || wordCount < 5u || words[0] != kSpirvMagic)
		return out;

	constexpr uint16_t kOpTypeImage = 25u;
	constexpr uint16_t kOpTypeSampler = 26u;
	constexpr uint16_t kOpTypeSampledImage = 27u;
	constexpr uint16_t kOpTypeArray = 28u;
	constexpr uint16_t kOpTypeRuntimeArray = 29u;
	constexpr uint16_t kOpTypeStruct = 30u;
	constexpr uint16_t kOpTypePointer = 32u;
	constexpr uint16_t kOpVariable = 59u;
	constexpr uint16_t kOpDecorate = 71u;

	constexpr uint32_t kDecBlock = 2u;
	constexpr uint32_t kDecBufferBlock = 3u;
	constexpr uint32_t kDecBinding = 33u;
	constexpr uint32_t kDecDescriptorSet = 34u;

	constexpr uint32_t kScUniformConstant = 0u;
	constexpr uint32_t kScUniform = 2u;
	constexpr uint32_t kScPushConstant = 9u;
	constexpr uint32_t kScStorageBuffer = 12u;

	std::unordered_map<uint32_t, uint32_t> bindingOf;
	std::unordered_map<uint32_t, uint32_t> setOf;
	std::unordered_map<uint32_t, bool> isBufferBlock;
	std::unordered_map<uint32_t, bool> isBlock;
	std::unordered_map<uint32_t, uint32_t> imageSampled; // id -> sampled operand (1=sampled, 2=storage)
	std::unordered_map<uint32_t, bool> imageArrayed;
	std::unordered_map<uint32_t, bool> isSamplerType;
	std::unordered_map<uint32_t, uint32_t> arrayElemType;
	std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> ptrInfo; // id -> (storageClass, pointee)
	std::vector<std::pair<uint32_t, std::pair<uint32_t, uint32_t>>> vars; // (varId, (typeId, storageClass))

	size_t idx = 5u;
	while (idx < wordCount)
	{
		const uint32_t header = words[idx];
		const uint16_t opcode = static_cast<uint16_t>(header & 0xFFFFu);
		const uint16_t len = static_cast<uint16_t>(header >> 16);
		if (len == 0u || idx + len > wordCount)
			return out;

		switch (opcode)
		{
		case kOpDecorate:
			if (len >= 3u)
			{
				const uint32_t target = words[idx + 1u];
				const uint32_t dec = words[idx + 2u];
				if (dec == kDecBinding && len >= 4u)
					bindingOf[target] = words[idx + 3u];
				else if (dec == kDecDescriptorSet && len >= 4u)
					setOf[target] = words[idx + 3u];
				else if (dec == kDecBufferBlock)
					isBufferBlock[target] = true;
				else if (dec == kDecBlock)
					isBlock[target] = true;
			}
			break;
		case kOpTypeImage:
			if (len >= 9u)
			{
				imageSampled[words[idx + 1u]] = words[idx + 7u];
				imageArrayed[words[idx + 1u]] = words[idx + 5u] == 1u;
			}
			break;
		case kOpTypeSampler:
			if (len >= 2u)
				isSamplerType[words[idx + 1u]] = true;
			break;
		case kOpTypeSampledImage:
			if (len >= 3u)
			{
				imageSampled[words[idx + 1u]] = 1u;
				imageArrayed[words[idx + 1u]] = imageArrayed[words[idx + 2u]];
			}
			break;
		case kOpTypeArray:
		case kOpTypeRuntimeArray:
			if (len >= 3u)
				arrayElemType[words[idx + 1u]] = words[idx + 2u];
			break;
		case kOpTypeStruct:
			break;
		case kOpTypePointer:
			if (len >= 4u)
				ptrInfo[words[idx + 1u]] = { words[idx + 2u], words[idx + 3u] };
			break;
		case kOpVariable:
			if (len >= 4u)
				vars.push_back({ words[idx + 2u], { words[idx + 1u], words[idx + 3u] } });
			break;
		default:
			break;
		}
		idx += len;
	}

	auto unwrapArray = [&](uint32_t typeId) -> uint32_t {
		for (int depth = 0; depth < 4; ++depth)
		{
			auto it = arrayElemType.find(typeId);
			if (it == arrayElemType.end())
				break;
			typeId = it->second;
		}
		return typeId;
	};

	std::map<uint32_t, SpirvBinding> dedup;
	for (const auto& [varId, info] : vars)
	{
		const uint32_t ptrTypeId = info.first;
		const uint32_t sc = info.second;
		if (sc == kScPushConstant)
		{
			out.hasPushConstant = true;
			continue;
		}
		auto bIt = bindingOf.find(varId);
		if (bIt == bindingOf.end())
			continue;
		const uint32_t setIdx = setOf.count(varId) ? setOf[varId] : 0u;
		if (setIdx != 0u)
			continue;

		uint32_t pointee = 0u;
		if (auto pIt = ptrInfo.find(ptrTypeId); pIt != ptrInfo.end())
			pointee = unwrapArray(pIt->second.second);

		DescriptorType dtype = DescriptorType::Unknown;
		if (sc == kScStorageBuffer)
		{
			dtype = DescriptorType::StorageBuffer;
		}
		else if (sc == kScUniform)
		{
			dtype = isBufferBlock.count(pointee) ? DescriptorType::StorageBuffer : DescriptorType::UniformBuffer;
		}
		else if (sc == kScUniformConstant)
		{
			if (isSamplerType.count(pointee))
				dtype = DescriptorType::Sampler;
			else if (auto imIt = imageSampled.find(pointee); imIt != imageSampled.end())
				dtype = (imIt->second == 2u) ? DescriptorType::StorageImage : DescriptorType::SampledImage;
		}

		if (dtype != DescriptorType::Unknown)
			dedup[bIt->second] = { bIt->second, dtype, sc == kScUniformConstant && imageArrayed[pointee] };
	}

	out.bindings.reserve(dedup.size());
	for (const auto& [b, binding] : dedup)
		out.bindings.push_back(binding);
	out.valid = true;
	return out;
}

// ---- Binding-map builder (both ClassBase and RootParamIndex schemes) -------------------------------

enum class BindingScheme : uint8_t
{
	ClassBase = 0,      // DXIL->SPIR-V (xvk native + 14 non-conv dxc -spirv): binding = ClassBase(kind) + reg
	RootParamIndex = 1, // Raw GLSL SPIR-V dot kernels: binding = root parameter index
};

struct MappedRange
{
	uint32_t parameter = 0u;
	uint32_t offset = 0u;
	uint32_t binding = 0u;
	DescriptorType type = DescriptorType::Unknown;
};

struct MappedRootDescriptor
{
	uint32_t parameter = 0u;
	uint32_t binding = 0u;
	DescriptorType type = DescriptorType::Unknown;
	bool isUav = false;
};

struct MappedStaticSampler
{
	uint32_t samplerIndex = 0u;
	uint32_t binding = 0u;
};

struct BindingMapResult
{
	bool ok = false;
	std::string error;
	int constantsParameter = -1;
	uint32_t pushConstantBytes = 0u;
	std::vector<MappedRange> ranges;
	std::vector<MappedRootDescriptor> rootDescriptors;
	std::vector<MappedStaticSampler> staticSamplers;
};

inline constexpr uint32_t ClassBaseForRange(RangeKind k) noexcept
{
	switch (k)
	{
	case RangeKind::Srv: return kSrvBase;
	case RangeKind::Uav: return kUavBase;
	case RangeKind::Cbv: return kCbvBase;
	case RangeKind::Sampler:
	default: return kSamplerBase;
	}
}

inline constexpr uint32_t ClassBaseForRootParam(RootParamKind k) noexcept
{
	switch (k)
	{
	case RootParamKind::RootSrv: return kSrvBase;
	case RootParamKind::RootUav: return kUavBase;
	case RootParamKind::RootCbv: return kCbvBase;
	default: return 0u;
	}
}

inline constexpr bool IsRangeCompatible(RangeKind range, DescriptorType type) noexcept
{
	switch (range)
	{
	case RangeKind::Srv:
		return type == DescriptorType::SampledImage || type == DescriptorType::StorageBuffer;
	case RangeKind::Uav:
		return type == DescriptorType::StorageImage || type == DescriptorType::StorageBuffer;
	case RangeKind::Cbv:
		return type == DescriptorType::UniformBuffer;
	case RangeKind::Sampler:
	default:
		return type == DescriptorType::Sampler;
	}
}

inline constexpr bool IsRootParamCompatible(RootParamKind kind, DescriptorType type) noexcept
{
	switch (kind)
	{
	case RootParamKind::RootSrv:
	case RootParamKind::RootUav:
		return type == DescriptorType::StorageBuffer;
	case RootParamKind::RootCbv:
		return type == DescriptorType::UniformBuffer;
	default:
		return false;
	}
}

inline BindingMapResult BuildBindingMap(
	BindingScheme scheme,
	const std::vector<RootParamSpec>& params,
	const std::vector<StaticSamplerSpec>& staticSamplers,
	const std::vector<SpirvBinding>& programBindings,
	uint32_t requiredPushConstantBytes)
{
	BindingMapResult res;
	if (params.size() > kMaxRootParams)
	{
		res.error = "too_many_root_parameters";
		return res;
	}

	std::map<uint32_t, DescriptorType> declared;
	for (const auto& b : programBindings)
		declared[b.binding] = b.type;
	std::map<uint32_t, bool> covered;

	for (uint32_t p = 0u; p < params.size(); ++p)
	{
		const auto& param = params[p];
		if (param.kind == RootParamKind::RootConstants)
		{
			if (res.constantsParameter >= 0)
			{
				res.error = "multiple_root_constants";
				return res;
			}
			if (param.num32 > kMaxPushConstantDwords || p >= 16u)
			{
				res.error = "root_constants_out_of_range";
				return res;
			}
			res.constantsParameter = static_cast<int>(p);
			res.pushConstantBytes = param.num32 * 4u;
			continue;
		}

		if (param.kind == RootParamKind::RootSrv ||
		    param.kind == RootParamKind::RootUav ||
		    param.kind == RootParamKind::RootCbv)
		{
			if (param.space != 0u)
			{
				res.error = "nonzero_root_descriptor_space";
				return res;
			}
			const uint32_t binding = (scheme == BindingScheme::RootParamIndex)
				? p
				: (ClassBaseForRootParam(param.kind) + param.shaderRegister);
			auto it = declared.find(binding);
			if (it == declared.end())
				continue; // unused by this shader variant (e.g. IN_TEX skips binding 1, OUT_TEX skips binding 5)
			if (!IsRootParamCompatible(param.kind, it->second))
			{
				res.error = "incompatible_root_descriptor_type";
				return res;
			}
			if (covered[binding])
			{
				res.error = "duplicate_binding";
				return res;
			}
			covered[binding] = true;
			res.rootDescriptors.push_back({
				p,
				binding,
				it->second,
				param.kind == RootParamKind::RootUav
			});
			continue;
		}

		if (param.kind == RootParamKind::DescriptorTable)
		{
			if (scheme == BindingScheme::RootParamIndex)
			{
				if (param.ranges.size() != 1u || param.ranges[0].count != 1u || param.ranges[0].space != 0u)
				{
					res.error = "kernel_table_must_be_single_descriptor";
					return res;
				}
				const auto& range = param.ranges[0];
				const uint32_t binding = p;
				auto it = declared.find(binding);
				if (it == declared.end())
					continue;
				if (!IsRangeCompatible(range.kind, it->second))
				{
					res.error = "incompatible_kernel_table_type";
					return res;
				}
				if (covered[binding])
				{
					res.error = "duplicate_binding";
					return res;
				}
				covered[binding] = true;
				res.ranges.push_back({ p, range.offset, binding, it->second });
			}
			else
			{
				for (const auto& range : param.ranges)
				{
					if (range.space != 0u)
					{
						res.error = "nonzero_table_space";
						return res;
					}
					for (uint32_t i = 0u; i < range.count; ++i)
					{
						const uint32_t binding = ClassBaseForRange(range.kind) + range.baseRegister + i;
						auto it = declared.find(binding);
						if (it == declared.end())
							continue;
						if (!IsRangeCompatible(range.kind, it->second))
						{
							res.error = "incompatible_table_type";
							return res;
						}
						if (covered[binding])
						{
							res.error = "duplicate_binding";
							return res;
						}
						covered[binding] = true;
						res.ranges.push_back({ p, range.offset + i, binding, it->second });
					}
				}
			}
			continue;
		}

		res.error = "unsupported_root_parameter_type";
		return res;
	}

	if (requiredPushConstantBytes > res.pushConstantBytes)
	{
		res.error = "push_constant_size_mismatch";
		return res;
	}

	// Cover any remaining Sampler bindings with static samplers (ClassBase mode)
	if (scheme == BindingScheme::ClassBase)
	{
		for (const auto& [binding, type] : declared)
		{
			if (covered[binding])
				continue;
			if (type == DescriptorType::Sampler)
			{
				for (uint32_t s = 0u; s < staticSamplers.size(); ++s)
				{
					if (staticSamplers[s].space == 0u && kSamplerBase + staticSamplers[s].shaderRegister == binding)
					{
						covered[binding] = true;
						res.staticSamplers.push_back({ s, binding });
						break;
					}
				}
			}
		}
	}

	for (const auto& [binding, type] : declared)
	{
		if (!covered[binding])
		{
			res.error = "uncovered_spirv_binding";
			return res;
		}
	}

	res.ok = true;
	return res;
}

// ---- Minimal strict JSON parser for dp4a_manifest.json ---------------------------------------------

struct ManifestRsEntry
{
	std::string file;
	std::string sha256;
	uint64_t bytes = 0u;
};

struct ManifestSpvEntry
{
	std::string file;
	std::string sha256;
	uint64_t bytes = 0u;
	uint32_t lanes = 0u;
	std::string rsFile;
};

struct ManifestVariantEntry
{
	std::string name;
	std::string file;
	std::string rsFile;
	uint32_t lanes = 0u;
};

struct ManifestNonConvEntry
{
	std::string name;
	std::string file;
	std::string dxilSha256;
	std::string spvSha256;
	uint64_t bytes = 0u;
};

struct ConvDotTableEntry
{
	std::string variant;
	uint32_t OC = 0u;
	uint32_t PX = 0u;
	uint32_t LANES = 0u;
	uint32_t WAVES = 0u;
	uint32_t KSPLIT = 0u;
	bool channelsFirst = false; // the output channels are on the dispatch's x
};

struct UNetDotTableEntry
{
	std::string variant;
	uint32_t OC = 0u;
	uint32_t PX = 0u;
	uint32_t LANES = 0u;
	uint32_t WAVES = 0u;
	uint32_t OSPLIT = 0u;
	uint32_t BSPLIT = 0u;
	uint32_t TW = 0u;
	bool patch = false;
	bool fused = false;
};

// A template of PortUNetProducts.comp: a layer with fewer products, whose kernels get XeFG's weights once it runs (UNetProducts.h)
struct UNetProductsEntry
{
	std::string variant;
	uint32_t layer = 0u;
	uint32_t wide = 0u, tall = 0u; // of the output, what a group makes
};

// The U-Net at 3/4 or 1/2 of its size: its first and last layer read and write the port's tensors, where the ones above have XeFG's textures
struct ScaledUNetEntry
{
	UNetDotTableEntry first, last;
};

// Dispatch tables indexed to match Dp4aNetworkPort directly:
// - conv[waveIdx][convKind][sizeClass] where convKind: 0=Stride2In112, 1=In224, 2=Stride2In32, 3=In64
// - unet[waveIdx][sizeClass][layerIdx] where layerIdx: 0..11
struct VulkanDotTables
{
	bool valid = false;
	std::array<std::array<std::array<ConvDotTableEntry, 3>, 4>, 2> conv{};
	std::array<std::array<std::array<UNetDotTableEntry, 12>, 3>, 2> unet{};
	std::string up; // the upsample between two buffers in 16-bit lanes, empty: the usual one. The fast table's alone
	std::vector<UNetProductsEntry> products; // the fast table's alone, too
	UNetProductsEntry productRows;           // the last layer's once more, for pictures up to kProductRowsWidth x kProductRowsHeight
	std::array<std::array<ScaledUNetEntry, 3>, 2> scaled{}; // [waveIdx][sizeClass], with hasScaled
	bool hasScaled = false;
};
// Valarck measured the last layer's rows in a loop as the faster one up to there
constexpr uint32_t kProductRowsWidth = 1280u, kProductRowsHeight = 720u;

struct Dp4aManifest
{
	uint32_t schemaVersion = 0u;
	std::vector<ManifestRsEntry> rootSignatures;
	std::vector<ManifestSpvEntry> spvFiles;
	std::vector<ManifestVariantEntry> variants;
	std::vector<ManifestNonConvEntry> nonConv;
	VulkanDotTables tables;
	VulkanDotTables fastTables;
	VulkanDotTables llpcTables; // for AMD's own driver, wave 32 alone
};

namespace json_detail
{
	struct Value
	{
		enum class Kind : uint8_t { Null, Bool, Number, String, Array, Object };
		Kind kind = Kind::Null;
		bool b = false;
		double num = 0.0;
		std::string str;
		std::vector<Value> arr;
		std::map<std::string, Value> obj;

		const Value* Get(const char* key) const noexcept
		{
			if (kind != Kind::Object)
				return nullptr;
			auto it = obj.find(key);
			return (it == obj.end()) ? nullptr : &it->second;
		}
	};

	class Parser
	{
	public:
		explicit Parser(std::string_view src) : s_(src) {}

		bool Parse(Value& out, std::string& err)
		{
			SkipWs();
			if (!ParseValue(out, err))
				return false;
			SkipWs();
			if (pos_ != s_.size())
			{
				err = "trailing_characters";
				return false;
			}
			return true;
		}

	private:
		void SkipWs() noexcept
		{
			while (pos_ < s_.size() &&
				(s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n'))
				++pos_;
		}

		bool ParseValue(Value& out, std::string& err)
		{
			SkipWs();
			if (pos_ >= s_.size())
			{
				err = "unexpected_eof";
				return false;
			}
			const char c = s_[pos_];
			if (c == '{') return ParseObject(out, err);
			if (c == '[') return ParseArray(out, err);
			if (c == '"')
			{
				out.kind = Value::Kind::String;
				return ParseString(out.str, err);
			}
			if (c == 't' && s_.substr(pos_, 4u) == "true")
			{
				pos_ += 4u;
				out.kind = Value::Kind::Bool;
				out.b = true;
				return true;
			}
			if (c == 'f' && s_.substr(pos_, 5u) == "false")
			{
				pos_ += 5u;
				out.kind = Value::Kind::Bool;
				out.b = false;
				return true;
			}
			if (c == 'n' && s_.substr(pos_, 4u) == "null")
			{
				pos_ += 4u;
				out.kind = Value::Kind::Null;
				return true;
			}
			if (c == '-' || (c >= '0' && c <= '9'))
				return ParseNumber(out, err);
			err = "unexpected_token";
			return false;
		}

		bool ParseString(std::string& out, std::string& err)
		{
			if (pos_ >= s_.size() || s_[pos_] != '"')
			{
				err = "expected_quote";
				return false;
			}
			++pos_;
			out.clear();
			while (pos_ < s_.size())
			{
				const char c = s_[pos_++];
				if (c == '"')
					return true;
				if (c == '\\')
				{
					if (pos_ >= s_.size())
					{
						err = "unterminated_escape";
						return false;
					}
					const char e = s_[pos_++];
					switch (e)
					{
					case '"': out.push_back('"'); break;
					case '\\': out.push_back('\\'); break;
					case '/': out.push_back('/'); break;
					case 'b': out.push_back('\b'); break;
					case 'f': out.push_back('\f'); break;
					case 'n': out.push_back('\n'); break;
					case 'r': out.push_back('\r'); break;
					case 't': out.push_back('\t'); break;
					default: out.push_back(e); break;
					}
				}
				else
				{
					out.push_back(c);
				}
			}
			err = "unterminated_string";
			return false;
		}

		bool ParseNumber(Value& out, std::string& err)
		{
			const size_t start = pos_;
			if (s_[pos_] == '-') ++pos_;
			while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
			if (pos_ < s_.size() && s_[pos_] == '.')
			{
				++pos_;
				while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
			}
			if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E'))
			{
				++pos_;
				if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
				while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
			}
			try
			{
				out.kind = Value::Kind::Number;
				out.num = std::stod(std::string(s_.substr(start, pos_ - start)));
				return true;
			}
			catch (...)
			{
				err = "invalid_number";
				return false;
			}
		}

		bool ParseArray(Value& out, std::string& err)
		{
			++pos_; // '['
			out.kind = Value::Kind::Array;
			out.arr.clear();
			SkipWs();
			if (pos_ < s_.size() && s_[pos_] == ']')
			{
				++pos_;
				return true;
			}
			while (pos_ < s_.size())
			{
				Value item;
				if (!ParseValue(item, err))
					return false;
				out.arr.push_back(std::move(item));
				SkipWs();
				if (pos_ < s_.size() && s_[pos_] == ',')
				{
					++pos_;
					continue;
				}
				if (pos_ < s_.size() && s_[pos_] == ']')
				{
					++pos_;
					return true;
				}
				err = "expected_comma_or_rbracket";
				return false;
			}
			err = "unterminated_array";
			return false;
		}

		bool ParseObject(Value& out, std::string& err)
		{
			++pos_; // '{'
			out.kind = Value::Kind::Object;
			out.obj.clear();
			SkipWs();
			if (pos_ < s_.size() && s_[pos_] == '}')
			{
				++pos_;
				return true;
			}
			while (pos_ < s_.size())
			{
				SkipWs();
				std::string key;
				if (!ParseString(key, err))
					return false;
				SkipWs();
				if (pos_ >= s_.size() || s_[pos_] != ':')
				{
					err = "expected_colon";
					return false;
				}
				++pos_;
				Value val;
				if (!ParseValue(val, err))
					return false;
				out.obj[std::move(key)] = std::move(val);
				SkipWs();
				if (pos_ < s_.size() && s_[pos_] == ',')
				{
					++pos_;
					continue;
				}
				if (pos_ < s_.size() && s_[pos_] == '}')
				{
					++pos_;
					return true;
				}
				err = "expected_comma_or_rbrace";
				return false;
			}
			err = "unterminated_object";
			return false;
		}

		std::string_view s_;
		size_t pos_ = 0u;
	};
} // namespace json_detail

inline bool IsSafeManifestFilename(std::string_view name) noexcept
{
	if (name.empty() || name.size() > 128u)
		return false;
	if (name.find('/') != std::string_view::npos ||
	    name.find('\\') != std::string_view::npos ||
	    name.find("..") != std::string_view::npos)
		return false;
	return true;
}

inline bool ParseDp4aManifestJson(std::string_view jsonText, Dp4aManifest& out, std::string& error)
{
	out = {};
	json_detail::Value root;
	json_detail::Parser parser(jsonText);
	if (!parser.Parse(root, error) || root.kind != json_detail::Value::Kind::Object)
	{
		if (error.empty()) error = "root_not_object";
		return false;
	}

	const auto* sv = root.Get("schema_version");
	if (!sv || sv->kind != json_detail::Value::Kind::Number || static_cast<uint32_t>(sv->num) != 1u)
	{
		error = "unsupported_schema_version";
		return false;
	}
	out.schemaVersion = 1u;

	const auto* rsArr = root.Get("root_signatures");
	const auto* spvObj = root.Get("spv_files");
	const auto* varObj = root.Get("variants");
	const auto* nonConvArr = root.Get("non_conv");
	if (!rsArr || rsArr->kind != json_detail::Value::Kind::Array ||
	    !spvObj || spvObj->kind != json_detail::Value::Kind::Object ||
	    !varObj || varObj->kind != json_detail::Value::Kind::Object ||
	    !nonConvArr || nonConvArr->kind != json_detail::Value::Kind::Array)
	{
		error = "missing_required_sections";
		return false;
	}

	for (const auto& item : rsArr->arr)
	{
		const auto* f = item.Get("file");
		const auto* sha = item.Get("sha256");
		const auto* b = item.Get("bytes");
		if (!f || f->kind != json_detail::Value::Kind::String || !IsSafeManifestFilename(f->str) ||
		    !sha || sha->kind != json_detail::Value::Kind::String || sha->str.size() != 64u ||
		    !b || b->kind != json_detail::Value::Kind::Number || b->num <= 0.0)
		{
			error = "invalid_rs_entry";
			return false;
		}
		out.rootSignatures.push_back({ f->str, sha->str, static_cast<uint64_t>(b->num) });
	}

	for (const auto& [fname, item] : spvObj->obj)
	{
		const auto* sha = item.Get("sha256");
		const auto* b = item.Get("bytes");
		const auto* lanes = item.Get("lanes");
		const auto* rsFile = item.Get("rs_file");
		if (!IsSafeManifestFilename(fname) ||
		    !sha || sha->kind != json_detail::Value::Kind::String || sha->str.size() != 64u ||
		    !b || b->kind != json_detail::Value::Kind::Number || b->num < 20.0 ||
		    !lanes || lanes->kind != json_detail::Value::Kind::Number ||
		    !rsFile || rsFile->kind != json_detail::Value::Kind::String || !IsSafeManifestFilename(rsFile->str))
		{
			error = "invalid_spv_entry";
			return false;
		}
		const uint32_t laneVal = static_cast<uint32_t>(lanes->num);
		if (laneVal != 32u && laneVal != 64u)
		{
			error = "invalid_spv_lanes";
			return false;
		}
		out.spvFiles.push_back({ fname, sha->str, static_cast<uint64_t>(b->num), laneVal, rsFile->str });
	}

	for (const auto& [vname, item] : varObj->obj)
	{
		const auto* f = item.Get("file");
		const auto* rsFile = item.Get("rs_file");
		const auto* lanes = item.Get("lanes");
		if (vname.empty() ||
		    !f || f->kind != json_detail::Value::Kind::String || !IsSafeManifestFilename(f->str) ||
		    !rsFile || rsFile->kind != json_detail::Value::Kind::String || !IsSafeManifestFilename(rsFile->str) ||
		    !lanes || lanes->kind != json_detail::Value::Kind::Number)
		{
			error = "invalid_variant_entry";
			return false;
		}
		out.variants.push_back({ vname, f->str, rsFile->str, static_cast<uint32_t>(lanes->num) });
	}

	for (const auto& item : nonConvArr->arr)
	{
		const auto* n = item.Get("name");
		const auto* f = item.Get("file");
		const auto* dxilSha = item.Get("dxil_sha256");
		const auto* spvSha = item.Get("spv_sha256");
		const auto* b = item.Get("bytes");
		if (!n || n->kind != json_detail::Value::Kind::String || n->str.empty() ||
		    !f || f->kind != json_detail::Value::Kind::String || !IsSafeManifestFilename(f->str) ||
		    !dxilSha || dxilSha->kind != json_detail::Value::Kind::String || dxilSha->str.size() != 64u ||
		    !spvSha || spvSha->kind != json_detail::Value::Kind::String || spvSha->str.size() != 64u ||
		    !b || b->kind != json_detail::Value::Kind::Number || b->num < 20.0)
		{
			error = "invalid_non_conv_entry";
			return false;
		}
		out.nonConv.push_back({ n->str, f->str, dxilSha->str, spvSha->str, static_cast<uint64_t>(b->num) });
	}

	if (out.rootSignatures.empty() || out.spvFiles.empty() || out.variants.empty() || out.nonConv.empty())
	{
		error = "empty_manifest_sections";
		return false;
	}

	// Optional dispatch tables (conv_table & unet_table); when present, validate strictly against variants.
	const auto* convTbl = root.Get("conv_table");
	const auto* unetTbl = root.Get("unet_table");
	if (convTbl || unetTbl)
	{
		if (!convTbl || convTbl->kind != json_detail::Value::Kind::Array || convTbl->arr.size() != 2u ||
		    !unetTbl || unetTbl->kind != json_detail::Value::Kind::Array || unetTbl->arr.size() != 2u)
		{
			error = "invalid_dispatch_tables";
			return false;
		}
		std::unordered_map<std::string, bool> knownVariants;
		knownVariants.reserve(out.variants.size());
		for (const auto& v : out.variants)
			knownVariants[v.name] = true;

		auto convKindIndex = [](std::string_view layer) noexcept -> int {
			if (layer == "Stride2In112") return 0;
			if (layer == "In224")        return 1;
			if (layer == "Stride2In32")  return 2;
			if (layer == "In64")         return 3;
			return -1;
		};
		auto readPosU32 = [](const json_detail::Value& obj, const char* key, uint32_t& dst) noexcept -> bool {
			const auto* v = obj.Get(key);
			if (!v || v->kind != json_detail::Value::Kind::Number || v->num < 1.0)
				return false;
			dst = static_cast<uint32_t>(v->num);
			return true;
		};
		auto readNonNegU32 = [](const json_detail::Value& obj, const char* key, uint32_t& dst) noexcept -> bool {
			const auto* v = obj.Get(key);
			if (!v || v->kind != json_detail::Value::Kind::Number || v->num < 0.0)
				return false;
			dst = static_cast<uint32_t>(v->num);
			return true;
		};
		auto readBool = [](const json_detail::Value& obj, const char* key, bool& dst) noexcept -> bool {
			const auto* v = obj.Get(key);
			if (!v || v->kind != json_detail::Value::Kind::Bool)
				return false;
			dst = v->b;
			return true;
		};

		for (size_t w = 0u; w < 2u; ++w)
		{
			const auto& waveRows = convTbl->arr[w];
			if (waveRows.kind != json_detail::Value::Kind::Array || waveRows.arr.size() != 4u)
			{
				error = "invalid_conv_table_layers";
				return false;
			}
			uint32_t seenKindsMask = 0u;
			for (size_t l = 0u; l < 4u; ++l)
			{
				const auto& sizeRows = waveRows.arr[l];
				if (sizeRows.kind != json_detail::Value::Kind::Array || sizeRows.arr.size() != 3u)
				{
					error = "invalid_conv_table_sizes";
					return false;
				}
				int rowKind = -1;
				for (size_t s = 0u; s < 3u; ++s)
				{
					const auto& item = sizeRows.arr[s];
					const auto* vname = item.Get("variant");
					const auto* lname = item.Get("layer");
					if (!vname || vname->kind != json_detail::Value::Kind::String || !knownVariants.count(vname->str) ||
					    !lname || lname->kind != json_detail::Value::Kind::String)
					{
						error = "invalid_conv_table_entry";
						return false;
					}
					const int kIdx = convKindIndex(lname->str);
					if (kIdx < 0 || (rowKind >= 0 && kIdx != rowKind))
					{
						error = "invalid_conv_table_layer_name";
						return false;
					}
					rowKind = kIdx;
					ConvDotTableEntry e{};
					e.variant = vname->str;
					if (!readPosU32(item, "OC", e.OC) || !readPosU32(item, "PX", e.PX) ||
					    !readPosU32(item, "LANES", e.LANES) || !readPosU32(item, "WAVES", e.WAVES) ||
					    !readPosU32(item, "KSPLIT", e.KSPLIT))
					{
						error = "invalid_conv_table_params";
						return false;
					}
					out.tables.conv[w][static_cast<size_t>(kIdx)][s] = std::move(e);
				}
				seenKindsMask |= (1u << static_cast<uint32_t>(rowKind));
			}
			if (seenKindsMask != 0xFu)
			{
				error = "incomplete_conv_table_layers";
				return false;
			}
		}

		for (size_t w = 0u; w < 2u; ++w)
		{
			const auto& sizeRows = unetTbl->arr[w];
			if (sizeRows.kind != json_detail::Value::Kind::Array || sizeRows.arr.size() != 3u)
			{
				error = "invalid_unet_table_sizes";
				return false;
			}
			for (size_t s = 0u; s < 3u; ++s)
			{
				const auto& layerRows = sizeRows.arr[s];
				if (layerRows.kind != json_detail::Value::Kind::Array || layerRows.arr.size() != 12u)
				{
					error = "invalid_unet_table_layers";
					return false;
				}
				for (size_t l = 0u; l < 12u; ++l)
				{
					const auto& item = layerRows.arr[l];
					const auto* vname = item.Get("variant");
					if (!vname || vname->kind != json_detail::Value::Kind::String || !knownVariants.count(vname->str))
					{
						error = "invalid_unet_table_entry";
						return false;
					}
					UNetDotTableEntry e{};
					e.variant = vname->str;
					if (!readPosU32(item, "OC", e.OC) || !readPosU32(item, "PX", e.PX) ||
					    !readPosU32(item, "LANES", e.LANES) || !readPosU32(item, "WAVES", e.WAVES) ||
					    !readPosU32(item, "OSPLIT", e.OSPLIT) || !readPosU32(item, "BSPLIT", e.BSPLIT) ||
					    !readNonNegU32(item, "TW", e.TW) || !readBool(item, "patch", e.patch) ||
					    !readBool(item, "fused", e.fused))
					{
						error = "invalid_unet_table_params";
						return false;
					}
					out.tables.unet[w][s][l] = std::move(e);
				}
			}
		}
		out.tables.valid = true;

		// Optional: the kernels of a smaller U-Net, with the two passes around it. They are in a section of their own, with their own names. One that is
		// missing or malformed leaves them all out, and the U-Net has its whole size
		std::array<ScaledUNetEntry, 3> llpcScaled{};
		if (const auto* scale = root.Get("scale"); scale && scale->kind == json_detail::Value::Kind::Object)
		{
			const auto* names = scale->Get("variants");
			const auto* table = scale->Get("table");
			const auto* llpc = scale->Get("llpc");
			const auto* passes = scale->Get("non_conv");
			const auto isA = [](const json_detail::Value* v, json_detail::Value::Kind kind) noexcept { return v && v->kind == kind; };
			std::vector<ManifestVariantEntry> variants;
			std::vector<ManifestNonConvEntry> around;
			std::unordered_map<std::string, uint32_t> lanesOf;
			bool ok = isA(names, json_detail::Value::Kind::Object) && isA(table, json_detail::Value::Kind::Array) && table->arr.size() == 2u &&
			          isA(llpc, json_detail::Value::Kind::Array) && llpc->arr.size() == 3u && isA(passes, json_detail::Value::Kind::Array) && passes->arr.size() == 2u;
			if (ok)
				for (const auto& [name, item] : names->obj)
				{
					const auto* f = item.Get("file");
					const auto* rsFile = item.Get("rs_file");
					uint32_t lanes = 0u;
					ok = ok && !name.empty() && !knownVariants.count(name) && isA(f, json_detail::Value::Kind::String) && IsSafeManifestFilename(f->str) &&
					     isA(rsFile, json_detail::Value::Kind::String) && IsSafeManifestFilename(rsFile->str) && readPosU32(item, "lanes", lanes);
					if (!ok)
						break;
					variants.push_back({ name, f->str, rsFile->str, lanes });
					lanesOf[name] = lanes;
				}
			if (ok)
				for (const auto& item : passes->arr)
				{
					const auto* n = item.Get("name");
					const auto* f = item.Get("file");
					const auto* dxilSha = item.Get("dxil_sha256");
					const auto* spvSha = item.Get("spv_sha256");
					uint32_t bytes = 0u;
					ok = ok && isA(n, json_detail::Value::Kind::String) && isA(f, json_detail::Value::Kind::String) && IsSafeManifestFilename(f->str) &&
					     isA(dxilSha, json_detail::Value::Kind::String) && dxilSha->str.size() == 64u && isA(spvSha, json_detail::Value::Kind::String) && spvSha->str.size() == 64u &&
					     readPosU32(item, "bytes", bytes) && bytes >= 20u;
					if (!ok)
						break;
					around.push_back({ n->str, f->str, dxilSha->str, spvSha->str, bytes });
				}
			const auto readLayer = [&](const json_detail::Value& pair, const char* which, uint32_t lanes, UNetDotTableEntry& e) {
				const auto* item = pair.Get(which);
				const auto* vname = item ? item->Get("variant") : nullptr;
				if (!isA(vname, json_detail::Value::Kind::String))
					return false;
				const auto known = lanesOf.find(vname->str);
				e.variant = vname->str;
				return known != lanesOf.end() && known->second == lanes && readPosU32(*item, "OC", e.OC) && readPosU32(*item, "PX", e.PX) &&
				       readPosU32(*item, "LANES", e.LANES) && e.LANES == lanes && readPosU32(*item, "WAVES", e.WAVES) && readPosU32(*item, "OSPLIT", e.OSPLIT) &&
				       readPosU32(*item, "BSPLIT", e.BSPLIT) && readNonNegU32(*item, "TW", e.TW) && readBool(*item, "patch", e.patch) && readBool(*item, "fused", e.fused);
			};
			auto whole = out.tables.scaled;
			for (size_t w = 0u; ok && w < 2u; ++w)
			{
				ok = isA(&table->arr[w], json_detail::Value::Kind::Array) && table->arr[w].arr.size() == 3u;
				for (size_t s = 0u; ok && s < 3u; ++s)
					ok = readLayer(table->arr[w].arr[s], "first", w ? 64u : 32u, whole[w][s].first) && readLayer(table->arr[w].arr[s], "last", w ? 64u : 32u, whole[w][s].last);
			}
			for (size_t s = 0u; ok && s < 3u; ++s)
				ok = readLayer(llpc->arr[s], "first", 32u, llpcScaled[s].first) && readLayer(llpc->arr[s], "last", 32u, llpcScaled[s].last);
			if (ok)
			{
				out.tables.scaled = std::move(whole);
				out.tables.hasScaled = true;
				out.variants.insert(out.variants.end(), variants.begin(), variants.end());
				out.nonConv.insert(out.nonConv.end(), around.begin(), around.end());
			}
		}

		// The rows of a size's wave 32 kernels, into `to`. false: a kernel that isn't there, or a number that is missing
		const auto readConvRows = [&](VulkanDotTables& to, const json_detail::Value& rows, size_t size) {
			for (const auto& item : rows.arr)
			{
				const auto* vname = item.Get("variant");
				const auto* lname = item.Get("layer_name");
				const auto* first = item.Get("channels_first");
				if (!vname || vname->kind != json_detail::Value::Kind::String || !knownVariants.count(vname->str) ||
				    !lname || lname->kind != json_detail::Value::Kind::String)
					return false;
				const int kIdx = convKindIndex(lname->str);
				ConvDotTableEntry e{};
				e.variant = vname->str;
				if (kIdx < 0 || !readPosU32(item, "OC", e.OC) || !readPosU32(item, "PX", e.PX) ||
				    !readPosU32(item, "LANES", e.LANES) || !readPosU32(item, "WAVES", e.WAVES) ||
				    !readPosU32(item, "KSPLIT", e.KSPLIT) || (first && !readBool(item, "channels_first", e.channelsFirst)))
					return false;
				to.conv[0][static_cast<size_t>(kIdx)][size] = std::move(e);
			}
			return true;
		};
		const auto readUNetRows = [&](VulkanDotTables& to, const json_detail::Value& rows, size_t size) {
			for (const auto& item : rows.arr)
			{
				const auto* vname = item.Get("variant");
				const auto* layerNum = item.Get("layer");
				if (!vname || vname->kind != json_detail::Value::Kind::String || !knownVariants.count(vname->str) ||
				    !layerNum || layerNum->kind != json_detail::Value::Kind::Number)
					return false;
				const int lIdx = static_cast<int>(layerNum->num);
				UNetDotTableEntry e{};
				e.variant = vname->str;
				if (lIdx < 0 || lIdx >= 12 || !readPosU32(item, "OC", e.OC) || !readPosU32(item, "PX", e.PX) ||
				    !readPosU32(item, "LANES", e.LANES) || !readPosU32(item, "WAVES", e.WAVES) ||
				    !readPosU32(item, "OSPLIT", e.OSPLIT) || !readPosU32(item, "BSPLIT", e.BSPLIT) ||
				    !readNonNegU32(item, "TW", e.TW) || !readBool(item, "patch", e.patch) ||
				    !readBool(item, "fused", e.fused))
					return false;
				to.unet[0][size][static_cast<size_t>(lIdx)] = std::move(e);
			}
			return true;
		};
		// Optional: the kernels for AMD's own driver, all of the network at every size. One that is missing or malformed leaves them all out
		if (const auto* llpc = root.Get("llpc_table"))
		{
			VulkanDotTables whole = out.tables;
			const auto* lanes = llpc->Get("lanes");
			const auto* sizes = llpc->Get("sizes");
			bool ok = lanes && lanes->kind == json_detail::Value::Kind::Number && static_cast<uint32_t>(lanes->num) == 32u &&
			          sizes && sizes->kind == json_detail::Value::Kind::Array && sizes->arr.size() == 3u;
			for (size_t s = 0u; ok && s < 3u; ++s)
			{
				for (auto& kind : whole.conv[0]) kind[s] = {};
				whole.unet[0][s] = {};
				const auto* conv = sizes->arr[s].Get("conv");
				const auto* unet = sizes->arr[s].Get("unet");
				ok = conv && conv->kind == json_detail::Value::Kind::Array && unet && unet->kind == json_detail::Value::Kind::Array &&
				     readConvRows(whole, *conv, s) && readUNetRows(whole, *unet, s);
				for (const auto& kind : whole.conv[0]) ok = ok && kind[s].LANES == 32u;
				for (const auto& layer : whole.unet[0][s]) ok = ok && layer.LANES == 32u;
			}
			if (whole.hasScaled)
				whole.scaled[0] = llpcScaled;
			if (ok)
				out.llpcTables = std::move(whole);
		}

		// Optional P1-C (W2) RDNA 2 fast_table: copy base tables and replace up to 6 [wave32][Medium] entries, then those of "sizes".
		// Any unknown variant or malformed entry discards the entire fast table without failing the base manifest.
		const auto* fastTbl = root.Get("fast_table");
		if (fastTbl && fastTbl->kind == json_detail::Value::Kind::Object)
		{
			VulkanDotTables fast = out.tables;
			fast.valid = false;
			bool fastOk = true;
			const auto* fLanes = fastTbl->Get("lanes");
			const auto* fSize = fastTbl->Get("size");
			const auto* fConv = fastTbl->Get("conv");
			const auto* fUnet = fastTbl->Get("unet");
			if (!fLanes || fLanes->kind != json_detail::Value::Kind::Number || static_cast<uint32_t>(fLanes->num) != 32u ||
			    !fSize || fSize->kind != json_detail::Value::Kind::String || fSize->str != "Medium" ||
			    !fConv || fConv->kind != json_detail::Value::Kind::Array ||
			    !fUnet || fUnet->kind != json_detail::Value::Kind::Array ||
			    fConv->arr.size() != 3u || fUnet->arr.size() != 3u)
			{
				fastOk = false;
			}
			const auto readConvs = [&](const json_detail::Value& rows, size_t size) { return readConvRows(fast, rows, size); };
			const auto readUNets = [&](const json_detail::Value& rows, size_t size) { return readUNetRows(fast, rows, size); };
			fastOk = fastOk && readConvs(*fConv, 1u) && readUNets(*fUnet, 1u);
			// The shapes for RADV, by size: after the ones above, which they stand in for where there are both
			if (const auto* sizes = fastOk ? fastTbl->Get("sizes") : nullptr)
			{
				fastOk = sizes->kind == json_detail::Value::Kind::Array && sizes->arr.size() == 3u;
				for (size_t s = 0u; fastOk && s < 3u; ++s)
				{
					const auto* conv = sizes->arr[s].Get("conv");
					const auto* unet = sizes->arr[s].Get("unet");
					fastOk = conv && conv->kind == json_detail::Value::Kind::Array && unet && unet->kind == json_detail::Value::Kind::Array &&
					         readConvs(*conv, s) && readUNets(*unet, s);
				}
			}
			if (const auto* up = fastOk ? fastTbl->Get("up") : nullptr)
			{
				fastOk = up->kind == json_detail::Value::Kind::String && knownVariants.count(up->str) != 0u;
				if (fastOk)
					fast.up = up->str;
			}
			if (const auto* products = fastOk ? fastTbl->Get("products") : nullptr)
			{
				const auto readEntry = [&](const json_detail::Value& item, UNetProductsEntry& e) {
					const auto* vname = item.Get("variant");
					if (!vname || vname->kind != json_detail::Value::Kind::String || !knownVariants.count(vname->str) || !readNonNegU32(item, "layer", e.layer) ||
					    !readPosU32(item, "wide", e.wide) || !readPosU32(item, "tall", e.tall) || e.layer >= 12u)
						return false;
					e.variant = vname->str;
					return true;
				};
				const auto* layers = products->Get("layers");
				const auto* rows = products->Get("rows");
				fastOk = layers && layers->kind == json_detail::Value::Kind::Array && !layers->arr.empty() && rows && readEntry(*rows, fast.productRows) &&
				         fast.productRows.layer == 11u;
				uint32_t seen = 0u;
				for (size_t n = 0u; fastOk && n < layers->arr.size(); ++n)
				{
					UNetProductsEntry e{};
					fastOk = readEntry(layers->arr[n], e) && (seen >> e.layer & 1u) == 0u;
					seen |= 1u << e.layer;
					fast.products.push_back(std::move(e));
				}
			}
			if (fastOk)
			{
				fast.valid = true;
				out.fastTables = std::move(fast);
			}
		}
	}
	return true;
}

// Whether a kernel is the fast table's alone. One of those that can't be made takes no part of the network with it: the usual ones run again
inline constexpr bool IsFastVariant(std::string_view name) noexcept
{
	return name.starts_with("Delta") || name.starts_with("Aco");
}

// ---- P1-C (W2) FastNetworks gate policy (RDNA 2, wave32, Medium 1440p) ---------------------------

struct FastNetworksGateInput
{
	bool iniEnabled = false;
	bool envSet = false;
	bool envValue = false;
	bool isRdna2 = false;
	bool isRdna3 = false;    // DX12: upstream's own kernels in waves of 64 against those in waves of 32. On RDNA 2 they come after Delta-FG's
	bool takesWave64 = false; // RDNA 3 has no others
	bool others = false;     // any other card: the kernels that were made for RDNA 2 run on all that take waves of 32, and the clock says whether they are faster
	uint32_t waveSize = 0u;
	bool hasFastPayload = false;
	bool pipelineFailed = false;
	bool llpcKernels = false; // UsesLlpcKernels' run instead
};

struct FastNetworksGateDecision
{
	bool enabled = false;
	const char* reason = "off_in_menu";
};

inline constexpr FastNetworksGateDecision ResolveFastNetworksGate(const FastNetworksGateInput& in) noexcept
{
	if (in.pipelineFailed) return { false, "pipeline_failed" };
	if (in.envSet && !in.envValue) return { false, "env_off" };
	const bool requested = in.envSet ? in.envValue : in.iniEnabled;
	if (!requested) return { false, "off_in_menu" };
	if (!in.isRdna2 && !in.isRdna3 && !in.others) return { false, "not_rdna2" };
	if (in.waveSize != 32u) return { false, "not_wave32" };
	if (in.llpcKernels) return { false, "amd_driver_has_its_own" };
	if (in.isRdna3 && !in.takesWave64) return { false, "no_wave64" };
	if (!in.hasFastPayload) return { false, "no_payload" };
	return { true, "on" };
}

// ---- Vulkan DotSupport policy (RDNA 2 Preferred, GFX11+ wave64 else wave32, env overrides) ---------

enum class SelfTestState : uint8_t
{
	NotRun = 0,
	Pending = 1,
	Passed = 2,
	Failed = 3,
};

struct VulkanDotSupportInput
{
	bool hasDevice = false;
	bool dot4x8SignedAccelerated = false;
	bool subgroupSizeControl = false;
	bool computeFullSubgroups = false;
	bool requiredSubgroupComputeStage = false;
	uint32_t minSubgroupSize = 0u;
	uint32_t maxSubgroupSize = 0u;
	uint32_t vendorId = 0u;
	uint32_t deviceId = 0u;
	VulkanPolicy::AmdArch amdArch = VulkanPolicy::AmdArch::Unknown;
	bool payloadReady = false;
	SelfTestState selfTestState = SelfTestState::NotRun;
	std::optional<std::string_view> primaryEnv; // XEFG_DOT_PORT
	std::optional<std::string_view> aliasEnv;   // DLSSG_TO_XEFG_DOT
	std::optional<std::string_view> waveEnv;    // DLSSG_TO_XEFG_DOT_WAVE ("32" or "64")
	uint64_t minStorageBufferOffsetAlignment = 0u; // > 64 breaks U-Net params+64 root SRV offset
	bool llpcKernels = false; // see UsesLlpcKernels: only for waves of 32, whatever the variable says
};

// AMD's own Vulkan driver, on Windows or AMDVLK, compiles with LLPC, which makes slow code of the kernels that ACO likes: an RX 6600 lost half of its
// speed with them (dlssg-to-xefg 5ce0216, GPL-3.0). XEFG_DP4A_LLPC=0 or 1 says otherwise, to compare. They are for waves of 32 only, which AMD's cards
// before RDNA don't have, so there it's never them, whatever the variable says (Valarck's v25). driverId: VkDriverId. least, most: the card's waves
inline constexpr bool UsesLlpcKernels(uint32_t driverId, uint32_t least, uint32_t most, std::optional<std::string_view> env) noexcept
{
	if (least > 32u || most < 32u)
		return false;
	if (env.has_value() && (*env == "0" || *env == "1"))
		return *env == "1";
	return driverId == 1u || driverId == 2u; // VK_DRIVER_ID_AMD_PROPRIETARY, VK_DRIVER_ID_AMD_OPEN_SOURCE
}

struct VulkanDotSupportDecision
{
	xefg_dp4a_perf::DotSupportLevel level = xefg_dp4a_perf::DotSupportLevel::None;
	uint32_t waveSize = 0u;
	const char* reason = "none";
	const char* envSource = nullptr;
	bool envInvalid = false;
};

inline constexpr VulkanDotSupportDecision ResolveVulkanDotSupport(const VulkanDotSupportInput& in) noexcept
{
	if (!in.hasDevice)
		return { xefg_dp4a_perf::DotSupportLevel::None, 0u, "no_device", nullptr, false };
	if (!in.payloadReady)
		return { xefg_dp4a_perf::DotSupportLevel::None, 0u, "no_payload", nullptr, false };
	if (in.selfTestState == SelfTestState::Failed)
		return { xefg_dp4a_perf::DotSupportLevel::None, 0u, "self_test_failed", nullptr, false };
	if (!in.dot4x8SignedAccelerated)
		return { xefg_dp4a_perf::DotSupportLevel::None, 0u, "no_dot4x8_accel", nullptr, false };
	if (!in.subgroupSizeControl || !in.computeFullSubgroups || !in.requiredSubgroupComputeStage)
		return { xefg_dp4a_perf::DotSupportLevel::None, 0u, "no_subgroup_control", nullptr, false };
	if (in.minStorageBufferOffsetAlignment > 64u)
		return { xefg_dp4a_perf::DotSupportLevel::None, 0u, "storage_offset_align_gt_64", nullptr, false };

	const bool has32 = (in.minSubgroupSize <= 32u && in.maxSubgroupSize >= 32u);
	const bool has64 = (in.minSubgroupSize <= 64u && in.maxSubgroupSize >= 64u);
	if (!has32 && !has64)
		return { xefg_dp4a_perf::DotSupportLevel::None, 0u, "unsupported_subgroup_size", nullptr, false };

	const bool isAmd = (in.vendorId == xefg_dp4a_perf::kVendorAmd);
	const bool isRdna2 = isAmd && (in.amdArch == VulkanPolicy::AmdArch::Rdna2);
	const bool isGfx11Plus = isAmd &&
		(in.amdArch == VulkanPolicy::AmdArch::Rdna3 || in.amdArch == VulkanPolicy::AmdArch::Rdna4);

	// Default wave size: 64 on AMD GFX11+, else 32 (matching upstream DotSettings).
	uint32_t wave = (isGfx11Plus && has64) ? 64u : (has32 ? 32u : 64u);
	if (in.waveEnv.has_value())
	{
		const std::string_view w = xefg_dp4a_perf::detail::DotTrimAscii(*in.waveEnv);
		if (w == "64" && has64)
			wave = 64u;
		else if (w == "32" && has32)
			wave = 32u;
	}
	if (in.llpcKernels && has32)
		wave = 32u;

	if (in.primaryEnv.has_value())
	{
		bool inv = false;
		if (const auto parsed = xefg_dp4a_perf::detail::ParseDotPrimaryBool(*in.primaryEnv, inv); parsed.has_value())
		{
			if (!*parsed)
				return { xefg_dp4a_perf::DotSupportLevel::None, wave, "env_disabled", "XEFG_DOT_PORT", false };
			return { xefg_dp4a_perf::DotSupportLevel::Preferred, wave, "env_forced", "XEFG_DOT_PORT", false };
		}
		if (inv)
		{
			if (isRdna2)
				return { xefg_dp4a_perf::DotSupportLevel::Preferred, wave, "rdna2_default_invalid_env", "XEFG_DOT_PORT", true };
			return { xefg_dp4a_perf::DotSupportLevel::Usable, wave, "usable_invalid_env", "XEFG_DOT_PORT", true };
		}
	}

	if (in.aliasEnv.has_value())
	{
		if (const auto parsed = xefg_dp4a_perf::detail::ParseDotUpstreamBool(*in.aliasEnv); parsed.has_value())
		{
			if (!*parsed)
				return { xefg_dp4a_perf::DotSupportLevel::None, wave, "env_disabled", "DLSSG_TO_XEFG_DOT", false };
			return { xefg_dp4a_perf::DotSupportLevel::Preferred, wave, "env_forced", "DLSSG_TO_XEFG_DOT", false };
		}
	}

	if (isRdna2)
		return { xefg_dp4a_perf::DotSupportLevel::Preferred, wave, "rdna2_default", nullptr, false };
	return { xefg_dp4a_perf::DotSupportLevel::Usable, wave, "vk_dot_usable", nullptr, false };
}

// ---- V3: Vulkan in-frame DP4A dot port gate (keeps Fallback conservative) --------------------------

struct VulkanDotPortGateInput
{
	int32_t effectivePath = xefg_dp4a_perf::kPathFallback;
	int32_t model = xefg_dp4a_perf::kDp4aModel;
	xefg_dp4a_perf::DotSupportLevel dotSupport = xefg_dp4a_perf::DotSupportLevel::None;
	uint32_t waveSize = 0u;
	bool payloadReady = false;
	bool hasDispatchTables = false;
	bool yielded = false;
	bool wholePathEnvDisabled = false; // XEFG_DP4A_PERF=0
	bool portEnvDisabled = false;      // XEFG_DP4A_PORT=0 or DLSSG_TO_XEFG_PORT=0
	bool model16UNet = false;          // the setting: model 16's U-Net by the same kernels (NetworkPortPolicy.h)
	bool matrixCores = false;          // its layers run on them, which is faster
};

struct VulkanDotPortGateDecision
{
	bool active = false;
	uint32_t waveSize = 0u;
	const char* reason = "inactive";
};

inline constexpr VulkanDotPortGateDecision ResolveVulkanDotPortGate(const VulkanDotPortGateInput& in) noexcept
{
	const bool model16 = in.model == 16 && in.model16UNet;
	if (model16 && in.matrixCores)
		return { false, 0u, "matrix_cores" };
	if (!model16 && in.effectivePath != xefg_dp4a_perf::kPathDp4aPerformance)
		return { false, 0u, "other_path" };
	if (!model16 && in.model != xefg_dp4a_perf::kDp4aModel)
		return { false, 0u, "other_model" };
	if (in.yielded)
		return { false, 0u, "yielded" };
	if (in.wholePathEnvDisabled)
		return { false, 0u, "env_disabled" };
	if (in.portEnvDisabled)
		return { false, 0u, "port_env_disabled" };
	if (!in.payloadReady || !in.hasDispatchTables)
		return { false, 0u, "no_payload" };
	if (in.dotSupport == xefg_dp4a_perf::DotSupportLevel::None)
		return { false, 0u, "dot_unsupported" };
	if (in.waveSize != 32u && in.waveSize != 64u)
		return { false, 0u, "invalid_wave_size" };
	const bool preferred = (in.dotSupport == xefg_dp4a_perf::DotSupportLevel::Preferred);
	return { true, in.waveSize, preferred ? "vk_dot_preferred" : "vk_dot_usable" };
}

// ---- Deterministic In64Small startup self-test (matches PortConvDot.comp CIN=64 COUT=64 KS=3) ------

namespace In64SmallTest
{
constexpr uint32_t kCin = 64u;
constexpr uint32_t kCout = 64u;
constexpr uint32_t kKs = 3u;
constexpr uint32_t kStride = 1u;
constexpr uint32_t kCb = kCin / 16u;     // 4
constexpr uint32_t kCoutBlocks = kCout / 16u; // 4
constexpr uint32_t kTaps = kKs * kKs;    // 9
constexpr uint32_t kKSteps = kTaps * kCb; // 36
constexpr uint32_t kW = 4u;
constexpr uint32_t kH = 4u;
constexpr uint32_t kWP = kW + 2u;        // 6
constexpr uint32_t kInH = kH;            // 4
constexpr uint32_t kInWP = kW + 2u;      // 6
constexpr uint32_t kBlockStride = (kInH + 2u) * kInWP; // 36 pixels per channel block
constexpr uint32_t kPosScale = 1u;
constexpr uint32_t kShifts = (4u) | (4u << 8); // shiftPos=4, shiftNeg=4
constexpr uint32_t kClampV = 32768u;
constexpr uint32_t kDispatchX = 1u;
constexpr uint32_t kDispatchY = kCout / 16u; // 4 (OC=16 for both wave32 and wave64 In64Small)
constexpr uint32_t kDispatchZ = 1u;

constexpr size_t kInputDwords = size_t(kCb) * kBlockStride * 4u;         // 576 dwords (2304 B)
constexpr size_t kWeightDwords = size_t(kCoutBlocks) * kKSteps * 64u;    // 9216 dwords (36864 B)
constexpr size_t kParamDwords = size_t(kCout) * 2u;                      // 128 dwords (512 B)
constexpr size_t kOutputDwords = size_t(kCoutBlocks) * (kH + 2u) * kWP * 4u; // 576 dwords (2304 B)

struct Buffers
{
	std::vector<uint32_t> input;
	std::vector<int32_t> weights;
	std::vector<int32_t> params;
	std::vector<uint32_t> expectedOut;
	uint32_t pushConstants[12]{};
};

inline int32_t DotPacked4x8Signed(uint32_t a, int32_t b) noexcept
{
	int32_t sum = 0;
	for (uint32_t i = 0u; i < 4u; ++i)
	{
		const int8_t av = static_cast<int8_t>((a >> (8u * i)) & 0xFFu);
		const int8_t bv = static_cast<int8_t>((static_cast<uint32_t>(b) >> (8u * i)) & 0xFFu);
		sum += int32_t(av) * int32_t(bv);
	}
	return sum;
}

inline int32_t RequantRef(int32_t v, int32_t negScale) noexcept
{
	const int32_t lo = -static_cast<int32_t>(kClampV);
	const int32_t hi = static_cast<int32_t>(kClampV) - 1;
	v = std::clamp(v, lo, hi);
	const uint32_t shiftPos = kShifts & 31u;
	const uint32_t shiftNeg = (kShifts >> 8u) & 31u;
	const int32_t roundPos = static_cast<int32_t>(1u << ((kShifts + 31u) & 31u));
	const int32_t roundNeg = static_cast<int32_t>(1u << (((kShifts >> 8u) + 31u) & 31u));
	const int32_t posPart = (static_cast<int32_t>(kPosScale) * std::max(v, 0) + roundPos) >> shiftPos;
	const int32_t negPart = (std::min(v, 0) * negScale + roundNeg) >> shiftNeg;
	return std::clamp(posPart + negPart, -128, 127);
}

inline Buffers BuildDeterministicCase()
{
	Buffers buf;
	buf.input.resize(kInputDwords, 0u);
	buf.weights.resize(kWeightDwords, 0);
	buf.params.resize(kParamDwords, 0);
	buf.expectedOut.resize(kOutputDwords, 0u);

	auto pack4 = [](int8_t b0, int8_t b1, int8_t b2, int8_t b3) noexcept -> uint32_t {
		return (uint32_t(uint8_t(b0))) |
		       (uint32_t(uint8_t(b1)) << 8u) |
		       (uint32_t(uint8_t(b2)) << 16u) |
		       (uint32_t(uint8_t(b3)) << 24u);
	};

	uint32_t rng = 0x13579BDFu;
	auto nextByte = [&]() noexcept -> int8_t {
		rng = rng * 1664525u + 1013904223u;
		// Keep magnitudes in [-7, +7] so sums span positive & negative without saturating everything
		return static_cast<int8_t>(static_cast<int32_t>((rng >> 24u) % 15u) - 7);
	};

	for (size_t i = 0u; i < kInputDwords; ++i)
		buf.input[i] = pack4(nextByte(), nextByte(), nextByte(), nextByte());

	for (size_t i = 0u; i < kWeightDwords; ++i)
		buf.weights[i] = static_cast<int32_t>(pack4(nextByte(), nextByte(), nextByte(), nextByte()));

	for (uint32_t oc = 0u; oc < kCout; ++oc)
	{
		buf.params[2u * oc + 0u] = static_cast<int32_t>((oc % 7u) - 3u) * 8; // bias
		buf.params[2u * oc + 1u] = static_cast<int32_t>(1u + (oc % 3u));     // negScale
	}

	buf.pushConstants[0] = kW;
	buf.pushConstants[1] = kH;
	buf.pushConstants[2] = kWP;
	buf.pushConstants[3] = kPosScale;
	buf.pushConstants[4] = kShifts;
	buf.pushConstants[5] = 1u; // unitsX (unused)
	buf.pushConstants[6] = kInH;
	buf.pushConstants[7] = kInWP;
	buf.pushConstants[8] = kClampV;

	// CPU reference matching PortConvDot.comp exactly
	for (uint32_t y = 0u; y < kH; ++y)
	{
		for (uint32_t x = 0u; x < kW; ++x)
		{
			const uint32_t base = kStride * (y * kInWP + x);
			const uint32_t at = (y + 1u) * kWP + (x + 1u);
			for (uint32_t ocBlock = 0u; ocBlock < kCoutBlocks; ++ocBlock)
			{
				const uint32_t oc0 = ocBlock * 16u;
				int32_t acc[16]{};
				for (uint32_t tap = 0u; tap < kTaps; ++tap)
				{
					const uint32_t tapOff = (tap / kKs) * kInWP + (tap % kKs);
					for (uint32_t cb = 0u; cb < kCb; ++cb)
					{
						const uint32_t inPixelIdx = base + tapOff + cb * kBlockStride;
						for (uint32_t j = 0u; j < 16u; ++j)
						{
							for (uint32_t d = 0u; d < 4u; ++d)
							{
								const uint32_t xWord = buf.input[inPixelIdx * 4u + d];
								const uint32_t wIdx = ocBlock * (kKSteps * 64u) + (tap * kCb + cb) * 64u + j * 4u + d;
								acc[j] += DotPacked4x8Signed(xWord, buf.weights[wIdx]);
							}
						}
					}
				}
				const uint32_t outWordBase = (ocBlock * (kH + 2u) * kWP + at) * 4u;
				for (uint32_t q = 0u; q < 4u; ++q)
				{
					uint32_t packed = 0u;
					for (uint32_t k = 0u; k < 4u; ++k)
					{
						const uint32_t oc = oc0 + 4u * q + k;
						const int32_t bias = buf.params[2u * oc + 0u];
						const int32_t negScale = buf.params[2u * oc + 1u];
						const int32_t rq = RequantRef(acc[4u * q + k] + bias, negScale);
						packed |= (static_cast<uint32_t>(rq) & 0xFFu) << (8u * k);
					}
					buf.expectedOut[outWordBase + q] = packed;
				}
			}
		}
	}
	return buf;
}

struct CompareResult
{
	bool ok = false;
	uint32_t checkedWords = 0u;
	uint32_t mismatches = 0u;
	uint32_t firstMismatchWord = 0u;
	uint32_t expected = 0u;
	uint32_t actual = 0u;
};

inline CompareResult CompareOutput(const uint32_t* actual, size_t actualWords, const std::vector<uint32_t>& expected) noexcept
{
	CompareResult r;
	if (!actual || actualWords < kOutputDwords || expected.size() < kOutputDwords)
		return r;
	for (uint32_t y = 0u; y < kH; ++y)
	{
		for (uint32_t x = 0u; x < kW; ++x)
		{
			const uint32_t at = (y + 1u) * kWP + (x + 1u);
			for (uint32_t ocBlock = 0u; ocBlock < kCoutBlocks; ++ocBlock)
			{
				const uint32_t base = (ocBlock * (kH + 2u) * kWP + at) * 4u;
				for (uint32_t q = 0u; q < 4u; ++q)
				{
					const uint32_t idx = base + q;
					++r.checkedWords;
					if (actual[idx] != expected[idx])
					{
						if (r.mismatches == 0u)
						{
							r.firstMismatchWord = idx;
							r.expected = expected[idx];
							r.actual = actual[idx];
						}
						++r.mismatches;
					}
				}
			}
		}
	}
	r.ok = (r.mismatches == 0u && r.checkedWords == kW * kH * kCoutBlocks * 4u);
	return r;
}

inline const char* VariantNameForWave(uint32_t waveSize) noexcept
{
	return (waveSize == 64u) ? "PortConvDot64In64Small" : "PortConvDot32In64Small";
}
} // namespace In64SmallTest

// ---- Deterministic UNet L10 Small startup self-test (matches PortUNetConvDot.comp CIN=16 COUT=16 LO=-128) ----

namespace UNetL10SmallTest
{
constexpr uint32_t kLayerIndex = 10u;
constexpr uint32_t kSizeClass = 0u; // Small
constexpr uint32_t kCin = 16u;
constexpr uint32_t kCout = 16u;
constexpr uint32_t kKs = 3u;
constexpr uint32_t kCb = kCin / 16u;     // 1
constexpr uint32_t kTaps = kKs * kKs;    // 9
constexpr uint32_t kW = 4u;
constexpr uint32_t kH = 4u;
constexpr uint32_t kWP = kW + 2u;        // 6
constexpr uint32_t kInWP = kW + 2u;      // 6
constexpr uint32_t kInHB = kH + 2u;      // 6
constexpr uint32_t kOutW = kW;           // 4
constexpr uint32_t kOutH = kH;           // 4
constexpr uint32_t kOutHB = kH + 2u;     // 6
constexpr size_t kOutputDwords = size_t(kOutHB) * kWP * 4u; // 144 dwords (576 B)
constexpr uint32_t kBiasByteOffset = kCout * sizeof(float); // 64 bytes (validates minStorageBufferOffsetAlignment <= 64)
constexpr uint32_t kDispatchX = 1u;
constexpr uint32_t kDispatchY = 1u;
constexpr uint32_t kDispatchZ = 1u;
constexpr int32_t kLoClamp = -128;

struct Buffers
{
	uint32_t pushConstants[12]{};
	std::vector<uint32_t> input;     // [CB * inHB * inWP * 4]
	std::vector<int32_t> weights;    // [TAPS * CB * 64]
	std::vector<float> params;       // [16 Scale | 16 Bias] = 32 floats (128 bytes)
	std::vector<uint32_t> expectedOut; // [outHB * WP * 4]
};

inline uint32_t PackS8x4(int8_t a, int8_t b, int8_t c, int8_t d) noexcept
{
	return static_cast<uint32_t>(static_cast<uint8_t>(a))
		| (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8u)
		| (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16u)
		| (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24u);
}

inline Buffers BuildDeterministicCase()
{
	Buffers b{};
	// { W, H, WP, unitsX, inHB, inWP, outW, outH, outHB, unitsY, skipWP, skipHB }
	b.pushConstants[0] = kW;
	b.pushConstants[1] = kH;
	b.pushConstants[2] = kWP;
	b.pushConstants[3] = 0u;
	b.pushConstants[4] = kInHB;
	b.pushConstants[5] = kInWP;
	b.pushConstants[6] = kOutW;
	b.pushConstants[7] = kOutH;
	b.pushConstants[8] = kOutHB;
	b.pushConstants[9] = 0u;
	b.pushConstants[10] = 0u;
	b.pushConstants[11] = 0u;

	const uint32_t blockPixels = kInHB * kInWP; // 36
	b.input.assign(static_cast<size_t>(kCb) * blockPixels * 4u, 0u);
	for (uint32_t y = 0u; y < kH; ++y)
	{
		for (uint32_t x = 0u; x < kW; ++x)
		{
			const uint32_t pix = (y + 1u) * kInWP + (x + 1u);
			for (uint32_t d = 0u; d < 4u; ++d)
			{
				int8_t vals[4]{};
				for (uint32_t lane = 0u; lane < 4u; ++lane)
				{
					const uint32_t ch = d * 4u + lane;
					const uint32_t h = (x * 13u + y * 29u + ch * 7u + 5u) & 31u;
					vals[lane] = static_cast<int8_t>(static_cast<int32_t>(h) - 16);
				}
				b.input[pix * 4u + d] = PackS8x4(vals[0], vals[1], vals[2], vals[3]);
			}
		}
	}

	b.weights.assign(static_cast<size_t>(kTaps) * kCb * 64u, 0);
	for (uint32_t tap = 0u; tap < kTaps; ++tap)
	{
		for (uint32_t oc = 0u; oc < kCout; ++oc)
		{
			for (uint32_t d = 0u; d < 4u; ++d)
			{
				int8_t vals[4]{};
				for (uint32_t lane = 0u; lane < 4u; ++lane)
				{
					const uint32_t ic = d * 4u + lane;
					const uint32_t h = (tap * 11u + oc * 5u + ic * 3u + 1u) % 7u;
					vals[lane] = static_cast<int8_t>(static_cast<int32_t>(h) - 3);
				}
				const uint32_t packed = PackS8x4(vals[0], vals[1], vals[2], vals[3]);
				b.weights[tap * 64u + oc * 4u + d] = static_cast<int32_t>(packed);
			}
		}
	}

	// Exact power-of-two scales + integer biases => zero cross-vendor float rounding ambiguity.
	b.params.assign(kCout * 2u, 0.0f);
	static constexpr float kScales[4] = { 0.25f, -0.25f, 0.5f, -0.5f };
	for (uint32_t oc = 0u; oc < kCout; ++oc)
	{
		b.params[oc] = kScales[oc & 3u];
		b.params[kCout + oc] = static_cast<float>(static_cast<int32_t>((oc * 7u) % 19u) - 9);
	}

	b.expectedOut.assign(static_cast<size_t>(kOutHB) * kWP * 4u, 0u);
	for (uint32_t py = 0u; py < kOutH; ++py)
	{
		for (uint32_t px = 0u; px < kOutW; ++px)
		{
			const uint32_t outBase = ((py + 1u) * kWP + (px + 1u)) * 4u;
			for (uint32_t q = 0u; q < 4u; ++q)
			{
				uint32_t packedOut = 0u;
				for (uint32_t c = 0u; c < 4u; ++c)
				{
					const uint32_t oc = q * 4u + c;
					int32_t acc = 0;
					for (uint32_t tap = 0u; tap < kTaps; ++tap)
					{
						const uint32_t dy = tap / 3u;
						const uint32_t dx = tap % 3u;
						const uint32_t inPix = (py + dy) * kInWP + (px + dx);
						for (uint32_t d = 0u; d < 4u; ++d)
						{
							const uint32_t act = b.input[inPix * 4u + d];
							acc += In64SmallTest::DotPacked4x8Signed(act, b.weights[tap * 64u + oc * 4u + d]);
						}
					}
					const float f = static_cast<float>(acc) * b.params[oc] + b.params[kCout + oc];
					int32_t qv = static_cast<int32_t>(f);
					if (qv < kLoClamp) qv = kLoClamp;
					if (qv > 127) qv = 127;
					packedOut |= (static_cast<uint32_t>(qv) & 0xFFu) << (8u * c);
				}
				b.expectedOut[outBase + q] = packedOut;
			}
		}
	}
	return b;
}

inline In64SmallTest::CompareResult CompareOutput(const uint32_t* actual, size_t actualWords,
                                                  const std::vector<uint32_t>& expected) noexcept
{
	In64SmallTest::CompareResult r;
	if (!actual || actualWords < kOutputDwords || expected.size() < kOutputDwords)
		return r;
	for (uint32_t y = 0u; y < kH; ++y)
	{
		for (uint32_t x = 0u; x < kW; ++x)
		{
			const uint32_t at = (y + 1u) * kWP + (x + 1u);
			const uint32_t base = at * 4u;
			for (uint32_t q = 0u; q < 4u; ++q)
			{
				const uint32_t idx = base + q;
				++r.checkedWords;
				if (actual[idx] != expected[idx])
				{
					if (r.mismatches == 0u)
					{
						r.firstMismatchWord = idx;
						r.expected = expected[idx];
						r.actual = actual[idx];
					}
					++r.mismatches;
				}
			}
		}
	}
	r.ok = (r.mismatches == 0u && r.checkedWords == kW * kH * 4u);
	return r;
}
} // namespace UNetL10SmallTest
} // namespace VulkanDp4aPolicy
