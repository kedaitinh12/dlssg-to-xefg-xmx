// SPDX-License-Identifier: GPL-3.0-or-later
//
// Offline ISA statistics for the XeMFG Vulkan cooperative-matrix kernels, no game needed.
// Compiles every L_*.spv of a coopmat payload folder (and its variant subfolders) with the same specialization
// constants and subgroup settings as CoopMatrixRoute::EnsurePipeline (16x16x16, Wave32, workgroup size from
// VulkanPolicy::SelectCoopMatWorkgroupSize, WG_SWIZZLE 8), with VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR, and
// prints one "coopmat_isa" line per pipeline in the in-game log format, so xefg_rdna3_linux_isa_stats.sh reads it.
//
// Third mode, --raw <folder with manifest.tsv>: builds arbitrary SPIR-V kernels listed in manifest.tsv (name, header,
// kind, lanes, source, defines; tools/extract_upstream_spirv.py writes it for upstream dlssg-to-xefg's network port
// kernels), with a required subgroup size of 32 for "coop" kernels and of the manifest's lanes for "dot" ones, no
// specialization constants, and prints one "upstream_isa" line per pipeline.
//
// Second mode, --dot-fuse <.../xefg_mfg_programs/vulkan>: builds every XeFG program that has packed 4x8-bit dots twice,
// as shipped and after xvk::FuseDotAccumulate (the runtime's dot_fuse), and compares the driver's statistics.
//
// Build: g++ -std=c++20 -O2 -I <Vulkan-Headers>/include -I <repo>/src xefg_coopmat_isa_offline.cpp -ldl -o xefg_coopmat_isa_offline
// Run:   ./xefg_coopmat_isa_offline <.../xefg_mfg_programs/vulkan/coopmat> [--all-sets]
//        ./xefg_coopmat_isa_offline --dot-fuse <.../xefg_mfg_programs/vulkan>
// The Vulkan loader is opened at run time (libvulkan.so.1), nothing links against it.
#include <vulkan/vulkan.h>

#include "vulkan/SpirvDotFuse.h"

#include <dlfcn.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace
{
// Kernel table of tools/GenerateXeFgCoopMat.py: name, family (2 = Flow), tile_h
struct KernelInfo
{
	const char* name;
	uint32_t family;
	uint32_t tileH;
};
constexpr KernelInfo kKernels[] = {
	{ "L_aa016078", 0, 16 }, { "L_198d6bf8", 0, 8 }, { "L_dcd8becf", 0, 16 }, { "L_efbe3788", 0, 8 },
	{ "L_50f0c205", 0, 4 }, { "L_a3c3caa1", 0, 8 }, { "L_9481d452", 0, 16 }, { "L_06e97933", 0, 16 },
	{ "L_3ed03daf", 1, 16 }, { "L_748b0baf", 1, 8 }, { "L_cb391582", 1, 16 }, { "L_fc1b8a04", 2, 8 },
	{ "L_3459485", 2, 8 }, { "L_3452733", 2, 8 }, { "L_flow16_acc17", 2, 8 }, { "L_3453044", 2, 8 },
};

const KernelInfo* FindKernel(const std::string& stem)
{
	for (const auto& k : kKernels)
		if (stem == k.name)
			return &k;
	return nullptr;
}

#define VKFN(name) PFN_##name name = nullptr
struct Vk
{
	VKFN(vkGetInstanceProcAddr);
	VKFN(vkCreateInstance);
	VKFN(vkEnumerateInstanceVersion);
	VKFN(vkEnumeratePhysicalDevices);
	VKFN(vkGetPhysicalDeviceProperties);
	VKFN(vkGetPhysicalDeviceProperties2);
	VKFN(vkGetPhysicalDeviceFeatures2);
	VKFN(vkGetPhysicalDeviceQueueFamilyProperties);
	VKFN(vkEnumerateDeviceExtensionProperties);
	VKFN(vkCreateDevice);
	VKFN(vkGetDeviceProcAddr);
	VKFN(vkDestroyDevice);
	VKFN(vkDestroyInstance);
	VKFN(vkCreateShaderModule);
	VKFN(vkDestroyShaderModule);
	VKFN(vkCreateDescriptorSetLayout);
	VKFN(vkDestroyDescriptorSetLayout);
	VKFN(vkCreatePipelineLayout);
	VKFN(vkDestroyPipelineLayout);
	VKFN(vkCreateComputePipelines);
	VKFN(vkDestroyPipeline);
	VKFN(vkGetPipelineExecutablePropertiesKHR);
	VKFN(vkGetPipelineExecutableStatisticsKHR);
};
#undef VKFN

// Descriptor bindings of a compute SPIR-V module (set 0), from its decorations and variable types
struct Reflected
{
	std::map<uint32_t, std::pair<VkDescriptorType, uint32_t>> bindings; // binding -> type, count
	bool ok = false;
	std::string error;
};

Reflected Reflect(const std::vector<uint32_t>& w)
{
	Reflected r;
	if (w.size() < 5 || w[0] != 0x07230203u)
	{
		r.error = "not SPIR-V";
		return r;
	}
	std::map<uint32_t, uint32_t> set, binding, constants;
	std::set<uint32_t> block, bufferBlock;
	struct Ptr { uint32_t sc, type; };
	std::map<uint32_t, Ptr> ptrs;
	struct Img { uint32_t dim, sampled; };
	std::map<uint32_t, Img> images;
	std::set<uint32_t> sampledImages, samplers, structs;
	std::map<uint32_t, std::pair<uint32_t, uint32_t>> arrays; // id -> elem, length id (0 = runtime)
	struct Var { uint32_t ptrType, sc; };
	std::map<uint32_t, Var> vars;
	for (size_t i = 5; i < w.size();)
	{
		const uint32_t op = w[i] & 0xFFFFu, n = w[i] >> 16;
		if (!n || i + n > w.size())
		{
			r.error = "truncated";
			return r;
		}
		const uint32_t* a = &w[i + 1];
		switch (op)
		{
		case 71: // OpDecorate
			if (n >= 4 && a[1] == 34) set[a[0]] = a[2];
			if (n >= 4 && a[1] == 33) binding[a[0]] = a[2];
			if (n >= 3 && a[1] == 2) block.insert(a[0]);
			if (n >= 3 && a[1] == 3) bufferBlock.insert(a[0]);
			break;
		case 43: // OpConstant (32-bit)
			if (n >= 4) constants[a[1]] = a[2];
			break;
		case 32: ptrs[a[0]] = { a[1], a[2] }; break;           // OpTypePointer
		case 25: images[a[0]] = { a[2], a[6] }; break;          // OpTypeImage: id, sampled type, dim, depth, arrayed, ms, sampled
		case 26: samplers.insert(a[0]); break;
		case 27: sampledImages.insert(a[0]); break;
		case 28: arrays[a[0]] = { a[1], a[2] }; break;
		case 29: arrays[a[0]] = { a[1], 0u }; break;
		case 30: structs.insert(a[0]); break;
		case 59: vars[a[1]] = { a[0], a[2] }; break;            // OpVariable: type, id, storage class
		default: break;
		}
		i += n;
	}
	for (const auto& [id, v] : vars)
	{
		if (!binding.count(id) || (set.count(id) && set[id] != 0u))
			continue;
		const auto pit = ptrs.find(v.ptrType);
		if (pit == ptrs.end())
			continue;
		uint32_t type = pit->second.type, count = 1u;
		if (const auto ait = arrays.find(type); ait != arrays.end())
		{
			count = ait->second.second ? constants[ait->second.second] : 1u;
			type = ait->second.first;
		}
		VkDescriptorType dt = VK_DESCRIPTOR_TYPE_MAX_ENUM;
		if (v.sc == 0u) // UniformConstant
		{
			if (const auto iit = images.find(type); iit != images.end())
			{
				const bool texel = iit->second.dim == 5u;
				dt = iit->second.sampled == 2u
					? (texel ? VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
					: (texel ? VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
			}
			else if (sampledImages.count(type))
				dt = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
			else if (samplers.count(type))
				dt = VK_DESCRIPTOR_TYPE_SAMPLER;
		}
		else if (v.sc == 12u) // StorageBuffer
			dt = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
		else if (v.sc == 2u) // Uniform
			dt = bufferBlock.count(type) ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
		if (dt == VK_DESCRIPTOR_TYPE_MAX_ENUM)
		{
			r.error = "unknown descriptor type at binding " + std::to_string(binding[id]);
			return r;
		}
		r.bindings[binding[id]] = { dt, std::max(count, 1u) };
	}
	r.ok = true;
	return r;
}

std::vector<uint32_t> ReadSpv(const fs::path& p)
{
	std::ifstream f(p, std::ios::binary);
	std::vector<char> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
	std::vector<uint32_t> w(bytes.size() / 4);
	if (!w.empty())
		std::memcpy(w.data(), bytes.data(), w.size() * 4);
	return w;
}

std::string Sanitize(const char* s)
{
	std::string out;
	for (; s && *s; ++s)
		out.push_back((*s == '"' || *s == '\\') ? '_' : (*s >= 32 && *s < 127 ? *s : '_'));
	return out;
}
bool HasPackedDot(const std::vector<uint32_t>& w)
{
	for (size_t i = 5; i < w.size();)
	{
		const uint32_t op = w[i] & 0xFFFFu, n = w[i] >> 16;
		if (!n)
			return false;
		if (op == 4450u || op == 4451u)
			return true;
		i += n;
	}
	return false;
}

// Builds one compute pipeline with statistics capture; returns "" on success and fills stats (name -> value text)
std::string BuildAndStat(const Vk& vk, VkDevice dev, const std::vector<uint32_t>& words, uint32_t pushSize,
	const VkSpecializationInfo* spec, uint32_t requiredSubgroup, std::vector<std::pair<std::string, std::string>>& stats,
	uint32_t& waveOut)
{
	const auto refl = Reflect(words);
	if (!refl.ok)
		return "reflect: " + refl.error;
	std::vector<VkDescriptorSetLayoutBinding> lb;
	for (const auto& [b, tc] : refl.bindings)
		lb.push_back({ b, tc.first, tc.second, VK_SHADER_STAGE_COMPUTE_BIT, nullptr });
	VkDescriptorSetLayoutCreateInfo dl{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
	dl.bindingCount = static_cast<uint32_t>(lb.size());
	dl.pBindings = lb.data();
	VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
	vk.vkCreateDescriptorSetLayout(dev, &dl, nullptr, &setLayout);
	VkPushConstantRange pcr{ VK_SHADER_STAGE_COMPUTE_BIT, 0, pushSize };
	VkPipelineLayoutCreateInfo pl{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
	pl.setLayoutCount = 1;
	pl.pSetLayouts = &setLayout;
	pl.pushConstantRangeCount = 1;
	pl.pPushConstantRanges = &pcr;
	VkPipelineLayout layout = VK_NULL_HANDLE;
	vk.vkCreatePipelineLayout(dev, &pl, nullptr, &layout);
	VkShaderModuleCreateInfo smi{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
	smi.codeSize = words.size() * 4;
	smi.pCode = words.data();
	VkShaderModule mod = VK_NULL_HANDLE;
	vk.vkCreateShaderModule(dev, &smi, nullptr, &mod);
	VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req{ VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, requiredSubgroup };
	VkComputePipelineCreateInfo cpi{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
	cpi.flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
	cpi.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, requiredSubgroup ? &req : nullptr,
		requiredSubgroup ? VkPipelineShaderStageCreateFlags(VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT) : 0u,
		VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", spec };
	cpi.layout = layout;
	VkPipeline pipe = VK_NULL_HANDLE;
	const VkResult pr = mod && layout ? vk.vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe) : VK_ERROR_UNKNOWN;
	std::string err;
	if (pr != VK_SUCCESS || !pipe)
		err = "vkCreateComputePipelines " + std::to_string(static_cast<int>(pr));
	else
	{
		VkPipelineInfoKHR pinfo{ VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, nullptr, pipe };
		uint32_t execCount = 0;
		vk.vkGetPipelineExecutablePropertiesKHR(dev, &pinfo, &execCount, nullptr);
		std::vector<VkPipelineExecutablePropertiesKHR> execs(execCount, { VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR });
		vk.vkGetPipelineExecutablePropertiesKHR(dev, &pinfo, &execCount, execs.data());
		if (execCount)
		{
			waveOut = execs[0].subgroupSize;
			VkPipelineExecutableInfoKHR einfo{ VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, nullptr, pipe, 0 };
			uint32_t statCount = 0;
			vk.vkGetPipelineExecutableStatisticsKHR(dev, &einfo, &statCount, nullptr);
			std::vector<VkPipelineExecutableStatisticKHR> st(statCount, { VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR });
			vk.vkGetPipelineExecutableStatisticsKHR(dev, &einfo, &statCount, st.data());
			for (const auto& x : st)
			{
				char buf[48]{};
				switch (x.format)
				{
				case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR: std::snprintf(buf, sizeof(buf), "%u", x.value.b32 ? 1u : 0u); break;
				case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR: std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(x.value.i64)); break;
				case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR: std::snprintf(buf, sizeof(buf), "%llu", static_cast<unsigned long long>(x.value.u64)); break;
				case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR: std::snprintf(buf, sizeof(buf), "%.2f", x.value.f64); break;
				default: std::snprintf(buf, sizeof(buf), "?"); break;
				}
				stats.emplace_back(Sanitize(x.name), buf);
			}
		}
		vk.vkDestroyPipeline(dev, pipe, nullptr);
	}
	if (mod) vk.vkDestroyShaderModule(dev, mod, nullptr);
	if (layout) vk.vkDestroyPipelineLayout(dev, layout, nullptr);
	if (setLayout) vk.vkDestroyDescriptorSetLayout(dev, setLayout, nullptr);
	return err;
}

std::string JoinStats(const std::vector<std::pair<std::string, std::string>>& stats)
{
	std::string out;
	for (const auto& [n, v] : stats)
		out += (out.empty() ? "" : ", ") + n + ":" + v;
	return out;
}

// Lower is better for every statistic the comparison uses
bool IsCostStat(const std::string& name)
{
	std::string l(name);
	std::transform(l.begin(), l.end(), l.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
	return l.find("instruction") != std::string::npos || l.find("throughput") != std::string::npos ||
		l.find("latency") != std::string::npos || l.find("code size") != std::string::npos ||
		l.find("vgpr") != std::string::npos || l.find("spill") != std::string::npos || l.find("scratch") != std::string::npos ||
		l.find("cycles") != std::string::npos;
}

int RunDotFuse(const Vk& vk, VkDevice dev, uint32_t pushSize, const fs::path& dir, bool accSatAccel)
{
	std::printf("[offline] [info] dot_fuse_offline \"acc_sat_accel\":%d\n", accSatAccel ? 1 : 0);
	std::vector<fs::path> files;
	for (const auto& e : fs::directory_iterator(dir))
		if (e.is_regular_file() && e.path().extension() == ".spv")
			files.push_back(e.path());
	std::sort(files.begin(), files.end());
	std::map<std::string, std::pair<double, double>> totals; // stat -> off, on
	uint32_t compared = 0, failed = 0;
	size_t pairs = 0;
	for (const auto& f : files)
	{
		const auto off = ReadSpv(f);
		if (!HasPackedDot(off))
			continue;
		auto on = off;
		const size_t fused = xvk::FuseDotAccumulate(on);
		if (!fused)
			continue;
		std::vector<std::pair<std::string, std::string>> sOff, sOn;
		uint32_t waveOff = 0, waveOn = 0;
		const std::string e1 = BuildAndStat(vk, dev, off, pushSize, nullptr, 0u, sOff, waveOff);
		const std::string e2 = e1.empty() ? BuildAndStat(vk, dev, on, pushSize, nullptr, 0u, sOn, waveOn) : std::string();
		if (!e1.empty() || !e2.empty())
		{
			std::printf("[offline] [warn] dot_fuse_isa \"program\":\"%s\",\"error\":\"%s\"\n",
				f.stem().c_str(), (e1.empty() ? e2 : e1).c_str());
			++failed;
			continue;
		}
		++compared;
		pairs += fused;
		std::printf("[offline] [info] dot_fuse_isa \"program\":\"%s\",\"pairs\":%zu,\"wave\":%u,\"off\":\"%s\",\"on\":\"%s\"\n",
			f.stem().c_str(), fused, waveOff, JoinStats(sOff).c_str(), JoinStats(sOn).c_str());
		for (const auto& [n, v] : sOff)
			totals[n].first += std::atof(v.c_str());
		for (const auto& [n, v] : sOn)
			totals[n].second += std::atof(v.c_str());
	}
	std::string key;
	for (const char* pref : { "Inverse Throughput", "Latency", "Instructions", "Code size", "codeSize", "numInstructions" })
		if (totals.count(pref))
		{
			key = pref;
			break;
		}
	for (const auto& [n, t] : totals)
	{
		if (!IsCostStat(n))
			continue;
		const double pct = t.first > 0.0 ? (t.second - t.first) * 100.0 / t.first : 0.0;
		std::printf("[offline] [info] dot_fuse_total \"stat\":\"%s\",\"off\":%.0f,\"on\":%.0f,\"delta_pct\":%.2f\n", n.c_str(), t.first, t.second, pct);
	}
	std::printf("[offline] [info] dot_fuse_offline \"programs\":%u,\"pairs\":%zu,\"failed\":%u,\"key_stat\":\"%s\"\n",
		compared, pairs, failed, key.c_str());
	if (!compared)
		std::printf("DECISION: no program compiled, cannot decide (see errors).\n");
	else if (key.empty())
		std::printf("DECISION: the driver reports no instruction/latency statistic, cannot decide. Send the log.\n");
	else
	{
		const auto& t = totals[key];
		const double pct = t.first > 0.0 ? (t.second - t.first) * 100.0 / t.first : 0.0;
		const bool spillWorse = [&] {
			for (const auto& [n, tt] : totals)
			{
				std::string l(n);
				std::transform(l.begin(), l.end(), l.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
				if ((l.find("spill") != std::string::npos || l.find("scratch") != std::string::npos) && tt.second > tt.first)
					return true;
			}
			return false;
		}();
		if (pct <= -1.0 && !spillWorse)
			std::printf("DECISION: dot fuse ON is cheaper on this driver (%s %.2f%%). Keep it on.\n", key.c_str(), pct);
		else if (pct >= 1.0 || spillWorse)
			std::printf("DECISION: dot fuse ON is costlier on this driver (%s %+.2f%%%s). Send the log.\n", key.c_str(), pct, spillWorse ? ", more spill" : "");
		else
			std::printf("DECISION: dot fuse makes no static difference on this driver (%s %+.2f%%). Leave the default.\n", key.c_str(), pct);
	}
	return compared ? 0 : 5;
}
// --raw: one manifest.tsv row per kernel, the .spv in <dir>/<header>/<name>.spv
int RunRaw(const Vk& vk, VkDevice dev, uint32_t pushSize, const fs::path& dir)
{
	std::ifstream mf(dir / "manifest.tsv");
	if (!mf)
	{
		std::fprintf(stderr, "error: %s has no manifest.tsv\n", dir.c_str());
		return 2;
	}
	std::string line;
	std::getline(mf, line); // header row
	uint32_t built = 0, failed = 0;
	while (std::getline(mf, line))
	{
		std::vector<std::string> col;
		size_t at = 0;
		for (;;)
		{
			const size_t tab = line.find('\t', at);
			col.push_back(line.substr(at, tab == std::string::npos ? std::string::npos : tab - at));
			if (tab == std::string::npos)
				break;
			at = tab + 1;
		}
		if (col.size() < 6 || col[0].empty())
			continue;
		const std::string& name = col[0];
		const std::string& header = col[1];
		const bool dot = col[2] == "dot";
		const uint32_t lanes = col[3] == "64" ? 64u : 32u; // strtoul would pull in glibc 2.38 (__isoc23_strtoul)
		const uint32_t required = dot ? (lanes == 64u ? 64u : 32u) : 32u;
		const auto words = ReadSpv(dir / header / (name + ".spv"));
		std::vector<std::pair<std::string, std::string>> stats;
		uint32_t wave = 0;
		const std::string err = words.empty() ? std::string("missing .spv")
			: BuildAndStat(vk, dev, words, pushSize, nullptr, required, stats, wave);
		if (!err.empty())
		{
			std::printf("[offline] [warn] upstream_isa \"name\":\"%s\",\"header\":\"%s\",\"error\":\"%s\"\n",
				Sanitize(name.c_str()).c_str(), Sanitize(header.c_str()).c_str(), Sanitize(err.c_str()).c_str());
			++failed;
			continue;
		}
		std::printf("[offline] [info] upstream_isa \"name\":\"%s\",\"header\":\"%s\",\"kind\":\"%s\",\"source\":\"%s\","
			"\"defines\":\"%s\",\"wave\":%u,\"stats\":\"%s\"\n",
			Sanitize(name.c_str()).c_str(), Sanitize(header.c_str()).c_str(), dot ? "dot" : "coop",
			Sanitize(col[4].c_str()).c_str(), Sanitize(col[5].c_str()).c_str(), wave, JoinStats(stats).c_str());
		++built;
	}
	std::printf("[offline] [info] upstream_isa_offline \"pipelines\":%u,\"failed\":%u\n", built, failed);
	return failed && !built ? 5 : 0;
}
} // namespace

int main(int argc, char** argv)
{
	if (argc < 2)
	{
		std::fprintf(stderr, "usage: %s <coopmat folder> [--all-sets]\n", argv[0]);
		return 2;
	}
	const bool dotFuseMode = std::strcmp(argv[1], "--dot-fuse") == 0;
	const bool rawMode = std::strcmp(argv[1], "--raw") == 0;
	if (rawMode && argc < 3)
	{
		std::fprintf(stderr, "usage: %s --raw <folder with manifest.tsv>\n", argv[0]);
		return 2;
	}
	if (dotFuseMode && argc < 3)
	{
		std::fprintf(stderr, "usage: %s --dot-fuse <xefg_mfg_programs/vulkan folder>\n", argv[0]);
		return 2;
	}
	const fs::path root = (dotFuseMode || rawMode) ? fs::path(argv[2]) : fs::path(argv[1]);
	const bool allSets = !dotFuseMode && !rawMode && argc > 2 && std::strcmp(argv[2], "--all-sets") == 0;
	if (!fs::is_directory(root))
	{
		std::fprintf(stderr, "error: %s is not a folder\n", root.c_str());
		return 2;
	}

	void* lib = dlopen("libvulkan.so.1", RTLD_NOW);
	if (!lib)
		lib = dlopen("libvulkan.so", RTLD_NOW);
	if (!lib)
	{
		std::fprintf(stderr, "error: libvulkan.so.1 not found\n");
		return 3;
	}
	Vk vk{};
	vk.vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(lib, "vkGetInstanceProcAddr"));
#define IFN(name) vk.name = reinterpret_cast<PFN_##name>(vk.vkGetInstanceProcAddr(inst, #name))
	VkInstance inst = VK_NULL_HANDLE;
	IFN(vkCreateInstance);
	VkApplicationInfo app{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
	app.pApplicationName = "xefg_coopmat_isa_offline";
	app.apiVersion = VK_API_VERSION_1_3;
	VkInstanceCreateInfo ici{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
	ici.pApplicationInfo = &app;
	if (!vk.vkCreateInstance || vk.vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS)
	{
		std::fprintf(stderr, "error: vkCreateInstance (Vulkan 1.3) failed\n");
		return 3;
	}
	IFN(vkEnumeratePhysicalDevices); IFN(vkGetPhysicalDeviceProperties); IFN(vkGetPhysicalDeviceProperties2);
	IFN(vkGetPhysicalDeviceFeatures2); IFN(vkGetPhysicalDeviceQueueFamilyProperties);
	IFN(vkEnumerateDeviceExtensionProperties); IFN(vkCreateDevice); IFN(vkGetDeviceProcAddr); IFN(vkDestroyInstance);
#undef IFN

	uint32_t count = 0;
	vk.vkEnumeratePhysicalDevices(inst, &count, nullptr);
	std::vector<VkPhysicalDevice> gpus(count);
	vk.vkEnumeratePhysicalDevices(inst, &count, gpus.data());
	// Prefer a discrete AMD GPU with cooperative matrix: a Ryzen iGPU can come first in the list (RDNA 2 has no
	// VK_KHR_cooperative_matrix, an RDNA 3 APU is not the card under test)
	auto hasCoop = [&](VkPhysicalDevice g) {
		uint32_t n = 0;
		vk.vkEnumerateDeviceExtensionProperties(g, nullptr, &n, nullptr);
		std::vector<VkExtensionProperties> e(n);
		vk.vkEnumerateDeviceExtensionProperties(g, nullptr, &n, e.data());
		return std::any_of(e.begin(), e.end(), [](const auto& x) {
			return std::strcmp(x.extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0;
		});
	};
	VkPhysicalDevice gpu = VK_NULL_HANDLE;
	VkPhysicalDeviceProperties props{};
	for (int pass = 0; pass < 3 && !gpu; ++pass)
	{
		for (auto g : gpus)
		{
			VkPhysicalDeviceProperties p{};
			vk.vkGetPhysicalDeviceProperties(g, &p);
			if (p.vendorID != 0x1002u)
				continue;
			const bool discrete = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
			// pass 0: discrete + coopmat, pass 1: any AMD + coopmat, pass 2: any AMD (fails later with a clear error)
			if ((pass == 0 && discrete && hasCoop(g)) || (pass == 1 && hasCoop(g)) || pass == 2)
			{
				gpu = g;
				props = p;
				break;
			}
		}
	}
	if (gpu)
		std::fprintf(stderr, "using %s (%s)\n", props.deviceName,
			props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? "discrete" : "integrated/other");
	if (!gpu)
	{
		std::fprintf(stderr, "error: no AMD Vulkan device\n");
		return 4;
	}
	VkPhysicalDeviceShaderIntegerDotProductProperties dotProps{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES };
	VkPhysicalDeviceDriverProperties driver{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES, &dotProps };
	VkPhysicalDeviceProperties2 props2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &driver };
	vk.vkGetPhysicalDeviceProperties2(gpu, &props2);

	uint32_t extCount = 0;
	vk.vkEnumerateDeviceExtensionProperties(gpu, nullptr, &extCount, nullptr);
	std::vector<VkExtensionProperties> exts(extCount);
	vk.vkEnumerateDeviceExtensionProperties(gpu, nullptr, &extCount, exts.data());
	auto hasExt = [&](const char* name) {
		return std::any_of(exts.begin(), exts.end(), [&](const auto& e) { return std::strcmp(e.extensionName, name) == 0; });
	};
	std::vector<const char*> enable;
	for (const char* e : { VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME })
	{
		if (!hasExt(e))
		{
			std::fprintf(stderr, "error: device lacks %s\n", e);
			return 4;
		}
		enable.push_back(e);
	}

	// VK_EXT_cooperative_matrix_maintenance1 (element coordinates, used by upstream's port kernels): enabled when listed.
	// The headers here may not have its feature struct yet, so it is declared by hand like upstream's D3D12OnVk.cpp
	struct CoopMaint1Features
	{
		VkStructureType sType = static_cast<VkStructureType>(1000659000);
		void* pNext = nullptr;
		VkBool32 f[5]{};
	} maint1{};
	const bool hasMaint1 = hasExt("VK_EXT_cooperative_matrix_maintenance1");
	if (hasMaint1)
		enable.push_back("VK_EXT_cooperative_matrix_maintenance1");

	// Every feature the device has, as the runtime enables what its shaders need
	VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR execFeat{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR, hasMaint1 ? &maint1 : nullptr };
	VkPhysicalDeviceCooperativeMatrixFeaturesKHR coopFeat{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, &execFeat };
	VkPhysicalDeviceVulkan13Features f13{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &coopFeat };
	VkPhysicalDeviceVulkan12Features f12{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13 };
	VkPhysicalDeviceVulkan11Features f11{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12 };
	VkPhysicalDeviceFeatures2 feats{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11 };
	vk.vkGetPhysicalDeviceFeatures2(gpu, &feats);
	if (!coopFeat.cooperativeMatrix || !execFeat.pipelineExecutableInfo || !f13.subgroupSizeControl)
	{
		std::fprintf(stderr, "error: cooperativeMatrix/pipelineExecutableInfo/subgroupSizeControl missing\n");
		return 4;
	}

	uint32_t qCount = 0;
	vk.vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qCount, nullptr);
	std::vector<VkQueueFamilyProperties> qfs(qCount);
	vk.vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qCount, qfs.data());
	uint32_t family = 0;
	for (uint32_t i = 0; i < qCount; ++i)
		if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT)
		{
			family = i;
			break;
		}
	const float prio = 1.0f;
	VkDeviceQueueCreateInfo qci{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
	qci.queueFamilyIndex = family;
	qci.queueCount = 1;
	qci.pQueuePriorities = &prio;
	VkDeviceCreateInfo dci{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &feats };
	dci.queueCreateInfoCount = 1;
	dci.pQueueCreateInfos = &qci;
	dci.enabledExtensionCount = static_cast<uint32_t>(enable.size());
	dci.ppEnabledExtensionNames = enable.data();
	VkDevice dev = VK_NULL_HANDLE;
	if (vk.vkCreateDevice(gpu, &dci, nullptr, &dev) != VK_SUCCESS)
	{
		std::fprintf(stderr, "error: vkCreateDevice failed\n");
		return 4;
	}
#define DFN(name) vk.name = reinterpret_cast<PFN_##name>(vk.vkGetDeviceProcAddr(dev, #name))
	DFN(vkDestroyDevice); DFN(vkCreateShaderModule); DFN(vkDestroyShaderModule); DFN(vkCreateDescriptorSetLayout);
	DFN(vkDestroyDescriptorSetLayout); DFN(vkCreatePipelineLayout); DFN(vkDestroyPipelineLayout);
	DFN(vkCreateComputePipelines); DFN(vkDestroyPipeline); DFN(vkGetPipelineExecutablePropertiesKHR);
	DFN(vkGetPipelineExecutableStatisticsKHR);
#undef DFN

	const std::string driverName = Sanitize(driver.driverName), driverInfo = Sanitize(driver.driverInfo);
	std::printf("[offline] [info] coopmat_route_vk \"state\":\"active\",\"vendor\":%u,\"arch\":\"offline\",\"tile\":\"16x16x16\","
		"\"subgroup\":32,\"isa_stats\":true,\"gpu\":\"%s\",\"device_id\":\"0x%04x\"\n",
		props.vendorID, Sanitize(props.deviceName).c_str(), props.deviceID);
	std::printf("[offline] [info] coopmat_device \"driver_name\":\"%s\",\"driver_info\":\"%s\",\"coop_maintenance1\":%s\n",
		driverName.c_str(), driverInfo.c_str(), hasMaint1 ? "true" : "false");

	const uint32_t pushLimit = std::min<uint32_t>(props.limits.maxPushConstantsSize, 256u);
	if (rawMode)
	{
		const int rc = RunRaw(vk, dev, pushLimit, root);
		vk.vkDestroyDevice(dev, nullptr);
		vk.vkDestroyInstance(inst, nullptr);
		return rc;
	}
	if (dotFuseMode)
	{
		const int rc = RunDotFuse(vk, dev, pushLimit,
			root, dotProps.integerDotProductAccumulatingSaturating4x8BitPackedSignedAccelerated == VK_TRUE);
		vk.vkDestroyDevice(dev, nullptr);
		vk.vkDestroyInstance(inst, nullptr);
		return rc;
	}

	// The runtime's folder per matrix-C layout: gfx11 -> radv_reg, gfx12 -> gfx12_reg, plus the base set
	std::vector<fs::path> sets = { root, root / "radv_reg" };
	if (allSets)
		sets.push_back(root / "gfx12_reg");
	std::vector<fs::path> dirs;
	for (const auto& s : sets)
	{
		if (!fs::is_directory(s))
			continue;
		dirs.push_back(s);
		for (const char* sub : { "flow_sw", "flow_swgt", "flow_ss", "flow_th4", "flow_th16", "upskip_cache" })
			if (fs::is_directory(s / sub))
				dirs.push_back(s / sub);
	}
	for (const char* s5 : { "stride5", "stride5_radv_reg" })
		if (fs::is_directory(root / s5))
			dirs.push_back(root / s5);

	const uint32_t pushSize = std::min<uint32_t>(props.limits.maxPushConstantsSize, 256u);
	uint32_t built = 0, failed = 0;
	for (const auto& dir : dirs)
	{
		std::vector<fs::path> files;
		for (const auto& e : fs::directory_iterator(dir))
			if (e.is_regular_file() && e.path().extension() == ".spv" && FindKernel(e.path().stem().string()))
				files.push_back(e.path());
		std::sort(files.begin(), files.end());
		const std::string setName = fs::relative(dir, root).string() == "." ? "base" : fs::relative(dir, root).generic_string();
		const bool stride5 = setName.find("stride5") != std::string::npos;
		const bool thVariant = setName.find("flow_th") != std::string::npos;
		for (const auto& file : files)
		{
			const KernelInfo* k = FindKernel(file.stem().string());
			const auto words = ReadSpv(file);
			const auto refl = Reflect(words);
			if (!refl.ok)
			{
				std::printf("[offline] [warn] coopmat_isa_offline \"set\":\"%s\",\"kernel\":\"%s\",\"error\":\"reflect: %s\"\n",
					setName.c_str(), k->name, refl.error.c_str());
				++failed;
				continue;
			}
			std::vector<VkDescriptorSetLayoutBinding> lb;
			for (const auto& [b, tc] : refl.bindings)
				lb.push_back({ b, tc.first, tc.second, VK_SHADER_STAGE_COMPUTE_BIT, nullptr });
			VkDescriptorSetLayoutCreateInfo dl{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
			dl.bindingCount = static_cast<uint32_t>(lb.size());
			dl.pBindings = lb.data();
			VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
			vk.vkCreateDescriptorSetLayout(dev, &dl, nullptr, &setLayout);
			VkPushConstantRange pcr{ VK_SHADER_STAGE_COMPUTE_BIT, 0, pushSize };
			VkPipelineLayoutCreateInfo pl{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
			pl.setLayoutCount = 1;
			pl.pSetLayouts = &setLayout;
			pl.pushConstantRangeCount = 1;
			pl.pPushConstantRanges = &pcr;
			VkPipelineLayout layout = VK_NULL_HANDLE;
			vk.vkCreatePipelineLayout(dev, &pl, nullptr, &layout);

			VkShaderModuleCreateInfo smi{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
			smi.codeSize = words.size() * 4;
			smi.pCode = words.data();
			VkShaderModule mod = VK_NULL_HANDLE;
			vk.vkCreateShaderModule(dev, &smi, nullptr, &mod);

			// VulkanPolicy::SelectCoopMatWorkgroupSize for RDNA 3/4, Wave32: 256 for non-Flow tile_h 16, else 128
			const uint32_t tileH = thVariant ? (setName.find("th16") != std::string::npos ? 16u : 4u) : k->tileH;
			const uint32_t localX = (k->family != 2u && tileH >= 16u) ? 256u : 128u;
			const uint32_t spec[6] = { 16u, 16u, 16u, 32u, localX, 8u };
			VkSpecializationMapEntry me[6];
			for (uint32_t i = 0; i < 6; ++i)
				me[i] = { i, i * 4u, 4u };
			VkSpecializationInfo si{ 6, me, sizeof(spec), spec };
			VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req{ VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, 32u };
			VkComputePipelineCreateInfo cpi{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
			cpi.flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
			cpi.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &req,
				VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", &si };
			cpi.layout = layout;
			VkPipeline pipe = VK_NULL_HANDLE;
			const VkResult pr = mod && layout
				? vk.vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe) : VK_ERROR_UNKNOWN;
			if (pr != VK_SUCCESS || !pipe)
			{
				std::printf("[offline] [warn] coopmat_isa_offline \"set\":\"%s\",\"kernel\":\"%s\",\"error\":\"vkCreateComputePipelines %d\"\n",
					setName.c_str(), k->name, static_cast<int>(pr));
				++failed;
			}
			else
			{
				VkPipelineInfoKHR pinfo{ VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, nullptr, pipe };
				uint32_t execCount = 0;
				vk.vkGetPipelineExecutablePropertiesKHR(dev, &pinfo, &execCount, nullptr);
				std::vector<VkPipelineExecutablePropertiesKHR> execs(execCount, { VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR });
				vk.vkGetPipelineExecutablePropertiesKHR(dev, &pinfo, &execCount, execs.data());
				for (uint32_t e = 0; e < execCount; ++e)
				{
					VkPipelineExecutableInfoKHR einfo{ VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, nullptr, pipe, e };
					uint32_t statCount = 0;
					vk.vkGetPipelineExecutableStatisticsKHR(dev, &einfo, &statCount, nullptr);
					std::vector<VkPipelineExecutableStatisticKHR> stats(statCount, { VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR });
					vk.vkGetPipelineExecutableStatisticsKHR(dev, &einfo, &statCount, stats.data());
					std::string fields;
					for (const auto& st : stats)
					{
						if (!fields.empty())
							fields += ", ";
						fields += Sanitize(st.name) + ":";
						char buf[48]{};
						switch (st.format)
						{
						case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR: std::snprintf(buf, sizeof(buf), "%u", st.value.b32 ? 1u : 0u); break;
						case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR: std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(st.value.i64)); break;
						case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR: std::snprintf(buf, sizeof(buf), "%llu", static_cast<unsigned long long>(st.value.u64)); break;
						case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR: std::snprintf(buf, sizeof(buf), "%.2f", st.value.f64); break;
						default: std::snprintf(buf, sizeof(buf), "?"); break;
						}
						fields += buf;
					}
					std::printf("[offline] [info] coopmat_isa \"program\":\"%s\",\"kernel\":\"%s\",\"stride\":%u,\"local_x\":%u,\"tile_h\":%u,"
						"\"wg_swizzle\":8,\"wave\":%u,\"flow_lds\":\"%s\",\"stats\":\"%s\"\n",
						setName.c_str(), k->name, stride5 ? 5u : 4u, localX, tileH, execs[e].subgroupSize, setName.c_str(), fields.c_str());
				}
				++built;
				vk.vkDestroyPipeline(dev, pipe, nullptr);
			}
			if (mod) vk.vkDestroyShaderModule(dev, mod, nullptr);
			if (layout) vk.vkDestroyPipelineLayout(dev, layout, nullptr);
			if (setLayout) vk.vkDestroyDescriptorSetLayout(dev, setLayout, nullptr);
		}
	}
	std::printf("[offline] [info] coopmat_isa_offline \"pipelines\":%u,\"failed\":%u,\"sets\":%zu\n", built, failed, dirs.size());
	vk.vkDestroyDevice(dev, nullptr);
	vk.vkDestroyInstance(inst, nullptr);
	return failed && !built ? 5 : 0;
}
