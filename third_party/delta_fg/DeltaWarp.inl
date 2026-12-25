// Included inside D3D12OnVk.cpp after DeltaOptical.inl. XeFG's warp (42068B) rewritten for RDNA 2 (kernels/DeltaWarp.comp),
// in place of XeFG's with the same descriptors and root constants. With "Optical warp in composition" it also goes by a motion map: a
// first dispatch does the search for the nearest motion vector once per cell of the game's motion vectors, and the warp and the
// composition read the answer. None of the warp's four images is stored then.
#include "DeltaMotionMapSpv.h"
#include "DeltaWarpSpv.h"

// The kernel's own binding numbers and XeFG's registers behind them
struct WarpRegister
{
	uint32_t binding;
	D3D12_DESCRIPTOR_RANGE_TYPE range;
	uint32_t reg;
	VkDescriptorType type;
};

constexpr WarpRegister WarpRegisters[] = {
	{ 0, D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },  // the optical flow
	{ 8, D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },  // the projected motion vectors
	{ 2, D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE },   // the two real frames
	{ 3, D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE },
	{ 4, D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE },   // the game's motion vectors and depth
	{ 5, D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 5, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE },
	{ 6, D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 6, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE },   // the threshold texture
	{ 20, D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE },  // the U-Net's input
	{ 21, D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE },  // the warps, by optical flow and by motion vectors
	{ 22, D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE },
	{ 23, D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE },
	{ 24, D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE },
	{ 41, D3D12_DESCRIPTOR_RANGE_TYPE_CBV, 2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER }, // the first layer's weights, scales and biases
	{ 42, D3D12_DESCRIPTOR_RANGE_TYPE_CBV, 3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER },
	{ 43, D3D12_DESCRIPTOR_RANGE_TYPE_CBV, 4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER },
};
constexpr uint32_t WarpSampler = 30;
constexpr uint32_t WarpMaps = 27, WarpMapOutputs = 31; // the motion map's two images, as read and as written

// XeFG's images of the warps, which the pair with the motion map doesn't store
constexpr bool StoredWarp(const WarpRegister& r) { return r.range == D3D12_DESCRIPTOR_RANGE_TYPE_UAV && r.reg; }

// A kernel with its binding numbers replaced by the ones in the map. False if it uses one that isn't there
bool Rebind(std::span<const uint32_t> code, const std::map<uint32_t, uint32_t>& numbers, std::vector<uint32_t>& out)
{
	constexpr uint32_t Decorate = 71, BindingDecoration = 33;
	out.assign(code.begin(), code.end());
	for (size_t i = 5; i < out.size();)
	{
		const uint32_t n = out[i] >> 16;
		if (!n || n > out.size() - i)
			return false;
		if ((out[i] & 65535) == Decorate && n == 4 && out[i + 2] == BindingDecoration)
		{
			const auto number = numbers.find(out[i + 3]);
			if (number == numbers.end())
				return false;
			out[i + 3] = number->second;
		}
		i += n;
	}
	return true;
}

// The motion map's dispatch and the warp that goes by it, with a layout and descriptor sets of their own: XeFG's have no map
bool CreateMapWarp(PipelineState& pso)
{
	auto& vk = pso.device->vk;
	const auto handle = pso.device->handle;
	std::vector<VkDescriptorSetLayoutBinding> entries;
	for (const auto& r : WarpRegisters)
		if (!StoredWarp(r))
			entries.push_back({ r.binding, r.type, 1, VK_SHADER_STAGE_COMPUTE_BIT });
	for (uint32_t i = 0; i < 2; ++i)
	{
		entries.push_back({ WarpMaps + i, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT });
		entries.push_back({ WarpMapOutputs + i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT });
	}
	entries.push_back({ WarpSampler, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT });

	VkDescriptorSetLayoutCreateInfo setInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
	setInfo.bindingCount = uint32_t(entries.size());
	setInfo.pBindings = entries.data();
	if (vk.vkCreateDescriptorSetLayout(handle, &setInfo, nullptr, &pso.mapSet) != VK_SUCCESS)
		return false;
	const VkPushConstantRange words{ VK_SHADER_STAGE_COMPUTE_BIT, 0, 51 * 4 };
	VkPipelineLayoutCreateInfo info{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
	info.setLayoutCount = info.pushConstantRangeCount = 1;
	info.pSetLayouts = &pso.mapSet;
	info.pPushConstantRanges = &words;
	return vk.vkCreatePipelineLayout(handle, &info, nullptr, &pso.mapLayout) == VK_SUCCESS &&
		CreateVariant(pso, pso.mapLayout, Rdna2MotionMap, pso.motionMap) &&
		CreateVariant(pso, pso.mapLayout, Rdna2WarpMap, pso.mapWarp);
}

// Every variant at the PSO's creation, so that the option never compiles anything while the game runs. The layout and
// the descriptor sets are the ones of XeFG's shader
bool CreateFastWarp(PipelineState& pso, const RootSignature& rs)
{
	std::map<uint32_t, uint32_t> numbers;
	for (const auto& r : WarpRegisters)
	{
		const auto* b = RegisterBinding(pso, rs, r.range, r.reg);
		if (!b || b->type != r.type)
		{
			Log::Warn("Rewritten warp: register {} of type {} isn't bound as expected", r.reg, (int)r.range);
			return false;
		}
		numbers[r.binding] = b->binding;
	}
	for (const auto& b : pso.bindings)
		if (b.sampler)
		{
			numbers[WarpSampler] = b.binding;
			for (const auto& sampler : rs.samplers)
				if (sampler.sampler == b.sampler)
					pso.edge = sampler.edge;
		}

	std::vector<uint32_t> all, motion;
	if (rs.rootWords != 51 || !numbers.contains(WarpSampler) || !Rebind(Rdna2Warp, numbers, all) ||
		!Rebind(Rdna2WarpMotion, numbers, motion) || !CreateVariant(pso, pso.layout, all, pso.fast) ||
		!CreateVariant(pso, pso.layout, motion, pso.fastOptical))
		return false;
	if (pso.device->opticalSupported && !CreateMapWarp(pso))
		Log::Warn("Rewritten warp: no motion map, the warps by motion vectors are stored");
	return true;
}

// The game's motion vectors and a cell of border on each side, for pixels that jitter takes there. The images only grow: a game
// with a dynamic resolution changes their size often
bool CreateMaps(PipelineState& pso, uint32_t width, uint32_t height)
{
	auto device = pso.device;
	if (pso.maps[0])
	{
		width = std::max(width, uint32_t(pso.maps[0]->desc.Width));
		height = std::max(height, pso.maps[0]->desc.Height);
	}
	constexpr DXGI_FORMAT formats[] = { DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32G32_UINT };
	for (uint32_t i = 0; i < 2; ++i)
	{
		D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, width, height, 1, 1, formats[i], { 1, 0 },
			D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };
		VkMemoryRequirements reqs;
		auto image = CreateResource(device, desc, reqs);
		if (image)
		{
			image->memory = device->Allocate(reqs.size, D3D12_HEAP_TYPE_DEFAULT, reqs.memoryTypeBits, &image->mapped);
			if (!image->memory || !BindMemory(image, image->memory, 0))
			{
				Object::Release(image);
				image = nullptr;
			}
		}
		// The GPU may still be using the one before
		if (auto* old = std::exchange(pso.maps[i], image))
		{
			std::scoped_lock lock(device->mutex);
			device->held[device->poolSlot].push_back(old);
		}
	}
	return pso.maps[0] && pso.maps[1];
}

// Whether this warp can go by the motion map, and if so the descriptors of its two dispatches, from the ones XeFG gave the warp, and
// what the composition will read
bool CommandList::PrepareMap(std::span<const VkWriteDescriptorSet> writes)
{
	auto& pso = *pipeline;
	const auto* w = rootWords.data();
	const auto value = [&](uint32_t i) { return std::bit_cast<float>(w[i]); };
	const uint32_t width = w[12] + 2, height = w[13] + 2;
	// The kernels leave the clamps to the two frames' edges to the sampler: they have to be whole textures (color, OpticalDispatch, has
	// checked those are of the output's size)
	const auto whole = [&](uint32_t rect, uint32_t inverse)
	{
		return !w[rect] && !w[rect + 1] && w[rect + 2] == OpticalWidth && w[rect + 3] == OpticalHeight &&
			std::abs(value(inverse) * OpticalWidth - 1.0f) < 0.0001f && std::abs(value(inverse + 1) * OpticalHeight - 1.0f) < 0.0001f;
	};
	// The map's border takes jitters of less than a cell. The last pixel has to be inside the motion vectors
	if (!pso.mapWarp || pso.mapFailed || !w[12] || !w[13] || w[12] > OpticalWidth || w[13] > OpticalHeight || !w[16] || !w[17] ||
		w[8] != OpticalWidth || w[9] != OpticalHeight || !(std::abs(value(22)) < 1.0f) || !(std::abs(value(23)) < 1.0f) ||
		!(value(10) > 0.0f && value(10) * OpticalWidth < 1.0001f) || !(value(11) > 0.0f && value(11) * OpticalHeight < 1.0001f) ||
		!(value(50) > 0.0f && value(50) < 1.0f) || !whole(0, 42) || !whole(4, 44) || !pso.edge)
	{
		static std::atomic_bool logged = false;
		if (pso.mapWarp && !logged.exchange(true))
			Log::Info("Rewritten warp: no motion map for motion vectors of {}x{} ({}x{} projected), {}x{} pixels of {} {}, jitter {} {}, "
				"time {}, images {}, frames at {} {} of {}x{} and {} {} of {}x{}", w[12], w[13], w[16], w[17], w[8], w[9], value(10), value(11),
				value(22), value(23), value(50), pso.mapFailed ? "failed" : "ready", w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
		return false;
	}

	if (!pso.maps[0] || pso.maps[0]->desc.Width < width || pso.maps[0]->desc.Height < height)
	{
		// New images leave VK_IMAGE_LAYOUT_UNDEFINED with the next command: from the next frame on
		pso.mapFailed = !CreateMaps(pso, width, height);
		return false;
	}

	const VkDescriptorSet set = device->AllocateSet(pso.mapSet);
	if (!set)
		return false;

	std::vector<VkWriteDescriptorSet> updates;
	for (const auto& r : WarpRegisters)
	{
		if (StoredWarp(r))
			continue;
		const auto* b = RegisterBinding(pso, *rootSignature, r.range, r.reg);
		const auto write = std::ranges::find_if(writes, [&](const auto& x) { return b && x.dstBinding == b->binding; });
		if (write == writes.end())
			return false;
		auto& update = updates.emplace_back(*write);
		update.dstSet = set;
		update.dstBinding = r.binding;
		if (r.type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || r.type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
		{
			if (!write->pImageInfo->imageView)
				return false;
			if (r.range == D3D12_DESCRIPTOR_RANGE_TYPE_SRV && r.reg == 4)
				optical.motion = *write->pImageInfo;
			if (r.range == D3D12_DESCRIPTOR_RANGE_TYPE_SRV && r.reg == 6)
				optical.noise = *write->pImageInfo;
		}
	}
	for (uint32_t i = 0; i < 2; ++i)
	{
		optical.maps[i] = { VK_NULL_HANDLE, pso.maps[i]->ImageView({ VK_IMAGE_VIEW_TYPE_2D, pso.maps[i]->format->vk, 0, 1, 0, 1 }),
			VK_IMAGE_LAYOUT_GENERAL };
		if (!optical.maps[i].imageView)
			return false;
		updates.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, WarpMaps + i, 0, 1,
			VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &optical.maps[i] });
		updates.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, WarpMapOutputs + i, 0, 1,
			VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &optical.maps[i] });
	}
	optical.sampler.sampler = pso.edge;
	updates.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, WarpSampler, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLER,
		&optical.sampler });
	device->vk.vkUpdateDescriptorSets(device->handle, uint32_t(updates.size()), updates.data(), 0, nullptr);

	optical.motionMap = pso.motionMap;
	optical.mapWarp = pso.mapWarp;
	optical.mapLayout = pso.mapLayout;
	optical.mapSet = set;
	optical.mapX = (width + 15) / 16; // groups of 8 x 8 threads, each 2 x 2 cells
	optical.mapY = (height + 15) / 16;
	return true;
}
