#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The game of scene_games.h in Vulkan, on the test's own driver (vulkan_driver.h) behind Windows' real Vulkan loader. In two ways: with render passes and
// the functions that vulkan-1.dll exports, as an older engine has it, and with dynamic rendering and the functions of vkGetDeviceProcAddr, as DXVK has it.
// Neither keeps its depth behind the pass, and neither says that it could be copied. Included by standalone_test.cpp. 64-bit.

#include "vulkan_driver.h"

#define SCENE_VK_FUNCTIONS(X) \
	X(GetDeviceQueue) X(DeviceWaitIdle) X(DestroyDevice) X(CreateImage) X(DestroyImage) X(GetImageMemoryRequirements) X(AllocateMemory) X(FreeMemory) X(BindImageMemory) \
	X(CreateImageView) X(DestroyImageView) X(CreateFence) X(DestroyFence) X(ResetFences) X(WaitForFences) X(CreateSemaphore) X(DestroySemaphore) X(CreateRenderPass) X(DestroyRenderPass) \
	X(CreateFramebuffer) X(DestroyFramebuffer) X(CreatePipelineLayout) X(DestroyPipelineLayout) X(CreateGraphicsPipelines) X(DestroyPipeline) X(CreateCommandPool) X(DestroyCommandPool) \
	X(AllocateCommandBuffers) X(BeginCommandBuffer) X(EndCommandBuffer) X(CmdBindPipeline) X(CmdPushConstants) X(CmdSetViewport) X(CmdSetScissor) X(CmdDraw) X(CmdBeginRenderPass) \
	X(CmdEndRenderPass) X(QueueSubmit) X(CreateSwapchainKHR) X(DestroySwapchainKHR) X(GetSwapchainImagesKHR) X(AcquireNextImageKHR) X(QueuePresentKHR)
#define SCENE_VK_NEWER(X) X(CmdBeginRendering) X(CmdEndRendering) X(CmdPipelineBarrier2) X(QueueSubmit2)

class SceneGameVk final : public Game, public DebugMessages
{
public:
	// waits: it numbers its pictures, and waits for the last one before it begins the next
	explicit SceneGameVk(bool dynamic, bool waits = false) : newer(dynamic), numbered(waits)
	{
		if (!loader)
			missing = "there is no Vulkan loader here";
		else if (!LoadsDrivers())
			missing = "this Vulkan loader takes no driver from a program";
	}
	const char* missing = nullptr;
	bool apart = false; // the panel is blended over the scene from now on, as an interface is. Before, nothing tells its draw from one of the scene

	~SceneGameVk() override
	{
		if (!device)
			return;
		vk.DeviceWaitIdle(device);
		Drop();
		for (const auto& f : frames)
		{
			vk.DestroyFence(device, f.done, nullptr);
			vk.DestroySemaphore(device, f.ready, nullptr);
			vk.DestroySemaphore(device, f.drawn, nullptr);
		}
		for (const VkPipeline p : pipelines)
			vk.DestroyPipeline(device, p, nullptr);
		vk.DestroyPipelineLayout(device, layout, nullptr);
		for (const VkRenderPass p : passes)
			if (p)
				vk.DestroyRenderPass(device, p, nullptr);
		vk.DestroyCommandPool(device, pool, nullptr);
		vk.DestroySwapchainKHR(device, chain, nullptr);
		vk.DestroyDevice(device, nullptr);
		Loaded<PFN_vkDestroySurfaceKHR>("vkDestroySurfaceKHR")(instance, surface, nullptr);
		Loaded<PFN_vkDestroyInstance>("vkDestroyInstance")(instance, nullptr);
	}
	bool Start(HWND window, UINT w, UINT h) override
	{
		stand_in::It().device.As(&messages);
		const VkDirectDriverLoadingInfoLUNARG driver{ VK_STRUCTURE_TYPE_DIRECT_DRIVER_LOADING_INFO_LUNARG, nullptr, 0u, &stand_in::GetInstanceProcAddr };
		const VkDirectDriverLoadingListLUNARG drivers{ VK_STRUCTURE_TYPE_DIRECT_DRIVER_LOADING_LIST_LUNARG, nullptr, VK_DIRECT_DRIVER_LOADING_MODE_EXCLUSIVE_LUNARG, 1u, &driver };
		VkApplicationInfo app{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
		app.pApplicationName = "standalone_test";
		app.apiVersion = VK_API_VERSION_1_3;
		const char* const extensions[] = { VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_WIN32_SURFACE_EXTENSION_NAME, VK_LUNARG_DIRECT_DRIVER_LOADING_EXTENSION_NAME };
		VkInstanceCreateInfo i{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, &drivers };
		i.pApplicationInfo = &app;
		i.enabledExtensionCount = static_cast<uint32_t>(std::size(extensions));
		i.ppEnabledExtensionNames = extensions;
		if (!Ok(Loaded<PFN_vkCreateInstance>("vkCreateInstance")(&i, nullptr, &instance), "vkCreateInstance"))
			return false;
		uint32_t one = 1u;
		VkPhysicalDevice physical = VK_NULL_HANDLE;
		if (Loaded<PFN_vkEnumeratePhysicalDevices>("vkEnumeratePhysicalDevices")(instance, &one, &physical) < VK_SUCCESS || !physical)
			return Ok(VK_ERROR_INITIALIZATION_FAILED, "vkEnumeratePhysicalDevices");
		VkWin32SurfaceCreateInfoKHR s{ VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR };
		s.hinstance = GetModuleHandleW(nullptr);
		s.hwnd = window;
		if (!Ok(Loaded<PFN_vkCreateWin32SurfaceKHR>("vkCreateWin32SurfaceKHR")(instance, &s, nullptr, &surface), "vkCreateWin32SurfaceKHR"))
			return false;
		// The features in one of the two ways that there are. This game needs none of those that the scene's copies do
		const float priority = 1.0f;
		VkDeviceQueueCreateInfo line{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
		line.queueCount = 1u;
		line.pQueuePriorities = &priority;
		const char* const shows[] = { VK_KHR_SWAPCHAIN_EXTENSION_NAME, VK_KHR_PRESENT_ID_EXTENSION_NAME, VK_KHR_PRESENT_WAIT_EXTENSION_NAME };
		VkPhysicalDevicePresentIdFeaturesKHR ids{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR };
		VkPhysicalDevicePresentWaitFeaturesKHR waiting{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR, &ids };
		ids.presentId = waiting.presentWait = VK_TRUE;
		VkPhysicalDeviceVulkan13Features thirteen{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
		thirteen.dynamicRendering = thirteen.synchronization2 = VK_TRUE;
		const VkPhysicalDeviceFeatures2 features{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &thirteen };
		VkDeviceCreateInfo d{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, newer ? &features : numbered ? static_cast<const void*>(&waiting) : nullptr };
		d.queueCreateInfoCount = 1u;
		d.enabledExtensionCount = numbered ? static_cast<uint32_t>(std::size(shows)) : 1u;
		d.pQueueCreateInfos = &line;
		d.ppEnabledExtensionNames = shows;
		d.pEnabledFeatures = newer ? nullptr : &features.features;
		if (!Ok(Loaded<PFN_vkCreateDevice>("vkCreateDevice")(physical, &d, nullptr, &device), "vkCreateDevice"))
			return false;
		if (features.features.shaderStorageImageExtendedFormats)
			std::printf("the game's own features were changed for good\n");
		const auto ofDevice = Loaded<PFN_vkGetDeviceProcAddr>("vkGetDeviceProcAddr");
		bool all = true;
#define X(name) \
	vk.name = newer ? reinterpret_cast<PFN_vk##name>(ofDevice(device, "vk" #name)) : Loaded<PFN_vk##name>("vk" #name); \
	all = all && vk.name;
		SCENE_VK_FUNCTIONS(X)
#undef X
#define X(name) vk.name = reinterpret_cast<PFN_vk##name>(ofDevice(device, "vk" #name));
		SCENE_VK_NEWER(X)
#undef X
		if (numbered)
			waitFor = reinterpret_cast<PFN_vkWaitForPresentKHR>(ofDevice(device, "vkWaitForPresentKHR"));
		if (!all || (newer && !vk.QueueSubmit2) || (numbered && !waitFor))
			return Ok(VK_ERROR_EXTENSION_NOT_PRESENT, "a function");
		vk.GetDeviceQueue(device, 0u, 0u, &queue);
		return Own() && Targets(w, h);
	}
	bool Frame(int x) override
	{
		pan += kPan;
		if (numbered && number != 0u && waitFor(device, chain, number, 1'000'000'000ull) != VK_SUCCESS)
			return false;
		const InFlight& f = frames[count++ % std::size(frames)];
		uint32_t i = 0u;
		if (vk.WaitForFences(device, 1u, &f.done, VK_TRUE, 5'000'000'000ull) != VK_SUCCESS || vk.ResetFences(device, 1u, &f.done) != VK_SUCCESS ||
			vk.AcquireNextImageKHR(device, chain, UINT64_MAX, f.ready, VK_NULL_HANDLE, &i) != VK_SUCCESS)
			return false;
		VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
		begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
		vk.BeginCommandBuffer(f.commands, &begin);
		Pass(f.commands, i, true);
		for (const auto& c : SceneDraws(width, height, pan, x, x - before))
			Draw(f.commands, c);
		before = x;
		Pass(f.commands, i, false);
		if (apart)
			vk.CmdBindPipeline(f.commands, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines[2]);
		Draw(f.commands, ScenePanel(width, height));
		if (newer)
		{
			vk.CmdEndRendering(f.commands);
			Move(f.commands, { { images[i], VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_ASPECT_COLOR_BIT } });
		}
		else
			vk.CmdEndRenderPass(f.commands);
		if (vk.EndCommandBuffer(f.commands) != VK_SUCCESS)
			return false;
		if (newer)
		{
			VkSemaphoreSubmitInfo ready{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO }, drawn{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
			ready.semaphore = f.ready;
			drawn.semaphore = f.drawn;
			ready.stageMask = drawn.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
			VkCommandBufferSubmitInfo commands{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
			commands.commandBuffer = f.commands;
			VkSubmitInfo2 s{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
			s.waitSemaphoreInfoCount = s.commandBufferInfoCount = s.signalSemaphoreInfoCount = 1u;
			s.pWaitSemaphoreInfos = &ready;
			s.pCommandBufferInfos = &commands;
			s.pSignalSemaphoreInfos = &drawn;
			if (vk.QueueSubmit2(queue, 1u, &s, f.done) != VK_SUCCESS)
				return false;
		}
		else
		{
			const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
			VkSubmitInfo s{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
			s.waitSemaphoreCount = s.commandBufferCount = s.signalSemaphoreCount = 1u;
			s.pWaitSemaphores = &f.ready;
			s.pWaitDstStageMask = &stage;
			s.pCommandBuffers = &f.commands;
			s.pSignalSemaphores = &f.drawn;
			if (vk.QueueSubmit(queue, 1u, &s, f.done) != VK_SUCCESS)
				return false;
		}
		VkPresentInfoKHR p{ VK_STRUCTURE_TYPE_PRESENT_INFO_KHR };
		p.waitSemaphoreCount = p.swapchainCount = 1u;
		p.pWaitSemaphores = &f.drawn;
		p.pSwapchains = &chain;
		p.pImageIndices = &i;
		VkPresentIdKHR id{ VK_STRUCTURE_TYPE_PRESENT_ID_KHR };
		id.swapchainCount = 1u;
		id.pPresentIds = &number;
		if (numbered)
		{
			++number;
			p.pNext = &id;
		}
		return vk.QueuePresentKHR(queue, &p) == VK_SUCCESS;
	}
	bool Resize(UINT w, UINT h) override
	{
		if (vk.DeviceWaitIdle(device) != VK_SUCCESS)
			return false;
		Drop();
		return Targets(w, h);
	}

private:
	struct InFlight
	{
		VkCommandBuffer commands = VK_NULL_HANDLE;
		VkFence done = VK_NULL_HANDLE;
		VkSemaphore ready = VK_NULL_HANDLE, drawn = VK_NULL_HANDLE;
	};
	struct Moves
	{
		VkImage image;
		VkImageLayout from, to;
		VkImageAspectFlags aspect;
	};

	template <class F>
	F Loaded(const char* name) const { return reinterpret_cast<F>(GetProcAddress(loader, name)); }
	static bool Ok(VkResult r, const char* what)
	{
		if (r != VK_SUCCESS)
			std::printf("%s: %d\n", what, static_cast<int>(r));
		return r == VK_SUCCESS;
	}
	bool LoadsDrivers() const
	{
		const auto list = Loaded<PFN_vkEnumerateInstanceExtensionProperties>("vkEnumerateInstanceExtensionProperties");
		uint32_t n = 0u;
		if (!list || list(nullptr, &n, nullptr) != VK_SUCCESS)
			return false;
		std::vector<VkExtensionProperties> all(n);
		return list(nullptr, &n, all.data()) >= VK_SUCCESS &&
			std::any_of(all.begin(), all.end(), [](const VkExtensionProperties& e) { return std::strcmp(e.extensionName, VK_LUNARG_DIRECT_DRIVER_LOADING_EXTENSION_NAME) == 0; });
	}
	bool Made(VkResult r) { return r == VK_SUCCESS; }

	bool Own()
	{
		VkCommandPoolCreateInfo p{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
		p.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
		if (!Made(vk.CreateCommandPool(device, &p, nullptr, &pool)))
			return false;
		for (auto& f : frames)
		{
			VkCommandBufferAllocateInfo a{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
			a.commandPool = pool;
			a.commandBufferCount = 1u;
			const VkFenceCreateInfo fence{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, VK_FENCE_CREATE_SIGNALED_BIT };
			const VkSemaphoreCreateInfo semaphore{ VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
			if (!Made(vk.AllocateCommandBuffers(device, &a, &f.commands)) || !Made(vk.CreateFence(device, &fence, nullptr, &f.done)) ||
				!Made(vk.CreateSemaphore(device, &semaphore, nullptr, &f.ready)) || !Made(vk.CreateSemaphore(device, &semaphore, nullptr, &f.drawn)))
				return false;
		}
		// The scene's pass, and the panel's behind it
		for (uint32_t second = 0u; !newer && second < 2u; ++second)
		{
			VkAttachmentDescription a[3]{};
			for (auto& x : a)
			{
				x.samples = VK_SAMPLE_COUNT_1_BIT;
				x.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
				x.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
				x.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
			}
			a[0].format = VK_FORMAT_R8G8B8A8_UNORM;
			a[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
			if (second)
			{
				a[0].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
				a[0].initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
				a[0].finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
			}
			a[1].format = VK_FORMAT_R16G16_SFLOAT;
			a[1].finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
			a[2].format = VK_FORMAT_D32_SFLOAT;
			a[2].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
			a[2].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
			const VkAttachmentReference colors[2] = { { 0u, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL }, { 1u, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL } },
				depth{ 2u, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
			VkSubpassDescription sub{};
			sub.colorAttachmentCount = second ? 1u : 2u;
			sub.pColorAttachments = colors;
			sub.pDepthStencilAttachment = second ? nullptr : &depth;
			VkRenderPassCreateInfo r{ VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO };
			r.attachmentCount = second ? 1u : 3u;
			r.pAttachments = a;
			r.subpassCount = 1u;
			r.pSubpasses = &sub;
			if (!Made(vk.CreateRenderPass(device, &r, nullptr, &passes[second])))
				return false;
		}
		const VkPushConstantRange constants{ VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(SceneConstants) };
		VkPipelineLayoutCreateInfo l{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
		l.pushConstantRangeCount = 1u;
		l.pPushConstantRanges = &constants;
		if (!Made(vk.CreatePipelineLayout(device, &l, nullptr, &layout)))
			return false;
		// The driver brings the shaders
		VkGraphicsPipelineCreateInfo g[3]{};
		VkPipelineShaderStageCreateInfo stages[2]{};
		stages[0].sType = stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
		stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
		stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
		stages[0].pName = stages[1].pName = "main";
		const VkPipelineVertexInputStateCreateInfo none{ VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
		VkPipelineInputAssemblyStateCreateInfo strip{ VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
		strip.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
		VkPipelineViewportStateCreateInfo views{ VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
		views.viewportCount = views.scissorCount = 1u;
		VkPipelineRasterizationStateCreateInfo raster{ VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
		raster.lineWidth = 1.0f;
		VkPipelineMultisampleStateCreateInfo samples{ VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
		samples.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
		VkPipelineDepthStencilStateCreateInfo tested{ VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO }, untested = tested;
		tested.depthTestEnable = tested.depthWriteEnable = VK_TRUE;
		tested.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
		VkPipelineColorBlendAttachmentState all[2]{};
		all[0].colorWriteMask = all[1].colorWriteMask = 0xFu;
		VkPipelineColorBlendStateCreateInfo blend[2]{};
		blend[0].sType = blend[1].sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
		blend[0].attachmentCount = 2u;
		blend[1].attachmentCount = 1u;
		blend[0].pAttachments = blend[1].pAttachments = all;
		const VkDynamicState dynamics[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
		VkPipelineDynamicStateCreateInfo dynamic{ VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
		dynamic.dynamicStateCount = 2u;
		dynamic.pDynamicStates = dynamics;
		const VkFormat colors[2] = { VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R16G16_SFLOAT };
		VkPipelineRenderingCreateInfo into[2]{};
		for (uint32_t i = 0u; i < 2u; ++i)
		{
			into[i].sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
			into[i].colorAttachmentCount = 2u - i;
			into[i].pColorAttachmentFormats = colors;
			into[i].depthAttachmentFormat = i ? VK_FORMAT_UNDEFINED : VK_FORMAT_D32_SFLOAT;
			g[i].sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
			g[i].pNext = newer ? &into[i] : nullptr;
			g[i].stageCount = 2u;
			g[i].pStages = stages;
			g[i].pVertexInputState = &none;
			g[i].pInputAssemblyState = &strip;
			g[i].pViewportState = &views;
			g[i].pRasterizationState = &raster;
			g[i].pMultisampleState = &samples;
			g[i].pDepthStencilState = i ? &untested : &tested;
			g[i].pColorBlendState = &blend[i];
			g[i].pDynamicState = &dynamic;
			g[i].layout = layout;
			g[i].renderPass = passes[i];
		}
		// The panel's once more, blended
		VkPipelineColorBlendAttachmentState over = all[0];
		over.blendEnable = VK_TRUE;
		over.srcColorBlendFactor = over.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
		VkPipelineColorBlendStateCreateInfo blended = blend[1];
		blended.pAttachments = &over;
		g[2] = g[1];
		g[2].pColorBlendState = &blended;
		return Made(vk.CreateGraphicsPipelines(device, VK_NULL_HANDLE, 3u, g, nullptr, pipelines));
	}
	VkImageView View(VkImage image, VkFormat format)
	{
		VkImageViewCreateInfo i{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
		i.image = image;
		i.viewType = VK_IMAGE_VIEW_TYPE_2D;
		i.format = format;
		i.subresourceRange = { static_cast<VkImageAspectFlags>(format == VK_FORMAT_D32_SFLOAT ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0u, 1u, 0u, 1u };
		VkImageView view = VK_NULL_HANDLE;
		vk.CreateImageView(device, &i, nullptr, &view);
		return view;
	}
	bool Targets(UINT w, UINT h)
	{
		width = w;
		height = h;
		VkSwapchainCreateInfoKHR c{ VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR };
		c.surface = surface;
		c.minImageCount = 3u;
		c.imageFormat = VK_FORMAT_R8G8B8A8_UNORM;
		c.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
		c.imageExtent = { w, h };
		c.imageArrayLayers = 1u;
		c.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
		c.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
		c.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
		c.presentMode = VK_PRESENT_MODE_FIFO_KHR;
		c.oldSwapchain = chain;
		VkSwapchainKHR next = VK_NULL_HANDLE;
		const VkResult r = vk.CreateSwapchainKHR(device, &c, nullptr, &next);
		vk.DestroySwapchainKHR(device, chain, nullptr);
		chain = next;
		uint32_t n = 0u;
		if (!Ok(r, "vkCreateSwapchainKHR") || !Made(vk.GetSwapchainImagesKHR(device, chain, &n, nullptr)))
			return false;
		images.resize(n);
		if (!Made(vk.GetSwapchainImagesKHR(device, chain, &n, images.data())))
			return false;
		for (const VkImage image : images)
			views.push_back(View(image, VK_FORMAT_R8G8B8A8_UNORM));
		for (uint32_t i = 0u; i < 2u; ++i)
		{
			VkImageCreateInfo d{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
			d.imageType = VK_IMAGE_TYPE_2D;
			d.format = i ? VK_FORMAT_D32_SFLOAT : VK_FORMAT_R16G16_SFLOAT;
			d.extent = { w, h, 1u };
			d.mipLevels = d.arrayLayers = 1u;
			d.samples = VK_SAMPLE_COUNT_1_BIT;
			d.usage = VK_IMAGE_USAGE_SAMPLED_BIT | (i ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
			VkMemoryRequirements needs{};
			VkMemoryAllocateInfo a{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
			if (!Made(vk.CreateImage(device, &d, nullptr, &own[i])))
				return false;
			vk.GetImageMemoryRequirements(device, own[i], &needs);
			a.allocationSize = needs.size;
			if (!Made(vk.AllocateMemory(device, &a, nullptr, &memory[i])) || !Made(vk.BindImageMemory(device, own[i], memory[i], 0u)))
				return false;
			ownViews[i] = View(own[i], d.format);
		}
		for (size_t i = 0u; !newer && i < 2u * views.size(); ++i) // the scene's and the panel's of each
		{
			const VkImageView a[3] = { views[i / 2u], ownViews[0], ownViews[1] };
			VkFramebufferCreateInfo f{ VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO };
			f.renderPass = passes[i % 2u];
			f.attachmentCount = i % 2u ? 1u : 3u;
			f.pAttachments = a;
			f.width = w;
			f.height = h;
			f.layers = 1u;
			framebuffers.emplace_back();
			if (!Made(vk.CreateFramebuffer(device, &f, nullptr, &framebuffers.back())))
				return false;
		}
		return true;
	}
	void Drop()
	{
		for (const VkFramebuffer f : framebuffers)
			vk.DestroyFramebuffer(device, f, nullptr);
		for (const VkImageView v : views)
			vk.DestroyImageView(device, v, nullptr);
		for (uint32_t i = 0u; i < 2u; ++i)
		{
			vk.DestroyImageView(device, ownViews[i], nullptr);
			vk.DestroyImage(device, own[i], nullptr);
			vk.FreeMemory(device, memory[i], nullptr);
		}
		framebuffers.clear();
		views.clear();
	}
	void Move(VkCommandBuffer commands, std::initializer_list<Moves> all)
	{
		std::vector<VkImageMemoryBarrier2> b;
		for (const Moves& m : all)
		{
			VkImageMemoryBarrier2 x{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
			x.srcStageMask = x.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
			x.srcAccessMask = x.dstAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
			x.oldLayout = m.from;
			x.newLayout = m.to;
			x.srcQueueFamilyIndex = x.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			x.image = m.image;
			x.subresourceRange = { m.aspect, 0u, 1u, 0u, 1u };
			b.push_back(x);
		}
		VkDependencyInfo d{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
		d.imageMemoryBarrierCount = static_cast<uint32_t>(b.size());
		d.pImageMemoryBarriers = b.data();
		vk.CmdPipelineBarrier2(commands, &d);
	}
	void Pass(VkCommandBuffer commands, uint32_t image, bool scene)
	{
		const VkRect2D area{ { 0, 0 }, { width, height } };
		VkClearValue clear[3]{};
		clear[2].depthStencil.depth = 1.0f;
		if (newer)
		{
			if (scene)
				Move(commands, { { images[image], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT },
					{ own[0], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT },
					{ own[1], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_DEPTH_BIT } });
			else
			{
				vk.CmdEndRendering(commands);
				Move(commands, { { own[0], VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT } });
			}
			VkRenderingAttachmentInfo a[3]{};
			const VkImageView into[3] = { views[image], ownViews[0], ownViews[1] };
			for (uint32_t i = 0u; i < 3u; ++i)
			{
				a[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
				a[i].imageView = into[i];
				a[i].imageLayout = i == 2u ? VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
				a[i].loadOp = scene ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
				a[i].storeOp = i == 2u ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE;
				a[i].clearValue = clear[i];
			}
			VkRenderingInfo r{ VK_STRUCTURE_TYPE_RENDERING_INFO };
			r.renderArea = area;
			r.layerCount = 1u;
			r.colorAttachmentCount = scene ? 2u : 1u;
			r.pColorAttachments = a;
			r.pDepthAttachment = scene ? &a[2] : nullptr;
			vk.CmdBeginRendering(commands, &r);
		}
		else
		{
			if (!scene)
				vk.CmdEndRenderPass(commands);
			VkRenderPassBeginInfo r{ VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
			r.renderPass = passes[scene ? 0 : 1];
			r.framebuffer = framebuffers[2u * image + (scene ? 0u : 1u)];
			r.renderArea = area;
			r.clearValueCount = scene ? 3u : 0u;
			r.pClearValues = clear;
			vk.CmdBeginRenderPass(commands, &r, VK_SUBPASS_CONTENTS_INLINE);
		}
		const VkViewport viewport{ 0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0.0f, 1.0f };
		vk.CmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines[scene ? 0 : 1]);
		vk.CmdSetViewport(commands, 0u, 1u, &viewport);
		vk.CmdSetScissor(commands, 0u, 1u, &area);
	}
	void Draw(VkCommandBuffer commands, const SceneConstants& c)
	{
		vk.CmdPushConstants(commands, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(c), &c);
		vk.CmdDraw(commands, 4u, 1u, 0u, 0u);
	}

	const bool newer, numbered;
	PFN_vkWaitForPresentKHR waitFor = nullptr;
	uint64_t number = 0u; // of the last picture
	const HMODULE loader = LoadLibraryW(L"vulkan-1.dll");
	struct
	{
#define X(name) PFN_vk##name name = nullptr;
		SCENE_VK_FUNCTIONS(X) SCENE_VK_NEWER(X)
#undef X
	} vk;
	VkInstance instance = VK_NULL_HANDLE;
	VkSurfaceKHR surface = VK_NULL_HANDLE;
	VkDevice device = VK_NULL_HANDLE;
	VkQueue queue = VK_NULL_HANDLE;
	VkSwapchainKHR chain = VK_NULL_HANDLE;
	VkCommandPool pool = VK_NULL_HANDLE;
	VkPipelineLayout layout = VK_NULL_HANDLE;
	VkPipeline pipelines[3]{};
	VkRenderPass passes[2]{};
	InFlight frames[2];
	std::vector<VkImage> images;
	std::vector<VkImageView> views;
	std::vector<VkFramebuffer> framebuffers;
	VkImage own[2]{}; // the motion vectors, the depth
	VkDeviceMemory memory[2]{};
	VkImageView ownViews[2]{};
	size_t count = 0u;
	int pan = 0, before = 0;
};
