// SPDX-License-Identifier: MIT
#pragma once
// The calls of a Vulkan game that the observer and the input ring are told of. MFG Unlock 2.1.1's src/addons/mfgunlock/scene_feed/feed_vulkan.cpp (ImDreamt,
// MIT), whose wrappers are overlay_vulkan.cpp's of MFG-Unlocker 1.8.1 (dashdogy, MIT). Only those are here: its device, its chain and its
// presents are another way than the standalone's (src/standalone/front/VulkanScene.cpp), which places these.
#include "scene_feed/vulkan_front.h"
#include "scene_feed/vulkan_observer.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <vector>

namespace scene_feed::vulkan_calls
{
// XeMFG: the call is one of the standalone's own, or one inside a present
bool Inside() noexcept;

template <int Slot, class Tag, class Result, class... Args>
struct Hooked {
  static inline std::atomic<void*> real{nullptr};
  static __declspec(noinline) Result VKAPI_CALL Call(Args... args) {
    const auto original = reinterpret_cast<Result(VKAPI_PTR*)(Args...)>(real.load(std::memory_order_acquire));
    return Tag::Call(original, args...);
  }
};
struct Entry {
  const char* name;
  void* hook;
  std::atomic<void*>* real;
  bool exported;
};
template <int Slot, class Tag, class Result, class... Args>
void Add(std::vector<Entry>& entries, const char* name) {
  using Hook = Hooked<Slot, Tag, Result, Args...>;
  entries.push_back({name, reinterpret_cast<void*>(&Hook::Call), &Hook::real, false});
}
inline std::vector<Entry>& Entries() {
  static std::vector<Entry> entries;
  return entries;
}

// What a resolver answers. A function vulkan-1 does not export goes on to what was resolved first; another device's own
// (a second driver) stays as it is.
inline PFN_vkVoidFunction Wrap(const char* name, PFN_vkVoidFunction original) noexcept {
  if (name == nullptr || original == nullptr) return original;
  for (const Entry& entry : Entries()) {
    if (std::strcmp(entry.name, name) != 0) continue;
    if (!entry.exported) {
      void* none = nullptr;
      if (!entry.real->compare_exchange_strong(none, reinterpret_cast<void*>(original)) && none != reinterpret_cast<void*>(original) &&
          reinterpret_cast<void*>(original) != entry.hook)
        return original;
    }
    return reinterpret_cast<PFN_vkVoidFunction>(entry.hook);
  }
  return original;
}

// V1.8.1: which submission carries a copy of the game's upscaler inputs, and which one a present waits for
// (scene_feed/vulkan_input_ring.h). One atomic load a call until an input was copied.
struct QueueSubmitTag
{
    static VkResult Call(PFN_vkQueueSubmit original, VkQueue queue, uint32_t count, const VkSubmitInfo* submits, VkFence fence)
    {
        if (!Inside() && submits && scene_feed::vulkan_front::WatchesSubmits())
            for (uint32_t index = 0; index < count; ++index)
                scene_feed::vulkan_front::Submitting(queue, submits[index].pCommandBuffers, submits[index].commandBufferCount,
                    submits[index].pSignalSemaphores, submits[index].signalSemaphoreCount);
        return original(queue, count, submits, fence);
    }
};
struct QueueSubmit2Tag
{
    static VkResult Call(PFN_vkQueueSubmit2KHR original, VkQueue queue, uint32_t count, const VkSubmitInfo2KHR* submits, VkFence fence)
    {
        if (!Inside() && submits && scene_feed::vulkan_front::WatchesSubmits())
            try
            {
                std::vector<VkCommandBuffer> commands;
                std::vector<VkSemaphore> signals;
                for (uint32_t index = 0; index < count; ++index)
                {
                    commands.clear();
                    signals.clear();
                    for (uint32_t at = 0; at < submits[index].commandBufferInfoCount; ++at)
                        commands.push_back(submits[index].pCommandBufferInfos[at].commandBuffer);
                    for (uint32_t at = 0; at < submits[index].signalSemaphoreInfoCount; ++at)
                        signals.push_back(submits[index].pSignalSemaphoreInfos[at].semaphore);
                    scene_feed::vulkan_front::Submitting(queue, commands.data(), static_cast<uint32_t>(commands.size()),
                        signals.data(), static_cast<uint32_t>(signals.size()));
                }
            }
            catch (...) {}
        return original(queue, count, submits, fence);
    }
};
// V1.8.1: the scene feed's observer (scene_feed/vulkan_observer.h). Installed only where its feed may take the game
// (Wrap), and passed straight on for anything but the device it follows.
namespace observer = scene_feed::vulkan_observer;
struct ObservedCreateImageTag
{
    static VkResult Call(PFN_vkCreateImage original, VkDevice device, const VkImageCreateInfo* info, const VkAllocationCallbacks* allocator, VkImage* image)
    {
        if (Inside() || !info || !image) return original(device, info, allocator, image);
        VkImageCreateInfo storage;
        const VkImageCreateInfo* used = observer::EditImage(device, info, storage);
        VkResult result = original(device, used, allocator, image);
        if (result != VK_SUCCESS && used != info) result = original(device, used = info, allocator, image);
        if (result == VK_SUCCESS) observer::ImageCreated(device, *used, *image);
        return result;
    }
};
struct ObservedImageRequirementsTag    // asked of an image not made yet: as it will be made
{
    static void Call(PFN_vkGetDeviceImageMemoryRequirements original, VkDevice device, const VkDeviceImageMemoryRequirements* info, VkMemoryRequirements2* needs)
    {
        if (Inside() || !info || !info->pCreateInfo) { original(device, info, needs); return; }
        VkImageCreateInfo storage;
        VkDeviceImageMemoryRequirements edited = *info;
        edited.pCreateInfo = observer::EditImage(device, info->pCreateInfo, storage);
        original(device, &edited, needs);
    }
};
struct ObservedDestroyImageTag
{
    static void Call(PFN_vkDestroyImage original, VkDevice device, VkImage image, const VkAllocationCallbacks* allocator)
    {
        if (!Inside()) observer::ImageDestroyed(image);
        original(device, image, allocator);
    }
};
struct ObservedCreateViewTag
{
    static VkResult Call(PFN_vkCreateImageView original, VkDevice device, const VkImageViewCreateInfo* info, const VkAllocationCallbacks* allocator, VkImageView* view)
    {
        const VkResult result = original(device, info, allocator, view);
        if (!Inside() && result == VK_SUCCESS && info && view && observer::Follows(device)) observer::ViewCreated(*info, *view);
        return result;
    }
};
struct ObservedDestroyViewTag
{
    static void Call(PFN_vkDestroyImageView original, VkDevice device, VkImageView view, const VkAllocationCallbacks* allocator)
    {
        if (!Inside() && observer::Follows(device)) observer::ViewDestroyed(view);
        original(device, view, allocator);
    }
};
struct ObservedCreatePassTag
{
    static VkResult Call(PFN_vkCreateRenderPass original, VkDevice device, const VkRenderPassCreateInfo* info, const VkAllocationCallbacks* allocator, VkRenderPass* pass)
    {
        if (Inside() || !info || !pass || !observer::Follows(device)) return original(device, info, allocator, pass);
        VkRenderPassCreateInfo edited;
        std::vector<VkAttachmentDescription> storage;
        const VkResult result = original(device, observer::EditPass(device, info, edited, storage), allocator, pass);
        if (result == VK_SUCCESS) observer::PassCreated(device, *info, *pass);
        return result;
    }
};
struct ObservedCreatePass2Tag
{
    static VkResult Call(PFN_vkCreateRenderPass2 original, VkDevice device, const VkRenderPassCreateInfo2* info, const VkAllocationCallbacks* allocator, VkRenderPass* pass)
    {
        if (Inside() || !info || !pass || !observer::Follows(device)) return original(device, info, allocator, pass);
        VkRenderPassCreateInfo2 edited;
        std::vector<VkAttachmentDescription2> storage;
        const VkResult result = original(device, observer::EditPass(device, info, edited, storage), allocator, pass);
        if (result == VK_SUCCESS) observer::PassCreated(device, *info, *pass);
        return result;
    }
};
struct ObservedDestroyPassTag
{
    static void Call(PFN_vkDestroyRenderPass original, VkDevice device, VkRenderPass pass, const VkAllocationCallbacks* allocator)
    {
        if (!Inside() && observer::Follows(device)) observer::PassDestroyed(pass);
        original(device, pass, allocator);
    }
};
struct ObservedCreateFramebufferTag
{
    static VkResult Call(PFN_vkCreateFramebuffer original, VkDevice device, const VkFramebufferCreateInfo* info, const VkAllocationCallbacks* allocator, VkFramebuffer* framebuffer)
    {
        const VkResult result = original(device, info, allocator, framebuffer);
        if (!Inside() && result == VK_SUCCESS && info && framebuffer) observer::FramebufferCreated(device, *info, *framebuffer);
        return result;
    }
};
struct ObservedDestroyFramebufferTag
{
    static void Call(PFN_vkDestroyFramebuffer original, VkDevice device, VkFramebuffer framebuffer, const VkAllocationCallbacks* allocator)
    {
        if (!Inside() && observer::Follows(device)) observer::FramebufferDestroyed(framebuffer);
        original(device, framebuffer, allocator);
    }
};
struct ObservedBeginTag
{
    static VkResult Call(PFN_vkBeginCommandBuffer original, VkCommandBuffer command, const VkCommandBufferBeginInfo* info)
    {
        const VkResult result = original(command, info);
        if (!Inside() && result == VK_SUCCESS && observer::Counting()) observer::Begun(command);
        return result;
    }
};
struct ObservedBeginPassTag
{
    static void Call(PFN_vkCmdBeginRenderPass original, VkCommandBuffer command, const VkRenderPassBeginInfo* info, VkSubpassContents contents)
    {
        if (!Inside() && info && observer::Counting()) observer::PassBegins(command, *info);
        original(command, info, contents);
    }
};
struct ObservedBeginPass2Tag
{
    static void Call(PFN_vkCmdBeginRenderPass2 original, VkCommandBuffer command, const VkRenderPassBeginInfo* info, const VkSubpassBeginInfo* subpass)
    {
        if (!Inside() && info && observer::Counting()) observer::PassBegins(command, *info);
        original(command, info, subpass);
    }
};
struct ObservedEndPassTag
{
    static void Call(PFN_vkCmdEndRenderPass original, VkCommandBuffer command)
    {
        original(command);
        if (!Inside() && observer::Counting()) observer::Ended(command);
    }
};
struct ObservedEndPass2Tag
{
    static void Call(PFN_vkCmdEndRenderPass2 original, VkCommandBuffer command, const VkSubpassEndInfo* info)
    {
        original(command, info);
        if (!Inside() && observer::Counting()) observer::Ended(command);
    }
};
struct ObservedBeginRenderingTag
{
    static void Call(PFN_vkCmdBeginRendering original, VkCommandBuffer command, const VkRenderingInfo* info)
    {
        if (Inside() || !info || !observer::Counting()) { original(command, info); return; }
        if (observer::Looking()) observer::RenderingComes(command, *info);
        VkRenderingInfo edited;
        VkRenderingAttachmentInfo depth;
        original(command, observer::EditRendering(info, edited, depth));
        observer::RenderingBegins(command, *info);
    }
};
struct ObservedEndRenderingTag
{
    static void Call(PFN_vkCmdEndRendering original, VkCommandBuffer command)
    {
        original(command);
        if (!Inside() && observer::Counting()) observer::Ended(command);
    }
};
// One tag for every kind of draw: an indirect one counts as many as it may draw, an indirect-count one as one. XeMFG: 2, one that says its vertices.
template<uint32_t Kind> struct ObservedDrawTag
{
    template<typename Fn, typename... Args> static void Call(Fn original, VkCommandBuffer command, Args... args)
    {
        if (observer::Counting() && !Inside()) observer::Drawing(command);
        original(command, args...);
        if (observer::Counting() && !Inside()) {
            if constexpr (Kind == 2) Direct(command, args...);
            else observer::Drawn(command, Count(args...));
        }
    }
private:
    template<typename... Args> static void Direct(VkCommandBuffer command, uint32_t vertices, uint32_t instances, Args...) noexcept
    {
        observer::Drawn(command, 1u, vertices, instances);
    }
    template<typename... Args> static uint32_t Count([[maybe_unused]] Args... args) noexcept
    {
        if constexpr (Kind == 1) return IndirectCount(args...);
        else return 1u;
    }
    static uint32_t IndirectCount(VkBuffer, VkDeviceSize, uint32_t draws, uint32_t) noexcept { return draws; }
};
struct ObservedDrawMultiTag
{
    static void Call(PFN_vkCmdDrawMultiEXT original, VkCommandBuffer command, uint32_t draws, const VkMultiDrawInfoEXT* info, uint32_t instances, uint32_t first, uint32_t stride)
    {
        if (observer::Counting() && !Inside()) observer::Drawing(command);
        original(command, draws, info, instances, first, stride);
        if (observer::Counting() && !Inside()) observer::Drawn(command, draws);
    }
};
struct ObservedDrawMultiIndexedTag
{
    static void Call(PFN_vkCmdDrawMultiIndexedEXT original, VkCommandBuffer command, uint32_t draws, const VkMultiDrawIndexedInfoEXT* info, uint32_t instances, uint32_t first,
        uint32_t stride, const int32_t* offset)
    {
        if (observer::Counting() && !Inside()) observer::Drawing(command);
        original(command, draws, info, instances, first, stride, offset);
        if (observer::Counting() && !Inside()) observer::Drawn(command, draws);
    }
};
struct ObservedClearAttachmentsTag
{
    static void Call(PFN_vkCmdClearAttachments original, VkCommandBuffer command, uint32_t count, const VkClearAttachment* attachments, uint32_t rects, const VkClearRect* areas)
    {
        original(command, count, attachments, rects, areas);
        if (!Inside() && observer::Counting()) observer::ClearedInside(command, count, attachments);
    }
};
struct ObservedClearDepthTag
{
    static void Call(PFN_vkCmdClearDepthStencilImage original, VkCommandBuffer command, VkImage image, VkImageLayout layout, const VkClearDepthStencilValue* value,
        uint32_t ranges, const VkImageSubresourceRange* range)
    {
        original(command, image, layout, value, ranges, range);
        if (!Inside() && value && observer::Counting()) observer::ClearedDepth(image, value->depth);
    }
};
// The scene's sub-pixel jitter (vulkan_observer.h SetJitter): the viewports the game set, and which draws are the scene's.
struct ObservedPipelinesTag
{
    static VkResult Call(PFN_vkCreateGraphicsPipelines original, VkDevice device, VkPipelineCache cache, uint32_t count,
        const VkGraphicsPipelineCreateInfo* infos, const VkAllocationCallbacks* allocator, VkPipeline* pipelines)
    {
        const VkResult result = original(device, cache, count, infos, allocator, pipelines);
        if (!Inside() && result >= VK_SUCCESS) observer::PipelinesCreated(device, count, infos, pipelines);
        return result;
    }
};
struct ObservedDestroyPipelineTag
{
    static void Call(PFN_vkDestroyPipeline original, VkDevice device, VkPipeline pipeline, const VkAllocationCallbacks* allocator)
    {
        if (!Inside() && observer::Follows(device)) observer::PipelineDestroyed(pipeline);
        original(device, pipeline, allocator);
    }
};
struct ObservedBindPipelineTag
{
    static void Call(PFN_vkCmdBindPipeline original, VkCommandBuffer command, VkPipelineBindPoint point, VkPipeline pipeline)
    {
        original(command, point, pipeline);
        if (point == VK_PIPELINE_BIND_POINT_GRAPHICS && observer::Counting() && !Inside()) observer::PipelineBound(command, pipeline);
    }
};
struct ObservedViewportsTag
{
    static void Call(PFN_vkCmdSetViewport original, VkCommandBuffer command, uint32_t first, uint32_t count, const VkViewport* viewports)
    {
        original(command, first, count, viewports);
        if (observer::Counting() && !Inside()) observer::ViewportsSet(command, first, count, viewports, original, nullptr);
    }
};
struct ObservedViewportsCountTag
{
    static void Call(PFN_vkCmdSetViewportWithCountEXT original, VkCommandBuffer command, uint32_t count, const VkViewport* viewports)
    {
        original(command, count, viewports);
        if (observer::Counting() && !Inside()) observer::ViewportsSet(command, 0, count, viewports, nullptr, original);
    }
};
struct ObservedDepthTestTag
{
    static void Call(PFN_vkCmdSetDepthTestEnableEXT original, VkCommandBuffer command, VkBool32 on)
    {
        original(command, on);
        if (observer::Counting() && !Inside()) observer::DepthTestSet(command, on != VK_FALSE);
    }
};
struct ObservedDepthCompareTag
{
    static void Call(PFN_vkCmdSetDepthCompareOpEXT original, VkCommandBuffer command, VkCompareOp compare)
    {
        original(command, compare);
        if (observer::Counting() && !Inside()) observer::DepthCompareSet(command, compare);
    }
};
struct ExecuteCommandsTag
{
    static void Call(PFN_vkCmdExecuteCommands original, VkCommandBuffer primary, uint32_t count, const VkCommandBuffer* secondaries)
    {
        if (!Inside() && scene_feed::vulkan_front::WatchesSubmits())
            scene_feed::vulkan_front::Executing(primary, secondaries, count);
        if (!Inside() && observer::Counting()) observer::Executed(primary, secondaries, count);
        original(primary, count, secondaries);
    }
};

inline void Fill(std::vector<Entry>& entries) {
  Add<20, QueueSubmitTag, VkResult, VkQueue, uint32_t, const VkSubmitInfo*, VkFence>(entries, "vkQueueSubmit");
  Add<21, QueueSubmit2Tag, VkResult, VkQueue, uint32_t, const VkSubmitInfo2KHR*, VkFence>(entries, "vkQueueSubmit2");
  Add<22, QueueSubmit2Tag, VkResult, VkQueue, uint32_t, const VkSubmitInfo2KHR*, VkFence>(entries, "vkQueueSubmit2KHR");
  Add<23, ExecuteCommandsTag, void, VkCommandBuffer, uint32_t, const VkCommandBuffer*>(entries, "vkCmdExecuteCommands");
  Add<24, ObservedCreateImageTag, VkResult, VkDevice, const VkImageCreateInfo*, const VkAllocationCallbacks*, VkImage*>(entries, "vkCreateImage");
  Add<25, ObservedImageRequirementsTag, void, VkDevice, const VkDeviceImageMemoryRequirements*, VkMemoryRequirements2*>(entries, "vkGetDeviceImageMemoryRequirements");
  Add<26, ObservedImageRequirementsTag, void, VkDevice, const VkDeviceImageMemoryRequirements*, VkMemoryRequirements2*>(entries, "vkGetDeviceImageMemoryRequirementsKHR");
  Add<27, ObservedDestroyImageTag, void, VkDevice, VkImage, const VkAllocationCallbacks*>(entries, "vkDestroyImage");
  Add<28, ObservedCreateViewTag, VkResult, VkDevice, const VkImageViewCreateInfo*, const VkAllocationCallbacks*, VkImageView*>(entries, "vkCreateImageView");
  Add<29, ObservedDestroyViewTag, void, VkDevice, VkImageView, const VkAllocationCallbacks*>(entries, "vkDestroyImageView");
  Add<30, ObservedCreatePassTag, VkResult, VkDevice, const VkRenderPassCreateInfo*, const VkAllocationCallbacks*, VkRenderPass*>(entries, "vkCreateRenderPass");
  Add<31, ObservedCreatePass2Tag, VkResult, VkDevice, const VkRenderPassCreateInfo2*, const VkAllocationCallbacks*, VkRenderPass*>(entries, "vkCreateRenderPass2");
  Add<32, ObservedCreatePass2Tag, VkResult, VkDevice, const VkRenderPassCreateInfo2*, const VkAllocationCallbacks*, VkRenderPass*>(entries, "vkCreateRenderPass2KHR");
  Add<33, ObservedDestroyPassTag, void, VkDevice, VkRenderPass, const VkAllocationCallbacks*>(entries, "vkDestroyRenderPass");
  Add<34, ObservedCreateFramebufferTag, VkResult, VkDevice, const VkFramebufferCreateInfo*, const VkAllocationCallbacks*, VkFramebuffer*>(entries, "vkCreateFramebuffer");
  Add<35, ObservedDestroyFramebufferTag, void, VkDevice, VkFramebuffer, const VkAllocationCallbacks*>(entries, "vkDestroyFramebuffer");
  Add<36, ObservedBeginTag, VkResult, VkCommandBuffer, const VkCommandBufferBeginInfo*>(entries, "vkBeginCommandBuffer");
  Add<37, ObservedBeginPassTag, void, VkCommandBuffer, const VkRenderPassBeginInfo*, VkSubpassContents>(entries, "vkCmdBeginRenderPass");
  Add<38, ObservedBeginPass2Tag, void, VkCommandBuffer, const VkRenderPassBeginInfo*, const VkSubpassBeginInfo*>(entries, "vkCmdBeginRenderPass2");
  Add<39, ObservedBeginPass2Tag, void, VkCommandBuffer, const VkRenderPassBeginInfo*, const VkSubpassBeginInfo*>(entries, "vkCmdBeginRenderPass2KHR");
  Add<40, ObservedEndPassTag, void, VkCommandBuffer>(entries, "vkCmdEndRenderPass");
  Add<41, ObservedEndPass2Tag, void, VkCommandBuffer, const VkSubpassEndInfo*>(entries, "vkCmdEndRenderPass2");
  Add<42, ObservedEndPass2Tag, void, VkCommandBuffer, const VkSubpassEndInfo*>(entries, "vkCmdEndRenderPass2KHR");
  Add<43, ObservedBeginRenderingTag, void, VkCommandBuffer, const VkRenderingInfo*>(entries, "vkCmdBeginRendering");
  Add<44, ObservedBeginRenderingTag, void, VkCommandBuffer, const VkRenderingInfo*>(entries, "vkCmdBeginRenderingKHR");
  Add<45, ObservedEndRenderingTag, void, VkCommandBuffer>(entries, "vkCmdEndRendering");
  Add<46, ObservedEndRenderingTag, void, VkCommandBuffer>(entries, "vkCmdEndRenderingKHR");
  Add<47, ObservedDrawTag<2>, void, VkCommandBuffer, uint32_t, uint32_t, uint32_t, uint32_t>(entries, "vkCmdDraw");
  Add<48, ObservedDrawTag<2>, void, VkCommandBuffer, uint32_t, uint32_t, uint32_t, int32_t, uint32_t>(entries, "vkCmdDrawIndexed");
  Add<49, ObservedDrawTag<1>, void, VkCommandBuffer, VkBuffer, VkDeviceSize, uint32_t, uint32_t>(entries, "vkCmdDrawIndirect");
  Add<50, ObservedDrawTag<1>, void, VkCommandBuffer, VkBuffer, VkDeviceSize, uint32_t, uint32_t>(entries, "vkCmdDrawIndexedIndirect");
  Add<51, ObservedDrawTag<0>, void, VkCommandBuffer, VkBuffer, VkDeviceSize, VkBuffer, VkDeviceSize, uint32_t, uint32_t>(entries, "vkCmdDrawIndirectCount");
  Add<52, ObservedDrawTag<0>, void, VkCommandBuffer, VkBuffer, VkDeviceSize, VkBuffer, VkDeviceSize, uint32_t, uint32_t>(entries, "vkCmdDrawIndirectCountKHR");
  Add<53, ObservedDrawTag<0>, void, VkCommandBuffer, VkBuffer, VkDeviceSize, VkBuffer, VkDeviceSize, uint32_t, uint32_t>(entries, "vkCmdDrawIndexedIndirectCount");
  Add<54, ObservedDrawTag<0>, void, VkCommandBuffer, VkBuffer, VkDeviceSize, VkBuffer, VkDeviceSize, uint32_t, uint32_t>(entries, "vkCmdDrawIndexedIndirectCountKHR");
  Add<55, ObservedDrawTag<0>, void, VkCommandBuffer, uint32_t, uint32_t, uint32_t>(entries, "vkCmdDrawMeshTasksEXT");
  Add<56, ObservedDrawTag<1>, void, VkCommandBuffer, VkBuffer, VkDeviceSize, uint32_t, uint32_t>(entries, "vkCmdDrawMeshTasksIndirectEXT");
  Add<57, ObservedDrawTag<0>, void, VkCommandBuffer, VkBuffer, VkDeviceSize, VkBuffer, VkDeviceSize, uint32_t, uint32_t>(entries, "vkCmdDrawMeshTasksIndirectCountEXT");
  Add<58, ObservedDrawMultiTag, void, VkCommandBuffer, uint32_t, const VkMultiDrawInfoEXT*, uint32_t, uint32_t, uint32_t>(entries, "vkCmdDrawMultiEXT");
  Add<59, ObservedDrawMultiIndexedTag, void, VkCommandBuffer, uint32_t, const VkMultiDrawIndexedInfoEXT*, uint32_t, uint32_t, uint32_t, const int32_t*>(entries, "vkCmdDrawMultiIndexedEXT");
  Add<60, ObservedClearAttachmentsTag, void, VkCommandBuffer, uint32_t, const VkClearAttachment*, uint32_t, const VkClearRect*>(entries, "vkCmdClearAttachments");
  Add<61, ObservedClearDepthTag, void, VkCommandBuffer, VkImage, VkImageLayout, const VkClearDepthStencilValue*, uint32_t, const VkImageSubresourceRange*>(entries, "vkCmdClearDepthStencilImage");
  Add<62, ObservedPipelinesTag, VkResult, VkDevice, VkPipelineCache, uint32_t, const VkGraphicsPipelineCreateInfo*, const VkAllocationCallbacks*, VkPipeline*>(entries, "vkCreateGraphicsPipelines");
  Add<63, ObservedDestroyPipelineTag, void, VkDevice, VkPipeline, const VkAllocationCallbacks*>(entries, "vkDestroyPipeline");
  Add<64, ObservedBindPipelineTag, void, VkCommandBuffer, VkPipelineBindPoint, VkPipeline>(entries, "vkCmdBindPipeline");
  Add<65, ObservedViewportsTag, void, VkCommandBuffer, uint32_t, uint32_t, const VkViewport*>(entries, "vkCmdSetViewport");
  Add<66, ObservedViewportsCountTag, void, VkCommandBuffer, uint32_t, const VkViewport*>(entries, "vkCmdSetViewportWithCount");
  Add<67, ObservedViewportsCountTag, void, VkCommandBuffer, uint32_t, const VkViewport*>(entries, "vkCmdSetViewportWithCountEXT");
  Add<68, ObservedDepthTestTag, void, VkCommandBuffer, VkBool32>(entries, "vkCmdSetDepthTestEnable");
  Add<69, ObservedDepthTestTag, void, VkCommandBuffer, VkBool32>(entries, "vkCmdSetDepthTestEnableEXT");
  Add<70, ObservedDepthCompareTag, void, VkCommandBuffer, VkCompareOp>(entries, "vkCmdSetDepthCompareOp");
  Add<71, ObservedDepthCompareTag, void, VkCommandBuffer, VkCompareOp>(entries, "vkCmdSetDepthCompareOpEXT");
}
}
