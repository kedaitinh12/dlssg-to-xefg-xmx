// SceneFeed live, the Vulkan front: DirectX 12 textures opened in Vulkan (vulkan_front_device.h). XeMFG: this much of MFG-Unlocker 1.8.1's
// vulkan_front.cpp, whose presentation chain isn't here.
#include "scene_feed/vulkan_front_device.h"
#include <intrin.h>

namespace scene_feed::vulkan_front
{
namespace { constexpr VkExternalMemoryHandleTypeFlagBits kTexture = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT; }

bool Importable(const DeviceState& device, const VkImageCreateInfo& image) noexcept
{
    const auto query = reinterpret_cast<PFN_vkGetPhysicalDeviceImageFormatProperties2>(
        device.gipa(device.instance, "vkGetPhysicalDeviceImageFormatProperties2"));
    if (!query) return false;
    VkPhysicalDeviceExternalImageFormatInfo external{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO};
    external.handleType = kTexture;
    VkPhysicalDeviceImageFormatInfo2 info{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2, &external};
    info.format = image.format;
    info.type = image.imageType;
    info.tiling = image.tiling;
    info.usage = image.usage;
    info.flags = image.flags;
    VkExternalImageFormatProperties shared{VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES};
    VkImageFormatProperties2 properties{VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2, &shared};
    return query(device.physical, &info, &properties) == VK_SUCCESS
        && (shared.externalMemoryProperties.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT)
        && image.extent.width <= properties.imageFormatProperties.maxExtent.width
        && image.extent.height <= properties.imageFormatProperties.maxExtent.height;
}

VkResult OpenShared(const DeviceState& vk, const VkImageCreateInfo& info, HANDLE handle, VkImage& image, VkDeviceMemory& memory) noexcept
{
    VkResult result = vk.CreateImage(vk.handle, &info, nullptr, &image);
    if (result != VK_SUCCESS) { image = VK_NULL_HANDLE; return result; }
    VkMemoryWin32HandlePropertiesKHR properties{VK_STRUCTURE_TYPE_MEMORY_WIN32_HANDLE_PROPERTIES_KHR};
    result = vk.GetMemoryWin32HandlePropertiesKHR(vk.handle, kTexture, handle, &properties);
    if (result != VK_SUCCESS) return result;
    VkMemoryRequirements needed{};
    vk.GetImageMemoryRequirements(vk.handle, image, &needed);
    const uint32_t types = properties.memoryTypeBits & needed.memoryTypeBits;
    unsigned long type = 0;
    if (!_BitScanForward(&type, types)) return VK_ERROR_FORMAT_NOT_SUPPORTED;
    VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    dedicated.image = image;
    VkImportMemoryWin32HandleInfoKHR import{VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR, &dedicated};
    import.handleType = kTexture;
    import.handle = handle;
    VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &import};
    allocate.allocationSize = needed.size;
    allocate.memoryTypeIndex = type;
    result = vk.AllocateMemory(vk.handle, &allocate, nullptr, &memory);
    if (result != VK_SUCCESS) { memory = VK_NULL_HANDLE; return result; }
    return vk.BindImageMemory(vk.handle, image, memory, 0);
}
}
