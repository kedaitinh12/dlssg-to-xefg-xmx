// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// How a Vulkan game names a texture in a call to its DLSS, declared from scratch (nvsdk_ngx_defs.h)
#include "nvsdk_ngx_defs.h"
#include <vulkan/vulkan.h>

enum NVSDK_NGX_Resource_VK_Type
{
	NVSDK_NGX_RESOURCE_VK_TYPE_VK_IMAGEVIEW = 0,
	NVSDK_NGX_RESOURCE_VK_TYPE_VK_BUFFER = 1,
};
struct NVSDK_NGX_ImageViewInfo_VK
{
	VkImageView ImageView;
	VkImage Image;
	VkImageSubresourceRange SubresourceRange;
	VkFormat Format;
	unsigned int Width, Height;
};
struct NVSDK_NGX_BufferInfo_VK
{
	VkBuffer Buffer;
	unsigned int SizeInBytes;
};
struct NVSDK_NGX_Resource_VK
{
	union
	{
		NVSDK_NGX_ImageViewInfo_VK ImageViewInfo;
		NVSDK_NGX_BufferInfo_VK BufferInfo;
	} Resource;
	NVSDK_NGX_Resource_VK_Type Type;
	bool ReadWrite;
};
