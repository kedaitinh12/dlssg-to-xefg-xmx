// loads LIBRARY: whether libnvidia-ngx-dlssg.so runs on this system, for the release's build. Without a GPU, a Vulkan loader or
// libxess_fg.dll: it loads with all its symbols, and a call without a device is refused
#include <dlfcn.h>
#include <gnu/libc-version.h>
#include <stddef.h>
#include <stdio.h>

int main(int count, char** arguments)
{
	void* library = count == 2 ? dlopen(arguments[1], RTLD_NOW | RTLD_LOCAL) : NULL;
	if (!library)
	{
		fprintf(stderr, "%s\n", count == 2 ? dlerror() : "loads LIBRARY");
		return 1;
	}

	static const char* const Needed[] = { "NVSDK_NGX_VULKAN_Init_Ext2", "NVSDK_NGX_VULKAN_CreateFeature1", "NVSDK_NGX_VULKAN_EvaluateFeature",
		"NVSDK_NGX_VULKAN_ReleaseFeature", "NVSDK_NGX_VULKAN_PopulateParameters_Impl", "NVSDK_NGX_VULKAN_Shutdown1", "OptiPluginInit" };
	for (unsigned i = 0; i < sizeof(Needed) / sizeof(*Needed); i++)
		if (!dlsym(library, Needed[i]))
		{
			fprintf(stderr, "%s is missing\n", Needed[i]);
			return 1;
		}

	// Writes the log on its way, which takes files, the clock and the locale
	unsigned (*init)(unsigned long long, const wchar_t*, void*, void*, void*, void*, void*, unsigned, const void*);
	*(void**)&init = dlsym(library, "NVSDK_NGX_VULKAN_Init_Ext2");
	const unsigned result = init(0, L"", NULL, NULL, NULL, NULL, NULL, 0, NULL), InvalidParameter = 0xBAD00005;
	printf("glibc %s: %s (%08x)\n", gnu_get_libc_version(), result == InvalidParameter ? "works" : "an unexpected answer", result);
	return result != InvalidParameter;
}
