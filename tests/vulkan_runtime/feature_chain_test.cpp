#include "vulkan/VulkanFeatureChain.h"
#include <cassert>
#include <cstdio>
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif
int main()
{
    using VulkanHost::FeatureChain;
    VkBaseInStructure tail{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr};
    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &tail};
    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &v13};
    FeatureChain chain;
    assert(chain.Copy(&v12));
    auto* copy12 = static_cast<VkPhysicalDeviceVulkan12Features*>(const_cast<void*>(chain.Head()));
    auto* copy13 = static_cast<VkPhysicalDeviceVulkan13Features*>(copy12->pNext);
    assert(copy12 != &v12 && copy13 != &v13 && copy13->pNext == &tail);
    copy12->timelineSemaphore = VK_TRUE;
    copy13->maintenance4 = VK_TRUE;
    assert(v12.timelineSemaphore == VK_FALSE && v13.maintenance4 == VK_FALSE);
    VkBaseInStructure unknown{VK_STRUCTURE_TYPE_APPLICATION_INFO, reinterpret_cast<VkBaseInStructure*>(&v12)};
    assert(!chain.Copy(&unknown)); // cannot safely copy an unknown prefix
    v12.timelineSemaphore = VK_TRUE;
    v13.synchronization2 = v13.maintenance4 = v13.shaderIntegerDotProduct = VK_TRUE;
    assert(chain.Copy(&unknown) && chain.Head() == &unknown); // no edit: preserve arbitrary extensions
    assert(chain.Copy(nullptr) && !chain.Head());
    VkBaseInStructure cycle{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr};
    cycle.pNext = &cycle;
    assert(!chain.Copy(&cycle));
#ifdef __linux__
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    void* storage = mmap(nullptr, page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(storage != MAP_FAILED);
    auto* readonly = new (storage) VkPhysicalDeviceVulkan13Features{};
    readonly->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    assert(mprotect(storage, page, PROT_READ) == 0);
    assert(chain.Copy(readonly));
    auto* writable = static_cast<VkPhysicalDeviceVulkan13Features*>(const_cast<void*>(chain.Head()));
    writable->synchronization2 = VK_TRUE;
    assert(readonly->synchronization2 == VK_FALSE);
    assert(munmap(storage, page) == 0);
#endif
    // Native Vulkan CoopMat: wantCoopMat=true copies & protects Vulkan12/13 structs even when base XeFG bits are already VK_TRUE
    {
        VkPhysicalDeviceVulkan13Features c13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &tail};
        c13.synchronization2 = c13.maintenance4 = c13.shaderIntegerDotProduct = VK_TRUE;
        VkPhysicalDeviceVulkan12Features c12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &c13};
        c12.timelineSemaphore = VK_TRUE;
        assert(chain.Copy(&c12, false) && chain.Head() == &c12); // base XeFG needs no edit
        assert(chain.Copy(&c12, true));
        auto* out12 = static_cast<VkPhysicalDeviceVulkan12Features*>(const_cast<void*>(chain.Head()));
        auto* out13 = static_cast<VkPhysicalDeviceVulkan13Features*>(out12->pNext);
        assert(out12 != &c12 && out13 != &c13 && out13->pNext == &tail);
        out12->shaderInt8 = VK_TRUE;
        out13->subgroupSizeControl = out13->computeFullSubgroups = VK_TRUE;
        assert(c12.shaderInt8 == VK_FALSE && c13.subgroupSizeControl == VK_FALSE && c13.computeFullSubgroups == VK_FALSE);
    }
    // Native Vulkan CoopMat without Vulkan12/13 structs: standalone Float16Int8 + SubgroupSizeControl + CooperativeMatrix
    {
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, &tail};
        VkPhysicalDeviceSubgroupSizeControlFeatures ssc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES, &cm};
        VkPhysicalDeviceShaderFloat16Int8Features f16i8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES, &ssc};
        assert(chain.Copy(&f16i8, false) && chain.Head() == &f16i8);
        assert(chain.Copy(&f16i8, true));
        auto* outF16 = static_cast<VkPhysicalDeviceShaderFloat16Int8Features*>(const_cast<void*>(chain.Head()));
        auto* outSsc = static_cast<VkPhysicalDeviceSubgroupSizeControlFeatures*>(outF16->pNext);
        auto* outCm = static_cast<VkPhysicalDeviceCooperativeMatrixFeaturesKHR*>(outSsc->pNext);
        assert(outF16 != &f16i8 && outSsc != &ssc && outCm != &cm && outCm->pNext == &tail);
        outF16->shaderInt8 = VK_TRUE;
        outSsc->subgroupSizeControl = outSsc->computeFullSubgroups = VK_TRUE;
        outCm->cooperativeMatrix = VK_TRUE;
        assert(f16i8.shaderInt8 == VK_FALSE && ssc.subgroupSizeControl == VK_FALSE && cm.cooperativeMatrix == VK_FALSE);
    }
    {
        // What ACO's kernels need is raised in a copy, and only while they are wanted
        VkPhysicalDevicePipelineBinaryFeaturesKHR binaries{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR, &tail, VK_FALSE};
        VkPhysicalDeviceMaintenance5FeaturesKHR maintenance5{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR, &binaries, VK_FALSE};
        VkPhysicalDeviceBufferDeviceAddressFeatures address{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES, &maintenance5, VK_FALSE, VK_TRUE, VK_FALSE};
        assert(chain.Copy(&address) && chain.Head() == &address);
        assert(chain.Copy(&address, false, false, true) && chain.Head() != &address);
        auto* a = static_cast<VkPhysicalDeviceBufferDeviceAddressFeatures*>(const_cast<void*>(chain.Head()));
        auto* m = static_cast<VkPhysicalDeviceMaintenance5FeaturesKHR*>(a->pNext);
        auto* b = static_cast<VkPhysicalDevicePipelineBinaryFeaturesKHR*>(m->pNext);
        assert(a->bufferDeviceAddressCaptureReplay == VK_TRUE && m != &maintenance5 && b != &binaries && b->pNext == &tail);
        VkPhysicalDeviceVulkan12Features both{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &tail};
        both.timelineSemaphore = VK_TRUE;
        assert(chain.Copy(&both) && chain.Head() == &both);
        assert(chain.Copy(&both, false, false, true) && chain.Head() != &both);
        both.bufferDeviceAddress = VK_TRUE;
        assert(chain.Copy(&both, false, false, true) && chain.Head() == &both);
    }
    std::puts("feature chain: immutable input, copied prefix, borrowed tail, unknown nodes, cycle, coopmat, ACO: PASS");
}
