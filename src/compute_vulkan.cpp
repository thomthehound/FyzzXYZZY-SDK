// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

#include "fyzzxyzzy/compute.h"
#include "compute_staging_cache.h"
#include "compute_readback_plan.h"
#include "compute_range_hazards.h"
#include "hardware_profile.h"

#include <vulkan/vulkan.h>

#include <array>

#include <cstring>
#include <cstdlib>
#include <exception>
#if defined(FYZZXYZZY_PROFILE_GPU)
#include <cstdio>
#endif
#include <algorithm>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace fyzz::compute {
namespace {

void require(VkResult result, const char* operation) {
    if (result != VK_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed (VkResult " +
                                 std::to_string(static_cast<int>(result)) + ")");
    }
}

VkInstance create_instance() {
    VkApplicationInfo application{};
    application.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    application.pApplicationName = "FyzzXYZZY";
    std::uint32_t runtimeVersion=VK_API_VERSION_1_0;
    require(vkEnumerateInstanceVersion(&runtimeVersion),
            "vkEnumerateInstanceVersion");
    if(runtimeVersion<VK_API_VERSION_1_3)
        throw std::runtime_error("Vulkan compute requires Vulkan 1.3");
    application.apiVersion=std::min(runtimeVersion,VK_API_VERSION_1_4);

    VkInstanceCreateInfo create{};
    create.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    create.pApplicationInfo = &application;
#if defined(FYZZXYZZY_PROFILE_GPU)
    std::uint64_t profile_context_id=hardware_profile::allocate_context_id();
#endif
    VkInstance instance = VK_NULL_HANDLE;
    require(vkCreateInstance(&create, nullptr, &instance), "vkCreateInstance");
    return instance;
}

struct DeviceCandidate {
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    std::uint32_t queue_family = 0;
    DeviceInfo info;
};

std::vector<DeviceCandidate> find_compute_devices(VkInstance instance) {
    std::uint32_t count = 0;
    require(vkEnumeratePhysicalDevices(instance, &count, nullptr),
            "vkEnumeratePhysicalDevices");
    std::vector<VkPhysicalDevice> devices(count);
    if (count > 0) {
        require(vkEnumeratePhysicalDevices(instance, &count, devices.data()),
                "vkEnumeratePhysicalDevices");
    }
    std::vector<DeviceCandidate> result;
    for (VkPhysicalDevice physical : devices) {
        std::uint32_t family_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &family_count, nullptr);
        std::vector<VkQueueFamilyProperties> families(family_count);
        if (family_count > 0) {
            vkGetPhysicalDeviceQueueFamilyProperties(physical, &family_count, families.data());
        }
        for (std::uint32_t i = 0; i < family_count; ++i) {
            if (families[i].queueCount == 0 ||
                !(families[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
                continue;
            }
            VkPhysicalDeviceProperties properties{};
            vkGetPhysicalDeviceProperties(physical, &properties);
            if(properties.apiVersion<VK_API_VERSION_1_3)break;
            VkPhysicalDeviceSynchronization2Features sync{};
            sync.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
            VkPhysicalDeviceFeatures2 required{};
            required.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            required.pNext=&sync;
            vkGetPhysicalDeviceFeatures2(physical,&required);
            if(!sync.synchronization2)break;
            const auto& limits = properties.limits;
            DeviceInfo info;
            info.ordinal = static_cast<std::uint32_t>(result.size());
            info.name = properties.deviceName;
            info.vendor_id = properties.vendorID;
            info.device_id = properties.deviceID;
            info.api_version = properties.apiVersion;
            info.unified_memory =
                properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
            VkPhysicalDeviceMemoryProperties memory{};
            vkGetPhysicalDeviceMemoryProperties(physical, &memory);
            for (std::uint32_t m = 0; m < memory.memoryTypeCount; ++m) {
                const auto flags = memory.memoryTypes[m].propertyFlags;
                if ((flags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                             (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
                    info.supports_gpu_writable_host_visible = true;
                if ((flags & (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) ==
                             (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
                    info.has_device_local_host_visible_memory = true;
                if(info.unified_memory &&
                   (flags & (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                            (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
                    info.supports_shared_frame_input = true;
            }
            // Coarse memory-heap capability only: actual VkBuffer
            // memoryTypeBits are validated by make_buffer at allocation.
            // Device-local host visibility can also come from discrete
            // GPU BAR mappings; neither that nor HOST_COHERENT establishes
            // architectural UMA or shared CPU/GPU cache design.
            info.cache_coherent_unified_memory = false;
            info.max_storage_buffer_range = limits.maxStorageBufferRange;
            info.storage_buffer_offset_alignment = limits.minStorageBufferOffsetAlignment;
            info.max_workgroup_invocations = limits.maxComputeWorkGroupInvocations;
            VkPhysicalDeviceSubgroupProperties subgroup{};
            subgroup.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
            VkPhysicalDeviceSubgroupSizeControlProperties size_properties{};
            size_properties.sType=
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
            subgroup.pNext=&size_properties;
            VkPhysicalDeviceProperties2 queried{};
            queried.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            queried.pNext=&subgroup;
            vkGetPhysicalDeviceProperties2(physical,&queried);
            info.subgroup_size=subgroup.subgroupSize;
            info.min_subgroup_size=subgroup.subgroupSize;
            info.max_subgroup_size=subgroup.subgroupSize;
            info.supports_wave_arithmetic=
                (subgroup.supportedStages&VK_SHADER_STAGE_COMPUTE_BIT)!=0u &&
                (subgroup.supportedOperations&VK_SUBGROUP_FEATURE_ARITHMETIC_BIT)!=0u;
            const bool has_compute_required_size=
                (size_properties.requiredSubgroupSizeStages&VK_SHADER_STAGE_COMPUTE_BIT)!=0u;
            if(has_compute_required_size) {
                info.min_subgroup_size=size_properties.minSubgroupSize;
                info.max_subgroup_size=size_properties.maxSubgroupSize;
            }
            VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures extended{};
            extended.sType=
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES;
            VkPhysicalDeviceSubgroupSizeControlFeatures size_features{};
            size_features.sType=
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
            required.pNext=&extended;
            extended.pNext=&size_features;
            vkGetPhysicalDeviceFeatures2(physical,&required);
            info.supports_int64_shader=required.features.shaderInt64==VK_TRUE;
            info.supports_float64_shader=required.features.shaderFloat64==VK_TRUE;
            info.supports_int64_wave=info.supports_int64_shader &&
                info.supports_wave_arithmetic &&
                extended.shaderSubgroupExtendedTypes==VK_TRUE;
            info.supports_required_subgroup_size=
                size_features.subgroupSizeControl==VK_TRUE &&
                has_compute_required_size && info.min_subgroup_size!=0u &&
                info.min_subgroup_size<=info.max_subgroup_size;
            for (std::size_t j = 0; j < 3; ++j) {
                info.max_workgroup_count[j] = limits.maxComputeWorkGroupCount[j];
                info.max_workgroup_size[j] = limits.maxComputeWorkGroupSize[j];
            }
            result.push_back({physical, i, std::move(info)});
            break;
        }
    }
    return result;
}

void validate_range(VkDeviceSize size, std::size_t offset, std::size_t length) {
    if (offset > size || length > size - offset) {
        throw std::out_of_range("Compute buffer range exceeds allocation");
    }
}

} // namespace

std::vector<DeviceInfo> enumerate_devices(Backend backend) {
    if (backend != Backend::Vulkan) {
        throw std::invalid_argument("Unsupported compute backend");
    }
    VkInstance instance = create_instance();
    try {
        auto candidates = find_compute_devices(instance);
        std::vector<DeviceInfo> result;
        result.reserve(candidates.size());
        for (const auto& candidate : candidates) {
            result.push_back(candidate.info);
        }
        vkDestroyInstance(instance, nullptr);
        return result;
    } catch (...) {
        vkDestroyInstance(instance, nullptr);
        throw;
    }
}

struct Context::Impl {
    struct Buffer {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkDeviceSize bytes = 0;
        MemoryPlacement placement = MemoryPlacement::HostVisible;
        // Transfer-only staging may exceed maxStorageBufferRange, which
        // constrains a bound shader descriptor, not a transfer source.
        bool storage_eligible = true;
        bool cpu_mapped = false;
        void* readback_mapping = nullptr;
#if defined(FYZZXYZZY_PROFILE_GPU)
        VkMemoryPropertyFlags memory_flags=0u;
#endif
        BufferRangeHazards queue_hazards;
        SubmissionId last_reference=0u;
    };
    struct Pipeline {
        VkDescriptorSetLayout descriptors = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        std::uint32_t binding_count = 0;
        std::uint32_t push_bytes = 0;
        std::vector<StorageBufferViewKind> view_kinds;
    };
    // Descriptor sets belong to the existing completed native batch cache.
    // Buffer IDs protect against a destroyed buffer whose Vulkan handle is
    // subsequently recycled for a different allocation.
    struct DescriptorReuse {
        std::vector<VkDescriptorSet> sets;
        std::vector<PipelineId> pipelines;
        std::vector<VkDescriptorBufferInfo> views;
        std::vector<BufferId> buffer_ids;
    };
#if defined(FYZZXYZZY_PROFILE_GPU)
    struct ProfileOp {
        PipelineId pipeline=0;
        std::size_t bytes=0u;
        std::uint32_t x=0u,y=0u,z=0u;
        bool indirect=false;
    };
#endif
    struct Submission {
        VkCommandBuffer commands = VK_NULL_HANDLE;
        VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        VkQueryPool timestamps = VK_NULL_HANDLE;
        bool cacheable_batch = false;
        std::uint32_t descriptor_capacity = 0;
        std::uint32_t set_capacity = 0;
        DescriptorReuse descriptors{};
#if defined(FYZZXYZZY_PROFILE_GPU)
        std::vector<ProfileOp> profile_ops;
        std::uint64_t profile_trace_id=0u;
#endif
    };
    struct CachedBatch {
        VkCommandBuffer commands = VK_NULL_HANDLE;
        VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
        std::uint32_t descriptor_capacity = 0;
        std::uint32_t set_capacity = 0;
        DescriptorReuse descriptors;
    };
    static constexpr std::size_t kMaxCachedBatches = 8;
#if defined(FYZZXYZZY_PROFILE_GPU)
    std::uint64_t profile_context_id=hardware_profile::allocate_context_id();
#endif
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool command_pool = VK_NULL_HANDLE;
    DeviceInfo info;
    std::unordered_map<BufferId, Buffer> buffers;
    std::unordered_map<PipelineId, Pipeline> pipelines;
    std::unordered_map<SubmissionId, Submission> submissions;
    struct RetiredBuffer {
        SubmissionId release_after;
        Buffer buffer;
#if defined(FYZZXYZZY_PROFILE_GPU)
        BufferId profile_id=0u;
#endif
    };
    std::vector<RetiredBuffer> retired_buffers;
    // A fixed-capacity, non-allocating cache. Retirement happens after GPU
    // completion and must never fail from host allocation pressure.
    std::array<CachedBatch, kMaxCachedBatches> cached_batches{};
    std::size_t cached_batch_count = 0;
    struct ReadbackStaging {
        BufferId buffer=0u;
        std::size_t capacity=0u;
    };
    CompletedStagingCache<BufferId> readback_cache_;
    struct PendingReadback {
        BufferId staging=0;
        std::size_t bytes=0;
        std::vector<ReadbackOutput> outputs;
        bool has_views=false,leased=false;
    };
    std::unordered_map<SubmissionId,PendingReadback> pending_readbacks_;
    BufferId next_buffer = 1;
    PipelineId next_pipeline = 1;
    SubmissionId next_submission = 1;
    SubmissionId completed_submission = 0;
    mutable bool device_lost = false;
    VkPhysicalDeviceLimits limits{};
    std::uint32_t timestamp_valid_bits = 0;

    explicit Impl(Backend backend, std::uint32_t ordinal) {
        if (backend != Backend::Vulkan) {
            throw std::invalid_argument("Unsupported compute backend");
        }
        instance = create_instance();
        try {
            auto candidates = find_compute_devices(instance);
            if (ordinal >= candidates.size()) {
                throw std::out_of_range("Requested Vulkan compute device does not exist");
            }
            const auto& selected = candidates[ordinal];
            physical = selected.physical;
            info = selected.info;
            VkPhysicalDeviceProperties properties{};
            vkGetPhysicalDeviceProperties(physical, &properties);
#if defined(FYZZXYZZY_PROFILE_GPU)
            const char* require_hardware =
                std::getenv("FYZZXYZZY_VULKAN_REQUIRE_HARDWARE");
            if (require_hardware && std::strcmp(require_hardware, "1") == 0 &&
                properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU &&
                properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
                throw std::runtime_error(
                    "Vulkan hardware verification requires a physical GPU");
#endif
            limits = properties.limits;
            std::uint32_t family_count = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(physical, &family_count, nullptr);
            std::vector<VkQueueFamilyProperties> families(family_count);
            vkGetPhysicalDeviceQueueFamilyProperties(physical, &family_count, families.data());
            timestamp_valid_bits = families.at(selected.queue_family).timestampValidBits;

            float priority = 1.0f;
            VkDeviceQueueCreateInfo queue_info{};
            queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            queue_info.queueFamilyIndex = selected.queue_family;
            queue_info.queueCount = 1;
            queue_info.pQueuePriorities = &priority;

            VkDeviceCreateInfo create{};
            create.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            create.queueCreateInfoCount = 1;
            create.pQueueCreateInfos = &queue_info;
            // Enabled only when supported; the native 64-bit PhysX stage
            // enforces its own baseline at construction. No dispatch probes.
            VkPhysicalDeviceFeatures enabled{};
            enabled.shaderInt64 = info.supports_int64_shader ? VK_TRUE : VK_FALSE;
            enabled.shaderFloat64 = info.supports_float64_shader ? VK_TRUE : VK_FALSE;
            create.pEnabledFeatures = &enabled;
            VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures extended{};
            if (info.supports_int64_wave) {
                extended.sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES;
                extended.shaderSubgroupExtendedTypes = VK_TRUE;
                create.pNext = &extended;
            }
            VkPhysicalDeviceSubgroupSizeControlFeatures size_control{};
            if (info.supports_required_subgroup_size) {
                size_control.sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
                size_control.subgroupSizeControl = VK_TRUE;
                if (info.supports_int64_wave)
                    extended.pNext = &size_control;
                else
                    create.pNext = &size_control;
            }
            VkPhysicalDeviceSynchronization2Features sync{};
            sync.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
            sync.synchronization2=VK_TRUE;
            sync.pNext=const_cast<void*>(create.pNext);
            create.pNext=&sync;
            require(vkCreateDevice(physical, &create, nullptr, &device), "vkCreateDevice");
            vkGetDeviceQueue(device, selected.queue_family, 0, &queue);

            VkCommandPoolCreateInfo pool{};
            pool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            pool.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT |
                         VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            pool.queueFamilyIndex = selected.queue_family;
            require(vkCreateCommandPool(device, &pool, nullptr, &command_pool),
                    "vkCreateCommandPool");
        } catch (...) {
            cleanup();
            throw;
        }
    }

    void drain_device() noexcept {
        const auto status=vkDeviceWaitIdle(device);
        if(status!=VK_SUCCESS && status!=VK_ERROR_DEVICE_LOST)
            std::terminate();
    }

    void cleanup() noexcept {
        if (device != VK_NULL_HANDLE) {
            drain_device();
            for (const auto& item : submissions) {
                release_submission(item.second);
            }
            submissions.clear();
            // Device execution has completed or the device is lost.
            for (const auto& retired : retired_buffers)
                release_buffer(retired.buffer);
            retired_buffers.clear();
            for (std::size_t i = 0; i < cached_batch_count; ++i) {
                const auto& cache = cached_batches[i];
                if (cache.descriptor_pool != VK_NULL_HANDLE)
                    vkDestroyDescriptorPool(device, cache.descriptor_pool, nullptr);
                if (cache.commands != VK_NULL_HANDLE)
                    vkFreeCommandBuffers(device, command_pool, 1, &cache.commands);
            }
            cached_batch_count = 0;
            for (auto& item : pipelines) {
                destroy_pipeline_handles(item.second);
            }
            pipelines.clear();
            for (auto& item : buffers) {
                release_buffer(item.second);
            }
            buffers.clear();
            if (command_pool != VK_NULL_HANDLE) {
                vkDestroyCommandPool(device, command_pool, nullptr);
                command_pool = VK_NULL_HANDLE;
            }
            vkDestroyDevice(device, nullptr);
            device = VK_NULL_HANDLE;
        }
        if (instance != VK_NULL_HANDLE) {
            vkDestroyInstance(instance, nullptr);
            instance = VK_NULL_HANDLE;
        }
    }

    ~Impl() { cleanup(); }

    void release_submission(const Submission& submission) noexcept {
        if (submission.timestamps != VK_NULL_HANDLE)
            vkDestroyQueryPool(device, submission.timestamps, nullptr);
        if (submission.fence != VK_NULL_HANDLE) {
            vkDestroyFence(device, submission.fence, nullptr);
        }
        if (submission.commands != VK_NULL_HANDLE) {
            vkFreeCommandBuffers(device, command_pool, 1, &submission.commands);
        }
        if (submission.descriptor_pool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(device, submission.descriptor_pool, nullptr);
        }
    }

    void retire_submission(Submission& submission) noexcept {
        // No host allocation, and Vulkan destroy/free APIs return void.
        // This cannot leave a live submission retaining destroyed handles
        // because retirement itself can no longer throw.
        if (submission.timestamps != VK_NULL_HANDLE)
            vkDestroyQueryPool(device, submission.timestamps, nullptr);
        if (submission.fence != VK_NULL_HANDLE)
            vkDestroyFence(device, submission.fence, nullptr);
        if (!submission.cacheable_batch ||
            cached_batch_count >= kMaxCachedBatches) {
            if (submission.commands != VK_NULL_HANDLE)
                vkFreeCommandBuffers(device, command_pool, 1, &submission.commands);
            if (submission.descriptor_pool != VK_NULL_HANDLE)
                vkDestroyDescriptorPool(device, submission.descriptor_pool, nullptr);
            return;
        }
        cached_batches[cached_batch_count++] = {
            submission.commands, submission.descriptor_pool,
            submission.descriptor_capacity, submission.set_capacity,
            std::move(submission.descriptors)};
    }

    SubmissionId enqueue(VkCommandBuffer commands, VkDescriptorPool descriptor_pool) {
        if (next_submission == std::numeric_limits<SubmissionId>::max()) {
            throw std::overflow_error("Compute submission ID range exhausted");
        }
        VkFenceCreateInfo fence_create{};
        fence_create.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VkFence fence = VK_NULL_HANDLE;
        require(vkCreateFence(device, &fence_create, nullptr, &fence), "vkCreateFence");
        const SubmissionId id = next_submission;
        try {
            submissions.emplace(id, Submission{commands, descriptor_pool, fence});
            VkSubmitInfo submit{};
            submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &commands;
            const VkResult status = vkQueueSubmit(queue, 1, &submit, fence);
            if (status != VK_SUCCESS) {
                if(status==VK_ERROR_DEVICE_LOST) {
                    device_lost=true;
                    // A lost-device submission can still own pending resources.
                    drain_device();
                }
                submissions.erase(id);
                require(status, "vkQueueSubmit");
            }
        } catch (...) {
            vkDestroyFence(device, fence, nullptr);
            throw;
        }
        ++next_submission;
        return id;
    }

    void release_retired_through(SubmissionId completed_id) noexcept {
        // The Context uses one ordered Vulkan queue. Completion of N
        // therefore makes every submission <= N safe to release, even if a
        // caller waits on N before earlier submission IDs.
        std::erase_if(retired_buffers,[&](const RetiredBuffer& retired) {
            if(retired.release_after>completed_id)return false;
            release_buffer(retired.buffer);
#if defined(FYZZXYZZY_PROFILE_GPU)
            hardware_profile::buffer_event({
                "vulkan","reclaim",profile_context_id,
                hardware_profile::current_trace_id(),retired.profile_id,
                retired.buffer.bytes,0u});
#endif
            return true;
        });
    }

#if defined(FYZZXYZZY_PROFILE_GPU)
    void report_gpu_profile(SubmissionId id,const Submission& submission) {
        if(submission.profile_ops.empty() ||
           submission.timestamps==VK_NULL_HANDLE)return;
        const std::size_t count=submission.profile_ops.size()+1u;
        std::vector<std::uint64_t> ticks(count);
        const auto result=vkGetQueryPoolResults(
            device,submission.timestamps,0,static_cast<std::uint32_t>(count),
            ticks.size()*sizeof(std::uint64_t),ticks.data(),
            sizeof(std::uint64_t),VK_QUERY_RESULT_64_BIT);
        require(result,"vkGetQueryPoolResults hardware trace");
        const std::uint64_t mask=timestamp_valid_bits==64u
            ?~std::uint64_t{0}
            :((std::uint64_t{1}<<timestamp_valid_bits)-1u);
        for(std::size_t i=0u;i<submission.profile_ops.size();++i) {
            const auto& operation=submission.profile_ops[i];
            const auto elapsed=(ticks[i+1u]-ticks[i])&mask;
            hardware_profile::gpu_event({
                "vulkan",operation.pipeline?"dispatch":"copy",
                profile_context_id,submission.profile_trace_id,
                id,i,operation.pipeline,operation.bytes,
                operation.x,operation.y,operation.z,operation.indirect,
                static_cast<double>(elapsed)*limits.timestampPeriod});
        }
    }
#endif
    void observe_completion(SubmissionId id) noexcept {
        if(id<=completed_submission)return;
        completed_submission=id;
        release_retired_through(id);
    }

    bool submission_complete(SubmissionId id) {
        const auto it = submissions.find(id);
        if (it == submissions.end()) {
            throw std::out_of_range("Unknown compute submission ID");
        }
        if(id<=completed_submission)return true;
        const VkResult status = vkGetFenceStatus(device, it->second.fence);
        if (status == VK_NOT_READY) {
            return false;
        }
        if(status==VK_ERROR_DEVICE_LOST)device_lost=true;
        require(status, "vkGetFenceStatus");
        observe_completion(id);
        return true;
    }

    // Completion and token retirement have independent lifetimes.
    // A completed fence covers every earlier submission on this queue.
    void wait_for_completion(SubmissionId id) {
        if(id<=completed_submission)return;
        const VkFence fence=submissions.at(id).fence;
        {
            FYZZ_PROFILE_SCOPE("compute.fence_wait");
            const VkResult result=vkWaitForFences(
                device,1,&fence,VK_TRUE,UINT64_MAX);
            if(result==VK_ERROR_DEVICE_LOST)device_lost=true;
            require(result,"vkWaitForFences");
        }
        FYZZ_PROFILE_SCOPE("compute.completion_reclaim");
        observe_completion(id);
    }

    void wait_submission(SubmissionId id) {
        auto it = submissions.find(id);
        if (it == submissions.end()) {
            throw std::out_of_range("Unknown compute submission ID");
        }
        wait_for_completion(id);
#if defined(FYZZXYZZY_PROFILE_GPU)
        report_gpu_profile(id,it->second);
#endif
        retire_submission(it->second);
        submissions.erase(it);
        recycle_cancelled_readback(id);
    }

    void wait_submissions(std::span<const SubmissionId> ordered) {
        if(ordered.empty())return;
        SubmissionId previous=0;
        for(const auto id:ordered) {
            if(id<=previous || submissions.find(id)==submissions.end())
                throw std::invalid_argument(
                    "Vulkan GPU retire batch requires live ordered submissions");
            previous=id;
        }
        wait_for_completion(ordered.back());
        FYZZ_PROFILE_SCOPE("compute.retire_submissions");
        // One ordered queue: the newest completed fence covers every
        // earlier source upload and kernel allocation.
        for(const auto id:ordered) {
            auto it=submissions.find(id);
#if defined(FYZZXYZZY_PROFILE_GPU)
            report_gpu_profile(id,it->second);
#endif
            retire_submission(it->second);
            submissions.erase(it);
            recycle_cancelled_readback(id);
        }
    }

    void wait_all() {
        wait_for_completion(next_submission-1u);
        while (!submissions.empty())
            wait_submission(submissions.begin()->first);
    }

    void destroy_pipeline_handles(Pipeline& pipeline) noexcept {
        if (pipeline.pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(device, pipeline.pipeline, nullptr);
            pipeline.pipeline = VK_NULL_HANDLE;
        }
        if (pipeline.layout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(device, pipeline.layout, nullptr);
            pipeline.layout = VK_NULL_HANDLE;
        }
        if (pipeline.descriptors != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(device, pipeline.descriptors, nullptr);
            pipeline.descriptors = VK_NULL_HANDLE;
        }
    }

    Buffer& get(BufferId id) {
        auto it = buffers.find(id);
        if (it == buffers.end()) {
            throw std::out_of_range("Unknown compute buffer ID");
        }
        return it->second;
    }

    const Buffer& get(BufferId id) const {
        auto it = buffers.find(id);
        if (it == buffers.end()) {
            throw std::out_of_range("Unknown compute buffer ID");
        }
        return it->second;
    }

    void release_buffer(const Buffer& resource) const noexcept {
        if (resource.readback_mapping)
            vkUnmapMemory(device, resource.memory);
        if (resource.buffer != VK_NULL_HANDLE) {
            vkDestroyBuffer(device, resource.buffer, nullptr);
        }
        if (resource.memory != VK_NULL_HANDLE) {
            vkFreeMemory(device, resource.memory, nullptr);
        }
    }

    Buffer make_buffer(std::size_t bytes, MemoryPlacement placement,
                       bool storage_eligible = true) const {
        Buffer resource;
        resource.placement = placement;
        resource.storage_eligible = storage_eligible;
        try {
            VkBufferCreateInfo create{};
            create.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            create.size = static_cast<VkDeviceSize>(bytes);
            create.usage = placement == MemoryPlacement::Upload
                ? VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                : storage_eligible
                ? (VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                   VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                   VK_BUFFER_USAGE_TRANSFER_DST_BIT)
                : (VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                   VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            create.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            require(vkCreateBuffer(device, &create, nullptr, &resource.buffer),
                    "vkCreateBuffer");

            VkMemoryRequirements requirements{};
            vkGetBufferMemoryRequirements(device, resource.buffer, &requirements);
            VkPhysicalDeviceMemoryProperties properties{};
            vkGetPhysicalDeviceMemoryProperties(physical, &properties);
            const VkMemoryPropertyFlags required =
                placement == MemoryPlacement::SharedLocal
                    ? (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                    : (placement == MemoryPlacement::HostVisible ||
                       placement == MemoryPlacement::Upload)
                        ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                        : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

            std::uint32_t type_index = properties.memoryTypeCount;
            // HostVisible storage includes CPU-read staging and mapped
            // read/write scene data. Upload and SharedLocal have separate
            // placement contracts.
            const bool prefer_cached=placement==MemoryPlacement::HostVisible;
            for (std::uint32_t pass = 0; pass < 2; ++pass) {
                for (std::uint32_t i = 0; i < properties.memoryTypeCount; ++i) {
                    const VkMemoryPropertyFlags flags = properties.memoryTypes[i].propertyFlags;
                    if ((requirements.memoryTypeBits & (1u << i)) == 0 ||
                        (flags & required) != required) {
                        continue;
                    }
                    if (placement == MemoryPlacement::DeviceLocal &&
                        pass == 0 &&
                        (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0) {
                        continue;
                    }
                    if(prefer_cached && pass==0 &&
                       (flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)==0)
                        continue;
                    type_index = i;
                    break;
                }
                if (type_index != properties.memoryTypeCount) {
                    break;
                }
            }
            if (type_index == properties.memoryTypeCount) {
                throw UnsupportedMemoryPlacement("No compatible Vulkan memory type for GPU buffer placement");
            }

            VkMemoryAllocateInfo allocation{};
            allocation.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            allocation.allocationSize = requirements.size;
            allocation.memoryTypeIndex = type_index;
            require(vkAllocateMemory(device, &allocation, nullptr, &resource.memory),
                    "vkAllocateMemory");
            require(vkBindBufferMemory(device, resource.buffer, resource.memory, 0),
                    "vkBindBufferMemory");
            resource.bytes = bytes;
#if defined(FYZZXYZZY_PROFILE_GPU)
            resource.memory_flags=properties.memoryTypes[type_index].propertyFlags;
#endif
            return resource;
        } catch (...) {
            release_buffer(resource);
            throw;
        }
    }

    BufferId create_buffer(std::size_t bytes, MemoryPlacement placement,
                           bool storage_eligible = true) {
        if(placement==MemoryPlacement::Upload)storage_eligible=false;
        if (!bytes || (storage_eligible && bytes > info.max_storage_buffer_range)) {
            throw std::invalid_argument("Compute buffer size is zero or exceeds device limits");
        }
        // maxStorageBufferRange applies only to descriptors. Internal
        // transfer-only buffers are instead bounded by physical VkBuffer/
        // allocation support (vkCreateBuffer/vkAllocateMemory failures).
        if (static_cast<std::uint64_t>(bytes) != static_cast<VkDeviceSize>(bytes))
            throw std::out_of_range("Vulkan transfer byte count exceeds VkDeviceSize");
        if (next_buffer == std::numeric_limits<BufferId>::max()) {
            throw std::overflow_error("Compute buffer ID range exhausted");
        }
        const auto chosen = placement == MemoryPlacement::Auto
            ? MemoryPlacement::HostVisible : placement;
        const Buffer buffer = make_buffer(bytes, chosen, storage_eligible);
        try {
            const BufferId id = next_buffer;
            buffers.emplace(id, buffer);
            ++next_buffer;
            return id;
        } catch (...) {
            release_buffer(buffer);
            throw;
        }
    }

    void destroy_buffer(BufferId id) {
        if (get(id).cpu_mapped)
            throw std::logic_error("Cannot destroy a mapped Vulkan buffer");
        wait_all();
        const auto it = buffers.find(id);
        if (it == buffers.end()) {
            throw std::out_of_range("Unknown compute buffer ID");
        }
        release_buffer(it->second);
        buffers.erase(it);
    }

    void retire_buffer(BufferId id) {
        const auto it = buffers.find(id);
        if (it == buffers.end())
            throw std::out_of_range("Unknown compute buffer ID");
        if (it->second.cpu_mapped)
            throw std::logic_error("Cannot retire a mapped Vulkan buffer");
        const auto& buffer=it->second;
        if(buffer.last_reference<=completed_submission)
            release_buffer(buffer);
        else {
            // Only native allocation ownership survives handle retirement.
            // No dependency history or unrelated submission is retained.
            Buffer retired{};
            retired.buffer=buffer.buffer;
            retired.memory=buffer.memory;
#if defined(FYZZXYZZY_PROFILE_GPU)
            retired.bytes=buffer.bytes;
#endif
            retired_buffers.push_back({buffer.last_reference,std::move(retired)
#if defined(FYZZXYZZY_PROFILE_GPU)
                ,id
#endif
            });
#if defined(FYZZXYZZY_PROFILE_GPU)
            hardware_profile::buffer_event({
                "vulkan","defer",profile_context_id,
                hardware_profile::current_trace_id(),id,buffer.bytes,0u});
#endif
        }
        buffers.erase(it);
    }

    bool buffer_is_host_visible(BufferId id) const {
        return get(id).placement == MemoryPlacement::HostVisible ||
            get(id).placement == MemoryPlacement::SharedLocal ||
            get(id).placement == MemoryPlacement::Upload;
    }

    void* map_buffer(BufferId id, HostMapAccess access) {
        auto& buffer = get(id);
        if(buffer.placement==MemoryPlacement::Upload && access!=HostMapAccess::Write)
            throw std::invalid_argument("Vulkan upload storage requires write mapping");
        if (buffer.placement != MemoryPlacement::HostVisible &&
            buffer.placement != MemoryPlacement::SharedLocal &&
            buffer.placement != MemoryPlacement::Upload)
            throw std::invalid_argument("Vulkan buffer is not host-visible");
        if (buffer.cpu_mapped)
            throw std::logic_error("Vulkan buffer already CPU mapped");
        void* pointer = nullptr;
        // The existing HostVisible memory selection requires HOST_COHERENT.
        // GPU->CPU visibility still REQUIRES a completed source GPU fence.
        require(vkMapMemory(device, buffer.memory, 0, VK_WHOLE_SIZE, 0, &pointer),
                "vkMapMemory persistent buffer");
        buffer.cpu_mapped = true;
        return pointer;
    }

    void unmap_buffer(BufferId id) {
        auto& buffer = get(id);
        if (!buffer.cpu_mapped)
            throw std::logic_error("Vulkan buffer is not CPU mapped");
        vkUnmapMemory(device, buffer.memory);
        buffer.cpu_mapped = false;
    }

    void map_transfer(const Buffer& buffer, std::size_t offset,
                      void* data, std::size_t bytes, bool upload) const {
        void* mapped = nullptr;
        // Map from offset zero to avoid minMemoryMapAlignment restrictions.
        require(vkMapMemory(device, buffer.memory, 0, VK_WHOLE_SIZE, 0, &mapped),
                "vkMapMemory");
        unsigned char* location = static_cast<unsigned char*>(mapped) + offset;
        if (upload) {
            std::memcpy(location, data, bytes);
        } else {
            std::memcpy(data, location, bytes);
        }
        vkUnmapMemory(device, buffer.memory);
    }

    SubmissionId submit_uploads(const std::vector<UploadSpan>& uploads) {
        if (uploads.empty())
            throw std::invalid_argument("Async Vulkan upload batch cannot be empty");
        std::size_t total = 0;
        // Validate every caller-owned source and GPU destination BEFORE
        // recording GPU work or invalidating any public resource handle.
        for (const auto& upload : uploads) {
            const Buffer& destination = get(upload.destination);
            if(destination.placement==MemoryPlacement::Upload)
                throw std::invalid_argument("Upload storage cannot be a GPU destination");
            validate_range(destination.bytes, upload.destination_offset, upload.bytes);
            if (!upload.data || !upload.bytes ||
                (upload.destination_offset % 4) || (upload.bytes % 4) ||
                upload.bytes > std::numeric_limits<std::size_t>::max() - total)
                throw std::invalid_argument("Invalid Vulkan upload span or staging capacity");
            total += upload.bytes;
        }
        // Prevent post-submit allocation failure during deferred staging
        // ownership transfer. In the single-queue model, the last submitted
        // fence captures the lifetime of this entire upload batch.
        retired_buffers.reserve(retired_buffers.size() + 1);
        // The packed staging buffer is never bound to a shader. It is legal
        // for its aggregate size to exceed maxStorageBufferRange even when
        // every public destination remains within that descriptor limit.
        const BufferId staging_id = create_buffer(total, MemoryPlacement::Upload, false);
        bool submitted = false;
        try {
            const Buffer& staging = get(staging_id);
            void* mapped = nullptr;
            require(vkMapMemory(device, staging.memory, 0, VK_WHOLE_SIZE, 0, &mapped),
                    "vkMapMemory batched upload");
            std::size_t position = 0;
            for (const auto& upload : uploads) {
                std::memcpy(static_cast<unsigned char*>(mapped) + position,
                            upload.data, upload.bytes);
                position += upload.bytes;
            }
            vkUnmapMemory(device, staging.memory);

            std::vector<BatchCommand> copies;
            copies.reserve(uploads.size());
            position = 0;
            for (const auto& upload : uploads) {
                copies.emplace_back(CopyCommand{
                    staging_id, position, upload.destination,
                    upload.destination_offset, upload.bytes});
                position += upload.bytes;
            }
            const SubmissionId id=submit_batch(copies);
            submitted = true;
            // Guaranteed room in retired_buffers. Retires only the public
            // staging ID, not the memory still referenced by the GPU.
            retire_buffer(staging_id);
            return id;
        } catch (...) {
            // If a GPU command was actually enqueued, the staging handle
            // remains live until its fence; never release backing memory.
            if (!submitted)
                release_unused_buffer(staging_id);
            throw;
        }
    }

    SubmissionId submit_upload(BufferId destination_id,std::size_t offset,
                               const void* data,std::size_t bytes) {
        return submit_uploads({{destination_id,offset,data,bytes}});
    }

    void transfer(BufferId id, std::size_t offset, void* data,
                  std::size_t bytes, bool upload) {
        const Buffer& buffer = get(id);
        if(buffer.placement==MemoryPlacement::Upload)
            throw std::invalid_argument("Upload storage requires write mapping");
        validate_range(buffer.bytes, offset, bytes);
        if (bytes == 0) {
            return;
        }
        if (data == nullptr) {
            throw std::invalid_argument("Null compute transfer data");
        }
        if (buffer.placement == MemoryPlacement::HostVisible) {
            wait_for_completion(buffer.last_reference);
            map_transfer(buffer, offset, data, bytes, upload);
            return;
        }
        // Staging uses Vulkan's four-byte buffer-copy alignment.
        if (offset % 4 != 0 || bytes % 4 != 0) {
            throw std::invalid_argument("Device-local transfers require 4-byte alignment");
        }
        if(upload)
            wait_submission(submit_upload(id,offset,data,bytes));
        else {
            const std::array<DownloadSpan,1u> outputs{{
                {id,offset,data,bytes}
            }};
            finish_download_batch(submit_download_batch(outputs),true);
        }
    }

    // Internal staging with no in-flight users or public handles.
    void release_unused_buffer(BufferId id) noexcept {
        const auto it=buffers.find(id);
        release_buffer(it->second);
        buffers.erase(it);
    }
    ReadbackStaging acquire_readback(std::size_t bytes) {
        const auto cached=readback_cache_.acquire(bytes,[this](BufferId id) noexcept {
            release_unused_buffer(id);
        });
        if(cached.capacity)
            return {cached.resource,cached.capacity};
        const auto id=create_buffer(bytes,MemoryPlacement::HostVisible,false);
        try {
            auto& buffer=get(id);
            FYZZ_PROFILE_SCOPE("compute.readback_map");
            require(vkMapMemory(device,buffer.memory,0,VK_WHOLE_SIZE,0,
                                &buffer.readback_mapping),
                    "vkMapMemory GPU readback staging");
        }catch(...) {
            release_unused_buffer(id);
            throw;
        }
        return {id,bytes};
    }
    void recycle_readback(ReadbackStaging staging) noexcept {
        readback_cache_.recycle(staging.buffer,staging.capacity,[this](BufferId id) noexcept {
            release_unused_buffer(id);
        });
    }
    SubmissionId submit_download_batch(
            std::span<const DownloadSpan> downloads,
            std::vector<BatchCommand>* producer = nullptr) {
        if(downloads.empty())
            throw std::invalid_argument("Empty Vulkan GPU readback batch");
        std::size_t bytes=0;
        bool has_views=false;
        for(const auto& item:downloads) {
            const auto& source=get(item.source);
            validate_range(source.bytes,item.source_offset,item.bytes);
            if((item.data!=nullptr)==item.mapped_view || !item.bytes ||
               (item.source_offset&3u) || (item.bytes&3u) ||
               item.bytes>std::numeric_limits<std::size_t>::max()-bytes)
                throw std::invalid_argument("Invalid Vulkan GPU readback span");
            bytes+=item.bytes;
            has_views|=item.mapped_view;
        }
        auto plan=plan_readback(downloads);
        const auto staging=acquire_readback(plan.bytes);
        std::vector<BatchCommand> local;
        auto& batch=producer?*producer:local;
        const auto original=batch.size();
        std::size_t offset=0;
        const auto id=next_submission;
        bool registered=false;
        try {
            batch.reserve(original+plan.copies.size());
            for(const auto& item:plan.copies) {
                batch.emplace_back(CopyCommand{
                    item.source,item.source_offset,staging.buffer,offset,item.bytes});
                offset+=item.bytes;
            }
            registered=pending_readbacks_.emplace(
                id,PendingReadback{staging.buffer,staging.capacity,std::move(plan.outputs),has_views}).second;
            if(!registered)
                throw std::logic_error("Vulkan readback ID already registered");
            submit_batch(batch);
            batch.erase(batch.begin()+original,batch.end());
        } catch(...) {
            batch.erase(batch.begin()+original,batch.end());
            if(registered)pending_readbacks_.erase(id);
            recycle_readback(staging);
            throw;
        }
        return id;
    }

    // A cancelled readback keeps its staging until the submission retires.
    bool cancel_download_batch(SubmissionId id) {
        const auto it=pending_readbacks_.find(id);
        if(it==pending_readbacks_.end())
            throw std::logic_error("Unknown GPU readback batch");
        if(it->second.leased)
            throw std::logic_error("Cannot cancel a leased GPU readback");
        it->second.outputs.clear();
        if(submissions.find(id)!=submissions.end())return true;
        recycle_cancelled_readback(id);
        return false;
    }

    void recycle_cancelled_readback(SubmissionId id) noexcept {
        const auto it=pending_readbacks_.find(id);
        if(it==pending_readbacks_.end() || !it->second.outputs.empty())return;
        const ReadbackStaging staging{it->second.staging,it->second.bytes};
        pending_readbacks_.erase(it);
        recycle_readback(staging);
    }

    void finish_download_batch(SubmissionId id,bool publish,bool borrow=false) {
        const auto it=pending_readbacks_.find(id);
        if(it==pending_readbacks_.end())
            throw std::logic_error("Unknown Vulkan GPU readback batch");
        if(it->second.outputs.empty() || it->second.leased)
            throw std::logic_error("Cancelled or leased GPU readback cannot be finished");
        if(publish && it->second.has_views!=borrow)
            throw std::logic_error("GPU readback publication mode disagrees with its spans");
        if(publish && device_lost)
            throw std::runtime_error("Cannot publish readback from a lost Vulkan device");
        if(submissions.find(id)!=submissions.end())
            wait_submission(id);
        auto& pending=it->second;
        if(publish) {
            FYZZ_PROFILE_SCOPE("compute.readback_publish");
            const auto& buffer=get(pending.staging);
            FYZZ_PROFILE_COUNTER("vulkan.readback_memory_flags",buffer.memory_flags);
            FYZZ_PROFILE_COUNTER("vulkan.readback_cached_capacity_bytes",
                (buffer.memory_flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
                    ?pending.bytes:0u);
            // The private staging mapping lives with its cached allocation.
            FYZZ_PROFILE_SCOPE("compute.readback_copy");
            const auto* mapped=static_cast<const std::uint8_t*>(buffer.readback_mapping);
            for(const auto& item:pending.outputs)
                if(item.data)std::memcpy(item.data,mapped+item.offset,item.bytes);
        }
        if(borrow)pending.leased=true;
        else release_readback(it);
    }

    void release_readback(decltype(pending_readbacks_)::iterator it) noexcept {
        const ReadbackStaging staging{it->second.staging,it->second.bytes};
        pending_readbacks_.erase(it);
        recycle_readback(staging);
    }
    std::span<const std::uint8_t> readback_view(SubmissionId id,std::size_t index) const {
        const auto& pending=pending_readbacks_.at(id);
        const auto& item=pending.outputs.at(index);
        if(!pending.leased || item.data)
            throw std::logic_error("GPU readback span is not a leased view");
        const auto* mapped=static_cast<const std::uint8_t*>(
            get(pending.staging).readback_mapping);
        return {mapped+item.offset,item.bytes};
    }

    void download_batch(std::span<const DownloadSpan> downloads) {
        if(downloads.empty())return;
        for(const auto& item:downloads)
            if(item.mapped_view)
                throw std::invalid_argument("Synchronous readback requires copied destinations");
        finish_download_batch(submit_download_batch(downloads),true);
    }

    const Pipeline& get_pipeline(PipelineId id) const {
        const auto it = pipelines.find(id);
        if (it == pipelines.end()) {
            throw std::out_of_range("Unknown compute pipeline ID");
        }
        return it->second;
    }

    PipelineId create_pipeline(const ComputePipelineDesc& desc) {
        if (desc.shader.format != ShaderFormat::Spirv) {
            throw std::invalid_argument("Vulkan compute pipelines require SPIR-V");
        }
        if (desc.shader.bytes.size() < 20 ||
            (desc.shader.bytes.size() % sizeof(std::uint32_t)) != 0) {
            throw std::invalid_argument("Invalid SPIR-V bytecode size");
        }
        std::vector<std::uint32_t> words(desc.shader.bytes.size() / 4);
        std::memcpy(words.data(), desc.shader.bytes.data(), desc.shader.bytes.size());
        if (words[0] != 0x07230203u) {
            throw std::invalid_argument("Invalid SPIR-V magic");
        }
        if (desc.shader.entry_point.empty() ||
            desc.shader.entry_point.find('\0') != std::string::npos) {
            throw std::invalid_argument("Invalid compute shader entry point");
        }
        if (!desc.storage_buffer_views.empty() &&
            desc.storage_buffer_views.size() != desc.storage_buffer_binding_count)
            throw std::invalid_argument("Vulkan storage view declaration count mismatch");
        for (const auto kind : desc.storage_buffer_views) {
            switch (kind) {
                case StorageBufferViewKind::RawRead:
                case StorageBufferViewKind::RawReadWrite:
                case StorageBufferViewKind::Structured32Read:
                case StorageBufferViewKind::Structured32ReadWrite:
                    break;
                default:
                    throw std::invalid_argument("Unknown Vulkan storage buffer view kind");
            }
        }
        if (desc.storage_buffer_binding_count > limits.maxPerStageDescriptorStorageBuffers ||
            desc.storage_buffer_binding_count > limits.maxDescriptorSetStorageBuffers) {
            throw std::out_of_range("Storage-buffer binding count exceeds device limits");
        }
        if ((desc.push_constant_bytes % 4u) != 0 ||
            desc.push_constant_bytes > limits.maxPushConstantsSize) {
            throw std::out_of_range("Push constant size exceeds device limits or alignment");
        }
        if (next_pipeline == std::numeric_limits<PipelineId>::max()) {
            throw std::overflow_error("Compute pipeline ID range exhausted");
        }

        Pipeline item;
        VkShaderModule shader = VK_NULL_HANDLE;
        try {
            VkShaderModuleCreateInfo shader_create{};
            shader_create.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            shader_create.codeSize = desc.shader.bytes.size();
            shader_create.pCode = words.data();
            require(vkCreateShaderModule(device, &shader_create, nullptr, &shader),
                    "vkCreateShaderModule");

            std::vector<VkDescriptorSetLayoutBinding> slots(
                desc.storage_buffer_binding_count);
            for (std::uint32_t i = 0; i < slots.size(); ++i) {
                slots[i].binding = i;
                slots[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                slots[i].descriptorCount = 1;
                slots[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            }
            VkDescriptorSetLayoutCreateInfo descriptor_create{};
            descriptor_create.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            descriptor_create.bindingCount = static_cast<std::uint32_t>(slots.size());
            descriptor_create.pBindings = slots.data();
            require(vkCreateDescriptorSetLayout(device, &descriptor_create, nullptr,
                                                &item.descriptors),
                    "vkCreateDescriptorSetLayout");

            VkPushConstantRange push_range{};
            push_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            push_range.offset = 0;
            push_range.size = desc.push_constant_bytes;

            VkPipelineLayoutCreateInfo layout_create{};
            layout_create.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            layout_create.setLayoutCount = 1;
            layout_create.pSetLayouts = &item.descriptors;
            layout_create.pushConstantRangeCount = desc.push_constant_bytes ? 1u : 0u;
            layout_create.pPushConstantRanges = desc.push_constant_bytes ? &push_range : nullptr;
            require(vkCreatePipelineLayout(device, &layout_create, nullptr, &item.layout),
                    "vkCreatePipelineLayout");

            VkPipelineShaderStageCreateInfo stage{};
            stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            stage.module = shader;
            stage.pName = desc.shader.entry_point.c_str();
            VkPipelineShaderStageRequiredSubgroupSizeCreateInfo required_size{};
            if (const auto width = desc.required_subgroup_size) {
                // SPIR-V 1.6 can vary subgroup size without the varying-size
                // pipeline flag. Only an explicit required-size stage contract
                // or an older fixed-default shader guarantees physical width.
                const bool fixed_default =
                    width == info.subgroup_size && words[1] < 0x00010600u;
                if ((width & (width-1u)) != 0u ||
                    width < info.min_subgroup_size ||
                    width > info.max_subgroup_size ||
                    (!info.supports_required_subgroup_size && !fixed_default))
                    throw std::invalid_argument(
                        "Required Vulkan subgroup width is unsupported by this device");
                if (info.supports_required_subgroup_size) {
                    required_size.sType =
                        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
                    required_size.requiredSubgroupSize = width;
                    stage.pNext = &required_size;
                }
            }

            VkComputePipelineCreateInfo create{};
            create.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            create.stage = stage;
            create.layout = item.layout;
            require(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &create, nullptr,
                                             &item.pipeline),
                    "vkCreateComputePipelines");
            item.binding_count = desc.storage_buffer_binding_count;
            item.push_bytes = desc.push_constant_bytes;
            item.view_kinds = desc.storage_buffer_views;
            const PipelineId id = next_pipeline;
            pipelines.emplace(id, item);
            ++next_pipeline;
            vkDestroyShaderModule(device, shader, nullptr);
            return id;
        } catch (...) {
            if (shader != VK_NULL_HANDLE) {
                vkDestroyShaderModule(device, shader, nullptr);
            }
            destroy_pipeline_handles(item);
            throw;
        }
    }

    void destroy_pipeline(PipelineId id) {
        auto it=pipelines.find(id);
        if(it==pipelines.end())
            throw std::out_of_range("Unknown compute pipeline ID");
        // A lost device can never complete its old fences. The source
        // stage destructor cannot retry that failed wait while unwinding
        // the frame. Keep the pipeline alive in this Context until its
        // final vkDeviceWaitIdle/vkDestroyDevice cleanup instead.
        if(device_lost)return;
        wait_all();
        destroy_pipeline_handles(it->second);
        pipelines.erase(it);
    }

    void validate_dispatch_shape(const Pipeline& pipeline,
                                 const DispatchCommand& command) const {
        const auto groups=command.groups;
        const std::uint32_t counts[3]={groups.x,groups.y,groups.z};
        for(std::uint32_t i=0u;i<3u;++i)
            if(!counts[i] || counts[i]>info.max_workgroup_count[i])
                throw std::out_of_range("Compute workgroup count exceeds device limits");
        if(command.parameter_bytes().size()!=pipeline.push_bytes)
            throw std::invalid_argument("Push constants do not match pipeline layout");
        if(command.indirect && (groups.x!=1u || groups.y!=1u || groups.z!=1u))
            throw std::invalid_argument("Indirect dispatch cannot specify direct groups");
    }

    SubmissionId dispatch(PipelineId id,DispatchSize groups,
                  const std::vector<BufferBinding>& bindings,
                  const void* push_constants,std::size_t push_bytes) {
        const auto& pipeline=get_pipeline(id);
        if(push_bytes!=pipeline.push_bytes || (push_bytes && !push_constants))
            throw std::invalid_argument("Push constants do not match pipeline layout");
        std::vector<BatchCommand> commands;
        auto& command=commands.emplace_back(DispatchCommand{});
        auto& dispatch=std::get<DispatchCommand>(command);
        dispatch.pipeline=id;
        dispatch.groups=groups;
        dispatch.buffers=bindings;
        if(push_bytes) {
            const auto* first=static_cast<const std::uint8_t*>(push_constants);
            dispatch.push_constants.assign(first,first+push_bytes);
        }
        return submit_batch(commands);
    }

    SubmissionId submit_batch(const std::vector<BatchCommand>& operations,
                              bool profile = false) {
        if(device_lost)
            throw std::runtime_error("Cannot submit work to a lost Vulkan device");
        const bool explicit_profile=profile;
#if defined(FYZZXYZZY_PROFILE_GPU)
        const bool hardware_trace=!profile && timestamp_valid_bits>0u &&
            limits.timestampPeriod>0.0f;
        profile=profile || hardware_trace;
#endif
        if (operations.empty()) {
            throw std::invalid_argument("Compute batch must contain an operation");
        }
        // Upload snapshots are converted into ordinary ordered device
        // copies using one fence-owned transfer resource. The existing
        // RAW/WAW dependency recorder then handles upload-to-dispatch
        // visibility without a separate queue submission.
        const bool has_upload=std::any_of(operations.begin(),operations.end(),
            [](const BatchCommand& op) {
                return std::holds_alternative<UploadCommand>(op);
            });
        if(has_upload) {
            std::size_t total=0;
            for(const auto& op:operations)
                if(const auto* upload=std::get_if<UploadCommand>(&op)) {
                    const auto& destination=get(upload->destination);
                    if(destination.placement==MemoryPlacement::Upload)
                        throw std::invalid_argument("Upload storage cannot be a GPU destination");
                    validate_range(destination.bytes,
                                   upload->destination_offset,upload->bytes.size());
                    if(upload->bytes.empty() || upload->destination_offset%4u ||
                       upload->bytes.size()%4u ||
                       upload->bytes.size()>
                           std::numeric_limits<std::size_t>::max()-total)
                        throw std::invalid_argument("Invalid Vulkan ordered upload");
                    total+=upload->bytes.size();
                }
            retired_buffers.reserve(retired_buffers.size()+1u);
            const BufferId staging_id=create_buffer(
                total,MemoryPlacement::Upload,false);
            bool submitted=false;
            try {
                std::vector<BatchCommand> expanded;
                expanded.reserve(operations.size());
                std::size_t offset=0;
                for(const auto& op:operations) {
                    if(const auto* upload=std::get_if<UploadCommand>(&op)) {
                        expanded.emplace_back(CopyCommand{
                            staging_id,offset,upload->destination,
                            upload->destination_offset,upload->bytes.size()});
                        offset+=upload->bytes.size();
                    }else expanded.push_back(op);
                }
                const Buffer& staging=get(staging_id);
                void* mapped=nullptr;
                require(vkMapMemory(device,staging.memory,0,VK_WHOLE_SIZE,0,&mapped),
                        "vkMapMemory ordered upload batch");
                offset=0;
                for(const auto& op:operations)
                    if(const auto* upload=std::get_if<UploadCommand>(&op)) {
                        std::memcpy(static_cast<std::uint8_t*>(mapped)+offset,
                                    upload->bytes.data(),upload->bytes.size());
                        offset+=upload->bytes.size();
                    }
                vkUnmapMemory(device,staging.memory);
                const auto id=submit_batch(expanded,explicit_profile);
                submitted=true;
                retire_buffer(staging_id);
                return id;
            } catch(...) {
                if(!submitted)release_unused_buffer(staging_id);
                throw;
            }
        }
        // Validate the complete batch before recording any GPU commands.
        // This prevents a malformed later operation from partially executing.
        std::uint64_t dispatch_count = 0;
        std::uint64_t descriptor_count = 0;
        // Preflight descriptors once, before any GPU commands can be
        // recorded. Keep the slot-ordered views for actual recording.
        std::vector<VkDescriptorBufferInfo> validated_dispatches;
        std::vector<BufferId> validated_buffer_ids;
        std::vector<const BufferBinding*> slots;
        std::vector<PipelineId> table_pipelines;
        std::vector<const Pipeline*> table_native_pipelines;
        std::vector<std::size_t> table_offsets;
        std::vector<PreparedDispatch> prepared_dispatches;
        DispatchRangePlans range_plans;
        std::vector<OperationRangeUse> range_scratch;
        std::unordered_map<std::size_t,std::vector<std::size_t>> table_lookup;
        const auto mix_key=[](std::size_t& key,std::size_t value) {
            key^=value+0x9e3779b9u+(key<<6u)+(key>>2u);
        };
        struct PendingBuffer {
            Buffer* buffer;
            std::optional<BufferRangeHazards> hazards;
        };
        // Native descriptors own references even when a phase declares
        // no access through that binding.
        // Range plans refer to dense batch-local resource ordinals.
        std::unordered_map<BufferId,std::size_t> resource_ordinals;
        std::vector<PendingBuffer> referenced;
        const auto reference=[&](BufferId id) -> Buffer& {
            const auto existing=resource_ordinals.find(id);
            if(existing!=resource_ordinals.end())
                return *referenced[existing->second].buffer;
            auto& buffer=get(id);
            resource_ordinals.emplace(id,referenced.size());
            referenced.push_back({&buffer,{}});
            return buffer;
        };
        for (const BatchCommand& operation : operations) {
            if (const auto* copy = std::get_if<CopyCommand>(&operation)) {
                const Buffer& source = reference(copy->source);
                const Buffer& destination = reference(copy->destination);
                if(destination.placement==MemoryPlacement::Upload ||
                   (source.placement==MemoryPlacement::Upload && source.cpu_mapped))
                    throw std::invalid_argument("Invalid Vulkan upload storage copy");
                validate_range(source.bytes, copy->source_offset, copy->bytes);
                validate_range(destination.bytes, copy->destination_offset, copy->bytes);
                // Vulkan permits disjoint copies within one VkBuffer.
                // Overlapping source/destination byte ranges are invalid.
                const bool overlap = copy->source == copy->destination &&
                    copy->source_offset < copy->destination_offset + copy->bytes &&
                    copy->destination_offset < copy->source_offset + copy->bytes;
                if (copy->bytes == 0 || overlap ||
                    (copy->source_offset % 4) != 0 ||
                    (copy->destination_offset % 4) != 0 ||
                    (copy->bytes % 4) != 0) {
                    throw std::invalid_argument("Invalid compute batch buffer copy");
                }
            } else {
                const auto& dispatch = std::get<DispatchCommand>(operation);
                const auto bindings=dispatch.bindings();
                const auto prepared=range_plans.prepare(dispatch,[&]() {
                    // Canonical slot order preserves identity for unordered Vulkan bindings.
                    slots.assign(bindings.size(),nullptr);
                    for(const auto& binding:bindings) {
                        if(binding.slot>=slots.size() || slots[binding.slot])
                            throw std::invalid_argument("Invalid or duplicate compute binding slot");
                        slots[binding.slot]=&binding;
                    }
                    std::size_t key=dispatch.pipeline;
                    mix_key(key,slots.size());
                    for(const auto* binding:slots) {
                        mix_key(key,binding->buffer);
                        mix_key(key,binding->offset);
                        mix_key(key,binding->bytes);
                    }
                    auto& candidates=table_lookup[key];
                    auto table=table_pipelines.size();
                    for(const auto candidate:candidates) {
                        if(table_pipelines[candidate]!=dispatch.pipeline ||
                           table_native_pipelines[candidate]->binding_count!=slots.size())
                            continue;
                        const auto prior=table_offsets[candidate];
                        bool same=true;
                        for(std::size_t slot=0u;slot<slots.size();++slot) {
                            const auto& old=validated_dispatches[prior+slot];
                            const auto& next=*slots[slot];
                            if(validated_buffer_ids[prior+slot]!=next.buffer ||
                               old.offset!=next.offset || old.range!=next.bytes) {
                                same=false;
                                break;
                            }
                        }
                        if(same) {
                            table=candidate;
                            break;
                        }
                    }
                    if(table==table_pipelines.size()) {
                        const auto& pipeline=get_pipeline(dispatch.pipeline);
                        if(slots.size()!=pipeline.binding_count)
                            throw std::invalid_argument("Incorrect number of compute buffer bindings");
                        table_offsets.push_back(validated_dispatches.size());
                        for(const auto* binding:slots) {
                            const auto& buffer=reference(binding->buffer);
                            if(!buffer.storage_eligible)
                                throw std::invalid_argument("Transfer-only Vulkan staging cannot bind as shader storage");
                            validate_range(buffer.bytes,binding->offset,binding->bytes);
                            if(!binding->bytes || binding->bytes>limits.maxStorageBufferRange)
                                throw std::invalid_argument("Invalid compute descriptor range");
                            if(binding->offset%limits.minStorageBufferOffsetAlignment)
                                throw std::invalid_argument("Compute descriptor offset is misaligned");
                            validated_dispatches.push_back({buffer.buffer,binding->offset,binding->bytes});
                            validated_buffer_ids.push_back(binding->buffer);
                        }
                        table_pipelines.push_back(dispatch.pipeline);
                        table_native_pipelines.push_back(&pipeline);
                        candidates.push_back(table);
                        descriptor_count+=pipeline.binding_count;
                    }
                    return table;
                },[&](std::size_t table,std::vector<OperationRangeUse>& ranges) {
                    const auto& pipeline=*table_native_pipelines[table];
                    range_scratch.clear();
                    for(const auto& binding:bindings)
                        validate_binding_access(binding,!pipeline.view_kinds.empty() &&
                            read_only_view(pipeline.view_kinds[binding.slot]));
                    if(dispatch.indirect) {
                        const auto& indirect=*dispatch.indirect;
                        const auto& argument=reference(indirect.buffer);
                        if(!argument.storage_eligible || indirect.offset%4u)
                            throw std::invalid_argument("Invalid Vulkan indirect dispatch arguments");
                        validate_range(argument.bytes,indirect.offset,12u);
                        for(const auto& binding:bindings)
                            if(binding.buffer==indirect.buffer)
                                throw std::invalid_argument("Indirect arguments cannot alias shader bindings");
                    }
                    dispatch.for_each_access([&](const BufferBinding& binding,
                                            BufferAccessExtent extent,BufferAccess access) {
                        if(!pipeline.view_kinds.empty() &&
                           access!=BufferAccess::Read &&
                           access!=BufferAccess::Unspecified) {
                            const auto kind=pipeline.view_kinds[binding.slot];
                            if(kind==StorageBufferViewKind::RawRead ||
                               kind==StorageBufferViewKind::Structured32Read)
                                throw std::invalid_argument("Dispatch access writes read-only view");
                        }
                        const bool reads=access!=BufferAccess::Write;
                        const bool writes=access!=BufferAccess::Read;
                        const VkAccessFlags2 mask=
                            (reads?VK_ACCESS_2_SHADER_STORAGE_READ_BIT:0u) |
                            (writes?VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT:0u);
                        const auto begin=binding.offset+extent.offset;
                        range_scratch.push_back({resource_ordinals.at(binding.buffer),
                            begin,begin+extent.bytes,
                            {VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,mask},writes});
                    });
                    if(dispatch.indirect)
                        range_scratch.push_back({resource_ordinals.at(dispatch.indirect->buffer),
                            dispatch.indirect->offset,dispatch.indirect->offset+12u,
                            {VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                             VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT},false});
                    normalize_operation_ranges(range_scratch,ranges);
                });
                validate_dispatch_shape(*table_native_pipelines[prepared.table],dispatch);
                prepared_dispatches.push_back(prepared);
                ++dispatch_count;
            }
        }
        if (dispatch_count > std::numeric_limits<std::uint32_t>::max() ||
            descriptor_count > std::numeric_limits<std::uint32_t>::max()) {
            throw std::out_of_range("Compute batch descriptor capacity exceeded");
        }

        const auto set_count=table_pipelines.size();
#if defined(FYZZXYZZY_PROFILE_GPU)
        if(hardware_trace) {
            FYZZ_PROFILE_COUNTER("vulkan.descriptor_tables",set_count);
            FYZZ_PROFILE_COUNTER("vulkan.descriptor_table_reuses",dispatch_count-set_count);
            FYZZ_PROFILE_COUNTER("vulkan.descriptor_slots",descriptor_count);
            FYZZ_PROFILE_COUNTER("vulkan.range_plans",range_plans.size());
            FYZZ_PROFILE_COUNTER("vulkan.range_plan_reuses",dispatch_count-range_plans.size());
        }
#endif
        VkDescriptorPool pool = VK_NULL_HANDLE;
        VkCommandBuffer commands = VK_NULL_HANDLE;
        VkQueryPool timestamps = VK_NULL_HANDLE;
        std::uint32_t descriptor_capacity = 0;
        std::uint32_t set_capacity = 0;
        DescriptorReuse descriptor_reuse;
        bool reuse_sets=false;
        try {
            // Completed PhysX source stages can have distinct pipeline
            // sequences. Prefer the native batch with matching descriptors,
            // rather than resetting another stage's valid cached sets.
            // The existing eight-entry completion cache remains the owner.
            auto matching_batch=[&](const CachedBatch& cached) {
                if(dispatch_count==0)
                    return cached.descriptors.pipelines.empty();
                if(cached.descriptor_pool==VK_NULL_HANDLE ||
                   cached.descriptor_capacity<descriptor_count ||
                   cached.set_capacity<set_count ||
                   cached.descriptors.sets.size()!=set_count)
                    return false;
                return cached.descriptors.pipelines==table_pipelines;
            };
            std::size_t cached_index=cached_batch_count;
            for(std::size_t i=cached_batch_count;i>0;--i)
                if(matching_batch(cached_batches[i-1u])) {
                    cached_index=i-1u;
                    break;
                }
            // Preserve completed, reusable native descriptor sets while
            // capacity remains. Once full, recycle the newest entry rather
            // than grow the existing bounded cache.
            if(cached_index==cached_batch_count &&
               cached_batch_count==kMaxCachedBatches)
                cached_index=cached_batch_count-1u;
            if(cached_index<cached_batch_count) {
                CachedBatch cached=std::move(cached_batches[cached_index]);
                const auto last=--cached_batch_count;
                if(cached_index!=last)
                    cached_batches[cached_index]=std::move(cached_batches[last]);
                cached_batches[last]={};
                pool=cached.descriptor_pool;
                commands=cached.commands;
                descriptor_capacity=cached.descriptor_capacity;
                set_capacity=cached.set_capacity;
                descriptor_reuse=std::move(cached.descriptors);
            }
            if (dispatch_count != 0) {
                if (pool == VK_NULL_HANDLE ||
                    descriptor_capacity < descriptor_count ||
                    set_capacity < set_count) {
                    if (pool != VK_NULL_HANDLE)
                        vkDestroyDescriptorPool(device, pool, nullptr);
                    pool = VK_NULL_HANDLE;
                    descriptor_reuse={};
                    VkDescriptorPoolSize pool_size{};
                    pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    pool_size.descriptorCount = static_cast<std::uint32_t>(
                        std::max<std::uint64_t>(1, descriptor_count));
                    VkDescriptorPoolCreateInfo create{};
                    create.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
                    create.maxSets = static_cast<std::uint32_t>(set_count);
                    create.poolSizeCount = 1;
                    create.pPoolSizes = &pool_size;
                    require(vkCreateDescriptorPool(device, &create, nullptr, &pool),
                            "vkCreateDescriptorPool");
                    descriptor_capacity = pool_size.descriptorCount;
                    set_capacity = create.maxSets;
                    FYZZ_PROFILE_COUNTER("vulkan.descriptor_pool_creations",1u);
                    FYZZ_PROFILE_COUNTER("vulkan.descriptor_pool_created_slots",descriptor_capacity);
                } else {
                    reuse_sets=descriptor_reuse.sets.size()==set_count &&
                        descriptor_reuse.pipelines==table_pipelines;
                    if(!reuse_sets) {
                        require(vkResetDescriptorPool(device, pool, 0),
                                "vkResetDescriptorPool");
                        FYZZ_PROFILE_COUNTER("vulkan.descriptor_pool_resets",1u);
                        descriptor_reuse={};
                    }
                }
            }
            if (commands != VK_NULL_HANDLE) {
                require(vkResetCommandBuffer(commands, 0), "vkResetCommandBuffer");
            } else {
                VkCommandBufferAllocateInfo allocate{};
                allocate.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
                allocate.commandPool = command_pool;
                allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
                allocate.commandBufferCount = 1;
                require(vkAllocateCommandBuffers(device, &allocate, &commands),
                        "vkAllocateCommandBuffers");
            }

            // Allocate one immutable set per distinct physical binding table
            // in this batch. All dispatches sharing that table bind the same set.
            auto& descriptor_sets=descriptor_reuse.sets;
            if (dispatch_count != 0) {
                if(!reuse_sets) {
                    std::vector<VkDescriptorSetLayout> layouts;
                    layouts.reserve(set_count);
                    for(const auto* pipeline:table_native_pipelines)
                        layouts.push_back(pipeline->descriptors);
                    descriptor_reuse.pipelines=table_pipelines;
                    descriptor_sets.resize(layouts.size(),VK_NULL_HANDLE);
                    VkDescriptorSetAllocateInfo allocate{};
                    allocate.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
                    allocate.descriptorPool=pool;
                    allocate.descriptorSetCount=static_cast<std::uint32_t>(layouts.size());
                    allocate.pSetLayouts=layouts.data();
                    require(vkAllocateDescriptorSets(device,&allocate,descriptor_sets.data()),
                            "vkAllocateDescriptorSets");
                    FYZZ_PROFILE_COUNTER("vulkan.descriptor_sets_allocated",set_count);
                }
                // A completed set keeps its own binding identity. Only
                // rewrite slots whose original buffer ID or native view
                // changed; the remaining sets stay valid and untouched.
                const bool have_cached_views=reuse_sets &&
                    descriptor_reuse.views.size()==validated_dispatches.size() &&
                    descriptor_reuse.buffer_ids.size()==validated_buffer_ids.size();
                std::vector<VkWriteDescriptorSet> writes;
                for(std::size_t table=0u;table<set_count;++table) {
                    const auto descriptor_offset=table_offsets[table];
                    const auto count=table_native_pipelines[table]->binding_count;
                    for(std::uint32_t slot=0;slot<count;++slot) {
                        const auto index=descriptor_offset+slot;
                        const auto& next=validated_dispatches[index];
                        if(have_cached_views) {
                            const auto& old=descriptor_reuse.views[index];
                            if(descriptor_reuse.buffer_ids[index]==validated_buffer_ids[index] &&
                               old.buffer==next.buffer && old.offset==next.offset &&
                               old.range==next.range)
                                continue;
                        }
                        VkWriteDescriptorSet write{};
                        write.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                        write.dstSet=descriptor_sets[table];
                        write.dstBinding=slot;
                        write.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                        write.descriptorCount=1;
                        write.pBufferInfo=&next;
                        writes.push_back(write);
                    }
                }
                FYZZ_PROFILE_COUNTER("vulkan.descriptor_pool_capacity",descriptor_capacity);
                FYZZ_PROFILE_COUNTER("vulkan.descriptor_writes",writes.size());
                if(!writes.empty())
                    vkUpdateDescriptorSets(device,
                        static_cast<std::uint32_t>(writes.size()),
                        writes.data(),0,nullptr);
                descriptor_reuse.views=std::move(validated_dispatches);
                descriptor_reuse.buffer_ids=std::move(validated_buffer_ids);
            }

            VkCommandBufferBeginInfo begin{};
            begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            require(vkBeginCommandBuffer(commands, &begin), "vkBeginCommandBuffer");
            if (profile) {
                VkQueryPoolCreateInfo query{};
                query.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
                query.queryType = VK_QUERY_TYPE_TIMESTAMP;
                query.queryCount = 2;
#if defined(FYZZXYZZY_PROFILE_GPU)
                if(hardware_trace) {
                    if(operations.size()>=std::numeric_limits<std::uint32_t>::max())
                        throw std::out_of_range("Hardware trace query count exceeds 32-bit range");
                    query.queryCount=static_cast<std::uint32_t>(operations.size()+1u);
                }
#endif
                require(vkCreateQueryPool(device, &query, nullptr, &timestamps),
                        "vkCreateQueryPool");
                vkCmdResetQueryPool(commands, timestamps, 0, query.queryCount);
                vkCmdWriteTimestamp(commands, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, timestamps, 0);
            }

            std::vector<OperationRangeUse> operation_uses,normalized_uses;
            std::vector<VkBufferMemoryBarrier2> barriers;
            std::vector<VkBufferCopy> copy_regions;
            VkPipeline bound_pipeline=VK_NULL_HANDLE;
            VkDescriptorSet bound_set=VK_NULL_HANDLE;
            std::size_t dispatch_index=0;
            const auto append_barrier=[&](VkBuffer buffer,std::size_t begin,
                                          std::size_t end,RangeAccessScope source,
                                          RangeAccessScope target) {
                if(!barriers.empty()) {
                    auto& prior=barriers.back();
                    if(prior.buffer==buffer && prior.offset+prior.size==begin &&
                       prior.srcStageMask==source.stages &&
                       prior.srcAccessMask==source.access &&
                       prior.dstStageMask==target.stages &&
                       prior.dstAccessMask==target.access) {
                        prior.size+=end-begin;
                        return;
                    }
                }
                VkBufferMemoryBarrier2 barrier{};
                barrier.sType=VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
                barrier.srcStageMask=source.stages;
                barrier.srcAccessMask=source.access;
                barrier.dstStageMask=target.stages;
                barrier.dstAccessMask=target.access;
                barrier.srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
                barrier.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
                barrier.buffer=buffer;
                barrier.offset=begin;
                barrier.size=end-begin;
                barriers.push_back(barrier);
            };
            std::size_t barrier_calls=0u,buffer_barriers=0u;
            const auto emit_barriers=[&]() {
                if(barriers.empty())return;
                VkDependencyInfo dependency{};
                dependency.sType=VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                dependency.bufferMemoryBarrierCount=
                    static_cast<std::uint32_t>(barriers.size());
                dependency.pBufferMemoryBarriers=barriers.data();
                vkCmdPipelineBarrier2(commands,&dependency);
                ++barrier_calls;
                buffer_barriers+=barriers.size();
                barriers.clear();
            };
            const auto before_operation=[&](std::span<const OperationRangeUse> uses) {
                for(const auto& use:uses) {
                    auto& pending=referenced[use.buffer];
                    const auto& buffer=*pending.buffer;
                    if(buffer.placement==MemoryPlacement::Upload)continue;
                    if(!pending.hazards)pending.hazards.emplace(buffer.queue_hazards);
                    const bool mappable=buffer.placement==MemoryPlacement::HostVisible ||
                                        buffer.placement==MemoryPlacement::SharedLocal;
                    pending.hazards->use(use.begin,use.end,use.scope,use.writes,
                        [&](std::size_t begin,std::size_t end,
                            RangeAccessScope source,RangeAccessScope target) {
                            append_barrier(buffer.buffer,begin,end,source,target);
                        },mappable);
                }
                emit_barriers();
            };

#if defined(FYZZXYZZY_PROFILE_GPU)
            std::uint32_t hardware_query_index=1u;
#endif
            for(std::size_t operation_index=0u;
                operation_index<operations.size();++operation_index) {
                const auto& operation=operations[operation_index];
                operation_uses.clear();
                if (const auto* copy = std::get_if<CopyCommand>(&operation)) {
                    VkBufferCopy region{};
                    region.srcOffset=copy->source_offset;
                    region.dstOffset=copy->destination_offset;
                    region.size=copy->bytes;
                    copy_regions.clear();
                    copy_regions.push_back(region);
                    // Disjoint monotonic copies between the same resources
                    // share one dependency and one native transfer command.
                    // Self-copies and overlapping destinations retain order.
                    bool combine=copy->source!=copy->destination;
#if defined(FYZZXYZZY_PROFILE_GPU)
                    combine=combine && !hardware_trace;
#endif
                    while(combine && operation_index+1u<operations.size() &&
                          copy_regions.size()<std::numeric_limits<std::uint32_t>::max()) {
                        const auto* next=std::get_if<CopyCommand>(
                            &operations[operation_index+1u]);
                        if(!next || next->source!=copy->source ||
                           next->destination!=copy->destination)break;
                        auto& previous=copy_regions.back();
                        const auto source_end=previous.srcOffset+previous.size;
                        const auto destination_end=previous.dstOffset+previous.size;
                        if(next->source_offset<source_end ||
                           next->destination_offset<destination_end)break;
                        if(next->source_offset==source_end &&
                           next->destination_offset==destination_end)
                            previous.size+=next->bytes;
                        else copy_regions.push_back({
                            next->source_offset,next->destination_offset,next->bytes});
                        ++operation_index;
                    }
                    const auto source=resource_ordinals.at(copy->source);
                    const auto destination=resource_ordinals.at(copy->destination);
                    for(const auto& part:copy_regions) {
                        operation_uses.push_back({source,
                            static_cast<std::size_t>(part.srcOffset),
                            static_cast<std::size_t>(part.srcOffset+part.size),
                            {VK_PIPELINE_STAGE_2_COPY_BIT,
                             VK_ACCESS_2_TRANSFER_READ_BIT},false});
                        operation_uses.push_back({destination,
                            static_cast<std::size_t>(part.dstOffset),
                            static_cast<std::size_t>(part.dstOffset+part.size),
                            {VK_PIPELINE_STAGE_2_COPY_BIT,
                             VK_ACCESS_2_TRANSFER_WRITE_BIT},true});
                    }
                    normalize_operation_ranges(operation_uses,normalized_uses);
                    before_operation(normalized_uses);
                    vkCmdCopyBuffer(commands,referenced[source].buffer->buffer,
                                    referenced[destination].buffer->buffer,
                                    static_cast<std::uint32_t>(copy_regions.size()),
                                    copy_regions.data());
#if defined(FYZZXYZZY_PROFILE_GPU)
                    if(hardware_trace)
                        vkCmdWriteTimestamp(commands,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                            timestamps,hardware_query_index++);
#endif
                    continue;
                }

                const auto& dispatch = std::get<DispatchCommand>(operation);
                const auto prepared=prepared_dispatches[dispatch_index++];
                const auto table=prepared.table;
                const auto& pipeline=*table_native_pipelines[table];
                before_operation(range_plans.ranges(prepared.range_plan));
                const VkDescriptorSet descriptor_set=descriptor_sets[table];

                if(bound_pipeline!=pipeline.pipeline) {
                    vkCmdBindPipeline(commands,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline.pipeline);
                    bound_pipeline=pipeline.pipeline;
                    bound_set=VK_NULL_HANDLE;
                }
                if(bound_set!=descriptor_set) {
                    vkCmdBindDescriptorSets(commands,VK_PIPELINE_BIND_POINT_COMPUTE,
                        pipeline.layout,0,1,&descriptor_set,0,nullptr);
                    bound_set=descriptor_set;
                }
                const auto parameters=dispatch.parameter_bytes();
                if(!parameters.empty()) {
                    vkCmdPushConstants(commands,pipeline.layout,
                                       VK_SHADER_STAGE_COMPUTE_BIT,0,
                                       static_cast<std::uint32_t>(parameters.size()),
                                       parameters.data());
                }
                if(dispatch.indirect)
                    vkCmdDispatchIndirect(commands,
                        referenced[resource_ordinals.at(dispatch.indirect->buffer)].buffer->buffer,
                        static_cast<VkDeviceSize>(dispatch.indirect->offset));
                else
                    vkCmdDispatch(commands, dispatch.groups.x, dispatch.groups.y,
                                  dispatch.groups.z);
#if defined(FYZZXYZZY_PROFILE_GPU)
                if(hardware_trace)
                    vkCmdWriteTimestamp(commands,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                        timestamps,hardware_query_index++);
#endif
            }

            // Only written mappable ranges require a device-to-host
            // dependency. Device-local writes retain their GPU scopes.
            for(auto& pending:referenced) {
                const auto& buffer=*pending.buffer;
                if(!pending.hazards ||
                   (buffer.placement!=MemoryPlacement::HostVisible &&
                    buffer.placement!=MemoryPlacement::SharedLocal))continue;
                pending.hazards->publish_host_writes(
                    [&](std::size_t begin,std::size_t end,RangeAccessScope writer) {
                        writer.access&=VK_ACCESS_2_TRANSFER_WRITE_BIT |
                            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                        append_barrier(buffer.buffer,begin,end,writer,
                            {VK_PIPELINE_STAGE_2_HOST_BIT,VK_ACCESS_2_HOST_READ_BIT});
                    });
            }
            emit_barriers();
#if defined(FYZZXYZZY_PROFILE_GPU)
            if(hardware_trace) {
                FYZZ_PROFILE_COUNTER("vulkan.barrier_calls",barrier_calls);
                FYZZ_PROFILE_COUNTER("vulkan.buffer_barriers",buffer_barriers);
            }
#endif
            if (timestamps != VK_NULL_HANDLE) {
#if defined(FYZZXYZZY_PROFILE_GPU)
                if(!hardware_trace)
#endif
                vkCmdWriteTimestamp(commands, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timestamps, 1);
            }
            require(vkEndCommandBuffer(commands), "vkEndCommandBuffer");
#if defined(FYZZXYZZY_PROFILE_GPU)
            std::vector<ProfileOp> recorded_ops;
            if(hardware_trace) {
                recorded_ops.reserve(operations.size());
                for(const auto& operation:operations) {
                    if(const auto* copy=std::get_if<CopyCommand>(&operation))
                        recorded_ops.push_back({0u,copy->bytes,0u,0u,0u,false});
                    else {
                        const auto& dispatch=std::get<DispatchCommand>(operation);
                        recorded_ops.push_back({
                            dispatch.pipeline,0u,dispatch.groups.x,dispatch.groups.y,
                            dispatch.groups.z,dispatch.indirect.has_value()});
                    }
                }
            }
#endif
            const SubmissionId id = enqueue(commands, pool);
            // Commit recorded queue dependencies without allocation.
            for(auto& pending:referenced) {
                pending.buffer->last_reference=id;
                if(pending.hazards)
                    std::swap(pending.buffer->queue_hazards,*pending.hazards);
            }
            auto& submitted = submissions.at(id);
            submitted.timestamps = timestamps;
#if defined(FYZZXYZZY_PROFILE_GPU)
            if(hardware_trace) {
                submitted.profile_trace_id=hardware_profile::current_trace_id();
                submitted.profile_ops=std::move(recorded_ops);
            }
#endif
            submitted.cacheable_batch = true;
            submitted.descriptor_capacity = descriptor_capacity;
            submitted.set_capacity = set_capacity;
            submitted.descriptors=std::move(descriptor_reuse);
            return id;
        } catch (...) {
            if (timestamps != VK_NULL_HANDLE)
                vkDestroyQueryPool(device, timestamps, nullptr);
            if (commands != VK_NULL_HANDLE) {
                vkFreeCommandBuffers(device, command_pool, 1, &commands);
            }
            if (pool != VK_NULL_HANDLE) {
                vkDestroyDescriptorPool(device, pool, nullptr);
            }
            throw;
        }
    }


    std::optional<double> profile_batch_gpu_nanoseconds(
        const std::vector<BatchCommand>& operations) {
        if (timestamp_valid_bits == 0 || limits.timestampPeriod <= 0.0f)
            return std::nullopt;
        const auto id = submit_batch(operations, true);
        auto it = submissions.find(id);
        wait_for_completion(id);
        std::uint64_t ticks[2]{};
        const VkResult result = vkGetQueryPoolResults(
            device, it->second.timestamps, 0, 2, sizeof(ticks),
            ticks, sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        if (result != VK_SUCCESS) {
            retire_submission(it->second);
            submissions.erase(it);
            require(result, "vkGetQueryPoolResults");
        }
        const auto mask = timestamp_valid_bits == 64 ? ~std::uint64_t{0} :
                          ((std::uint64_t{1} << timestamp_valid_bits) - 1);
        const std::uint64_t delta = (ticks[1] - ticks[0]) & mask;
        retire_submission(it->second);
        submissions.erase(it);
        return static_cast<double>(delta) * limits.timestampPeriod;
    }

    SubmissionId copy(BufferId source_id, std::size_t source_offset,
                      BufferId destination_id, std::size_t destination_offset,
                      std::size_t bytes, bool allow_empty = false) {
        const Buffer& source = get(source_id);
        const Buffer& destination = get(destination_id);
        validate_range(source.bytes, source_offset, bytes);
        validate_range(destination.bytes, destination_offset, bytes);
        if (bytes == 0) {
            if (allow_empty) {
                return 0;
            }
            throw std::invalid_argument("Asynchronous compute copy cannot be empty");
        }
        if (source_id == destination_id &&
            source_offset < destination_offset + bytes &&
            destination_offset < source_offset + bytes)
            throw std::invalid_argument(
                "Overlapping GPU buffer copy source and destination");
        return submit_batch({CopyCommand{
            source_id,source_offset,destination_id,destination_offset,bytes}});
    }
};

Context::Context(Backend backend, std::uint32_t device_ordinal)
    : impl_(std::make_unique<Impl>(backend, device_ordinal)) {}

Context::~Context() = default;
Context::Context(Context&&) noexcept = default;
Context& Context::operator=(Context&&) noexcept = default;

const DeviceInfo& Context::device_info() const { return impl_->info; }

BufferId Context::create_buffer(std::size_t bytes, MemoryPlacement placement) {
    const auto id=impl_->create_buffer(bytes, placement);
#if defined(FYZZXYZZY_PROFILE_GPU)
    hardware_profile::buffer_event({
        "vulkan","create",impl_->profile_context_id,
        hardware_profile::current_trace_id(),id,bytes,unsigned(placement)});
#endif
    return id;
}

void Context::destroy_buffer(BufferId id) {
#if defined(FYZZXYZZY_PROFILE_GPU)
    const auto bytes=impl_->get(id).bytes;
#endif
    impl_->destroy_buffer(id);
#if defined(FYZZXYZZY_PROFILE_GPU)
    hardware_profile::buffer_event({
        "vulkan","destroy",impl_->profile_context_id,
        hardware_profile::current_trace_id(),id,bytes,0u});
#endif
}
void Context::retire_buffer(BufferId id) {
#if defined(FYZZXYZZY_PROFILE_GPU)
    const auto bytes=impl_->get(id).bytes;
#endif
    impl_->retire_buffer(id);
#if defined(FYZZXYZZY_PROFILE_GPU)
    hardware_profile::buffer_event({
        "vulkan","retire",impl_->profile_context_id,
        hardware_profile::current_trace_id(),id,bytes,0u});
#endif
}
bool Context::buffer_is_host_visible(BufferId id) const {
    return impl_->buffer_is_host_visible(id);
}
bool Context::buffer_in_use(BufferId id) const {
    const auto last=impl_->get(id).last_reference;
    return last>impl_->completed_submission && !impl_->submission_complete(last);
}
void* Context::map_buffer(BufferId id, HostMapAccess access) {
    return impl_->map_buffer(id, access);
}
void Context::unmap_buffer(BufferId id) { impl_->unmap_buffer(id); }

void Context::upload(BufferId id, std::size_t offset, const void* data, std::size_t bytes) {
    impl_->transfer(id, offset, const_cast<void*>(data), bytes, true);
}

SubmissionId Context::submit_upload_buffer(BufferId id, std::size_t offset,
                                           const void* data, std::size_t bytes) {
    return impl_->submit_upload(id, offset, data, bytes);
}

SubmissionId Context::submit_upload_batch(const std::vector<UploadSpan>& uploads) {
    return impl_->submit_uploads(uploads);
}

void Context::download(BufferId id, std::size_t offset, void* data, std::size_t bytes) const {
    impl_->transfer(id, offset, data, bytes, false);
}

SubmissionId Context::submit_download_batch(
        std::span<const DownloadSpan> downloads) {
    return impl_->submit_download_batch(downloads);
}
SubmissionId Context::submit_batch_with_readback(
        std::vector<BatchCommand>& commands,
        std::span<const DownloadSpan> downloads) {
    return impl_->submit_download_batch(downloads,&commands);
}
void Context::finish_download_batch(SubmissionId id,bool publish) {
    impl_->finish_download_batch(id,publish);
}
Context::ReadbackLease Context::acquire_download_batch(SubmissionId id) {
    impl_->finish_download_batch(id,true,true);
    return ReadbackLease(impl_.get(),id);
}
Context::ReadbackLease::~ReadbackLease() {
    if(impl_)impl_->release_readback(impl_->pending_readbacks_.find(id_));
}
std::span<const std::uint8_t> Context::ReadbackLease::view(std::size_t index) const {
    if(!impl_)throw std::logic_error("GPU readback lease has been moved");
    return impl_->readback_view(id_,index);
}
bool Context::cancel_download_batch(SubmissionId id) {
    return impl_->cancel_download_batch(id);
}
void Context::download_batch(std::span<const DownloadSpan> downloads) const {
    impl_->download_batch(downloads);
}

void Context::copy_buffer(BufferId source, std::size_t source_offset,
                          BufferId destination, std::size_t destination_offset,
                          std::size_t bytes) {
    const SubmissionId id = impl_->copy(source, source_offset,
                                        destination, destination_offset, bytes, true);
    if (id != 0) {
        impl_->wait_submission(id);
    }
}

SubmissionId Context::submit_copy_buffer(BufferId source, std::size_t source_offset,
                                         BufferId destination, std::size_t destination_offset,
                                         std::size_t bytes) {
    return impl_->copy(source, source_offset, destination, destination_offset, bytes);
}

PipelineId Context::create_compute_pipeline(const ComputePipelineDesc& description) {
    return impl_->create_pipeline(description);
}
#if defined(FYZZXYZZY_PROFILE_GPU)
void Context::set_pipeline_profile_label(PipelineId id,const char* label) const noexcept {
    hardware_profile::pipeline_event({
        "vulkan",label,impl_->profile_context_id,id});
}
#endif

void Context::destroy_compute_pipeline(PipelineId id) { impl_->destroy_pipeline(id); }

void Context::dispatch(PipelineId pipeline, DispatchSize groups,
                       const std::vector<BufferBinding>& buffers,
                       const void* push_constants, std::size_t push_constant_bytes) {
    impl_->wait_submission(
        impl_->dispatch(pipeline, groups, buffers, push_constants, push_constant_bytes));
}

SubmissionId Context::submit_dispatch(PipelineId pipeline, DispatchSize groups,
                                      const std::vector<BufferBinding>& buffers,
                                      const void* push_constants, std::size_t push_constant_bytes) {
    return impl_->dispatch(pipeline, groups, buffers, push_constants, push_constant_bytes);
}

bool Context::submission_complete(SubmissionId id) const {
    return impl_->submission_complete(id);
}

void Context::wait_submission(SubmissionId id) { impl_->wait_submission(id); }
void Context::wait_submissions(std::span<const SubmissionId> ordered) {
    impl_->wait_submissions(ordered);
}

SubmissionId Context::submit_batch(const std::vector<BatchCommand>& commands) {
    return impl_->submit_batch(commands);
}

std::optional<double> Context::profile_batch_gpu_nanoseconds(
    const std::vector<BatchCommand>& commands) {
    return impl_->profile_batch_gpu_nanoseconds(commands);
}

void Context::execute_batch(const std::vector<BatchCommand>& commands) {
    impl_->wait_submission(impl_->submit_batch(commands));
}

void Context::wait_all() { impl_->wait_all(); }

} // namespace fyzz::compute
