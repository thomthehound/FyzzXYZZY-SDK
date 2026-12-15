// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "native/scene.h"
#include "physx_gpu/source_sc_contact_history_native.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace fyzz::physx_gpu {

// Select the GPU-owned PCM subset of Sc's resident manager order. The
// output schedule begins with its exact extent, followed by stable handles.
// The indirect resource holds PCM and contact journal launch dimensions.
class SourcePcmRefreshNativeStage final {
public:
    SourcePcmRefreshNativeStage(compute::Context& context,compute::ShaderBinary shader)
        : context_(context) {
        const auto& device=context.device_info();
        if(device.max_workgroup_invocations<128u ||
           device.max_workgroup_size[0]<128u || !device.max_workgroup_count[0])
            throw std::runtime_error("Source PCM refresh workgroup unavailable");
        alignment_=static_cast<std::size_t>(std::max<std::uint64_t>(
            4u,device.storage_buffer_offset_alignment));
        max_view_=device.max_storage_buffer_range;
        compute::ComputePipelineDesc desc{};
        desc.shader=std::move(shader);
        desc.storage_buffer_binding_count=7u;
        desc.storage_buffer_views.assign(7u,compute::StorageBufferViewKind::RawReadWrite);
        desc.push_constant_bytes=44u;
        pipeline_=context_.create_compute_pipeline(desc);
#if defined(FYZZXYZZY_PROFILE_GPU)
        context_.set_pipeline_profile_label(pipeline_,"pcm.refresh_select");
#endif
    }
    SourcePcmRefreshNativeStage(const SourcePcmRefreshNativeStage&)=delete;
    SourcePcmRefreshNativeStage& operator=(const SourcePcmRefreshNativeStage&)=delete;
    ~SourcePcmRefreshNativeStage() {
        if(pipeline_)context_.destroy_compute_pipeline(pipeline_);
    }

    static std::uint32_t block_count(std::uint32_t candidates) noexcept {
        return candidates/128u+std::uint32_t(candidates%128u!=0u);
    }
    static std::size_t prefix_bytes(std::uint32_t candidates) noexcept {
        return std::size_t(block_count(candidates))*4u;
    }
    static std::size_t schedule_bytes(std::uint32_t candidates) noexcept {
        return (std::size_t(candidates)+1u)*4u;
    }
    static constexpr std::size_t journal_args_offset=12u,gjk_args_offset=24u,
        compact_args_offset=36u,indirect_bytes=48u;

    // A nonempty candidate domain may select zero refreshes. Neither the
    // source topology nor the route's pending reset flags are mutated.
    void append(SourceSapDmaNative& stream,const CudaDeviceAddressMap& addresses,
                CudaDeviceAddressMap::Address order,
                CudaDeviceAddressMap::Address contacts,
                CudaDeviceAddressMap::Address actors,
                CudaDeviceAddressMap::Address routes,
                CudaDeviceAddressMap::Address prefix,
                CudaDeviceAddressMap::Address schedule,
                CudaDeviceAddressMap::Address dispatch_args,
                std::uint32_t candidate_count,std::uint32_t edge_capacity,
                std::uint32_t actor_capacity) const {
        if(!candidate_count || candidate_count>edge_capacity || !actor_capacity)
            throw std::invalid_argument("Invalid source PCM refresh domain");
        if((std::uint64_t(candidate_count)+31u)/32u>
                context_.device_info().max_workgroup_count[0])
            throw std::out_of_range("Source PCM refresh exceeds indirect dispatch capacity");
        const auto blocks=block_count(candidate_count);
        const auto journal_x=SourceScContactHistoryNativeStage::selected_groups_x(
            context_.device_info(),candidate_count);
        std::array<std::uint32_t,11> params{candidate_count,blocks,0u};
        params[10]=journal_x;
        const auto view=[&](CudaDeviceAddressMap::Address address,std::size_t bytes,
                            std::uint32_t slot,compute::BufferAccess access) {
            return source_native_view(addresses,address,bytes,alignment_,slot,
                access,params[slot+3u],max_view_);
        };
        compute::DispatchCommand dispatch{};
        dispatch.pipeline=pipeline_;
        dispatch.buffers={
            view(order,source_allocation_bytes(candidate_count,4u),
                 0u,compute::BufferAccess::Read),
            view(contacts,source_allocation_bytes(edge_capacity,sizeof(native::GpuDyCandidateContact)),
                 1u,compute::BufferAccess::Read),
            view(actors,source_allocation_bytes(actor_capacity,4u),
                 2u,compute::BufferAccess::Read),
            view(routes,source_pcm_route_bytes(edge_capacity),
                 3u,compute::BufferAccess::Read),
            view(prefix,prefix_bytes(candidate_count),
                 4u,compute::BufferAccess::ReadWrite),
            view(schedule,schedule_bytes(candidate_count),
                 5u,compute::BufferAccess::Write),
            view(dispatch_args,indirect_bytes,6u,compute::BufferAccess::Write)};
        for(std::size_t i=0u;i<6u;++i)
            if(dispatch.buffers[i].buffer==dispatch.buffers[6].buffer)
                throw std::invalid_argument("Source PCM refresh indirect arguments alias Sc data");
        using Access=compute::BufferAccess;
        const auto schedule_extent=dispatch.buffers[5].accessed_extent();
        const auto declare=[&](std::uint32_t slot,Access access) {
            dispatch.accesses.push_back({slot,dispatch.buffers[slot].accessed_extent(),access});
        };
        dispatch.push_constants.resize(sizeof(params));
        for(std::uint32_t phase=0u;phase<3u;++phase) {
            dispatch.accesses.clear();
            if(phase!=1u)
                for(std::uint32_t slot=0u;slot<4u;++slot)declare(slot,Access::Read);
            declare(4u,phase==0u?Access::Write:phase==1u?Access::ReadWrite:Access::Read);
            // Prefix publication owns the count and arguments; scatter
            // writes only the manager identities after the count.
            if(phase==1u) {
                dispatch.accesses.push_back({5u,{schedule_extent.offset,4u},Access::Write});
                declare(6u,Access::Write);
            }else if(phase==2u) {
                dispatch.accesses.push_back({5u,{schedule_extent.offset+4u,
                    schedule_extent.bytes-4u},Access::Write});
            }
            params[2]=phase;
            dispatch.groups={phase==1u?1u:blocks,1u,1u};
            std::memcpy(dispatch.push_constants.data(),params.data(),sizeof(params));
            stream.commands().emplace_back(dispatch);
        }
    }

private:
    compute::Context& context_;
    compute::PipelineId pipeline_=0u;
    std::size_t alignment_=0u;
    std::uint64_t max_view_=0u;
};
} // namespace fyzz::physx_gpu
