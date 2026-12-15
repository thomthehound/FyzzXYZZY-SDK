// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "physx_gpu/source_sap_dma_native.h"
#include "physx_gpu/source_native_view.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <utility>

namespace fyzz::physx_gpu {

// The source Sc edge/result arrays remain the sole authority. This is a
// transient, device-owned EPA worklist; it never owns contact managers.
class SourcePcmSparseEpaNativeStage final {
public:
    enum class Operation { Compact, Reset };

    SourcePcmSparseEpaNativeStage(
            compute::Context& context,compute::ShaderBinary compact_shader,
            std::uint32_t required_status=3u,
            std::optional<compute::ShaderBinary> reset_shader=std::nullopt)
        : context_(context),required_status_(required_status) {
        const auto& device=context.device_info();
        if(device.max_workgroup_invocations<128u ||
           device.max_workgroup_size[0]<128u ||
           !device.max_workgroup_count[0] ||
           !device.max_storage_buffer_range)
            throw std::runtime_error("Source PCM EPA workgroup unavailable");
        alignment_=static_cast<std::size_t>(
            std::max<std::uint64_t>(4u,device.storage_buffer_offset_alignment));
        max_view_=device.max_storage_buffer_range;
        compute::ComputePipelineDesc desc{};
        desc.storage_buffer_binding_count=4u;
        desc.storage_buffer_views.assign(
            4u,compute::StorageBufferViewKind::RawReadWrite);
        desc.push_constant_bytes=24u;
        if(compact_shader.format==compute::ShaderFormat::Spirv)
            compact_shader.entry_point="compact";
        desc.shader=std::move(compact_shader);
        compact_=context_.create_compute_pipeline(desc);
#if defined(FYZZXYZZY_PROFILE_GPU)
        context_.set_pipeline_profile_label(compact_,required_status_==3u?"pcm.epa_compact":"pcm.gjk_compact");
#endif
        if(reset_shader) {
            if(reset_shader->format==compute::ShaderFormat::Spirv)
                reset_shader->entry_point="reset";
            desc.shader=std::move(*reset_shader);
            reset_=context_.create_compute_pipeline(desc);
#if defined(FYZZXYZZY_PROFILE_GPU)
            context_.set_pipeline_profile_label(reset_,"pcm.indirect_reset");
#endif
        }
    }
    SourcePcmSparseEpaNativeStage(
        const SourcePcmSparseEpaNativeStage&)=delete;
    SourcePcmSparseEpaNativeStage& operator=(
        const SourcePcmSparseEpaNativeStage&)=delete;
    ~SourcePcmSparseEpaNativeStage() {
        if(reset_)context_.destroy_compute_pipeline(reset_);
        if(compact_)context_.destroy_compute_pipeline(compact_);
    }

    // The indirect record counts 32-lane GJK workgroups or EPA items.
    // Status-3 compaction stores its exact item count at work[0].
    void append(std::vector<compute::BatchCommand>& commands,
                const CudaDeviceAddressMap& addresses,
                CudaDeviceAddressMap::Address results,
                CudaDeviceAddressMap::Address work,
                CudaDeviceAddressMap::Address dispatch_args,
                std::uint32_t pair_count,
                CudaDeviceAddressMap::Address selected_schedule=0u,
                CudaDeviceAddressMap::Address selected_dispatch=0u,
                Operation operation=Operation::Compact) const {
        if(bool(selected_schedule)!=bool(selected_dispatch) ||
           ((selected_schedule || operation==Operation::Reset) && !reset_))
            throw std::invalid_argument("Selected continuation requires count, launch and reset");
        const auto& limits=context_.device_info();
        if(pair_count>limits.max_workgroup_count[0])
            throw std::out_of_range(
                "Source EPA work count exceeds indirect dispatch limit");
        // Empty manager streams have no EPA consumer or indirect dispatch.
        if(!pair_count)return;
        const auto groups=(std::uint64_t(pair_count)+127u)/128u;
        std::array<std::uint32_t,6> params{pair_count,0u,0u,0u,required_status_,0u};
        const auto view=[&](CudaDeviceAddressMap::Address addr,
                            std::size_t bytes,std::uint32_t slot,
                            compute::BufferAccess access) {
            return source_native_view(addresses,addr,bytes,
                alignment_,slot,access,params[slot+1u],max_view_);
        };
        const auto inputs=std::array<compute::BufferBinding,4>{
            view(results,source_allocation_bytes(pair_count,32u),
                 0u,compute::BufferAccess::Read),
            view(work,source_allocation_bytes(
                     std::size_t(pair_count)+(required_status_==3u),4u),
                 1u,compute::BufferAccess::ReadWrite),
            view(dispatch_args,12u,2u,compute::BufferAccess::ReadWrite),
            source_native_view(addresses,selected_schedule?selected_schedule:results,4u,
                alignment_,3u,compute::BufferAccess::Read,params[5],max_view_)};
        if(!selected_schedule)params[5]=0xffffffffu;
        if(inputs[2].buffer==inputs[0].buffer ||
           inputs[2].buffer==inputs[1].buffer || inputs[2].buffer==inputs[3].buffer)
            throw std::invalid_argument(
                "Source EPA indirect arguments must have a separate GPU buffer");
        compute::DispatchCommand compact{};
        compact.pipeline=compact_;
        compact.groups={static_cast<std::uint32_t>(groups),1u,1u};
        compact.buffers.assign(inputs.begin(),inputs.end());
        compact.push_constants.resize(sizeof(params));
        std::memcpy(compact.push_constants.data(),
                    params.data(),sizeof(params));
        if(selected_dispatch) {
            const auto indirect=addresses.resolve(selected_dispatch,12u);
            for(const auto& binding:compact.buffers)
                if(binding.buffer==indirect.buffer)
                    throw std::invalid_argument("Selected continuation launch aliases work data");
            compact.groups={1u,1u,1u};
            compact.indirect=compute::DispatchIndirectArgs{indirect.buffer,indirect.offset};
        }
        if(reset_) {
            auto reset=compact;
            reset.pipeline=reset_;
            reset.groups={1u,1u,1u};
            reset.indirect.reset();
            commands.emplace_back(std::move(reset));
        }
        if(operation==Operation::Compact)
            commands.emplace_back(std::move(compact));
    }
    void append(SourceSapDmaNative& stream,
                const CudaDeviceAddressMap& addresses,
                CudaDeviceAddressMap::Address results,
                CudaDeviceAddressMap::Address work,
                CudaDeviceAddressMap::Address dispatch_args,
                std::uint32_t pair_count,
                CudaDeviceAddressMap::Address selected_schedule=0u,
                CudaDeviceAddressMap::Address selected_dispatch=0u,
                Operation operation=Operation::Compact) const {
        append(stream.commands(),addresses,results,work,dispatch_args,pair_count,
               selected_schedule,selected_dispatch,operation);
    }
private:
    compute::Context& context_;
    compute::PipelineId compact_=0;
    compute::PipelineId reset_=0;
    std::uint32_t required_status_=3u;
    std::size_t alignment_=0;
    std::uint64_t max_view_=0;
};
} // namespace fyzz::physx_gpu
