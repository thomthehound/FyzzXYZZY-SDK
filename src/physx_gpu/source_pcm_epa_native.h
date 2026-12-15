// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "physx_gpu/source_sap_dma_native.h"
#include "physx_gpu/source_pcm_box_candidates_native.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace fyzz::physx_gpu {

// GuEPA continues into Sc EdgeIndex storage. The GPU worklist supplies
// the indirect group count.
class SourcePcmEpaNativeStage final {
public:
    SourcePcmEpaNativeStage(compute::Context& context,
                            compute::ShaderBinary shader,
                            bool face_geometry=false,
                            bool direct_gjk=false,
                            bool staged_push_constants=false,
                            bool compact_staged_gjk=false)
        : context_(context),face_geometry_(face_geometry),
          direct_gjk_(direct_gjk),
          compact_staged_gjk_(compact_staged_gjk),
          step_parameters_(staged_push_constants || compact_staged_gjk_),
          producer_admission_(direct_gjk_ && !step_parameters_),
          publishes_(!compact_staged_gjk_ || staged_push_constants) {
        if(compact_staged_gjk_ && (!direct_gjk_ || !step_parameters_))
            throw std::invalid_argument(
                "Compacted staged GJK requires the explicit source pass");
        const auto& device=context.device_info();
        if(!device.max_workgroup_count[0] ||
           !device.max_storage_buffer_range)
            throw std::runtime_error("Source GPU EPA dispatch unavailable");
        alignment_=static_cast<std::size_t>(
            std::max<std::uint64_t>(4u,device.storage_buffer_offset_alignment));
        max_view_=device.max_storage_buffer_range;
        compute::ComputePipelineDesc desc{};
        desc.shader=std::move(shader);
        desc.storage_buffer_binding_count=producer_admission_?10u:(face_geometry_?9u:8u);
        desc.storage_buffer_views.assign(
            desc.storage_buffer_binding_count,
            compute::StorageBufferViewKind::RawReadWrite);
        desc.push_constant_bytes=face_geometry_?68u:
            (producer_admission_?60u:(step_parameters_?56u:52u));
        pipeline_=context_.create_compute_pipeline(desc);
#if defined(FYZZXYZZY_PROFILE_GPU)
        context_.set_pipeline_profile_label(pipeline_,face_geometry_?"pcm.face_contacts":
            (direct_gjk_?"pcm.gjk":"pcm.epa"));
#endif
    }
    SourcePcmEpaNativeStage(const SourcePcmEpaNativeStage&)=delete;
    SourcePcmEpaNativeStage& operator=(const SourcePcmEpaNativeStage&)=delete;
    ~SourcePcmEpaNativeStage() {
        if(pipeline_)context_.destroy_compute_pipeline(pipeline_);
    }
#if defined(FYZZXYZZY_PROFILE_GPU)
    void set_profile_label(const char* label) const noexcept {
        context_.set_pipeline_profile_label(pipeline_,label);
    }
#endif

    void append(std::vector<compute::BatchCommand>& commands,
                const CudaDeviceAddressMap& addresses,
                CudaDeviceAddressMap::Address transforms,
                CudaDeviceAddressMap::Address geometry,
                CudaDeviceAddressMap::Address pairs,
                CudaDeviceAddressMap::Address results,
                CudaDeviceAddressMap::Address edge_cache,
                CudaDeviceAddressMap::Address work,
                CudaDeviceAddressMap::Address dispatch_args,
                CudaDeviceAddressMap::Address output,
                CudaDeviceAddressMap::Address convex_vertices,
                std::uint32_t convex_vertex_count,
                std::uint32_t pair_count,std::uint32_t shape_capacity,
                std::uint32_t edge_capacity,
                CudaDeviceAddressMap::Address convex_surface=0u,
                std::uint32_t convex_surface_bytes=0u,
                std::uint32_t convex_faces_base=0u,
                std::uint32_t convex_indices_base=0u,
                std::uint32_t gjk_pass=0u,
                std::uint32_t compact_header_pair_count=0u,
                std::uint32_t first_pair=0u,
                CudaDeviceAddressMap::Address selected_schedule=0u,
                CudaDeviceAddressMap::Address selected_dispatch=0u) const {
        if(bool(selected_schedule)!=bool(selected_dispatch) ||
           (selected_schedule && ((!face_geometry_ && !producer_admission_) || first_pair)))
            throw std::invalid_argument("Selected dense continuation requires its whole refresh domain");
        if(!pair_count)return;
        if(first_pair>edge_capacity || pair_count>edge_capacity-first_pair)
            throw std::invalid_argument("Source PCM continuation exceeds route capacity");
        if(compact_header_pair_count &&
           (first_pair>compact_header_pair_count ||
            pair_count>compact_header_pair_count-first_pair))
            throw std::invalid_argument(
                "Source PCM header window exceeds global pair stream");
        const auto group_count=face_geometry_
            ?(std::uint64_t(pair_count)+63u)/64u
            :direct_gjk_?(std::uint64_t(pair_count)+31u)/32u
                        :std::uint64_t(pair_count);
        if(!shape_capacity || !edge_capacity ||
           group_count>context_.device_info().max_workgroup_count[0] ||
           (producer_admission_ &&
            pair_count>context_.device_info().max_workgroup_count[0]))
            throw std::out_of_range(
                "Source GPU PCM dispatch exceeds device capacity");
        std::array<std::uint32_t,18> params{
            pair_count,0u,0u,0u,0u,0u,0u,
            shape_capacity,edge_capacity,0u,
            0u,convex_vertex_count,0u,convex_faces_base,
            convex_indices_base,convex_surface_bytes,0xffffffffu,0xffffffffu};
        if(step_parameters_)params[12]=gjk_pass;
        const auto view=[&](CudaDeviceAddressMap::Address address,
                            std::size_t bytes,std::uint32_t slot,
                            compute::BufferAccess access,
                            std::uint32_t bias_index) {
            return source_native_view(addresses,address,bytes,
                alignment_,slot,access,params[bias_index],max_view_);
        };
        compute::DispatchCommand dispatch{};
        dispatch.pipeline=pipeline_;
        dispatch.groups={1u,1u,1u};
        dispatch.buffers={
            view(transforms,source_allocation_bytes(shape_capacity,32u),
                 0u,compute::BufferAccess::Read,1u),
            view(geometry,source_allocation_bytes(shape_capacity,64u),
                 1u,compute::BufferAccess::Read,2u),
            view(pairs,source_pcm_route_bytes(edge_capacity),
                 2u,compute::BufferAccess::Read,3u),
            view(results,compact_header_pair_count && publishes_
                    ?source_allocation_bytes(1u,
                        (std::size_t(compact_header_pair_count)-first_pair)*32u+
                        (std::size_t(first_pair)+pair_count)*8u)
                    :source_allocation_bytes(pair_count,32u),
                 3u,publishes_?compute::BufferAccess::ReadWrite:
                               compute::BufferAccess::Read,4u),
            view(edge_cache,source_allocation_bytes(edge_capacity,240u),
                 4u,compute::BufferAccess::ReadWrite,5u)};
        if(!face_geometry_)
            dispatch.buffers.push_back(
                view(work,source_allocation_bytes(
                         std::size_t(pair_count)+compact_staged_gjk_,4u),
                     5u,producer_admission_?compute::BufferAccess::Write:
                                            compute::BufferAccess::Read,6u));
        const auto output_slot=face_geometry_?5u:6u;
        dispatch.buffers.push_back(
            view(output,source_allocation_bytes(edge_capacity,84u),
                 output_slot,compute::BufferAccess::Write,9u));
        dispatch.buffers.push_back(
            view(convex_vertex_count?convex_vertices:transforms,
                 convex_vertex_count
                     ?source_allocation_bytes(convex_vertex_count,12u)
                     :source_allocation_bytes(shape_capacity,32u),
                 output_slot+1u,compute::BufferAccess::Read,10u));
        if(face_geometry_) {
            if(convex_vertex_count && (!convex_surface || !convex_surface_bytes))
                throw std::invalid_argument("Convex face expansion requires cooked hull surfaces");
            dispatch.buffers.push_back(
                view(convex_surface_bytes?convex_surface:transforms,
                     convex_surface_bytes?convex_surface_bytes:
                         source_allocation_bytes(shape_capacity,32u),7u,
                     compute::BufferAccess::Read,12u));
        }
        if(producer_admission_) {
            const auto arguments=view(dispatch_args,12u,8u,
                                      compute::BufferAccess::ReadWrite,13u);
            for(const auto& binding:dispatch.buffers)
                if(binding.buffer==arguments.buffer)
                    throw std::invalid_argument(
                        "Source PCM indirect arguments alias Sc data");
            dispatch.buffers.push_back(arguments);
        }
        if(face_geometry_ || producer_admission_) {
            const auto count_index=face_geometry_?17u:14u;
            dispatch.buffers.push_back(view(selected_schedule?selected_schedule:transforms,
                4u,face_geometry_?8u:9u,compute::BufferAccess::Read,count_index));
            if(!selected_schedule)params[count_index]=0xffffffffu;
        }
        if((face_geometry_ || (direct_gjk_ && !compact_staged_gjk_)) && !selected_dispatch) {
            dispatch.groups={static_cast<std::uint32_t>(group_count),1u,1u};
        }else {
            const auto arguments=addresses.resolve(
                selected_dispatch?selected_dispatch:dispatch_args,12u);
            if(arguments.offset%4u)
                throw std::invalid_argument("Source PCM indirect arguments misaligned");
            for(const auto& binding:dispatch.buffers)
                if(binding.buffer==arguments.buffer)
                    throw std::invalid_argument(
                        "Source PCM indirect arguments alias Sc data");
            dispatch.indirect=compute::DispatchIndirectArgs{
                arguments.buffer,arguments.offset};
        }
        const auto header_index=face_geometry_?16u:
            (step_parameters_?13u:12u);
        if(compact_header_pair_count && publishes_) {
            const auto offset=std::uint64_t(params[4])+
                (std::uint64_t(compact_header_pair_count)-first_pair)*32u+
                std::uint64_t(first_pair)*8u;
            if(offset>std::numeric_limits<std::uint32_t>::max())
                throw std::overflow_error(
                    "Source PCM compact header offset overflow");
            params[header_index]=static_cast<std::uint32_t>(offset);
        }else params[header_index]=0xffffffffu;
        if(!publishes_ || (face_geometry_ && compact_header_pair_count)) {
            for(const auto& binding:dispatch.buffers) {
                if(binding.slot==output_slot && !publishes_)continue;
                if(binding.slot==3u && face_geometry_ && compact_header_pair_count) {
                    dispatch.accesses.push_back({3u,
                        {params[4],std::size_t(pair_count)*32u},
                        compute::BufferAccess::ReadWrite});
                    dispatch.accesses.push_back({3u,
                        {params[header_index],std::size_t(pair_count)*8u},
                        compute::BufferAccess::Write});
                }else {
                    dispatch.accesses.push_back({binding.slot,
                        binding.accessed_extent(),binding.access});
                }
            }
        }
        if(face_geometry_)
            std::move(params.begin()+7,params.end(),params.begin()+6);
        const auto params_bytes=(face_geometry_?17u:
            (producer_admission_?15u:(step_parameters_?14u:13u)))*sizeof(std::uint32_t);
        dispatch.push_constants.resize(params_bytes);
        std::memcpy(dispatch.push_constants.data(),params.data(),params_bytes);
        commands.emplace_back(std::move(dispatch));
    }
    void append(SourceSapDmaNative& stream,
                const CudaDeviceAddressMap& addresses,
                CudaDeviceAddressMap::Address transforms,
                CudaDeviceAddressMap::Address geometry,
                CudaDeviceAddressMap::Address pairs,
                CudaDeviceAddressMap::Address results,
                CudaDeviceAddressMap::Address edge_cache,
                CudaDeviceAddressMap::Address work,
                CudaDeviceAddressMap::Address dispatch_args,
                CudaDeviceAddressMap::Address output,
                CudaDeviceAddressMap::Address convex_vertices,
                std::uint32_t convex_vertex_count,
                std::uint32_t pair_count,std::uint32_t shape_capacity,
                std::uint32_t edge_capacity,
                CudaDeviceAddressMap::Address convex_surface=0u,
                std::uint32_t convex_surface_bytes=0u,
                std::uint32_t convex_faces_base=0u,
                std::uint32_t convex_indices_base=0u,
                std::uint32_t gjk_pass=0u,
                std::uint32_t compact_header_pair_count=0u,
                std::uint32_t first_pair=0u,
                CudaDeviceAddressMap::Address selected_schedule=0u,
                CudaDeviceAddressMap::Address selected_dispatch=0u) const {
        append(stream.commands(),addresses,transforms,geometry,pairs,
               results,edge_cache,work,dispatch_args,output,
               convex_vertices,convex_vertex_count,
               pair_count,shape_capacity,edge_capacity,
               convex_surface,convex_surface_bytes,
               convex_faces_base,convex_indices_base,gjk_pass,
               compact_header_pair_count,first_pair,selected_schedule,selected_dispatch);
    }
private:
    compute::Context& context_;
    bool face_geometry_=false;
    bool direct_gjk_=false;
    bool compact_staged_gjk_=false;
    bool step_parameters_=false;
    bool producer_admission_=false;
    bool publishes_=true;
    compute::PipelineId pipeline_=0;
    std::size_t alignment_=0;
    std::uint64_t max_view_=0;
};
} // namespace fyzz::physx_gpu
