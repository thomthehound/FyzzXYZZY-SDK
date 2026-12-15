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

// Sparse frame journal. Each PCM entry owns the EdgeIndex it restores.
class SourceScContactHistoryNativeStage final {
public:
    static constexpr std::uint32_t pcm_record_bytes=328u,host_record_bytes=96u;
    enum class Phase:std::uint32_t {
        Initialize=0u,Snapshot=1u,Restore=2u,
        PublishHostTouch=3u,PublishHostWithSnapshot=4u,RestoreHost=5u,
        PublishGuTouch=6u,RestoreGuTouch=7u,ClearProducerEpoch=8u,
        SnapshotSelected=9u,RestoreSelected=10u
    };
    // Restore consumes the domain of the recorded snapshot, not the
    // next frame's schedule or the published witness count.
    struct Snapshot {
        std::uint32_t records=0u,edge_capacity=0u;
        std::size_t batch_generation=0u;
        CudaDeviceAddressMap::Address selected_count=0u,selected_dispatch=0u;
        Phase restore_phase=Phase::Restore;
        explicit operator bool() const noexcept {return records!=0u;}
    };
    SourceScContactHistoryNativeStage(
        compute::Context& context,compute::ShaderBinary shader)
        : context_(context) {
        const auto& info=context_.device_info();
        if(info.max_workgroup_invocations<128u ||
           info.max_workgroup_size[0]<128u ||
           !info.max_workgroup_count[0] ||
           !info.max_storage_buffer_range)
            throw std::runtime_error("Native Sc PCM journal compute unavailable");
        alignment_=std::max<std::uint64_t>(
            4u,info.storage_buffer_offset_alignment);
        max_view_=info.max_storage_buffer_range;
        compute::ComputePipelineDesc desc{};
        desc.shader=std::move(shader);
        desc.storage_buffer_binding_count=4u;
        desc.storage_buffer_views.assign(
            4u,compute::StorageBufferViewKind::RawReadWrite);
        desc.push_constant_bytes=40u;
        pipeline_=context_.create_compute_pipeline(desc);
#if defined(FYZZXYZZY_PROFILE_GPU)
        context_.set_pipeline_profile_label(pipeline_,"sc.contact_history");
#endif
    }
    SourceScContactHistoryNativeStage(const SourceScContactHistoryNativeStage&)=delete;
    SourceScContactHistoryNativeStage& operator=(const SourceScContactHistoryNativeStage&)=delete;
    ~SourceScContactHistoryNativeStage() {
        if(pipeline_)context_.destroy_compute_pipeline(pipeline_);
    }

    // The selector and journal agree on a row width for the 81-word
    // records. Two-dimensional indirect dispatch preserves the contiguous
    // word mapping beyond the native X dimension limit.
    static std::uint32_t selected_groups_x(const compute::DeviceInfo& info,
                                          std::uint32_t capacity) {
        const auto words=std::uint64_t(capacity)*81u;
        if(!capacity || words>std::numeric_limits<std::uint32_t>::max())
            throw std::out_of_range("Selected PCM journal word capacity overflow");
        const auto groups=(words+127u)/128u;
        const auto x=std::min<std::uint64_t>(groups,info.max_workgroup_count[0]);
        if(!x || (groups+x-1u)/x>info.max_workgroup_count[1])
            throw std::out_of_range("Selected PCM journal exceeds indirect dispatch capacity");
        return static_cast<std::uint32_t>(x);
    }

    Snapshot append_snapshot(SourceSapDmaNative& stream,const CudaDeviceAddressMap& addresses,
                Phase phase,CudaDeviceAddressMap::Address pairs,
                CudaDeviceAddressMap::Address edges,
                CudaDeviceAddressMap::Address journal,
                CudaDeviceAddressMap::Address witnesses,
                std::uint32_t pair_count,std::uint32_t edge_capacity,
                std::uint32_t contact_epoch=0u,
                CudaDeviceAddressMap::Address selected_dispatch=0u) const {
        Phase restore_phase;
        switch(phase) {
        case Phase::Snapshot:restore_phase=Phase::Restore;break;
        case Phase::PublishHostWithSnapshot:restore_phase=Phase::RestoreHost;break;
        case Phase::SnapshotSelected:restore_phase=Phase::RestoreSelected;break;
        default:throw std::invalid_argument("Invalid Sc contact snapshot phase");
        }
        append(stream,addresses,phase,pairs,edges,journal,witnesses,
            pair_count,edge_capacity,0u,contact_epoch,selected_dispatch);
        return {pair_count,edge_capacity,stream.command_batch_generation(),
            selected_dispatch?pairs:0u,selected_dispatch,restore_phase};
    }
    void append_restore(SourceSapDmaNative& stream,const CudaDeviceAddressMap& addresses,
                const Snapshot& snapshot,CudaDeviceAddressMap::Address edges,
                CudaDeviceAddressMap::Address journal,
                CudaDeviceAddressMap::Address witnesses) const {
        if(!snapshot)return;
        append(stream,addresses,snapshot.restore_phase,snapshot.selected_count,
            edges,journal,witnesses,snapshot.records,snapshot.edge_capacity,
            0u,0u,snapshot.selected_dispatch);
    }

    void append(SourceSapDmaNative& stream,const CudaDeviceAddressMap& addresses,
                Phase phase,CudaDeviceAddressMap::Address pairs,
                CudaDeviceAddressMap::Address edges,
                CudaDeviceAddressMap::Address journal,
                CudaDeviceAddressMap::Address witnesses,
                std::uint32_t pairCount,std::uint32_t edgeCapacity,
                std::uint32_t clearBegin=0u,
                std::uint32_t contact_epoch=0u,
                CudaDeviceAddressMap::Address selected_dispatch=0u) const {
        if(clearBegin>edgeCapacity)
            throw std::out_of_range("Sc contact journal clear exceeds EdgeIndex capacity");
        const bool clear_epoch=phase==Phase::ClearProducerEpoch;
        const bool initialize=phase==Phase::Initialize || clear_epoch;
        const bool selected=phase==Phase::SnapshotSelected || phase==Phase::RestoreSelected;
        if(selected!=bool(selected_dispatch))
            throw std::invalid_argument("Selected PCM journal requires its indirect dimensions");
        const auto records=initialize?edgeCapacity-clearBegin:pairCount;
        if(!records)return;
        const bool compact_gu=phase==Phase::PublishGuTouch ||
            phase==Phase::RestoreGuTouch;
        const bool host_stream=phase==Phase::PublishHostWithSnapshot ||
            phase==Phase::RestoreHost;
        const bool host_touch=phase==Phase::PublishHostTouch;
        if(!initialize && !compact_gu && pairCount>edgeCapacity)
            throw std::out_of_range("Sc contact journal exceeds PCM route capacity");
        const std::uint64_t word_count=std::uint64_t(records)*
            (compact_gu || host_touch || clear_epoch?1u:host_stream?23u:81u);
        if(word_count>std::numeric_limits<std::uint32_t>::max())
            throw std::overflow_error("Sc contact journal word count overflow");
        const auto words=static_cast<std::uint32_t>(word_count);
        std::array<std::uint32_t,10> args{};
        const auto edgeBytes=source_allocation_bytes(edgeCapacity,240u);
        const auto witnessBytes=source_allocation_bytes(edgeCapacity,84u);
        const bool restore_pcm=phase==Phase::Restore || phase==Phase::RestoreHost ||
            phase==Phase::RestoreSelected;
        const bool restore=restore_pcm || phase==Phase::RestoreGuTouch;
        const auto journalBytes=initialize?edgeBytes:
            source_allocation_bytes(pairCount,
                compact_gu || host_touch?8u:host_stream?host_record_bytes:pcm_record_bytes);
        const auto pairBytes=selected?(restore_pcm?4u:
            source_allocation_bytes(std::uint64_t(pairCount)+1u,4u)):
            initialize?edgeBytes:restore_pcm?journalBytes:
            compact_gu?source_allocation_bytes(pairCount,8u):
            host_stream?source_allocation_bytes(pairCount,84u):
                source_allocation_bytes(pairCount,4u);
        compute::DispatchCommand dispatch{};
        dispatch.pipeline=pipeline_;
        dispatch.buffers={
            source_native_view(addresses,initialize?edges:restore_pcm && !selected?journal:pairs,pairBytes,
                alignment_,0u,compute::BufferAccess::Read,args[0],max_view_),
            source_native_view(addresses,edges,edgeBytes,
                alignment_,1u,compute::BufferAccess::ReadWrite,args[1],max_view_),
            source_native_view(addresses,initialize?edges:journal,journalBytes,
                alignment_,2u,restore || host_touch
                    ?compute::BufferAccess::Read:compute::BufferAccess::ReadWrite,
                args[2],max_view_),
            source_native_view(addresses,compact_gu?edges:witnesses,
                compact_gu?edgeBytes:witnessBytes,alignment_,3u,
                phase==Phase::Snapshot || phase==Phase::SnapshotSelected ||
                    host_touch || compact_gu || clear_epoch
                    ?compute::BufferAccess::Read:compute::BufferAccess::ReadWrite,
                args[8],max_view_)};
        args[3]=static_cast<std::uint32_t>(phase);
        args[5]=words;
        args[6]=edgeCapacity;
        args[7]=clearBegin;
        args[9]=contact_epoch;
        dispatch.push_constants.resize(sizeof(args));
        if(selected) {
            args[4]=selected_groups_x(context_.device_info(),pairCount);
            using Access=compute::BufferAccess;
            const auto schedule_extent=dispatch.buffers[0].accessed_extent();
            // Rollback needs the retained count, not the refresh identities.
            dispatch.accesses={
                {0u,schedule_extent,Access::Read},
                {1u,dispatch.buffers[1].accessed_extent(),restore_pcm?Access::Write:Access::Read},
                {2u,dispatch.buffers[2].accessed_extent(),restore_pcm?Access::Read:Access::Write},
                {3u,dispatch.buffers[3].accessed_extent(),restore_pcm?Access::Write:Access::Read}};
            const auto indirect=addresses.resolve(selected_dispatch,12u);
            for(const auto& binding:dispatch.buffers)
                if(binding.buffer==indirect.buffer)
                    throw std::invalid_argument("Selected PCM journal arguments alias contact data");
            dispatch.indirect=compute::DispatchIndirectArgs{indirect.buffer,indirect.offset};
            std::memcpy(dispatch.push_constants.data(),args.data(),sizeof(args));
            stream.commands().emplace_back(std::move(dispatch));
            return;
        }
        const auto maxGroups=context_.device_info().max_workgroup_count[0];
        for(std::uint32_t first=0u;first<words;) {
            const auto groups=std::min<std::uint64_t>(
                maxGroups,(std::uint64_t(words-first)+127u)/128u);
            args[4]=first;
            dispatch.groups={static_cast<std::uint32_t>(groups),1u,1u};
            std::memcpy(dispatch.push_constants.data(),args.data(),sizeof(args));
            stream.commands().emplace_back(dispatch);
            first+=static_cast<std::uint32_t>(
                std::min<std::uint64_t>(std::uint64_t(words)-first,groups*128u));
        }
    }
private:
    compute::Context& context_;
    compute::PipelineId pipeline_=0u;
    std::size_t alignment_=0u;
    std::uint64_t max_view_=0u;
};

} // namespace fyzz::physx_gpu
