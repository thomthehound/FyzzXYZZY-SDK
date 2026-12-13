// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "physx_gpu/source_aggregate_report_copy_native.h"
#include "physx_gpu/source_sap_candidate_envelope_native.h"
#include "physx_gpu/source_native_view.h"
#include "physx_gpu/source_sap_dma_native.h"
#include "physx_port/gpucommon/PxgCudaBuffer.h"
#include "physx_port/lowlevel/software/include/PxsHeapStats.h"
#include "physx_port/gpubroadphase/include/PxgBroadPhaseDesc.h"
#include "physx_port/gpubroadphase/include/PxgBroadPhasePairReport.h"
#include "physx_port/lowlevelaabb/include/BpVolumeData.h"
#include "native/scene.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace fyzz::physx_gpu {

// Persistent finite overlap membership, keyed by the original volume
// handles. The GPU owns membership; Sc requests a shape-ID projection
// only when authored refiltering needs it. Report deltas remain the
// ordinary application-facing publication.
class SourceSapFinitePairsNative final {
public:
    SourceSapFinitePairsNative(compute::Context& context,
        physx::PxgHeapMemoryAllocator& allocator,compute::ShaderBinary shader,
        std::optional<compute::ShaderBinary> candidate_shader=std::nullopt)
        :context_(context),
         current_(allocator,physx::PxsHeapStats::eBROADPHASE),
         next_(allocator,physx::PxsHeapStats::eBROADPHASE),
         index_(allocator,physx::PxsHeapStats::eBROADPHASE),
         result_(allocator,physx::PxsHeapStats::eBROADPHASE) {
        static_assert(sizeof(physx::Bp::VolumeData)==16u);
        static_assert(sizeof(physx::PxgBroadPhasePair)==8u);
        const auto& gpu=context.device_info();
        if(gpu.max_workgroup_invocations<128u || gpu.max_workgroup_size[0]<128u ||
           !gpu.max_workgroup_count[0] || !gpu.max_storage_buffer_range)
            throw std::runtime_error("Finite SAP pair GPU launch unavailable");
        alignment_=static_cast<std::size_t>(std::max<std::uint64_t>(
            4u,gpu.storage_buffer_offset_alignment));
        max_view_=gpu.max_storage_buffer_range;
        compute::ComputePipelineDesc desc{};
        desc.shader=std::move(shader);
        desc.storage_buffer_binding_count=11u;
        desc.storage_buffer_views.assign(11u,compute::StorageBufferViewKind::RawReadWrite);
        desc.push_constant_bytes=96u;
        if(candidate_shader)candidate_=std::make_unique<SourceSapCandidateEnvelopeNative>(
            context,allocator,std::move(*candidate_shader));
        pipeline_=context_.create_compute_pipeline(desc);
    }
    ~SourceSapFinitePairsNative() {
        if(pipeline_)context_.destroy_compute_pipeline(pipeline_);
    }
    SourceSapFinitePairsNative(const SourceSapFinitePairsNative&)=delete;
    SourceSapFinitePairsNative& operator=(const SourceSapFinitePairsNative&)=delete;

    void reset() noexcept {
        count_=0u;
        queued_=false;
        membership_.clear();
        if(candidate_)candidate_->reset();
    }

    void set_candidate_actor(BodyId id,std::uint32_t word) {
        if(candidate_)candidate_->set_actor(id,word);
    }
    void set_candidate_actor_activity(BodyId id,std::uint32_t activity) noexcept {
        if(candidate_)candidate_->set_actor_activity(id,activity);
    }
    void set_candidate_joint(std::uint32_t id,native::Pair pair) {
        if(candidate_)candidate_->set_joint(id,pair);
    }
    void configure_candidate_envelope(bool enabled,std::size_t planes) {
        if(candidate_)candidate_->configure(enabled,planes);
        else if(enabled)throw std::logic_error("Device candidate envelope is unavailable");
    }
    void candidate_volume_membership_changed() noexcept {
        if(candidate_)candidate_->volume_membership_changed();
    }
    bool candidate_envelope_pending() const noexcept {
        return candidate_ && candidate_->pending();
    }
    std::pair<CudaDeviceAddressMap::Address,std::size_t> publish_candidate_actors(SourceSapDmaNative& stream) {
        if(!candidate_)throw std::logic_error("Device candidate actor source is unavailable");
        return candidate_->publish_actors(stream);
    }
    native::GpuDyWideScheduleBounds candidate_wide_bounds() const {
        if(!candidate_)throw std::logic_error("Device candidate envelope is unavailable");
        return candidate_->bounds();
    }

    void append(SourceSapDmaNative& stream,const CudaDeviceAddressMap& addresses,
        const physx::PxgBroadPhaseDesc& source,CudaDeviceAddressMap::Address descriptor,
        CudaDeviceAddressMap::Address volumes,std::uint32_t volume_capacity,
        const SourceAggregateReportCopyNativeBuffers& aggregate,
        bool retire,bool refilter,bool actor_reports) {
        queued_=false;
        refilter_=refilter;
        membership_.clear();
        const bool envelope=candidate_ && candidate_->enabled();
        if(!actor_reports && !aggregate.report_capacity && !retire && !refilter && !envelope)return;
        const std::uint64_t reports=std::uint64_t(source.max_found_lost_pairs)+
            aggregate.report_capacity;
        // Hash indices are 32-bit report ordinals. Each direction has
        // at least twice the maximum report extent; only its occupied
        // frame-size prefix is cleared by the GPU.
        if(reports>std::numeric_limits<std::uint32_t>::max()/32u ||
           std::uint64_t(count_)+reports>std::numeric_limits<std::uint32_t>::max()/8u)
            throw std::overflow_error("Finite SAP pair capacity exceeds device addressing");
        const auto hash_capacity=std::bit_ceil(static_cast<std::uint32_t>(reports))*2u;
        const auto required=static_cast<std::uint32_t>(count_+reports);
        const auto bytes=source_allocation_bytes(required,8u);
        current_.allocateCopyPrefixAsync(bytes,std::size_t(count_)*8u,stream,PX_FL);
        next_.allocate(bytes,PX_FL);
        index_.allocate(std::uint64_t(hash_capacity)*8u,PX_FL);
        result_.allocate(16u,PX_FL);
        capacity_=required;
        if(refilter_)snapshot_.resize(capacity_);

        const auto blocks=static_cast<std::uint32_t>(std::min<std::uint64_t>(
            context_.device_info().max_workgroup_count[0],
            std::min<std::uint64_t>(64u,(std::max<std::uint64_t>(
                count_,hash_capacity)+127u)/128u)));
        std::array<std::uint32_t,24> params{
            0u,blocks*128u,source.max_found_lost_pairs,aggregate.report_capacity,
            volume_capacity,count_,capacity_,hash_capacity,
            retire||refilter?1u:0u,actor_reports?1u:0u,
            static_cast<std::uint32_t>(offsetof(physx::PxgBroadPhaseDesc,sharedFoundPairIndex)),
            static_cast<std::uint32_t>(offsetof(physx::PxgBroadPhaseDesc,sharedFoundAggPairIndex))};
        const auto pointer=[](const auto* value) {
            return static_cast<CudaDeviceAddressMap::Address>(reinterpret_cast<std::uintptr_t>(value));
        };
        const auto view=[&](CudaDeviceAddressMap::Address address,std::size_t size,
                            std::uint32_t slot,compute::BufferAccess access) {
            return source_native_view(addresses,address,size,alignment_,slot,access,
                params[12u+slot],max_view_);
        };
        const auto actor_bytes=source_allocation_bytes(source.max_found_lost_pairs,8u);
        const auto aggregate_bytes=aggregate.report_capacity
            ?source_allocation_bytes(aggregate.report_capacity,8u):actor_bytes;
        // Absent aggregate/volume resources are never addressed by the
        // shader. Bind the corresponding valid source view for those slots.
        const auto found=pointer(source.foundActorPairReport);
        const auto lost=pointer(source.lostActorPairReport);
        const std::array<compute::BufferBinding,11> bindings{
            view(descriptor,sizeof(source),0u,compute::BufferAccess::Read),
            view(found,actor_bytes,1u,compute::BufferAccess::Read),
            view(lost,actor_bytes,2u,compute::BufferAccess::Read),
            view(aggregate.report_capacity?aggregate.found_lost_counts:descriptor,
                8u,3u,compute::BufferAccess::Read),
            view(aggregate.report_capacity?aggregate.found_source:found,
                aggregate_bytes,4u,compute::BufferAccess::Read),
            view(aggregate.report_capacity?aggregate.lost_source:lost,
                aggregate_bytes,5u,compute::BufferAccess::Read),
            view(volume_capacity?volumes:descriptor,
                volume_capacity?source_allocation_bytes(volume_capacity,16u):16u,
                6u,compute::BufferAccess::Read),
            view(current_.getDevicePtr(),bytes,7u,compute::BufferAccess::ReadWrite),
            view(next_.getDevicePtr(),bytes,8u,compute::BufferAccess::ReadWrite),
            view(index_.getDevicePtr(),std::uint64_t(hash_capacity)*8u,
                9u,compute::BufferAccess::ReadWrite),
            view(result_.getDevicePtr(),16u,10u,compute::BufferAccess::ReadWrite)};
        for(std::uint32_t phase=0u;phase<3u;++phase) {
            params[0]=phase;
            compute::DispatchCommand command{};
            command.pipeline=pipeline_;
            command.groups={blocks,1u,1u};
            command.buffers.assign(bindings.begin(),bindings.end());
            command.push_constants.resize(sizeof(params));
            std::memcpy(command.push_constants.data(),params.data(),sizeof(params));
            stream.commands().emplace_back(std::move(command));
        }
        if(envelope)candidate_->append(stream,addresses,volumes,volume_capacity,
            current_.getDevicePtr(),next_.getDevicePtr(),capacity_,result_.getDevicePtr());
        queued_=true;
    }

    std::size_t append_readbacks(const CudaDeviceAddressMap& addresses,
        std::array<compute::DownloadSpan,4>& readbacks) {
        if(!queued_)return 1u;
        const auto result=addresses.resolve(result_.getDevicePtr(),sizeof(fetched_));
        readbacks[1]={result.buffer,result.offset,fetched_.data(),sizeof(fetched_)};
        std::size_t count=2u;
        if(refilter_) {
            const auto bytes=std::size_t(capacity_)*8u;
            const auto pairs=addresses.resolve(next_.getDevicePtr(),bytes);
            readbacks[count++]={pairs.buffer,pairs.offset,snapshot_.data(),bytes};
        }
        if(candidate_ && candidate_->enabled())
            readbacks[count++]=candidate_->readback(addresses);
        return count;
    }

    void complete_fetch(std::span<const BodyId> volume_to_shape) {
        if(!queued_)return;
        if(fetched_[2] || fetched_[0]>capacity_ || fetched_[1]>1u ||
           (refilter_ && fetched_[1]!=1u))
            throw std::overflow_error("Invalid resident finite SAP pair extent");
        count_=fetched_[0];
        if(refilter_) {
            membership_.reserve(count_);
            for(std::size_t i=0;i<count_;++i) {
                const auto& key=snapshot_[i];
                if(key.mVolA>=key.mVolB || key.mVolB>=volume_to_shape.size())
                    throw std::logic_error("Resident finite pair references invalid volume");
                const auto a=volume_to_shape[key.mVolA],b=volume_to_shape[key.mVolB];
                if(a==b || a==std::numeric_limits<BodyId>::max() ||
                   b==std::numeric_limits<BodyId>::max())
                    throw std::logic_error("Resident finite pair references retired shape");
                membership_.push_back({std::min(a,b),std::max(a,b)});
            }
            std::sort(membership_.begin(),membership_.end());
            membership_.erase(std::unique(membership_.begin(),membership_.end()),membership_.end());
        }
        if(fetched_[1])physx::PxgCudaBuffer::swapBuffer(current_,next_);
        if(candidate_ && candidate_->enabled())candidate_->complete_fetch();
        queued_=false;
    }

    std::span<const native::Pair> membership() const noexcept {return membership_;}

private:
    compute::Context& context_;
    physx::PxgCudaBuffer current_,next_,index_,result_;
    compute::PipelineId pipeline_=0;
    std::size_t alignment_=0;
    std::uint64_t max_view_=0;
    std::uint32_t count_=0u,capacity_=0u;
    bool queued_=false,refilter_=false;
    std::array<std::uint32_t,4> fetched_{};
    std::unique_ptr<SourceSapCandidateEnvelopeNative> candidate_;
    std::vector<physx::PxgBroadPhasePair> snapshot_;
    std::vector<native::Pair> membership_;
};

} // namespace fyzz::physx_gpu
