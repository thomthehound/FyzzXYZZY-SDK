// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "physx_gpu/source_native_view.h"
#include "physx_gpu/source_sap_dma_native.h"
#include "physx_port/gpucommon/PxgCudaBuffer.h"
#include "physx_port/lowlevel/software/include/PxsHeapStats.h"
#include "native/scene.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace fyzz::physx_gpu {

// Actor and constraint slots retain their identity between edits.
// Finite membership is borrowed directly from SAP, not reconstructed
// from Sc contact-manager ordinals. The result joins the SAP witness.
class SourceSapCandidateEnvelopeNative final {
public:
    SourceSapCandidateEnvelopeNative(compute::Context& context,
        physx::PxgHeapMemoryAllocator& allocator,compute::ShaderBinary shader)
        :context_(context),
         actor_device_(allocator,physx::PxsHeapStats::eBROADPHASE),
         joint_device_(allocator,physx::PxsHeapStats::eBROADPHASE),
         work_(allocator,physx::PxsHeapStats::eBROADPHASE),
         result_(allocator,physx::PxsHeapStats::eBROADPHASE) {
        static_assert(sizeof(native::Pair)==8u);
        const auto& gpu=context.device_info();
        alignment_=static_cast<std::size_t>(std::max<std::uint64_t>(
            4u,gpu.storage_buffer_offset_alignment));
        max_view_=gpu.max_storage_buffer_range;
        compute::ComputePipelineDesc desc{};
        desc.shader=std::move(shader);
        desc.storage_buffer_binding_count=8u;
        desc.storage_buffer_views.assign(8u,compute::StorageBufferViewKind::RawReadWrite);
        desc.push_constant_bytes=80u;
        pipeline_=context_.create_compute_pipeline(desc);
    }
    ~SourceSapCandidateEnvelopeNative() {
        if(pipeline_)context_.destroy_compute_pipeline(pipeline_);
    }
    SourceSapCandidateEnvelopeNative(const SourceSapCandidateEnvelopeNative&)=delete;
    SourceSapCandidateEnvelopeNative& operator=(const SourceSapCandidateEnvelopeNative&)=delete;

    void set_actor(BodyId id,std::uint32_t word) {
        if(id>actors_.size())throw std::logic_error("Candidate actor slots are not contiguous");
        if(id==actors_.size()) {
            if(actor_dirty_.capacity()<=id)
                actor_dirty_.reserve(std::max<std::size_t>(std::size_t(id)+1u,
                    actor_dirty_.capacity()*2u));
            actors_.push_back(0u);
        }
        update_actor(id,word);
    }
    void set_actor_activity(BodyId id,std::uint32_t activity) noexcept {
        update_actor(id,(actors_[id]&~(actor_pending_bit|
            native::gpu_dy_candidate_activity_mask))|activity);
    }
    void set_joint(std::uint32_t id,native::Pair pair) {
        if(id>joints_.size())throw std::logic_error("Candidate joint slots are not contiguous");
        if(id==joints_.size())joints_.push_back({0xffffffffu,0xffffffffu});
        if(joints_[id]==pair)return;
        if(!enabled_)republish_=true;
        if(!republish_)joint_dirty_.push_back(id);
        joints_[id]=pair;
        topology_dirty_=true;
    }
    void configure(bool enabled,std::size_t planes) {
        if(planes>std::numeric_limits<std::uint32_t>::max())
            throw std::overflow_error("Candidate plane extent exceeds device addressing");
        if(enabled && (!enabled_ || planes_!=planes))topology_dirty_=true;
        enabled_=enabled;
        planes_=static_cast<std::uint32_t>(planes);
    }
    void volume_membership_changed() noexcept {
        // A new compound shape can add a plane candidate without
        // producing a finite found report or a new rigid body.
        if(planes_)topology_dirty_=true;
    }
    bool enabled() const noexcept {return enabled_;}
    bool pending() const noexcept {
        return enabled_ && (topology_dirty_ || iterations_dirty_ || !valid_);
    }
    void reset() noexcept {
        valid_=false;
        topology_dirty_=true;
        republish_=actor_republish_=true;
    }
    native::GpuDyWideScheduleBounds bounds() const {
        if(!enabled_)return {};
        if(!valid_)throw std::logic_error("Device candidate envelope has no completed frame");
        return {fetched_[0],fetched_[1],fetched_[2],{}};
    }

    std::pair<CudaDeviceAddressMap::Address,std::size_t> publish_actors(SourceSapDmaNative& stream) {
        auto& uploads=stream.upload_scratch();
        uploads.clear();
        append_actor_uploads(uploads);
        if(!uploads.empty())stream.queue_uploads(uploads);
        return {actor_device_.getDevicePtr(),actors_.size()*sizeof(std::uint32_t)};
    }

    void append(SourceSapDmaNative& stream,const CudaDeviceAddressMap& addresses,
        CudaDeviceAddressMap::Address volumes,std::uint32_t volume_count,
        CudaDeviceAddressMap::Address current,CudaDeviceAddressMap::Address next,
        std::uint32_t pair_capacity,CudaDeviceAddressMap::Address pair_header) {
        if(actors_.size()>std::numeric_limits<std::uint32_t>::max()/40u ||
           joints_.size()>std::numeric_limits<std::uint32_t>::max()/8u ||
           actors_.empty())
            throw std::overflow_error("Candidate envelope extent exceeds device addressing");
        const auto actor_bytes=actors_.size()*sizeof(std::uint32_t);
        const auto joint_bytes=std::max<std::size_t>(1u,joints_.size())*sizeof(native::Pair);
        const auto work_bytes=actors_.size()*40u;
        const bool grow_work=work_bytes>work_.getSize();
        work_.allocate(work_bytes,PX_FL);
        result_.allocate(sizeof(fetched_),PX_FL);
        auto& uploads=stream.upload_scratch();
        append_actor_uploads(uploads);
        append_authored(joint_device_,joints_,joint_dirty_,uploads,joint_bytes,republish_);
        stream.queue_uploads(uploads);
        const auto blocks=static_cast<std::uint32_t>(std::min<std::uint64_t>(
            context_.device_info().max_workgroup_count[0],
            std::min<std::uint64_t>(128u,
                (std::max({std::uint64_t(pair_capacity),std::uint64_t(volume_count),
                    std::uint64_t(actors_.size()),std::uint64_t(joints_.size())})+127u)/128u)));
        std::array<std::uint32_t,20> params{
            0u,blocks*128u,volume_count,static_cast<std::uint32_t>(actors_.size()),
            static_cast<std::uint32_t>(joints_.size()),pair_capacity,planes_,
            (topology_dirty_ || !valid_ || grow_work)?1u:0u,
            iterations_dirty_?1u:0u};
        params[17]=native::gpu_dy_wide_task_threshold;
        params[18]=native::gpu_dy_cross_group_color_min;
        const auto view=[&](CudaDeviceAddressMap::Address address,std::size_t bytes,
                            std::uint32_t slot,compute::BufferAccess access) {
            return source_native_view(addresses,address,bytes,alignment_,slot,access,
                params[9u+slot],max_view_);
        };
        const auto pair_bytes=source_allocation_bytes(pair_capacity,8u);
        const std::array<compute::BufferBinding,8> bindings{
            view(current,pair_bytes,0u,compute::BufferAccess::Read),
            view(next,pair_bytes,1u,compute::BufferAccess::Read),
            view(volume_count?volumes:pair_header,
                volume_count?source_allocation_bytes(volume_count,16u):16u,
                2u,compute::BufferAccess::Read),
            view(pair_header,16u,3u,compute::BufferAccess::Read),
            view(actor_device_.getDevicePtr(),actor_bytes,4u,compute::BufferAccess::Read),
            view(joint_device_.getDevicePtr(),joint_bytes,5u,compute::BufferAccess::Read),
            view(work_.getDevicePtr(),work_bytes,6u,compute::BufferAccess::ReadWrite),
            view(result_.getDevicePtr(),sizeof(fetched_),7u,compute::BufferAccess::ReadWrite)};
        for(std::uint32_t phase=0u;phase<5u;++phase) {
            params[0]=phase;
            compute::DispatchCommand command{};
            command.pipeline=pipeline_;
            command.groups={blocks,1u,1u};
            command.buffers.assign(bindings.begin(),bindings.end());
            command.push_constants.resize(sizeof(params));
            std::memcpy(command.push_constants.data(),params.data(),sizeof(params));
            stream.commands().emplace_back(std::move(command));
        }
    }
    compute::DownloadSpan readback(const CudaDeviceAddressMap& addresses) {
        const auto source=addresses.resolve(result_.getDevicePtr(),sizeof(fetched_));
        return {source.buffer,source.offset,fetched_.data(),sizeof(fetched_)};
    }
    void complete_fetch() {
        if(fetched_[3] || fetched_[0]>actors_.size() ||
           (fetched_[0]==0u)!=(fetched_[1]==0u) ||
           (fetched_[0]==0u)!=(fetched_[2]==0u) || fetched_[2]>510u)
            throw std::logic_error("Invalid device candidate scheduling envelope");
        joint_dirty_.clear();
        topology_dirty_=iterations_dirty_=republish_=false;
        valid_=true;
    }

private:
    // Host-only pending bit; one dirty identity per allocated actor slot.
    static constexpr std::uint32_t actor_pending_bit=1u<<31u;
    void update_actor(BodyId id,std::uint32_t word) noexcept {
        const auto prior=actors_[id];
        const auto changed=(prior&~actor_pending_bit)^word;
        if(!changed)return;
        auto pending=prior&actor_pending_bit;
        if(!actor_republish_ && !pending) {
            actor_dirty_.push_back(id);
            pending=actor_pending_bit;
        }
        actors_[id]=word|pending;
        const auto authored=changed&~(native::gpu_dy_candidate_kinematic_awake_bit|
            native::gpu_dy_candidate_activity_mask);
        topology_dirty_|=(authored>>16u)!=0u;
        iterations_dirty_|=authored!=0u;
    }
    void append_actor_uploads(std::vector<SourceSapUpload>& uploads) {
        if(actors_.empty() || actors_.size()>std::numeric_limits<std::uint32_t>::max()/4u)
            throw std::overflow_error("Candidate actor extent exceeds device addressing");
        const auto bytes=actors_.size()*sizeof(std::uint32_t);
        if(!actor_republish_ && actor_dirty_.empty() && bytes<=actor_device_.getSize())return;
        append_authored(actor_device_,actors_,actor_dirty_,uploads,bytes,actor_republish_);
        for(const auto id:actor_dirty_)actors_[id]&=~actor_pending_bit;
        actor_dirty_.clear();
        actor_republish_=false;
    }
    template<class T>
    void append_authored(physx::PxgCudaBuffer& device,const std::vector<T>& values,
        std::vector<std::uint32_t>& dirty,std::vector<SourceSapUpload>& uploads,
        std::size_t bytes,bool republish) {
        const bool grow=bytes>device.getSize();
        device.allocate(bytes,PX_FL);
        if(values.empty())return;
        const auto base=device.getDevicePtr();
        if(grow || republish) {
            uploads.push_back({base,values.data(),values.size()*sizeof(T)});
            return;
        }
        std::sort(dirty.begin(),dirty.end());
        dirty.erase(std::unique(dirty.begin(),dirty.end()),dirty.end());
        for(std::size_t i=0u;i<dirty.size();) {
            const auto first=dirty[i++];
            auto end=first+1u;
            while(i<dirty.size() && dirty[i]==end) {++i;++end;}
            uploads.push_back({base+std::size_t(first)*sizeof(T),
                values.data()+first,std::size_t(end-first)*sizeof(T)});
        }
    }
    compute::Context& context_;
    physx::PxgCudaBuffer actor_device_,joint_device_,work_,result_;
    compute::PipelineId pipeline_=0u;
    std::size_t alignment_=0u;
    std::uint64_t max_view_=0u;
    std::vector<std::uint32_t> actors_,actor_dirty_,joint_dirty_;
    std::vector<native::Pair> joints_;
    std::array<std::uint32_t,4> fetched_{};
    std::uint32_t planes_=0u;
    bool enabled_=false,valid_=false,topology_dirty_=true,iterations_dirty_=true,republish_=true;
    bool actor_republish_=true;
};

} // namespace fyzz::physx_gpu
