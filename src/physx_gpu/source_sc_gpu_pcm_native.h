// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "native/scene.h"
#include "physx_gpu/source_sc_gpu_broadphase_producer_native.h"
#include "physx_gpu/source_pcm_box_candidates_native.h"
#include "physx_gpu/source_pcm_refresh_native.h"
#include "physx_gpu/source_pcm_sparse_epa_native.h"
#include "physx_gpu/source_pcm_epa_native.h"
#include "physx_gpu/source_pcm_sc_contact_stream_native.h"
#include "physx_gpu/source_sc_contact_history_native.h"
#include "physx_gpu/source_sc_device_islands_native.h"
#include "physx_gpu/source_frame_input_arena_native.h"
#include "physx_gpu/frame_working_set.h"
#include "physx_port/gpucommon/PxgCudaBuffer.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace fyzz::physx_gpu {

// Sc owns every EdgeIndex and its lifetime. Device buffers below are
// physical mirrors for the source PCM kernels, never a pair registry.
class SourceScGpuPcmNative final {
public:
    enum class RefreshMembership { Explicit, Canonical, Counted };

    SourceScGpuPcmNative(
        compute::Context& context,CudaDeviceAddressMap& addresses,
        SourceSapDmaNative& stream,physx::PxgHeapMemoryAllocator& allocator,
        const SourceScGpuBroadphaseProducerNative& sc,
        physx::PxgCudaBuffer& transforms,physx::PxgCudaBuffer& geometry,
        physx::PxgCudaBuffer& convex_vertices,
        const std::uint32_t& convex_vertex_count,
        physx::PxgCudaBuffer& convex_surface,
        const std::uint32_t& convex_surface_bytes,
        const std::uint32_t& convex_faces_base,
        const std::uint32_t& convex_indices_base,
        compute::ShaderBinary candidate,compute::ShaderBinary compact,
        compute::ShaderBinary gjk,compute::ShaderBinary gjk_primitive,
        compute::ShaderBinary gjk_reduce,
        compute::ShaderBinary gjk_publish,
        compute::ShaderBinary epa_args_reset,compute::ShaderBinary epa,
        compute::ShaderBinary face_contacts,
        compute::ShaderBinary contact_journal,
        compute::ShaderBinary device_islands,
        compute::ShaderBinary compact_islands,
        compute::ShaderBinary topology_islands,compute::ShaderBinary radix_islands,
        compute::ShaderBinary refresh)
        : context_(context),addresses_(addresses),stream_(stream),sc_(sc),
          transforms_(transforms),geometry_(geometry),
          convex_vertices_(convex_vertices),
          convex_vertex_count_(convex_vertex_count),
          convex_surface_(convex_surface),
          convex_surface_bytes_(convex_surface_bytes),
          convex_faces_base_(convex_faces_base),
          convex_indices_base_(convex_indices_base),
          candidates_stage_(context,std::move(candidate)),
          sparse_stage_(context,compact,3u,epa_args_reset),
          epa_pending_stage_(context,std::move(compact),4u,
                             std::move(epa_args_reset)),
          staged_gjk_(gjk.format==compute::ShaderFormat::Dxil &&
                      context.device_info().software_adapter),
          gjk_stage_(context,std::move(gjk),false,true,false,staged_gjk_),
          epa_stage_(context,std::move(epa)),
          face_stage_(context,std::move(face_contacts),true),
          journal_stage_(context,std::move(contact_journal)),
          refresh_stage_(context,std::move(refresh)),
          island_stage_(context,std::move(device_islands),std::move(compact_islands),
                        std::move(topology_islands),std::move(radix_islands)),
          pairs_(allocator,physx::PxsHeapStats::eNARROWPHASE),
          schedule_(allocator,physx::PxsHeapStats::eNARROWPHASE),
          results_(allocator,physx::PxsHeapStats::eNARROWPHASE),
          edges_(allocator,physx::PxsHeapStats::eNARROWPHASE),
          previous_edges_(allocator,physx::PxsHeapStats::eNARROWPHASE),
          work_(allocator,physx::PxsHeapStats::eNARROWPHASE),
          witnesses_(allocator,physx::PxsHeapStats::eNARROWPHASE),
          previous_witnesses_(allocator,physx::PxsHeapStats::eNARROWPHASE),
          journal_(allocator,physx::PxsHeapStats::eNARROWPHASE),
          gu_touch_records_(allocator,physx::PxsHeapStats::eNARROWPHASE),
          gu_touch_journal_(allocator,physx::PxsHeapStats::eNARROWPHASE),
          island_edges_(allocator,physx::PxsHeapStats::eNARROWPHASE),
          island_contact_records_(allocator,physx::PxsHeapStats::eNARROWPHASE),
          island_contact_order_(allocator,physx::PxsHeapStats::eNARROWPHASE),
          island_next_contact_order_(allocator,physx::PxsHeapStats::eNARROWPHASE),
          island_nodes_(allocator,physx::PxsHeapStats::eNARROWPHASE),
          island_work_(allocator,physx::PxsHeapStats::eNARROWPHASE),
          island_edge_input_(context,addresses,stream),
          island_node_input_(context,addresses,stream) {
        if(!stream_.bound_to(context_,addresses_))
            throw std::invalid_argument("Source Sc GPU PCM has another device stream");
        if(staged_gjk_) {
            primitive_gjk_stage_.emplace(
                context_,std::move(gjk_primitive),false,true,false,true);
            gjk_reduce_stage_.emplace(
                context_,std::move(gjk_reduce),false,true,false,true);
            gjk_publish_stage_.emplace(
                context_,std::move(gjk_publish),false,true,false,true);
        }
#if defined(FYZZXYZZY_PROFILE_GPU)
        gjk_stage_.set_profile_label("pcm.gjk_initial");
        if(gjk_reduce_stage_)
            gjk_reduce_stage_->set_profile_label("pcm.gjk_reduce");
        if(gjk_publish_stage_)
            gjk_publish_stage_->set_profile_label("pcm.gjk_publish");
        if(primitive_gjk_stage_)
            primitive_gjk_stage_->set_profile_label("pcm.gjk_primitive");
#endif
        // PCM GJK/EPA and Sc island admission share one physical
        // indirect-argument resource.
        // D3D12 indirect arguments require their own physical resource.
        // Separate source buddy-heap allocations can share one root UAV.
        indirect_buffer_=context_.create_buffer(
            sizeof(SourceScDeviceIslandDispatch),compute::MemoryPlacement::DeviceLocal);
        try {
            indirect_address_=addresses_.register_slice(
                indirect_buffer_,0u,sizeof(SourceScDeviceIslandDispatch));
        } catch (...) {
            context_.destroy_buffer(indirect_buffer_);
            indirect_buffer_=0u;
            throw;
        }
    }
    ~SourceScGpuPcmNative() {
        if(indirect_address_)addresses_.unregister_slice(indirect_address_);
        if(indirect_buffer_)context_.retire_buffer(indirect_buffer_);
        if(refresh_indirect_address_)addresses_.unregister_slice(refresh_indirect_address_);
        if(refresh_indirect_buffer_)context_.retire_buffer(refresh_indirect_buffer_);
    }

    bool begin_manager_route_publication() noexcept {
        if(!std::exchange(manager_routes_need_replay_,false))return false;
        retained_route_plan_={};
        return true;
    }
    void publish_manager_route(std::uint32_t edge,native::Pair shapes,
            std::uint32_t capacity,bool plane,bool complete,
            float plane_height,float contact_distance,std::uint32_t shape_capacity) {
        if(edge>source_pcm_refresh_edge_mask)
            throw std::out_of_range("Source Sc PCM refresh EdgeIndex overflow");
        const auto first=plane?0u:sc_.source_element_handle(shapes.a);
        const auto second=sc_.source_element_handle(shapes.b);
        if((!plane && first>=shape_capacity) || second>=shape_capacity)
            throw std::out_of_range("Source Sc PCM element outside original AABB capacity");
        if(plane) {
            if(!std::isfinite(plane_height) || !std::isfinite(contact_distance) ||
               contact_distance<0.f)
                throw std::invalid_argument("Sc PCM plane descriptor is invalid");
            // Authored edits may update the same manager repeatedly before
            // its next refresh. Preserve its pending reset nomination.
            const auto pending=edge<pair_host_.size()
                ?pair_host_[edge].candidate_capacity&
                    (source_pcm_reset_cache_bit|source_pcm_prior_touch_bit):0u;
            write_pair_route(edge,{std::bit_cast<std::uint32_t>(plane_height),
                second,std::bit_cast<std::uint32_t>(contact_distance),
                source_pcm_plane_bit|pending});
        }else
            write_pair_route(edge,{first,second,(capacity==4u && !complete)?1u:0u,capacity});
    }

    void reset_manager_cache(std::uint32_t edge,bool prior_touch) {
        // Replay reconstructs invalidated routes from Sc's committed cache state.
        if(manager_routes_need_replay_)return;
        stage_cache_reset(edge,prior_touch);
    }
    void retire_manager_route(std::uint32_t edge) noexcept {
        if(edge>=pair_host_.size())return;
        auto& route=pair_host_[edge];
        continuation_routes_-=route_needs_continuation(route);
        face_routes_-=route_needs_faces(route);
        // Retired slots are absent from the resident manager order.
        route={};
    }

    void invalidate_after_rollback() noexcept {
        if(edge_relocation_pending_) {
            if(stream_.command_batch_generation()==edge_relocation_generation_) {
                physx::PxgCudaBuffer::swapBuffer(edges_,previous_edges_);
                physx::PxgCudaBuffer::swapBuffer(witnesses_,previous_witnesses_);
            }
            edge_relocation_pending_=false;
        }
        host_upload_pending_=false;
        result_pending_=false;
        witness_awaits_islands_=false;
        island_admission_in_witness_=false;
        island_work_ready_=false;
        island_candidate_contacts_={};
        island_roots_committed_=false;
        island_contact_order_count_=0u;
        candidate_actor_words_={};
        island_deferred_body_remap_=false;
        island_deferred_joint_remap_=false;
        island_body_remap_={};
        pending_host_inputs_=false;
        pending_requests_={};
        pending_canonical_order_={};
        pending_output_={};
        deferred_points_pending_=false;
        deferred_points_in_numerical_=false;
        deferred_point_downloads_.clear();
        published_pair_count_=0u;
        pair_inputs_valid_=false;
        pair_host_.clear();
        continuation_routes_=face_routes_=0u;
        pair_dirty_slots_.clear();
        reset_edges_.clear();
        manager_routes_need_replay_=true;
        retained_route_plan_={};
        rebuild_required_=true;
        // Recording can fail before the PCM epoch reaches its publication
        // state. Discard an unsubmitted snapshot even in that case.
        const auto submitted=stream_.command_batch_generation();
        if(journal_snapshot_ && submitted==journal_snapshot_.batch_generation)
            journal_snapshot_={};
        if(pcm_transaction_pending_) {
            // A submitted PCM epoch may have changed Gu witnesses even
            // when Sc/Dy later rejected the complete simulation frame.
            if(gu_touch_count_ && submitted==gu_touch_batch_generation_)
                gu_touch_count_=0u;
            restore_pending_=bool(journal_snapshot_) || gu_touch_count_!=0u;
            pcm_transaction_pending_=false;
            published_pair_count_=0u;
            // Refreshed PCM epochs restore their journal before the next submission.
            reset_manifolds_=false;
        } else if(!restore_pending_)reset_manifolds_=true;
    }

    bool needs_contact_rebuild() const noexcept {
        return restore_pending_ || rebuild_required_;
    }
    bool resets_all_caches() const noexcept {return reset_manifolds_;}

    void validate_commit_step() const {
        if(result_pending_ || deferred_points_pending_)
            throw std::logic_error("Source PCM epoch committed before Sc publication");
        if(island_work_ready_ && !stream_.commands().empty())
            throw std::logic_error(
                "Source Sc island admission committed before numerical submission");
    }

    void commit_step() {
        validate_commit_step();
        island_roots_committed_=island_work_ready_;
        if(!island_work_ready_) {
            update_transient(island_work_,island_working_set_,0u);
            retire_idle_island_inputs();
        }
        if(!restore_pending_ && !gu_touch_count_)
            update_gu_touch_storage(0u);
        if(!pcm_transaction_pending_) {
            if(stream_.has_unjoined_commands())stream_.wait_at_fetch();
            island_work_ready_=false;
            island_candidate_contacts_={};
            island_body_remap_={};
            return;
        }
        // Join remaining source commands before releasing the history journal.
        if(stream_.has_unjoined_commands())stream_.wait_at_fetch();
        if(edge_relocation_pending_) {
            if(stream_.command_batch_generation()==edge_relocation_generation_)
                throw std::logic_error("PCM history relocation committed before submission");
            previous_edges_.deallocateDeferred();
            previous_witnesses_.deallocateDeferred();
            edge_relocation_pending_=false;
        }
        published_edge_span_bytes_=std::max(
            published_edge_span_bytes_,pending_edge_span_bytes_);
        pcm_transaction_pending_=false;
        host_upload_pending_=false;
        journal_snapshot_={};
        gu_touch_count_=0u;
        island_work_ready_=false;
        island_candidate_contacts_={};
        island_body_remap_={};
        host_only_epoch_=false;
    }

    // Primitive CPU Gu contacts are already authoritative for Sc.
    // Upload their Dy layout once rather than executing GPU PCM and
    // downloading a duplicate numerical manifold for verification.
    void upload_host_contacts(
            std::span<const native::GpuPcmBoxPair> requests,
            std::span<const native::GpuPcmBoxResult> results,
            std::uint32_t minimum_edge_capacity=0u) {
        if(requests.empty() || requests.size()!=results.size() ||
           requests.size()>std::numeric_limits<std::uint32_t>::max())
            throw std::invalid_argument("Invalid Sc primitive PCM upload");
        if(pcm_transaction_pending_)
            throw std::logic_error("Source PCM host upload before GPU epoch commit");
        restore_rejected_epoch();
        advance_contact_epoch();
        std::uint32_t largest_edge=0u;
        for(std::size_t i=0;i<requests.size();++i) {
            validate_host_contact(requests[i],results[i]);
            if(requests[i].edge==std::numeric_limits<std::uint32_t>::max())
                throw std::out_of_range("Source Sc edge watermark overflow");
            largest_edge=std::max(largest_edge,requests[i].edge);
        }
        const auto pair_count=static_cast<std::uint32_t>(requests.size());
        update_pcm_scratch(results.size_bytes(),0u);
        const auto edge_capacity=std::max(
            largest_edge+1u,minimum_edge_capacity);
        for(const auto& request:requests)
            invalidate_pair_route(request.edge);
        last_retained_pair_routing_=0u;
        const auto requested_edge_bytes=source_allocation_bytes(
            edge_capacity,240u);
        last_edge_history_copy_bytes_=0u;
        grow_edge_history(requested_edge_bytes);
        update_transient(journal_,journal_working_set_,
            source_allocation_bytes(pair_count,SourceScContactHistoryNativeStage::host_record_bytes));

        // The host Gu stream already contains every EdgeIndex and touch
        // transition. Use it for the same device history transaction
        // without uploading a redundant pair-index stream.
        auto& uploads=stream_.upload_scratch();
        uploads.push_back({
            results_.getDevicePtr(),results.data(),results.size_bytes()});
        stream_.queue_uploads(uploads);
        const auto initialized_edges=static_cast<std::uint32_t>(
            std::min<std::size_t>(edge_capacity,
                                  published_edge_span_bytes_/240u));
        if(initialized_edges<edge_capacity)
            journal_stage_.append(stream_,addresses_,
                SourceScContactHistoryNativeStage::Phase::Initialize,
                edges_.getDevicePtr(),edges_.getDevicePtr(),
                journal_.getDevicePtr(),witnesses_.getDevicePtr(),0u,edge_capacity,initialized_edges);
        journal_snapshot_=journal_stage_.append_snapshot(stream_,addresses_,
            SourceScContactHistoryNativeStage::Phase::PublishHostWithSnapshot,
            results_.getDevicePtr(),edges_.getDevicePtr(),
            journal_.getDevicePtr(),witnesses_.getDevicePtr(),pair_count,edge_capacity,
            contact_epoch_);
        // The recorded snapshot belongs to the same transaction as Dy.
        pcm_transaction_pending_=true;
        host_only_epoch_=true;
        epoch_edge_capacity_=edge_capacity;
        pending_edge_span_bytes_=std::size_t(edge_capacity)*240u;
        published_pair_count_=pair_count;
        pending_host_inputs_=false;
        host_upload_pending_=true;
        last_pair_upload_bytes_=0u;
        last_pair_upload_spans_=0u;
        last_contact_download_bytes_=0u;
        last_header_join_bytes_=0u;
        last_deferred_point_download_bytes_=0u;
        last_host_contact_upload_bytes_=results.size_bytes();
        last_early_gu_touch_bytes_=0u;
        last_continuation_commands_=0u;
        last_candidate_dispatches_=0u;
        last_face_pair_scan_count_=0u;
        last_island_dispatches_=0u;
        last_remap_dispatches_=0u;
        island_deferred_body_remap_=false;
        island_deferred_joint_remap_=false;
        island_body_remap_={};
        rebuild_required_=false;
    }

    void enqueue(std::span<const native::GpuPcmBoxPair> requests,
                  std::span<native::GpuPcmBoxResult> output,
                  std::uint32_t shape_capacity,
                  std::uint32_t minimum_edge_capacity=0u,
                  bool defer_points=false,bool retained_schedule=false,
                  bool join_island_admission=false,
                  native::GpuDyContactTopologySource candidate_topology={},
                  std::pair<CudaDeviceAddressMap::Address,std::size_t> actor_words={},
                  RefreshMembership membership=RefreshMembership::Explicit) {
        const bool canonical=membership==RefreshMembership::Canonical;
        const bool counted=membership==RefreshMembership::Counted;
        const bool resident=canonical || counted;
        if(!resident && requests.size()!=output.size())
            throw std::invalid_argument("Source Sc GPU PCM result count mismatch");
        if(resident && (!defer_points || candidate_topology.handles.empty() || !candidate_topology.enabled ||
           output.size()!=candidate_topology.handles.size() ||
           !requests.empty() ||
           candidate_topology.handles.size()>std::numeric_limits<std::uint32_t>::max() ||
           !actor_words.first || !actor_words.second || actor_words.second%4u ||
           actor_words.second/4u>std::numeric_limits<std::uint32_t>::max()))
            throw std::invalid_argument("Resident PCM requires manager routes and a reserved output span");
        if(pcm_transaction_pending_)
            throw std::logic_error("Sc PCM frame advanced before its prior epoch committed");
        restore_rejected_epoch();
        advance_contact_epoch();
        publish_contact_order(candidate_topology);
        candidate_actor_words_=actor_words;
        last_island_contact_record_upload_bytes_=0u;
        witness_awaits_islands_=false;
        island_admission_in_witness_=false;
        // The contact result extent is independent of retained routing.
        published_pair_count_=0u;
        last_retained_pair_routing_=0u;
        last_route_source_visits_=0u;
        last_pair_upload_bytes_=0u;
        last_pair_upload_spans_=0u;
        last_contact_download_bytes_=0u;
        last_header_join_bytes_=0u;
        last_deferred_point_download_bytes_=0u;
        last_host_contact_upload_bytes_=0u;
        last_early_gu_touch_bytes_=0u;
        host_upload_pending_=false;
        island_work_ready_=false;
        island_candidate_contacts_={};
        island_deferred_body_remap_=false;
        island_deferred_joint_remap_=false;
        island_body_remap_={};
        pending_host_inputs_=false;
        deferred_points_pending_=false;
        deferred_points_in_numerical_=false;
        deferred_point_downloads_.clear();
        last_edge_history_copy_bytes_=0u;
        last_continuation_commands_=0u;
        last_candidate_dispatches_=0u;
        last_face_pair_scan_count_=0u;
        last_island_dispatches_=0u;
        last_remap_dispatches_=0u;
        FYZZ_PROFILE_COUNTER("pcm.gjk_staged",staged_gjk_?1u:0u);
        if(requests.empty() && !resident) {
            retained_route_plan_={};
            update_pcm_scratch(0u,0u);
            update_transient(journal_,journal_working_set_,0u);
            rebuild_required_=false;
            if(minimum_edge_capacity) {
                // CPU Gu can own the current contact epoch without a PCM
                // pair. Its touch records use the same resident journal.
                const auto bytes=source_allocation_bytes(
                    minimum_edge_capacity,240u);
                grow_edge_history(bytes);
                const auto initialized=static_cast<std::uint32_t>(
                    std::min<std::size_t>(
                        minimum_edge_capacity,published_edge_span_bytes_/240u));
                if(initialized<minimum_edge_capacity)
                    journal_stage_.append(stream_,addresses_,
                        SourceScContactHistoryNativeStage::Phase::Initialize,
                        edges_.getDevicePtr(),edges_.getDevicePtr(),
                        edges_.getDevicePtr(),witnesses_.getDevicePtr(),0u,minimum_edge_capacity,
                        initialized);
                pcm_transaction_pending_=true;
                journal_snapshot_={};
                epoch_edge_capacity_=minimum_edge_capacity;
                pending_edge_span_bytes_=
                    std::size_t(minimum_edge_capacity)*240u;
            }
            publish_contact_records(candidate_topology,device_edge_history_capacity());
            return;
        }
        if(!shape_capacity ||
           requests.size()>std::numeric_limits<std::uint32_t>::max())
            throw std::out_of_range("Source GPU PCM pair capacity overflow");
        const auto pair_count=static_cast<std::uint32_t>(
            canonical?candidate_topology.handles.size():requests.size());
        auto edge_capacity=std::max({minimum_edge_capacity,pair_route_capacity_,
            static_cast<std::uint32_t>(pair_host_.size())});
        const auto prior_plan=std::exchange(retained_route_plan_,RoutePlan{});
        // Complete resident refreshes use the canonical order without selection.
        const auto execution_capacity=counted
            ?static_cast<std::uint32_t>(candidate_topology.handles.size()):pair_count;
        bool shared_schedule=!counted && candidate_topology.handles.size()==pair_count;
        const bool reuse_schedule=!resident && retained_schedule && prior_plan.valid &&
            pair_inputs_valid_ && !reset_manifolds_ &&
            edge_capacity==pair_route_capacity_ && prior_plan.pair_count==pair_count &&
            (!prior_plan.shared_order || shared_schedule);
        bool has_gpu_requests=resident || reuse_schedule;
        if(!reuse_schedule)for(const auto& request:requests) {
            ++last_route_source_visits_;
            if(request.edge>source_pcm_refresh_edge_mask)
                throw std::out_of_range("Source Sc PCM refresh EdgeIndex overflow");
            edge_capacity=std::max(edge_capacity,request.edge+1u);
            has_gpu_requests|=!request.host_generated;
            shared_schedule&=!request.host_generated;
        }
        if(execution_capacity>edge_capacity || edge_capacity>source_pcm_refresh_edge_mask+1u)
            throw std::logic_error("PCM refresh exceeds source routing capacity");
        publish_contact_records(candidate_topology,std::max<std::size_t>(
            edge_capacity,published_edge_span_bytes_/240u));
        bool needs_continuation=resident?continuation_routes_!=0u:
            reuse_schedule && prior_plan.needs_continuation;
        bool has_device_witnesses=resident || reuse_schedule,has_host_witnesses=false;
        bool has_early_normals=false;
        std::uint32_t first_face_pair=resident?0u:
            reuse_schedule?prior_plan.first_face:pair_count;
        std::uint32_t face_pair_end=resident?(face_routes_?execution_capacity:0u):
            reuse_schedule?prior_plan.face_end:0u;
        bool clean_schedule=!resident && !reset_manifolds_;
        // Route slots follow the EdgeIndex lifetime, not refresh demand.
        const bool full_upload=!pair_inputs_valid_ || reset_manifolds_;
        if(has_gpu_requests && !reuse_schedule) {
            const auto route_bytes=source_pcm_route_bytes(edge_capacity);
            if(route_bytes>pairs_.getSize())
                pairs_.allocateCopyPrefixAsync(route_bytes,
                    full_upload?0u:std::size_t(pair_route_capacity_)*
                        sizeof(SourcePcmBoxPairNative),stream_,PX_FL);
            pair_host_.resize(edge_capacity);
            if(full_upload)pair_schedule_.clear();
            if(!shared_schedule && !counted) {
                const auto schedule_bytes=source_allocation_bytes(pair_count,4u);
                if(schedule_bytes>schedule_.getSize())
                    schedule_.allocateCopyPrefixAsync(schedule_bytes,
                        pair_schedule_.size()*sizeof(std::uint32_t),stream_,PX_FL);
            }
        }
        if(counted) {
            pair_schedule_.clear();
            const auto bytes=SourcePcmRefreshNativeStage::schedule_bytes(execution_capacity)+
                SourcePcmRefreshNativeStage::prefix_bytes(execution_capacity);
            if(bytes>schedule_.getSize())
                schedule_.allocateCopyPrefixAsync(bytes,0u,stream_,PX_FL);
            if(!refresh_indirect_address_) {
                const auto buffer=context_.create_buffer(SourcePcmRefreshNativeStage::indirect_bytes,
                    compute::MemoryPlacement::DeviceLocal);
                try {
                    refresh_indirect_address_=addresses_.register_slice(buffer,0u,
                        SourcePcmRefreshNativeStage::indirect_bytes);
                }catch(...) {
                    context_.destroy_buffer(buffer);
                    throw;
                }
                refresh_indirect_buffer_=buffer;
            }
        }
        if(shared_schedule) {
            // Complete GPU refreshes need no separate membership allocation.
            pair_schedule_.clear();
            if(schedule_.getSize())schedule_.deallocateDeferred();
        }
        const auto schedule_address=shared_schedule
            ?island_contact_order_.getDevicePtr():schedule_.getDevicePtr();
        const auto old_schedule_count=pair_schedule_.size();
        if(has_gpu_requests && !reuse_schedule && !shared_schedule && !counted)
            pair_schedule_.resize(pair_count);
        auto& dirty_slots=pair_dirty_slots_;
        auto& schedule_dirty=schedule_dirty_ordinals_;
        schedule_dirty.clear();
        if(reuse_schedule || (canonical && !full_upload))last_retained_pair_routing_=pair_count;
        if(!reuse_schedule && !resident)for(std::uint32_t i=0u;i<pair_count;++i) {
            ++last_route_source_visits_;
            const auto& request=requests[i];
            clean_schedule&=!request.plane_pair &&
                !request.host_generated && !request.early_host_normal;
            needs_continuation|=!request.candidate_complete;
            has_device_witnesses|=!request.host_generated;
            has_host_witnesses|=request.host_generated;
            has_early_normals|=!request.host_generated && request.early_host_normal;
            if(request.host_generated && !request.candidate_complete)
                throw std::logic_error(
                    "CPU source Gu cannot own GPU continuation pair");
            const bool expand_faces=!request.plane_pair && !request.host_generated &&
                request.candidate_capacity==4u && !request.candidate_complete;
            if(expand_faces) {
                first_face_pair=std::min(first_face_pair,i);
                face_pair_end=i+1u;
            }
            if(!request.manager_route) {
                if(request.candidate_complete && !request.plane_pair &&
                   request.candidate_capacity!=1u && request.candidate_capacity!=4u)
                    throw std::invalid_argument(
                        "Candidate-complete finite PCM requires bounded rounded geometry");
                if(request.first==request.second)
                    throw std::invalid_argument("Sc PCM pair references one actor twice");
                if(request.candidate_capacity!=1u &&
                   request.candidate_capacity!=4u && request.candidate_capacity!=16u)
                    throw std::invalid_argument(
                        "GPU PCM candidate count must match its geometry");
            }
            if(!request.manager_route && request.plane_pair &&
               (!std::isfinite(request.plane_height) ||
                !std::isfinite(request.contact_distance) ||
                request.contact_distance<0.0f))
                throw std::invalid_argument("Sc PCM plane descriptor is invalid");
            if(!has_gpu_requests) {
                if(!request.manager_route)invalidate_pair_route(request.edge);
                continue;
            }
            const auto resetting=request.reset_cache || reset_manifolds_;
            const auto host=request.host_generated?source_pcm_host_gu_bit:0u;
            const auto scheduled=request.edge|host;
            if(shared_schedule) {
                if(candidate_topology.handles[i]!=request.edge)
                    throw std::logic_error("Complete PCM refresh differs from Sc manager order");
            }else if(i>=old_schedule_count || pair_schedule_[i]!=scheduled) {
                pair_schedule_[i]=scheduled;
                schedule_dirty.push_back(i);
            }
            if(request.manager_route) {
                if(!full_upload)++last_retained_pair_routing_;
            }else {
                // Direct producer requests explicitly author their own routes.
                manager_routes_need_replay_=true;
                const auto first=request.plane_pair?0u:sc_.source_element_handle(request.first);
                const auto second=sc_.source_element_handle(request.second);
                if((!request.plane_pair && first>=shape_capacity) || second>=shape_capacity)
                    throw std::out_of_range("Source Sc PCM element outside original AABB capacity");
                const SourcePcmBoxPairNative next=request.plane_pair
                    ? SourcePcmBoxPairNative{
                        std::bit_cast<std::uint32_t>(request.plane_height),second,
                        std::bit_cast<std::uint32_t>(request.contact_distance),source_pcm_plane_bit}
                    : SourcePcmBoxPairNative{
                        first,second,expand_faces?1u:0u,request.candidate_capacity};
                if(!full_upload && !request.plane_pair &&
                   std::memcmp(&pair_host_[request.edge],&next,sizeof(next))==0)
                    ++last_retained_pair_routing_;
                write_pair_route(request.edge,next);
            }
            if(resetting && !request.host_generated)
                stage_cache_reset(request.edge,request.previously_touching);
        }
        if(has_device_witnesses) {
            pair_route_capacity_=edge_capacity;
            pair_inputs_valid_=true;
        }
        if(clean_schedule && has_device_witnesses)
            retained_route_plan_={first_face_pair,face_pair_end,pair_count,
                needs_continuation,true,shared_schedule};
        FYZZ_PROFILE_COUNTER("pcm.native_route_source_visits",last_route_source_visits_);
        FYZZ_PROFILE_COUNTER("pcm.retained_native_pair_routing",last_retained_pair_routing_);
        update_pcm_scratch(
            source_allocation_bytes(execution_capacity,
                has_device_witnesses?(defer_points?40u:32u):84u),
            needs_continuation?source_allocation_bytes(
                std::size_t(execution_capacity)+1u,4u):0u);
        // Only previously published EdgeIndex records belong to the
        // persistent Gu manifold. Capacity slack and the alignment pad
        // are not historical source contacts. Preserve the high-watermark
        // across dormant and temporarily excluded managers: their EdgeIndex
        // slots may be needed when their rigid actors wake again.
        const auto requested_edge_bytes=source_allocation_bytes(
            edge_capacity,240u);
        grow_edge_history(requested_edge_bytes);
        update_transient(journal_,journal_working_set_,
            source_allocation_bytes(execution_capacity,has_device_witnesses
                ?SourceScContactHistoryNativeStage::pcm_record_bytes
                :SourceScContactHistoryNativeStage::host_record_bytes));
        // Routing slots and refresh membership have independent lifetimes.
        auto& uploads=stream_.upload_scratch();
        if(has_device_witnesses) {
            const auto upload_dirty=[&](auto& dirty,const auto& records,auto address) {
                for(std::size_t cursor=0;cursor<dirty.size();) {
                    const auto first=dirty[cursor++];
                    auto end=first+1u;
                    while(cursor<dirty.size() && dirty[cursor]==end) {
                        ++end;
                        ++cursor;
                    }
                    const auto bytes=std::size_t(end-first)*sizeof(records[0]);
                    uploads.push_back({address+std::size_t(first)*sizeof(records[0]),
                        records.data()+first,bytes});
                    last_pair_upload_bytes_+=bytes;
                    ++last_pair_upload_spans_;
                }
            };
            std::sort(dirty_slots.begin(),dirty_slots.end());
            dirty_slots.erase(std::unique(dirty_slots.begin(),dirty_slots.end()),dirty_slots.end());
            upload_dirty(dirty_slots,pair_host_,pairs_.getDevicePtr());
            upload_dirty(schedule_dirty,pair_schedule_,schedule_address);
            // Full route writes already carry their reset word. Stable
            // routes submit only the changed four-byte flag field.
            std::sort(reset_edges_.begin(),reset_edges_.end());
            reset_edges_.erase(std::unique(reset_edges_.begin(),reset_edges_.end()),reset_edges_.end());
            for(const auto edge:reset_edges_) {
                const auto& route=pair_host_[edge];
                if((route.candidate_capacity&source_pcm_reset_cache_bit)==0u ||
                   std::binary_search(dirty_slots.begin(),dirty_slots.end(),edge))continue;
                uploads.push_back({pairs_.getDevicePtr()+
                    std::size_t(edge)*sizeof(route)+offsetof(SourcePcmBoxPairNative,candidate_capacity),
                    &route.candidate_capacity,sizeof(route.candidate_capacity)});
                last_pair_upload_bytes_+=sizeof(route.candidate_capacity);
                ++last_pair_upload_spans_;
            }
            dirty_slots.clear();
        }
        if(!uploads.empty())stream_.queue_uploads(uploads);
        // The upload owns the reset request until the device consumes it.
        if(has_device_witnesses) {
            for(const auto edge:reset_edges_)
                pair_host_[edge].candidate_capacity&=~(source_pcm_reset_cache_bit|source_pcm_prior_touch_bit);
            reset_edges_.clear();
        }
        reset_manifolds_=false;
        // The source EdgeIndex pool is allowed to grow beyond previously
        // committed history. Initialize only newly admitted records;
        // recycled slots retain their original PCM reset semantics.
        const auto initialized_edges=static_cast<std::uint32_t>(
            std::min<std::size_t>(edge_capacity,
                                 published_edge_span_bytes_/240u));
        if(initialized_edges<edge_capacity)
            journal_stage_.append(stream_,addresses_,
                SourceScContactHistoryNativeStage::Phase::Initialize,
                edges_.getDevicePtr(),edges_.getDevicePtr(),
                edges_.getDevicePtr(),witnesses_.getDevicePtr(),0u,edge_capacity,initialized_edges);
        const auto selected_args=counted?refresh_indirect_address_:0u;
        if(counted)
            refresh_stage_.append(stream_,addresses_,island_contact_order_.getDevicePtr(),
                island_contact_records_.getDevicePtr(),actor_words.first,pairs_.getDevicePtr(),
                schedule_address+SourcePcmRefreshNativeStage::schedule_bytes(execution_capacity),
                schedule_address,selected_args,execution_capacity,edge_capacity,
                static_cast<std::uint32_t>(actor_words.second/4u));
        if(has_device_witnesses)
            journal_snapshot_=journal_stage_.append_snapshot(stream_,addresses_,
                counted?SourceScContactHistoryNativeStage::Phase::SnapshotSelected:
                    SourceScContactHistoryNativeStage::Phase::Snapshot,
                schedule_address,edges_.getDevicePtr(),journal_.getDevicePtr(),
                witnesses_.getDevicePtr(),execution_capacity,edge_capacity,0u,
                counted?selected_args+SourcePcmRefreshNativeStage::journal_args_offset:0u);

        if(has_device_witnesses) {
            candidates_stage_.append(stream_,addresses_,
                transforms_.getDevicePtr(),geometry_.getDevicePtr(),
                pairs_.getDevicePtr(),schedule_address,results_.getDevicePtr(),
                edges_.getDevicePtr(),
                indirect_address_,witnesses_.getDevicePtr(),
                convex_vertices_.getDevicePtr(),convex_vertex_count_,
                execution_capacity,shape_capacity,edge_capacity,
                defer_points,contact_epoch_,selected_args);
            last_candidate_dispatches_=1u;
        }
        const auto before_continuation=stream_.commands().size();
        if(needs_continuation) {
            const auto selected_schedule=counted?schedule_address:0u;
            const auto compact_args=counted
                ?selected_args+SourcePcmRefreshNativeStage::compact_args_offset:0u;
            const auto append_gjk=[&](const SourcePcmEpaNativeStage& stage,
                                       std::uint32_t pass) {
                stage.append(stream_,addresses_,
                    transforms_.getDevicePtr(),geometry_.getDevicePtr(),
                    pairs_.getDevicePtr(),results_.getDevicePtr(),
                    edges_.getDevicePtr(),
                    work_.getDevicePtr(),indirect_address_,
                    witnesses_.getDevicePtr(),
                    convex_vertices_.getDevicePtr(),convex_vertex_count_,
                    execution_capacity,shape_capacity,edge_capacity,
                    0u,0u,0u,0u,pass,
                    defer_points?execution_capacity:0u,0u,
                    staged_gjk_?0u:selected_schedule,
                    counted && !staged_gjk_?selected_args+SourcePcmRefreshNativeStage::gjk_args_offset:0u);
            };
            if(staged_gjk_) {
                // Staged GJK consumes a compact, immutable input list.
                sparse_stage_.append(stream_,addresses_,
                    results_.getDevicePtr(),work_.getDevicePtr(),
                    indirect_address_,execution_capacity,selected_schedule,compact_args);
                // The GPU compacted status-3 list drives every staged GJK
                // pass. The list remains immutable until EPA work is rebuilt.
                const auto& advance=!convex_vertex_count_
                    ?*primitive_gjk_stage_:gjk_stage_;
                for(std::uint32_t pass=0u;pass<32u;++pass) {
                    append_gjk(advance,pass);
                    append_gjk(*gjk_reduce_stage_,pass);
                }
                append_gjk(advance,32u);
                append_gjk(*gjk_publish_stage_,32u);
                epa_pending_stage_.append(stream_,addresses_,
                    results_.getDevicePtr(),work_.getDevicePtr(),
                    indirect_address_,execution_capacity,selected_schedule,compact_args);
            }else {
                if(counted)sparse_stage_.append(stream_,addresses_,results_.getDevicePtr(),
                    work_.getDevicePtr(),indirect_address_,execution_capacity,
                    selected_schedule,compact_args,SourcePcmSparseEpaNativeStage::Operation::Reset);
                append_gjk(gjk_stage_,0u);
            }
            epa_stage_.append(stream_,addresses_,
                transforms_.getDevicePtr(),geometry_.getDevicePtr(),
                pairs_.getDevicePtr(),results_.getDevicePtr(),
                edges_.getDevicePtr(),
                work_.getDevicePtr(),indirect_address_,
                witnesses_.getDevicePtr(),
                convex_vertices_.getDevicePtr(),convex_vertex_count_,
                execution_capacity,shape_capacity,edge_capacity,
                convex_surface_.getDevicePtr(),convex_surface_bytes_,
                convex_faces_base_,convex_indices_base_,0u,
                defer_points?execution_capacity:0u);
            // Explicit schedules expose a face interval. Resident schedules
            // use lifecycle-owned face eligibility and device result ranks.
            if(first_face_pair<face_pair_end) {
                const auto span=face_pair_end-first_face_pair;
                last_face_pair_scan_count_=span;
                face_stage_.append(stream_,addresses_,
                    transforms_.getDevicePtr(),geometry_.getDevicePtr(),
                    pairs_.getDevicePtr(),
                    results_.getDevicePtr()+std::size_t(first_face_pair)*32u,
                    edges_.getDevicePtr(),
                    work_.getDevicePtr(),indirect_address_,
                    witnesses_.getDevicePtr(),
                    convex_vertices_.getDevicePtr(),convex_vertex_count_,
                    span,shape_capacity,edge_capacity,
                    convex_surface_.getDevicePtr(),convex_surface_bytes_,
                    convex_faces_base_,convex_indices_base_,0u,
                    defer_points?execution_capacity:0u,first_face_pair,
                    selected_schedule,selected_args);
            }
        }
        last_continuation_commands_=
            stream_.commands().size()-before_continuation;

        // Classification is compact; world witnesses occupy stable EdgeIndex slots.
        gpu_downloads_.clear();
        deferred_point_downloads_.clear();
        constexpr auto stride=sizeof(native::GpuPcmBoxResult);
        if(has_device_witnesses) {
            const auto mapped=addresses_.resolve(witnesses_.getDevicePtr(),
                std::size_t(edge_capacity)*stride);
            const auto header_count=counted?execution_capacity:pair_count;
            const auto headers=defer_points && header_count?addresses_.resolve(
                results_.getDevicePtr()+std::size_t(execution_capacity)*32u,
                std::size_t(header_count)*sizeof(PcmHeader)):CudaDeviceAddressMap::Resolved{};
            if(counted) {
                const auto count=addresses_.resolve(schedule_address,4u);
                gpu_downloads_.push_back({count.buffer,count.offset,nullptr,4u,true});
            }
            if(defer_points && !has_host_witnesses && !has_early_normals) {
                if(header_count)gpu_downloads_.push_back({headers.buffer,headers.offset,
                    nullptr,std::size_t(header_count)*sizeof(PcmHeader),true});
            }else for(std::size_t i=0u;i<pair_count;) {
                if(requests[i].host_generated) {
                    ++i;
                    continue;
                }
                const auto first=i;
                if(defer_points) {
                    do {
                        if(requests[i].early_host_normal) {
                            const auto offset=std::size_t(requests[i].edge)*stride+
                                offsetof(native::GpuPcmBoxResult,normal);
                            gpu_downloads_.push_back({
                                mapped.buffer,mapped.offset+offset,
                                &output[i].normal,sizeof(output[i].normal),false,
                                std::min(stride,offset)});
                        }
                        ++i;
                    }while(i<pair_count && !requests[i].host_generated);
                    gpu_downloads_.push_back({
                        headers.buffer,headers.offset+first*sizeof(PcmHeader),
                        nullptr,(i-first)*sizeof(PcmHeader),true});
                }else {
                    while(++i<pair_count && !requests[i].host_generated &&
                          requests[i].edge==requests[i-1u].edge+1u) {}
                    gpu_downloads_.push_back({
                        mapped.buffer,mapped.offset+std::size_t(requests[first].edge)*stride,
                        output.data()+first,(i-first)*stride});
                }
            }
        }
        pcm_transaction_pending_=true;
        result_pending_=true;
        pending_requests_=requests;
        pending_canonical_order_=canonical?candidate_topology.handles:std::span<const std::uint32_t>{};
        pending_output_=output;
        deferred_points_pending_=defer_points && !gpu_downloads_.empty();
        epoch_edge_capacity_=edge_capacity;
        host_only_epoch_=!has_device_witnesses;
        pending_host_inputs_=has_host_witnesses;
        pending_edge_span_bytes_=std::size_t(edge_capacity)*240u;
        // Early device admission shares the witness join. Start Gu now;
        // the island submission appends the compact admission bitmap.
        witness_awaits_islands_=join_island_admission && deferred_points_pending_;
        if(witness_awaits_islands_)stream_.submit();
        else if(!gpu_downloads_.empty())stream_.begin_fetch(gpu_downloads_);
        // Host-only PCM journals its touch words with the actual Gu upload.
    }
    // Source Sc produces bounded primitive witnesses independently of
    // general GPU PCM. Snapshot their uploads before the Sc witness join;
    // the Context owns both staging and the borrowed result buffers.
    // GPU Gu ordinals are not inspected until their readback completes.
    void enqueue_host_contacts(
            std::span<const native::GpuPcmBoxPair> requests,
            std::span<const native::GpuPcmBoxResult> output) {
        if(!result_pending_ || !pcm_transaction_pending_ ||
           host_upload_pending_ ||
           requests.data()!=pending_requests_.data() ||
           requests.size()!=pending_requests_.size() ||
           output.data()!=pending_output_.data() ||
           output.size()!=pending_output_.size())
            throw std::logic_error("Mixed source Gu admission is not the pending PCM epoch");
        auto& uploads=stream_.upload_scratch();
        std::size_t bytes=0u;
        constexpr auto stride=sizeof(native::GpuPcmBoxResult);
        for(std::size_t i=0u;i<requests.size();) {
            if(!requests[i].host_generated) {
                ++i;
                continue;
            }
            const auto first=i;
            do {
                validate_host_contact(requests[i],output[i]);
                ++i;
            }while(i<requests.size() && requests[i].host_generated &&
                   (host_only_epoch_ || requests[i].edge==requests[i-1u].edge+1u));
            const auto size=(i-first)*stride;
            uploads.push_back({
                host_only_epoch_?results_.getDevicePtr()+first*stride:
                    witnesses_.getDevicePtr()+std::size_t(requests[first].edge)*stride,
                output.data()+first,size});
            bytes+=size;
        }
        if(uploads.empty())
            throw std::logic_error("Mixed PCM epoch has no bounded CPU Gu records");
        stream_.queue_uploads(uploads);
        // Only host-only epochs snapshot touch here; mixed epochs have
        // already journaled their GPU and CPU contact history.
        const auto pair_count=static_cast<std::uint32_t>(requests.size());
        if(host_only_epoch_)
            journal_snapshot_=journal_stage_.append_snapshot(stream_,addresses_,
                SourceScContactHistoryNativeStage::Phase::PublishHostWithSnapshot,
                results_.getDevicePtr(),edges_.getDevicePtr(),journal_.getDevicePtr(),
                witnesses_.getDevicePtr(),pair_count,epoch_edge_capacity_,contact_epoch_);
        else journal_stage_.append(stream_,addresses_,
                SourceScContactHistoryNativeStage::Phase::PublishHostTouch,
                schedule_.getDevicePtr(),edges_.getDevicePtr(),journal_.getDevicePtr(),
                witnesses_.getDevicePtr(),pair_count,epoch_edge_capacity_,0u,contact_epoch_);
        last_host_contact_upload_bytes_=bytes;
        host_upload_pending_=true;
        // The next device consumer or collision-only commit owns submission.
    }

    // Legacy CPU Gu publishes only its existing EdgeIndex and physical
    // transition, never a second contact-manager or PCM witness. The
    // resident touch journal remains authoritative for both producers.
    void enqueue_cpu_gu_touches(
            std::span<const native::GpuGuTouchRecord> touches) {
        if(touches.empty())return;
        if(!pcm_transaction_pending_ || !device_contact_ready() ||
           gu_touch_count_ || touches.size()>std::numeric_limits<std::uint32_t>::max())
            throw std::logic_error("CPU Gu touch journal has no active PCM epoch");
        const auto capacity=device_edge_history_capacity();
        for(const auto& record:touches) {
            const auto bits=record.touch_bits;
            if(record.edge_index>=capacity ||
               (bits&~0x2ff03u)!=0u ||
               ((bits&0xff00u)!=0u && (bits&0x20000u)==0u) ||
               ((bits&0x20000u)!=0u &&
                ((bits&1u)!=0u)!=(((bits>>8u)&255u)!=0u)))
                throw std::out_of_range("CPU Gu touch exceeds resident EdgeIndex history");
        }
        const auto count=static_cast<std::uint32_t>(touches.size());
        const auto bytes=touches.size_bytes();
        update_gu_touch_storage(bytes);
        auto& uploads=stream_.upload_scratch();
        uploads.push_back({
            gu_touch_records_.getDevicePtr(),touches.data(),bytes});
        stream_.queue_uploads(uploads);
        journal_stage_.append(stream_,addresses_,
            SourceScContactHistoryNativeStage::Phase::PublishGuTouch,
            gu_touch_records_.getDevicePtr(),edges_.getDevicePtr(),
            gu_touch_journal_.getDevicePtr(),witnesses_.getDevicePtr(),count,capacity,
            0u,contact_epoch_);
        gu_touch_batch_generation_=stream_.command_batch_generation();
        gu_touch_count_=count;
        if(result_pending_)last_early_gu_touch_bytes_=bytes;
    }

    // Sc supplies only stable, typed endpoints and authored iteration
    // metadata. GPU PCM publishes actual touch on the same queue; the
    // accurate island stage consumes its resident history without a
    // host witness join or another contact-manager registry.
    template<class Edge>
    void enqueue_device_islands(
            std::span<const Edge> edges,
            std::span<const std::uint32_t> node_flags,
            SourceScDeviceIslandSources sources,bool early=false) {
        if(island_work_ready_ || !device_contact_ready())
            throw std::logic_error(
                "Device island admission requires one complete queued Gu epoch");
        island_admission_in_witness_=false;
        constexpr bool complete_candidates=std::is_same_v<Edge,native::GpuDyCandidateEdge>;
        const auto actor_words=complete_candidates?candidate_actor_words_:
            std::pair<CudaDeviceAddressMap::Address,std::size_t>{};
        const auto source_count=std::uint64_t(edges.size())+
            (complete_candidates?sources.contact_managers:0u);
        if(source_count>std::numeric_limits<std::uint32_t>::max() ||
           node_flags.size()>std::numeric_limits<std::uint32_t>::max())
            throw std::overflow_error("Device Sc island input exceeds 32-bit view");
        const auto bridge_words=std::uint64_t(sources.speculative_bridge_count)*2u;
        const auto wake_words=bridge_words+sources.speculative_seed_count;
        if((!sources.speculative_wake && wake_words) ||
           wake_words>node_flags.size() ||
           (complete_candidates && wake_words!=node_flags.size()))
            throw std::invalid_argument("Device Sc wake input is truncated");
        const auto node_count=static_cast<std::uint32_t>(
            complete_candidates?sources.actor_ids.size():node_flags.size()-wake_words);
        const auto edge_count=static_cast<std::uint32_t>(source_count);
        const auto edge_bytes=edges.size_bytes()+sources.actor_ids.size_bytes();
        if(complete_candidates!=(sources.edge_revision!=0u) ||
           complete_candidates!=!sources.actor_ids.empty() ||
           (complete_candidates && (sources.actor_ids.size()>sources.actor_slot_end ||
                                    sources.joint_sources!=edges.size() ||
                                    sources.contact_order.size()!=sources.contact_managers ||
                                    sources.full_descriptors!=0u ||
                                    sources.response_capacity<sources.joint_sources ||
                                    sources.response_capacity>edge_count ||
                                    (sources.singleton_contacts && sources.joint_sources!=0u))) ||
           (complete_candidates && (!actor_words.first ||
                actor_words.second<std::size_t(sources.actor_slot_end)*4u)) ||
           (!complete_candidates && sources.actor_slot_end))
            throw std::invalid_argument("Complete Sc graph lacks participating actor or edge identities");
        const auto edge_capacity=device_edge_history_capacity();
        if(complete_candidates && sources.contact_managers &&
           (sources.contact_records.empty() || sources.contact_records.size()>edge_capacity))
            throw std::invalid_argument("Sc contact records exceed the resident EdgeIndex extent");
        constexpr std::uint32_t invalid=0xffffffffu;
        const bool committed=island_roots_committed_;
        island_roots_committed_=false;
        const bool same_edges=committed &&
            node_count==island_node_count_ &&
            sources.contact_managers==island_contact_count_ &&
            edge_capacity==island_source_history_capacity_ &&
            edge_count==island_edge_count_ &&
            (sources.edge_revision!=0u
                ?sources.edge_revision==island_edge_revision_
                :island_edge_revision_==0u &&
                    edges.size()==island_edge_snapshot_.size() &&
                    (edges.empty() || std::memcmp(edges.data(),
                        island_edge_snapshot_.data(),edges.size_bytes())==0));
        // Contact membership and response classification do not change
        // the retained joint and participating-actor input.
        const bool same_edge_input=same_edges ||
            (complete_candidates && committed && sources.actor_roster_retained &&
             island_edge_revision_!=0u && node_count==island_node_count_ &&
             sources.joint_sources==island_joint_count_);
        island_edges_reused_=same_edges;
        if(sources.pcm_capacity.sources>sources.contact_managers)
            throw std::logic_error("Sc PCM capacity exceeds candidate extent");
        island_pcm_capacity_=sources.pcm_capacity;
        std::uint32_t response_capacity=island_response_capacity_;
        bool singleton_contacts=island_edge_singleton_;
        if(!same_edges) {
            if constexpr(complete_candidates) {
                // Complete candidates already carry Sc's authored classification.
                response_capacity=sources.response_capacity;
                singleton_contacts=sources.singleton_contacts;
                island_node_degree_.clear();
                island_exclusive_contacts_.clear();
                if(!island_edge_snapshot_.empty())
                    std::vector<SourceScDeviceIslandEdge>{}.swap(island_edge_snapshot_);
            }else {
                response_capacity=0u;
                singleton_contacts=true;
                island_node_degree_.assign(node_count,0u);
                island_exclusive_contacts_.assign(sources.contact_managers,0u);
                for(const auto& edge:edges) {
                    if(edge.edge_index==invalid ||
                       (edge.kind&~(source_sc_device_island_joint_bit|
                                     source_sc_device_island_no_response_bit|
                                     source_sc_device_island_reverse_contact_bit|
                                     source_sc_device_island_device_joint_bit|
                                     source_sc_device_island_kinematic_awake_bit|
                                     source_sc_device_island_retained_contact_bit))!=0u ||
                       ((edge.kind&source_sc_device_island_retained_contact_bit)!=0u &&
                        (edge.kind&(source_sc_device_island_joint_bit|
                                    source_sc_device_island_kinematic_awake_bit))!=0u) ||
                       ((edge.kind&source_sc_device_island_kinematic_awake_bit)!=0u &&
                        ((edge.node_a==invalid)==(edge.node_b==invalid))) ||
                       ((edge.kind&source_sc_device_island_device_joint_bit)!=0u &&
                        (edge.kind&source_sc_device_island_joint_bit)==0u) ||
                       ((edge.kind&source_sc_device_island_reverse_contact_bit)!=0u &&
                        (edge.kind&source_sc_device_island_joint_bit)!=0u) ||
                       ((edge.kind&source_sc_device_island_joint_bit)==0u &&
                        edge.edge_index>=edge_capacity) ||
                       (edge.node_a!=invalid && edge.node_a>=node_count) ||
                       (edge.node_b!=invalid && edge.node_b>=node_count))
                        throw std::invalid_argument("Device Sc island edge is not admitted");
                    if((edge.kind&source_sc_device_island_no_response_bit)==0u)
                        ++response_capacity;
                    // Explicit subgraphs do not contain every counted interaction.
                    if(edge.node_a!=invalid && island_node_degree_[edge.node_a]<2u)
                        ++island_node_degree_[edge.node_a];
                    if(edge.node_b!=invalid && edge.node_b!=edge.node_a &&
                       island_node_degree_[edge.node_b]<2u)
                        ++island_node_degree_[edge.node_b];
                }
                for(const auto& edge:edges) {
                    const bool a=edge.node_a!=invalid,b=edge.node_b!=invalid;
                    const bool contact=(edge.kind&source_sc_device_island_joint_bit)==0u;
                    const bool isolated=(a || b) &&
                        (!a || island_node_degree_[edge.node_a]==1u) &&
                        (!b || island_node_degree_[edge.node_b]==1u);
                    singleton_contacts &= contact && a!=b && isolated;
                    if(contact && edge.source_index<sources.contact_managers && isolated &&
                       (edge.kind&source_sc_device_island_no_response_bit)==0u)
                        island_exclusive_contacts_[edge.source_index]=1u;
                }
                island_edge_snapshot_.assign(edges.begin(),edges.end());
            }
            island_edge_singleton_=singleton_contacts;
            island_edge_revision_=sources.edge_revision;
            island_source_history_capacity_=edge_capacity;
        }
        const bool same_nodes=committed && sources.node_revision!=0u &&
            sources.node_revision==island_node_revision_ &&
            node_count==island_node_count_ &&
            node_flags.size()==island_node_words_;
        if(!same_nodes) {
            if constexpr(!complete_candidates) {
                bool singleton_nodes=true;
                for(const auto word:node_flags.first(node_count)) {
                    if((word&0xfff00000u)!=0u ||
                       ((word&source_sc_device_island_nonresponding_bit)==0u &&
                        (word&0xffu)==0u))
                        throw std::invalid_argument("Device Sc node iterations invalid");
                    singleton_nodes &=
                        (word&source_sc_device_island_contact_task_bit)!=0u &&
                        (word&source_sc_device_island_nonresponding_bit)==0u;
                }
                if(sources.speculative_wake) {
                    for(const auto node:node_flags.subspan(node_count,
                                                          bridge_words))
                        if(node>=node_count ||
                           (node_flags[node]&source_sc_device_island_nonresponding_bit)!=0u)
                            throw std::invalid_argument("Device Sc pre-loss edge endpoint invalid");
                }
                island_node_singleton_=singleton_nodes;
            }
            island_node_revision_=sources.node_revision;
            island_node_words_=node_flags.size();
        }
        // Canonical Sc nodes are responding dynamics requiring a contact task.
        island_singleton_contact_topology_=singleton_contacts &&
            (complete_candidates || island_node_singleton_) && response_capacity!=0u;
        bool retain_roots=committed &&
            node_count==island_node_count_ && edge_count==island_edge_count_ &&
            sources.contact_managers==island_contact_count_ &&
            response_capacity==island_response_capacity_;
        island_layout_=SourceScDeviceIslandLayout::for_counts(
            node_count,edge_count,sources.contact_managers,response_capacity,
            sources.actor_slot_end,complete_candidates && sources.pcm_capacity.sources
                ?edge_capacity:0u);
        island_deferred_body_remap_=false;
        island_deferred_joint_remap_=false;
        island_body_remap_={};
        island_node_count_=node_count;
        island_edge_count_=edge_count;
        island_response_capacity_=response_capacity;
        island_contact_count_=sources.contact_managers;
        island_joint_count_=early?sources.joint_sources:0u;
        // Replacement starts a fresh graph; stable layouts retain their
        // connectivity until sustained lower demand warrants contraction.
        if(update_transient(island_work_,island_working_set_,island_layout_.bytes))
            retain_roots=false;
        CudaDeviceAddressMap::Address source_edges=0u,source_nodes=0u;
        last_island_source_direct_bytes_=0u;
        last_island_source_upload_bytes_=0u;
        last_island_source_retained_bytes_=0u;
        if(island_edge_input_.direct()) {
            if(edge_bytes) {
                if(same_edge_input && island_edge_input_.retain(edge_bytes)) {
                    source_edges=island_edge_input_.address();
                    last_island_source_retained_bytes_=edge_bytes;
                }else {
                    source_edges=island_edge_input_.write_pair(
                        edges.data(),edges.size_bytes(),sources.actor_ids.data(),
                        sources.actor_ids.size_bytes(),edges.size_bytes());
                    last_island_source_direct_bytes_+=edge_bytes;
                }
            }else island_edge_input_.observe_idle();
            if(!node_flags.empty()) {
                if(same_nodes && island_node_input_.retain(node_flags.size_bytes())) {
                    source_nodes=island_node_input_.address();
                    last_island_source_retained_bytes_+=node_flags.size_bytes();
                }else {
                    source_nodes=island_node_input_.write(
                        node_flags.data(),node_flags.size_bytes());
                    last_island_source_direct_bytes_+=node_flags.size_bytes();
                }
            }else island_node_input_.observe_idle();
        }else {
            const bool replaced=update_transient(
                island_edges_,island_edges_working_set_,edge_bytes);
            const bool nodes_replaced=update_transient(
                island_nodes_,island_nodes_working_set_,node_flags.size_bytes());
            if(edge_bytes)source_edges=island_edges_.getDevicePtr();
            if(!node_flags.empty())source_nodes=island_nodes_.getDevicePtr();
            auto& uploads=stream_.upload_scratch();
            if(edge_bytes) {
                if(same_edge_input && !replaced)
                    last_island_source_retained_bytes_=edge_bytes;
                else {
                    if(!edges.empty())uploads.push_back({
                        source_edges,edges.data(),edges.size_bytes()});
                    if(!sources.actor_ids.empty())uploads.push_back({
                        source_edges+edges.size_bytes(),sources.actor_ids.data(),
                        sources.actor_ids.size_bytes()});
                    last_island_source_upload_bytes_+=edge_bytes;
                }
            }
            if(!node_flags.empty()) {
                if(same_nodes && !nodes_replaced)
                    last_island_source_retained_bytes_+=node_flags.size_bytes();
                else {
                    uploads.push_back({
                        source_nodes,node_flags.data(),node_flags.size_bytes()});
                    last_island_source_upload_bytes_+=node_flags.size_bytes();
                }
            }
            if(!uploads.empty())stream_.queue_uploads(uploads);
        }
        // PCM and island admission borrow the same resident candidate topology.
        std::pair<CudaDeviceAddressMap::Address,std::size_t> contact_words{},order_words{};
        if constexpr(!complete_candidates) {
            last_island_contact_record_upload_bytes_=0u;
            last_island_contact_order_upload_bytes_=0u;
            last_island_contact_order_copy_bytes_=0u;
        }else if(sources.contact_managers) {
            const auto record_bytes=std::size_t(edge_capacity)*sizeof(native::GpuDyCandidateContact);
            const auto order_bytes=sources.contact_order.size_bytes();
            if(island_contact_order_count_!=sources.contact_order.size() ||
               island_contact_record_count_!=sources.contact_records.size())
                throw std::logic_error("Sc candidate topology was not published before PCM");
            contact_words={island_contact_records_.getDevicePtr(),record_bytes};
            order_words={island_contact_order_.getDevicePtr(),order_bytes};
            last_island_source_upload_bytes_+=last_island_contact_record_upload_bytes_+
                last_island_contact_order_upload_bytes_;
            last_island_source_retained_bytes_+=sources.contact_records.size_bytes()-
                last_island_contact_record_upload_bytes_+order_bytes-
                last_island_contact_order_upload_bytes_;
        }
        if(!contact_words.first)retire_contact_topology();
        FYZZ_PROFILE_COUNTER("sc.contact_topology_record_upload_bytes",
            last_island_contact_record_upload_bytes_);
        FYZZ_PROFILE_COUNTER("sc.contact_order_upload_bytes",
            last_island_contact_order_upload_bytes_);
        FYZZ_PROFILE_COUNTER("sc.contact_order_copy_bytes",
            last_island_contact_order_copy_bytes_);
        const auto before_islands=stream_.commands().size();
        island_stage_.append(stream_,addresses_,
            source_edges,device_edge_history_address(),source_nodes,
            island_work_.getDevicePtr(),indirect_address_,
            node_count,edge_count,edge_capacity,sources,island_layout_,retain_roots,
            same_edges && retain_roots,actor_words,contact_words,order_words,
            contact_epoch_);
        last_island_dispatches_=stream_.commands().size()-before_islands;
        // Early admission starts before Sc's GPU witness join. Its
        // submission remains ordered with PCM and later Dy remapping,
        // without creating another CPU observation or host fence.
        island_candidate_contacts_={
            sources.contact_records,sources.contact_order,island_exclusive_contacts_};
        island_work_ready_=true;
        if(early && witness_awaits_islands_) {
            const auto words=device_island_admission_words();
            const auto mapped=addresses_.resolve(
                island_work_.getDevicePtr()+island_layout_.contact_admissions,
                words.size_bytes());
            gpu_downloads_.push_back({mapped.buffer,mapped.offset,words.data(),
                                     words.size_bytes()});
            stream_.begin_fetch(gpu_downloads_);
            gpu_downloads_.pop_back();
            island_admission_in_witness_=true;
            witness_awaits_islands_=false;
        }else if(early)stream_.submit();
    }
    void discard_device_islands() noexcept {
        island_work_ready_=false;
        island_candidate_contacts_={};
        island_roots_committed_=false;
        island_deferred_body_remap_=false;
        island_deferred_joint_remap_=false;
        island_body_remap_={};
    }
    std::span<const std::uint32_t> device_island_body_remap() const noexcept {
        return island_work_ready_?island_body_remap_:
            std::span<const std::uint32_t>{};
    }
    bool device_island_deferred_body_remap() const noexcept {
        return island_work_ready_ && island_deferred_body_remap_;
    }
    bool device_island_deferred_joint_remap() const noexcept {
        return island_work_ready_ && island_deferred_joint_remap_;
    }
    std::uint32_t device_island_joint_source_count() const noexcept {
        return island_work_ready_?island_joint_count_:0u;
    }
    bool last_deferred_body_remap() const noexcept {
        return island_deferred_body_remap_;
    }
    bool last_deferred_joint_remap() const noexcept {
        return island_deferred_joint_remap_;
    }
    CudaDeviceAddressMap::Address device_island_work_address() const noexcept {
        return island_work_ready_?island_work_.getDevicePtr():0u;
    }
    SourceScDeviceIslandLayout device_island_layout() const noexcept {
        return island_work_ready_?island_layout_:SourceScDeviceIslandLayout{};
    }
    std::uint32_t device_island_response_capacity() const noexcept {
        return island_work_ready_?island_response_capacity_:0u;
    }
    bool device_island_singleton_contact_topology() const noexcept {
        return island_work_ready_ && island_singleton_contact_topology_;
    }
    bool device_island_edges_reused() const noexcept {
        return island_work_ready_ && island_edges_reused_;
    }
    SourceScContactExclusivity device_island_exclusive_contacts() const noexcept {
        return island_work_ready_?island_candidate_contacts_:
            SourceScContactExclusivity{};
    }
    native::GpuDyPcmNumericalCapacity device_island_pcm_capacity() const noexcept {
        return island_work_ready_?island_pcm_capacity_:native::GpuDyPcmNumericalCapacity{};
    }
    std::span<std::uint32_t> device_island_admission_words() {
        if(!island_work_ready_)
            throw std::logic_error("Sc admission publication has no device graph");
        island_admission_words_.resize(
            (island_layout_.contact_publication_count-island_layout_.contact_admissions)/4u+
            (island_contact_count_!=0u));
        return island_admission_words_;
    }
    bool device_island_admission_in_witness() const noexcept {
        return island_work_ready_ && island_admission_in_witness_;
    }
    std::uint32_t device_island_contact_capacity() const noexcept {
        return island_work_ready_?island_contact_count_:0u;
    }
    std::optional<compute::DispatchIndirectArgs>
    device_island_indirect_args() const noexcept {
        if(!island_work_ready_)return std::nullopt;
        return compute::DispatchIndirectArgs{indirect_buffer_,0u};
    }

    bool needs_witness_before_point_dma() const noexcept {
        return result_pending_ && deferred_points_pending_;
    }
    std::span<const compute::DownloadSpan> deferred_point_downloads() const noexcept {
        return deferred_points_pending_ ?
            std::span<const compute::DownloadSpan>(deferred_point_downloads_) :
            std::span<const compute::DownloadSpan>{};
    }
    void mark_deferred_points_in_numerical() {
        if(!deferred_points_pending_ || deferred_points_in_numerical_)
            throw std::logic_error("Source PCM point fetch has no pending numerical consumer");
        deferred_points_in_numerical_=true;
    }
    void finish_deferred_points(bool numerical_complete=false) {
        if(!deferred_points_pending_)return;
        if(deferred_points_in_numerical_) {
            if(!numerical_complete)
                throw std::logic_error("Source PCM point publication precedes Dy completion");
        }else stream_.fetch(deferred_point_downloads_);
        for(const auto& span:deferred_point_downloads_) {
            last_contact_download_bytes_+=span.bytes;
            last_deferred_point_download_bytes_+=span.bytes;
        }
        deferred_point_downloads_.clear();
        deferred_points_in_numerical_=false;
        deferred_points_pending_=false;
    }
    std::span<const native::GpuPcmBoxResult> finish() {
        if(!result_pending_)
            throw std::logic_error("Source PCM join has no queued epoch");
        const auto requests=pending_requests_;
        const bool counted=journal_snapshot_.selected_count!=0u;
        const bool canonical=!pending_canonical_order_.empty();
        const bool resident=counted || canonical;
        auto pair_count=static_cast<std::uint32_t>(
            canonical?pending_canonical_order_.size():requests.size());
        // General GPU PCM and host Gu occupy disjoint source ordinals.
        // Sc needs the GPU witnesses now, not the CPU Gu device upload.
        // The independent CPU Gu upload was already queued after the
        // witness DMA; only the earlier GPU result is a host dependency.
        // CPU-origin witnesses are already available to Sc. Their
        // device upload and touch journal remain ordered for Dy and commit.
        if(witness_awaits_islands_) {
            stream_.begin_fetch(gpu_downloads_);
            witness_awaits_islands_=false;
        }
        const auto defer=deferred_points_pending_;
        std::optional<compute::Context::ReadbackLease> headers;
        if(!gpu_downloads_.empty()) {
            if(defer)headers.emplace(stream_.acquire_fetch());
            else stream_.finish_fetch();
        }
        for(const auto& span:gpu_downloads_) {
            last_contact_download_bytes_+=span.bytes;
            if(deferred_points_pending_)
                last_header_join_bytes_+=span.bytes;
        }
        std::size_t header_span=0u;
        std::span<const std::uint8_t> header_bytes;
        if(counted) {
            const auto bytes=headers->view(header_span++);
            if(bytes.size()!=sizeof(pair_count))
                throw std::logic_error("Counted PCM publication count extent is invalid");
            std::memcpy(&pair_count,bytes.data(),sizeof(pair_count));
            if(pair_count>pending_output_.size())
                throw std::logic_error("Counted PCM selection exceeds its output reservation");
            // One ordered readback reserves the maximum header extent;
            // only the GPU-selected prefix belongs to this epoch.
            header_bytes=headers->view(header_span++).first(
                std::size_t(pair_count)*sizeof(PcmHeader));
        }
        const auto output=pending_output_.first(pair_count);
        std::size_t run_begin=pair_count;
        constexpr auto stride=sizeof(native::GpuPcmBoxResult);
        const auto mapped=defer?addresses_.resolve(witnesses_.getDevicePtr(),
            std::size_t(epoch_edge_capacity_)*stride):CudaDeviceAddressMap::Resolved{};
        const auto finish_run=[&](std::size_t end) {
            if(run_begin==pair_count)return;
            const auto touch_bytes=!resident && requests[run_begin].early_host_normal
                ?offsetof(native::GpuPcmBoxResult,points)
                :offsetof(native::GpuPcmBoxResult,normal);
            const auto tail=offsetof(native::GpuPcmBoxResult,points)+
                output[end-1u].count()*sizeof(native::GpuPcmBoxWorldPoint);
            const auto bytes=(end-run_begin-1u)*stride+tail-touch_bytes;
            const auto offset=std::size_t(output[run_begin].edge)*stride+touch_bytes;
            deferred_point_downloads_.push_back({
                mapped.buffer,mapped.offset+offset,
                reinterpret_cast<std::uint8_t*>(output.data()+run_begin)+
                    touch_bytes,bytes,false,
                std::min(stride,offset)});
            run_begin=pair_count;
        };
        for(std::uint32_t i=0u;i<pair_count;++i) {
            auto& stored=output[i];
            const bool host_generated=!resident && requests[i].host_generated;
            const bool early_host_normal=!resident && requests[i].early_host_normal;
            if(defer && !host_generated) {
                if(header_bytes.empty()) {
                    while(header_span<gpu_downloads_.size() &&
                          !gpu_downloads_[header_span].mapped_view)
                        ++header_span;
                    if(header_span==gpu_downloads_.size())
                        throw std::logic_error("Source PCM witness headers are incomplete");
                    header_bytes=headers->view(header_span++);
                }
                if(header_bytes.size()<sizeof(PcmHeader))
                    throw std::logic_error("Source PCM witness header extent is invalid");
                std::memcpy(&stored,header_bytes.data(),sizeof(PcmHeader));
                header_bytes=header_bytes.subspan(sizeof(PcmHeader));
                if(!early_host_normal)stored.normal={};
            }
            const auto selected_count=
                stored.selected_and_regenerated()&0x7fffffffu;
            const bool regenerated=
                (stored.selected_and_regenerated()&0x80000000u)!=0u;
            const auto expected_edge=counted?epoch_edge_capacity_:
                canonical?pending_canonical_order_[i]:requests[i].edge;
            if((counted?stored.edge>=expected_edge:stored.edge!=expected_edge) ||
               stored.status()!=0u ||
               selected_count>4u || stored.cached_count()>4u ||
               selected_count>stored.cached_count() ||
               (regenerated && selected_count!=stored.cached_count()) ||
               stored.count()>stored.cached_count() ||
               ((stored.touch_transition()==native::GpuPcmTouchTransition::Found ||
                 stored.touch_transition()==native::GpuPcmTouchTransition::Persists)
                  != (stored.count()>0u)))
                throw std::logic_error(
                    "Source GPU PCM publication disagrees with original Sc manager"
                    " pair=" + std::to_string(i) +
                    " edge=" + std::to_string(stored.edge) +
                    (counted?" edge_capacity=":" expected=") +
                    std::to_string(expected_edge) +
                    " status=" + std::to_string(stored.status()) +
                    " count=" + std::to_string(stored.count()) +
                    " cached=" + std::to_string(stored.cached_count()) +
                    " selected=" + std::to_string(selected_count) +
                    " regenerated=" + std::to_string(regenerated) +
                    " transition=" + std::to_string(
                        static_cast<std::uint32_t>(stored.touch_transition())));
            if(defer) {
                if(host_generated) {
                    finish_run(i);
                }else if(stored.count()==0u)
                    finish_run(i);
                else {
                    if(run_begin!=pair_count &&
                       ((!resident && requests[run_begin].early_host_normal!=early_host_normal) ||
                        stored.edge!=output[i-1u].edge+1u))
                        finish_run(i);
                    if(run_begin==pair_count)run_begin=i;
                }
            }
        }
        if(defer) {
            if(!header_bytes.empty() ||
               std::any_of(gpu_downloads_.begin()+header_span,gpu_downloads_.end(),
                           [](const auto& span) { return span.mapped_view; }))
                throw std::logic_error("Source PCM witness headers exceed source managers");
            finish_run(pair_count);
            deferred_points_pending_=!deferred_point_downloads_.empty();
        }
        // CPU Gu is queued independently of the GPU witness readback.
        if(pending_host_inputs_ && !host_upload_pending_)
            throw std::logic_error("Mixed PCM host Gu was not admitted before fetch");
        published_pair_count_=pair_count;
        result_pending_=false;
        pending_host_inputs_=false;
        pending_requests_={};
        pending_canonical_order_={};
        pending_output_={};
        rebuild_required_=false;
        return output;
    }
    // GPU task admission consumes the queued numerical stream without
    // joining its host witness DMA. Mixed epochs become complete only
    // after their bounded CPU Gu upload enters the same ordered queue.
    // A rejected transaction invalidates the view immediately.
    bool device_contact_ready() const noexcept {
        return !restore_pending_ &&
            (!rebuild_required_ || pcm_transaction_pending_) &&
            (!result_pending_ || !pending_host_inputs_ || host_upload_pending_);
    }
    std::uint32_t device_contact_pair_count() const noexcept {
        if(!device_contact_ready())return 0u;
        // Before a counted join, only the reserved extent is known.
        // EdgeIndex-addressed device consumers use resident history.
        return result_pending_?(journal_snapshot_.selected_count
            ?journal_snapshot_.records:static_cast<std::uint32_t>(pending_output_.size())):
            published_pair_count_;
    }
    CudaDeviceAddressMap::Address device_contact_stream_address() const noexcept {
        return device_edge_history_capacity()?witnesses_.getDevicePtr():0u;
    }
    // Dormant managers can retain their last committed physical touch
    // even when no new PCM pair is admitted this frame. The journal
    // high-watermark and the last published EdgeIndex prefix coexist.
    std::uint32_t device_edge_history_capacity() const noexcept {
        if(!device_contact_ready())return 0u;
        const auto published=static_cast<std::uint32_t>(
            published_edge_span_bytes_/240u);
        return pcm_transaction_pending_
            ?std::max(published,epoch_edge_capacity_):published;
    }
    CudaDeviceAddressMap::Address device_edge_history_address() const noexcept {
        return device_edge_history_capacity()?edges_.getDevicePtr():0u;
    }
    std::size_t last_pair_upload_bytes() const noexcept {
        return last_pair_upload_bytes_;
    }
    std::size_t last_pair_upload_spans() const noexcept {
        return last_pair_upload_spans_;
    }
    std::size_t last_retained_pair_routing() const noexcept {
        return last_retained_pair_routing_;
    }
    std::size_t last_route_source_visits() const noexcept {
        return last_route_source_visits_;
    }
    std::size_t last_contact_download_bytes() const noexcept {
        return last_contact_download_bytes_;
    }
    std::size_t last_header_join_bytes() const noexcept {
        return last_header_join_bytes_;
    }
    std::size_t last_deferred_point_download_bytes() const noexcept {
        return last_deferred_point_download_bytes_;
    }
    std::size_t last_host_contact_upload_bytes() const noexcept {
        return last_host_contact_upload_bytes_;
    }
    std::size_t last_early_gu_touch_bytes() const noexcept {
        return last_early_gu_touch_bytes_;
    }
    std::size_t last_edge_history_copy_bytes() const noexcept {
        return last_edge_history_copy_bytes_;
    }
    std::size_t last_continuation_commands() const noexcept {
        return last_continuation_commands_;
    }
    std::size_t last_candidate_dispatches() const noexcept {
        return last_candidate_dispatches_;
    }
    std::size_t last_face_pair_scan_count() const noexcept {
        return last_face_pair_scan_count_;
    }
    std::size_t last_island_dispatches() const noexcept {
        return last_island_dispatches_;
    }
    std::size_t last_island_source_direct_bytes() const noexcept {
        return last_island_source_direct_bytes_;
    }
    std::size_t last_island_source_upload_bytes() const noexcept {
        return last_island_source_upload_bytes_;
    }
    std::size_t last_island_source_retained_bytes() const noexcept {
        return last_island_source_retained_bytes_;
    }
    std::size_t last_remap_dispatches() const noexcept {
        return last_remap_dispatches_;
    }
    std::size_t pcm_scratch_capacity() const noexcept {
        return results_.getSize()+work_.getSize();
    }
    std::size_t pcm_route_storage_capacity() const noexcept {
        return pairs_.getSize()+schedule_.getSize();
    }
    std::size_t pcm_transaction_storage_capacity() const noexcept {
        return journal_.getSize();
    }
    std::size_t gu_touch_storage_capacity() const noexcept {
        return gu_touch_records_.getSize()+gu_touch_journal_.getSize();
    }
    std::size_t island_storage_capacity() const noexcept {
        return island_work_.getSize()+island_edges_.getSize()+
            island_contact_records_.getSize()+island_contact_order_.getSize()+
            island_next_contact_order_.getSize()+island_nodes_.getSize()+island_edge_input_.capacity()+
            island_node_input_.capacity();
    }
private:
    friend struct SourceScDeviceIslandFixture;
    void stage_cache_reset(std::uint32_t edge,bool prior_touch) {
        auto& flags=pair_host_[edge].candidate_capacity;
        if((flags&source_pcm_reset_cache_bit)==0u)reset_edges_.push_back(edge);
        flags=(flags&~source_pcm_prior_touch_bit)|source_pcm_reset_cache_bit|
            (prior_touch?source_pcm_prior_touch_bit:0u);
    }
    // The authored finite route already encodes the continuation class:
    // clipping (16), general support (policy 1), or bounded primitives.
    static bool route_needs_faces(const SourcePcmBoxPairNative& route) noexcept {
        return !(route.candidate_capacity&source_pcm_plane_bit) &&
            route.geometry_policy==1u;
    }
    static bool route_needs_continuation(const SourcePcmBoxPairNative& route) noexcept {
        return route_needs_faces(route) ||
            (!(route.candidate_capacity&source_pcm_plane_bit) &&
             (route.candidate_capacity&source_pcm_candidate_capacity_mask)==16u);
    }
    void write_pair_route(std::uint32_t edge,const SourcePcmBoxPairNative& route) {
        if(edge>=pair_host_.size())pair_host_.resize(std::size_t(edge)+1u);
        auto& packed=pair_host_[edge];
        if(std::memcmp(&packed,&route,sizeof(route))==0)return;
        pair_dirty_slots_.push_back(edge);
        continuation_routes_-=route_needs_continuation(packed);
        face_routes_-=route_needs_faces(packed);
        continuation_routes_+=route_needs_continuation(route);
        face_routes_+=route_needs_faces(route);
        packed=route;
    }
    void invalidate_pair_route(std::uint32_t edge) noexcept {
        retained_route_plan_={};
        manager_routes_need_replay_=true;
        retire_manager_route(edge);
    }
    bool update_transient(physx::PxgCudaBuffer& buffer,
                          FrameWorkingSet& working_set,std::size_t bytes) {
        const auto capacity=buffer.getSize();
        if(!bytes && !capacity)return false;
        if(working_set.should_contract(bytes,capacity)) {
            if(bytes)buffer.resizeCopyPrefixAsync(bytes,0u,stream_,PX_FL);
            else buffer.deallocateDeferred();
        }else if(bytes>capacity)
            buffer.allocateCopyPrefixAsync(bytes,0u,stream_,PX_FL);
        const bool replaced=buffer.getSize()!=capacity;
        if(replaced)working_set.reset();
        return replaced;
    }

    void update_gu_touch_storage(std::size_t bytes) {
        update_transient(gu_touch_records_,gu_records_working_set_,bytes);
        update_transient(gu_touch_journal_,gu_journal_working_set_,bytes);
    }

    void update_pcm_scratch(std::size_t result_bytes,
                            std::size_t work_bytes) {
        update_transient(results_,result_working_set_,result_bytes);
        update_transient(work_,continuation_working_set_,work_bytes);
    }

    void publish_contact_records(native::GpuDyContactTopologySource source,
                                 std::size_t edge_capacity) {
        if(source.handles.empty())return;
        if(source.records.empty() || source.records.size()>edge_capacity)
            throw std::logic_error("Sc contact records exceed the resident EdgeIndex extent");
        constexpr auto stride=sizeof(native::GpuDyCandidateContact);
        const auto record_bytes=std::size_t(edge_capacity)*stride;
        const auto prior_records=island_contact_record_count_;
        const bool preserve=island_roots_committed_ && prior_records!=0u &&
            !source.rebuild;
        island_contact_records_.allocateCopyPrefixAsync(record_bytes,
            preserve?prior_records*stride:0u,stream_,PX_FL);
        const auto base=island_contact_records_.getDevicePtr();
        auto& uploads=stream_.upload_scratch();
        uploads.clear();
        const auto& records=source.records;
        const auto upload_records=[&](std::size_t first,std::size_t end) {
            if(first==end)return;
            const auto length=(end-first)*stride;
            uploads.push_back({base+first*stride,records.data()+first,length});
            last_island_contact_record_upload_bytes_+=length;
        };
        if(!preserve)upload_records(0u,records.size());
        else {
            if(prior_records>records.size())
                throw std::logic_error("Retained Sc contact slot extent contracted");
            upload_records(prior_records,records.size());
            const auto dirty=source.dirty_records;
            for(std::size_t i=0u;i<dirty.size();) {
                const auto first=dirty[i++];
                if(first>=prior_records)break; // the new tail is already uploaded
                auto end=first+1u;
                while(i<dirty.size() && dirty[i]==end && end<prior_records) {
                    ++i;
                    ++end;
                }
                upload_records(first,end);
            }
        }
        if(!uploads.empty())stream_.queue_uploads(uploads);
        island_contact_record_count_=records.size();
    }

    void publish_contact_order(native::GpuDyContactTopologySource source) {
        last_island_contact_order_upload_bytes_=0u;
        last_island_contact_order_copy_bytes_=0u;
        const auto order=source.handles;
        const auto prior_order_count=island_contact_order_count_;
        island_contact_order_count_=order.size();
        if(order.empty())return;
        const auto order_bytes=order.size_bytes();
        const bool preserve=island_roots_committed_ && prior_order_count!=0u &&
            !source.rebuild;
        if(preserve && source.edits.empty()) {
            if(prior_order_count!=order.size())
                throw std::logic_error("Sc contact order changed without lifecycle edits");
            return;
        }
        constexpr std::uint32_t invalid=0xffffffffu;
        auto& uploads=stream_.upload_scratch();
        if(!preserve) {
            island_contact_order_.allocateCopyPrefixAsync(order_bytes,0u,stream_,PX_FL);
            uploads.push_back({island_contact_order_.getDevicePtr(),order.data(),order_bytes});
            last_island_contact_order_upload_bytes_=order_bytes;
        }else {
            // Lifecycle edits address the previous committed order.
            // Preserve unmoved ranges in place; moved ranges copy
            // directly between resident allocations.
            const auto walk_edits=[&](auto retain,auto insert) {
                std::size_t read=0u,write=0u;
                for(const auto& edit:source.edits) {
                    if(edit.prior_index<read || edit.prior_index>prior_order_count)
                        throw std::logic_error("Sc contact order edit exceeds committed order");
                    const auto count=edit.prior_index-read;
                    retain(read,write,count);
                    read+=count;
                    write+=count;
                    if(edit.inserted_manager!=invalid) {
                        if(write>=order.size())
                            throw std::logic_error("Sc contact order insertion exceeds current order");
                        insert(write++,edit.inserted_manager);
                    }else {
                        if(read>=prior_order_count)
                            throw std::logic_error("Sc contact order retirement exceeds committed order");
                        ++read;
                    }
                }
                const auto tail=prior_order_count-read;
                if(write+tail!=order.size())
                    throw std::logic_error("Sc contact order edits do not cover current membership");
                retain(read,write,tail);
            };
            bool shifted=false;
            walk_edits([&](std::size_t read,std::size_t write,std::size_t count) {
                shifted|=count!=0u && read!=write;
            },[](std::size_t,std::uint32_t){});
            auto& target=shifted?island_next_contact_order_:island_contact_order_;
            const auto prefix=shifted?0u:
                std::min<std::size_t>(prior_order_count,order.size())*4u;
            if(order_bytes>target.getSize())
                last_island_contact_order_copy_bytes_+=prefix;
            target.allocateCopyPrefixAsync(order_bytes,prefix,stream_,PX_FL);
            const auto old=island_contact_order_.getDevicePtr();
            const auto destination=target.getDevicePtr();
            walk_edits([&](std::size_t read,std::size_t write,std::size_t count) {
                if(!shifted || !count)return;
                stream_.queue_device_copy(destination+write*4u,old+read*4u,count*4u);
                last_island_contact_order_copy_bytes_+=count*4u;
            },[&](std::size_t write,const std::uint32_t& manager) {
                uploads.push_back({destination+write*4u,&manager,4u});
                last_island_contact_order_upload_bytes_+=4u;
            });
            if(shifted)physx::PxgCudaBuffer::swapBuffer(
                island_contact_order_,island_next_contact_order_);
        }
        if(!uploads.empty())stream_.queue_uploads(uploads);
    }

    void retire_contact_topology() {
        island_contact_record_count_=0u;
        island_contact_order_count_=0u;
        update_transient(island_contact_records_,island_contacts_working_set_,0u);
        update_transient(island_contact_order_,island_order_working_set_,0u);
        update_transient(island_next_contact_order_,island_next_order_working_set_,0u);
    }

    void retire_idle_island_inputs() {
        retire_contact_topology();
        if(island_edge_input_.direct()) {
            island_edge_input_.observe_idle();
            island_node_input_.observe_idle();
        }else {
            update_transient(island_edges_,island_edges_working_set_,0u);
            update_transient(island_nodes_,island_nodes_working_set_,0u);
        }
        if(!island_edges_.getSize() && !island_edge_input_.capacity()) {
            std::vector<SourceScDeviceIslandEdge>{}.swap(island_edge_snapshot_);
            std::vector<std::uint8_t>{}.swap(island_node_degree_);
            std::vector<std::uint8_t>{}.swap(island_exclusive_contacts_);
        }
    }

    static void validate_host_contact(
            const native::GpuPcmBoxPair& request,
            const native::GpuPcmBoxResult& result) {
        if(!request.candidate_complete ||
           !(request.candidate_capacity==1u ||
             (request.plane_pair && request.candidate_capacity==16u)) ||
           request.edge!=result.edge || result.count()>4u ||
           result.status()!=0u ||
           result.cached_count()!=result.count() ||
           (result.selected_and_regenerated()&0x7fffffffu)!=result.count() ||
           ((result.count()!=0u)!=
            (result.touch_transition()==native::GpuPcmTouchTransition::Found ||
             result.touch_transition()==native::GpuPcmTouchTransition::Persists)))
            throw std::logic_error("Invalid source Gu primitive contact stream");
        if(!result.count())return;
        const auto n=result.normal;
        if(!std::isfinite(n.x) || !std::isfinite(n.y) ||
           !std::isfinite(n.z))
            throw std::overflow_error("Nonfinite Sc primitive PCM normal");
        for(std::uint32_t j=0u;j<result.count();++j) {
            const auto& point=result.points[j];
            if(!std::isfinite(point.position.x) ||
               !std::isfinite(point.position.y) ||
               !std::isfinite(point.position.z) ||
               !std::isfinite(point.separation))
                throw std::overflow_error("Nonfinite Sc primitive PCM witness");
        }
    }
    // The provisional address is used by recorded producers; the committed
    // allocation remains owned until the copy enters the native queue.
    void grow_edge_history(std::size_t bytes) {
        const auto witness_bytes=source_allocation_bytes(bytes/240u,84u);
        if(bytes<=edges_.getSize() && witness_bytes<=witnesses_.getSize())return;
        if(edge_relocation_pending_ || previous_edges_.getSize() ||
           previous_witnesses_.getSize())
            throw std::logic_error("PCM history relocation already pending");
        if(edges_.getSize()>std::numeric_limits<std::size_t>::max()/2u ||
           witnesses_.getSize()>std::numeric_limits<std::size_t>::max()/2u)
            throw std::overflow_error("PCM history capacity overflow");
        const auto capacity=std::max<std::size_t>(bytes,edges_.getSize()*2u);
        const auto witness_capacity=std::max<std::size_t>(witness_bytes,witnesses_.getSize()*2u);
        previous_edges_.allocate(capacity,PX_FL);
        const auto before=stream_.commands().size();
        try {
            previous_witnesses_.allocate(witness_capacity,PX_FL);
            if(published_edge_span_bytes_) {
                stream_.queue_device_copy(previous_edges_.getDevicePtr(),
                    edges_.getDevicePtr(),published_edge_span_bytes_);
                stream_.queue_device_copy(previous_witnesses_.getDevicePtr(),
                    witnesses_.getDevicePtr(),published_edge_span_bytes_/240u*84u);
            }
        }catch(...) {
            stream_.commands().resize(before);
            previous_edges_.deallocate();
            if(previous_witnesses_.getSize())previous_witnesses_.deallocate();
            throw;
        }
        physx::PxgCudaBuffer::swapBuffer(edges_,previous_edges_);
        physx::PxgCudaBuffer::swapBuffer(witnesses_,previous_witnesses_);
        edge_relocation_generation_=stream_.command_batch_generation();
        edge_relocation_pending_=true;
        last_edge_history_copy_bytes_=published_edge_span_bytes_+
            published_edge_span_bytes_/240u*84u;
    }
    void advance_contact_epoch() {
        // A dormant cache may survive arbitrarily many frames. Before a
        // packed producer epoch repeats, invalidate all committed stamps.
        // The scrub is independent of the next speculative transaction.
        if(contact_epoch_==0x7fffffffu) {
            const auto capacity=static_cast<std::uint32_t>(published_edge_span_bytes_/240u);
            if(capacity) {
                journal_stage_.append(stream_,addresses_,
                    SourceScContactHistoryNativeStage::Phase::ClearProducerEpoch,
                    edges_.getDevicePtr(),edges_.getDevicePtr(),
                    edges_.getDevicePtr(),witnesses_.getDevicePtr(),0u,capacity);
                stream_.submit();
            }
            contact_epoch_=0u;
        }
        ++contact_epoch_;
    }
    void restore_rejected_epoch() {
        // Rollback has retired submitted users of the inactive allocation.
        if(!edge_relocation_pending_) {
            if(previous_edges_.getSize())previous_edges_.deallocate();
            if(previous_witnesses_.getSize())previous_witnesses_.deallocate();
        }
        if(!restore_pending_)return;
        // Undo CPU-only Gu transitions first, then restore the preceding
        // PCM snapshot. Both affect one authoritative device history.
        if(gu_touch_count_)
            journal_stage_.append(stream_,addresses_,
                SourceScContactHistoryNativeStage::Phase::RestoreGuTouch,
                gu_touch_records_.getDevicePtr(),edges_.getDevicePtr(),
                gu_touch_journal_.getDevicePtr(),witnesses_.getDevicePtr(),gu_touch_count_,
                std::max(epoch_edge_capacity_,static_cast<std::uint32_t>(
                    published_edge_span_bytes_/240u)));
        // A rejected GPU Gu journal must be restored before another
        // producer can touch the same persistent EdgeIndex history.
        journal_stage_.append_restore(stream_,addresses_,journal_snapshot_,
            edges_.getDevicePtr(),journal_.getDevicePtr(),witnesses_.getDevicePtr());
        // Commit the repair independently of the next speculative batch.
        // Subsequent device-local consumers are ordered on this queue.
        stream_.submit();
        restore_pending_=false;
        journal_snapshot_={};
        gu_touch_count_=0u;
        host_only_epoch_=false;
    }
    compute::Context& context_;
    CudaDeviceAddressMap& addresses_;
    SourceSapDmaNative& stream_;
    const SourceScGpuBroadphaseProducerNative& sc_;
    physx::PxgCudaBuffer& transforms_;
    physx::PxgCudaBuffer& geometry_;
    physx::PxgCudaBuffer& convex_vertices_;
    const std::uint32_t& convex_vertex_count_;
    physx::PxgCudaBuffer& convex_surface_;
    const std::uint32_t& convex_surface_bytes_;
    const std::uint32_t& convex_faces_base_;
    const std::uint32_t& convex_indices_base_;
    SourcePcmBoxCandidatesNativeStage candidates_stage_;
    SourcePcmSparseEpaNativeStage sparse_stage_,epa_pending_stage_;
    bool staged_gjk_=false;
    SourcePcmEpaNativeStage gjk_stage_,epa_stage_,face_stage_;
    std::optional<SourcePcmEpaNativeStage>
        primitive_gjk_stage_,gjk_reduce_stage_,gjk_publish_stage_;
    SourceScContactHistoryNativeStage journal_stage_;
    SourcePcmRefreshNativeStage refresh_stage_;
    SourceScDeviceIslandsNativeStage island_stage_;
    physx::PxgCudaBuffer pairs_,schedule_,results_,edges_,previous_edges_,
                         work_,witnesses_,previous_witnesses_,journal_;
    FrameWorkingSet result_working_set_,continuation_working_set_;
    FrameWorkingSet journal_working_set_;
    physx::PxgCudaBuffer gu_touch_records_,gu_touch_journal_;
    FrameWorkingSet gu_records_working_set_,gu_journal_working_set_;
    physx::PxgCudaBuffer island_edges_,island_contact_records_,island_contact_order_,
                         island_next_contact_order_,island_nodes_,island_work_;
    SourceFrameInputArenaNative island_edge_input_,island_node_input_;
    FrameWorkingSet island_working_set_,island_edges_working_set_,
                    island_nodes_working_set_,island_contacts_working_set_,
                    island_order_working_set_,island_next_order_working_set_;
    SourceScDeviceIslandLayout island_layout_{};
    std::uint32_t island_node_count_=0u,island_edge_count_=0u,
                  island_contact_count_=0u,island_response_capacity_=0u;
    std::uint32_t island_joint_count_=0u;
    std::vector<SourceScDeviceIslandEdge> island_edge_snapshot_;
    std::uint64_t island_edge_revision_=0u,island_node_revision_=0u;
    std::size_t island_node_words_=0u;
    std::uint32_t island_source_history_capacity_=0u;
    bool island_edge_singleton_=false,island_node_singleton_=false;
    bool island_edges_reused_=false;
    std::vector<std::uint8_t> island_node_degree_,island_exclusive_contacts_;
    SourceScContactExclusivity island_candidate_contacts_{};
    std::size_t island_contact_record_count_=0u,island_contact_order_count_=0u;
    std::pair<CudaDeviceAddressMap::Address,std::size_t> candidate_actor_words_{};
    native::GpuDyPcmNumericalCapacity island_pcm_capacity_{};
    std::vector<std::uint32_t> island_admission_words_;
    bool witness_awaits_islands_=false,island_admission_in_witness_=false;
    compute::BufferId indirect_buffer_=0u;
    CudaDeviceAddressMap::Address indirect_address_=0u;
    compute::BufferId refresh_indirect_buffer_=0u;
    CudaDeviceAddressMap::Address refresh_indirect_address_=0u;
    std::vector<SourcePcmBoxPairNative> pair_host_;
    std::vector<std::uint32_t> pair_schedule_,pair_dirty_slots_,schedule_dirty_ordinals_,reset_edges_;
    std::uint32_t pair_route_capacity_=0u;
    std::uint32_t continuation_routes_=0u,face_routes_=0u;
    bool pair_inputs_valid_=false,manager_routes_need_replay_=false;
    struct RoutePlan {
        std::uint32_t first_face=0u,face_end=0u,pair_count=0u;
        bool needs_continuation=false,valid=false,shared_order=false;
    };
    RoutePlan retained_route_plan_{};
    struct PcmHeader {
        std::uint32_t edge=0u,packed_counts=0u;
    };
    static_assert(sizeof(PcmHeader)==8u);
    std::vector<compute::DownloadSpan> gpu_downloads_,deferred_point_downloads_;
    bool deferred_points_pending_=false,deferred_points_in_numerical_=false;
    bool reset_manifolds_=false;
    bool rebuild_required_=false;
    bool pcm_transaction_pending_=false,restore_pending_=false;
    bool result_pending_=false,host_upload_pending_=false;
    bool pending_host_inputs_=false;
    bool island_work_ready_=false;
    bool island_singleton_contact_topology_=false;
    bool island_roots_committed_=false;
    bool island_deferred_body_remap_=false;
    bool island_deferred_joint_remap_=false;
    std::span<const std::uint32_t> island_body_remap_{};
    bool host_only_epoch_=false;
    // Borrowed Sc views survive until finish() or rollback; GPU output
    // is written directly into the enqueued Sc result arena at the join.
    std::span<const native::GpuPcmBoxPair> pending_requests_{};
    std::span<const std::uint32_t> pending_canonical_order_{};
    std::span<native::GpuPcmBoxResult> pending_output_{};
    std::uint32_t contact_epoch_=0u;
    SourceScContactHistoryNativeStage::Snapshot journal_snapshot_{};
    std::uint32_t epoch_edge_capacity_=0u,gu_touch_count_=0u;
    std::size_t gu_touch_batch_generation_=0u;
    std::size_t pending_edge_span_bytes_=0u;
    std::uint32_t published_pair_count_=0u;
    std::size_t last_pair_upload_bytes_=0u;
    std::size_t last_pair_upload_spans_=0u;
    std::size_t last_retained_pair_routing_=0u;
    std::size_t last_route_source_visits_=0u;
    std::size_t last_contact_download_bytes_=0u;
    std::size_t last_header_join_bytes_=0u;
    std::size_t last_deferred_point_download_bytes_=0u;
    std::size_t last_host_contact_upload_bytes_=0u;
    std::size_t last_early_gu_touch_bytes_=0u;
    std::size_t last_edge_history_copy_bytes_=0u;
    std::size_t last_continuation_commands_=0u;
    std::size_t last_candidate_dispatches_=0u;
    std::size_t last_face_pair_scan_count_=0u;
    std::size_t last_island_dispatches_=0u,last_remap_dispatches_=0u;
    std::size_t last_island_source_direct_bytes_=0u;
    std::size_t last_island_source_upload_bytes_=0u;
    std::size_t last_island_contact_record_upload_bytes_=0u;
    std::size_t last_island_contact_order_upload_bytes_=0u;
    std::size_t last_island_contact_order_copy_bytes_=0u;
    std::size_t last_island_source_retained_bytes_=0u;
    std::size_t published_edge_span_bytes_=0u;
    std::size_t edge_relocation_generation_=0u;
    bool edge_relocation_pending_=false;
};
} // namespace fyzz::physx_gpu
