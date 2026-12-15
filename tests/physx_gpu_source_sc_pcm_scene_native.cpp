// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

#include "fyzzxyzzy/native_gpu_world.h"
#include "native/scene.h"
#include "physx_gpu/source_sc_owned_gpu_broadphase_native.h"
#include "gpu_integration_metrics.h"
#include "compound_rigid_cases.h"
#include "capsule_cases.h"
#include "dense_contact_workload.h"
#include "convex_gpu_case.h"

#include <algorithm>
#include <initializer_list>
#include <numeric>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace fyzz::physx_gpu {
struct SourceScDeviceIslandFixture {
    static void verify_counted_pcm_epoch(SourceScOwnedGpuBroadphaseNative& owner,
            const native::GpuPcmBoxPair& request, native::Pair dormant_shapes,
            std::uint32_t dormant_edge) {
        auto& pcm=*owner.pcm_;
        const auto edge=request.edge;
        const auto capacity=std::max(owner.device_pcm_touch_capacity(),
            std::max(edge,dormant_edge)+1u);
        const std::array<std::uint32_t,2> handles{dormant_edge,edge};
        std::vector<native::GpuDyCandidateContact> records(capacity);
        records[edge]={0u,1u,native::gpu_dy_candidate_pcm_bit};
        records[dormant_edge]={2u,3u,native::gpu_dy_candidate_pcm_bit};
        const native::GpuDyContactTopologySource topology{
            handles,{},records,{},true,true};
        constexpr std::uint32_t dynamic=1u<<16u,live=1u<<18u;
        constexpr auto sleeping=native::gpu_dy_candidate_sleeping_bit;
        constexpr auto active=native::gpu_dy_candidate_active_bit;
        std::array<std::uint32_t,4> actors{
            live|dynamic|active,live,live|dynamic|sleeping,live};
        const auto buffer=owner.context_.create_buffer(sizeof(actors));
        const auto address=owner.addresses_.register_slice(buffer,0u,sizeof(actors));
        pcm.begin_manager_route_publication();
        pcm.publish_manager_route(edge,{request.first,request.second},
            request.candidate_capacity,false,false,0.f,0.f,owner.aabb_->capacity());
        pcm.publish_manager_route(dormant_edge,dormant_shapes,1u,false,true,
            0.f,0.f,owner.aabb_->capacity());
        std::array<native::GpuPcmBoxResult,2> output{};
        const auto run=[&](std::size_t expected_count) {
            owner.context_.upload(buffer,0u,actors.data(),sizeof(actors));
            pcm.enqueue({},output,owner.aabb_->capacity(),capacity,
                true,false,false,topology,{address,sizeof(actors)},
                SourceScGpuPcmNative::RefreshMembership::Counted);
            if(!pcm.pair_schedule_.empty() || !pcm.journal_snapshot_.selected_count ||
               pcm.last_route_source_visits()!=0u ||
               pcm.last_continuation_commands()==0u)
                throw std::runtime_error("Counted owner lost resident routing or continuation");
            const auto published=owner.finish_gpu_pcm_box_contacts();
            owner.finish_deferred_gpu_pcm_points();
            if(published.size()!=expected_count ||
               owner.device_pcm_contact_count()!=expected_count ||
               owner.pcm_header_join_bytes()!=4u+handles.size()*8u)
                throw std::runtime_error("Counted owner published the wrong witness extent");
        };
        const auto dormant_before=touch(owner,dormant_edge);
        const auto dormant_witness=witness(owner,dormant_edge);
        run(1u);
        if(output[0].edge!=edge || !output[0].count() || output[0].status())
            throw std::runtime_error("Counted owner did not produce its selected box witness");
        owner.commit_gpu_step();
        const auto committed=touch(owner,edge);
        const auto committed_witness=witness(owner,edge);
        if(touch(owner,dormant_edge)!=dormant_before)
            throw std::runtime_error("Counted owner refreshed dormant PCM history");
        // A nonempty resident domain can select no numerical work.
        actors[0]=live|dynamic|sleeping;
        run(0u);
        if(owner.pcm_pair_upload_bytes()!=0u)
            throw std::runtime_error("Dormant counted epoch republished resident routes");
        owner.commit_gpu_step();
        if(touch(owner,edge)!=committed || touch(owner,dormant_edge)!=dormant_before)
            throw std::runtime_error("Empty counted epoch modified committed history");
        // Wake both managers without submitting any new route or refresh
        // descriptors. Reject the resulting speculative touch loss.
        actors[0]=live|dynamic|active;
        actors[2]=live|dynamic|active;
        const auto x=resident_position_x(owner,request.second);
        write_resident_position_x(owner,request.second,x+10.f);
        run(2u);
        if(owner.pcm_pair_upload_bytes()!=0u)
            throw std::runtime_error("Counted wake republished resident routes");
        if(output[0].edge!=dormant_edge || !output[0].count() ||
           output[1].edge!=edge || output[1].count()!=0u ||
           output[1].touch_transition()!=native::GpuPcmTouchTransition::Lost)
            throw std::runtime_error("Counted publication lost device-selected order or geometry");
        owner.invalidate_after_rollback();
        write_resident_position_x(owner,request.second,x);
        owner.enqueue_gpu_pcm_box_contacts({}, {},capacity);
        const auto restored_witness=witness(owner,edge);
        const auto restored_dormant=witness(owner,dormant_edge);
        if(touch(owner,edge)!=committed || touch(owner,dormant_edge)!=dormant_before ||
           std::memcmp(&restored_witness,&committed_witness,sizeof(committed_witness))!=0 ||
           std::memcmp(&restored_dormant,&dormant_witness,sizeof(dormant_witness))!=0)
            throw std::runtime_error("Counted owner did not restore committed witness history");
        owner.commit_gpu_step();

        // Replay after rollback, then retire the last continuation route.
        // The surviving primitive epoch needs no continuation dispatch.
        pcm.begin_manager_route_publication();
        pcm.publish_manager_route(edge,{request.first,request.second},
            request.candidate_capacity,false,false,0.f,0.f,owner.aabb_->capacity());
        pcm.publish_manager_route(dormant_edge,dormant_shapes,1u,false,true,
            0.f,0.f,owner.aabb_->capacity());
        pcm.retire_manager_route(edge);
        const std::array<std::uint32_t,1> remaining{dormant_edge};
        const native::GpuDyContactTopologySource primitive_topology{
            remaining,{},records,{},true,true};
        std::array<native::GpuPcmBoxResult,1> primitive{};
        pcm.enqueue({},primitive,owner.aabb_->capacity(),capacity,
            true,false,false,primitive_topology,{address,sizeof(actors)},
            SourceScGpuPcmNative::RefreshMembership::Counted);
        if(pcm.last_continuation_commands()!=0u || pcm.last_route_source_visits()!=0u)
            throw std::runtime_error("Candidate-complete counted domain queued continuation");
        const auto published=owner.finish_gpu_pcm_box_contacts();
        owner.finish_deferred_gpu_pcm_points();
        if(published.size()!=1u || primitive[0].edge!=dormant_edge ||
           !primitive[0].count() || primitive[0].status())
            throw std::runtime_error("Candidate-complete counted publication lost its witness");
        owner.commit_gpu_step();
        owner.addresses_.unregister_slice(address);
        owner.context_.destroy_buffer(buffer);
    }
    static void verify_pcm_readback_prefix(const SourceScOwnedGpuBroadphaseNative& owner,
            const void* destination,bool deferred,std::size_t prefix) {
        const auto& pcm=*owner.pcm_;
        const auto& downloads=deferred?pcm.deferred_point_downloads_:pcm.gpu_downloads_;
        const auto it=std::find_if(downloads.begin(),downloads.end(),
            [&](const auto& span) {return span.data==destination;});
        if(it==downloads.end() || it->source_merge_prefix!=prefix)
            throw std::runtime_error("PCM witness readback prefix exceeds its source reservation");
    }
    static std::size_t independent_record_slot(const SourceScOwnedGpuBroadphaseNative& owner,
            std::size_t slot,BodyId id) {
        const auto& dy=*owner.dy_distance_;
        const auto ordinal=dy.integration_graph_count_+slot;
        if(!dy.integration_graph_capacity_ || ordinal>=dy.committed_integration_count_ ||
           dy.integration_record(ordinal).actor_slot!=id)
            throw std::runtime_error("Independent integration record has no numerical owner");
        return dy.integration_record_slot(ordinal);
    }
    static native::Pair pcm_element_route(const SourceScOwnedGpuBroadphaseNative& owner,
            native::Pair shapes) {
        return {owner.producer_->source_element_handle(shapes.a),
                owner.producer_->source_element_handle(shapes.b)};
    }
    static bool finite_membership_contains(const SourceScOwnedGpuBroadphaseNative& owner,
                                           native::Pair shapes) {
        const auto membership=owner.finite_pairs_->membership();
        return std::binary_search(membership.begin(),membership.end(),shapes);
    }
    static void verify_actor_numerical(const SourceScOwnedGpuBroadphaseNative& owner,
            const native::GpuDySourceIdentity& source,float inverse_mass,
            std::uint32_t locks,ShapeId first_shape,std::uint32_t shape_count) {
        const auto& dy=*owner.dy_distance_;
        const auto id=source.source_actor;
        if(id>=dy.actor_numerical_.size() || id>=dy.actor_local_host_.size())
            throw std::runtime_error("Dy actor numerical owner missing");
        const auto& properties=dy.actor_numerical_[id];
        const bool shape_target=(source.active&native::gpu_dy_shape_target)!=0u;
        const auto expected_count=shape_target?shape_count:0u;
        const auto expected_element=shape_target
            ?owner.producer_->source_element_handle(first_shape):0xffffffffu;
        if(dy.actor_local_host_[id].inverse_mass!=inverse_mass ||
           properties.shape_count_and_locks!=((expected_count<<6u)|(locks&63u)) ||
           properties.source_element!=expected_element)
            throw std::runtime_error("Dy resident actor numerical properties differ from Sc ownership");
    }
    static void verify_contact_material(const SourceScOwnedGpuBroadphaseNative& owner,
            std::size_t prep,std::uint32_t edge,const native::GpuDyPairMaterial& source,
            const native::GpuDyPcmContactStream& pcm_stream) {
        const auto& dy=*owner.dy_distance_;
        const SourceDyContactMaterialNative expected{
            std::bit_cast<std::uint32_t>(source.rest_distance),
            std::bit_cast<std::uint32_t>(source.pair_slop),
            std::bit_cast<std::uint32_t>(source.restitution),
            std::bit_cast<std::uint32_t>(source.damping),
            std::bit_cast<std::uint32_t>(source.max_penetration_bias),
            static_cast<std::uint32_t>(source.acceleration_spring),
            std::bit_cast<std::uint32_t>(source.max_contact_impulse)};
        const bool authored=dy.last_schedule_.sc_pcm_preps;
        if(authored)prep=edge;
        const auto records=dy.frame_packed_;
        const auto materials=authored?pcm_stream.materials:
            std::span<const SourceDyContactMaterialNative>{dy.contact_materials_};
        if(authored && (!dy.packed_.empty() || !dy.contact_materials_.empty() ||
           records.data()!=pcm_stream.preps.data() ||
           records.size()!=pcm_stream.preps.size() ||
           dy.resident_pcm_material_revision_!=pcm_stream.material_revision))
            throw std::runtime_error("Dy did not borrow the Sc PCM numerical stream");
        if(prep>=records.size() || (authored && records[prep].pcm_edge()!=edge) ||
           records[prep].material>=materials.size() ||
           materials[records[prep].material]!=expected)
            throw std::runtime_error("Dy contact material differs from Sc ownership");
    }
    static std::size_t committed_integration_prefix(const SourceScOwnedGpuBroadphaseNative& owner) {
        const auto& dy=*owner.dy_distance_;
        return dy.resident_integration_prefix_.count;
    }
    static void verify_motion_readback_released(const SourceScOwnedGpuBroadphaseNative& owner) {
        const auto& dy=*owner.dy_distance_;
        if(dy.motion_result_lease_ || dy.motion_result_body_data_ ||
           dy.motion_result_pose_data_ || dy.motion_result_rows_ ||
           !dy.result_download_ranges_.empty() || !dy.mapped_result_dense_.empty())
            throw std::runtime_error("Sc retained mapped Dy motion after task completion");
    }
    static void verify_island_source_extent(
            const SourceScOwnedGpuBroadphaseNative& owner,
            std::size_t nodes,std::size_t words) {
        if(!owner.pcm_ || owner.pcm_->island_node_count_!=nodes ||
           owner.pcm_->island_node_words_!=words)
            throw std::runtime_error("Device Sc admission decoded a different actor or wake extent");
    }
    static void verify_complete_contact_classification(
            const SourceScOwnedGpuBroadphaseNative& owner,
            std::span<const native::GpuDyCandidateContact> records,
            std::span<const std::uint32_t> order,std::size_t responses,bool singleton) {
        if(!owner.pcm_ || !owner.pcm_->island_exclusive_contacts_.empty())
            throw std::runtime_error("Complete Sc graph duplicated its contact classification");
        if(owner.pcm_->island_response_capacity_!=responses ||
           owner.pcm_->island_edge_singleton_!=singleton)
            throw std::runtime_error("Device Sc graph extent differs from candidate classification");
        if(owner.pcm_->island_work_ready_) {
            const auto view=owner.pcm_->device_island_exclusive_contacts();
            if(view.candidates.data()!=records.data() ||
               view.candidates.size()!=records.size() ||
               view.order.data()!=order.data() || view.order.size()!=order.size() ||
               !view.subgraph.empty())
                throw std::runtime_error("Complete Sc graph lost its contact classification owner");
        }
    }
    static std::size_t contact_topology_upload_bytes(const SourceScOwnedGpuBroadphaseNative& owner) {
        return owner.pcm_->last_island_contact_record_upload_bytes_;
    }
    static std::size_t contact_order_upload_bytes(const SourceScOwnedGpuBroadphaseNative& owner) {
        return owner.pcm_->last_island_contact_order_upload_bytes_;
    }
    static std::size_t contact_order_copy_bytes(const SourceScOwnedGpuBroadphaseNative& owner) {
        return owner.pcm_->last_island_contact_order_copy_bytes_;
    }
    static void verify_shared_pcm_order(SourceScOwnedGpuBroadphaseNative& owner,
            const native::Scene& scene,
            std::span<const native::GpuDyCandidateContact> expected_records) {
        const auto pairs=scene.pairs();
        const auto& pcm=*owner.pcm_;
        if(pcm.schedule_.getSize() || !pcm.pair_schedule_.empty())
            throw std::runtime_error("Complete PCM refresh retained a duplicate manager order");
        if(pcm.island_contact_order_count_!=pairs.size())
            throw std::runtime_error("Resident contact order has the wrong extent");
        if(pairs.empty())return;
        std::vector<std::uint32_t> handles(pairs.size());
        const auto bytes=handles.size()*sizeof(handles[0]);
        const auto view=owner.addresses_.resolve(
            pcm.island_contact_order_.getDevicePtr(),bytes);
        owner.context_.download(view.buffer,view.offset,handles.data(),bytes);
        for(std::size_t i=0u;i<handles.size();++i)
            if(handles[i]!=scene.contact_edge_index(pairs[i]))
                throw std::runtime_error("Resident contact order differs from Sc manager identity");
        if(pcm.island_contact_record_count_!=expected_records.size())
            throw std::runtime_error("Resident contact records have the wrong extent");
        std::vector<native::GpuDyCandidateContact> records(expected_records.size());
        const auto record_view=owner.addresses_.resolve(
            pcm.island_contact_records_.getDevicePtr(),expected_records.size_bytes());
        owner.context_.download(record_view.buffer,record_view.offset,
            records.data(),expected_records.size_bytes());
        for(const auto edge:handles) {
            const auto& actual=records[edge];
            const auto& expected=expected_records[edge];
            if(actual.node_a!=expected.node_a || actual.node_b!=expected.node_b ||
               actual.kind!=expected.kind)
                throw std::runtime_error("Resident contact endpoint record differs from Sc manager");
        }
    }
    static std::uint32_t candidate_actor_word(SourceScOwnedGpuBroadphaseNative& owner,
            BodyId actor) {
        const auto [address,bytes]=owner.pcm_->candidate_actor_words_;
        if(std::size_t(actor)>=bytes/sizeof(std::uint32_t))
            throw std::runtime_error("Resident actor word exceeds candidate extent");
        std::uint32_t word=0u;
        const auto view=owner.addresses_.resolve(address+std::size_t(actor)*4u,4u);
        owner.context_.download(view.buffer,view.offset,&word,sizeof(word));
        return word;
    }
    static void verify_partial_pcm_order(const SourceScOwnedGpuBroadphaseNative& owner,
            std::size_t refresh_count) {
        const auto& pcm=*owner.pcm_;
        if(!pcm.schedule_.getSize() || !pcm.pair_schedule_.empty() ||
           pcm.device_contact_pair_count()!=refresh_count ||
           pcm.last_route_source_visits()!=0u ||
           pcm.last_header_join_bytes()!=4u+pcm.island_contact_order_count_*8u)
            throw std::runtime_error("Partial PCM refresh lost device-selected membership");
    }
    static bool pcm_ready(const SourceScOwnedGpuBroadphaseNative& owner) {
        return owner.pcm_ && owner.pcm_->device_contact_ready();
    }
    static std::array<std::size_t,8> dy_transient_storage_capacities(
            const SourceScOwnedGpuBroadphaseNative& owner) {
        return owner.dy_distance_?owner.dy_distance_->transient_storage_capacities():
            std::array<std::size_t,8>{};
    }
    static std::size_t dy_actor_capacity(
            const SourceScOwnedGpuBroadphaseNative& owner) {
        return owner.dy_distance_->actor_local_capacity_;
    }
    static std::uint64_t solver_heap_bytes(
            const SourceScOwnedGpuBroadphaseNative& owner) {
        return owner.manager_->getDeviceHeapStats().stats[physx::PxsHeapStats::eSOLVER];
    }
    static std::size_t pcm_candidate_dispatches(
            const SourceScOwnedGpuBroadphaseNative& owner) {
        return owner.pcm_ ? owner.pcm_->last_candidate_dispatches() : 0u;
    }
    static std::size_t pcm_route_storage_capacity(
            const SourceScOwnedGpuBroadphaseNative& owner) {
        return owner.pcm_ ? owner.pcm_->pcm_route_storage_capacity() : 0u;
    }
    static std::size_t pcm_transaction_storage_capacity(
            const SourceScOwnedGpuBroadphaseNative& owner) {
        return owner.pcm_ ? owner.pcm_->pcm_transaction_storage_capacity() : 0u;
    }
    static std::size_t gu_touch_storage_capacity(
            const SourceScOwnedGpuBroadphaseNative& owner) {
        return owner.pcm_ ? owner.pcm_->gu_touch_storage_capacity() : 0u;
    }
    static std::size_t island_storage_capacity(
            const SourceScOwnedGpuBroadphaseNative& owner) {
        return owner.pcm_ ? owner.pcm_->island_storage_capacity() : 0u;
    }
    static std::size_t pcm_scratch_capacity(
            const SourceScOwnedGpuBroadphaseNative& owner) {
        return owner.pcm_ ? owner.pcm_->pcm_scratch_capacity() : 0u;
    }
    static std::size_t pcm_pair_upload_spans(
            const SourceScOwnedGpuBroadphaseNative& owner) {
        return owner.pcm_ ? owner.pcm_->last_pair_upload_spans() : 0u;
    }
    static std::size_t pcm_retained_pair_routing(
            const SourceScOwnedGpuBroadphaseNative& owner) {
        return owner.pcm_ ? owner.pcm_->last_retained_pair_routing() : 0u;
    }
    static std::size_t pcm_native_route_visits(
            const SourceScOwnedGpuBroadphaseNative& owner) {
        return owner.pcm_ ? owner.pcm_->last_route_source_visits() : 0u;
    }
    static void verify_pending_manager_reset(const SourceScOwnedGpuBroadphaseNative& owner,
            std::uint32_t edge) {
        const auto& pcm=*owner.pcm_;
        if(pcm.reset_edges_.size()!=1u || pcm.reset_edges_.front()!=edge ||
           (pcm.pair_host_[edge].candidate_capacity&
                (source_pcm_reset_cache_bit|source_pcm_prior_touch_bit))!=
                (source_pcm_reset_cache_bit|source_pcm_prior_touch_bit))
            throw std::runtime_error("Authored Sc cache reset did not nominate its manager");
    }
    static void verify_plane_route(SourceScOwnedGpuBroadphaseNative& owner,
            std::uint32_t edge,float height,float distance,bool pending) {
        const auto& pcm=*owner.pcm_;
        const auto& route=pcm.pair_host_.at(edge);
        const auto expected_flags=source_pcm_plane_bit|
            (pending?source_pcm_reset_cache_bit|source_pcm_prior_touch_bit:0u);
        if(route.first_element!=std::bit_cast<std::uint32_t>(height) ||
           route.geometry_policy!=std::bit_cast<std::uint32_t>(distance) ||
           route.candidate_capacity!=expected_flags)
            throw std::runtime_error("Sc plane manager route differs from authored geometry");
        if(!pending) {
            SourcePcmBoxPairNative resident{};
            const auto mapped=owner.addresses_.resolve(pcm.pairs_.getDevicePtr()+
                std::size_t(edge)*sizeof(resident),sizeof(resident));
            owner.context_.download(
                mapped.buffer,mapped.offset,&resident,sizeof(resident));
            if(std::memcmp(&route,&resident,sizeof(route))!=0)
                throw std::runtime_error("Resident plane route differs from Sc manager");
        }
    }
    static bool software_adapter(const SourceScOwnedGpuBroadphaseNative& owner) {
        return owner.context_.device_info().software_adapter;
    }
    static bool shared_frame_input(const SourceScOwnedGpuBroadphaseNative& owner) {
        return owner.context_.device_info().supports_shared_frame_input;
    }
    static std::size_t source_submissions(
            const SourceScOwnedGpuBroadphaseNative& owner) {
        return owner.stream_.submitted_token_count();
    }
    static std::size_t recorded_copy_bytes(SourceScOwnedGpuBroadphaseNative& owner) {
        std::size_t bytes=0u;
        for(const auto& command:owner.stream_.commands())
            if(const auto* copy=std::get_if<compute::CopyCommand>(&command))
                bytes+=copy->bytes;
        return bytes;
    }
    static bool pcm_fence_retired(
            const SourceScOwnedGpuBroadphaseNative& owner) {
        return owner.stream_.fetch_fence_retired();
    }
    static bool source_gpu_complete(
            const SourceScOwnedGpuBroadphaseNative& owner) {
        return owner.stream_.gpu_complete();
    }
    static std::string contact_records(SourceScOwnedGpuBroadphaseNative& owner) {
        const auto count=owner.device_pcm_touch_capacity();
        const auto source=owner.device_pcm_contact_stream();
        if(!count || !source)return {};
        const auto bytes=std::size_t(count)*sizeof(native::GpuPcmBoxResult);
        const auto view=owner.addresses_.resolve(source,bytes);
        std::vector<native::GpuPcmBoxResult> records(count);
        owner.context_.download(view.buffer,view.offset,records.data(),bytes);
        std::string result;
        for(std::size_t i=0u;i<records.size();++i) {
            if(records[i].edge!=i)continue;
            result+=" [slot="+std::to_string(i)+
                " edge="+std::to_string(records[i].edge)+
                " count="+std::to_string(records[i].count())+
                " transition="+std::to_string(static_cast<std::uint32_t>(
                    records[i].touch_transition()))+"]";
        }
        return result;
    }
    static native::GpuPcmBoxResult witness(
            SourceScOwnedGpuBroadphaseNative& owner,std::uint32_t edge) {
        if(edge>=owner.device_pcm_touch_capacity())
            throw std::out_of_range("PCM test witness exceeds resident extent");
        owner.stream_.wait_at_fetch();
        native::GpuPcmBoxResult record{};
        const auto view=owner.addresses_.resolve(owner.device_pcm_contact_stream()+
            std::size_t(edge)*sizeof(record),sizeof(record));
        owner.context_.download(view.buffer,view.offset,&record,sizeof(record));
        return record;
    }
    static std::array<std::uint32_t,2> touch(
            SourceScOwnedGpuBroadphaseNative& owner,std::uint32_t edge) {
        if(edge>=owner.device_pcm_touch_capacity())
            return {0xffffffffu,0xffffffffu};
        owner.stream_.wait_at_fetch();
        const auto address=owner.device_pcm_touch_history()+
            std::size_t(edge)*240u+72u;
        const auto view=owner.addresses_.resolve(address,8u);
        std::array<std::uint32_t,2> state{};
        owner.context_.download(view.buffer,view.offset,
                                state.data(),sizeof(state));
        return state;
    }
    static std::uint32_t producer_stamp(const SourceScOwnedGpuBroadphaseNative& owner,
                                        std::uint32_t prior) {
        return (owner.pcm_->contact_epoch_<<1u)|prior;
    }
    static void force_producer_epoch_rollover(SourceScOwnedGpuBroadphaseNative& owner) {
        owner.pcm_->contact_epoch_=0x7fffffffu;
    }
    static std::span<const std::uint32_t> joined_admissions(
            SourceScOwnedGpuBroadphaseNative& owner) {
        if(!owner.pcm_ || !owner.pcm_->device_island_admission_in_witness())
            throw std::runtime_error("Sc admission was not joined with its witness");
        return owner.pcm_->device_island_admission_words();
    }
    static std::vector<std::uint32_t> contact_admissions(
            SourceScOwnedGpuBroadphaseNative& owner) {
        if(!owner.pcm_ || !owner.pcm_->device_island_work_address())
            throw std::runtime_error("Missing resident Sc contact admission");
        const auto layout=owner.pcm_->device_island_layout();
        const auto words=(layout.body_admissions-layout.contact_admissions)/4u;
        std::vector<std::uint32_t> admitted(words);
        if(words) {
            owner.stream_.wait_at_fetch();
            const auto address=owner.pcm_->device_island_work_address()+
                owner.pcm_->device_island_layout().contact_admissions;
            const auto view=owner.addresses_.resolve(
                address,admitted.size()*sizeof(std::uint32_t));
            owner.context_.download(view.buffer,view.offset,
                                    admitted.data(),admitted.size()*sizeof(std::uint32_t));
        }
        return admitted;
    }
    static std::uint32_t extent(
            SourceScOwnedGpuBroadphaseNative& owner,std::uint32_t response) {
        if(!owner.pcm_ || !owner.pcm_->device_island_work_address())
            throw std::runtime_error("Missing device Sc numerical extent stream");
        owner.stream_.wait_at_fetch();
        const auto layout=owner.pcm_->device_island_layout();
        const auto address=owner.pcm_->device_island_work_address()+
            layout.response_extents+std::size_t(response)*4u;
        const auto view=owner.addresses_.resolve(address,4u);
        std::uint32_t value=0u;
        owner.context_.download(view.buffer,view.offset,&value,sizeof(value));
        return value;
    }
    static void overwrite_extent(
            SourceScOwnedGpuBroadphaseNative& owner,std::uint32_t response,
            std::uint32_t value) {
        if(!owner.pcm_ || !owner.pcm_->device_island_work_address())
            throw std::runtime_error("Missing device Sc numerical extent stream");
        const auto address=owner.pcm_->device_island_work_address()+
            owner.pcm_->device_island_layout().response_extents+
            std::size_t(response)*4u;
        auto& uploads=owner.stream_.upload_scratch();
        uploads.push_back({address,&value,sizeof(value)});
        owner.stream_.queue_uploads(uploads);
    }
    static float resident_position_x(
            SourceScOwnedGpuBroadphaseNative& owner,ShapeId shape) {
        owner.stream_.wait_at_fetch();
        const auto handle=owner.producer_->source_element_handle(shape);
        const auto address=owner.box_cache_.getDevicePtr()+
            std::size_t(handle)*32u+16u;
        const auto view=owner.addresses_.resolve(address,sizeof(float));
        float position=0.f;
        owner.context_.download(view.buffer,view.offset,
                                &position,sizeof(position));
        return position;
    }
    static void write_resident_position_x(
            SourceScOwnedGpuBroadphaseNative& owner,ShapeId shape,float value) {
        const auto handle=owner.producer_->source_element_handle(shape);
        const auto address=owner.box_cache_.getDevicePtr()+
            std::size_t(handle)*32u+16u;
        auto& uploads=owner.stream_.upload_scratch();
        uploads.push_back({address,&value,sizeof(value)});
        owner.stream_.queue_uploads(uploads);
    }
    static void inject_failed_touch(
            SourceScOwnedGpuBroadphaseNative& owner,std::uint32_t edge) {
        if(edge>=owner.device_pcm_touch_capacity())
            throw std::runtime_error("Invalid Sc test contact EdgeIndex");
        constexpr std::uint32_t failed_touch=0x80000001u;
        const auto address=owner.device_pcm_touch_history()+
            std::size_t(edge)*240u+72u;
        auto& uploads=owner.stream_.upload_scratch();
        uploads.push_back({address,&failed_touch,sizeof(failed_touch)});
        owner.stream_.queue_uploads(uploads);
    }
    static SourceScDeviceIslandHeader read(SourceScOwnedGpuBroadphaseNative& owner) {
        if(!owner.pcm_ || !owner.pcm_->device_island_work_address())
            throw std::runtime_error("Device Sc task work was not queued");
        // An ordered direct download observes this task result without
        // touching the pending PCM witness DMA or its source tokens.
        // Production Dy consumes the buffer without a host observation.
        owner.stream_.wait_at_fetch();
        const auto layout=owner.pcm_->device_island_layout();
        const auto resolved=owner.addresses_.resolve(
            owner.pcm_->device_island_work_address(),layout.bytes);
        std::vector<std::byte> work(layout.bytes);
        owner.context_.download(resolved.buffer,resolved.offset,
                                work.data(),work.size());
        SourceScDeviceIslandHeader header{};
        std::memcpy(&header,work.data(),sizeof(header));
        if(header.errors==0u) {
            if(layout.admissions+
                   std::uint64_t(header.source_edges)*
                       sizeof(SourceScDeviceIslandAdmission)>work.size() ||
               layout.response_order+
                   std::uint64_t(header.admitted_edges)*4u>work.size() ||
               layout.response_tokens+
                   std::uint64_t(header.admitted_edges)*4u>work.size() ||
               layout.response_extents+
                   std::uint64_t(header.admitted_edges)*4u>work.size() ||
               layout.response_prefixes+
                   std::uint64_t(header.admitted_edges)*12u>work.size() ||
               layout.body_order+
                   std::uint64_t(header.responding_nodes)*4u>work.size())
                throw std::runtime_error("Device Sc response work exceeds its allocation");
            std::uint32_t previous_root=0u,previous_edge=0u;
            std::uint32_t previous_kind=0u;
            std::uint32_t previous_body_root=0u,previous_body=0u;
            for(std::uint32_t i=0u;i<header.responding_nodes;++i) {
                std::uint32_t node=0u;
                std::memcpy(&node,work.data()+layout.body_order+i*4u,4u);
                if(node>=((layout.counts-layout.roots)/sizeof(std::uint32_t)))
                    throw std::runtime_error(
                        "Device Sc body order references an invalid node");
                std::uint32_t root=0u;
                std::memcpy(&root,work.data()+layout.roots+node*4u,4u);
                if(i!=0u && (root<previous_body_root ||
                   (root==previous_body_root && node<=previous_body)))
                    throw std::runtime_error(
                        "Device Sc body order differs from canonical task roots");
                previous_body_root=root;
                previous_body=node;
            }
            std::uint32_t exact_prefix=0u,publication_prefix=0u,pcm_prefix=0u;
            const bool stable_contact_tokens=
                !owner.pcm_->device_island_exclusive_contacts().order.empty();
            for(std::uint32_t i=0u;i<header.admitted_edges;++i) {
                if(layout.device_contact_prefix) {
                    std::array<std::uint32_t,3> rows{};
                    std::uint32_t extent=0u;
                    std::memcpy(rows.data(),work.data()+layout.response_prefixes+i*12u,12u);
                    std::memcpy(&extent,work.data()+layout.response_extents+i*4u,4u);
                    if(rows[0]!=exact_prefix || rows[1]!=publication_prefix || rows[2]!=pcm_prefix)
                        throw std::runtime_error(
                            "Sc numerical rows lost device source order");
                    if((extent&0xc0000000u)==0x80000000u)
                        exact_prefix+=extent&255u;
                    if((extent&0x80000000u)!=0u)
                        publication_prefix+=extent&255u;
                    if((extent&0x20000000u)!=0u)++pcm_prefix;
                }
                std::uint32_t edge=0u;
                std::memcpy(&edge,work.data()+layout.response_order+i*4u,4u);
                if(edge>=header.source_edges)
                    throw std::runtime_error("Device Sc response referenced a missing source edge");
                SourceScDeviceIslandAdmission record{};
                std::memcpy(&record,work.data()+layout.admissions+
                            std::size_t(edge)*sizeof(record),sizeof(record));
                const std::uint32_t expected_tag=
                    (record.kind&source_sc_device_island_joint_bit)==0u
                        ?0xc0000000u:
                        ((record.kind&source_sc_device_island_device_joint_bit)!=0u
                            ?0x80000000u:0u);
                std::uint32_t token=0u;
                std::memcpy(&token,work.data()+layout.response_tokens+i*4u,4u);
                const std::uint32_t kind_rank=
                    (record.kind&source_sc_device_island_joint_bit)!=0u
                        ?0u:1u;
                const auto source=stable_contact_tokens && expected_tag==0xc0000000u
                    ?record.edge_index:record.source_index;
                if(record.island_root==0xffffffffu ||
                   (record.kind&source_sc_device_island_no_response_bit)!=0u ||
                   source>=0x40000000u ||
                   token!=(expected_tag|source) ||
                   (i!=0u && (record.island_root<previous_root ||
                    (record.island_root==previous_root &&
                     (kind_rank<previous_kind ||
                      (kind_rank==previous_kind && edge<=previous_edge))))))
                    throw std::runtime_error(
                        "Device Sc response identity/order differs from source admission");
                previous_root=record.island_root;
                previous_edge=edge;
                previous_kind=kind_rank;
            }
        }
        const auto launch=owner.pcm_->device_island_indirect_args();
        if(!launch)
            throw std::runtime_error("Device Sc indirect task launch unavailable");
        SourceScDeviceIslandDispatch groups{};
        owner.context_.download(launch->buffer,launch->offset,&groups,sizeof(groups));
        const auto limits=source_sc_indirect_group_limits(owner.context_.device_info());
        const auto packed_count=header.dispatch_x && header.has_packed_task()
            ?(header.runnable_components/128u+
              std::uint32_t(header.runnable_components%128u!=0u)):0u;
        const auto packed_y=packed_count?1u+(packed_count-1u)/limits[0]:1u;
        const auto packed_x=packed_count?1u+(packed_count-1u)/packed_y:0u;
        if(groups.cooperative.x!=(header.packed_only()?0u:header.dispatch_x) ||
           groups.cooperative.y!=(header.packed_only()?1u:header.dispatch_y) ||
           groups.cooperative.z!=1u || groups.packed.x!=packed_x ||
           groups.packed.y!=packed_y || groups.packed.z!=1u ||
           (header.packed_only() &&
            (header.dispatch_x!=groups.packed.x || header.dispatch_y!=groups.packed.y)))
            throw std::runtime_error(
                "Device Sc numerical launch classes differ from resident task header");
        return header;
    }
};
} // namespace fyzz::physx_gpu

namespace fyzz::native {
struct GpuPcmFrictionAnchorFixture {
    static std::vector<GpuDySourceIdentity> integration_sources(const Scene& scene) {
        std::vector<GpuDySourceIdentity> result;
        result.reserve(scene.gpu_dy_integration_count());
        for(std::size_t i=0u;i<scene.gpu_dy_integration_count();++i)
            result.push_back(scene.gpu_dy_integration_source(i));
        return result;
    }
    static bool has_host_schedule(const Scene& scene) {
        return !scene.gpu_dy_tasks_.empty();
    }
    static std::size_t compact_host_schedule_result_bytes(const Scene& scene) {
        const auto integrated=scene.gpu_dy_integration_count();
        return integrated*(52u+32u)+
            scene.gpu_dy_tasks_.size()*sizeof(std::uint32_t)+
            scene.gpu_dy_contact_force_count_*sizeof(float)+
            scene.gpu_dy_friction_impulse_count_*sizeof(GpuDyFrictionAnchorResult)+
            scene.gpu_dy_patch_count()*sizeof(std::uint32_t);
    }
    static void verify_compact_body_results(const Scene& scene,
                                            const physx_gpu::SourceDyLaunchStats& stats) {
        const auto inputs=integration_sources(scene);
        const auto active=std::count_if(inputs.begin(),inputs.end(),
            [](const auto& input) { return (input.active&1u)!=0u; });
        std::size_t prefix_end=0u,prefix_count=0u;
        for(std::size_t i=0u;i<scene.gpu_dy_body_count_;++i)
            if(inputs[i].active&1u) {
                prefix_end=i+1u;
                ++prefix_count;
            }
        const auto suffix=inputs.size()-scene.gpu_dy_body_count_;
        const bool sparse=prefix_count<=prefix_end/2u &&
            (prefix_count+suffix+127u)/128u<(prefix_end+suffix+127u)/128u;
        if(stats.free_candidate_scan_rows!=(sparse?prefix_count:prefix_end) ||
           stats.free_candidate_ordinal_bytes!=(sparse?prefix_count*4u:0u))
            throw std::runtime_error("Resident Dy free candidate extent differs from source activity");
        constexpr auto stride=sizeof(GpuDyIntegratedPose)+
            sizeof(physx_gpu::SourceDyPreparedVelocityNative)+sizeof(GpuDySleepState);
        if(stats.integration_record_bytes!=inputs.size()*
                sizeof(physx_gpu::SourceDyPackedIntegrationNative))
            throw std::runtime_error("Resident Dy integration input extent changed");
        const auto owned=scene.gpu_dy_integration_ownership_.empty()
            ?inputs.size():static_cast<std::size_t>(std::count_if(inputs.begin(),inputs.end(),
                [](const auto& source){return source.active!=0u;}));
        if(stats.integration_admission_visits+stats.retained_integration_prefix_records!=owned ||
           stats.integration_admission_materializations!=stats.integration_admission_visits ||
           stats.integration_source_bytes!=inputs.size()*sizeof(GpuDySourceIdentity) ||
           stats.integration_packing_visits+stats.retained_integration_prefix_records<owned ||
           stats.integration_packing_visits+stats.retained_integration_prefix_records>inputs.size())
            throw std::runtime_error("Dy numerical traversal differs from source ownership");
        if(!scene.gpu_dy_source_body_order_ ||
           stats.body_result_bytes!=std::size_t(active)*stride ||
           stats.omitted_inactive_result_bytes!=(inputs.size()-std::size_t(active))*stride)
            throw std::runtime_error("Resident Dy result extent includes inactive source rows");
    }
    static bool actor_has_selected_source(const Scene& scene,BodyId id) {
        return scene.gpu_dy_actor_source_selected(id);
    }
    static std::size_t prewitness_actor_bypasses(const Scene& scene) {
        return scene.gpu_dy_actor_staging_bypasses_;
    }
    static void verify_pre_witness_immovable_sources(const Scene& scene) {
        const auto metadata=scene.gpu_broadphase_->gpu_dy_actor_metadata();
        for(const auto manager_index:scene.indexed_managers_) {
            const auto& manager=scene.manifolds_[manager_index];
            if(!manager.friction_patch_count)continue;
            for(const ShapeId shape:{manager.pair.a,manager.pair.b}) {
                const BodyId body=scene.shapes_[shape].body;
                if(scene.actors_[body].motion!=Scene::Motion::Dynamic &&
                   (!metadata.contains(body) ||
                    !(metadata.reusable_motion(body,0u)&gpu_dy_reuse_actor_pose)))
                    throw std::runtime_error(
                        "Responding contact omitted resident immovable source");
            }
        }
    }
    static std::size_t compact_contact_source_bytes(const Scene& scene) {
        return scene.gpu_dy_contact_prep_pairs_.size()*
            sizeof(GpuDyCompactContactPrep);
    }
    static void verify_early_normal_contract(Scene& scene) {
        Scene::PcmManifoldCache cache{};
        GpuPcmBoxResult result{};
        result.set_primitive(2u,false);
        result.normal={0.f,1.f,0.f};
        std::array<ContactPoint,4> contacts{};
        contacts[0].normal={0.f,0.f,2.f};
        const auto count=scene.publish_gpu_pcm_box_box(
            result,cache,contacts,true,true);
        const auto empty_count=scene.publish_gpu_pcm_box_box(
            result,cache,{},true,true);
        if(count!=2u || empty_count!=2u || !cache.initialized ||
           contacts[0].normal.z!=2.f ||
           contacts[0].normal.y!=0.f ||
           contacts[0].position.y!=0.f ||
           contacts[0].separation!=0.f ||
           contacts[1].position.y!=0.f)
            throw std::runtime_error(
                "Deferred PCM allocated or modified host world contacts");
        result.normal={};
        bool rejected=false;
        try {
            scene.publish_gpu_pcm_box_box(
                result,cache,contacts,true,true);
        }catch(const std::overflow_error&) {
            rejected=true;
        }
        if(!rejected)
            throw std::runtime_error(
                "Sc admitted a missing early PCM friction normal");
    }
    static void verify_early_speculative_admission(
        const Scene& reference,const Scene& gpu) {
        if(!gpu.speculative_connectivity_prepared_)
            throw std::runtime_error(
                "GPU PCM scene did not overlap speculative IslandSim admission");
        if(reference.speculative_island_count_!=
               gpu.speculative_island_count_ ||
           reference.accurate_island_count_!=
               gpu.accurate_island_count_)
            throw std::runtime_error(
                "Early speculative Sc admission changed source island counts: " +
                std::to_string(reference.speculative_island_count_) + "/" +
                std::to_string(gpu.speculative_island_count_) + " speculative, " +
                std::to_string(reference.accurate_island_count_) + "/" +
                std::to_string(gpu.accurate_island_count_) + " accurate");
        for(std::size_t a=0u;a<reference.actors_.size();++a) {
            if(!reference.actors_[a].alive ||
               reference.actors_[a].motion!=Scene::Motion::Dynamic)continue;
            for(std::size_t b=a+1u;b<reference.actors_.size();++b) {
                if(!reference.actors_[b].alive ||
                   reference.actors_[b].motion!=Scene::Motion::Dynamic)continue;
                const auto eq=[a,b](const auto& graph) {
                    return graph.node_island[a]==graph.node_island[b];
                };
                if(eq(reference.speculative_islands_)!=
                       eq(gpu.speculative_islands_) ||
                   eq(reference.accurate_islands_)!=
                       eq(gpu.accurate_islands_))
                    throw std::runtime_error(
                        "Early speculative Sc admission changed source island connectivity");
            }
        }
    }
    static std::size_t reused_contact_preps(const Scene& scene,float seconds) {
        if((scene.gpu_dy_pcm_reservation_count_ || !scene.gpu_dy_contact_prep_pairs_.empty()) &&
           (scene.gpu_dy_contact_frame_.seconds!=seconds ||
            scene.gpu_dy_contact_frame_.inv_dt!=1.0f/seconds))
            throw std::runtime_error("Retained Dy contact frame has obsolete timestep coefficients");
        return scene.gpu_dy_reused_contact_preps_;
    }
    static void set_contact_publication_parallelism(Scene& scene,bool enabled) noexcept {
        scene.parallel_solver_enabled_=enabled;
        scene.parallel_solver_min_descriptors_=1u;
    }
    static std::size_t concurrent_contact_publications(const Scene& scene) noexcept {
        return scene.concurrent_contact_publications_;
    }
    static void verify_device_publication_sources(const Scene& scene,
            std::size_t anchor_position_bytes,std::size_t body_bytes) {
        const auto bodies=scene.gpu_broadphase_->gpu_dy_admitted_body_sources();
        if(bodies.size()!=(scene.gpu_dy_early_actor_ids_.size()+31u)/32u ||
           body_bytes!=bodies.size_bytes() ||
           anchor_position_bytes!=scene.gpu_dy_friction_impulse_count_*
               (sizeof(GpuDyFrictionAnchorResult)-sizeof(GpuDyFrictionAnchorImpulse)))
            throw std::runtime_error("Device publication source extent is inconsistent");
        for(std::size_t i=0u;i<scene.gpu_dy_early_actor_ids_.size();++i) {
            const auto id=scene.gpu_dy_early_actor_ids_[i];
            const bool admitted=(bodies[i/32u]&(1u<<(i&31u)))!=0u;
            const bool published=std::find(scene.solver_active_ids_.begin(),
                scene.solver_active_ids_.end(),id)!=scene.solver_active_ids_.end();
            if(!scene.actors_[id].sleeping && admitted!=published)
                throw std::runtime_error("Sc motion publication changed device body participation");
        }
    }
    static std::size_t invalidated_contact_materials(const Scene& scene) {
        return static_cast<std::size_t>(std::count_if(
            scene.active_edge_handles_.begin(),scene.active_edge_handles_.end(),
            [&](auto edge) {return !scene.gpu_dy_candidate_sources_.at(edge).material.prepared;}));
    }
    static GpuDyPackedContactPrep verify_retained_numerical_material(const Scene& scene,Pair pair) {
        const auto edge=scene.contact_edge_index(pair);
        const auto& material=scene.gpu_dy_candidate_sources_.at(edge).material;
        const auto reversed=scene.island_edges_[edge].gu_order_reversed;
        const auto expected=scene.prepare_contact_material(
            reversed?pair.b:pair.a,reversed?pair.a:pair.b);
        if(!material.prepared || material.max_contact_impulse!=expected.max_contact_impulse ||
           material.static_friction!=expected.static_friction ||
           material.dynamic_friction!=expected.dynamic_friction)
            throw std::runtime_error("Dormant manager lost authored numerical material");
        const auto& prep=scene.gpu_dy_pcm_preps_.at(edge);
        if(prep.pcm_edge()!=edge || prep.material>=scene.gpu_dy_pcm_materials_.size())
            throw std::runtime_error("Dormant manager lost its packed numerical source");
        return prep;
    }
    static std::uint32_t pcm_numerical_edge(const Scene& scene,Pair pair) {
        const auto edge=scene.contact_edge_index(pair);
        if(!scene.gpu_dy_reserves_pcm(edge) ||
           scene.gpu_dy_contact_prep_edge_slot(edge)!=0xffffffffu)
            throw std::runtime_error("PCM candidate lacks edge-only numerical ownership");
        return edge;
    }
    static void invalidate_pcm_refresh_membership(Scene& scene) {
        scene.gpu_dy_pcm_refresh_membership_valid_=false;
    }
    static std::array<std::uint32_t,5> retained_patch_seed(const Scene& scene,Pair pair) {
        const auto& seed=scene.gpu_dy_pcm_patch_seeds_.at(scene.contact_edge_index(pair));
        if((seed.counts&255u)==0u)
            throw std::runtime_error("Dormant manager lost its patch seed");
        return std::bit_cast<std::array<std::uint32_t,5>>(seed);
    }
    static void verify_pcm_reservation_aggregates(const Scene& scene,
            std::optional<std::size_t> visits={}) {
        GpuDyPcmNumericalCapacity expected{};
        std::map<BodyId,std::size_t> immovable;
        std::size_t dynamic_pairs=0u,immovable_refs=0u,history_sources=0u;
        for(const auto edge:scene.active_edge_handles_) {
            if(!scene.gpu_dy_reserves_pcm(edge))continue;
            expected.accumulate(scene.gpu_dy_pcm_patch_seeds_[edge],
                scene.gpu_dy_contact_isolated(scene.island_edges_[edge].pair));
            history_sources+=(scene.gpu_dy_pcm_patch_seeds_[edge].flags&
                gpu_dy_pcm_resident_history)!=0u;
            const auto& record=scene.gpu_dy_pcm_preps_[edge];
            const auto& owner=scene.island_edges_[edge];
            const bool response=scene.gpu_dy_candidate_sources_[edge].material.max_contact_impulse!=0.f;
            const auto endpoint=[&](BodyId id) -> std::uint32_t {
                if(!response)return 0xffffffffu;
                if(scene.actors_[id].motion==Scene::Motion::Dynamic)return gpu_dy_pending_contact_body;
                return static_cast<std::uint32_t>(id*gpu_dy_actor_local_stride)|3u;
            };
            if(record.body0_source!=endpoint(owner.gu_order_reversed?owner.pair.b:owner.pair.a) ||
               record.body1_source!=endpoint(owner.gu_order_reversed?owner.pair.a:owner.pair.b))
                throw std::runtime_error("PCM endpoint records differ from Sc actor ownership");
            dynamic_pairs+=record.body0_source==gpu_dy_pending_contact_body &&
                           record.body1_source==gpu_dy_pending_contact_body;
            for(const auto ref:{record.body0_source,record.body1_source}) {
                if(ref==0xffffffffu || ref==gpu_dy_pending_contact_body)continue;
                ++immovable[(ref&~3u)/gpu_dy_actor_local_stride];
                ++immovable_refs;
            }
        }
        const auto& bounds=scene.gpu_dy_pcm_prefix_bounds_;
        if(scene.gpu_dy_pcm_immovable_refs_!=immovable ||
           bounds.immovable_refs!=immovable_refs || bounds.dynamic_pairs!=dynamic_pairs ||
           bounds.first_immovable!=(immovable.empty()?std::numeric_limits<std::size_t>::max():
               immovable.begin()->first) ||
           bounds.immovable_end!=(immovable.empty()?0u:std::size_t(immovable.rbegin()->first)+1u) ||
           scene.gpu_dy_pcm_history_sources_!=history_sources)
            throw std::runtime_error("PCM reservation endpoint/history aggregates differ from owners");
        if(scene.gpu_dy_pcm_capacity_!=expected ||
           (visits && scene.gpu_dy_pcm_capacity_visits_!=*visits))
            throw std::runtime_error("PCM numerical capacity did not follow reservation lifecycle");
        for(const auto index:scene.indexed_managers_) {
            const auto& manager=scene.manifolds_[index];
            if(!manager.friction_patch_count ||
               !scene.gpu_dy_reserves_pcm(manager.edge_handle))
                continue;
            const auto edge=manager.edge_handle;
            const auto report=scene.gpu_dy_candidate_sources_[edge].pcm_report;
            const auto patch=scene.gpu_dy_pcm_patch_seeds_[edge].published(report);
            const auto& published=scene.friction_patches_.at(manager.friction_patch_offset);
            if((report&gpu_dy_pcm_extent_valid_bit)==0u ||
               manager.friction_patch_count!=1u ||
               manager.solver_offset!=0u || published.row_offset!=0u ||
               patch.contact_count!=manager.count ||
               published.contact_count!=patch.contact_count ||
               published.anchor_count!=patch.anchor_count ||
               published.broken!=(patch.broken!=0u))
                throw std::runtime_error("PCM numerical report lost its persistent contact owner");
        }
    }
    static std::size_t skipped_pcm_preps(const Scene& scene) noexcept {
        return scene.gpu_dy_skipped_pcm_preps_;
    }
    static std::size_t reused_pcm_seed_pairs(const Scene& scene) noexcept {
        return scene.gpu_dy_reused_pcm_seed_pairs_;
    }
    static void verify_pcm_history_source_count(const Scene& scene,std::size_t count) {
        std::size_t expected=0u;
        for(const auto edge:scene.active_edge_handles_) {
            if(!scene.gpu_dy_reserves_pcm(edge))continue;
            expected+=(scene.gpu_dy_pcm_patch_seeds_.at(edge).flags&
                       gpu_dy_pcm_resident_history)!=0u;
        }
        if(count!=expected || scene.gpu_dy_pcm_history_sources_!=expected)
            throw std::runtime_error("Retained PCM history source count differs from seeds");
    }
    static std::size_t verify_pcm_recheck_membership(const Scene& scene) {
        if(!scene.gpu_dy_pcm_schedule_reusable_)return 0u;
        if(scene.gpu_pcm_results_.size()!=scene.gpu_pcm_pairs_.size() ||
           scene.gpu_dy_pcm_reservation_count_<scene.gpu_pcm_pairs_.size() ||
           scene.gpu_dy_contact_prep_pairs_.size()!=
               scene.gpu_dy_gu_managers_.size() ||
           scene.gpu_dy_pcm_refresh_has_misses_!=std::any_of(
               scene.gpu_pcm_results_.begin(),scene.gpu_pcm_results_.end(),
               [](const auto& result) {return result.count()==0u;}))
            throw std::runtime_error("Retained PCM schedule lost its source extent or touch classification");
        std::size_t persistent_probes=0u;
        for(std::size_t i=0u;i<scene.gpu_pcm_pairs_.size();++i) {
            const auto transition=scene.gpu_pcm_results_[i].touch_transition();
            const auto edge=scene.gpu_pcm_pairs_[i].edge;
            if(!scene.gpu_dy_reserves_pcm(edge) ||
               scene.gpu_dy_contact_prep_edge_slot(edge)!=0xffffffffu)
                throw std::runtime_error("Retained PCM recheck lost its refresh owner");
            const auto recheck=std::lower_bound(scene.gpu_dy_pcm_recheck_.begin(),
                scene.gpu_dy_pcm_recheck_.end(),edge,[&](auto a,auto b) {
                    return scene.island_edges_[a].shapes<scene.island_edges_[b].shapes;
                });
            const bool queued=recheck!=scene.gpu_dy_pcm_recheck_.end() && *recheck==edge;
            const auto& numerical=scene.gpu_dy_candidate_sources_.at(scene.gpu_pcm_pairs_[i].edge);
            const bool special=numerical.retained_count!=0u ||
                numerical.material.max_contact_impulse==0.f;
            if(transition==GpuPcmTouchTransition::Found ||
               transition==GpuPcmTouchTransition::Lost || special) {
                if(!queued)
                    throw std::runtime_error("PCM recheck omitted a changed source");
            }else if(transition==GpuPcmTouchTransition::Persists &&
                     scene.gpu_dy_candidate_sources_.at(scene.gpu_pcm_pairs_[i].edge).probe_history) {
                if(queued)
                    throw std::runtime_error("Persistent device PCM history queued host refresh");
                ++persistent_probes;
            }
        }
        return persistent_probes;
    }
    static void verify_early_pcm_numerical_materials(const Scene& scene) {
        if(scene.gpu_pcm_pairs_.empty() ||
           scene.gpu_dy_candidate_sources_.size()!=scene.island_edges_.size())
            throw std::runtime_error(
                "Resident PCM numerical preparation lacks candidate sources");
        std::size_t pcm_source=0u;
        for(std::size_t i=0u;i<scene.previous_pairs_.size();++i) {
            const auto pair=scene.previous_pairs_[i];
            const auto edge=scene.active_edge_handles_[i];
            if(edge>=scene.island_edges_.size() ||
               !(scene.island_edges_[edge].shapes==pair))
                throw std::runtime_error(
                    "Pre-witness numerical source differs from Sc candidate identity");
            const auto reversed=scene.island_edges_[edge].gu_order_reversed;
            const auto first=reversed?pair.b:pair.a;
            const auto second=reversed?pair.a:pair.b;
            const auto slot=scene.gpu_dy_contact_prep_slot(i);
            const auto expected_pcm=pcm_source<scene.gpu_pcm_pairs_.size() &&
                scene.gpu_pcm_pairs_[pcm_source].edge==edge
                    ?static_cast<std::uint32_t>(pcm_source++)
                    :0xffffffffu;
            if(slot==0xffffffffu && !scene.gpu_dy_reserves_pcm(edge))continue;
            if(slot!=0xffffffffu && slot>=scene.gpu_dy_contact_prep_pairs_.size())
                throw std::runtime_error(
                    "Numerical source material has no compact record");
            const auto& actual=scene.gpu_dy_candidate_sources_.at(edge).material;
            const auto expected=scene.prepare_contact_material(first,second);
            if((expected_pcm!=0xffffffffu &&
                scene.gpu_pcm_pairs_[expected_pcm].edge!=edge) ||
               !actual.prepared ||
               actual.rest_distance!=expected.rest_distance ||
               actual.pair_slop!=expected.pair_slop ||
               actual.max_contact_impulse!=expected.max_contact_impulse ||
               actual.max_penetration_bias!=expected.max_penetration_bias ||
               actual.restitution!=expected.restitution ||
               actual.damping!=expected.damping ||
               actual.static_friction!=expected.static_friction ||
               actual.dynamic_friction!=expected.dynamic_friction ||
               actual.acceleration_spring!=expected.acceleration_spring ||
               actual.disable_friction!=expected.disable_friction ||
               actual.disable_strong_friction!=expected.disable_strong_friction)
                throw std::runtime_error(
                    "Sc candidate numerical source changed across witness publication");
        }
        if(pcm_source!=scene.gpu_pcm_pairs_.size())
            throw std::runtime_error("Pre-witness numerical sources skipped PCM pairs");
        std::size_t active_sources=0u,active_pcm_cursor=0u;
        std::vector<bool> seen(scene.gpu_dy_contact_prep_pairs_.size(),false);
        for(std::size_t i=0u;i<scene.previous_pairs_.size();++i) {
            const auto pair=scene.previous_pairs_[i];
            const auto edge=scene.active_edge_handles_[i];
            const auto expected_pcm=active_pcm_cursor<scene.gpu_pcm_pairs_.size() &&
                scene.gpu_pcm_pairs_[active_pcm_cursor].edge==edge
                ?static_cast<std::uint32_t>(active_pcm_cursor++):0xffffffffu;
            const auto slot=scene.gpu_dy_contact_prep_slot(i);
            const bool retained_pcm=expected_pcm==0xffffffffu &&
                scene.gpu_dy_source_body_order_ &&
                scene.island_edges_[edge].connected &&
                retains_pcm_pair(scene,pair);
            if(scene.gpu_dy_source_body_order_ && (retained_pcm || expected_pcm!=0xffffffffu)) {
                if(!scene.gpu_dy_reserves_pcm(edge) || slot!=0xffffffffu)
                    throw std::runtime_error("PCM allocated compact numerical preparation");
                continue;
            }
            if(slot==0xffffffffu)continue;
            if(slot>=scene.gpu_dy_contact_prep_pairs_.size() ||
               scene.gpu_dy_contact_prep_pairs_[slot].manager_edge!=edge ||
               seen[slot] ||
               scene.gpu_dy_contact_prep_pairs_[slot].pcm_source!=expected_pcm ||
               scene.gpu_dy_contact_prep_pairs_[slot].source_body0!=
                   scene.shapes_[scene.island_edges_[edge].gu_order_reversed
                       ?pair.b:pair.a].body ||
               scene.gpu_dy_contact_prep_pairs_[slot].source_body1!=
                   scene.shapes_[scene.island_edges_[edge].gu_order_reversed
                       ?pair.a:pair.b].body)
                throw std::runtime_error(
                    "Dy compact preparation lost its Sc source mapping");
            seen[slot]=true;
            ++active_sources;
        }
        if(active_pcm_cursor!=scene.gpu_pcm_pairs_.size())
            throw std::runtime_error("Compact Dy numerical sources omitted PCM candidates");
        if(active_sources!=scene.gpu_dy_contact_prep_pairs_.size() ||
           !std::all_of(seen.begin(),seen.end(),[](bool used) {return used;}))
            throw std::runtime_error(
                "Dy compact preparation has missing or unused source records");
        for(const auto& request:scene.gpu_pcm_pairs_) {
            const auto slot=scene.gpu_dy_contact_prep_edge_slot(request.edge);
            if(slot==0xffffffffu && !scene.gpu_dy_reserves_pcm(request.edge))continue;
            const auto& actual=scene.gpu_dy_candidate_sources_.at(request.edge).material;
            const auto expected=scene.prepare_contact_material(
                request.first,request.second);
            if(!actual.prepared ||
               actual.rest_distance!=expected.rest_distance ||
               actual.pair_slop!=expected.pair_slop ||
               actual.max_contact_impulse!=expected.max_contact_impulse ||
               actual.max_penetration_bias!=expected.max_penetration_bias ||
               actual.restitution!=expected.restitution ||
               actual.damping!=expected.damping ||
               actual.static_friction!=expected.static_friction ||
               actual.dynamic_friction!=expected.dynamic_friction ||
               actual.acceleration_spring!=expected.acceleration_spring ||
               actual.disable_friction!=expected.disable_friction ||
               actual.disable_strong_friction!=expected.disable_strong_friction)
                throw std::runtime_error(
                    "Resident PCM candidate material differs from authored input");
        }
        for(const auto& manifold:scene.manifolds_) {
            if(manifold.pcm_result_index==0xffffffffu ||
               !manifold.friction_patch_count)continue;
            const auto index=manifold.pcm_result_index;
            if(index>=scene.gpu_pcm_pairs_.size() ||
               scene.gpu_pcm_pairs_[index].edge!=manifold.edge_handle)
                throw std::runtime_error(
                    "Resident PCM numerical material lost its source EdgeIndex");
            const auto prep_index=scene.gpu_dy_contact_prep_slot(manifold.candidate_ordinal);
            const auto& material=scene.gpu_dy_candidate_sources_.at(manifold.edge_handle).material;
            if(scene.gpu_dy_source_body_order_) {
                if(!scene.gpu_dy_reserves_pcm(manifold.edge_handle) || prep_index!=0xffffffffu)
                    throw std::runtime_error("Resident PCM material acquired a compact source");
            }else {
                if(prep_index>=scene.gpu_dy_contact_prep_pairs_.size())
                    throw std::runtime_error("Host PCM material lacks numerical preparation");
                const auto& prep=scene.gpu_dy_contact_prep_pairs_[prep_index];
                if(prep.pcm_source!=index || prep.manager_edge!=manifold.edge_handle)
                    throw std::runtime_error("Host PCM preparation lost its source");
            }
            physx_gpu::SourceScDeviceIslandFixture::verify_contact_material(
                static_cast<const physx_gpu::SourceScOwnedGpuBroadphaseNative&>(
                    *scene.gpu_broadphase_),prep_index,manifold.edge_handle,material,
                    scene.gpu_dy_contact_sources().pcm_stream);
        }
    }
    static void verify_cpu_dy_omits_device_materials(const Scene& scene) {
        if(!scene.gpu_dy_candidate_sources_.empty())
            throw std::runtime_error(
                "CPU Dy prepared unused GPU numerical sources");
    }
    static std::size_t expected_mixed_contact_source_count(const Scene& scene) {
        const bool early=scene.gpu_dy_source_body_order_;
        std::size_t count=early?scene.gpu_pcm_pairs_.size():0u;
        for(const auto& manager:scene.manifolds_)
            if(manager.friction_patch_count &&
               (!early || manager.pcm_result_index==0xffffffffu))
                ++count;
        return count;
    }
    static std::size_t packed_contact_prep_count(const Scene& scene,bool authored) {
        return authored?scene.island_edges_.size():scene.gpu_dy_contact_prep_pairs_.size();
    }
    static std::array<std::size_t,2> numerical_prep_sizes(
        const Scene& scene) {
        return {scene.gpu_dy_contact_prep_pairs_.size(),
                scene.gpu_dy_contact_prep_indices_.size()};
    }
    static void verify_collision_only_omits_numerical_preps(
        const Scene& scene,std::array<std::size_t,2> previous) {
        if(numerical_prep_sizes(scene)!=previous)
            throw std::runtime_error(
                "Collision-only PCM modified numerical preparation records");
    }
    static void poison_normal_impulse_scratch(Scene& scene) {
        scene.step_checkpoint_.normal_impulses.assign(
            scene.contact_points_.size(),std::numeric_limits<double>::quiet_NaN());
    }
    static bool has_early_device_admission(const Scene& scene) {
        return scene.gpu_dy_early_islands_;
    }
    static bool has_source_body_order(const Scene& scene) {
        return scene.gpu_dy_source_body_order_;
    }
    static bool has_identity_device_body_order(const Scene& scene) {
        if(!scene.gpu_dy_source_body_order_ ||
           scene.gpu_dy_early_joint_count_!=0u ||
           scene.gpu_dy_early_actor_ids_.size()!=scene.solver_active_ids_.size())
            return false;
        for(std::size_t i=0u;i<scene.gpu_dy_early_actor_ids_.size();++i) {
            const auto id=scene.gpu_dy_early_actor_ids_[i];
            if(scene.actors_[id].solver_row_generation!=
                   scene.solver_preparation_generation_ ||
               scene.actors_[id].solver_row_index!=i)
                return false;
        }
        return true;
    }
    static std::size_t cpu_responding_descriptor_count(const Scene& scene) {
        std::size_t count=0u;
        for(std::size_t i=0u;i<scene.constraint_descriptors_.size();++i) {
            if(scene.constraint_partitions_[i]==scene.invalid_instance)continue;
            const auto& descriptor=scene.constraint_descriptors_[i];
            if(descriptor.row_count!=0u ||
               (scene.manifolds_[descriptor.index].count!=0u &&
                std::min(scene.actors_[descriptor.body0].dynamics.max_contact_impulse,
                         scene.actors_[descriptor.body1].dynamics.max_contact_impulse)!=0.f))
                ++count;
        }
        return count;
    }
    static void verify_device_numerical_response_ownership(
        const Scene& scene) {
        if(!scene.gpu_dy_early_islands_ ||
           !scene.gpu_dy_responding_island_count_ ||
           !scene.ordered_constraints_.empty() ||
           scene.gpu_dy_candidate_edge_count()==0u)
            throw std::runtime_error(
                "Early device Sc graph retained host numerical descriptors");
        verify_resident_manager_sources(scene);
    }
    static std::uint32_t numerical_manager_patch_count(const Scene& scene,std::size_t candidate) {
        if(!scene.gpu_dy_pcm_reservation_count_)
            return scene.gpu_dy_manifolds_.at(candidate).patch_count;
        const auto edge=scene.active_edge_handles_.at(candidate);
        if(scene.gpu_dy_reserves_pcm(edge))
            return (scene.gpu_dy_pcm_patch_seeds_.at(edge).counts&255u)?1u:0u;
        const auto slot=scene.gpu_dy_contact_prep_edge_slot(edge);
        return slot<scene.gpu_dy_gu_managers_.size()
            ?scene.gpu_dy_gu_managers_[slot].patch_count:0u;
    }
    static void verify_resident_manager_sources(const Scene& scene) {
        if(!scene.gpu_dy_source_body_order_ || scene.gpu_dy_pcm_reservation_count_==0u)return;
        const auto resident=scene.gpu_dy_resident_managers();
        if(!scene.gpu_dy_manifolds_.empty() ||
           !resident.source_indices.empty() || !resident.preps.empty() ||
           resident.candidate_edges.data()!=scene.active_edge_handles_.data() ||
           resident.candidate_edges.size()!=scene.previous_pairs_.size() ||
           scene.gpu_dy_pcm_preps_.size()!=scene.island_edges_.size() ||
           scene.gpu_dy_pcm_patch_seeds_.size()!=scene.island_edges_.size())
            throw std::runtime_error("Resident PCM retained compact preparation identity");
        std::size_t pcm=0u;
        for(std::size_t i=0u;i<scene.island_edges_.size();++i) {
            const auto edge=static_cast<Scene::EdgeIndex>(i);
            const bool reserved=scene.gpu_dy_reserves_pcm(edge);
            pcm+=reserved;
            if((reserved && scene.gpu_dy_contact_prep_edge_slot(edge)!=0xffffffffu) ||
               (!reserved && scene.gpu_dy_pcm_patch_seeds_[edge].counts!=0u))
                throw std::runtime_error("PCM edge acquired compact ownership or stale patch seed");
        }
        if(pcm!=resident.pcm_count)
            throw std::runtime_error("PCM numerical reservation count differs from edge owners");
        for(std::size_t slot=0u;slot<scene.gpu_dy_contact_prep_pairs_.size();++slot) {
            const auto& prep=scene.gpu_dy_contact_prep_pairs_[slot];
            const auto edge=prep.manager_edge;
            if(edge>=scene.island_edges_.size() ||
               scene.gpu_dy_contact_prep_edge_slot(edge)!=slot ||
               prep.pcm_source!=0xffffffffu)
                throw std::runtime_error("Gu compact preparation acquired PCM ownership");
            const auto source=scene.gpu_dy_pcm_preps_[edge].source;
            const bool responds=slot<resident.gu.size() && resident.gu[slot].patch_count!=0u;
            if(source!=(responds?gpu_dy_gu_manager_bit|static_cast<std::uint32_t>(slot):0xffffffffu) ||
               (responds && resident.gu[slot].prep_index!=resident.pcm_count+slot))
                throw std::runtime_error("Gu preparation lost its packed numerical owner");
        }
        if(resident.gu.size()>scene.gpu_dy_contact_prep_pairs_.size())
            throw std::runtime_error("Gu manager has no compact preparation");
        for(const auto edge:scene.free_edge_handles_)
            if(scene.gpu_dy_contact_prep_edge_slot(edge)!=0xffffffffu ||
               scene.gpu_dy_reserves_pcm(edge))
                throw std::runtime_error("Recycled EdgeIndex retained numerical ownership");
        for(const auto& request:scene.gpu_pcm_pairs_)
            if(!scene.gpu_dy_reserves_pcm(request.edge))
                throw std::runtime_error("PCM refresh has no numerical reservation");
        const auto retained=static_cast<std::size_t>(std::count_if(
            scene.active_edge_handles_.begin(),scene.active_edge_handles_.end(),
            [&](const auto edge) {
                const bool touching=scene.island_edges_[edge].connected &&
                    retains_pcm_pair(scene,scene.island_edges_[edge].shapes);
                if(touching && !scene.gpu_dy_reserves_pcm(edge))
                    throw std::runtime_error("Retained PCM touch has no numerical reservation");
                return touching;
            }));
        if(scene.gpu_dy_pcm_reservation_count_!=scene.gpu_pcm_pairs_.size()+retained)
            throw std::runtime_error("Resident PCM patch sources lost producer ownership");
        std::size_t gu_patches=0u;
        for(const auto& manager:scene.gpu_dy_gu_managers_)
            gu_patches+=manager.patch_count;
        if(gu_patches!=scene.gpu_dy_patches_.size())
            throw std::runtime_error("Resident PCM retained full host patch records");
        if(scene.gpu_dy_pcm_anchor_prefix_*2u!=scene.gpu_dy_prewitness_friction_rows_ ||
           scene.gpu_dy_friction_anchors_.size()*2u+
               scene.gpu_dy_prewitness_friction_rows_!=scene.prepared_friction_rows_)
            throw std::runtime_error("Resident PCM retained dense host anchor inputs");
    }
    static void verify_gpu_source_candidate_descriptors(
        const Scene& scene) {
        verify_pre_witness_immovable_sources(scene);
        verify_resident_manager_sources(scene);
        if(scene.gpu_dy_contact_manager_count()!=scene.previous_pairs_.size())
            throw std::runtime_error(
                "GPU Dy contact table does not cover source candidates");
        for(const auto& manager_index:scene.indexed_managers_) {
            const auto& manager=scene.manifolds_[manager_index];
            const auto candidate=manager.candidate_ordinal;
            if(candidate>=scene.gpu_dy_contact_manager_count() ||
               ((manager.friction_patch_count || !scene.gpu_dy_source_body_order_) &&
                numerical_manager_patch_count(scene,candidate)!=
                   manager.friction_patch_count))
                throw std::runtime_error(
                    "GPU Dy numerical manager lost its source candidate");
        }
        for(const auto& descriptor:scene.ordered_constraints_) {
            if((descriptor.row_count&255u)!=0u)continue;
            const auto candidate=descriptor.index;
            if(candidate>=scene.previous_pairs_.size() ||
               candidate>=scene.active_edge_handles_.size())
                throw std::runtime_error(
                    "GPU Dy descriptor references a non-candidate manager");
            const auto edge=scene.active_edge_handles_[candidate];
            if(edge>=scene.manifold_by_edge_.size() ||
               scene.manifold_by_edge_[edge].generation!=
                   scene.manifold_lookup_generation_ ||
               scene.manifold_by_edge_[edge].index>=scene.manifolds_.size())
                throw std::runtime_error(
                    "GPU Dy candidate has no published Sc contact identity");
            const auto& manager=scene.manifolds_[
                scene.manifold_by_edge_[edge].index];
            if(manager.candidate_ordinal!=candidate ||
               manager.edge_handle!=edge ||
               !(manager.pair==scene.previous_pairs_[candidate]) ||
               numerical_manager_patch_count(scene,candidate)!=
                   manager.friction_patch_count)
                throw std::runtime_error(
                    "GPU Dy candidate and Sc contact preparation disagree");
        }
    }
    static std::uint64_t early_graph_revision(const Scene& scene) noexcept {
        return scene.gpu_dy_early_graph_revision_;
    }
    static std::span<const BodyId> early_actor_roster(const Scene& scene) {
        return scene.gpu_dy_early_actor_ids_;
    }
    static void verify_graph_roster_metadata(const Scene& scene,std::size_t edits) {
        const auto roster=early_actor_roster(scene);
        const auto prefix=scene.gpu_dy_graph_integration_prefix();
        const auto [first,last]=std::minmax_element(roster.begin(),roster.end());
        if(roster.empty() || prefix.first_actor!=*first ||
           prefix.actor_end!=std::size_t(*last)+1u ||
           scene.gpu_dy_graph_metadata_visits_!=edits ||
           prefix.shape_targets!=std::any_of(roster.begin(),roster.end(),[&](BodyId id) {
               return scene.actors_[id].simulation_shape_count!=0u;
           }) ||
           prefix.positive_mass!=std::all_of(roster.begin(),roster.end(),[&](BodyId id) {
               return scene.actors_[id].inverse_mass>0.f;
           }) ||
           scene.gpu_dy_graph_missing_inertia_sources_!=static_cast<std::size_t>(
               std::count_if(roster.begin(),roster.end(),[&](BodyId id) {
                   return !scene.actors_[id].angular_inertia_available;
               })))
            throw std::runtime_error("Contact lifecycle rebuilt or lost graph actor metadata");
    }
    static bool early_graph_valid(const Scene& scene) noexcept {
        return scene.gpu_dy_early_graph_valid_;
    }
    static std::uint64_t early_wake_revision(const Scene& scene) noexcept {
        return scene.gpu_dy_early_wake_revision_;
    }
    static bool cached_node_preparation(const Scene& scene) noexcept {
        return scene.gpu_dy_cached_node_preparation_;
    }
    static bool staged_integration_order_current(const Scene& scene) noexcept {
        return scene.gpu_dy_staged_integration_prefix_.actor_order_epoch!=0u &&
            scene.gpu_dy_staged_integration_prefix_.actor_order_epoch==
                scene.gpu_dy_actor_order_epoch_;
    }
    static bool has_prewitness_solve(const Scene& scene) noexcept {
        return scene.gpu_dy_prewitness_solve_;
    }
    static bool has_early_speculative_publication(const Scene& scene) noexcept {
        return scene.speculative_connectivity_prepared_;
    }
    static bool has_retained_wide_topology(const Scene& scene) {
        return scene.gpu_broadphase_->gpu_dy_candidate_wide_bounds().stages!=0u;
    }
    static auto island_activity_identity(const Scene& scene) noexcept {
        return std::tuple{scene.accurate_islands_.active_island_visit_stamp,
            scene.speculative_islands_.active_island_visit_stamp,
            scene.accurate_islands_.active_islands.data(),
            scene.indexed_managers_.data(),
            scene.speculative_sleep_visit_stamp_};
    }
    static bool sparse_singleton_activity(const Scene& scene,BodyId id,bool wake) noexcept {
        const auto& checkpoint=scene.step_checkpoint_;
        // Independent free-flight activity changes the task bounds,
        // never the ordered Gu manager publication.
        if(checkpoint.indexed_managers_saved)return false;
        for(bool accurate:{false,true}) {
            const auto& graph=accurate?scene.accurate_islands_:scene.speculative_islands_;
            const auto& nodes=checkpoint.active_node_edits[accurate];
            const auto& islands=checkpoint.active_island_edits[accurate];
            if(checkpoint.active_nodes_saved[accurate] ||
               checkpoint.active_islands_saved[accurate] ||
               nodes.size()!=1u || islands.size()!=1u ||
               nodes[0].id!=id || islands[0].id!=graph.node_island[id] ||
               (nodes[0].index==Scene::invalid_instance)!=wake ||
               (islands[0].index==Scene::invalid_instance)!=wake ||
               (graph.active_node_index[id]!=Scene::invalid_instance)!=wake)
                return false;
        }
        return true;
    }
    static std::uint32_t independent_slot(const Scene& scene,BodyId id) {
        const auto slot=scene.gpu_dy_independent_slot(id);
        if(slot==Scene::invalid_solver_row ||
           scene.gpu_dy_scheduled_result_ordinal(id)!=scene.gpu_dy_early_actor_ids_.size()+slot)
            throw std::runtime_error("Independent motion has no relative source slot");
        return slot;
    }
    static bool reused_activity(const Scene& scene) noexcept {
        return scene.gpu_dy_activity_reused_;
    }
    static bool only_actor_edits(const Scene& scene,
            std::initializer_list<BodyId> ids) noexcept {
        const auto& dirty=scene.gpu_dy_integration_dirty_ordinals_;
        return dirty.size()==ids.size() &&
            std::all_of(ids.begin(),ids.end(),[&](BodyId id) {
                return std::find(dirty.begin(),dirty.end(),
                    scene.gpu_dy_scheduled_result_ordinal(id))!=dirty.end();
            });
    }
    static void verify_singleton_wake_admission(const Scene& scene) {
        if(!scene.gpu_dy_prewitness_solve_ ||
           scene.gpu_dy_early_actor_ids_.size()!=1u ||
           !scene.gpu_dy_island_node_flags_.empty())
            throw std::runtime_error(
                "Singleton physical touch retained speculative wake membership");
    }
    static void verify_active_manager_order(const Scene& scene) {
        std::size_t manager_position=0u;
        for(const auto handle:scene.accurate_islands_.active_islands) {
            const auto& island=scene.accurate_islands_.islands[handle];
            for(auto edge=island.first_contact;edge!=Scene::invalid_edge;
                edge=scene.island_edges_[edge].island_next) {
                if(manager_position>=scene.indexed_managers_.size() ||
                   scene.manifolds_[scene.indexed_managers_[manager_position++]].edge_handle!=edge)
                    throw std::runtime_error("Submitted manager order differs from active island ownership");
            }
        }
        if(manager_position!=scene.indexed_managers_.size())
            throw std::runtime_error("Submitted manager publication retained inactive contacts");
    }
    static void verify_pre_witness_device_admission(const Scene& scene) {
        verify_pre_witness_immovable_sources(scene);
        if(scene.gpu_dy_prewitness_solve_) {
            verify_active_manager_order(scene);
            if(scene.solver_tasks_.size()!=
               (scene.accurate_islands_.active_islands.empty()?0u:1u))
                throw std::runtime_error("Submitted Dy retained host numerical task grouping");
            if(!scene.indexed_joints_.empty())
                throw std::runtime_error("Submitted Dy retained a host joint index stream");
            std::size_t solved=0u,free=0u;
            for(const auto& task:scene.solver_tasks_) {
                if(task.joint_end!=0u)
                    throw std::runtime_error("Submitted task retained a host joint range");
                for(std::size_t batch=task.first_batch;batch<task.batch_end;++batch) {
                    const auto island=scene.accurate_islands_.islands[
                        scene.accurate_islands_.active_islands[batch]].accurate_batch;
                    for(std::size_t node=scene.accurate_island_offsets_[island];
                        node<scene.accurate_island_offsets_[island+1];++node) {
                        const auto id=scene.accurate_island_nodes_[node];
                        const auto& actor=scene.actors_[id];
                        if(actor.sleeping)continue;
                        if(actor.solver_row_generation==scene.solver_preparation_generation_ &&
                           actor.solver_row_prepared) {
                            if(solved>=scene.solver_active_ids_.size() ||
                               scene.solver_active_ids_[solved++]!=id)
                                throw std::runtime_error("Submitted task lost responding body order");
                        }else if(free>=scene.gpu_dy_free_ids_.size() ||
                                 scene.gpu_dy_free_ids_[free++]!=id)
                            throw std::runtime_error("Submitted task lost free body order");
                    }
                }
                if(solved!=task.solver_body_end || free!=task.gpu_free_end)
                    throw std::runtime_error("Submitted task body publication range is incomplete");
            }
            if(solved!=scene.solver_active_ids_.size() ||
               free!=scene.gpu_dy_free_ids_.size())
                throw std::runtime_error("Submitted task publication omitted body results");
        }
        std::size_t selected=0u;
        for(BodyId id=0u;id<scene.actors_.size();++id) {
            const auto& actor=scene.actors_[id];
            if(actor_has_selected_source(scene,id))++selected;
            if(scene.gpu_dy_prewitness_solve_ && actor.alive &&
               actor.motion==Scene::Motion::Dynamic) {
                const bool required=!actor.sleeping ||
                    scene.gpu_dy_find_source_body_index(id)!=Scene::invalid_solver_row ||
                    std::ranges::find(scene.accurate_islands_.nodes_to_deactivate,id)!=
                        scene.accurate_islands_.nodes_to_deactivate.end();
                const auto graph=scene.gpu_dy_find_source_body_index(id);
                const auto independent=scene.gpu_dy_independent_slot(id);
                const auto ordinal=graph!=Scene::invalid_solver_row?graph:
                    independent!=Scene::invalid_solver_row
                        ?scene.gpu_dy_integration_sources_.size()+independent:Scene::invalid_solver_row;
                const bool owned=ordinal<scene.gpu_dy_integration_count() &&
                    scene.gpu_dy_integration_source(ordinal).source_actor==id &&
                    (scene.gpu_dy_integration_source(ordinal).active&1u);
                if(required!=owned)
                    throw std::runtime_error("Scheduled actor has incorrect numerical ownership");
            }
        }
        const auto joints=scene.gpu_dy_early_joint_count_;
        const bool source_body_order=scene.gpu_dy_source_body_order_;
        if(source_body_order && !scene.gpu_dy_prewitness_solve_) {
            const auto owned=std::accumulate(
                scene.gpu_dy_integration_ownership_.begin(),
                scene.gpu_dy_integration_ownership_.end(),std::size_t{0},
                [](std::size_t count,std::uint64_t bits) {
                    return count+std::popcount(bits);
                });
            if(owned!=scene.solver_active_ids_.size()+scene.gpu_dy_free_ids_.size())
                throw std::runtime_error("Joined Sc numerical sources differ from task ownership");
            const auto verify_source=[&](BodyId id,std::size_t ordinal) {
                if(ordinal>=scene.gpu_dy_integration_sources_.size())
                    throw std::runtime_error("Joined Sc source exceeds numerical extent");
                const auto source=scene.gpu_dy_integration_source(ordinal);
                if(source.source_actor!=id ||
                   !(source.active&1u))
                    throw std::runtime_error("Joined Sc source lost its task identity");
            };
            for(const auto id:scene.solver_active_ids_)
                verify_source(id,scene.gpu_dy_source_body_index(id));
            auto suffix_end=scene.gpu_dy_body_count_;
            for(std::size_t i=0u;i<scene.gpu_dy_free_ids_.size();++i) {
                const auto id=scene.gpu_dy_free_ids_[i];
                const auto ordinal=scene.gpu_dy_free_result_ordinal(i);
                if(scene.gpu_dy_find_source_body_index(id)==Scene::invalid_solver_row &&
                   ordinal!=suffix_end++)
                    throw std::runtime_error("Joined Sc free-flight suffix lost its actor order");
                verify_source(id,ordinal);
            }
            if(suffix_end!=scene.gpu_dy_integration_sources_.size())
                throw std::runtime_error("Joined Sc free-flight suffix has incorrect extent");
        }
        if(!scene.gpu_dy_early_islands_ ||
           scene.gpu_dy_island_joint_edges_.size()!=joints ||
           scene.gpu_dy_island_contact_edges_.size()!=scene.island_edges_.size() ||
           scene.gpu_dy_early_actor_ids_.empty() ||
           selected!=scene.gpu_dy_selected_actor_count_)
            throw std::runtime_error(
                "Sc compact graph and staged actor ownership disagree");
        const auto& owner=*static_cast<const
            physx_gpu::SourceScOwnedGpuBroadphaseNative*>(
                scene.gpu_broadphase_.get());
        physx_gpu::SourceScDeviceIslandFixture::verify_island_source_extent(
            owner,scene.gpu_dy_early_actor_ids_.size(),
            scene.gpu_dy_island_node_flags_.size());
        const auto responses=joints+std::count_if(
            scene.active_edge_handles_.begin(),scene.active_edge_handles_.end(),
            [&](const auto edge) {
                const auto pair=scene.island_edges_[edge].pair;
                return scene.actors_[pair.a].dynamics.max_contact_impulse!=0.f &&
                       scene.actors_[pair.b].dynamics.max_contact_impulse!=0.f;
            });
        physx_gpu::SourceScDeviceIslandFixture::verify_complete_contact_classification(
            owner,scene.gpu_dy_island_contact_edges_,scene.active_edge_handles_,
            responses,scene.gpu_dy_early_graph_non_singleton_count_==0u);
        physx_gpu::SourceScDeviceIslandFixture::verify_motion_readback_released(owner);
        const auto edge_bytes=candidate_source_bytes(scene);
        const auto contact_bytes=scene.active_edge_handles_.empty()?0u:
            scene.island_edges_.size()*sizeof(GpuDyCandidateContact)+
            scene.active_edge_handles_.size()*sizeof(std::uint32_t);
        const auto bytes=edge_bytes+
            scene.gpu_dy_island_node_flags_.size()*sizeof(std::uint32_t);
        const auto direct=owner.sc_island_source_direct_bytes();
        const auto staged=owner.sc_island_source_upload_bytes();
        const auto retained=owner.sc_island_source_retained_bytes();
        if(direct+staged+retained!=bytes ||
           (physx_gpu::SourceScDeviceIslandFixture::shared_frame_input(owner)
                ?(direct>bytes-contact_bytes || staged>contact_bytes)
                :direct!=0u))
            throw std::runtime_error(
                "Pre-witness Sc numerical graph used an unexpected source transfer");
        if(!scene.solver_rows_.empty())
            throw std::runtime_error("GPU Dy allocated CPU numerical rows");
        std::size_t previous_row=0u;
        bool seen_row=false;
        for(std::size_t i=0u;i<scene.gpu_dy_early_actor_ids_.size();++i) {
            const auto id=scene.gpu_dy_early_actor_ids_[i];
            if(scene.gpu_dy_find_source_body_index(id)!=i)
                throw std::runtime_error("Early Sc actor source lost its unique ordinal");
            if(scene.gpu_dy_prewitness_solve_) {
                if(i>=scene.gpu_dy_integration_sources_.size())
                    throw std::runtime_error("Early Sc actor source has no integration record");
                const auto source=scene.gpu_dy_integration_source(i);
                if(source.source_actor!=id || !(source.active&1u))
                    throw std::runtime_error("Early Sc actor source lost numerical ownership");
            }
            const auto& actor=scene.actors_[id];
            if(actor.solver_row_generation!=
               scene.solver_preparation_generation_)continue;
            if(scene.gpu_dy_prewitness_solve_
                ?actor.solver_row_index!=i
                :actor.solver_row_index>=scene.solver_ordinal_count_ ||
                    (seen_row && actor.solver_row_index<=previous_row))
                throw std::runtime_error(
                    "Early Sc solver identity lost its source ordinal");
            previous_row=actor.solver_row_index;
            seen_row=true;
        }
        const auto responding=[&](BodyId id) {
            return scene.actors_.at(id).motion==Scene::Motion::Dynamic?id:0xffffffffu;
        };
        std::vector<std::uint32_t> candidate_degrees(scene.gpu_dy_early_actor_ids_.size());
        std::size_t joint_row=0u,dynamic_links=0u,non_singletons=joints;
        for(std::size_t i=0u;i<scene.gpu_dy_candidate_edge_count();++i) {
            const auto edge=candidate_edge(scene,i);
            dynamic_links+=responding(edge.node_a)!=0xffffffffu && responding(edge.node_b)!=0xffffffffu;
            const auto id=i<joints?scene.constraint_records_.at(edge.edge_index).edge:edge.edge_index;
            const auto endpoints=scene.island_edges_[id].pair;
            const bool swapped=i<joints && scene.constraint_records_[edge.edge_index].swapped;
            const auto first=swapped?endpoints.b:endpoints.a;
            const auto second=swapped?endpoints.a:endpoints.b;
            if(edge.node_a!=first || edge.node_b!=second)
                throw std::runtime_error("Canonical graph lost stable actor endpoint identity");
            if(i<joints) {
                if(edge.kind!=17u ||
                   (i && scene.gpu_dy_island_joint_edges_[i-1u].edge_index<=edge.edge_index))
                    throw std::runtime_error(
                        "Early device Sc graph lost its typed joint row");
                const auto& joint=scene.constraint_records_[edge.edge_index];
                if(!joint.live || scene.island_edges_[joint.edge].constraint_id!=edge.edge_index)
                    throw std::runtime_error("Canonical joint graph lost constraint identity");
                joint_row+=joint.kind==Scene::JointKind::Distance?1u:
                    joint.kind==Scene::JointKind::Spherical?3u:
                    joint.kind==Scene::JointKind::Fixed?6u:5u;
            } else {
                const auto candidate=i-joints;
                const auto& manager=scene.island_edges_[
                    scene.active_edge_handles_[candidate]];
                const auto reversed=manager.gu_order_reversed;
                const auto pair=scene.previous_pairs_[candidate];
                const auto a=scene.shapes_[pair.a].body;
                const auto b=scene.shapes_[pair.b].body;
                const bool responds=std::min(
                    scene.actors_[a].dynamics.max_contact_impulse,
                    scene.actors_[b].dynamics.max_contact_impulse)!=0.f;
                const auto expected_kind=
                    (reversed?physx_gpu::source_sc_device_island_reverse_contact_bit:0u)|
                    (manager.pcm_manager_route?gpu_dy_candidate_pcm_bit:0u);
                if(retains_pcm_pair(scene,pair)) {
                    if(manager.connected && scene.gpu_dy_source_body_order_ &&
                       scene.gpu_dy_pcm_reservation_count_!=0u) {
                        if(!scene.gpu_dy_reserves_pcm(edge.edge_index))
                            throw std::runtime_error("Retained PCM lost its numerical reservation");
                    }else if(scene.gpu_dy_reserves_pcm(edge.edge_index) ||
                             scene.gpu_dy_contact_prep_slot(candidate)!=0xffffffffu)
                        throw std::runtime_error("Unreserved retained PCM acquired numerical ownership");
                    if(scene.gpu_dy_source_body_order_) {
                        const auto admitted=scene.gpu_broadphase_->gpu_dy_admitted_contact_sources();
                        const auto active=[&](BodyId id) {
                            return std::find(scene.solver_active_ids_.begin(),
                                scene.solver_active_ids_.end(),id)!=scene.solver_active_ids_.end();
                        };
                        const auto source=scene.gpu_dy_pcm_reservation_count_?edge.edge_index:candidate;
                        if(source/32u>=admitted.size() ||
                           ((admitted[source/32u]&(1u<<(source%32u)))!=0u)!=
                               (manager.connected && responds && (active(a) || active(b))))
                            throw std::runtime_error("Retained PCM response differs from island admission");
                    }
                }
                if(edge.edge_index!=scene.active_edge_handles_[candidate] ||
                   (edge.kind&~gpu_dy_island_isolated_contact_bit)!=expected_kind)
                    throw std::runtime_error(
                        "Early device Sc graph lost its contact identity or producer classification");
            }
            for(const auto node:{responding(edge.node_a),responding(edge.node_b)}) {
                if(node==0xffffffffu)continue;
                const auto ordinal=scene.gpu_dy_find_source_body_index(node);
                if(ordinal>=candidate_degrees.size())
                    throw std::runtime_error(
                        "Early device Sc contact references an absent stable actor");
                ++candidate_degrees[ordinal];
            }
        }
        for(std::size_t i=joints;i<scene.gpu_dy_candidate_edge_count();++i) {
            const auto edge=candidate_edge(scene,i);
            constexpr auto invalid=0xffffffffu;
            const auto single=[&](BodyId id) {
                return id==invalid ||
                    candidate_degrees[scene.gpu_dy_source_body_index(id)]==1u;
            };
            const bool isolated=(responding(edge.node_a)!=invalid || responding(edge.node_b)!=invalid) &&
                single(responding(edge.node_a)) && single(responding(edge.node_b));
            if(((edge.kind&gpu_dy_island_isolated_contact_bit)!=0u)!=isolated)
                throw std::runtime_error(
                    "Early Sc capacity classification differs from candidate connectivity");
            non_singletons+=!isolated || ((responding(edge.node_a)==invalid)==(responding(edge.node_b)==invalid));
        }
        if(scene.gpu_dy_early_graph_dynamic_link_count_!=dynamic_links ||
           scene.gpu_dy_early_graph_non_singleton_count_!=non_singletons)
            throw std::runtime_error("Retained Sc graph counts differ from candidate connectivity");
        const auto sources=integration_sources(scene);
        for(std::size_t i=0u;i<scene.gpu_dy_early_actor_ids_.size();++i) {
            const BodyId id=scene.gpu_dy_early_actor_ids_[i];
            const auto it=std::find(
                scene.solver_active_ids_.begin(),
                scene.solver_active_ids_.end(),id);
            const auto expected=it==scene.solver_active_ids_.end()
                ?0xffffffffu:static_cast<std::uint32_t>(
                    scene.actors_[id].solver_row_index);
            if(source_body_order) {
                const auto free=std::find(scene.gpu_dy_free_ids_.begin(),
                    scene.gpu_dy_free_ids_.end(),id);
                const bool published=expected!=0xffffffffu ||
                    free!=scene.gpu_dy_free_ids_.end();
                const bool candidate=scene.gpu_dy_prewitness_solve_ || published;
                if(i>=sources.size() ||
                   ((sources[i].active&1u)!=0u)!=candidate ||
                   (candidate && sources[i].source_actor!=id) ||
                   (free!=scene.gpu_dy_free_ids_.end() &&
                    scene.gpu_dy_free_result_ordinal(free-scene.gpu_dy_free_ids_.begin())!=i))
                    throw std::runtime_error(
                        "Device Sc source ordinal does not own its numerical body");
                // Conditional candidates own a source without necessarily integrating.
                if(candidate && !published &&
                   !(sources[i].active&gpu_dy_conditional_integration))
                    throw std::runtime_error(
                        "Unpublished device candidate lacks conditional integration");
                if((scene.actors_[id].last_ccd_generation==
                       scene.rigid_integration_generation_)!=published ||
                   (candidate && std::count_if(sources.begin(),sources.end(),
                        [id](const auto& input) {
                            return (input.active&1u) && input.source_actor==id;
                        })!=1))
                    throw std::runtime_error(
                        "Device Sc candidate publication differs from its numerical ownership");
            }
        }
        if(source_body_order) {
            if(scene.gpu_dy_body_count_!=scene.gpu_dy_early_actor_ids_.size())
                throw std::runtime_error(
                    "Device numerical storage lost its pre-witness body capacity");
            for(const auto& input:integration_sources(scene))
                if(input.active && scene.actors_.at(input.source_actor).motion!=Scene::Motion::Dynamic)
                    throw std::runtime_error(
                        "Canonical Dy numerical integration contains an immovable actor");
            constexpr auto invalid=std::numeric_limits<std::uint32_t>::max();
            for(std::size_t i=0u;i<scene.gpu_dy_contact_prep_pairs_.size();++i) {
                const auto manager_edge=scene.gpu_dy_contact_prep_pairs_[i].manager_edge;
                const auto pair=scene.island_edges_.at(manager_edge).shapes;
                const auto source=static_cast<std::size_t>(std::lower_bound(
                    scene.previous_pairs_.begin(),scene.previous_pairs_.end(),pair)-
                    scene.previous_pairs_.begin());
                if(source>=scene.previous_pairs_.size() ||
                   joints+source>=scene.gpu_dy_candidate_edge_count())
                    throw std::runtime_error(
                        "Device contact preparation has no source graph edge");
                const auto edge=candidate_edge(scene,joints+source);
                if(edge.edge_index!=manager_edge ||
                   scene.active_edge_handles_[source]!=manager_edge ||
                   scene.previous_pairs_[source]!=pair)
                    throw std::runtime_error(
                        "Device contact preparation lost its Sc EdgeIndex");
                const bool reversed=scene.island_edges_[edge.edge_index].
                    gu_order_reversed;
                const auto& prep=scene.gpu_dy_contact_prep_pairs_[i];
                const auto expected0=reversed?responding(edge.node_b):responding(edge.node_a);
                const auto expected1=reversed?responding(edge.node_a):responding(edge.node_b);
                const auto numerical_source=[invalid](std::uint32_t node) {
                    return node==invalid
                        ?invalid:native::gpu_dy_unresolved_solver_ordinal;
                };
                if(scene.gpu_dy_candidate_sources_.at(edge.edge_index).material.max_contact_impulse==0.f)
                    continue;
                if(prep.solver_ordinal0!=numerical_source(expected0) ||
                   prep.solver_ordinal1!=numerical_source(expected1) ||
                   prep.source_body0!=scene.shapes_[
                       reversed?pair.b:pair.a].body ||
                   prep.source_body1!=scene.shapes_[
                       reversed?pair.a:pair.b].body)
                    throw std::runtime_error(
                        "Device contact prep reconstructed a host solver ordinal");
                for(const auto [actor,id]:{
                    std::pair{expected0,prep.source_body0},
                    std::pair{expected1,prep.source_body1}})
                    if(actor!=invalid && actor!=id)
                        throw std::runtime_error(
                            "Device contact endpoint addresses another actor");
            }
        } else if(joints==0u)
            for(const auto& prep:scene.gpu_dy_contact_prep_pairs_)
                if(prep.solver_ordinal0!=0xffffffffu ||
                   prep.solver_ordinal1!=0xffffffffu)
                    throw std::runtime_error(
                        "Host-scheduled contact retains a device source ordinal");
        if(joints<scene.indexed_joints_.size())
            throw std::runtime_error(
                "Early device Sc joint graph omitted Dy source membership");
        if(source_body_order) {
            if(!scene.gpu_dy_joint_sources_.empty() ||
               joint_row!=scene.live_joint_row_count_ ||
               joint_row!=owner.dy_launch_stats().device_joint_input_rows)
                throw std::runtime_error("Early Dy joint capacity differs from authored rows");
        }
    }
    static void poison_integration_scratch(Scene& scene) {
        const auto& owner=static_cast<const physx_gpu::SourceScOwnedGpuBroadphaseNative&>(
            *scene.gpu_broadphase_);
        const auto prefix=physx_gpu::SourceScDeviceIslandFixture::
            committed_integration_prefix(owner);
        if(prefix>scene.gpu_dy_integration_count())
            throw std::runtime_error("Dy retained prefix exceeds Sc integration identity");
        for(std::size_t i=prefix;i<scene.gpu_dy_integration_count();++i) {
            // Independent membership owns its actor identity even before packing.
            if(scene.gpu_dy_prewitness_solve_ &&
               i>=scene.gpu_dy_integration_sources_.size())
                scene.gpu_dy_independent_sources_[i-scene.gpu_dy_integration_sources_.size()].active=0xffffffffu;
            else scene.gpu_dy_integration_sources_[i]={0xffffffffu,0xffffffffu};
        }
    }
    static void verify_integration_scratch_reused(const Scene& scene) {
        const auto sources=integration_sources(scene);
        for(std::size_t i=0u;i<scene.gpu_dy_free_ids_.size();++i) {
            const auto ordinal=scene.gpu_dy_free_result_ordinal(i);
            if(ordinal>=sources.size() || !(sources[ordinal].active&1u) ||
               sources[ordinal].source_actor!=scene.gpu_dy_free_ids_[i])
                throw std::runtime_error("Sc free-flight result lost its task-owned source");
        }
        for(const auto& input:sources)
            if(!input.active && input.source_actor!=0xffffffffu)
                throw std::runtime_error("Inactive Dy source retained live ownership");
        const auto& owner=static_cast<const physx_gpu::SourceScOwnedGpuBroadphaseNative&>(
            *scene.gpu_broadphase_);
        for(const auto& input:sources) {
            if(!(input.active&1u))continue;
            if(input.source_actor>=scene.actors_.size())
                throw std::runtime_error("Native Dy integration retained stale source identity");
            const auto& actor=scene.actors_[input.source_actor];
            physx_gpu::SourceScDeviceIslandFixture::verify_actor_numerical(
                owner,input,actor.inverse_mass,actor.dynamics.lock_flags,
                actor.first_simulation_shape,actor.simulation_shape_count);
        }
        physx_gpu::SourceScDeviceIslandFixture::verify_motion_readback_released(owner);
    }
    static void verify_motion_reuse(const Scene& scene,BodyId id,
                                    std::uint32_t expected) {
        const auto sources=integration_sources(scene);
        const auto it=std::find_if(sources.begin(),sources.end(),[id](const auto& source) {
                return (source.active&1u) && source.source_actor==id;
            });
        if(it==sources.end() ||
           (it->active&gpu_dy_actor_motion_mask)!=expected)
            throw std::runtime_error("Dy actor motion reuse differs from authored changes");
    }
    static void verify_force_source(const Scene& scene,BodyId id,std::uint32_t mask) {
        const auto sources=integration_sources(scene);
        const auto it=std::find_if(sources.begin(),sources.end(),[id](const auto& source) {
                return (source.active&1u) && source.source_actor==id;
            });
        if(it==sources.end() ||
           !(it->active&gpu_dy_force_mask_present) ||
           ((it->active>>gpu_dy_force_mask_shift)&gpu_dy_force_component_mask)!=mask)
            throw std::runtime_error("Dy force source differs from authored components");
    }
    static void verify_resident_mass_inputs(const Scene& scene) {
        if(!scene.solver_rows_.empty())
            throw std::runtime_error("GPU world motion retained CPU solver rows");
        if(scene.gpu_dy_body_count_!=(scene.gpu_dy_source_body_order_
               ?scene.gpu_dy_early_actor_ids_.size()
               :scene.solver_ordinal_count_))
            throw std::runtime_error(
                "GPU world-motion results lack the admitted body count");
        if(!scene.gpu_dy_tasks_.empty()) {
            const auto ordinals=scene.gpu_dy_host_body_ordinals();
            if(scene.gpu_dy_tasks_.back().body_end!=ordinals.size())
                throw std::runtime_error("Host task ordinals differ from responding bodies");
            for(std::size_t i=0u;i<ordinals.size();++i) {
                const auto ordinal=ordinals[i];
                if(ordinal>=scene.gpu_dy_body_count_ ||
                   scene.gpu_dy_integration_source(ordinal).source_actor!=
                       scene.solver_active_ids_[i])
                    throw std::runtime_error("Host task ordinal lost its actor owner");
            }
        }
        const auto& owner=static_cast<const physx_gpu::SourceScOwnedGpuBroadphaseNative&>(
            *scene.gpu_broadphase_);
        if(owner.dy_launch_stats().device_body_upload_bytes!=0u)
            throw std::runtime_error("GPU world-motion admission uploaded host inverse masses");
        for(const BodyId id:scene.solver_active_ids_) {
            const auto& actor=scene.actors_[id];
            const auto ordinal=scene.gpu_dy_body_index(id);
            if(ordinal>=scene.gpu_dy_integration_sources_.size())
                throw std::runtime_error("GPU resident actor input lost its ordinal");
            const auto input=scene.gpu_dy_integration_source(ordinal);
            physx_gpu::SourceScDeviceIslandFixture::verify_actor_numerical(
                static_cast<const physx_gpu::SourceScOwnedGpuBroadphaseNative&>(
                    *scene.gpu_broadphase_),input,actor.inverse_mass,actor.dynamics.lock_flags,
                actor.first_simulation_shape,actor.simulation_shape_count);
            const bool selected=actor_has_selected_source(scene,id);
            const bool staged=(input.active&gpu_dy_staged_actor_local)!=0u;
            constexpr auto reused=gpu_dy_resident_actor_metadata|gpu_dy_reuse_actor_pose;
            if(input.source_actor!=id || (staged && !selected) ||
               (selected && !staged && (input.active&reused)!=reused))
                throw std::runtime_error(
                    "GPU integration lost its actor-local source ownership");
        }
    }
    static void verify_kinematic_joint_source(const Scene& scene,BodyId id) {
        const auto sources=integration_sources(scene);
        const auto numerical_count=std::count_if(sources.begin(),sources.end(),
            [id](const auto& input) {return input.active && input.source_actor==id;});
        const auto metadata=scene.gpu_broadphase_->gpu_dy_actor_metadata();
        if(!scene.actors_[id].joint_count || !metadata.contains(id) ||
           !(metadata.reusable_motion(id,0u)&gpu_dy_reuse_actor_pose))
            throw std::runtime_error("Joint kinematic lacks resident actor-local ownership");
        if(scene.gpu_dy_source_body_order_) {
            if(numerical_count!=0 || scene.gpu_dy_find_source_body_index(id)!=Scene::invalid_solver_row ||
               scene.actors_[id].last_ccd_generation==scene.rigid_integration_generation_)
                throw std::runtime_error("Canonical joint kinematic acquired numerical ownership");
        }else {
            const auto ordinal=scene.gpu_dy_body_index(id);
            if(!actor_has_selected_source(scene,id) || numerical_count!=1 ||
               ordinal>=scene.gpu_dy_body_count_ ||
               ordinal>=sources.size() || sources[ordinal].active!=(16u|native::gpu_dy_staged_actor_local) ||
               sources[ordinal].source_actor!=id)
                throw std::runtime_error("Host-ordered joint kinematic lost its velocity row");
        }
        if(metadata.reusable_motion(id,0u)&gpu_dy_reuse_actor_velocity)
            throw std::runtime_error("Joint kinematic acquired dynamic velocity ownership");
    }
    static bool uses_canonical_joint_geometry(const Scene& scene) noexcept {
        return scene.gpu_dy_joint_geometry_staged_ &&
            scene.gpu_dy_joint_input_scratch_.empty();
    }
    static std::size_t prepared_joint_admission(const Scene& scene) noexcept {
        return scene.gpu_dy_joint_admission_prepared_count_;
    }
    static std::size_t prepared_joint_geometry(const Scene& scene) noexcept {
        return scene.gpu_dy_joint_prepared_count_;
    }
    static std::size_t joint_geometry_visits(const Scene& scene) noexcept {
        return scene.gpu_dy_joint_geometry_visits_;
    }
    static bool refreshes_pcm_pair(const Scene& scene,Pair pair) {
        return std::any_of(scene.gpu_pcm_pairs_.begin(),scene.gpu_pcm_pairs_.end(),
            [&](const auto& request) {
                return scene.island_edges_[request.edge].shapes==pair;
            });
    }
    static std::span<const GpuDyCandidateContact> candidate_records(const Scene& scene) noexcept {
        return scene.gpu_dy_island_contact_edges_;
    }
    static std::size_t candidate_source_bytes(const Scene& scene) noexcept {
        return scene.active_constraint_handles_.size()*sizeof(GpuDyCandidateEdge)+
            scene.gpu_dy_early_actor_ids_.size()*sizeof(BodyId)+
            (scene.active_edge_handles_.empty()?0u:
                scene.island_edges_.size()*sizeof(GpuDyCandidateContact)+
                scene.active_edge_handles_.size()*sizeof(std::uint32_t));
    }
    static GpuDyCandidateEdge candidate_edge(const Scene& scene,std::size_t source) {
        const auto joints=scene.gpu_dy_island_joint_edges_.size();
        if(source<joints)return scene.gpu_dy_island_joint_edges_[source];
        const auto id=scene.active_edge_handles_.at(source-joints);
        const auto& contact=scene.gpu_dy_island_contact_edges_.at(id);
        return {id,contact.node_a,contact.node_b,contact.kind};
    }
    static bool retains_pcm_pair(const Scene& scene,Pair pair) {
        const auto it=std::lower_bound(scene.previous_pairs_.begin(),
            scene.previous_pairs_.end(),pair);
        if(it==scene.previous_pairs_.end() || !(*it==pair))return false;
        const auto edge=scene.active_edge_handles_[it-scene.previous_pairs_.begin()];
        const auto& cache=scene.island_edges_[edge].pcm_cache;
        const bool plane=scene.shapes_[pair.a].geometry==Scene::Geometry::Plane ||
                         scene.shapes_[pair.b].geometry==Scene::Geometry::Plane;
        return cache.initialized && cache.device_history &&
            (plane?scene.pcm_plane_box_enabled_:scene.pcm_box_box_enabled_) &&
            scene.gpu_pcm_refresh_index(edge)==scene.gpu_pcm_pairs_.size();
    }
    static std::uint64_t contact_epoch(const Scene& scene) noexcept {
        return scene.contact_epoch_;
    }
    static std::size_t pcm_refresh_count(const Scene& scene) noexcept {
        return scene.gpu_pcm_pairs_.size();
    }
    static std::size_t pcm_route_visits(const Scene& scene) noexcept {
        return scene.gpu_dy_pcm_route_visits_;
    }
    static bool pcm_schedule_reusable(const Scene& scene) noexcept {
        return scene.gpu_dy_pcm_schedule_reusable_;
    }
    static void verify_resident_joint_rows(const Scene& scene) {
        const bool canonical=scene.gpu_dy_source_body_order_;
        const auto edge_count=canonical?scene.gpu_dy_early_joint_count_:
            scene.indexed_joints_.size();
        if(canonical && edge_count!=scene.active_constraint_handles_.size())
            throw std::runtime_error("Early numerical admission lost canonical joint order");
        if(!scene.joint_rows_.empty() ||
           (!scene.gpu_dy_joint_geometry_staged_ &&
            scene.gpu_dy_joint_input_scratch_.size()!=edge_count) ||
           scene.gpu_dy_joint_sources_.size()!=(canonical?0u:edge_count))
            throw std::runtime_error(
                "GPU joint preparation retained CPU rows or omitted compact sources");
        std::size_t expected_rows=0u;
        for(std::size_t i=0u;i<edge_count;++i) {
            const auto id=canonical?scene.constraint_records_.at(scene.gpu_dy_island_joint_edges_[i].edge_index).edge:
                scene.indexed_joints_[i];
            const auto& edge=scene.island_edges_[id];
            const auto& joint=scene.constraint_records_[edge.constraint_id];
            const auto count=joint.kind==Scene::JointKind::Distance?1u:
                joint.kind==Scene::JointKind::Spherical?3u:
                joint.kind==Scene::JointKind::Fixed?6u:5u;
            if(canonical) {
                if(!joint.live || scene.gpu_dy_island_joint_edges_[i].edge_index!=edge.constraint_id ||
                   (i && scene.gpu_dy_island_joint_edges_[i-1u].edge_index<=edge.constraint_id))
                    throw std::runtime_error("Canonical graph changed constraint identity");
            }else {
                const auto& source=scene.gpu_dy_joint_sources_[i];
                if(source.row_offset!=expected_rows || (source.row_count&255u)!=count ||
                   source.source_slot!=edge.constraint_id || source.source_generation!=joint.generation)
                    throw std::runtime_error("Host-ordered joint source changed row or constraint identity");
            }
            expected_rows+=count;
        }
        const auto& owner=static_cast<const physx_gpu::SourceScOwnedGpuBroadphaseNative&>(
            *scene.gpu_broadphase_);
        if(owner.dy_launch_stats().device_joint_input_rows!=expected_rows)
            throw std::runtime_error("GPU joint source extent differs from numerical rows");
    }
    static void verify_device_partition_source(const Scene& scene) {
        const auto& edges=scene.gpu_dy_late_island_edges_;
        if(edges.size()!=
               scene.indexed_joints_.size()+scene.indexed_managers_.size() ||
           scene.gpu_dy_island_node_flags_.size()!=scene.solver_ordinal_count_ ||
           !scene.solver_rows_.empty() ||
           !scene.ordered_constraints_.empty())
            throw std::runtime_error(
                "Source Dy partition retained host numerical descriptors");
        for(const BodyId id:scene.solver_active_ids_) {
            const auto index=scene.actors_[id].solver_row_index;
            if(index>=scene.gpu_dy_island_node_flags_.size() ||
               (scene.gpu_dy_island_node_flags_[index]&(1u<<16u))==0u)
                throw std::runtime_error(
                    "Device Sc numerical body lost its responding ordinal");
        }
        const auto responds=[&](BodyId id0,BodyId id1) {
            const auto& a=scene.actors_[id0];
            const auto& b=scene.actors_[id1];
            const bool dynamic_a=a.motion==Scene::Motion::Dynamic;
            const bool dynamic_b=b.motion==Scene::Motion::Dynamic;
            return (dynamic_a || dynamic_b) &&
                (!dynamic_a || !a.sleeping) &&
                (!dynamic_b || !b.sleeping);
        };
        std::size_t ordinal=0u,joint=0u,manager=0u,joint_row=0u;
        std::size_t descriptor=0u;
        for(const auto& task:scene.solver_tasks_) {
            for(;joint<task.joint_end;++joint) {
                const auto id=scene.indexed_joints_[joint];
                const auto& graph=scene.island_edges_[id];
                const auto& source=scene.constraint_records_[graph.constraint_id];
                const auto& entry=edges[ordinal++];
                const std::size_t rows=source.kind==Scene::JointKind::Distance
                    ?1u:source.kind==Scene::JointKind::Spherical
                        ?3u:source.kind==Scene::JointKind::Fixed?6u:5u;
                const bool admitted=responds(graph.pair.a,graph.pair.b);
                if(admitted)++descriptor;
                if(entry.edge_index!=id ||
                   entry.kind!=(admitted?17u:3u) ||
                   (admitted && entry.source_index!=joint))
                    throw std::runtime_error(
                        "Source Dy partition reordered typed joint identities");
                joint_row+=rows;
            }
            for(;manager<task.manager_end;++manager) {
                const auto index=scene.indexed_managers_[manager];
                const auto& m=scene.manifolds_[index];
                const auto& entry=edges[ordinal++];
                const auto& a=scene.actors_[scene.shapes_[m.pair.a].body];
                const auto& b=scene.actors_[scene.shapes_[m.pair.b].body];
                const bool admitted=responds(
                    scene.shapes_[m.pair.a].body,
                    scene.shapes_[m.pair.b].body);
                if(admitted)++descriptor;
                const bool numerical=admitted &&
                    std::min(a.dynamics.max_contact_impulse,
                             b.dynamics.max_contact_impulse)!=0.0f;
                if(entry.edge_index!=m.edge_handle ||
                   entry.source_index!=m.candidate_ordinal ||
                   entry.kind!=(numerical?0u:2u))
                    throw std::runtime_error(
                        "Source Dy partition changed contact response ownership");
            }
            if(descriptor!=task.constraint_end)
                throw std::runtime_error(
                    "Device Sc source identity order differs from Dy task order");
        }
        const auto& owner=static_cast<const physx_gpu::SourceScOwnedGpuBroadphaseNative&>(
            *scene.gpu_broadphase_);
        if(ordinal!=edges.size() ||
           joint_row!=owner.dy_launch_stats().device_joint_input_rows)
            throw std::runtime_error(
                "Device Sc numerical source table has unconsumed records");
        if(!edges.empty())verify_device_admitted_contact_sources(scene);
    }
    static std::string describe_dy_force_ownership(const Scene& scene) {
        std::string result=" forces=";
        for(const auto force:scene.normal_impulse_writeback_)
            result+=" "+std::to_string(force);
        for(const auto& m:scene.manifolds_) {
            result+=" [edge="+std::to_string(m.edge_handle)+
                " gu="+std::to_string(m.contact_offset)+
                " dy="+std::to_string(m.solver_offset)+
                " count="+std::to_string(m.count)+
                " candidate="+std::to_string(m.candidate_ordinal)+
                " pcm="+std::to_string(m.pcm_result_index)+"]";
        }
        return result;
    }
    static void verify_device_admitted_contact_sources(const Scene& scene) {
        const auto admitted=
            scene.gpu_broadphase_->gpu_dy_admitted_contact_sources();
        if(!scene.gpu_broadphase_->gpu_dy_admitted_response_tokens().empty())
            throw std::runtime_error(
                "Production Sc downloaded redundant response tokens");
        const bool stable=scene.gpu_dy_early_islands_ && scene.gpu_dy_pcm_reservation_count_!=0u;
        if(stable?admitted.size()<(scene.island_edges_.size()+31u)/32u:
                  admitted.size()!=(scene.previous_pairs_.size()+31u)/32u)
            throw std::runtime_error("Resident Sc contact mask does not cover source managers");
        std::size_t selected=0u;
        for(const auto& manager:scene.manifolds_) {
            const auto candidate=manager.candidate_ordinal;
            if(candidate>=scene.previous_pairs_.size() ||
               candidate>=scene.active_edge_handles_.size() ||
               scene.active_edge_handles_[candidate]!=manager.edge_handle ||
               !(scene.previous_pairs_[candidate]==manager.pair))
                throw std::runtime_error(
                    "Resident contact manager lost its Sc candidate source");
            const auto source=stable?manager.edge_handle:candidate;
            const bool expected=(admitted[source/32u]&(1u<<(source%32u)))!=0u;
            selected+=expected;
            if(!expected) {
                if(manager.contact_offset>scene.normal_impulse_writeback_.size() ||
                   manager.count>scene.normal_impulse_writeback_.size()-manager.contact_offset)
                    throw std::runtime_error("Excluded manager lost its Gu result window");
                for(std::size_t i=0u;i<manager.count;++i)
                    if(scene.normal_impulse_writeback_[manager.contact_offset+i]!=0.0)
                        throw std::runtime_error("Unadmitted manager published a normal impulse");
            }
        }
        std::size_t admitted_count=0u;
        for(const auto bits:admitted)admitted_count+=std::popcount(bits);
        if(selected!=admitted_count)
            throw std::runtime_error("Device admission omitted a physical manager");
        if(scene.gpu_dy_prewitness_solve_) {
            std::size_t patches=0u;
            for(const auto index:scene.indexed_managers_) {
                const auto& manager=scene.manifolds_[index];
                const auto source=stable?manager.edge_handle:manager.candidate_ordinal;
                const bool responds=(admitted[source/32u]&(1u<<(source%32u)))!=0u;
                if((manager.friction_patch_count!=0u)!=responds ||
                   manager.friction_patch_offset!=patches)
                    throw std::runtime_error("Sc public patch order differs from device response admission");
                patches+=manager.friction_patch_count;
            }
            if(patches!=scene.friction_patches_.size() ||
               patches!=scene.solved_friction_patches().size())
                throw std::runtime_error("Sc public patch extent differs from device response admission");
        }
    }
    static void verify_active_reverse_indices(const Scene& scene) {
        const auto verify=[](const auto& graph) {
            for(std::size_t i=0;i<graph.active_nodes.size();++i)
                if(graph.active_node_index[graph.active_nodes[i]]!=i)
                    throw std::runtime_error("Source active island reverse index lost node order");
            for(std::size_t id=0;id<graph.active_node_index.size();++id) {
                const auto index=graph.active_node_index[id];
                if(index!=Scene::invalid_instance &&
                   (index>=graph.active_nodes.size() ||
                    graph.active_nodes[index]!=id))
                    throw std::runtime_error("Source active island reverse index retained an inactive node");
            }
        };
        verify(scene.speculative_islands_);
        verify(scene.accurate_islands_);
    }
    static std::uint32_t contact_manager_edge(const Scene& scene,Pair shapes) {
        return scene.contact_edge_index(shapes);
    }
    static bool source_bp_empty(const Scene& scene) {
        return scene.sap_pairs_.active_pairs.empty();
    }
    static void release_pcm_point_scratch(Scene& scene) {
        std::vector<ContactPoint>{}.swap(scene.next_contact_points_);
    }
    static void verify_pcm_contact_arena(const Scene& scene) {
        const auto* base=scene.contact_points_.data();
        std::size_t next=0u;
        for(const auto& manager:scene.manifolds_) {
            if(!manager.count || manager.contact_offset!=next ||
               next>scene.contact_points_.size() ||
               manager.count>scene.contact_points_.size()-next ||
               manager.points.size()!=manager.count ||
               manager.points.data()!=base+next)
                throw std::runtime_error(
                    "Sc published noncontiguous Gu and PCM contact ranges");
            const auto edge=manager.edge_handle;
            if(edge>=scene.manifold_by_edge_.size() ||
               scene.manifold_by_edge_[edge].generation!=scene.manifold_lookup_generation_ ||
               scene.manifold_by_edge_[edge].index!=
                   static_cast<std::size_t>(&manager-scene.manifolds_.data()))
                throw std::runtime_error("Sc PCM point window lost its manager lookup");
            next+=manager.count;
        }
        if(next!=scene.contact_points_.size())
            throw std::runtime_error(
                "Sc retained speculative GPU PCM point reservations");
    }
    static std::size_t expected_pcm_friction_rows(
            const Scene& scene,std::size_t pcm) {
        const auto& request=scene.gpu_pcm_pairs_.at(pcm);
        const auto& source=scene.gpu_dy_candidate_sources_.at(request.edge);
        if(source.material.disable_friction)return 0u;
        return request.candidate_capacity==1u &&
            source.material.disable_strong_friction?2u:4u;
    }
    static void verify_pre_witness_pcm_capacity(const Scene& scene,
                                                std::size_t expected_contacts) {
        std::size_t expected_friction=0u,expected_normal=0u;
        for(std::size_t i=0u;i<scene.gpu_pcm_pairs_.size();++i) {
            const auto& request=scene.gpu_pcm_pairs_[i];
            const auto& material=scene.gpu_dy_candidate_sources_.at(request.edge).material;
            const auto& seed=scene.gpu_dy_pcm_patch_seeds_.at(request.edge);
            const auto patch_count=numerical_manager_patch_count(scene,candidate_rank(scene,request.edge));
            if(material.max_contact_impulse==0.f) {
                if(seed.counts!=0u || patch_count!=0u)
                    throw std::runtime_error("Zero-response PCM acquired numerical rows");
                continue;
            }
            const auto capacity=request.candidate_capacity==1u?1u:4u;
            if(!scene.gpu_dy_reserves_pcm(request.edge) || patch_count!=1u ||
               scene.gpu_dy_contact_prep_edge_slot(request.edge)!=0xffffffffu ||
               (seed.counts&255u)!=capacity ||
               seed.source().row_offset!=0u ||
               ((seed.flags&0x80000000u)==0u?0u:
                (seed.flags&gpu_dy_pcm_single_anchor)!=0u?2u:4u)!=
                    expected_pcm_friction_rows(scene,i))
                throw std::runtime_error("PCM seed changed its extent or acquired a host address");
            expected_normal+=capacity;
            expected_friction+=expected_pcm_friction_rows(scene,i);
        }
        if(expected_normal!=scene.gpu_dy_prewitness_contact_rows_)
            throw std::runtime_error("PCM manager seeds do not cover the normal source rows");
        if(!scene.gpu_dy_source_body_order_ ||
           scene.gpu_dy_prewitness_contact_rows_!=expected_contacts ||
           scene.gpu_dy_prewitness_friction_rows_!=expected_friction ||
           scene.prepared_contact_rows_!=expected_contacts ||
           scene.prepared_friction_rows_!=expected_friction)
            throw std::runtime_error(
                "Early PCM numerical windows differ from source capacity: normal="+
                std::to_string(scene.gpu_dy_prewitness_contact_rows_)+"/"+
                std::to_string(scene.prepared_contact_rows_)+" expected="+
                std::to_string(expected_contacts)+" friction="+
                std::to_string(scene.gpu_dy_prewitness_friction_rows_)+"/"+
                std::to_string(scene.prepared_friction_rows_)+" expected="+
                std::to_string(expected_friction));
        if(scene.gpu_dy_contact_preps_compacted_ ||
           !scene.gpu_dy_contact_prep_pairs_.empty() ||
           !scene.gpu_dy_contact_prep_indices_.empty())
            throw std::runtime_error("Pure PCM acquired compact numerical storage");
        for(const auto& request:scene.gpu_pcm_pairs_)
            if(!scene.gpu_dy_reserves_pcm(request.edge) ||
               scene.gpu_dy_contact_prep_edge_slot(request.edge)!=0xffffffffu)
                throw std::runtime_error("PCM response lost its edge owner");
        std::size_t published=0u;
        for(const auto index:scene.indexed_managers_) {
            const auto& m=scene.manifolds_[index];
            if(!m.friction_patch_count)continue;
            if(m.pcm_result_index==0xffffffffu || m.solver_offset!=0u)
                throw std::runtime_error("Resident PCM publication retained a host normal address");
            if(published>expected_contacts || m.count>expected_contacts-published)
                throw std::runtime_error("PCM result extent exceeds aggregate capacity");
            published+=m.count;
        }
        const auto admitted=scene.gpu_broadphase_->gpu_dy_admitted_contact_sources();
        for(const auto& m:scene.manifolds_) {
            const auto candidate=scene.gpu_dy_early_islands_ && scene.gpu_dy_pcm_reservation_count_?
                m.edge_handle:m.candidate_ordinal;
            if(!admitted.empty() && candidate/32u>=admitted.size())
                throw std::runtime_error("PCM candidate exceeds device admission");
            const bool responds=admitted.empty() ||
                (admitted[candidate/32u]&(1u<<(candidate%32u)))!=0u;
            if(responds && m.friction_patch_count)continue;
            if(m.contact_offset>scene.normal_impulse_writeback_.size() ||
               m.count>scene.normal_impulse_writeback_.size()-m.contact_offset)
                throw std::runtime_error("Excluded manager lost its Gu result window");
            for(std::size_t i=0u;i<m.count;++i)
                if(scene.normal_impulse_writeback_[m.contact_offset+i]!=0.0)
                    throw std::runtime_error("Unadmitted PCM source published a normal force");
        }
    }
    static void verify_device_contact_order(const Scene& scene,
                                            bool require_pcm,
                                            bool require_cpu) {
        std::size_t pcm_count=0u,cpu_count=0u;
        std::size_t numerical_end=scene.gpu_dy_source_body_order_
            ?scene.gpu_dy_prewitness_contact_rows_:0u;
        auto numerical_managers=scene.indexed_managers_;
        if(scene.gpu_dy_prewitness_solve_)
            std::sort(numerical_managers.begin(),numerical_managers.end(),
                [&](auto a,auto b) {
                    return scene.manifolds_[a].candidate_ordinal<
                           scene.manifolds_[b].candidate_ordinal;
                });
        for(const auto index:numerical_managers) {
            const auto& manager=scene.manifolds_[index];
            if(!manager.friction_patch_count)continue;
            if((!scene.gpu_dy_source_body_order_ ||
                manager.pcm_result_index==0xffffffffu) &&
               manager.solver_offset!=numerical_end)
                throw std::runtime_error(
                    "GPU Dy source numerical row reservation lost manager order");
            if(manager.pcm_result_index==
               std::numeric_limits<std::uint32_t>::max()) {
                cpu_count+=manager.count;
                numerical_end+=manager.count;
            }else {
                if(manager.pcm_result_index>=scene.gpu_pcm_pairs_.size())
                    throw std::runtime_error(
                        "GPU Dy reserved rows for an unknown PCM source");
                const auto& request=scene.gpu_pcm_pairs_[
                    manager.pcm_result_index];
                const auto capacity=request.candidate_capacity==1u?1u:4u;
                if(manager.count>capacity ||
                   manager.friction_patch_count!=1u)
                    throw std::runtime_error(
                        "GPU Dy PCM capacity disagrees with published Gu contacts");
                pcm_count+=manager.count;
                if(scene.gpu_dy_source_body_order_) {
                    const auto edge=manager.edge_handle;
                    if(scene.gpu_dy_pcm_preps_.at(edge).pcm_edge()!=edge ||
                       manager.solver_offset!=0u ||
                       capacity>scene.gpu_dy_prewitness_contact_rows_)
                        throw std::runtime_error(
                            "PCM manager acquired a host normal reservation");
                    const auto& patch=scene.friction_patches_[
                        manager.friction_patch_offset];
                    if(patch.row_offset!=0u ||
                       expected_pcm_friction_rows(scene,manager.pcm_result_index)>
                           scene.gpu_dy_prewitness_friction_rows_)
                        throw std::runtime_error(
                            "PCM friction acquired a host address or exceeded capacity");
                }else numerical_end+=manager.count;
                const auto edge=manager.edge_handle;
                const auto patch=scene.gpu_dy_source_body_order_
                    ?scene.gpu_dy_pcm_patch_seeds_.at(edge).published(
                        scene.gpu_dy_candidate_sources_.at(edge).pcm_report)
                    :scene.gpu_dy_patches_.at(scene.gpu_dy_manifolds_.at(
                        manager.candidate_ordinal).patch_offset);
                const auto& published=scene.friction_patches_.at(manager.friction_patch_offset);
                const auto extent=patch.reserved;
                if(published.contact_count!=patch.contact_count ||
                   published.anchor_count!=patch.anchor_count ||
                   published.broken!=(patch.broken!=0u) ||
                   patch.contact_count!=manager.count ||
                   (extent&physx_gpu::source_dy_pcm_extent_valid_bit)==0u ||
                   ((extent>>physx_gpu::source_dy_pcm_extent_shift)&
                      physx_gpu::source_dy_pcm_extent_count_mask)!=manager.count)
                    throw std::runtime_error(
                        "Dy used host contact counts instead of resident PCM extents");
            }
        }
        if(numerical_end!=scene.prepared_contact_rows_)
            throw std::runtime_error(
                "GPU Dy numerical layout differs from its admitted source windows");
        if((require_pcm && !pcm_count) ||
           (require_cpu && !cpu_count) ||
           scene.gpu_dy_contact_order_.size()!=cpu_count ||
           scene.gpu_dy_gu_inputs_.size()!=cpu_count ||
           scene.gpu_dy_contact_force_count_!=scene.prepared_contact_rows_ ||
           scene.gpu_dy_anchor_count()*2u!=
               scene.prepared_friction_rows_ ||
           !scene.solver_contact_points_.empty() ||
           !scene.solver_friction_rows_.empty())
            throw std::runtime_error(
                "GPU Dy duplicated CPU numerical contact rows or lost Gu order");
        for(std::size_t i=0u;i<scene.gpu_dy_contact_prep_pairs_.size();++i) {
            const auto& prep=scene.gpu_dy_contact_prep_pairs_[i];
            const auto pair=scene.island_edges_.at(prep.manager_edge).shapes;
            if(scene.contact_edge_index(pair)!=prep.manager_edge ||
               scene.gpu_dy_contact_prep_edge_slot(prep.manager_edge)!=i)
                throw std::runtime_error(
                    "Compact GPU contact preparation lost its persistent manager");
            const auto verify=[&](BodyId id,float inverse_mass,
                                  std::uint32_t ordinal) {
                if(id>=scene.actors_.size())
                    throw std::runtime_error(
                        "Compact GPU contact preparation has no actor owner");
                const auto& actor=scene.actors_[id];
                if(actor.motion!=Scene::Motion::Dynamic ||
                   actor.sleeping)return;
                const auto expected=scene.gpu_dy_source_body_order_
                    ?native::gpu_dy_unresolved_solver_ordinal
                    :static_cast<std::uint32_t>(scene.gpu_dy_body_index(id));
                if(inverse_mass!=actor.inverse_mass ||
                   ordinal!=expected ||
                   (!scene.gpu_dy_source_body_order_ &&
                    ordinal>=scene.gpu_dy_body_count_))
                    throw std::runtime_error(
                        "Compact GPU contact source lost its numerical body ownership");
            };
            verify(prep.source_body0,prep.inverse_mass0,prep.solver_ordinal0);
            verify(prep.source_body1,prep.inverse_mass1,prep.solver_ordinal1);
        }
    }
    static std::size_t candidate_rank(const Scene& scene,std::uint32_t edge) {
        const auto pair=scene.island_edges_.at(edge).shapes;
        const auto source=static_cast<std::size_t>(std::lower_bound(
            scene.previous_pairs_.begin(),scene.previous_pairs_.end(),pair)-
            scene.previous_pairs_.begin());
        if(source>=scene.previous_pairs_.size() ||
           scene.previous_pairs_[source]!=pair ||
           source>=scene.active_edge_handles_.size() ||
           scene.active_edge_handles_[source]!=edge)
            throw std::runtime_error("PCM refresh has no live Sc candidate");
        return source;
    }
    static void verify_pcm_candidate_ownership(const Scene& scene) {
        if(scene.gpu_dy_active() && !scene.gpu_dy_contact_prep_pairs_.empty() &&
           scene.gpu_dy_contact_prep_indices_.size()!=
               scene.island_edges_.size())
            throw std::runtime_error(
                "Dy contact preparation does not index persistent Sc edges");
        std::size_t last=0u;
        bool first=true;
        for(const auto& request:scene.gpu_pcm_pairs_) {
            const auto source=candidate_rank(scene,request.edge);
            if(!first && source<=last)
                throw std::runtime_error(
                    "PCM refreshes lost Sc candidate order");
            first=false;
            last=source;
        }
        if(scene.gpu_dy_active()) {
            for(std::size_t source=0u;source<scene.previous_pairs_.size();
                ++source) {
                const auto index=scene.gpu_dy_contact_prep_slot(source);
                const auto edge=scene.active_edge_handles_[source];
                const bool reserved=scene.gpu_dy_reserves_pcm(edge);
                const bool prepared=reserved || index!=0xffffffffu;
                bool responding=false;
                for(const auto& manager:scene.manifolds_)
                    if(manager.candidate_ordinal==source &&
                       manager.friction_patch_count!=0u) {
                        responding=true;
                        break;
                    }
                if((responding && !prepared) ||
                   (!scene.gpu_dy_source_body_order_ && prepared!=responding) ||
                   (index!=0xffffffffu && index>=scene.gpu_dy_contact_prep_pairs_.size()) ||
                   (reserved && index!=0xffffffffu))
                    throw std::runtime_error(
                        "Dy candidate preparation lost its source membership");
                const bool pcm=std::any_of(scene.gpu_pcm_pairs_.begin(),
                    scene.gpu_pcm_pairs_.end(),[edge](const auto& request) {
                        return request.edge==edge;
                    });
                const bool touching=std::any_of(scene.manifolds_.begin(),
                    scene.manifolds_.end(),[source](const auto& manager) {
                        return manager.candidate_ordinal==source;
                    });
                if(!pcm && !touching && prepared)
                    throw std::runtime_error(
                        "CPU Gu allocated material for a non-touching candidate");
                if(scene.gpu_dy_source_body_order_ && pcm && !reserved)
                    throw std::runtime_error(
                        "Early PCM lost its edge reservation after witness publication");
            }
        }
    }
    static bool had_early_friction_history(const Scene& scene) {
        return std::any_of(scene.gpu_pcm_pairs_.begin(),
            scene.gpu_pcm_pairs_.end(),[&](const auto& request) {
                return scene.gpu_dy_candidate_sources_.at(request.edge).friction_history_mask!=0u;
            });
    }
    static bool had_compatible_friction_history(const Scene& scene) {
        return std::any_of(scene.gpu_pcm_pairs_.begin(),
            scene.gpu_pcm_pairs_.end(),[&](const auto& request) {
                const auto& source=scene.gpu_dy_candidate_sources_.at(request.edge);
                if((source.friction_eligible_mask&
                    ~source.friction_history_mask)!=0u)
                    throw std::runtime_error(
                        "Sc admitted a friction patch with invalid history");
                return source.friction_eligible_mask!=0u;
            });
    }
    static bool single_eligible_history_on_device(const Scene& scene,
                                                  std::uint32_t eligible_bit=1u) {
        return std::any_of(scene.gpu_pcm_pairs_.begin(),
            scene.gpu_pcm_pairs_.end(),[&](const auto& request) {
                const auto& selected=scene.gpu_dy_candidate_sources_.at(request.edge);
                if(selected.friction_history_mask!=3u ||
                   selected.friction_eligible_mask!=eligible_bit ||
                   request.early_host_normal ||
                   !std::has_single_bit(eligible_bit) ||
                   request.edge>=scene.next_friction_by_edge_.size())
                    return false;
                const auto slot=scene.gpu_dy_contact_prep_edge_slot(request.edge);
                if(!scene.gpu_dy_reserves_pcm(request.edge) &&
                   slot>=scene.gpu_dy_contact_prep_pairs_.size())
                    return false;
                return selected.retained_count==1u &&
                       !selected.resident_history &&
                       selected.retained_first<scene.gpu_dy_history_candidates_.size() &&
                       scene.gpu_dy_history_candidates_[selected.retained_first].source_ordinal==
                           std::countr_zero(eligible_bit);
            });
    }
    static std::string friction_history_state(const Scene& scene) {
        std::string state="requests="+
            std::to_string(scene.gpu_pcm_pairs_.size());
        for(const auto& request:scene.gpu_pcm_pairs_) {
            const auto& source=scene.gpu_dy_candidate_sources_.at(request.edge);
            state+=" [valid="+std::to_string(source.friction_history_mask)+
                " eligible="+std::to_string(source.friction_eligible_mask)+
                " normal="+std::to_string(request.early_host_normal)+
                " source="+std::to_string(candidate_rank(scene,request.edge))+"]";
        }
        return state;
    }
    static void move_with_local_friction_invalidation(
        Scene& scene,BodyId body,Vec3 position,Pair edited,Pair retained) {
        const auto edited_edge=scene.contact_edge_index(edited);
        const auto retained_edge=scene.contact_edge_index(retained);
        const auto before=scene.friction_by_edge_.at(edited_edge);
        const auto survivor=scene.friction_by_edge_.at(retained_edge);
        const auto count=scene.friction_patches_.size();
        if(before.epoch!=scene.friction_cache_epoch_ || !before.count ||
           survivor.epoch!=scene.friction_cache_epoch_ || !survivor.count)
            throw std::runtime_error("Local friction edit fixture lacks committed history");
        scene.set_position(body,position);
        const auto& invalidated=scene.friction_by_edge_[edited_edge];
        const auto& remaining=scene.friction_by_edge_[retained_edge];
        if(invalidated.epoch==scene.friction_cache_epoch_ ||
           remaining.epoch!=survivor.epoch || remaining.pair!=survivor.pair ||
           remaining.offset!=survivor.offset || remaining.count!=survivor.count ||
           remaining.resident_history!=survivor.resident_history ||
           scene.friction_patches_.size()!=count)
            throw std::runtime_error("Authored pose relocated unrelated friction history");
    }
    static void reverse_first_retained_normal(Scene& scene,Pair shapes) {
        const auto edge=scene.contact_edge_index(shapes);
        if(edge==Scene::invalid_edge ||
           edge>=scene.friction_by_edge_.size() ||
           edge>=scene.manifold_by_edge_.size())
            throw std::runtime_error(
                "PCM normal validation fixture lacks an active manager");
        const auto span=scene.friction_by_edge_[edge];
        const auto lookup=scene.manifold_by_edge_[edge];
        if(span.epoch!=scene.friction_cache_epoch_ ||
           span.count!=2u ||
           span.offset>scene.friction_patches_.size() ||
           span.count>scene.friction_patches_.size()-span.offset ||
           lookup.generation!=scene.manifold_lookup_generation_ ||
           lookup.index>=scene.manifolds_.size())
            throw std::runtime_error(
                "PCM normal validation fixture lacks retained patches");
        const auto& manager=scene.manifolds_[lookup.index];
        if(manager.points.empty())
            throw std::runtime_error(
                "PCM normal validation fixture lacks contact witnesses");
        const bool swapped=scene.island_edges_[edge].gu_order_reversed;
        const auto& first=scene.shapes_[swapped?shapes.b:shapes.a];
        const auto& second=scene.shapes_[swapped?shapes.a:shapes.b];
        const auto& actor0=scene.actors_[first.body];
        const auto& actor1=scene.actors_[second.body];
        const auto cross=[](Vec3 a,Vec3 b) {
            return Vec3{a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,
                        a.x*b.y-a.y*b.x};
        };
        const auto inverse_rotate=[&](Quat q,Vec3 v) {
            const Vec3 u{-q.x,-q.y,-q.z};
            const auto c=cross(u,v);
            const Vec3 t{2.f*c.x,2.f*c.y,2.f*c.z};
            const auto d=cross(u,t);
            return Vec3{v.x+q.w*t.x+d.x,
                        v.y+q.w*t.y+d.y,v.z+q.w*t.z+d.z};
        };
        const auto local=[&](const auto& actor,Vec3 world) {
            const Vec3 origin=scene.mass_position(actor);
            return inverse_rotate(scene.mass_orientation(actor),
                {world.x-origin.x,world.y-origin.y,world.z-origin.z});
        };
        // Current witnesses define valid retained anchors and normals
        // before the device rejects the deliberately inverted history.
        const auto current=manager.points.front().normal;
        for(std::size_t i=0u;i<span.count;++i) {
            auto& patch=scene.friction_patches_[span.offset+i];
            patch.normal=current;
            patch.body0_normal=inverse_rotate(
                scene.mass_orientation(actor0),current);
            patch.body1_normal=inverse_rotate(
                scene.mass_orientation(actor1),current);
            for(std::size_t k=0u;k<patch.anchor_count;++k) {
                const auto& point=manager.points[
                    std::min(k,manager.points.size()-1u)].position;
                patch.body0_anchors[k]=local(actor0,point);
                patch.body1_anchors[k]=local(actor1,point);
            }
        }
        auto& patch=scene.friction_patches_[span.offset];
        const auto reverse=[](Vec3 n) {
            return Vec3{-n.x,-n.y,-n.z};
        };
        patch.normal=reverse(patch.normal);
        patch.body0_normal=reverse(patch.body0_normal);
        patch.body1_normal=reverse(patch.body1_normal);
        Scene::FrictionCorrelationFrame frame;
        for(std::size_t i=0u;i<span.count;++i)
            if(!scene.cached_friction_patch_valid(
                    scene.friction_patches_[span.offset+i],actor0,actor1,frame))
                throw std::runtime_error(
                    "PCM normal validation fixture has invalid retained anchors");
    }
    static bool device_rejected_retained_normal(const Scene& scene) {
        for(const auto& manager:scene.manifolds_) {
            if(manager.pcm_result_index==0xffffffffu || !manager.friction_patch_count)continue;
            const auto report=scene.gpu_dy_reserves_pcm(manager.edge_handle)
                ?scene.gpu_dy_candidate_sources_.at(manager.edge_handle).pcm_report
                :scene.gpu_dy_patches_.at(scene.gpu_dy_manifolds_.at(
                    manager.candidate_ordinal).patch_offset).reserved;
            if((report&0x200u)!=0u)return true;
        }
        return false;
    }
    static bool selected_second_retained_patch(const Scene& scene) {
        for(const auto& manager:scene.manifolds_) {
            if(manager.pcm_result_index==0xffffffffu || manager.friction_patch_count!=1u)continue;
            const auto report=scene.gpu_dy_reserves_pcm(manager.edge_handle)
                ?scene.gpu_dy_candidate_sources_.at(manager.edge_handle).pcm_report
                :scene.gpu_dy_patches_.at(scene.gpu_dy_manifolds_.at(
                    manager.candidate_ordinal).patch_offset).reserved;
            if(((report>>19u)&63u)==2u)return true;
        }
        return false;
    }
    static void seed_multiple_friction_patches(Scene& scene,Pair shapes,
                                               bool broken=false) {
        const auto edge=scene.contact_edge_index(shapes);
        if(edge==Scene::invalid_edge ||
           edge>=scene.friction_by_edge_.size())
            throw std::runtime_error(
                "Multi-patch PCM fixture has no contact manager");
        const auto span=scene.friction_by_edge_[edge];
        if(span.epoch!=scene.friction_cache_epoch_ ||
           span.count!=1u ||
           span.offset+span.count!=scene.friction_patches_.size())
            throw std::runtime_error(
                "Multi-patch PCM fixture lacks one current friction patch");
        if(span.resident_history)scene.acquire_gpu_friction_history(std::span(&edge,1u));
        auto patch=scene.friction_patches_[span.offset];
        if(patch.contact_count==0u || patch.anchor_count==0u ||
           patch.disable_friction || patch.disable_strong_friction)
            throw std::runtime_error(
                "Multi-patch PCM fixture has no reusable friction state");
        patch.broken=broken;
        scene.friction_patches_[span.offset].broken=broken;
        scene.friction_patches_.push_back(patch);
        scene.friction_by_edge_[edge].count=2u;
        scene.friction_by_edge_[edge].resident_history=false;
    }
    static void invalidate_first_friction_material(Scene& scene,Pair shapes) {
        const auto edge=scene.contact_edge_index(shapes);
        if(edge==Scene::invalid_edge ||
           edge>=scene.friction_by_edge_.size())
            throw std::runtime_error(
                "Single-compatible PCM fixture lost its contact manager");
        const auto span=scene.friction_by_edge_[edge];
        if(span.epoch!=scene.friction_cache_epoch_ || span.count!=2u ||
           span.offset>scene.friction_patches_.size() ||
           span.count>scene.friction_patches_.size()-span.offset)
            throw std::runtime_error(
                "Single-compatible PCM fixture needs two retained patches");
        auto& patch=scene.friction_patches_[span.offset];
        patch.broken=false;
        patch.static_friction+=10.f;
    }
    static void invalidate_multiple_friction_normals(Scene& scene,Pair shapes) {
        const auto edge=scene.contact_edge_index(shapes);
        if(edge==Scene::invalid_edge ||
           edge>=scene.friction_by_edge_.size())
            throw std::runtime_error(
                "Invalid-normal PCM fixture lost its contact manager");
        const auto span=scene.friction_by_edge_[edge];
        if(span.epoch!=scene.friction_cache_epoch_ || span.count!=2u)
            throw std::runtime_error(
                "Invalid-normal PCM fixture needs two retained patches");
        for(std::size_t j=0u;j<span.count;++j) {
            auto& patch=scene.friction_patches_[span.offset+j];
            patch.broken=false;
            patch.body1_normal={
                -patch.body1_normal.x,
                -patch.body1_normal.y,
                -patch.body1_normal.z};
        }
    }
    static void invalidate_multiple_friction_materials(
            Scene& scene,Pair shapes,bool only_last=false) {
        const auto edge=scene.contact_edge_index(shapes);
        if(edge==Scene::invalid_edge ||
           edge>=scene.friction_by_edge_.size())
            throw std::runtime_error(
                "Material-mismatch PCM fixture lost its contact manager");
        const auto span=scene.friction_by_edge_[edge];
        if(span.epoch!=scene.friction_cache_epoch_ || span.count!=2u)
            throw std::runtime_error(
                "Material-mismatch PCM fixture needs two retained patches");
        for(std::size_t j=only_last?1u:0u;j<span.count;++j) {
            auto& patch=scene.friction_patches_[span.offset+j];
            patch.broken=false;
            patch.static_friction+=10.f;
        }
    }
    static void verify_compact_gpu_contact_admission(const Scene& scene) {
        std::size_t manager_begin=0u,joint_begin=0u;
        std::size_t body_begin=0u,descriptor_begin=0u,contact_count=0u;
        for(const auto& task:scene.solver_tasks_) {
            const auto potential=task.joint_end-joint_begin+
                task.manager_end-manager_begin;
            const bool compact=
                potential<gpu_dy_wide_task_threshold ||
                task.solver_body_end-body_begin<gpu_dy_wide_task_threshold;
            for(std::size_t i=descriptor_begin;i<task.constraint_end;++i) {
                const auto& descriptor=scene.ordered_constraints_[i];
                if((descriptor.row_count&255u)!=0u)continue;
                ++contact_count;
                const bool has_endpoints=
                    descriptor.row0!=Scene::invalid_solver_row ||
                    descriptor.row1!=Scene::invalid_solver_row;
                if(compact==has_endpoints)
                    throw std::runtime_error(compact
                        ? "Compact GPU contact retained host solver endpoints"
                        : "Wide GPU contact lost its scheduling endpoints");
            }
            manager_begin=task.manager_end;
            joint_begin=task.joint_end;
            body_begin=task.solver_body_end;
            descriptor_begin=task.constraint_end;
        }
        if(descriptor_begin!=scene.ordered_constraints_.size() ||
           !contact_count)
            throw std::runtime_error(
                "GPU task admission failed to cover source contact descriptors");
    }
    static std::size_t cpu_gu_anchor_bytes(const Scene& scene) {
        std::size_t count=0u;
        for(const auto index:scene.indexed_managers_) {
            const auto& manager=scene.manifolds_[index];
            if(manager.pcm_result_index!=
               std::numeric_limits<std::uint32_t>::max())continue;
            for(std::size_t i=manager.friction_patch_offset;
                i<manager.friction_patch_offset+
                  manager.friction_patch_count;++i)
                count+=scene.friction_patches_[i].anchor_count;
        }
        return count*sizeof(GpuDyFrictionAnchorInput);
    }
    static void verify(const Scene& cpu,const Scene& gpu) {
        const auto& reference=cpu.friction_patches_;
        const auto& actual=gpu.friction_patches_;
        if(reference.size()!=actual.size())
            throw std::runtime_error("GPU PCM friction changed Sc source patch count");
        const auto near=[](Vec3 a,Vec3 b) {
            return std::fabs(a.x-b.x)<0.005f &&
                   std::fabs(a.y-b.y)<0.005f &&
                   std::fabs(a.z-b.z)<0.005f;
        };
        const auto aligned=[](Vec3 a,Vec3 b) {
            return a.x*b.x+a.y*b.y+a.z*b.z>0.999f;
        };
        constexpr auto absent=std::numeric_limits<std::size_t>::max();
        std::vector<std::size_t> record_by_patch(actual.size(),absent);
        std::vector<std::uint32_t> edges;
        for(std::size_t edge=0u;edge<gpu.friction_by_edge_.size();++edge) {
            const auto& owner=gpu.friction_by_edge_[edge];
            if(owner.epoch!=gpu.friction_cache_epoch_ || !owner.resident_history)continue;
            if(owner.count!=1u || owner.offset>=actual.size())
                throw std::runtime_error("Device friction owner lost its patch metadata");
            const auto& patch=actual[owner.offset];
            if(!near(patch.body0_normal,{}) || !near(patch.body1_normal,{}) ||
               !near(patch.body0_anchors[0],{}) || !near(patch.body1_anchors[0],{}) ||
               !near(patch.body0_anchors[1],{}) || !near(patch.body1_anchors[1],{}))
                throw std::runtime_error("Device friction history retained a host numerical mirror");
            if(!patch.anchor_count)continue;
            record_by_patch[owner.offset]=edges.size();
            edges.push_back(static_cast<std::uint32_t>(edge));
        }
        std::vector<GpuDyFrictionHistoryRecord> records(edges.size());
        if(!edges.empty())gpu.gpu_broadphase_->read_gpu_dy_friction_history(edges,records);
        for(std::size_t i=0u;i<reference.size();++i) {
            const auto& a=reference[i];
            const auto& b=actual[i];
            const auto manager=std::lower_bound(
                gpu.manifolds_.begin(),gpu.manifolds_.end(),b.pair,
                [](const auto& m,Pair pair) {return m.pair<pair;});
            const bool resident_bounds=
                gpu.gpu_dy_pose_ready_ &&
                manager!=gpu.manifolds_.end() && manager->pair==b.pair &&
                manager->pcm_result_index!=std::numeric_limits<std::uint32_t>::max();
            if(a.pair!=b.pair || a.contact_count!=b.contact_count ||
               a.anchor_count!=b.anchor_count ||
               (!resident_bounds && !near(a.normal,b.normal)) ||
               (resident_bounds
                  ?(!near(b.bounds_min,{}) || !near(b.bounds_max,{}))
                  :(!near(a.bounds_min,b.bounds_min) || !near(a.bounds_max,b.bounds_max))))
                throw std::runtime_error("GPU PCM changed source correlated friction topology");
            if(resident_bounds && b.anchor_count) {
                if(record_by_patch[i]==absent)
                    throw std::runtime_error("GPU PCM anchor has no committed device record");
                const auto& record=records[record_by_patch[i]];
                if(record.count()!=b.anchor_count || record.broken()!=b.broken ||
                   !aligned(a.body0_normal,record.normal_a) ||
                   !aligned(a.body1_normal,record.normal_b))
                    throw std::runtime_error("Device friction record differs from source correlation");
                for(std::size_t k=0u;k<a.anchor_count;++k) {
                    const auto& anchor=record.anchors[k];
                    if(!near(a.body0_anchors[k],{anchor.local_a[0],anchor.local_a[1],anchor.local_a[2]}) ||
                       !near(a.body1_anchors[k],{anchor.local_b[0],anchor.local_b[1],anchor.local_b[2]}))
                        throw std::runtime_error("GPU PCM friction anchor differs from source local witness");
                }
            }else {
                for(std::size_t k=0u;k<a.anchor_count;++k)
                    if(!near(a.body0_anchors[k],b.body0_anchors[k]) ||
                       !near(a.body1_anchors[k],b.body1_anchors[k]))
                        throw std::runtime_error("Host friction anchor differs from source local witness");
            }
        }
    }
};
} // namespace fyzz::native

namespace {
void require(bool good,const char* message) {
    if(!good)throw std::runtime_error(message);
}
void report_pcm_friction_progress(const char* stage,std::size_t frame) {
    std::cerr << "PCM friction stage=" << stage
              << " frame=" << frame << '\n' << std::flush;
}
// Inspect compiled requirements: software adapters can execute FP64 and
// would otherwise conceal an accidental increase of the hardware floor.
void verify_rigid_shader_binary(
    fyzz::compute::Backend backend,const fyzz::compute::ShaderBinary& shader) {
    const auto& bytes=shader.bytes;
    const auto word=[&](std::size_t offset) {
        require(offset<=bytes.size() && bytes.size()-offset>=4u,
                "Truncated rigid shader metadata");
        std::uint32_t value;
        std::memcpy(&value,bytes.data()+offset,sizeof(value));
        return value;
    };
    if(backend==fyzz::compute::Backend::Vulkan) {
        require(bytes.size()>=20u && bytes.size()%4u==0u &&
                word(0u)==0x07230203u,"Invalid rigid SPIR-V module");
        for(std::size_t offset=20u;offset<bytes.size();) {
            const auto instruction=word(offset);
            const auto count=instruction>>16u,opcode=instruction&0xffffu;
            require(count>0u && count<=(bytes.size()-offset)/4u,
                    "Invalid rigid SPIR-V instruction");
            // OpCapability Float64 and OpTypeFloat with a 64-bit width.
            require(!(opcode==17u && word(offset+4u)==10u) &&
                    !(opcode==22u && word(offset+8u)==64u),
                    "Rigid solver shader requires FP64 arithmetic");
            offset+=std::size_t(count)*4u;
        }
    }else {
        require(bytes.size()>=32u && word(0u)==0x43425844u,
                "Invalid rigid DXIL container");
        const auto count=word(28u);
        require(count<=(bytes.size()-32u)/4u,
                "Invalid rigid DXIL part table");
        bool feature_info=false;
        for(std::size_t i=0u;i<count;++i) {
            const std::size_t offset=word(32u+i*4u);
            if(word(offset)!=0x30494653u)continue; // SFI0.
            require(word(offset+4u)>=8u,"Invalid DXIL feature metadata");
            // D3D shader requirements: doubles and extended double ops.
            require((word(offset+8u)&0x21u)==0u,
                    "Rigid solver shader requires FP64 arithmetic");
            feature_info=true;
        }
        require(feature_info,"Rigid DXIL shader has no feature metadata");
    }
}
void verify_rigid_shader_requirements(
    fyzz::compute::Backend backend,const char* path) {
    for(const auto& shader:fyzz::load_native_gpu_dy_shaders(backend,path))
        verify_rigid_shader_binary(backend,shader);
}
// Independent GPU broadphase volumes share one Sc rigid actor identity.
// Same-actor shape overlap is filtered; each cross-actor shape pair is kept.
void verify_sap_overlap_rejection_rebuild(
    fyzz::compute::Backend backend,const char* sap) {
    using namespace fyzz;
    using Motion=native::GpuBroadphaseBox::Motion;
    physx_gpu::SourceScOwnedGpuBroadphaseNative gpu(
        backend,load_native_gpu_sap_shaders(backend,sap),128u,128u);
    gpu.admit_shape_element(0u,0u,Motion::Dynamic,0.02f);
    gpu.admit_shape_element(1u,1u,Motion::Static,0.02f);
    std::array<native::GpuBroadphaseBox,2> shapes{};
    for(std::uint32_t i=0u;i<shapes.size();++i) {
        shapes[i].id=i;
        shapes[i].half_extents={0.5f,0.5f,0.5f};
        shapes[i].contact_offset=0.02f;
        shapes[i].motion=i?Motion::Static:Motion::Dynamic;
    }
    shapes[1].position={0.5f,0.f,0.f};
    struct Reject {};
    bool rejected=false;
    const auto before=gpu.stream_submission_stats();
    try {
        gpu.advance_overlapping(shapes,false,true,[&] {
            const auto& current=gpu.stream_submission_stats();
            require(current.fused_readbacks==before.fused_readbacks+1u &&
                    current.fetch_batches==before.fetch_batches,
                "Sc preflight did not run before SAP GPU result publication");
            throw Reject{};
        });
    }catch(const Reject&) { rejected=true; }
    require(rejected && gpu.source_sap_fetch_count()==0u,
        "Rejected Sc preparation consumed a source SAP frame");
    const auto recovered=gpu.advance(shapes,false,true);
    require(recovered.full_rebuild && !recovered.overflow &&
            recovered.found.size()==1u &&
            recovered.found[0]==native::Pair{0u,1u} &&
            recovered.lost.empty() &&
            gpu.source_sap_fetch_count()==1u,
        "Source SAP failed to reconstruct original report identities after a rejected CPU overlap");
    gpu.post_reports_cleanup();
}

void verify_sc_only_dirty_sap_skip(
    fyzz::compute::Backend backend,const char* sap) {
    using namespace fyzz;
    native::Scene scene;
    auto owner=std::make_unique<physx_gpu::SourceScOwnedGpuBroadphaseNative>(
        backend,load_native_gpu_sap_shaders(backend,sap),128u,128u);
    auto* producer=owner.get();
    scene.set_gpu_broadphase(std::move(owner));
    const auto a=scene.add_dynamic_box(
        {0.5f,0.5f,0.5f},{0.f,0.f,0.f},1.f);
    const auto b=scene.add_dynamic_box(
        {0.5f,0.5f,0.5f},{4.f,0.f,0.f},1.f);
    scene.advance_collision();
    scene.advance_collision();
    const auto before=producer->source_sap_fetch_count();
    scene.create_center_distance_constraint(a,b,4.f);
    scene.advance_collision();
    require(producer->source_sap_fetch_count()==before &&
            scene.largest_accurate_island_size()>=2u,
        "Sc joint topology unnecessarily advanced unchanged GPU SAP bounds");
    scene.set_position(b,{0.7f,0.f,0.f});
    scene.advance_collision();
    require(producer->source_sap_fetch_count()==before+1u &&
            !scene.pairs().empty(),
        "Real Sc geometry edit failed to resume source GPU SAP");
}

void verify_compound_shape_gpu_pairs(
    fyzz::compute::Backend backend,const char* sap) {
    using namespace fyzz;
    using Motion=native::GpuBroadphaseBox::Motion;
    physx_gpu::SourceScOwnedGpuBroadphaseNative gpu(
        backend,load_native_gpu_sap_shaders(backend,sap),128u,128u);
    gpu.admit_shape_element(0u,0u,Motion::Dynamic,0.02f);
    gpu.admit_shape_element(1u,0u,Motion::Dynamic,0.02f);
    gpu.admit_shape_element(2u,1u,Motion::Static,0.02f);
    std::array<native::GpuBroadphaseBox,3> shapes{};
    for(std::uint32_t i=0u;i<shapes.size();++i) {
        shapes[i].id=i;
        shapes[i].half_extents={0.5f,0.5f,0.5f};
        shapes[i].contact_offset=0.02f;
        shapes[i].motion=i==2u?Motion::Static:Motion::Dynamic;
    }
    shapes[0].position={0.f,0.f,0.f};
    shapes[1].position={0.1f,0.f,0.f};
    shapes[2].position={0.5f,0.f,0.f};
    const auto contains=[](std::span<const native::Pair> pairs,
                           native::Pair expected) {
        return std::find(pairs.begin(),pairs.end(),expected)!=pairs.end();
    };
    const auto before_fused=gpu.stream_submission_stats();
    bool overlapped=false;
    const auto created=gpu.advance_overlapping(shapes,false,true,[&] {
        const auto now=gpu.stream_submission_stats();
        overlapped=now.fused_readbacks==before_fused.fused_readbacks+1u &&
                   now.fetch_batches==before_fused.fetch_batches;
    });
    require(overlapped,
        "Source Sc CPU preparation did not overlap in-flight SAP readback");
    require(!created.overflow && created.found.size()==2u &&
            contains(created.found,{0u,2u}) &&
            contains(created.found,{1u,2u}) &&
            !contains(created.found,{0u,1u}),
        "Source GPU broadphase did not preserve compound shape pairs");
    const auto initial_fetches=gpu.source_sap_fetch_count();
    const auto converged=gpu.advance(shapes,false,false);
    require(converged.found.empty() && converged.lost.empty() &&
            gpu.source_sap_fetch_count()==initial_fetches+1u,
        "Source SAP skipped its required final history-convergence pass");
    const auto quiet=gpu.advance(shapes,false,false);
    require(quiet.found.empty() && quiet.lost.empty() &&
            gpu.source_sap_fetch_count()==initial_fetches+1u &&
            !gpu.last_frame().update.execute_gpu_stages,
        "Unchanged source AABB submitted or fetched another SAP frame");
    // Source geometry is unchanged even when Sc has unrelated work.
    const auto contact_only=gpu.advance(shapes,false,true);
    require(contact_only.found.empty() && contact_only.lost.empty() &&
            gpu.source_sap_fetch_count()==initial_fetches+1u,
        "Sc-only dirty state submitted a redundant source GPU SAP frame");
    // ScBodySim changes one rigid actor's motion and refilters every attached
    // ElementSim, even when the shapes overlap each other.
    gpu.set_actor_motion(0u,Motion::Kinematic);
    shapes[0].motion=Motion::Kinematic;
    shapes[1].motion=Motion::Kinematic;
    const auto kinematic=gpu.advance_overlapping(shapes,false,true,{},true);
    require(kinematic.device_finite_membership &&
            kinematic.finite_membership.size()==2u &&
            contains(kinematic.finite_membership,{0u,2u}) &&
            contains(kinematic.finite_membership,{1u,2u}),
        "Device finite membership lost non-dynamic compound overlaps");
    require(gpu.source_sap_fetch_count()==initial_fetches+2u,
        "Motion-class refilter did not advance source GPU SAP");
    require(kinematic.found.empty() && kinematic.lost.empty(),
        "Compound actor kinematic transition changed stable GPU shape pairs");
    gpu.set_actor_motion(0u,Motion::Dynamic);
    shapes[0].motion=Motion::Dynamic;
    shapes[1].motion=Motion::Dynamic;
    const auto restored=gpu.advance(shapes,false,true);
    require(restored.lost.empty() && restored.found.empty(),
        "Compound actor dynamic transition changed stable GPU shape pairs");
    // Sc edits this shape, not its parent rigid actor or sibling shape.
    shapes[0].position={4.f,0.f,0.f};
    gpu.mark_shape_bounds_changed(0u,0.02f);
    const auto changed=gpu.advance(shapes,false,true);
    require(gpu.source_sap_fetch_count()==initial_fetches+4u,
        "Shape-bound update failed to resume source GPU SAP");
    require(changed.found.empty() && changed.lost.size()==1u &&
            contains(changed.lost,{0u,2u}),
        "Edited Sc shape retired the wrong GPU contact candidate");
    gpu.retire_shape(0u);
    const std::array<native::GpuBroadphaseBox,2> survivors{{
        shapes[1],shapes[2]}};
    const auto retired=gpu.advance_overlapping(survivors,false,true,{},true);
    require(retired.found.empty() && retired.lost.empty() &&
            retired.finite_membership.size()==1u &&
            contains(retired.finite_membership,{1u,2u}),
        "Retiring one shape disturbed surviving source GPU pair history");
    gpu.post_reports_cleanup();
    gpu.invalidate_after_rollback();
    const auto rebuilt=gpu.advance(survivors,false,true);
    require(rebuilt.full_rebuild && rebuilt.found.size()==1u &&
            contains(rebuilt.found,{1u,2u}),
        "Finite device membership did not rebuild from source geometry");
    const auto rebuilt_membership=gpu.advance_overlapping(survivors,false,true,{},true);
    require(rebuilt_membership.finite_membership.size()==1u &&
            contains(rebuilt_membership.finite_membership,{1u,2u}),
        "Rebuilt device membership retained rejected history");
    gpu.retire_shape(1u);
    const std::array<native::GpuBroadphaseBox,1> remaining{{shapes[2]}};
    const auto removed=gpu.advance_overlapping(remaining,false,true,{},true);
    require(removed.lost.empty() && removed.finite_membership.empty(),
        "Explicit volume retirement retained a finite device pair");
    gpu.post_reports_cleanup();
}

void verify(fyzz::compute::Backend backend,const char* sap,
            const char* pcm) {
    using namespace fyzz;
    native::Scene cpu;
    native::Scene gpu;
    auto owner=std::make_unique<
        physx_gpu::SourceScOwnedGpuBroadphaseNative>(
            backend,load_native_gpu_sap_shaders(backend,sap),
            128u,128u,std::nullopt,
            load_native_gpu_pcm_shaders(backend,pcm));
    auto* producer=owner.get();
    require(producer->has_gpu_pcm_box(),
            "GPU scene has no installed native Gu PCM producer");
    gpu.set_gpu_broadphase(std::move(owner));
    // Authored joints need no contact-history allocation. Contact
    // managers, including CPU Gu, instead require resident EdgeIndex
    // physical-touch publication before device task admission.
    constexpr std::uint32_t invalid_edge=0xffffffffu;
    const std::array<physx_gpu::SourceScDeviceIslandEdge,1> joint_edge{{
        {0u,0u,invalid_edge,0u,
         physx_gpu::source_sc_device_island_joint_bit}
    }};
    const std::array<std::uint32_t,1> joint_flags{{
        4u|(1u<<8u)|physx_gpu::source_sc_device_island_active_bit
    }};
    require(producer->device_pcm_touch_capacity()==0u,
        "Fresh source scene unexpectedly owns contact history");
    producer->enqueue_gpu_dy_island_admission(joint_edge,joint_flags,
        physx_gpu::SourceScDeviceIslandSources{0u,0u,1u});
    bool rejected_unsubmitted_island=false;
    try {
        producer->commit_gpu_step();
    }catch(const std::logic_error&) {
        rejected_unsubmitted_island=true;
    }
    require(rejected_unsubmitted_island,
        "Unsubmitted device Sc island work committed without a Dy consumer");
    const auto joint_task=physx_gpu::SourceScDeviceIslandFixture::read(*producer);
    require(joint_task.errors==0u &&
            joint_task.runnable_components==1u &&
            joint_task.responding_nodes==1u &&
            joint_task.admitted_edges==1u,
        "Joint-only Sc task admission required contact witnesses");
    producer->commit_gpu_step();
    require(producer->device_island_work_address()==0u,
        "Committed joint-only task survived its source epoch");
    producer->enqueue_gpu_dy_island_admission(joint_edge,joint_flags,
        physx_gpu::SourceScDeviceIslandSources{0u,0u,1u},true);
    producer->discard_gpu_dy_island_admission();
    require(physx_gpu::SourceScDeviceIslandFixture::source_submissions(*producer)>0u,
        "Discarded early admission did not exercise a submitted source batch");
    producer->commit_gpu_step();
    require(physx_gpu::SourceScDeviceIslandFixture::source_submissions(*producer)==0u,
        "Committed frame retained a discarded early admission submission");
    const auto cpu_a=cpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{0.0f,1.0f,0.0f},1.0f);
    const auto cpu_b=cpu.add_static_box(
        {0.5f,0.5f,0.5f},{0.8f,1.0f,0.0f});
    const auto gpu_a=gpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{0.0f,1.0f,0.0f},1.0f);
    const auto gpu_b=gpu.add_static_box(
        {0.5f,0.5f,0.5f},{0.8f,1.0f,0.0f});
    const auto check=[&](bool contact,bool force=false) {
        cpu.advance_collision(force);
        gpu.advance_collision(force);
        require(cpu.pairs().size()==gpu.pairs().size() &&
                cpu.contacts().size()==gpu.contacts().size(),
                "Sc GPU PCM pair or contact manager publication differs");
        native::GpuPcmFrictionAnchorFixture::verify_pcm_contact_arena(gpu);
        require((gpu.contacts().size()==1u)==contact,
                "Source GPU PCM scene has unexpected contact manager count");
        if(!contact)return;
        const auto& c=cpu.contacts().front();
        const auto& g=gpu.contacts().front();
        require(c.count==g.count && c.count>0u &&
                c.edge_handle==g.edge_handle,
                "Source GPU PCM did not preserve Sc manager identity/count");
        for(std::uint8_t i=0;i<c.count;++i) {
            const auto& x=c.points[i];
            const auto& y=g.points[i];
            require(std::fabs(x.separation-y.separation)<0.002f &&
                    std::fabs(x.position.x-y.position.x)<0.002f &&
                    std::fabs(x.position.y-y.position.y)<0.002f &&
                    std::fabs(x.position.z-y.position.z)<0.002f &&
                    std::fabs(x.normal.x-y.normal.x)<0.002f &&
                    std::fabs(x.normal.y-y.normal.y)<0.002f &&
                    std::fabs(x.normal.z-y.normal.z)<0.002f,
                    "Source GPU Sc contact witness differs from CPU Gu PCM");
        }
    };
    check(true);
    native::GpuPcmFrictionAnchorFixture::verify_early_speculative_admission(
        cpu,gpu);
    const auto edge=gpu.contact_edge_index({gpu_a,gpu_b});
    // CPU Sc and GPU Dy consume the same 84-byte source record.
    // No expanded per-manager host staging record is needed.
    const std::array<native::GpuPcmBoxPair,1> request{{
        {gpu_a,gpu_b,edge,false}
    }};
    std::array<native::GpuPcmBoxResult,1> direct{};
    producer->enqueue_gpu_pcm_box_contacts(request,direct);
    require(direct[0].packed_counts==0u &&
            producer->device_pcm_contact_count()==1u &&
            producer->device_pcm_contact_stream()!=0u &&
            producer->device_pcm_touch_history()!=0u &&
            producer->device_pcm_touch_capacity()>edge,
        "GPU PCM enqueue did not expose resident Gu before the host join");
    bool rejected_early_commit=false;
    try {
        producer->commit_gpu_step();
    } catch(const std::logic_error&) {
        rejected_early_commit=true;
    }
    require(rejected_early_commit,
        "GPU PCM accepted a frame before Sc joined its numerical witnesses");
    // Use actual device PCM touch, not a fixture-initialized contact
    // history. Execute accurate connectivity before host Gu publication.
    constexpr std::uint32_t no_node=0xffffffffu;
    const std::array<physx_gpu::SourceScDeviceIslandEdge,1> source_edges{{
        {edge,0u,no_node,0u,0u}
    }};
    const std::array<std::uint32_t,1> source_nodes{{
        4u|(4u<<8u)|physx_gpu::source_sc_device_island_active_bit
    }};
    producer->enqueue_gpu_dy_island_admission(source_edges,source_nodes,
        physx_gpu::SourceScDeviceIslandSources{1u,0u,0u});
    const auto graph=physx_gpu::SourceScDeviceIslandFixture::read(*producer);
    const auto direct_extent=
        physx_gpu::SourceScDeviceIslandFixture::extent(*producer,0u);
    require(graph.errors==0u &&
            (direct_extent&0x80000000u)!=0u &&
            (direct_extent&7u)>0u && (direct_extent&7u)<=4u &&
            graph.runnable_components==1u &&
            graph.responding_nodes==1u &&
            graph.admitted_edges==1u &&
            graph.dispatch_x==1u &&
            direct[0].packed_counts==0u,
        "Device Sc task admission waited for host PCM witness publication");
    producer->finish_gpu_pcm_box_contacts();
    producer->commit_gpu_step();
    require(producer->pcm_contact_readback_bytes()==
                sizeof(physx_gpu::SourcePcmGpuContactStreamNative),
            "Direct GPU PCM readback did not use the compact device stream");
    require(direct[0].edge==edge && direct[0].status()==0u &&
            direct[0].cached_count()<=4u &&
            direct[0].count()<=direct[0].cached_count() &&
            (direct[0].selected_and_regenerated()&0x7fffffffu)<=4u &&
            direct[0].count()>0u &&
            direct[0].touch_transition()==native::GpuPcmTouchTransition::Persists &&
            std::isfinite(direct[0].normal.x) &&
            std::isfinite(direct[0].points[0].separation),
            "Direct Sc GPU PCM readback disagrees with the shader record");
    physx_gpu::SourcePcmGpuContactStreamNative raw{};
    std::memcpy(&raw,&direct[0],sizeof(raw));
    const auto header=physx_gpu::unpack_source_pcm_gpu_header_native(raw);
    require(header.edge_handle==direct[0].edge &&
            header.cached_count==direct[0].cached_count() &&
            header.emitted_count==direct[0].count() &&
            (direct_extent&7u)==direct[0].count() &&
            header.touch_transition==
                static_cast<std::uint32_t>(direct[0].touch_transition()),
        "Source Sc result does not share the 84-byte GPU contact ABI");
    // A quiet refresh must reuse Sc's original device pair descriptor:
    // the GPU still runs PCM, but no pair-list HtoD submission is needed.
    std::array<native::GpuPcmBoxResult,1> repeated{};
    producer->enqueue_gpu_pcm_box_contacts(request,repeated);
    producer->enqueue_gpu_dy_island_admission(source_edges,source_nodes,
        physx_gpu::SourceScDeviceIslandSources{1u,0u,0u});
    const auto reused_graph=physx_gpu::SourceScDeviceIslandFixture::read(*producer);
    require(producer->sc_island_source_retained_bytes()==sizeof(source_edges) &&
            producer->sc_island_source_direct_bytes()+
                producer->sc_island_source_upload_bytes()==sizeof(source_nodes),
        "Stable island refreshed its immutable candidate edges");
    require(reused_graph.errors==0u && reused_graph.connectivity_reused==1u &&
            reused_graph.ordering_reused() && reused_graph.task_ranges_reused() &&
            reused_graph.runnable_components==graph.runnable_components &&
            reused_graph.responding_nodes==graph.responding_nodes &&
            reused_graph.admitted_edges==graph.admitted_edges &&
            reused_graph.dispatch_x==graph.dispatch_x,
        "Stable compact island did not retain committed numerical ranges");
    producer->finish_gpu_pcm_box_contacts();
    producer->commit_gpu_step();
    require(producer->pcm_pair_upload_bytes()==0u &&
            repeated[0].status()==0u && repeated[0].edge==edge &&
            repeated[0].count()>0u &&
            repeated[0].touch_transition()==native::GpuPcmTouchTransition::Persists,
            "Stable Sc PCM manager unexpectedly re-uploaded source pair input");
    // A same-sized edge edit changes response admission independently of touch.
    const auto join_admission=[&](std::uint32_t expected) {
        const auto before=producer->stream_submission_stats();
        producer->finish_gpu_pcm_box_contacts();
        const auto after=producer->stream_submission_stats();
        const auto words=physx_gpu::SourceScDeviceIslandFixture::joined_admissions(*producer);
        require(words.size()==3u && words[0]==expected &&
                words[2]==(expected?repeated[0].count():0u) &&
                after.fetch_batches==before.fetch_batches+1u &&
                after.fetch_spans==before.fetch_spans+2u &&
                after.fetch_bytes==before.fetch_bytes+5u*sizeof(std::uint32_t),
            "PCM headers and Sc admission did not share one publication");
        producer->finish_deferred_gpu_pcm_points();
    };
    auto capped_edges=source_edges;
    capped_edges[0].kind|=physx_gpu::source_sc_device_island_no_response_bit;
    producer->enqueue_gpu_pcm_box_contacts(request,repeated,0u,true,false,true);
    producer->enqueue_gpu_dy_island_admission(capped_edges,source_nodes,
        physx_gpu::SourceScDeviceIslandSources{1u,0u,0u},true);
    const auto capped_graph=physx_gpu::SourceScDeviceIslandFixture::read(*producer);
    require(capped_graph.errors==0u &&
            capped_graph.admitted_edges==0u &&
            producer->sc_island_source_retained_bytes()==0u &&
            producer->sc_island_source_direct_bytes()+
                producer->sc_island_source_upload_bytes()==
                    sizeof(source_edges)+sizeof(source_nodes),
        "Same-sized candidate edit retained stale island response");
    join_admission(0u);
    producer->commit_gpu_step();
    producer->enqueue_gpu_pcm_box_contacts(request,repeated,0u,true,false,true);
    producer->enqueue_gpu_dy_island_admission(source_edges,source_nodes,
        physx_gpu::SourceScDeviceIslandSources{1u,0u,0u},true);
    const auto restored_graph=physx_gpu::SourceScDeviceIslandFixture::read(*producer);
    require(restored_graph.errors==0u &&
            restored_graph.admitted_edges==graph.admitted_edges &&
            producer->sc_island_source_retained_bytes()==0u,
        "Restored candidate did not republish island response");
    join_admission(1u);
    producer->commit_gpu_step();
    const auto scratch_capacity=physx_gpu::SourceScDeviceIslandFixture::
        pcm_scratch_capacity(*producer);
    require(scratch_capacity>0u,"GPU PCM did not allocate working storage");
    const auto transaction_capacity=physx_gpu::SourceScDeviceIslandFixture::
        pcm_transaction_storage_capacity(*producer);
    require(transaction_capacity>0u,"GPU PCM did not allocate transaction storage");
    const auto route_capacity=physx_gpu::SourceScDeviceIslandFixture::
        pcm_route_storage_capacity(*producer);
    require(route_capacity>0u,"GPU PCM did not allocate resident routing");
    const auto island_capacity=physx_gpu::SourceScDeviceIslandFixture::
        island_storage_capacity(*producer);
    require(island_capacity>0u,"Device island did not allocate working storage");
    const auto history_address=producer->device_pcm_touch_history();
    const auto history_capacity=producer->device_pcm_touch_capacity();
    const auto witness_address=producer->device_pcm_contact_stream();
    const auto witness_before=physx_gpu::SourceScDeviceIslandFixture::witness(*producer,edge);
    require(witness_before.edge==edge && witness_before.count()>0u,
        "PCM contact did not occupy its persistent world witness slot");
    const auto touch_before=physx_gpu::SourceScDeviceIslandFixture::
        touch(*producer,edge);
    for(unsigned frame=0u;frame<physx_gpu::FrameWorkingSet::contraction_frames;
        ++frame) {
        producer->enqueue_gpu_pcm_box_contacts(
            std::span<const native::GpuPcmBoxPair>{},
            std::span<native::GpuPcmBoxResult>{});
        producer->commit_gpu_step();
        require(physx_gpu::SourceScDeviceIslandFixture::
                    pcm_scratch_capacity(*producer)==
                (frame+1u==physx_gpu::FrameWorkingSet::contraction_frames
                    ?0u:scratch_capacity),
            "Idle PCM scratch did not follow sustained-demand retirement");
        require(physx_gpu::SourceScDeviceIslandFixture::
                    pcm_transaction_storage_capacity(*producer)==
                (frame+1u==physx_gpu::FrameWorkingSet::contraction_frames
                    ?0u:transaction_capacity),
            "Idle PCM transaction storage did not retire");
        require(physx_gpu::SourceScDeviceIslandFixture::
                    pcm_route_storage_capacity(*producer)==route_capacity,
            "Idle PCM refresh retired stable EdgeIndex routing");
        require(physx_gpu::SourceScDeviceIslandFixture::
                    island_storage_capacity(*producer)==
                (frame+1u==physx_gpu::FrameWorkingSet::contraction_frames
                    ?0u:island_capacity),
            "Idle device island storage did not follow sustained-demand retirement");
    }
    const auto witness_after=physx_gpu::SourceScDeviceIslandFixture::witness(*producer,edge);
    require(producer->device_pcm_contact_stream()==witness_address &&
            std::memcmp(&witness_before,&witness_after,sizeof(witness_before))==0 &&
            producer->device_pcm_touch_history()==history_address &&
            producer->device_pcm_touch_capacity()==history_capacity &&
            physx_gpu::SourceScDeviceIslandFixture::touch(*producer,edge)==
                touch_before,
        "PCM scratch retirement changed persistent EdgeIndex history");
    producer->enqueue_gpu_pcm_box_contacts(request,repeated);
    producer->enqueue_gpu_dy_island_admission(source_edges,source_nodes,
        physx_gpu::SourceScDeviceIslandSources{1u,0u,0u});
    const auto rebuilt_graph=physx_gpu::SourceScDeviceIslandFixture::read(*producer);
    require(producer->sc_island_source_retained_bytes()==0u &&
            producer->sc_island_source_direct_bytes()+
                producer->sc_island_source_upload_bytes()==
                    sizeof(source_edges)+sizeof(source_nodes),
        "Retired island input did not republish its complete source");
    require(rebuilt_graph.errors==0u && rebuilt_graph.connectivity_reused==0u &&
            !rebuilt_graph.ordering_reused() && !rebuilt_graph.task_ranges_reused() &&
            rebuilt_graph.runnable_components==1u &&
            rebuilt_graph.responding_nodes==1u && rebuilt_graph.admitted_edges==1u,
        "Retired device island storage failed to rebuild source topology");
    producer->finish_gpu_pcm_box_contacts();
    producer->commit_gpu_step();
    require(physx_gpu::SourceScDeviceIslandFixture::
                pcm_scratch_capacity(*producer)>0u &&
            physx_gpu::SourceScDeviceIslandFixture::
                pcm_transaction_storage_capacity(*producer)>0u &&
            producer->pcm_pair_upload_bytes()==0u &&
            physx_gpu::SourceScDeviceIslandFixture::
                pcm_route_storage_capacity(*producer)==route_capacity &&
            repeated[0].edge==edge && repeated[0].count()>0u &&
            repeated[0].touch_transition()==native::GpuPcmTouchTransition::Persists,
        "PCM scratch retirement lost the resident contact on reuse");

    // A committed PCM edge can supply a response without a Gu refresh,
    // including when its producer stamp must be cleared before rollover.
    const auto prior_epoch_touch=physx_gpu::SourceScDeviceIslandFixture::touch(*producer,edge);
    require(prior_epoch_touch[1]==
                physx_gpu::SourceScDeviceIslandFixture::producer_stamp(*producer,1u),
        "GPU PCM did not publish its producer epoch");
    physx_gpu::SourceScDeviceIslandFixture::force_producer_epoch_rollover(*producer);
    auto retained_edges=source_edges;
    retained_edges[0].kind|=physx_gpu::source_sc_device_island_retained_contact_bit;
    producer->enqueue_gpu_pcm_box_contacts({}, {},history_capacity);
    producer->enqueue_gpu_dy_island_admission(retained_edges,source_nodes,
        physx_gpu::SourceScDeviceIslandSources{1u,0u,0u});
    const auto retained_graph=physx_gpu::SourceScDeviceIslandFixture::read(*producer);
    require(retained_graph.errors==0u &&
            retained_graph.admitted_edges==1u &&
            (physx_gpu::SourceScDeviceIslandFixture::extent(*producer,0u)&0x80000007u)==
                (0x80000000u|repeated[0].count()) &&
            producer->device_pcm_contact_count()==0u &&
            producer->pcm_pair_upload_bytes()==0u &&
            producer->pcm_contact_readback_bytes()==0u,
        "Retained PCM admission required a new Gu witness");
    producer->commit_gpu_step();
    require(physx_gpu::SourceScDeviceIslandFixture::touch(*producer,edge)==
                std::array<std::uint32_t,2>{prior_epoch_touch[0],prior_epoch_touch[1]&1u} &&
            physx_gpu::SourceScDeviceIslandFixture::producer_stamp(*producer,0u)==2u,
        "Producer epoch rollover changed committed physical touch");

    // A corrupted resident transform must invalidate the actual GPU PCM
    // producer, even if the pair's cached contact would otherwise vanish.
    const float original_x=physx_gpu::SourceScDeviceIslandFixture::
        resident_position_x(*producer,gpu_b);
    require(std::isfinite(original_x),
        "Source PCM fixture has no finite resident box transform");
    physx_gpu::SourceScDeviceIslandFixture::write_resident_position_x(
        *producer,gpu_b,std::numeric_limits<float>::quiet_NaN());
    std::array<native::GpuPcmBoxResult,1> invalid_transform{};
    producer->enqueue_gpu_pcm_box_contacts(request,invalid_transform);
    producer->enqueue_gpu_dy_island_admission(source_edges,source_nodes,
        physx_gpu::SourceScDeviceIslandSources{1u,0u,0u});
    const auto invalid_graph=physx_gpu::SourceScDeviceIslandFixture::read(
        *producer);
    require((invalid_graph.errors&256u)!=0u &&
            invalid_graph.runnable_components==0u &&
            invalid_graph.dispatch_x==0u &&
            invalid_transform[0].packed_counts==0u,
        "Invalid resident PCM transform reached numerical task admission");
    bool invalid_publication_rejected=false;
    try {
        producer->finish_gpu_pcm_box_contacts();
    } catch(const std::logic_error&) {
        invalid_publication_rejected=true;
    }
    require(invalid_publication_rejected,
        "Invalid resident PCM transform passed host publication");
    producer->invalidate_after_rollback();
    physx_gpu::SourceScDeviceIslandFixture::write_resident_position_x(
        *producer,gpu_b,original_x);
    // Explicitly invalidate a live Sc EdgeIndex. A newly admitted or
    // rejected source frame uses the identical candidate-owned reset.
    const std::array<native::GpuPcmBoxPair,1> reset_request{{
        {gpu_a,gpu_b,edge,true,16u,false,0.f,0.f,true}
    }};
    std::array<native::GpuPcmBoxResult,1> reset{};
    producer->enqueue_gpu_pcm_box_contacts(reset_request,reset);
    producer->finish_gpu_pcm_box_contacts();
    producer->commit_gpu_step();
    require(producer->pcm_pair_upload_bytes()==
                sizeof(physx_gpu::SourcePcmBoxPairNative)+sizeof(std::uint32_t),
            "Source PCM reset did not refresh its GPU routing and schedule");
    require(reset[0].edge==edge && reset[0].status()==0u &&
            reset[0].count()>0u &&
            reset[0].touch_transition()==native::GpuPcmTouchTransition::Persists &&
            (reset[0].selected_and_regenerated()&0x80000000u)!=0u,
            "Source GPU PCM failed to regenerate a reset EdgeIndex");
    for(std::uint32_t i=0u;i<reset[0].count();++i)
        require(std::isfinite(reset[0].points[i].separation) &&
                std::fabs(reset[0].points[i].separation-
                          direct[0].points[i].separation)<0.002f,
                "Source GPU PCM reset altered the Gu witness");
    // Force the original AABB volume domain to grow while the first
    // contact manager retains GPU-local cached shape geometry.
    BodyId distant_gpu=std::numeric_limits<BodyId>::max();
    for(std::uint32_t i=0u;i<36u;++i) {
        const Vec3 position{20.f+3.f*float(i),1.f,0.f};
        cpu.add_static_box({0.5f,0.5f,0.5f},position);
        const auto id=gpu.add_static_box({0.5f,0.5f,0.5f},position);
        if(i==0u)distant_gpu=id;
    }
    check(true);
    // Static shape growth changes the GPU broadphase allocation, but
    // creates no dynamic IslandSim topology work to overlap.
    // Deliberately reject a speculative Gu manager refresh: it writes
    // an empty witness and a physical-touch loss into an existing
    // EdgeIndex. The device must restore the accepted full witness
    // before another source publication or island calculation.
    const std::array<native::GpuPcmBoxPair,1> failed_request{{
        {gpu_a,distant_gpu,edge,true,16u,false,0.f,0.f,true}
    }};
    std::array<native::GpuPcmBoxResult,1> rejected{};
    producer->enqueue_gpu_pcm_box_contacts(failed_request,rejected);
    producer->finish_gpu_pcm_box_contacts();
    require(rejected[0].count()==0u &&
            rejected[0].touch_transition()==native::GpuPcmTouchTransition::Lost,
        "Rejected Sc PCM refresh did not mutate speculative touch history");
    producer->invalidate_after_rollback();
    std::array<native::GpuPcmBoxResult,1> recovered{};
    producer->enqueue_gpu_pcm_box_contacts(request,recovered);
    producer->finish_gpu_pcm_box_contacts();
    require(recovered[0].status()==0u &&
            recovered[0].count()>0u &&
            recovered[0].touch_transition()==
                native::GpuPcmTouchTransition::Persists &&
            recovered[0].cached_count()<=4u,
        "Sc device contact journal failed to restore committed PCM history");
    producer->commit_gpu_step();
    // An unobserved GPU PCM epoch still modifies device witness history.
    // Rollback must retire that queued epoch before the next Sc contact
    // result can be joined, without requiring an abandoned host readback.
    std::array<native::GpuPcmBoxResult,1> abandoned{};
    producer->enqueue_gpu_pcm_box_contacts(failed_request,abandoned);
    producer->invalidate_after_rollback();
    require(abandoned[0].packed_counts==0u &&
            abandoned[0].edge==0u,
        "Abandoned GPU readback published rejected contact witnesses");
    std::array<native::GpuPcmBoxResult,1> retried{};
    producer->enqueue_gpu_pcm_box_contacts(request,retried);
    producer->finish_gpu_pcm_box_contacts();
    require(retried[0].status()==0u && retried[0].count()>0u &&
            retried[0].touch_transition()==
                native::GpuPcmTouchTransition::Persists,
        "Unjoined GPU PCM epoch contaminated a subsequent Sc publication");
    producer->commit_gpu_step();
    // A CPU-only Gu EdgeIndex is journaled independently of the GPU
    // PCM contact list. Rejecting the combined epoch must restore its
    // exact previous touch words without disturbing the PCM manager.
    if(edge==0xfffffffeu)
        throw std::overflow_error("Sc Gu rollback test EdgeIndex exhausted");
    const auto gu_edge=edge+1u;
    constexpr std::uint32_t gu_extent=0x20000u|(7u<<8u)|1u;
    const std::array<native::GpuGuTouchRecord,1> gu_touch{{
        {gu_edge,gu_extent}
    }};
    std::array<native::GpuPcmBoxResult,1> shared_pending{};
    producer->enqueue_gpu_pcm_box_contacts(
        request,shared_pending,gu_edge+1u);
    producer->enqueue_cpu_gu_touch_history(gu_touch);
    const std::array<std::uint32_t,1> one_active{{
        4u|physx_gpu::source_sc_device_island_active_bit
    }};
    producer->enqueue_gpu_dy_island_admission(
        std::span<const native::GpuDyIslandEdge>{},one_active,
        native::GpuDyIslandSources{});
    producer->finish_gpu_pcm_box_contacts();
    const auto changed=physx_gpu::SourceScDeviceIslandFixture::touch(
        *producer,gu_edge);
    require(changed[0]==gu_extent && changed[1]==
            physx_gpu::SourceScDeviceIslandFixture::producer_stamp(*producer,0u),
            "CPU-only Gu contact extent did not reach device history");
    producer->invalidate_after_rollback();
    std::array<native::GpuPcmBoxResult,1> restored_pcm{};
    producer->enqueue_gpu_pcm_box_contacts(
        request,restored_pcm,gu_edge+1u);
    producer->finish_gpu_pcm_box_contacts();
    const auto restored_touch=physx_gpu::SourceScDeviceIslandFixture::touch(
        *producer,gu_edge);
    require(restored_touch[0]==0u && restored_touch[1]==0u &&
            restored_pcm[0].count()>0u &&
            restored_pcm[0].touch_transition()==
                native::GpuPcmTouchTransition::Persists,
            "Rejected CPU Gu touch changed the committed device epoch");
    producer->commit_gpu_step();
    // A Gu-only transaction uses the same journal without any PCM pairs.
    // Rollback restores its exact edge word before the next epoch.
    const std::array<native::GpuPcmBoxPair,0> no_pcm_pairs{};
    std::array<native::GpuPcmBoxResult,0> no_pcm_results{};
    constexpr std::uint32_t gu_only_extent=0x20000u|(5u<<8u)|1u;
    const std::array<native::GpuGuTouchRecord,1> gu_only_touch{{
        {gu_edge,gu_only_extent}
    }};
    producer->enqueue_gpu_pcm_box_contacts(
        no_pcm_pairs,no_pcm_results,gu_edge+1u);
    producer->enqueue_cpu_gu_touch_history(gu_only_touch);
    const auto gu_only_observed=
        physx_gpu::SourceScDeviceIslandFixture::touch(*producer,gu_edge);
    require(gu_only_observed==
                std::array<std::uint32_t,2>{gu_only_extent,
                    physx_gpu::SourceScDeviceIslandFixture::producer_stamp(*producer,0u)},
        "Gu-only device epoch lost its exact numerical extent");
    producer->invalidate_after_rollback();
    const auto before_restore=producer->stream_submission_stats().command_batches;
    producer->enqueue_gpu_pcm_box_contacts(
        no_pcm_pairs,no_pcm_results,gu_edge+1u);
    require(producer->stream_submission_stats().command_batches==before_restore+1u &&
            physx_gpu::SourceScDeviceIslandFixture::source_submissions(*producer)==1u,
        "PCM journal restoration joined the queue before retry preparation");
    // Reject the retry before publishing another touch. Its discarded
    // commands must not undo or cancel the accepted history repair.
    producer->enqueue_cpu_gu_touch_history(gu_only_touch);
    producer->invalidate_after_rollback();
    producer->enqueue_gpu_pcm_box_contacts(
        no_pcm_pairs,no_pcm_results,gu_edge+1u);
    require(producer->stream_submission_stats().command_batches==before_restore+1u,
        "Rejected retry replayed an accepted PCM history repair");
    const auto gu_only_restored=
        physx_gpu::SourceScDeviceIslandFixture::touch(*producer,gu_edge);
    require(gu_only_restored==std::array<std::uint32_t,2>{0u,0u},
        "Gu-only device epoch failed to restore its contact journal");
    producer->commit_gpu_step();
    // A rejected, unsubmitted Gu update has no journal to restore.
    // Preserve a nonzero committed word rather than replaying stale scratch.
    producer->enqueue_gpu_pcm_box_contacts(
        no_pcm_pairs,no_pcm_results,gu_edge+1u);
    producer->enqueue_cpu_gu_touch_history(gu_only_touch);
    producer->commit_gpu_step();
    const auto committed_history=producer->device_pcm_touch_history();
    const auto committed_witnesses=producer->device_pcm_contact_stream();
    const auto committed_capacity=producer->device_pcm_touch_capacity();
    const auto committed_witness=physx_gpu::SourceScDeviceIslandFixture::witness(*producer,edge);
    const auto before_growth=producer->stream_submission_stats().command_batches;
    const auto expanded_capacity=committed_capacity*8u+32u;
    producer->enqueue_gpu_pcm_box_contacts(
        no_pcm_pairs,no_pcm_results,expanded_capacity);
    require(producer->device_pcm_touch_history()!=committed_history &&
            producer->device_pcm_contact_stream()!=committed_witnesses &&
            producer->stream_submission_stats().command_batches==before_growth &&
            producer->pcm_edge_history_copy_bytes()==committed_capacity*324u,
            "PCM history growth submitted a standalone preservation copy");
    producer->invalidate_after_rollback();
    producer->enqueue_gpu_pcm_box_contacts(
        no_pcm_pairs,no_pcm_results,committed_capacity);
    const auto restored_witness=physx_gpu::SourceScDeviceIslandFixture::witness(*producer,edge);
    require(producer->device_pcm_touch_history()==committed_history &&
            producer->device_pcm_contact_stream()==committed_witnesses &&
            std::memcmp(&committed_witness,&restored_witness,sizeof(committed_witness))==0 &&
            physx_gpu::SourceScDeviceIslandFixture::touch(*producer,gu_edge)[0]
                ==gu_only_extent,
            "Rejected PCM growth lost committed allocation identity or touch history");
    producer->commit_gpu_step();
    const std::array<native::GpuGuTouchRecord,1> staged_loss{{
        {gu_edge,0u}
    }};
    // The current epoch can cover fewer edges than committed history.
    producer->enqueue_gpu_pcm_box_contacts(
        no_pcm_pairs,no_pcm_results,gu_edge);
    producer->enqueue_cpu_gu_touch_history(staged_loss);
    require(physx_gpu::SourceScDeviceIslandFixture::touch(*producer,gu_edge)[0]==0u,
            "Sparse Gu epoch did not update a retained high EdgeIndex");
    producer->invalidate_after_rollback();
    producer->enqueue_gpu_pcm_box_contacts(
        no_pcm_pairs,no_pcm_results,gu_edge);
    require(physx_gpu::SourceScDeviceIslandFixture::touch(*producer,gu_edge)[0]
                ==gu_only_extent,
            "Sparse Gu rollback omitted a retained high EdgeIndex");
    producer->commit_gpu_step();
    producer->enqueue_gpu_pcm_box_contacts(
        no_pcm_pairs,no_pcm_results,gu_edge+1u);
    producer->enqueue_cpu_gu_touch_history(staged_loss);
    producer->invalidate_after_rollback();
    producer->enqueue_gpu_pcm_box_contacts(
        no_pcm_pairs,no_pcm_results,gu_edge+1u);
    require(physx_gpu::SourceScDeviceIslandFixture::touch(*producer,gu_edge)[0]
                ==gu_only_extent,
        "Unsubmitted Gu rollback replayed a stale device journal");
    producer->enqueue_cpu_gu_touch_history(staged_loss);
    producer->commit_gpu_step();
    const auto gu_storage=physx_gpu::SourceScDeviceIslandFixture::
        gu_touch_storage_capacity(*producer);
    require(gu_storage>0u,"CPU Gu did not allocate touch transaction storage");
    for(unsigned frame=1u;frame<physx_gpu::FrameWorkingSet::contraction_frames;
        ++frame) {
        producer->enqueue_gpu_pcm_box_contacts(
            no_pcm_pairs,no_pcm_results,gu_edge+1u);
        producer->commit_gpu_step();
        require(physx_gpu::SourceScDeviceIslandFixture::
                    gu_touch_storage_capacity(*producer)==gu_storage,
            "CPU Gu touch storage retired before sustained inactivity");
    }
    producer->enqueue_gpu_pcm_box_contacts(
        no_pcm_pairs,no_pcm_results,gu_edge+1u);
    producer->enqueue_cpu_gu_touch_history(gu_only_touch);
    require(physx_gpu::SourceScDeviceIslandFixture::touch(*producer,gu_edge)[0]
                ==gu_only_extent,
            "CPU Gu touch was not submitted before rejection");
    producer->invalidate_after_rollback();
    for(unsigned frame=0u;frame<physx_gpu::FrameWorkingSet::contraction_frames;
        ++frame) {
        producer->enqueue_gpu_pcm_box_contacts(
            no_pcm_pairs,no_pcm_results,gu_edge+1u);
        producer->commit_gpu_step();
        require(physx_gpu::SourceScDeviceIslandFixture::source_submissions(*producer)==0u,
            "Idle PCM commit retained a submitted history repair");
    }
    require(physx_gpu::SourceScDeviceIslandFixture::
                gu_touch_storage_capacity(*producer)==0u &&
            physx_gpu::SourceScDeviceIslandFixture::touch(*producer,gu_edge)[0]==0u,
        "CPU Gu journal retirement changed committed touch history");
    producer->enqueue_gpu_pcm_box_contacts(
        no_pcm_pairs,no_pcm_results,gu_edge+1u);
    producer->enqueue_cpu_gu_touch_history(gu_only_touch);
    producer->commit_gpu_step();
    require(physx_gpu::SourceScDeviceIslandFixture::touch(*producer,gu_edge)[0]
                ==gu_only_extent,
            "CPU Gu touch journal failed after reallocation");
    producer->enqueue_gpu_pcm_box_contacts(
        no_pcm_pairs,no_pcm_results,gu_edge+1u);
    producer->enqueue_cpu_gu_touch_history(staged_loss);
    producer->commit_gpu_step();
    check(true,true);
    require(gpu.contact_edge_index({gpu_a,gpu_b})==edge,
            "AABB capacity growth discarded an unchanged GPU PCM manifold");
    cpu.set_position(cpu_a,{0.02f,1.0f,0.0f});
    gpu.set_position(gpu_a,{0.02f,1.0f,0.0f});
    check(true);
    require(gpu.contact_edge_index({gpu_a,gpu_b})==edge,
            "Quiet Sc GPU PCM invalidated a persistent contact edge");
    // Quiet advance_collision() does not rerun Gu PCM. Force one real
    // Sc/Gu refresh after the authored pose invalidated its cache, then
    // require the next identical forced refresh to reuse the GPU pair
    // buffer rather than reading a stale transfer counter.
    check(true,true);
    check(true,true);
    require(producer->pcm_pair_upload_bytes()==0u,
            "Unchanged Sc PCM refresh re-uploaded an admitted pair");
    // The device stream reconstructs the original Gu B-local witnesses
    // in world space, including rotated source-order second shapes.
    constexpr float angle=0.08f;
    const Quat orientation{0.f,0.f,std::sin(angle*0.5f),
                           std::cos(angle*0.5f)};
    cpu.set_pose(cpu_b,{0.8f,1.f,0.f},orientation);
    gpu.set_pose(gpu_b,{0.8f,1.f,0.f},orientation);
    check(true);
    cpu.set_pose(cpu_b,{0.8f,1.f,0.f},{});
    gpu.set_pose(gpu_b,{0.8f,1.f,0.f},{});
    check(true);
    cpu.set_position(cpu_a,{5.0f,1.0f,0.0f});
    gpu.set_position(gpu_a,{5.0f,1.0f,0.0f});
    check(false);
    cpu.set_position(cpu_a,{0.0f,1.0f,0.0f});
    gpu.set_position(gpu_a,{0.0f,1.0f,0.0f});
    check(true);
    require(gpu.contact_edge_index({gpu_a,gpu_b})!=
                std::numeric_limits<std::uint32_t>::max(),
            "Source Sc GPU PCM failed contact retirement and re-admission");
    // The source-owned Gu contacts must enter the existing Dy contact
    // preparation/solve path, not merely appear in collision queries.
    constexpr float dt=1.f/120.f;
    cpu.step(dt);
    gpu.step(dt);
    const auto cpu_body=cpu.body_state(cpu_a);
    const auto gpu_body=gpu.body_state(gpu_a);
    require(gpu.solved_result_frame()==gpu.frame_index() &&
            cpu.solved_result_frame()==cpu.frame_index() &&
            std::fabs(cpu_body.position.x-gpu_body.position.x)<0.002f &&
            std::fabs(cpu_body.position.y-gpu_body.position.y)<0.002f &&
            std::fabs(cpu_body.position.z-gpu_body.position.z)<0.002f,
            "Source GPU PCM did not feed the existing Sc/Dy rigid solve");

    // GPU general PCM starts before its independent CPU primitive
    // witness exists. The bounded Gu span is submitted before Sc's
    // numerical witness join; both preserve their original ordinals.
    const auto sphere_a=gpu.add_static_sphere(
        0.5f,{100.f,2.f,0.f});
    const auto sphere_b=gpu.add_dynamic_sphere(
        0.5f,{100.7f,2.f,0.f},1.f);
    gpu.advance_collision(true);
    const auto sphere_edge=gpu.contact_edge_index({sphere_a,sphere_b});
    require(sphere_edge!=std::numeric_limits<std::uint32_t>::max() &&
            sphere_edge!=edge,
            "Mixed late-Gu fixture lost its independent Sc edge");
    const std::array<native::GpuPcmBoxPair,2> mixed{{
        {gpu_a,gpu_b,edge,false},
        {sphere_a,sphere_b,sphere_edge,false,1u,false,0.f,0.f,
         true,true,true}
    }};
    std::array<native::GpuPcmBoxResult,2> mixed_results{};
    producer->enqueue_gpu_pcm_box_contacts(mixed,mixed_results);
    require(physx_gpu::SourceScDeviceIslandFixture::
                pcm_candidate_dispatches(*producer)==1u &&
            producer->pcm_host_contact_upload_bytes()==0u &&
            mixed_results[1].packed_counts==0u &&
            producer->device_pcm_contact_count()==0u &&
            producer->device_pcm_contact_stream()==0u &&
            producer->device_pcm_touch_history()==0u &&
            !physx_gpu::SourceScDeviceIslandFixture::pcm_ready(*producer),
        "Incomplete mixed Gu stream leaked into device task admission");
    std::array<native::ContactPoint,1> points{};
    const auto emitted=native::source_pcm_sphere_sphere(
        {100.f,2.f,0.f},0.5f,{100.7f,2.f,0.f},0.5f,0.04f,points);
    require(emitted==1u,"Late CPU Gu fixture failed to generate contact");
    auto& primitive=mixed_results[1];
    primitive.edge=sphere_edge;
    primitive.set_primitive(emitted,true);
    primitive.normal=points[0].normal;
    primitive.points[0]={points[0].position,points[0].separation};
    producer->enqueue_host_pcm_contacts(mixed,mixed_results);
    require(producer->pcm_host_contact_upload_bytes()==
                sizeof(physx_gpu::SourcePcmGpuContactStreamNative) &&
            producer->device_pcm_contact_count()==mixed.size() &&
            producer->device_pcm_contact_stream()!=0u &&
            producer->device_pcm_touch_history()!=0u &&
            producer->device_pcm_touch_capacity()>sphere_edge &&
            physx_gpu::SourceScDeviceIslandFixture::pcm_ready(*producer),
        "Mixed Gu was not device-ready before Sc joined GPU witnesses");
    const std::array<physx_gpu::SourceScDeviceIslandEdge,2> mixed_edges{{
        {edge,0u,no_node,0u,0u},
        {sphere_edge,1u,no_node,1u,0u}
    }};
    const std::array<std::uint32_t,2> mixed_nodes{{
        source_nodes[0],source_nodes[0]
    }};
    producer->enqueue_gpu_dy_island_admission(mixed_edges,mixed_nodes,
        physx_gpu::SourceScDeviceIslandSources{2u,0u,0u});
    const auto mixed_graph=physx_gpu::SourceScDeviceIslandFixture::read(*producer);
    const auto mixed_gpu_extent=
        physx_gpu::SourceScDeviceIslandFixture::extent(*producer,0u);
    const auto mixed_host_extent=
        physx_gpu::SourceScDeviceIslandFixture::extent(*producer,1u);
    // Both witnesses occupy the resident PCM stream, including the host primitive.
    require((mixed_gpu_extent&0xa0000000u)==0xa0000000u &&
            (mixed_gpu_extent&7u)>0u &&
            mixed_host_extent==0xe0000001u &&
            mixed_graph.errors==0u &&
            mixed_graph.runnable_components==2u &&
            mixed_graph.responding_nodes==2u &&
            mixed_graph.admitted_edges==2u &&
            mixed_results[0].packed_counts==0u,
        "Mixed CPU Gu/GPU PCM device connectivity required Sc witness join");
    producer->finish_gpu_pcm_box_contacts();
    require(producer->pcm_host_contact_upload_bytes()==
                sizeof(physx_gpu::SourcePcmGpuContactStreamNative) &&
            producer->pcm_contact_readback_bytes()==
                sizeof(physx_gpu::SourcePcmGpuContactStreamNative) &&
            mixed_results[0].edge==edge &&
            mixed_results[0].status()==0u &&
            mixed_results[0].cached_count()<=4u &&
            mixed_results[0].count()<=mixed_results[0].cached_count() &&
            (mixed_gpu_extent&7u)==mixed_results[0].count() &&
            primitive.edge==sphere_edge &&
            primitive.count()==1u,
        "Late CPU Gu upload or general PCM readback lost source ordinals");
    // The early host upload remains ordered after the GPU witness DMA.
    // Collision-only commit must retire it even without a Dy solve.
    producer->commit_gpu_step();

    // Roll back while the Gu witness DMA and later primitive upload
    // are both outstanding. Neither rejected host data nor GPU contact
    // results may escape their common source transaction.
    std::array<native::GpuPcmBoxResult,2> abandoned_mixed{};
    abandoned_mixed[1]=primitive;
    producer->enqueue_gpu_pcm_box_contacts(mixed,abandoned_mixed);
    producer->enqueue_host_pcm_contacts(mixed,abandoned_mixed);
    producer->enqueue_gpu_dy_island_admission(mixed_edges,mixed_nodes,
        physx_gpu::SourceScDeviceIslandSources{2u,0u,0u});
    producer->invalidate_after_rollback();
    require(producer->device_pcm_contact_count()==0u &&
            producer->device_pcm_contact_stream()==0u &&
            producer->device_pcm_touch_history()==0u &&
            producer->device_island_work_address()==0u &&
            !producer->device_island_indirect_args().has_value() &&
            !physx_gpu::SourceScDeviceIslandFixture::pcm_ready(*producer),
        "Rejected PCM transaction retained an executable device task view");
    require(abandoned_mixed[0].packed_counts==0u,
        "Rejected mixed PCM DMA published an abandoned GPU witness");
    std::array<native::GpuPcmBoxResult,2> restored{};
    restored[1]=primitive;
    producer->enqueue_gpu_pcm_box_contacts(mixed,restored);
    producer->enqueue_host_pcm_contacts(mixed,restored);
    producer->enqueue_gpu_dy_island_admission(mixed_edges,mixed_nodes,
        physx_gpu::SourceScDeviceIslandSources{2u,0u,0u});
    const auto recovered_graph=physx_gpu::SourceScDeviceIslandFixture::read(*producer);
    require(recovered_graph.errors==0u &&
            recovered_graph.runnable_components==2u &&
            recovered_graph.admitted_edges==2u,
        "Rolled-back PCM regenerated an incorrect device island task");
    producer->finish_gpu_pcm_box_contacts();
    require(restored[0].edge==edge &&
            restored[0].status()==0u &&
            restored[1].edge==sphere_edge &&
            restored[1].count()==1u &&
            producer->pcm_host_contact_upload_bytes()==
                sizeof(physx_gpu::SourcePcmGpuContactStreamNative),
        "Rejected late primitive upload contaminated the next PCM epoch");
    producer->commit_gpu_step();
    // A collision-only epoch has no Dy submission to publish CPU Gu
    // touch history. Commit must finish the existing source transaction.
    const auto collision_only_edge=std::max(edge,sphere_edge)+1u;
    const std::array<native::GpuGuTouchRecord,1> collision_only_touch{{
        {collision_only_edge,1u}
    }};
    std::array<native::GpuPcmBoxResult,1> collision_only_result{};
    producer->enqueue_gpu_pcm_box_contacts(
        request,collision_only_result,collision_only_edge+1u);
    producer->enqueue_cpu_gu_touch_history(collision_only_touch);
    producer->finish_gpu_pcm_box_contacts();
    const auto before_commit_batches=
        producer->stream_submission_stats().command_batches;
    const auto before_commit_drains=
        producer->stream_submission_stats().queue_drains;
    producer->commit_gpu_step();
    const auto after_commit_batches=
        producer->stream_submission_stats().command_batches;
    const auto committed_touch=physx_gpu::SourceScDeviceIslandFixture::touch(
        *producer,collision_only_edge);
    require(after_commit_batches==before_commit_batches+1u &&
            producer->stream_submission_stats().queue_drains==before_commit_drains+1u &&
            committed_touch[0]==1u && committed_touch[1]==
                physx_gpu::SourceScDeviceIslandFixture::producer_stamp(*producer,0u),
        "Collision-only Gu touch did not finish its source transaction");

    // CPU-origin PCM has no device witness to fetch. The existing
    // source queue must retain its host upload until the real consumer.
    const std::array<native::GpuPcmBoxPair,1> host_only{{mixed[1]}};
    std::array<native::GpuPcmBoxResult,1> host_only_results{{primitive}};
    const auto before_host_only_batches=
        producer->stream_submission_stats().command_batches;
    const auto before_host_only_tokens=
        physx_gpu::SourceScDeviceIslandFixture::source_submissions(*producer);
    producer->enqueue_gpu_pcm_box_contacts(host_only,host_only_results);
    require(producer->stream_submission_stats().command_batches==
                before_host_only_batches &&
            physx_gpu::SourceScDeviceIslandFixture::
                source_submissions(*producer)==before_host_only_tokens &&
            physx_gpu::SourceScDeviceIslandFixture::
                pcm_candidate_dispatches(*producer)==0u &&
            producer->pcm_pair_upload_bytes()==0u &&
            producer->device_pcm_contact_count()==0u,
        "CPU-origin PCM published or submitted before its witness upload");
    // An unsubmitted source snapshot cannot be restored from the device
    // journal. Reject it, then admit the same epoch without a stale copy.
    producer->invalidate_after_rollback();
    producer->enqueue_gpu_pcm_box_contacts(host_only,host_only_results);
    producer->enqueue_host_pcm_contacts(host_only,host_only_results);
    const auto accepted_host_only_batches=
        producer->stream_submission_stats().command_batches;
    const auto accepted_host_only_tokens=
        physx_gpu::SourceScDeviceIslandFixture::source_submissions(*producer);
    require(accepted_host_only_batches==before_host_only_batches &&
            accepted_host_only_tokens==before_host_only_tokens &&
            producer->device_pcm_contact_count()==host_only.size(),
        "CPU-origin PCM lost its queued witness or submitted before a device consumer");
    producer->finish_gpu_pcm_box_contacts();
    require(physx_gpu::SourceScDeviceIslandFixture::
                source_submissions(*producer)==accepted_host_only_tokens &&
            producer->pcm_contact_readback_bytes()==0u &&
            producer->device_pcm_contact_count()==host_only.size() &&
            producer->pcm_host_contact_upload_bytes()==
                sizeof(physx_gpu::SourcePcmGpuContactStreamNative) &&
            host_only_results[0].edge==sphere_edge &&
            host_only_results[0].count()==1u,
        "CPU-origin PCM blocked on GPU or lost its source witness");
    producer->commit_gpu_step();
    require(producer->stream_submission_stats().command_batches==
                accepted_host_only_batches+1u &&
            physx_gpu::SourceScDeviceIslandFixture::
                source_submissions(*producer)==0u,
        "Collision-only PCM did not commit its queued publication once");
    const auto committed_host_touch=
        physx_gpu::SourceScDeviceIslandFixture::touch(*producer,sphere_edge);
    require((committed_host_touch[0]&1u)!=0u,
        "CPU-origin PCM failed to commit its device touch history");

    // An accepted compact journal restores both touch words after a
    // rejected host-only publication.
    auto lost_host_results=host_only_results;
    lost_host_results[0].set_primitive(0u,true);
    producer->enqueue_gpu_pcm_box_contacts(host_only,lost_host_results);
    producer->enqueue_host_pcm_contacts(host_only,lost_host_results);
    require((physx_gpu::SourceScDeviceIslandFixture::touch(
                 *producer,sphere_edge)[0]&1u)==0u,
        "CPU-origin PCM failed to publish a host touch loss");
    producer->invalidate_after_rollback();
    const std::array<native::GpuPcmBoxPair,0> no_host_pairs{};
    std::array<native::GpuPcmBoxResult,0> no_host_results{};
    producer->enqueue_gpu_pcm_box_contacts(no_host_pairs,no_host_results);
    require(physx_gpu::SourceScDeviceIslandFixture::touch(*producer,sphere_edge)==
                committed_host_touch,
        "Rejected host-only journal changed committed touch history");
    producer->commit_gpu_step();
    physx_gpu::SourceScDeviceIslandFixture::verify_counted_pcm_epoch(
        *producer,request[0],{sphere_a,sphere_b},sphere_edge);
}

// A PCM readback may remain pending while independent Dy integration
// executes on the same Context queue. The Dy result is fetched only
// after Sc has explicitly joined the earlier witness DMA.
// Contact-free Sc admission exercises the exact Vulkan/D3D12 indirect
// binding and Dy task ordering without running GJK on software GPUs.
void verify_device_sc_dy_indirect_api(
    fyzz::compute::Backend backend,const char* sap,const char* pcm,
    const char* dy_shader) {
    using namespace fyzz;
    auto shader=load_native_gpu_dy_shaders(backend,dy_shader);
    native::Scene scene;
    auto owner=std::make_unique<physx_gpu::SourceScOwnedGpuBroadphaseNative>(
        backend,load_native_gpu_sap_shaders(backend,sap),128u,128u,
        std::nullopt,load_native_gpu_pcm_shaders(backend,pcm),
        std::move(shader));
    auto* producer=owner.get();
    native::GpuBroadphaseProducer& scene_producer=*producer;
    scene.set_gpu_broadphase(std::move(owner));
    const std::array<BodyId,2> actors{{
        scene.add_dynamic_box({0.5f,0.5f,0.5f},{2.f,1.f,0.f},1.f),
        scene.add_dynamic_box({0.5f,0.5f,0.5f},{10.f,1.f,0.f},1.f)
    }};
    const std::array<native::GpuPcmBoxPair,0> no_pairs{};
    std::array<native::GpuPcmBoxResult,0> no_witness{};
    producer->enqueue_gpu_pcm_box_contacts(no_pairs,no_witness);
    const auto batches_before_admission=
        producer->stream_submission_stats().command_batches;
    const std::array<std::uint32_t,3> nodes{{
        4u|(1u<<8u)|physx_gpu::source_sc_device_island_active_bit,
        physx_gpu::source_sc_device_island_nonresponding_bit,
        5u|(2u<<8u)|physx_gpu::source_sc_device_island_active_bit
    }};
    scene_producer.enqueue_gpu_dy_island_admission(
        std::span<const native::GpuDyIslandEdge>{},nodes,
        physx_gpu::SourceScDeviceIslandSources{});
    require(producer->stream_submission_stats().command_batches==
                batches_before_admission,
        "Sc island admission submitted before its numerical consumer");
    std::array<native::GpuDyDistanceBody,3> bodies{};
    bodies[0].inverse_mass=bodies[2].inverse_mass=1.f;
    const std::array<std::uint32_t,2> ordinals{{0u,2u}};
    std::array<native::GpuDyDistanceTask,2> tasks{{
        {0u,0u,0u,0u,0u,1u,4u,1u,0x4000u},
        {0u,0u,0u,0u,1u,2u,5u,2u,0x4000u}
    }};
    std::array<native::GpuDyBodyIntegrationInput,3> inputs{};
    std::array<native::GpuDyIntegratedPose,3> poses{};
    std::array<native::GpuDySleepState,3> sleep{};
    constexpr float seconds=1.f/120.f;
    for(std::size_t i=0u;i<actors.size();++i) {
        auto& in=inputs[ordinals[i]];
        in.active=1u;
        in.source_actor=actors[i];
        in.source_element=0xffffffffu;
        in.source_inverse_mass=1.f;
        in.position[0]=2.f+8.f*float(i);
        in.position[1]=1.f;
        in.orientation[3]=1.f;
        in.actor_position[0]=in.position[0];
        in.actor_position[1]=in.position[1];
        in.actor_orientation[3]=1.f;
        in.mass_local_orientation[3]=1.f;
        in.linear_velocity[0]=0.5f+0.25f*float(i);
        in.max_linear_speed_squared=100.f;
        in.max_angular_speed_squared=100.f;
        in.wake_counter=0.4f;
        in.seconds=seconds;
    }
    producer->enqueue_gpu_dy_distance(
        bodies,{},{},{},ordinals,tasks,
        {},{},{},{},{},{},{},{},
        inputs,poses,true,{},true,true,true,sleep);
    require(producer->stream_submission_stats().command_batches==
                batches_before_admission+1u &&
            producer->has_queued_gpu_dy_distance() &&
            producer->dy_launch_stats().device_island_indirect_dispatches==1u &&
            producer->dy_launch_stats().device_packed_indirect_dispatches==0u &&
            producer->dy_launch_stats().device_generated_bytes==
                sizeof(tasks)+sizeof(ordinals) &&
            producer->dy_launch_stats().device_source_copy_bytes==0u &&
            producer->dy_launch_stats().host_inertia_upload_bytes==
                bodies.size()*9u*sizeof(float) &&
            producer->dy_launch_stats().device_inertia_generated_bytes==0u &&
            producer->dy_launch_stats().source_descriptor_upload_bytes==0u &&
            producer->dy_upload_span_count()==1u,
        "Source Sc task admission retained a host numerical task upload");
    producer->finish_gpu_dy_distance();
    require(tasks[0].error==0u && tasks[1].error==0u &&
            poses[0].valid==1u && poses[2].valid==1u &&
            poses[1].valid==0u &&
            std::fabs(poses[0].position[0]-(2.f+0.5f*seconds))<0.002f &&
            std::fabs(poses[2].position[0]-(10.f+0.75f*seconds))<0.002f,
        "Device-indirect Dy omitted an isolated responding body");
    producer->commit_gpu_step();

    // Committed collision-only epochs age numerical storage without
    // submitting another solve. Retain actor-local state for the next
    // numerical epoch, which must reconstruct only its transient views.
    const auto transient=physx_gpu::SourceScDeviceIslandFixture::
        dy_transient_storage_capacities(*producer);
    require(transient[0]!=0u && transient[1]!=0u && transient[4]!=0u,
            "Device admission did not exercise numerical storage");
    const auto before_idle=producer->stream_submission_stats().command_batches;
    const auto solver_heap_before=physx_gpu::SourceScDeviceIslandFixture::
        solver_heap_bytes(*producer);
    for(unsigned i=0u;i<physx_gpu::FrameWorkingSet::contraction_frames;++i) {
        producer->enqueue_gpu_pcm_box_contacts(no_pairs,no_witness);
        producer->commit_gpu_step();
    }
    require(physx_gpu::SourceScDeviceIslandFixture::
                dy_transient_storage_capacities(*producer)==
                    std::array<std::size_t,8>{} &&
            producer->stream_submission_stats().command_batches==before_idle,
        "Idle numerical storage retained its peak or submitted cleanup work");
    require(solver_heap_before>=transient[0] &&
            physx_gpu::SourceScDeviceIslandFixture::solver_heap_bytes(*producer)<=
                solver_heap_before-transient[0],
        "Idle numerical arena remained charged to the device heap");

    // The declared task/body capacity is deliberately larger than the
    // source graph's one runnable island. GPU admission owns the valid
    // prefix; no CPU predicted task, body or descriptor count is read
    // back to choose a numerical launch or publish extra body motion.
    const std::array<std::uint32_t,3> partly_active{{
        nodes[0],nodes[1],
        nodes[2]&~physx_gpu::source_sc_device_island_active_bit
    }};
    producer->enqueue_gpu_pcm_box_contacts(no_pairs,no_witness);
    producer->enqueue_gpu_dy_island_admission(
        std::span<const physx_gpu::SourceScDeviceIslandEdge>{},
        partly_active,physx_gpu::SourceScDeviceIslandSources{});
    tasks[0].error=0x4000u;
    // The unused second slot is capacity, not a host-authored task.
    // It intentionally violates range and iteration invariants.
    tasks[1].descriptor_begin=37u;
    tasks[1].partition_end=999u;
    tasks[1].body_end=0u;
    tasks[1].position_iterations=0u;
    tasks[1].error=0x4000u;
    poses={};
    producer->enqueue_gpu_dy_distance(
        bodies,{},{},{},ordinals,tasks,
        {},{},{},{},{},{},{},{},
        inputs,poses,true,{},true,true,true,sleep);
    producer->finish_gpu_dy_distance();
    require(producer->dy_launch_stats().device_admitted_tasks==1u &&
            producer->dy_launch_stats().device_admitted_bodies==1u &&
            producer->dy_launch_stats().device_admitted_descriptors==0u &&
            producer->dy_launch_stats().device_packed_indirect_dispatches==0u &&
            tasks[0].body_begin==0u && tasks[0].body_end==1u &&
            tasks[0].error==0u && tasks[1].error==0u &&
            poses[0].valid==1u && poses[1].valid==0u &&
            poses[2].valid==0u,
        "Dy used the host task capacity instead of the device admission");
    producer->commit_gpu_step();

    // Device Sc orders independent responding tasks across the compact
    // shared-sort and radix-sort boundary with the same source tokens.
    for(const std::uint32_t count:{1u,8u,31u,32u,33u,64u,120u,129u}) {
        std::vector<std::uint32_t> independent_nodes(
            count,4u|(1u<<8u)|
                physx_gpu::source_sc_device_island_active_bit);
        std::vector<physx_gpu::SourceScDeviceIslandEdge> joint_edges;
        joint_edges.reserve(count);
        for(std::uint32_t i=0u;i<count;++i)
            joint_edges.push_back({
                i,i,0xffffffffu,i,
                physx_gpu::source_sc_device_island_joint_bit});
        producer->enqueue_gpu_pcm_box_contacts(no_pairs,no_witness);
        producer->enqueue_gpu_dy_island_admission(
            joint_edges,independent_nodes,
            physx_gpu::SourceScDeviceIslandSources{0u,0u,count});
        const auto sorted=physx_gpu::SourceScDeviceIslandFixture::read(*producer);
        require(sorted.errors==0u &&
                sorted.runnable_components==count &&
                sorted.responding_nodes==count &&
                sorted.admitted_edges==count &&
                sorted.dispatch_x==(count+127u)/128u,
            "Device Sc response ordering lost an independent island");
        producer->invalidate_after_rollback();
    }

    // Compact accurate admission must merge a full 32-node component
    // without an additional dispatch or reordered source responses.
    {
        constexpr std::uint32_t count=32u;
        std::vector<std::uint32_t> linked_nodes(
            count,4u|(1u<<8u)|
                physx_gpu::source_sc_device_island_active_bit);
        std::vector<physx_gpu::SourceScDeviceIslandEdge> linked_edges;
        linked_edges.reserve(count);
        for(std::uint32_t i=0u;i<count;++i)
            linked_edges.push_back({
                i,i,i+1u<count?i+1u:0xffffffffu,i,
                physx_gpu::source_sc_device_island_joint_bit});
        producer->enqueue_gpu_pcm_box_contacts(no_pairs,no_witness);
        producer->enqueue_gpu_dy_island_admission(
            linked_edges,linked_nodes,
            physx_gpu::SourceScDeviceIslandSources{0u,0u,count});
        const auto joined=physx_gpu::SourceScDeviceIslandFixture::read(*producer);
        require(joined.errors==0u &&
                joined.runnable_components==1u &&
                joined.responding_nodes==count &&
                joined.admitted_edges==count &&
                joined.dispatch_x==1u &&
                joined.has_non_singleton_task() && !joined.has_packed_task(),
            "Compact GPU union failed to admit one connected numerical island");
        producer->invalidate_after_rollback();
    }
}

// Dy consumes the physical task and body-ordinal stream produced by
// Sc on the same source queue. The deliberately poisoned host task is
// not the numerical input. An inconsistent device header must reject
// the epoch before any motion or contact writeback is committed.
void verify_device_sc_dy_task_admission(
    fyzz::compute::Backend backend,const char* sap,const char* pcm,
    const char* dy_shader) {
    using namespace fyzz;
    auto shader=load_native_gpu_dy_shaders(backend,dy_shader);
    native::Scene scene;
    auto owner=std::make_unique<physx_gpu::SourceScOwnedGpuBroadphaseNative>(
        backend,load_native_gpu_sap_shaders(backend,sap),128u,128u,
        std::nullopt,load_native_gpu_pcm_shaders(backend,pcm),
        std::move(shader));
    auto* producer=owner.get();
    scene.set_gpu_broadphase(std::move(owner));
    const auto moving=scene.add_dynamic_box(
        {0.5f,0.5f,0.5f},{0.f,1.f,0.f},1.f);
    const auto fixed=scene.add_static_box(
        {0.5f,0.5f,0.5f},{0.8f,1.f,0.f});
    const auto independent=scene.add_dynamic_box(
        {0.5f,0.5f,0.5f},{8.f,1.f,0.f},1.f);
    // The broadphase AABBs overlap at their corners, but the
    // diagonally separated oriented boxes have no physical contact.
    const auto separated=scene.add_static_box(
        {0.5f,0.5f,0.5f},{9.08f,2.08f,0.f});
    scene.set_pose(separated,{9.08f,2.08f,0.f},
        {0.f,0.f,0.382683432f,0.923879533f});
    scene.advance_collision(true);
    const auto edge=scene.contact_edge_index({moving,fixed});
    require(edge!=0xffffffffu,"Device Sc/Dy test lost its Sc manager");
    const auto empty_edge=scene.contact_edge_index({independent,separated});
    require(empty_edge!=0xffffffffu &&
            !scene.contact_edge_connected({independent,separated}),
        "Device PCM zero-contact case requires a non-touching overlap");
    // Counted submission consumes the real resident candidate actor source.
    // Both broadphase managers are eligible; only one has physical touch.
    const std::array<std::uint32_t,2> counted_order{edge,empty_edge};
    const auto counted_capacity=std::max(edge,empty_edge)+1u;
    std::vector<native::GpuDyCandidateContact> counted_records(counted_capacity);
    counted_records[edge]={moving,fixed,native::gpu_dy_candidate_pcm_bit};
    counted_records[empty_edge]={independent,separated,native::gpu_dy_candidate_pcm_bit};
    const native::GpuDyContactTopologySource counted_topology{
        counted_order,{},counted_records,{},true,true};
    std::array<native::GpuPcmBoxResult,2> counted_results{};
    producer->enqueue_gpu_pcm_resident_contacts(counted_results,counted_capacity,
        false,counted_topology,true);
    const auto counted_witnesses=producer->finish_gpu_pcm_box_contacts();
    producer->finish_deferred_gpu_pcm_points();
    require(counted_witnesses.data()==counted_results.data() &&
            counted_witnesses.size()==2u && counted_results[0].edge==edge &&
            counted_results[0].count()>0u && counted_results[1].edge==empty_edge &&
            counted_results[1].count()==0u &&
            physx_gpu::SourceScDeviceIslandFixture::pcm_native_route_visits(*producer)==0u,
        "Counted source publication lost its resident actor or manager domain");
    producer->commit_gpu_step();
    constexpr float seconds=1.f/120.f;
    const std::array<native::GpuPcmBoxPair,1> requests{{
        {moving,fixed,edge,false}
    }};
    std::array<native::GpuPcmBoxResult,1> witness{};
    std::array<native::GpuDyDistanceBody,1> body{};
    std::array<native::GpuDyDistanceDescriptor,1> descriptors{{
        {1u,0u,0xffffffffu,0x100u}
    }};
    // The host descriptor addresses manager 1; the resident Sc token
    // addresses manager 0. Only manager 0 has a responding endpoint.
    // A retained host token therefore rejects numerical admission.
    std::array<native::GpuDyContactManifold,2> managers{{
        {0u,0u,0xffffffffu,0u,0x100u},
        {0xffffffffu,0u,0xffffffffu,0u,0u}
    }};
    std::array<std::uint32_t,1> ordinals{0u};
    std::array<native::GpuDyDistanceTask,1> tasks{};
    std::array<native::GpuDyBodyIntegrationInput,1> inputs{};
    std::array<native::GpuDyIntegratedPose,1> poses{};
    std::array<native::GpuDySleepState,1> sleep{};
    const auto dispatch=[&] {
        body={};
        body[0].inverse_mass=1.f;
        tasks={};
        tasks[0]={0u,1u,0u,1u,0u,1u,4u,1u,0x4000u};
        inputs={};
        poses={};
        sleep={};
        auto& in=inputs[0];
        in.active=1u;
        in.source_actor=moving;
        in.source_element=0xffffffffu;
        in.source_inverse_mass=1.f;
        in.position[0]=2.f;
        in.position[1]=1.f;
        in.orientation[3]=1.f;
        in.actor_position[0]=2.f;
        in.actor_position[1]=1.f;
        in.actor_orientation[3]=1.f;
        in.mass_local_orientation[3]=1.f;
        in.linear_velocity[0]=0.5f;
        in.max_linear_speed_squared=100.f;
        in.max_angular_speed_squared=100.f;
        in.wake_counter=0.4f;
        in.seconds=seconds;
        producer->enqueue_gpu_dy_distance(
            body,{},descriptors,{},ordinals,tasks,
            {},{},{},{},{},managers,{},{},
            inputs,poses,true,{},true,true,true,sleep);
    };
    const std::array<std::uint32_t,1> single_node{{
        4u|(1u<<8u)|physx_gpu::source_sc_device_island_active_bit
    }};
    producer->enqueue_gpu_pcm_box_contacts(requests,witness);
    const std::array<physx_gpu::SourceScDeviceIslandEdge,1> touching{{
        {edge,0u,0xffffffffu,0u,0u}
    }};
    producer->enqueue_gpu_dy_island_admission(
        touching,single_node,physx_gpu::SourceScDeviceIslandSources{2u,0u,0u});
    dispatch();
    require(producer->has_queued_gpu_dy_distance() &&
            witness[0].packed_counts==0u,
        "Device Sc/Dy consumed the PCM witness before numerical dispatch");
    producer->finish_gpu_dy_distance();
    require(witness[0].packed_counts==0u,
        "Resident Sc numerical task observed unpublished PCM witnesses");
    producer->finish_gpu_pcm_box_contacts();
    require(tasks[0].error==0u && poses[0].valid==1u &&
            producer->dy_launch_stats().device_island_indirect_dispatches==1u &&
            producer->dy_launch_stats().source_descriptor_upload_bytes==0u &&
            producer->dy_upload_span_count()==1u &&
            std::fabs(poses[0].position[0]-
                      (2.f+0.5f*seconds))<0.002f,
        "Dy did not indirectly execute the resident Sc task");
    producer->commit_gpu_step();

    // A failed PCM producer cannot launch a numerical island even when
    // its previous physical touch bit remains set. The device rejects
    // this epoch before Sc observes the witness and restores the journal.
    witness={};
    producer->enqueue_gpu_pcm_box_contacts(requests,witness);
    physx_gpu::SourceScDeviceIslandFixture::inject_failed_touch(
        *producer,edge);
    producer->enqueue_gpu_dy_island_admission(
        touching,single_node,
        physx_gpu::SourceScDeviceIslandSources{2u,0u,0u});
    const auto failed=physx_gpu::SourceScDeviceIslandFixture::read(*producer);
    require((failed.errors&256u)!=0u &&
            failed.runnable_components==0u && failed.dispatch_x==0u &&
            witness[0].packed_counts==0u,
        "Failed GPU PCM touch was admitted before Sc result validation");
    producer->finish_gpu_pcm_box_contacts();
    producer->invalidate_after_rollback();

    // The indirect launch also has to execute every independent
    // source task, not merely the first workgroup from a host hint.
    // One physically touching manager belongs to node 0; node 1 is a
    // separate awake solver body with no numerical constraint.
    {
        std::array<native::GpuDyDistanceBody,2> bodies{};
        for(auto& item:bodies)item.inverse_mass=1.f;
        const std::array<std::uint32_t,2> body_order{{0u,1u}};
        std::array<native::GpuDyDistanceTask,2> active_tasks{{
            {0u,1u,0u,1u,0u,1u,4u,1u,0x4000u},
            {1u,1u,1u,1u,1u,2u,5u,1u,0x4000u}
        }};
        std::array<native::GpuDyBodyIntegrationInput,2> active_inputs{};
        std::array<native::GpuDyIntegratedPose,2> active_poses{};
        std::array<native::GpuDySleepState,2> active_sleep{};
        for(std::size_t i=0u;i<2u;++i) {
            auto& in=active_inputs[i];
            in.active=1u;
            in.source_actor=i==0u?moving:independent;
            in.source_element=0xffffffffu;
            in.source_inverse_mass=1.f;
            in.position[0]=2.f+8.f*float(i);
            in.position[1]=1.f;
            in.orientation[3]=1.f;
            in.actor_position[0]=in.position[0];
            in.actor_position[1]=in.position[1];
            in.actor_orientation[3]=1.f;
            in.mass_local_orientation[3]=1.f;
            in.linear_velocity[0]=0.5f+0.25f*float(i);
            in.max_linear_speed_squared=100.f;
            in.max_angular_speed_squared=100.f;
            in.wake_counter=0.4f;
            in.seconds=seconds;
        }
        const std::array<std::uint32_t,2> active_nodes{{
            single_node[0],
            5u|(1u<<8u)|physx_gpu::source_sc_device_island_active_bit
        }};
        witness={};
        producer->enqueue_gpu_pcm_box_contacts(requests,witness);
        producer->enqueue_gpu_dy_island_admission(
            touching,active_nodes,
            physx_gpu::SourceScDeviceIslandSources{2u,0u,0u});
        producer->enqueue_gpu_dy_distance(
            bodies,{},descriptors,{},body_order,active_tasks,
            {},{},{},{},{},managers,{},{},
            active_inputs,active_poses,true,{},true,true,true,active_sleep);
        producer->finish_gpu_dy_distance();
        require(witness[0].packed_counts==0u,
            "Multiple resident tasks joined PCM witnesses before Sc");
        producer->finish_gpu_pcm_box_contacts();
        require(active_tasks[0].error==0u && active_tasks[1].error==0u &&
                active_poses[0].valid==1u && active_poses[1].valid==1u &&
                producer->dy_launch_stats().device_island_indirect_dispatches==1u &&
                std::fabs(active_poses[0].position[0]-
                          (2.f+0.5f*seconds))<0.002f &&
                std::fabs(active_poses[1].position[0]-
                          (10.f+0.75f*seconds))<0.002f,
            "Resident Sc indirect launch omitted an independent Dy task");
        producer->commit_gpu_step();
    }

    // The work allocation has room for two nodes, but Sc admits two
    // responding nodes while the Dy caller provides only one. Runtime
    // validation must fail before any free body is integrated.
    witness={};
    const std::array<physx_gpu::SourceScDeviceIslandEdge,1> bridge{{
        {edge,0u,1u,0xffffffffu,
         physx_gpu::source_sc_device_island_joint_bit|
         physx_gpu::source_sc_device_island_no_response_bit}
    }};
    const std::array<std::uint32_t,2> two_nodes{{
        single_node[0],4u|(1u<<8u)
    }};
    producer->enqueue_gpu_pcm_box_contacts(requests,witness);
    producer->enqueue_gpu_dy_island_admission(
        bridge,two_nodes,physx_gpu::SourceScDeviceIslandSources{2u,0u,0u});
    dispatch();
    producer->finish_gpu_pcm_box_contacts();
    bool rejected=false;
    try {
        producer->finish_gpu_dy_distance();
    }catch(const std::overflow_error& error) {
        const std::string_view message{error.what()};
        rejected=message.find("task 0")!=std::string_view::npos &&
            message.find("flags 16777216")!=std::string_view::npos;
    }
    require(rejected && poses[0].valid==0u,
        "Dy accepted device Sc island counts inconsistent with its numerical tables");
    producer->invalidate_after_rollback();

    // A numerical manifold cannot shorten a resident PCM contact run.
    // The source PCM pair is valid; only Dy's declared Gu row extent
    // understates the number of generated contacts.
    witness={};
    producer->enqueue_gpu_pcm_box_contacts(requests,witness);
    producer->finish_gpu_pcm_box_contacts();
    require(witness[0].status()==0u && witness[0].count()>1u,
        "PCM count regression requires a multi-contact source manifold");
    const auto short_count=witness[0].count()-1u;
    std::vector<float> forces(short_count);
    std::array<native::GpuDyContactPatch,1> contact_patches{{
        {0u,short_count,0u,0u,0.f,0.f,0x80000000u,0u}
    }};
    std::array<native::GpuDyContactManifold,1> contact_managers{{
        {0u,1u,0xffffffffu,0u,0u,0u}
    }};
    std::array<native::GpuDyContactPrepPair,1> contact_prep{};
    contact_prep[0].pcm_pair_index=0u;
    contact_prep[0].pcm_edge=edge;
    contact_prep[0].body0.solver_ordinal=0u;
    contact_prep[0].body0.inverse_mass=1.f;
    contact_prep[0].body0.orientation[3]=1.f;
    contact_prep[0].body1.orientation[3]=1.f;
    contact_prep[0].inv_dt=1.f/seconds;
    contact_prep[0].rigid_contact_bias=0.8f;
    contact_prep[0].seconds=seconds;
    contact_prep[0].max_contact_impulse=
        std::numeric_limits<float>::max();
    const std::array<native::GpuDyDistanceDescriptor,1> contact_desc{{
        {0u,0u,0xffffffffu,0x100u}
    }};
    std::array<native::GpuDyDistanceTask,1> contact_tasks{{
        {0u,1u,0u,1u,0u,1u,4u,1u,0u}
    }};
    body={};
    body[0].inverse_mass=1.f;
    inputs={};
    poses={};
    sleep={};
    auto& input=inputs[0];
    input.active=1u;
    input.source_actor=moving;
    input.source_element=0xffffffffu;
    input.source_inverse_mass=1.f;
    input.position[1]=1.f;
    input.orientation[3]=1.f;
    input.actor_position[1]=1.f;
    input.actor_orientation[3]=1.f;
    input.mass_local_orientation[3]=1.f;
    input.max_linear_speed_squared=100.f;
    input.max_angular_speed_squared=100.f;
    input.wake_counter=0.4f;
    input.seconds=seconds;
    producer->enqueue_gpu_dy_distance(
        body,{},contact_desc,{},ordinals,contact_tasks,
        forces,{},{},{},contact_patches,contact_managers,{},
        contact_prep,inputs,poses,true,{},true,true,true,sleep);
    bool count_rejected=false;
    try {
        producer->finish_gpu_dy_distance();
    }catch(const std::overflow_error&) {
        count_rejected=true;
    }
    if(!count_rejected || (contact_tasks[0].error&65536u)==0u ||
       poses[0].valid!=0u)
        throw std::runtime_error(
            "Dy executed a truncated resident PCM numerical task: rejected=" +
            std::to_string(count_rejected) +
            " task_error=" + std::to_string(contact_tasks[0].error) +
            " integrated=" + std::to_string(poses[0].valid) +
            " source_count=" + std::to_string(witness[0].count()) +
            " prepared_count=" + std::to_string(short_count));
    producer->invalidate_after_rollback();

    // Contact-preparation failure must reach Sc's resident task error
    // before the numerical epoch is committed. Host task scratch is not
    // the producer of that error in device admission.
    witness={};
    body={};
    body[0].inverse_mass=1.f;
    contact_tasks={{{0u,1u,0u,1u,0u,1u,4u,1u,0u}}};
    poses={};
    sleep={};
    producer->enqueue_gpu_pcm_box_contacts(requests,witness);
    producer->enqueue_gpu_dy_island_admission(
        touching,single_node,
        physx_gpu::SourceScDeviceIslandSources{1u,0u,0u});
    producer->enqueue_gpu_dy_distance(
        body,{},contact_desc,{},ordinals,contact_tasks,
        forces,{},{},{},contact_patches,contact_managers,{},
        contact_prep,inputs,poses,true,{},true,true,true,sleep,{},false);
    require(witness[0].packed_counts==0u,
        "Sc contact preparation joined the PCM header before device admission");
    bool device_contact_rejected=false;
    try {
        producer->finish_gpu_dy_distance();
    }catch(const std::overflow_error& error) {
        const std::string_view message{error.what()};
        device_contact_rejected=
            message.find("task 0")!=std::string_view::npos &&
            message.find("flags 65536")!=std::string_view::npos;
    }
    require(device_contact_rejected &&
            producer->dy_launch_stats().device_task_readback_bytes==0u &&
            producer->dy_launch_stats().device_epoch_error_readback_bytes==8u &&
            contact_tasks[0].error==0u &&
            poses[0].valid==0u &&
            witness[0].packed_counts==0u,
        "Resident Sc task missed a compact Dy contact-preparation rejection");
    producer->finish_gpu_pcm_box_contacts();
    producer->invalidate_after_rollback();

    // Sc admits the real physical contact on the same queue while Dy
    // compacts its reserved PCM row capacity from resident Gu geometry.
    constexpr std::uint32_t contact_capacity=5u;
    std::vector<float> capacity_forces(contact_capacity,-17.f);
    std::array<native::GpuDyContactPatch,1> capacity_patches{{
        {0u,contact_capacity,0u,0u,0.f,0.f,0u,0u}
    }};
    std::array<native::GpuDyContactManifold,1> capacity_managers{{
        {0u,1u,0xffffffffu,0u,0u,0u}
    }};
    body={};
    body[0].inverse_mass=1.f;
    contact_tasks={{{0u,1u,0u,1u,0u,1u,4u,1u,0u}}};
    poses={};
    sleep={};
    witness={};
    producer->enqueue_gpu_pcm_box_contacts(requests,witness);
    producer->enqueue_gpu_dy_island_admission(
        touching,single_node,
        physx_gpu::SourceScDeviceIslandSources{1u,0u,0u});
    producer->enqueue_gpu_dy_distance(
        body,{},contact_desc,{},ordinals,contact_tasks,
        capacity_forces,{},{},{},capacity_patches,capacity_managers,{},
        contact_prep,inputs,poses,true,{},true,true,true,sleep);
    require(witness[0].packed_counts==0u,
        "Sc contact capacity admission joined the GPU witness");
    producer->finish_gpu_dy_distance();
    require(witness[0].packed_counts==0u &&
            contact_tasks[0].error==0u && poses[0].valid==1u &&
            capacity_patches[0].contact_count>0u &&
            capacity_patches[0].contact_count<contact_capacity &&
            capacity_patches[0].order_offset==0u &&
            capacity_forces[0]!=-17.f &&
            capacity_forces[contact_capacity-1u]==-17.f &&
            producer->dy_launch_stats().device_island_indirect_dispatches==1u,
        "Device Sc PCM contact extent failed before witness publication");
    producer->finish_gpu_pcm_box_contacts();
    require(witness[0].status()==0u && witness[0].count()>0u &&
            witness[0].count()==capacity_patches[0].contact_count,
        "GPU PCM numerical extent differs from the published witness");
    producer->commit_gpu_step();

    // Device-authored PCM extents cannot be omitted or replaced by stale
    // counts. Both failures reject before numerical integration.
    for(const std::uint32_t bad_extent:{0x80000000u,0u}) {
        witness={};
        capacity_patches[0]={0u,contact_capacity,0u,0u,0.f,0.f,
                             0x80000000u,0u};
        std::fill(capacity_forces.begin(),capacity_forces.end(),-17.f);
        body={};
        body[0].inverse_mass=1.f;
        contact_tasks={{{0u,1u,0u,1u,0u,1u,4u,1u,0u}}};
        poses={};
        sleep={};
        producer->enqueue_gpu_pcm_box_contacts(requests,witness);
        producer->enqueue_gpu_dy_island_admission(
            touching,single_node,
            physx_gpu::SourceScDeviceIslandSources{1u,0u,0u});
        physx_gpu::SourceScDeviceIslandFixture::overwrite_extent(
            *producer,0u,bad_extent);
        const auto injected_extent=
            physx_gpu::SourceScDeviceIslandFixture::extent(*producer,0u);
        require(injected_extent==bad_extent,
            "Sc extent injection did not reach its resident numerical source");
        producer->enqueue_gpu_dy_distance(
            body,{},contact_desc,{},ordinals,contact_tasks,
            capacity_forces,{},{},{},capacity_patches,capacity_managers,{},
            contact_prep,inputs,poses,true,{},true,true,true,sleep);
        bool extent_rejected=false;
        try {
            producer->finish_gpu_dy_distance();
        }catch(const std::overflow_error&) {
            extent_rejected=true;
        }
        if(!(extent_rejected &&
             (contact_tasks[0].error&65536u)!=0u &&
             poses[0].valid==0u &&
             witness[0].packed_counts==0u))
            throw std::runtime_error(
                "Dy accepted a contact count inconsistent with resident Sc admission"
                " rejected="+std::to_string(extent_rejected)+
                " flags="+std::to_string(contact_tasks[0].error)+
                " pose="+std::to_string(poses[0].valid)+
                " witness="+std::to_string(witness[0].packed_counts)+
                " extent="+std::to_string(injected_extent));
        producer->finish_gpu_pcm_box_contacts();
        producer->invalidate_after_rollback();
    }

    // A valid cached anchor with an incompatible local normal must be
    // replaced using the current resident Gu contact geometry.
    std::array<native::GpuDyFrictionAnchorInput,2> cached_anchors{};
    std::array<native::GpuDyFrictionAnchorImpulse,2> cached_impulses{};
    std::array<native::GpuDyContactPatch,1> cached_patches{{
        {0u,contact_capacity,1u,0xa0000000u,0.5f,0.5f,
         0x80000000u,0u}
    }};
    // Octahedral (0,0) encodes local +Z, orthogonal to this pair's
    // actual X-facing PCM contact normal.
    body={};
    body[0].inverse_mass=1.f;
    contact_tasks={{{0u,1u,0u,1u,0u,1u,4u,1u,0u}}};
    poses={};
    sleep={};
    witness={};
    producer->enqueue_gpu_pcm_box_contacts(requests,witness);
    producer->enqueue_gpu_dy_distance(
        body,{},contact_desc,{},ordinals,contact_tasks,
        capacity_forces,{},{},cached_anchors,cached_patches,
        capacity_managers,{},contact_prep,inputs,poses,true,
        cached_impulses,true,true,true,sleep);
    producer->finish_gpu_dy_distance();
    require(contact_tasks[0].error==0u && poses[0].valid==1u &&
            (cached_patches[0].reserved&0x200u)!=0u &&
            (cached_patches[0].reserved&native::gpu_dy_pcm_history_owned_report)!=0u &&
            cached_patches[0].anchor_count>0u,
        "GPU PCM friction retained a cached normal from another face");
    producer->finish_gpu_pcm_box_contacts();
    require(witness[0].status()==0u && witness[0].count()>0u,
        "GPU PCM normal revalidation lost its source manifold");
    producer->commit_gpu_step();

    const auto solve_resident_history=[&](bool retain,bool accept=true,
            bool probe=false,bool fresh=false) {
        cached_patches[0]={0u,contact_capacity,0u,
            0x80000000u|native::gpu_dy_pcm_resident_history|
                (probe?native::gpu_dy_pcm_probe_history:0u),
            0.5f,0.5f,0x80000000u,0u};
        body={};
        body[0].inverse_mass=1.f;
        contact_tasks={{{0u,1u,0u,1u,0u,1u,4u,1u,0u}}};
        poses={};
        sleep={};
        witness={};
        auto current=requests;
        if(fresh) {
            current[0].reset_cache=true;
            current[0].previously_touching=false;
        }
        producer->enqueue_gpu_pcm_box_contacts(current,witness);
        producer->enqueue_gpu_dy_distance(
            body,{},contact_desc,{},ordinals,contact_tasks,
            capacity_forces,{},{},cached_anchors,cached_patches,
            capacity_managers,{},contact_prep,inputs,poses,true,
            cached_impulses,true,true,true,sleep);
        producer->finish_gpu_dy_distance();
        const auto report=cached_patches[0].reserved;
        require(contact_tasks[0].error==0u && poses[0].valid==1u &&
                cached_patches[0].anchor_count>0u &&
                (report&native::gpu_dy_pcm_history_owned_report)!=0u &&
                ((report&native::gpu_dy_pcm_history_retained_report)!=0u)==retain &&
                ((report&0x200u)!=0u)==(!retain && !fresh) &&
                producer->dy_launch_stats().device_friction_history_sources==1u &&
                producer->dy_friction_anchor_upload_bytes()==0u,
            "Resident PCM did not independently correlate its committed friction history");
        producer->finish_gpu_pcm_box_contacts();
        require(witness[0].status()==0u && witness[0].count()>0u &&
                (!fresh || witness[0].touch_transition()==native::GpuPcmTouchTransition::Found),
            "Resident friction correlation changed Gu touch ownership");
        if(accept)producer->commit_gpu_step();
        else producer->invalidate_after_rollback();
    };
    solve_resident_history(true);
    solve_resident_history(true,true,true);
    solve_resident_history(false,true,true,true);
    solve_resident_history(true,true,true);
    contact_prep[0].body1.position[0]=0.1f;
    solve_resident_history(false,false);
    solve_resident_history(false,false);
    contact_prep[0].body1.position[0]=0.f;
    solve_resident_history(true);
    contact_prep[0].body1.position[0]=0.1f;
    solve_resident_history(false);
    contact_prep[0].body1.orientation[2]=0.70710678f;
    contact_prep[0].body1.orientation[3]=0.70710678f;
    solve_resident_history(false);
    contact_prep[0].body1.position[0]=0.f;
    contact_prep[0].body1.orientation[2]=0.f;
    contact_prep[0].body1.orientation[3]=1.f;

    // A candidate PCM manager can have zero current-frame contacts.
    // Its reserved numerical rows and old friction anchors must not
    // become a solver response or force a host witness join.
    const std::array<native::GpuPcmBoxPair,1> empty_request{{
        {independent,separated,empty_edge,false}
    }};
    std::array<native::GpuDyContactPatch,1> empty_patches{{
        {0u,contact_capacity,1u,0x80000000u,0.5f,0.5f,
         0x80000000u,0u}
    }};
    contact_prep[0].pcm_edge=empty_edge;
    inputs[0].source_actor=independent;
    inputs[0].position[0]=8.f;
    inputs[0].actor_position[0]=8.f;
    std::fill(capacity_forces.begin(),capacity_forces.end(),0.f);
    body={};
    body[0].inverse_mass=1.f;
    contact_tasks={{{0u,1u,0u,1u,0u,1u,4u,1u,0u}}};
    poses={};
    sleep={};
    witness={};
    producer->enqueue_gpu_pcm_box_contacts(empty_request,witness);
    std::array<native::GpuDyRetainedFrictionCandidate,2> unused_history{};
    for(auto& record:unused_history)record.anchor_count=1u;
    producer->enqueue_gpu_dy_distance(
        body,{},contact_desc,{},ordinals,contact_tasks,
        capacity_forces,{},{},cached_anchors,empty_patches,
        capacity_managers,{},contact_prep,inputs,poses,true,
        cached_impulses,true,true,true,sleep,{},true,false,{},unused_history);
    require(witness[0].packed_counts==0u &&
            producer->dy_launch_stats().retained_friction_source_bytes==0u,
        "Non-touching PCM candidate transferred unused retained friction");
    producer->finish_gpu_dy_distance();
    require(witness[0].packed_counts==0u &&
            contact_tasks[0].error==0u && poses[0].valid==1u &&
            empty_patches[0].anchor_count==0u &&
            std::all_of(capacity_forces.begin(),capacity_forces.end(),
                        [](float impulse){return impulse==0.f;}),
        "Empty resident PCM contact run applied stale numerical response");
    producer->finish_gpu_pcm_box_contacts();
    require(witness[0].status()==0u && witness[0].count()==0u,
        "Separated broadphase candidate unexpectedly produced PCM contacts");
    producer->commit_gpu_step();

    // Device admission retains the awake body's unconstrained
    // integration while excluding the non-touching contact response.
    // Unused host contact and friction outputs remain unpublished.
    const std::array<physx_gpu::SourceScDeviceIslandEdge,1> no_touch_edge{{
        {empty_edge,0u,0xffffffffu,0u,0u}
    }};
    const std::array<std::uint32_t,1> no_touch_node{{
        4u|(1u<<8u)|physx_gpu::source_sc_device_island_active_bit
    }};
    std::fill(capacity_forces.begin(),capacity_forces.end(),-17.f);
    empty_patches[0]={0u,contact_capacity,1u,0x80000000u,
                      0.5f,0.5f,0x80000000u,0u};
    body={};
    body[0].inverse_mass=1.f;
    contact_tasks={{{0u,1u,0u,1u,0u,1u,4u,1u,0u}}};
    poses={};
    sleep={};
    witness={};
    producer->enqueue_gpu_pcm_box_contacts(empty_request,witness);
    producer->enqueue_gpu_dy_island_admission(
        no_touch_edge,no_touch_node,
        physx_gpu::SourceScDeviceIslandSources{1u,0u,0u});
    producer->enqueue_gpu_dy_distance(
        body,{},contact_desc,{},ordinals,contact_tasks,
        capacity_forces,{},{},cached_anchors,empty_patches,
        capacity_managers,{},contact_prep,inputs,poses,true,
        cached_impulses,true,true,true,sleep);
    producer->finish_gpu_dy_distance();
    const bool witness_unjoined=witness[0].packed_counts==0u;
    const auto schedule=producer->dy_launch_stats();
    const bool forces_unchanged=std::all_of(
        capacity_forces.begin(),capacity_forces.end(),
        [](float impulse){return impulse==-17.f;});
    producer->finish_gpu_pcm_box_contacts();
    if(!witness_unjoined || schedule.device_admitted_tasks!=1u ||
       schedule.device_admitted_bodies!=1u ||
       schedule.device_admitted_descriptors!=0u ||
       contact_tasks[0].error!=0u || poses[0].valid!=1u ||
       std::fabs(poses[0].position[0]-8.f)>0.005f ||
       empty_patches[0].anchor_count!=1u || !forces_unchanged ||
       witness[0].status()!=0u || witness[0].count()!=0u) {
        const auto graph=physx_gpu::SourceScDeviceIslandFixture::read(*producer);
        const auto touch=physx_gpu::SourceScDeviceIslandFixture::touch(
            *producer,empty_edge);
        throw std::runtime_error(
            "Non-touching Sc response admission failed: tasks=" +
            std::to_string(schedule.device_admitted_tasks) +
            " bodies=" + std::to_string(schedule.device_admitted_bodies) +
            " descriptors=" + std::to_string(schedule.device_admitted_descriptors) +
            " task_error=" + std::to_string(contact_tasks[0].error) +
            " pose_valid=" + std::to_string(poses[0].valid) +
            " position_x=" + std::to_string(poses[0].position[0]) +
            " anchors=" + std::to_string(empty_patches[0].anchor_count) +
            " forces_unchanged=" + std::to_string(forces_unchanged) +
            " witness_unjoined=" + std::to_string(witness_unjoined) +
            " witness_status=" + std::to_string(witness[0].status()) +
            " witness_count=" + std::to_string(witness[0].count()) +
            " graph_errors=" + std::to_string(graph.errors) +
            " graph_tasks=" + std::to_string(graph.runnable_components) +
            " graph_descriptors=" + std::to_string(graph.admitted_edges) +
            " touch=" + std::to_string(touch[0]) + "/" +
            std::to_string(touch[1]));
    }
    producer->commit_gpu_step();

    // A touching manager and a non-touching candidate share one resident
    // task epoch. Only the touching source response owns host writeback.
    const std::array<native::GpuPcmBoxPair,2> mixed_requests{{
        requests[0],empty_request[0]
    }};
    std::array<native::GpuPcmBoxResult,2> mixed_witness{};
    std::array<native::GpuDyDistanceBody,2> mixed_bodies{};
    for(auto& item:mixed_bodies)item.inverse_mass=1.f;
    const std::array<native::GpuDyDistanceDescriptor,2> mixed_desc{{
        {0u,0u,0xffffffffu,0x100u},
        {1u,1u,0xffffffffu,0x100u}
    }};
    const std::array<std::uint32_t,2> mixed_ordinals{{0u,1u}};
    std::array<native::GpuDyDistanceTask,2> mixed_tasks{{
        {0u,1u,0u,1u,0u,1u,4u,1u,0u},
        {1u,2u,1u,2u,1u,2u,4u,1u,0u}
    }};
    std::array<native::GpuDyContactManifold,2> mixed_managers{{
        {0u,1u,0xffffffffu,0u,0u,0u},
        {1u,1u,0xffffffffu,0u,1u,contact_capacity}
    }};
    std::array<native::GpuDyContactPatch,2> mixed_patches{{
        {0u,contact_capacity,0u,0x80000000u,0.f,0.f,
         0u,0u},
        {4u,contact_capacity,1u,0x80000000u,0.5f,0.5f,
         0u,0u}
    }};
    std::array<native::GpuDyContactPrepPair,2> mixed_prep{{
        contact_prep[0],contact_prep[0]
    }};
    mixed_prep[0].pcm_edge=edge;
    mixed_prep[1].pcm_pair_index=1u;
    mixed_prep[1].pcm_edge=empty_edge;
    mixed_prep[1].body0.solver_ordinal=1u;
    std::array<native::GpuDyBodyIntegrationInput,2> mixed_inputs{{
        inputs[0],inputs[0]
    }};
    mixed_inputs[0].source_actor=moving;
    mixed_inputs[0].position[0]=0.f;
    mixed_inputs[0].actor_position[0]=0.f;
    mixed_inputs[1].source_actor=independent;
    mixed_inputs[1].position[0]=8.f;
    mixed_inputs[1].actor_position[0]=8.f;
    std::array<native::GpuDyIntegratedPose,2> mixed_poses{};
    std::array<native::GpuDySleepState,2> mixed_sleep{};
    std::array<native::GpuDyFrictionAnchorInput,4> mixed_anchors{};
    std::array<native::GpuDyFrictionAnchorImpulse,4> mixed_impulses{};
    std::copy(cached_anchors.begin(),cached_anchors.end(),mixed_anchors.begin()+2u);
    std::vector<float> mixed_forces(2u*contact_capacity,-17.f);
    const std::array<physx_gpu::SourceScDeviceIslandEdge,2> mixed_edges{{
        {edge,0u,0xffffffffu,0u,0u},
        {empty_edge,1u,0xffffffffu,1u,0u}
    }};
    const std::array<std::uint32_t,2> mixed_nodes{{
        no_touch_node[0],no_touch_node[0]
    }};
    producer->enqueue_gpu_pcm_box_contacts(mixed_requests,mixed_witness);
    producer->enqueue_gpu_dy_island_admission(
        mixed_edges,mixed_nodes,
        physx_gpu::SourceScDeviceIslandSources{2u,0u,0u});
    producer->enqueue_gpu_dy_distance(
        mixed_bodies,{},mixed_desc,{},mixed_ordinals,mixed_tasks,
        mixed_forces,{},{},mixed_anchors,mixed_patches,mixed_managers,{},
        mixed_prep,mixed_inputs,mixed_poses,true,mixed_impulses,
        true,true,true,mixed_sleep);
    producer->finish_gpu_dy_distance();
    const auto mixed_schedule=producer->dy_launch_stats();
    const auto admitted=producer->gpu_dy_admitted_response_tokens();
    const bool published_touch=std::any_of(
        mixed_forces.begin(),mixed_forces.begin()+contact_capacity,
        [](float impulse){return impulse!=-17.f;});
    const bool retained_untouched=std::all_of(
        mixed_forces.begin()+contact_capacity,mixed_forces.end(),
        [](float impulse){return impulse==-17.f;});
    require(mixed_witness[0].packed_counts==0u &&
            mixed_witness[1].packed_counts==0u &&
            mixed_schedule.device_admitted_tasks==2u &&
            mixed_schedule.device_admitted_bodies==2u &&
            mixed_schedule.device_admitted_descriptors==1u &&
            admitted.size()==1u && admitted[0]==0xc0000000u &&
            mixed_tasks[0].error==0u && mixed_tasks[1].error==0u &&
            mixed_poses[0].valid==1u && mixed_poses[1].valid==1u &&
            published_touch && retained_untouched &&
            mixed_patches[0].contact_count>0u &&
            mixed_patches[0].contact_count<contact_capacity &&
            mixed_patches[0].order_offset==0u &&
            mixed_patches[1].order_offset==0u &&
            mixed_patches[1].contact_count==contact_capacity &&
            std::all_of(
                mixed_forces.begin()+mixed_patches[0].contact_count,
                mixed_forces.begin()+contact_capacity,
                [](float impulse){return impulse==-17.f;}) &&
            mixed_patches[1].anchor_count==1u,
        "GPU Sc mixed PCM epoch published unadmitted numerical output");
    producer->finish_gpu_pcm_box_contacts();
    require(mixed_witness[0].status()==0u &&
            mixed_witness[0].count()==mixed_patches[0].contact_count &&
            mixed_witness[1].status()==0u &&
            mixed_witness[1].count()==0u,
        "GPU Sc mixed PCM epoch lost source touch classification");
    producer->commit_gpu_step();

    // Invalid joint numerics can arise after valid source preparation.
    // They must not integrate a body before the rejected task is reported.
    const std::array<native::GpuPcmBoxPair,0> no_pcm_pairs{};
    std::array<native::GpuPcmBoxResult,0> no_pcm_results{};
    producer->enqueue_gpu_pcm_box_contacts(no_pcm_pairs,no_pcm_results);
    std::array<native::GpuDyJointRow,1> bad_joint{};
    bad_joint[0].axis[0]=1.f;
    bad_joint[0].inverse_mass_a=1.f;
    bad_joint[0].velocity_multiplier=1.f;
    bad_joint[0].constant=0.5f;
    bad_joint[0].unbiased_constant=0.5f;
    const std::array<native::GpuDyDistanceDescriptor,1> joint_desc{{
        {0u,0u,0xffffffffu,0x101u}
    }};
    std::array<native::GpuDyDistanceTask,1> joint_tasks{{
        {0u,1u,0u,1u,0u,1u,4u,1u,0u}
    }};
    body={};
    body[0].inverse_mass=1.f;
    inputs={};
    poses={};
    inputs[0].active=1u;
    inputs[0].source_actor=moving;
    inputs[0].source_element=0xffffffffu;
    inputs[0].source_inverse_mass=1.f;
    inputs[0].position[1]=1.f;
    inputs[0].orientation[3]=1.f;
    inputs[0].actor_position[1]=1.f;
    inputs[0].actor_orientation[3]=1.f;
    inputs[0].mass_local_orientation[3]=1.f;
    inputs[0].max_linear_speed_squared=100.f;
    inputs[0].max_angular_speed_squared=100.f;
    inputs[0].wake_counter=0.4f;
    inputs[0].seconds=seconds;
    producer->enqueue_gpu_dy_distance(
        body,bad_joint,joint_desc,{},ordinals,joint_tasks,
        {},{},{},{},{},{},{},{},inputs,poses,true);
    producer->finish_gpu_dy_distance();
    if(joint_tasks[0].error!=0u || poses[0].valid!=1u ||
       !(poses[0].position[0]>0.002f))
        throw std::runtime_error(
            "Valid GPU Dy joint did not produce numerical response: error=" +
            std::to_string(joint_tasks[0].error) +
            " integrated=" + std::to_string(poses[0].valid) +
            " position_x=" + std::to_string(poses[0].position[0]));
    producer->commit_gpu_step();

    // Joint geometry and impulse coefficients must refresh each epoch.
    bad_joint[0].constant=-0.5f;
    bad_joint[0].unbiased_constant=-0.5f;
    body={};
    body[0].inverse_mass=1.f;
    poses={};
    producer->enqueue_gpu_pcm_box_contacts(no_pcm_pairs,no_pcm_results);
    producer->enqueue_gpu_dy_distance(
        body,bad_joint,joint_desc,{},ordinals,joint_tasks,
        {},{},{},{},{},{},{},{},inputs,poses,true);
    producer->finish_gpu_dy_distance();
    if(joint_tasks[0].error!=0u || poses[0].valid!=1u ||
       !(poses[0].position[0]<-0.002f))
        throw std::runtime_error(
            "GPU Dy reused a stale joint coefficient: error=" +
            std::to_string(joint_tasks[0].error) +
            " integrated=" + std::to_string(poses[0].valid) +
            " position_x=" + std::to_string(poses[0].position[0]));
    producer->commit_gpu_step();

    // A completed solve without this edge invalidates its numerical history.
    contact_prep[0].pcm_edge=edge;
    cached_patches[0]={0u,contact_capacity,0u,
        0x80000000u|native::gpu_dy_pcm_resident_history,
        0.5f,0.5f,0x80000000u,0u};
    body={};
    body[0].inverse_mass=1.f;
    contact_tasks={{{0u,1u,0u,1u,0u,1u,4u,1u,0u}}};
    poses={};
    sleep={};
    witness={};
    producer->enqueue_gpu_pcm_box_contacts(requests,witness);
    producer->enqueue_gpu_dy_distance(
        body,{},contact_desc,{},ordinals,contact_tasks,
        capacity_forces,{},{},cached_anchors,cached_patches,
        capacity_managers,{},contact_prep,inputs,poses,true,
        cached_impulses,true,true,true,sleep);
    bool stale_history_rejected=false;
    try {
        producer->finish_gpu_dy_distance();
    }catch(const std::overflow_error&) {
        stale_history_rejected=true;
    }
    require(stale_history_rejected && (contact_tasks[0].error&262144u)!=0u &&
            poses[0].valid==0u,
        "Resident Dy accepted a friction record from an obsolete solve epoch");
    producer->finish_gpu_pcm_box_contacts();
    producer->invalidate_after_rollback();

    bad_joint[0].constant=std::numeric_limits<float>::quiet_NaN();
    body={};
    body[0].inverse_mass=1.f;
    joint_tasks[0].error=0u;
    poses={};
    producer->enqueue_gpu_pcm_box_contacts(no_pcm_pairs,no_pcm_results);
    producer->enqueue_gpu_dy_distance(
        body,bad_joint,joint_desc,{},ordinals,joint_tasks,
        {},{},{},{},{},{},{},{},inputs,poses,true);
    bool numerical_rejected=false;
    std::string rejection_reason;
    try {
        producer->finish_gpu_dy_distance();
    }catch(const std::overflow_error& error) {
        numerical_rejected=true;
        rejection_reason=error.what();
    }
    if(!numerical_rejected || (joint_tasks[0].error&2u)==0u ||
       poses[0].valid!=0u)
        throw std::runtime_error(
            "GPU Dy numerical joint rejection failed: rejected=" +
            std::to_string(numerical_rejected) +
            " task_error=" + std::to_string(joint_tasks[0].error) +
            " integrated=" + std::to_string(poses[0].valid) +
            " position_x=" + std::to_string(poses[0].position[0]) +
            " reason=" + rejection_reason);
    producer->invalidate_after_rollback();
}

// GPU PCM and independently generated CPU Gu share one numerical epoch.
void verify_mixed_pre_witness_numerical(
    fyzz::compute::Backend backend,const char* sap,const char* pcm,
    const char* dy_shader) {
    using namespace fyzz;
    auto shader=load_native_gpu_dy_shaders(backend,dy_shader);
    native::Scene scene;
    auto owner=std::make_unique<
        physx_gpu::SourceScOwnedGpuBroadphaseNative>(
            backend,load_native_gpu_sap_shaders(backend,sap),128u,128u,
            std::nullopt,load_native_gpu_pcm_shaders(backend,pcm),
            std::move(shader));
    auto* producer=owner.get();
    scene.set_gpu_broadphase(std::move(owner));
    const auto box=scene.add_dynamic_box(
        {0.5f,0.5f,0.5f},{0.f,1.f,0.f},1.f);
    const auto box_static=scene.add_static_box(
        {0.5f,0.5f,0.5f},{0.8f,1.f,0.f});
    const auto sphere=scene.add_dynamic_sphere(
        0.5f,{20.7f,2.f,0.f},1.f);
    const auto sphere_static=scene.add_static_sphere(
        0.5f,{20.f,2.f,0.f});
    scene.advance_collision(true);
    const auto box_edge=scene.contact_edge_index({box,box_static});
    const auto sphere_edge=scene.contact_edge_index({sphere,sphere_static});
    require(box_edge!=0xffffffffu && sphere_edge!=0xffffffffu &&
            box_edge!=sphere_edge,
        "Mixed numerical sources require distinct live Sc managers");

    constexpr float dt=1.f/120.f;
    constexpr std::uint32_t box_capacity=4u;
    constexpr std::uint32_t sphere_capacity=1u;
    const std::array<native::GpuPcmBoxPair,1> sources{{
        {box,box_static,box_edge,false}
    }};
    const std::array<physx_gpu::SourceScDeviceIslandEdge,2> edges{{
        {box_edge,0u,0xffffffffu,0u,0u},
        {sphere_edge,1u,0xffffffffu,1u,0u}
    }};
    const std::array<std::uint32_t,2> nodes{{
        4u|(1u<<8u)|physx_gpu::source_sc_device_island_active_bit,
        4u|(1u<<8u)|physx_gpu::source_sc_device_island_active_bit
    }};
    const std::array<native::GpuDyDistanceDescriptor,2> descriptors{{
        {0u,0u,0xffffffffu,0x100u},
        {1u,1u,0xffffffffu,0x100u}
    }};
    const std::array<std::uint32_t,2> ordinals{{0u,1u}};
    std::array<native::GpuDyDistanceTask,2> tasks{};
    std::array<native::GpuDyDistanceBody,2> bodies{};
    std::array<native::GpuDyContactManifold,2> managers{{
        {0u,1u,0xffffffffu,0u,0u,0u},
        {1u,1u,box_capacity,sphere_capacity,1u,box_capacity}
    }};
    std::array<native::GpuDyContactPrepPair,2> preparation{};
    for(std::uint32_t i=0u;i<preparation.size();++i) {
        auto& pair=preparation[i];
        if(i==0u) {
            pair.pcm_pair_index=0u;
            pair.pcm_edge=box_edge;
        }else pair.cpu_gu_offset=0u;
        pair.source_body0=i?sphere:box;
        pair.source_body1=i?sphere_static:box_static;
        pair.body0.solver_ordinal=i;
        pair.body0.inverse_mass=1.f;
        pair.body0.orientation[3]=1.f;
        pair.body1.orientation[3]=1.f;
        pair.body1.position[0]=i?20.f:0.8f;
        pair.body1.position[1]=i?2.f:1.f;
        pair.inv_dt=1.f/dt;
        pair.seconds=dt;
        pair.rigid_contact_bias=0.8f;
        pair.max_penetration_bias=-1.0e32f;
        pair.bounce_threshold=-2.f;
        pair.max_contact_impulse=std::numeric_limits<float>::max();
    }
    std::array<native::GpuDyBodyIntegrationInput,2> inputs{};
    for(std::size_t i=0u;i<inputs.size();++i) {
        auto& in=inputs[i];
        in.active=1u;
        in.source_actor=i?sphere:box;
        in.source_element=0xffffffffu;
        in.source_inverse_mass=1.f;
        in.position[0]=i?20.7f:0.f;
        in.position[1]=i?2.f:1.f;
        in.actor_position[0]=in.position[0];
        in.actor_position[1]=in.position[1];
        in.orientation[3]=1.f;
        in.actor_orientation[3]=1.f;
        in.mass_local_orientation[3]=1.f;
        in.max_linear_speed_squared=100.f;
        in.max_angular_speed_squared=100.f;
        in.wake_counter=0.4f;
        in.seconds=dt;
    }
    std::array<native::GpuDyIntegratedPose,2> poses{};
    std::array<native::GpuDySleepState,2> sleep{};
    std::array<native::GpuDyFrictionAnchorInput,4> anchors{};
    std::array<native::GpuDyFrictionAnchorImpulse,4> impulses{};
    std::array<native::GpuDyContactPatch,2> patches{{
        {0u,box_capacity,0u,0x80000000u,0.5f,0.5f,0u,0u},
        {4u,sphere_capacity,0u,0u,0.5f,0.5f,0u,0u}
    }};
    std::array<float,box_capacity+sphere_capacity> forces{};
    forces.fill(-17.f);
    std::array<native::GpuPcmBoxResult,1> witness{};
    producer->enqueue_gpu_pcm_box_contacts(
        sources,witness,sphere_edge+1u);
    std::array<native::ContactPoint,1> point{};
    const auto count=native::source_pcm_sphere_sphere(
        {20.7f,2.f,0.f},0.5f,{20.f,2.f,0.f},0.5f,0.04f,point);
    require(count==1u,"Mixed numerical CPU Gu fixture has no contact");
    const std::array<native::GpuGuTouchRecord,1> touch{{
        {sphere_edge,0x20000u|(count<<8u)|1u}
    }};
    producer->enqueue_cpu_gu_touch_history(touch);
    std::array<native::GpuDyGuContactInput,1> gu{};
    gu[0].normal[0]=point[0].normal.x;
    gu[0].normal[1]=point[0].normal.y;
    gu[0].normal[2]=point[0].normal.z;
    gu[0].position[0]=point[0].position.x;
    gu[0].position[1]=point[0].position.y;
    gu[0].position[2]=point[0].position.z;
    gu[0].separation=point[0].separation;
    const std::array<std::uint32_t,1> order{{box_capacity}};
    producer->enqueue_gpu_dy_island_admission(
        edges,nodes,physx_gpu::SourceScDeviceIslandSources{2u,0u,0u});
    producer->enqueue_gpu_dy_distance(
        bodies,{},descriptors,{},ordinals,tasks,forces,gu,{},anchors,
        patches,managers,order,preparation,inputs,poses,true,
        impulses,true,true,true,sleep,{},false,true);
    require(witness[0].packed_counts==0u &&
            producer->has_queued_gpu_dy_distance() &&
            producer->dy_launch_stats().device_island_indirect_dispatches==1u,
        "Mixed Sc numerical submission joined GPU PCM witnesses");
    producer->finish_gpu_dy_distance();
    const auto stats=producer->dy_launch_stats();
    const bool box_force=std::any_of(
        forces.begin(),forces.begin()+box_capacity,
        [](float f){return f!=-17.f;});
    require(witness[0].packed_counts==0u &&
            stats.device_admitted_tasks==2u &&
            stats.device_admitted_bodies==2u &&
            stats.device_admitted_descriptors==2u &&
            stats.device_task_readback_bytes==0u &&
            stats.device_epoch_error_readback_bytes==8u &&
            poses[0].valid==1u && poses[1].valid==1u &&
            box_force && forces[box_capacity]!=-17.f &&
            patches[0].contact_count>0u &&
            patches[0].contact_count<=box_capacity &&
            patches[1].contact_count==sphere_capacity &&
            producer->dy_cpu_gu_geometry_bytes()==sizeof(gu),
        "Mixed CPU Gu/GPU PCM did not solve from resident witnesses");
    producer->finish_gpu_pcm_box_contacts();
    require(witness[0].edge==box_edge &&
            witness[0].status()==0u &&
            witness[0].count()==patches[0].contact_count &&
            producer->pcm_early_gu_touch_bytes()==sizeof(touch) &&
            producer->pcm_host_contact_upload_bytes()==0u,
        "Mixed GPU PCM numerical completion changed source contact identity");
    producer->commit_gpu_step();
}

// A coupled contact island compacts working rows without changing their
// source-indexed force destinations.
void verify_device_sc_dy_compact_contact_ranges(
    fyzz::compute::Backend backend,const char* sap,const char* pcm,
    const char* dy_shader,bool reverse_source=false) {
    using namespace fyzz;
    auto shader=load_native_gpu_dy_shaders(backend,dy_shader);
    native::Scene scene;
    auto owner=std::make_unique<physx_gpu::SourceScOwnedGpuBroadphaseNative>(
        backend,load_native_gpu_sap_shaders(backend,sap),128u,128u,
        std::nullopt,load_native_gpu_pcm_shaders(backend,pcm),
        std::move(shader));
    auto* producer=owner.get();
    scene.set_gpu_broadphase(std::move(owner));
    const auto moving=scene.add_dynamic_box(
        {0.5f,0.5f,0.5f},{0.f,1.f,0.f},1.f);
    const auto left=scene.add_static_box(
        {0.5f,0.5f,0.5f},{-0.8f,1.f,0.f});
    const auto right=scene.add_static_box(
        {0.5f,0.5f,0.5f},{0.8f,1.f,0.f});
    scene.advance_collision(true);
    const auto edge0=scene.contact_edge_index({moving,left});
    const auto edge1=scene.contact_edge_index({moving,right});
    require(edge0!=0xffffffffu && edge1!=0xffffffffu &&
            edge0!=edge1,
        "Coupled PCM compaction requires two live contact edges");
    constexpr std::uint32_t capacity=5u;
    constexpr float seconds=1.f/120.f;
    // Witness order, preparation slots and explicit patch ownership
    // are independent of the force reservation order.
    const std::array<native::GpuPcmBoxPair,2> requests{{
        {moving,right,edge1,false},{moving,left,edge0,false}
    }};
    std::array<native::GpuPcmBoxResult,2> witness{};
    const std::array<physx_gpu::SourceScDeviceIslandEdge,2> edges{{
        {edge0,0u,0xffffffffu,0u,0u},
        {edge1,0u,0xffffffffu,1u,0u}
    }};
    const std::array<std::uint32_t,1> nodes{{
        4u|(1u<<8u)|physx_gpu::source_sc_device_island_active_bit
    }};
    std::array<native::GpuDyDistanceBody,1> bodies{};
    bodies[0].inverse_mass=1.f;
    const std::array<native::GpuDyDistanceDescriptor,2> descriptors{{
        {0u,0u,0xffffffffu,0x100u},
        {1u,0u,0xffffffffu,0x100u}
    }};
    const std::array<std::uint32_t,1> ordinals{{0u}};
    std::array<native::GpuDyDistanceTask,1> tasks{{
        {0u,2u,0u,2u,0u,1u,4u,1u,0u}
    }};
    std::array<native::GpuDyContactPatch,2> patches{{
        {0u,capacity,0u,0x80000000u,0.5f,0.5f,0u,0u},
        {4u,capacity,0u,0x80000000u,0.5f,0.5f,0u,0u}
    }};
    const std::array<native::GpuDyContactManifold,2> managers{{
        {0u,1u,0xffffffffu,0u,reverse_source?1u:0u,reverse_source?capacity:0u},
        {1u,1u,0xffffffffu,0u,reverse_source?0u:1u,reverse_source?0u:capacity}
    }};
    std::array<native::GpuDyContactPrepPair,2> preparation{};
    for(std::uint32_t i=0u;i<preparation.size();++i) {
        auto& pair=preparation[i];
        pair.pcm_pair_index=i;
        pair.pcm_edge=i?edge1:edge0;
        pair.body0.solver_ordinal=0u;
        pair.body0.inverse_mass=1.f;
        pair.body0.orientation[3]=1.f;
        pair.body1.orientation[3]=1.f;
        pair.inv_dt=1.f/seconds;
        pair.rigid_contact_bias=0.8f;
        pair.seconds=seconds;
        pair.max_contact_impulse=std::numeric_limits<float>::max();
    }
    if(reverse_source)std::swap(preparation[0],preparation[1]);
    std::array<native::GpuDyBodyIntegrationInput,1> input{};
    input[0].active=1u;
    input[0].source_actor=moving;
    input[0].source_element=0xffffffffu;
    input[0].source_inverse_mass=1.f;
    input[0].position[1]=1.f;
    input[0].actor_position[1]=1.f;
    input[0].orientation[3]=1.f;
    input[0].actor_orientation[3]=1.f;
    input[0].mass_local_orientation[3]=1.f;
    input[0].max_linear_speed_squared=100.f;
    input[0].max_angular_speed_squared=100.f;
    input[0].wake_counter=0.4f;
    input[0].seconds=seconds;
    std::array<native::GpuDyIntegratedPose,1> poses{};
    std::array<native::GpuDySleepState,1> sleep{};
    std::array<native::GpuDyFrictionAnchorInput,4> anchors{};
    std::array<native::GpuDyFrictionAnchorImpulse,4> anchor_impulses{};
    std::array<float,2u*capacity> forces{};
    forces.fill(-17.f);
    producer->enqueue_gpu_pcm_box_contacts(requests,witness);
    producer->enqueue_gpu_dy_island_admission(
        edges,nodes,physx_gpu::SourceScDeviceIslandSources{2u,0u,0u});
    auto invalid_provenance=preparation;
    invalid_provenance[1].pcm_pair_index=
        static_cast<std::uint32_t>(requests.size());
    bool provenance_rejected=false;
    try {
        producer->enqueue_gpu_dy_distance(
            bodies,{},descriptors,{},ordinals,tasks,
            forces,{},{},anchors,patches,managers,{},
            invalid_provenance,input,poses,
            true,anchor_impulses,true,true,true,sleep);
    } catch(const std::logic_error&) {
        provenance_rejected=true;
    }
    require(provenance_rejected &&
            !producer->has_queued_gpu_dy_distance(),
        "Dy accepted an invalid borrowed PCM provenance record");
    auto conflicting_preparation=preparation;
    conflicting_preparation[1].seconds=seconds*2.f;
    bool timestep_mismatch_rejected=false;
    try {
        producer->enqueue_gpu_dy_distance(
            bodies,{},descriptors,{},ordinals,tasks,
            forces,{},{},anchors,patches,managers,{},
            conflicting_preparation,input,poses,
            true,anchor_impulses,true,true,true,sleep);
    } catch(const std::invalid_argument&) {
        timestep_mismatch_rejected=true;
    }
    require(timestep_mismatch_rejected &&
            !producer->has_queued_gpu_dy_distance(),
        "Dy admitted contact sources with conflicting frame coefficients");
    producer->enqueue_gpu_dy_distance(
        bodies,{},descriptors,{},ordinals,tasks,
        forces,{},{},anchors,patches,managers,{},preparation,input,poses,
        true,anchor_impulses,true,true,true,sleep);
    producer->finish_gpu_dy_distance();
    const auto schedule=producer->dy_launch_stats();
    require(witness[0].packed_counts==0u &&
            witness[1].packed_counts==0u &&
            tasks[0].error==0u && poses[0].valid==1u &&
            schedule.device_admitted_tasks==1u &&
            schedule.device_admitted_descriptors==2u &&
            schedule.normal_numerical_bytes==2u*4u*44u &&
            fyzz::physx_gpu::SourceScDeviceIslandFixture::
                contact_admissions(*producer)==
                    std::vector<std::uint32_t>{3u} &&
            schedule.device_task_readback_bytes==
                tasks.size()*sizeof(native::GpuDyDistanceTask) &&
            patches[0].contact_count>0u &&
            patches[0].contact_count<capacity &&
            patches[1].contact_count>0u &&
            patches[1].contact_count<capacity &&
            ((patches[0].reserved&
                physx_gpu::source_dy_pcm_compacted_bit)!=0u)==
                    reverse_source &&
            forces[0]!=-17.f && forces[capacity]!=-17.f &&
            forces[capacity-1u]==-17.f &&
            forces[2u*capacity-1u]==-17.f,
        "GPU coupled PCM compaction lost source-indexed force publication");
    producer->finish_gpu_pcm_box_contacts();
    require(witness[0].edge==edge1 && witness[1].edge==edge0 &&
            witness[1].count()==patches[0].contact_count &&
            witness[0].count()==patches[1].contact_count,
        "Compacted PCM extents disagree with physical contact publication");
    producer->commit_gpu_step();
}
// Independent islands compact into disjoint numerical rows even when
// their source force reservations are interleaved.
void verify_device_sc_dy_sparse_task_windows(
    fyzz::compute::Backend backend,const char* sap,const char* pcm,
    const char* dy_shader,bool pack_singletons=false) {
    using namespace fyzz;
    auto shader=load_native_gpu_dy_shaders(backend,dy_shader);
    native::Scene scene;
    auto owner=std::make_unique<physx_gpu::SourceScOwnedGpuBroadphaseNative>(
        backend,load_native_gpu_sap_shaders(backend,sap),128u,128u,
        std::nullopt,load_native_gpu_pcm_shaders(backend,pcm),
        std::move(shader));
    auto* producer=owner.get();
    scene.set_gpu_broadphase(std::move(owner));
    const auto body_a=scene.add_dynamic_box(
        {0.5f,0.5f,0.5f},{0.f,1.f,0.f},1.f);
    const auto fixed_a0=scene.add_static_box(
        {0.5f,0.5f,0.5f},{-0.8f,1.f,0.f});
    const auto fixed_a1=scene.add_static_box(
        {0.5f,0.5f,0.5f},{0.8f,1.f,0.f});
    const auto body_b=scene.add_dynamic_box(
        {0.5f,0.5f,0.5f},{4.f,1.f,0.f},1.f);
    const auto fixed_b=scene.add_static_box(
        {0.5f,0.5f,0.5f},{4.8f,1.f,0.f});
    scene.advance_collision(true);
    const std::array<std::uint32_t,3> handles{{
        scene.contact_edge_index({body_a,fixed_a0}),
        scene.contact_edge_index({body_b,fixed_b}),
        scene.contact_edge_index({body_a,fixed_a1})
    }};
    require(std::all_of(handles.begin(),handles.end(),
                [](std::uint32_t handle){return handle!=0xffffffffu;}) &&
            handles[0]!=handles[1] && handles[0]!=handles[2] &&
            handles[1]!=handles[2],
        "Sparse task fixture lacks three independent contact managers");
    constexpr std::uint32_t capacity=5u;
    constexpr float seconds=1.f/120.f;
    const std::array<native::GpuPcmBoxPair,3> requests{{
        {body_a,fixed_a0,handles[0],false},
        {body_b,fixed_b,handles[1],false},
        {body_a,fixed_a1,handles[2],false}
    }};
    std::array<native::GpuPcmBoxResult,3> witness{};
    const std::array<physx_gpu::SourceScDeviceIslandEdge,3> edges{{
        {handles[0],0u,0xffffffffu,0u,0u},
        {handles[1],1u,0xffffffffu,1u,0u},
        {handles[2],0u,0xffffffffu,2u,
            pack_singletons?physx_gpu::source_sc_device_island_no_response_bit:0u}
    }};
    const std::array<std::uint32_t,2> nodes{{
        4u|(1u<<8u)|physx_gpu::source_sc_device_island_active_bit,
        4u|(1u<<8u)|physx_gpu::source_sc_device_island_active_bit
    }};
    std::array<native::GpuDyDistanceBody,2> bodies{};
    for(auto& body:bodies)body.inverse_mass=1.f;
    const std::array<native::GpuDyDistanceDescriptor,3> descriptors{{
        {0u,0u,0xffffffffu,0x100u},
        {1u,1u,0xffffffffu,0x100u},
        {2u,0u,0xffffffffu,0x100u}
    }};
    const std::array<std::uint32_t,2> ordinals{{0u,1u}};
    std::array<native::GpuDyDistanceTask,2> tasks{{
        {0u,2u,0u,2u,0u,1u,4u,1u,0u},
        {2u,3u,2u,3u,1u,2u,4u,1u,0u}
    }};
    std::array<native::GpuDyContactPatch,3> patches{{
        {0u,capacity,0u,0x80000000u,0.5f,0.5f,0u,0u},
        {4u,capacity,0u,0x80000000u,0.5f,0.5f,0u,0u},
        {8u,capacity,0u,0x80000000u,0.5f,0.5f,0u,0u}
    }};
    const std::array<native::GpuDyContactManifold,3> managers{{
        {0u,1u,0xffffffffu,0u,0u,0u},
        {1u,1u,0xffffffffu,0u,1u,capacity},
        {2u,1u,0xffffffffu,0u,2u,2u*capacity}
    }};
    std::array<native::GpuDyContactPrepPair,3> preparation{};
    for(std::uint32_t i=0u;i<preparation.size();++i) {
        auto& pair=preparation[i];
        pair.pcm_pair_index=i;
        pair.pcm_edge=handles[i];
        pair.body0.solver_ordinal=i==1u?1u:0u;
        pair.body0.inverse_mass=1.f;
        pair.body0.orientation[3]=1.f;
        pair.body1.orientation[3]=1.f;
        pair.inv_dt=1.f/seconds;
        pair.rigid_contact_bias=0.8f;
        pair.seconds=seconds;
        pair.max_contact_impulse=std::numeric_limits<float>::max();
    }
    std::array<native::GpuDyBodyIntegrationInput,2> input{};
    for(std::size_t i=0u;i<input.size();++i) {
        auto& body=input[i];
        body.active=1u;
        body.source_actor=i?body_b:body_a;
        body.source_element=0xffffffffu;
        body.source_inverse_mass=1.f;
        body.position[0]=i?4.f:0.f;
        body.position[1]=1.f;
        body.actor_position[0]=body.position[0];
        body.actor_position[1]=1.f;
        body.orientation[3]=1.f;
        body.actor_orientation[3]=1.f;
        body.mass_local_orientation[3]=1.f;
        body.max_linear_speed_squared=100.f;
        body.max_angular_speed_squared=100.f;
        body.wake_counter=0.4f;
        body.seconds=seconds;
    }
    std::array<native::GpuDyIntegratedPose,2> poses{};
    std::array<native::GpuDySleepState,2> sleep{};
    std::array<native::GpuDyFrictionAnchorInput,6> anchors{};
    std::array<native::GpuDyFrictionAnchorImpulse,6> anchor_impulses{};
    std::array<float,3u*capacity> forces{};
    forces.fill(-17.f);
    producer->enqueue_gpu_pcm_box_contacts(requests,witness);
    producer->enqueue_gpu_dy_island_admission(
        edges,nodes,physx_gpu::SourceScDeviceIslandSources{3u,0u,0u});
    producer->enqueue_gpu_dy_distance(
        bodies,{},descriptors,{},ordinals,tasks,
        forces,{},{},anchors,patches,managers,{},preparation,input,poses,
        true,anchor_impulses,true,true,true,sleep);
    producer->finish_gpu_dy_distance();
    const auto schedule=producer->dy_launch_stats();
    require(tasks[0].error==0u && tasks[1].error==0u &&
            poses[0].valid==1u && poses[1].valid==1u &&
            schedule.device_admitted_tasks==2u &&
            schedule.device_admitted_descriptors==
                (pack_singletons?2u:3u) &&
            schedule.device_colored_descriptors==(pack_singletons?2u:3u) &&
            schedule.normal_numerical_bytes==2u*4u*44u &&
            schedule.local_normal_rows==4u &&
            schedule.device_island_indirect_dispatches==1u &&
            fyzz::physx_gpu::SourceScDeviceIslandFixture::
                contact_admissions(*producer)==
                    std::vector<std::uint32_t>{pack_singletons?3u:7u} &&
            patches[0].contact_count>0u &&
            patches[0].contact_count<capacity &&
            patches[1].contact_count>0u &&
            patches[1].contact_count<capacity &&
            (pack_singletons
                ?patches[2].contact_count==capacity &&
                    (patches[2].reserved&
                        physx_gpu::source_dy_pcm_compacted_bit)==0u &&
                    forces[2u*capacity]==-17.f
                :patches[2].contact_count>0u &&
                    patches[2].contact_count<capacity &&
                    (patches[2].reserved&
                        physx_gpu::source_dy_pcm_compacted_bit)!=0u &&
                    forces[2u*capacity]!=-17.f) &&
            (patches[1].reserved&
                physx_gpu::source_dy_pcm_compacted_bit)==0u &&
            forces[0]!=-17.f && forces[capacity]!=-17.f &&
            forces[capacity-1u]==-17.f &&
            forces[2u*capacity-1u]==-17.f &&
            forces[3u*capacity-1u]==-17.f,
        "Sparse device contact tasks crossed Sc row reservations");
    producer->finish_gpu_pcm_box_contacts();
    for(std::size_t i=0u;i<witness.size();++i) {
        if(pack_singletons && i==2u)continue;
        require(witness[i].count()==patches[i].contact_count,
            "Sparse task contact extent differs from Sc publication");
    }
    producer->commit_gpu_step();
}

void verify_queued_pcm_dy(fyzz::compute::Backend backend,const char* sap,
                          const char* pcm,const char* dy_shader) {
    using namespace fyzz;
    auto shader=load_native_gpu_dy_shaders(backend,dy_shader);
    native::Scene scene;
    native::GpuPcmFrictionAnchorFixture::verify_early_normal_contract(scene);
    auto owner=std::make_unique<physx_gpu::SourceScOwnedGpuBroadphaseNative>(
        backend,load_native_gpu_sap_shaders(backend,sap),128u,128u,
        std::nullopt,load_native_gpu_pcm_shaders(backend,pcm),
        std::move(shader));
    auto* producer=owner.get();
    scene.set_gpu_broadphase(std::move(owner));
    const auto moving=scene.add_dynamic_box(
        {0.5f,0.5f,0.5f},{0.f,1.f,0.f},1.f);
    const auto fixed=scene.add_static_box(
        {0.5f,0.5f,0.5f},{0.8f,1.f,0.f});
    scene.advance_collision(true);
    const auto edge=scene.contact_edge_index({moving,fixed});
    require(edge==0u,
        "Queued PCM/Dy test did not reserve the first Sc contact manager");

    constexpr float seconds=1.f/120.f;
    const std::array<native::GpuPcmBoxPair,1> request{{
        {moving,fixed,edge,false}
    }};
    const auto launch=[&](std::array<native::GpuPcmBoxResult,1>& witness,
                          std::array<native::GpuDyBodyIntegrationInput,1>& inputs,
                          std::array<native::GpuDyIntegratedPose,1>& poses) {
        witness={};
        inputs={};
        poses={};
        auto& body=inputs[0];
        body.active=1u;
        body.position[0]=2.f;
        body.position[1]=1.f;
        body.orientation[3]=1.f;
        body.actor_position[0]=2.f;
        body.actor_position[1]=1.f;
        body.actor_orientation[3]=1.f;
        body.linear_velocity[0]=0.5f;
        body.linear_velocity[1]=1.f;
        body.lock_flags=LockLinearY;
        body.seconds=seconds;
        body.source_actor=0u;
        body.source_inverse_mass=1.f;
        body.max_linear_speed_squared=100.f;
        body.max_angular_speed_squared=100.f;
        body.wake_counter=0.4f;
        producer->begin_gpu_dy_actor_sources();
        producer->enqueue_gpu_dy_actor_sources(inputs,1u);
        producer->enqueue_gpu_dy_actor_sources(inputs,1u);
        producer->enqueue_gpu_pcm_box_contacts(request,witness);
        producer->enqueue_gpu_dy_distance(
            {},{},{},{},{},{},{},{},{},{},{},{},{},{},
            inputs,poses);
    };
    std::array<native::GpuPcmBoxResult,1> witness{};
    std::array<native::GpuDyBodyIntegrationInput,1> inputs{};
    std::array<native::GpuDyIntegratedPose,1> poses{};
    const auto before_enqueue=producer->stream_submission_stats();
    launch(witness,inputs,poses);
    if(backend==compute::Backend::D3D12) {
        const auto continuation=producer->pcm_continuation_commands();
        const bool software=physx_gpu::SourceScDeviceIslandFixture::
            software_adapter(*producer);
        // Staged GJK uses two compact/reset pairs, 33 advance/reduce
        // or publish pairs and one EPA dispatch. Fused GJK emits the
        // EPA worklist directly.
        const std::size_t expected=software?71u:2u;
        if(continuation!=expected)
            throw std::runtime_error(
                "D3D12 PCM GJK continuation count: actual="+
                std::to_string(continuation)+" expected="+std::to_string(expected));
    }
    const auto queued=producer->stream_submission_stats();
    require(producer->has_queued_gpu_dy_distance() &&
            witness[0].packed_counts==0u &&
            producer->device_pcm_contact_count()==1u &&
            queued.fused_readbacks==before_enqueue.fused_readbacks+2u &&
            queued.command_batches==before_enqueue.command_batches+2u,
        "PCM and Dy did not each fuse their result DMA into the producer batch");
    bool duplicate_rejected=false;
    try {
        producer->enqueue_gpu_dy_distance(
            {},{},{},{},{},{},{},{},{},{},{},{},{},{},
            inputs,poses);
    } catch(const std::logic_error&) {
        duplicate_rejected=true;
    }
    require(duplicate_rejected && producer->has_queued_gpu_dy_distance(),
        "Dy reused active numerical output before its owning fetch");
    producer->finish_gpu_dy_distance();
    require(physx_gpu::SourceScDeviceIslandFixture::
                pcm_fence_retired(*producer) &&
            physx_gpu::SourceScDeviceIslandFixture::
                source_gpu_complete(*producer) &&
            witness[0].packed_counts==0u,
        "Numerical completion did not retire the unpublished PCM fence");
    const auto joined_stats=producer->stream_submission_stats();
    const auto early=producer->dy_launch_stats();
    require(early.integration_record_upload_bytes==
                sizeof(physx_gpu::SourceDyPackedIntegrationNative) &&
            early.integration_record_upload_spans==1u,
        "First Dy submission did not initialize its resident record");
    require(early.prewitness_actor_local_upload_bytes==
                sizeof(physx_gpu::SourceDyActorLocalNative) &&
            early.prewitness_actor_local_upload_spans==1u,
        "Repeated source staging uploaded an unchanged actor twice");
    require(joined_stats.command_batches==queued.command_batches &&
            joined_stats.fused_readbacks==queued.fused_readbacks &&
            !producer->has_queued_gpu_dy_distance() &&
            witness[0].packed_counts==0u &&
            poses[0].valid==1u &&
            std::fabs(poses[0].position[0]-
                      (2.f+0.5f*seconds))<0.002f,
        "Source Dy waited for Sc PCM witness publication");
    // Repeated numerical results share the still-unpublished PCM stream.
    // Only the first completion retires its original witness submission.
    poses={};
    producer->enqueue_gpu_dy_distance(
        {},{},{},{},{},{},{},{},{},{},{},{},{},{},
        inputs,poses);
    producer->finish_gpu_dy_distance();
    require(poses[0].valid==1u &&
            witness[0].packed_counts==0u &&
            physx_gpu::SourceScDeviceIslandFixture::
                pcm_fence_retired(*producer),
        "Repeated Dy completion retired the PCM witness twice");
    require(producer->dy_launch_stats().integration_record_upload_bytes==0u &&
            producer->dy_launch_stats().integration_record_upload_spans==0u,
        "Identical Dy source record was retransferred");

    // A shared frame timestep changes the numerical header, not the
    // resident per-ordinal records. The explicit payload is unchanged.
    std::array<native::GpuDySourceIdentity,1> sources{};
    const auto& authored=inputs[0];
    for(const float dt:{seconds,seconds*2.f}) {
        poses={};
        native::GpuDyIntegrationView view{
            sources,{},&authored,dt,false,
            [](const void* owner,const native::GpuDyIntegrationSource&,
               float,bool,native::GpuDyBodyIntegrationInput& output) {
                output=*static_cast<const native::GpuDyBodyIntegrationInput*>(owner);
            },[](const void* owner,const native::GpuDyIntegrationSource&) {
                return static_cast<const native::GpuDyBodyIntegrationInput*>(owner)->source_inverse_mass;
            },[](const void* owner,const native::GpuDyIntegrationSource&) {
                const auto& input=*static_cast<const native::GpuDyBodyIntegrationInput*>(owner);
                return native::GpuDyActorNumericalProperties{input.lock_flags,input.counted_interactions};
            },{},nullptr,[](const void* owner,std::size_t,native::GpuDyActorMetadataView) {
                const auto& input=*static_cast<const native::GpuDyBodyIntegrationInput*>(owner);
                return native::GpuDyIntegrationSource{input.active,input.source_actor,
                    input.source_element,input.source_shape_count};
            }};
        producer->enqueue_gpu_dy_distance(
            {},{},{},{},{},{},{},{},{},{},{},{},{},{},
            view,poses);
        producer->finish_gpu_dy_distance();
        require(poses[0].valid==1u &&
                std::fabs(poses[0].position[0]-(2.f+0.5f*dt))<0.002f &&
                (dt==seconds ||
                 producer->dy_launch_stats().integration_record_upload_bytes==0u),
            "Dy frame timestep changed or retransferred resident numerical records");
    }
    const auto commit_storage=physx_gpu::SourceScDeviceIslandFixture::
        dy_transient_storage_capacities(*producer);
    require(commit_storage[0]!=0u,"Missing numerical arena at commit gate");
    for(unsigned i=0;i<=physx_gpu::FrameWorkingSet::contraction_frames;++i) {
        bool premature_commit_rejected=false;
        try {
            producer->commit_gpu_step();
        } catch(const std::logic_error&) {
            premature_commit_rejected=true;
        }
        require(premature_commit_rejected && witness[0].packed_counts==0u &&
                physx_gpu::SourceScDeviceIslandFixture::
                    dy_transient_storage_capacities(*producer)==commit_storage,
            "Rejected Sc commit changed unpublished numerical state");
    }
    producer->finish_gpu_pcm_box_contacts();
    require(!physx_gpu::SourceScDeviceIslandFixture::
                pcm_fence_retired(*producer) &&
            witness[0].status()==0u && witness[0].count()>0u &&
            poses[0].valid==1u &&
            std::fabs(poses[0].position[1]-1.f)<0.002f,
        "Source Sc PCM publication invalidated previously joined Dy output");
    const auto joined_drains=producer->stream_submission_stats().queue_drains;
    producer->commit_gpu_step();
    require(producer->stream_submission_stats().queue_drains==joined_drains,
        "Joined PCM and Dy publication required another queue drain");

    // A completed numerical readback cannot commit the earlier PCM
    // witness transaction. Rollback must discard the still-borrowed
    // source output and invalidate the numerical resident cache.
    std::array<native::GpuPcmBoxResult,1> numerical_first{};
    launch(numerical_first,inputs,poses);
    producer->finish_gpu_dy_distance();
    require(poses[0].valid==1u && numerical_first[0].packed_counts==0u &&
            physx_gpu::SourceScDeviceIslandFixture::
                pcm_fence_retired(*producer),
        "Numerical readback published an unjoined PCM witness");
    producer->invalidate_after_rollback();
    require(!physx_gpu::SourceScDeviceIslandFixture::
                pcm_fence_retired(*producer) &&
            numerical_first[0].packed_counts==0u &&
            producer->device_pcm_contact_count()==0u &&
            !producer->has_queued_gpu_dy_distance(),
        "Rollback after Dy completion retained rejected PCM publication");
    // Rejected resident caches do not own history to preserve on growth.
    std::array<native::GpuDyJointInput,1> staged_joint{};
    staged_joint[0].source_slot=0u;
    producer->enqueue_gpu_dy_joint_sources(staged_joint);
    producer->invalidate_after_rollback();
    auto high_actor=inputs;
    high_actor[0].source_actor=64u;
    staged_joint[0].source_slot=64u;
    producer->begin_gpu_dy_actor_sources();
    const auto before_rejected_extent=
        physx_gpu::SourceScDeviceIslandFixture::recorded_copy_bytes(*producer);
    bool rejected_extent=false;
    try {producer->enqueue_gpu_dy_actor_sources(high_actor,1u);}
    catch(const std::overflow_error&) {rejected_extent=true;}
    require(rejected_extent &&
            physx_gpu::SourceScDeviceIslandFixture::recorded_copy_bytes(*producer)==
                before_rejected_extent &&
            !producer->gpu_dy_actor_metadata().contains(64u),
        "Dy actor source escaped its declared slot extent");
    producer->enqueue_gpu_dy_actor_sources(high_actor,65u);
    producer->enqueue_gpu_dy_joint_sources(staged_joint);
    require(physx_gpu::SourceScDeviceIslandFixture::recorded_copy_bytes(*producer)==
                sizeof(physx_gpu::SourceDyActorLocalNative)+
                sizeof(native::GpuDyJointInput),
        "Dy source growth copied invalidated actor or joint storage");
    const auto rejected_growth_bytes=physx_gpu::SourceScDeviceIslandFixture::
        solver_heap_bytes(*producer);
    const auto rejected_growth_batches=producer->stream_submission_stats().command_batches;
    producer->invalidate_after_rollback();
    require(physx_gpu::SourceScDeviceIslandFixture::solver_heap_bytes(*producer)<
                rejected_growth_bytes &&
            producer->stream_submission_stats().command_batches==rejected_growth_batches,
        "Rejected source growth retained deferred heap blocks or submitted cleanup work");
    std::array<native::GpuPcmBoxResult,1> numerical_retry{};
    launch(numerical_retry,inputs,poses);
    producer->finish_gpu_dy_distance();
    require(producer->dy_launch_stats().integration_record_upload_bytes==
                sizeof(physx_gpu::SourceDyPackedIntegrationNative),
        "Rejected Dy numerical record retained committed ownership");
    require(poses[0].valid==1u && numerical_retry[0].packed_counts==0u,
        "Rolled-back Dy cache contaminated a new numerical epoch");
    producer->finish_gpu_pcm_box_contacts();
    require(numerical_retry[0].status()==0u &&
            numerical_retry[0].count()>0u,
        "Rolled-back numerical completion corrupted PCM journal recovery");
    producer->commit_gpu_step();

    // A committed frame can stage rigid sources without a numerical
    // consumer. Its queued inputs and epoch-local markers must not
    // remain attached to the next numerical admission.
    const std::array<native::GpuPcmBoxPair,0> idle_pairs{};
    std::array<native::GpuPcmBoxResult,0> idle_witness{};
    producer->enqueue_gpu_pcm_box_contacts(idle_pairs,idle_witness);
    producer->begin_gpu_dy_actor_sources();
    producer->enqueue_gpu_dy_actor_sources(high_actor,65u);
    producer->enqueue_gpu_dy_joint_sources(staged_joint);
    require(physx_gpu::SourceScDeviceIslandFixture::
                recorded_copy_bytes(*producer)>0u,
        "Idle frame did not stage source inputs");
    producer->commit_gpu_step();
    require(physx_gpu::SourceScDeviceIslandFixture::
                recorded_copy_bytes(*producer)==0u &&
            physx_gpu::SourceScDeviceIslandFixture::
                source_submissions(*producer)==0u,
        "Idle frame committed with outstanding source uploads");

    // Reject a numerical epoch before either source result is fetched.
    // Neither borrowed output may survive the common rollback boundary.
    std::array<native::GpuPcmBoxResult,1> rejected{};
    launch(rejected,inputs,poses);
    require(producer->dy_launch_stats().prewitness_joint_source_upload_bytes==0u,
        "Idle frame joint staging leaked into the next numerical epoch");
    producer->invalidate_after_rollback();
    require(!producer->has_queued_gpu_dy_distance() &&
            producer->device_pcm_contact_count()==0u &&
            rejected[0].packed_counts==0u,
        "Rollback retained GPU PCM or numerical Dy publication");
    std::array<native::GpuPcmBoxResult,1> recovered{};
    launch(recovered,inputs,poses);
    producer->finish_gpu_pcm_box_contacts();
    producer->finish_gpu_dy_distance();
    require(recovered[0].status()==0u && recovered[0].count()>0u &&
            poses[0].valid==1u,
        "Rolled-back source GPU numerical epoch failed to regenerate");
    producer->commit_gpu_step();

    // Reject after Sc has already joined PCM, but while the Dy GPU
    // output remains outstanding. Its submitted commands must finish
    // before the next source arena allocation can reuse those bytes.
    std::array<native::GpuPcmBoxResult,1> joined{};
    launch(joined,inputs,poses);
    producer->finish_gpu_pcm_box_contacts();
    require(producer->has_queued_gpu_dy_distance() &&
            joined[0].status()==0u,
        "PCM witness join unexpectedly consumed deferred Dy numerical work");
    producer->invalidate_after_rollback();
    require(!producer->has_queued_gpu_dy_distance() &&
            producer->device_pcm_contact_count()==0u,
        "Rollback after PCM witness publication retained pending Dy work");
    std::array<native::GpuPcmBoxResult,1> retry{};
    launch(retry,inputs,poses);
    producer->finish_gpu_pcm_box_contacts();
    producer->finish_gpu_dy_distance();
    require(retry[0].status()==0u && retry[0].count()>0u &&
            poses[0].valid==1u,
        "Rejected joined-PCM GPU Dy epoch corrupted its subsequent retry");
    producer->commit_gpu_step();

    // Grow ordinal storage first, then grow both source planes.
    const auto actor_capacity=physx_gpu::SourceScDeviceIslandFixture::
        dy_actor_capacity(*producer);
    require(actor_capacity>=2u,"Dy actor pool has no spare slot for ordinal growth");
    std::size_t retained_count=1u;
    for(const auto grown_count:{std::size_t(2u),actor_capacity+1u}) {
        std::vector<native::GpuDyBodyIntegrationInput> grown_inputs(grown_count,inputs[0]);
        std::vector<native::GpuDyIntegratedPose> grown_poses(grown_count);
        for(std::size_t i=0u;i<grown_count;++i) {
            grown_inputs[i].source_actor=static_cast<BodyId>(i);
            grown_inputs[i].position[0]+=static_cast<float>(i);
            grown_inputs[i].actor_position[0]+=static_cast<float>(i);
        }
        for(unsigned pass=0u;pass<2u;++pass) {
            std::array<native::GpuPcmBoxResult,1> growth_witness{};
            producer->enqueue_gpu_pcm_box_contacts(request,growth_witness);
            producer->enqueue_gpu_dy_distance(
                {},{},{},{},{},{},{},{},{},{},{},{},{},{},
                grown_inputs,grown_poses);
            producer->finish_gpu_dy_distance();
            producer->finish_gpu_pcm_box_contacts();
            const auto stats=producer->dy_launch_stats();
            const auto added=pass==0u?grown_count-retained_count:0u;
            require(stats.integration_record_upload_bytes==
                        added*sizeof(physx_gpu::SourceDyPackedIntegrationNative) &&
                    stats.integration_record_upload_spans==(added?1u:0u),
                "Dy source pool growth retransferred retained ordinal records");
            require(stats.actor_numerical_upload_bytes==
                        added*sizeof(physx_gpu::SourceDyActorNumericalNative),
                "Dy source pool growth retransferred retained numerical properties");
            for(std::size_t i=0u;i<grown_count;++i)
                require(grown_poses[i].valid==1u &&
                        std::abs(grown_poses[i].position[0]-
                            (grown_inputs[i].position[0]+0.5f*seconds))<0.002f &&
                        std::abs(grown_poses[i].position[1]-grown_inputs[i].position[1])<0.002f,
                    "Dy source pool growth lost motion or lock properties");
            producer->commit_gpu_step();
        }
        if(grown_count==2u)
            require(physx_gpu::SourceScDeviceIslandFixture::dy_actor_capacity(*producer)==
                        actor_capacity,"Dy ordinal growth changed actor capacity");
        retained_count=grown_count;
    }

    // Without a numerical consumer the same compact Sc header fetch
    // must provide the full public Gu witnesses at the later boundary.
    std::array<native::GpuPcmBoxResult,1> deferred{};
    producer->enqueue_gpu_pcm_box_contacts(request,deferred,0u,true);
    producer->finish_gpu_pcm_box_contacts();
    require(deferred[0].edge==edge && deferred[0].status()==0u &&
            deferred[0].count()>0u &&
            deferred[0].normal.x==0.f &&
            deferred[0].normal.y==0.f &&
            deferred[0].normal.z==0.f &&
            producer->pcm_header_join_bytes()==2u*sizeof(std::uint32_t) &&
            producer->pcm_contact_readback_bytes()==2u*sizeof(std::uint32_t),
        "Deferred PCM witness join fetched full numerical geometry");
    physx_gpu::SourceScDeviceIslandFixture::verify_pcm_readback_prefix(
        *producer,&deferred[0].normal,true,offsetof(native::GpuPcmBoxResult,normal));
    producer->finish_deferred_gpu_pcm_points();
    require(producer->pcm_deferred_point_bytes()==
                sizeof(deferred[0].normal)+
                    deferred[0].count()*sizeof(native::GpuPcmBoxWorldPoint) &&
            deferred[0].count()>0u &&
            std::isfinite(deferred[0].points[0].separation) &&
            std::fabs(deferred[0].points[0].position.x)>0.01f &&
            std::isfinite(deferred[0].normal.x) &&
            std::isfinite(deferred[0].normal.y) &&
            std::isfinite(deferred[0].normal.z) &&
            (std::fabs(deferred[0].normal.x)+
             std::fabs(deferred[0].normal.y)+
             std::fabs(deferred[0].normal.z))>0.5f,
        "Deferred PCM witness publication did not restore world points");
    producer->commit_gpu_step();

    // Host Gu publication and the numerical consumer share a batch.
    // The result fence retires the complete source transaction.
    const std::array<native::GpuPcmBoxPair,1> host_request{{
        {moving,fixed,edge,false,1u,false,0.f,0.f,true,true,true}
    }};
    std::array<native::GpuPcmBoxResult,1> host_results{};
    host_results[0].edge=edge;
    host_results[0].set_primitive(1u,true);
    host_results[0].normal={-1.f,0.f,0.f};
    host_results[0].points[0]={{0.4f,1.f,0.f},-0.1f};
    const auto before_host_dy=producer->stream_submission_stats();
    producer->upload_host_pcm_contacts(host_request,host_results);
    require(producer->stream_submission_stats().command_batches==
                before_host_dy.command_batches &&
            physx_gpu::SourceScDeviceIslandFixture::
                source_submissions(*producer)==0u,
        "Host PCM upload submitted before its numerical consumer");
    poses={};
    producer->enqueue_gpu_dy_distance(
        {},{},{},{},{},{},{},{},{},{},{},{},{},{},
        inputs,poses);
    producer->finish_gpu_dy_distance();
    require(poses[0].valid==1u &&
            producer->stream_submission_stats().command_batches==
                before_host_dy.command_batches+1u &&
            producer->stream_submission_stats().fused_readbacks==
                before_host_dy.fused_readbacks+1u &&
            physx_gpu::SourceScDeviceIslandFixture::
                source_submissions(*producer)==0u,
        "Host PCM and Dy did not complete in one numerical submission");
    producer->commit_gpu_step();
    require(producer->stream_submission_stats().command_batches==
                before_host_dy.command_batches+1u,
        "Sc commit resubmitted completed host PCM history");

    // A friction-dependent manager fetches its current normal without
    // fetching point geometry. Its independent neighbor stays deferred.
    const auto near=scene.add_static_box(
        {0.5f,0.5f,0.5f},{-0.8f,1.f,0.f});
    scene.advance_collision(true);
    const auto near_edge=scene.contact_edge_index({moving,near});
    require(near_edge!=std::numeric_limits<std::uint32_t>::max() &&
            near_edge!=edge,
        "Selective PCM fixture did not admit independent Sc managers");
    std::array<native::GpuPcmBoxPair,2> selective_requests{{
        {moving,fixed,edge,false},
        {moving,near,near_edge,false}
    }};
    selective_requests[0].early_host_normal=true;
    std::array<native::GpuPcmBoxResult,2> selective{};
    producer->enqueue_gpu_pcm_box_contacts(selective_requests,selective,0u,true);
    physx_gpu::SourceScDeviceIslandFixture::verify_pcm_readback_prefix(
        *producer,&selective[0].normal,false,offsetof(native::GpuPcmBoxResult,normal));
    producer->finish_gpu_pcm_box_contacts();
    physx_gpu::SourceScDeviceIslandFixture::verify_pcm_readback_prefix(
        *producer,&selective[0].points[0],true,offsetof(native::GpuPcmBoxResult,points));
    constexpr auto header_bytes=2u*sizeof(std::uint32_t);
    require(selective[0].edge==edge && selective[1].edge==near_edge &&
            selective[0].status()==0u && selective[1].status()==0u &&
            selective[0].count()>0u && selective[1].count()>0u &&
            std::fabs(selective[0].normal.x)>0.5f &&
            selective[1].normal.x==0.f &&
            selective[1].normal.y==0.f &&
            selective[1].normal.z==0.f &&
            selective[0].points[0].separation==0.f &&
            selective[1].points[0].separation==0.f &&
            producer->pcm_header_join_bytes()==
                2u*header_bytes+sizeof(selective[0].normal) &&
            producer->pcm_contact_readback_bytes()==
                2u*header_bytes+sizeof(selective[0].normal),
        "Selective PCM Sc join fetched unnecessary point geometry");
    const auto early_normal=selective[0].normal;
    producer->finish_deferred_gpu_pcm_points();
    require(producer->pcm_deferred_point_bytes()==
                sizeof(early_normal)+
                    (selective[0].count()+selective[1].count())*
                        sizeof(native::GpuPcmBoxWorldPoint) &&
            selective[0].normal.x==early_normal.x &&
            selective[0].normal.y==early_normal.y &&
            selective[0].normal.z==early_normal.z &&
            std::fabs(selective[0].points[0].position.x)>0.01f &&
            std::isfinite(selective[0].points[0].separation) &&
            std::fabs(selective[1].normal.x)>0.5f &&
            std::isfinite(selective[1].points[0].separation),
        "Selective PCM deferred transfer corrupted normals or late points");
    producer->commit_gpu_step();
}

// Sparse live Sc managers keep their original edge handles. GPU readback
// must scale with active managers, not the largest surviving edge index.
void verify_sparse_contact_stream(
    fyzz::compute::Backend backend,const char* sap,const char* pcm) {
    using namespace fyzz;
    native::Scene cpu;
    native::Scene gpu;
    auto owner=std::make_unique<
        physx_gpu::SourceScOwnedGpuBroadphaseNative>(
            backend,load_native_gpu_sap_shaders(backend,sap),
            128u,128u,std::nullopt,
            load_native_gpu_pcm_shaders(backend,pcm));
    auto* producer=owner.get();
    gpu.set_gpu_broadphase(std::move(owner));
    std::array<BodyId,12> moving_cpu{},moving_gpu{};
    std::array<BodyId,12> fixed_cpu{},fixed_gpu{};
    for(std::uint32_t i=0u;i<12u;++i) {
        const float x=5.f*float(i);
        moving_cpu[i]=cpu.add_dynamic_box(
            {0.5f,0.5f,0.5f},{x,1.f,0.f},1.f);
        fixed_cpu[i]=cpu.add_static_box(
            {0.5f,0.5f,0.5f},{x+0.8f,1.f,0.f});
        moving_gpu[i]=gpu.add_dynamic_box(
            {0.5f,0.5f,0.5f},{x,1.f,0.f},1.f);
        fixed_gpu[i]=gpu.add_static_box(
            {0.5f,0.5f,0.5f},{x+0.8f,1.f,0.f});
    }
    const auto check_transitions=[&](std::size_t found,std::size_t lost) {
        const auto cf=cpu.found_contacts(),gf=gpu.found_contacts();
        const auto cl=cpu.lost_contacts(),gl=gpu.lost_contacts();
        require(cf.size()==found && gf.size()==found &&
                cl.size()==lost && gl.size()==lost &&
                std::equal(cf.begin(),cf.end(),gf.begin()) &&
                std::equal(cl.begin(),cl.end(),gl.begin()) &&
                std::is_sorted(gf.begin(),gf.end()) &&
                std::is_sorted(gl.begin(),gl.end()),
            "Sc PCM single-pass touch transitions disagree with source order");
    };
    const auto check_ordinals=[&] {
        require(cpu.contacts().size()==gpu.contacts().size(),
            "Sc GPU PCM contact manager count diverged");
        for(std::size_t i=0;i<gpu.contacts().size();++i)
            require(gpu.contacts()[i].pcm_result_index==i &&
                    cpu.contacts()[i].pcm_result_index==
                        std::numeric_limits<std::uint32_t>::max(),
                "Source Sc contact manager lost its GPU PCM result ordinal");
    };
    cpu.advance_collision();
    gpu.advance_collision();
    require(cpu.contacts().size()==12u && gpu.contacts().size()==12u,
            "Sparse GPU PCM fixture did not admit original Sc managers");
    require(producer->pcm_pair_upload_bytes()==
                12u*(sizeof(physx_gpu::SourcePcmBoxPairNative)+sizeof(std::uint32_t)) &&
            producer->pcm_contact_readback_bytes()==
                12u*sizeof(physx_gpu::SourcePcmGpuContactStreamNative) &&
            producer->pcm_edge_history_copy_bytes()==0u,
            "Initial sparse PCM manager admission did not use compact GPU records");
    check_transitions(12u,0u);
    check_ordinals();
    // Initial admission consumes reset requests in the candidate dispatch.
    // The next refresh must not upload any retirement records.
    cpu.advance_collision(true);
    gpu.advance_collision(true);
    require(producer->pcm_pair_upload_bytes()==0u &&
            physx_gpu::SourceScDeviceIslandFixture::
                pcm_retained_pair_routing(*producer)==12u,
        "Initial PCM reset requests required host retirement");
    check_transitions(0u,0u);
    check_ordinals();
    // Repeated authored resets nominate one manager before refresh selection.
    // The retained refresh transfers only its four-byte route flag field.
    const auto reset_edge=gpu.contacts()[5].edge_handle;
    for(unsigned repeat=0u;repeat<2u;++repeat) {
        cpu.set_position(moving_cpu[5],{25.02f,1.f,0.f});
        gpu.set_position(moving_gpu[5],{25.02f,1.f,0.f});
        physx_gpu::SourceScDeviceIslandFixture::verify_pending_manager_reset(
            *producer,reset_edge);
    }
    cpu.advance_collision();
    gpu.advance_collision();
    require(cpu.contacts().size()==12u && gpu.contacts().size()==12u &&
            producer->pcm_pair_upload_bytes()==
                sizeof(std::uint32_t) &&
            physx_gpu::SourceScDeviceIslandFixture::
                pcm_retained_pair_routing(*producer)==12u &&
            physx_gpu::SourceScDeviceIslandFixture::
                pcm_native_route_visits(*producer)==0u,
        "One Sc PCM cache reset revisited the retained refresh roster");
    check_transitions(0u,0u);
    check_ordinals();
    // The device consumed the reset; no CPU retirement submission is needed.
    cpu.advance_collision(true);
    gpu.advance_collision(true);
    require(producer->pcm_pair_upload_bytes()==0u &&
            physx_gpu::SourceScDeviceIslandFixture::
                pcm_retained_pair_routing(*producer)==12u &&
            physx_gpu::SourceScDeviceIslandFixture::
                pcm_native_route_visits(*producer)==0u,
        "Stable PCM manager descriptors triggered redundant translation or upload");
    require(gpu.edge_rollback_journal_size()==0u,
        "Stable GPU PCM cache ownership journaled unchanged Sc edges");
    check_transitions(0u,0u);
    check_ordinals();
    // Per-pair clip limits do not determine any other manager's storage.
    std::array<native::GpuPcmBoxPair,12> local_limits{};
    for(const auto& manager:gpu.contacts()) {
        require(manager.pcm_result_index<local_limits.size(),
                "Sparse PCM manager has an invalid ordinal");
        local_limits[manager.pcm_result_index]={
            manager.pair.a,manager.pair.b,manager.edge_handle,false};
    }
    std::array<native::GpuPcmBoxResult,12> limit_results{};
    {
        local_limits.front().candidate_capacity=4u;
        producer->enqueue_gpu_pcm_box_contacts(local_limits,limit_results);
        producer->finish_gpu_pcm_box_contacts();
        producer->commit_gpu_step();
        require(producer->pcm_pair_upload_bytes()==
                    sizeof(physx_gpu::SourcePcmBoxPairNative) &&
                physx_gpu::SourceScDeviceIslandFixture::
                    pcm_pair_upload_spans(*producer)==1u,
            "Changing one clip limit retransmitted unrelated pair descriptors");
        for(std::size_t i=0u;i<limit_results.size();++i)
            require(limit_results[i].edge==local_limits[i].edge &&
                    limit_results[i].status()==0u &&
                    limit_results[i].count()>0u &&
                    limit_results[i].touch_transition()==
                        native::GpuPcmTouchTransition::Persists,
                "Changing a local clip limit changed a retained contact");
    }
    // Returning to Sc execution restores the manager's authored route,
    // independently of the last direct producer request.
    cpu.advance_collision(true);
    gpu.advance_collision(true);
    require(producer->pcm_pair_upload_bytes()==sizeof(physx_gpu::SourcePcmBoxPairNative) &&
            gpu.contacts().size()==cpu.contacts().size() &&
            gpu.contacts().front().count==cpu.contacts().front().count,
        "Sc PCM manager did not restore its lifecycle-owned clip policy");
    local_limits.front().candidate_capacity=16u;
    // Schedule contraction and expansion preserve the existing route slots.
    std::array<native::GpuPcmBoxPair,2> scheduled{
        local_limits.back(),local_limits.front()};
    std::array<native::GpuPcmBoxResult,2> scheduled_results{};
    producer->enqueue_gpu_pcm_box_contacts(scheduled,scheduled_results);
    producer->finish_gpu_pcm_box_contacts();
    producer->commit_gpu_step();
    require(producer->pcm_pair_upload_bytes()==2u*sizeof(std::uint32_t) &&
            physx_gpu::SourceScDeviceIslandFixture::
                pcm_retained_pair_routing(*producer)==scheduled.size(),
        "PCM schedule contraction rebuilt retained routing");
    for(std::size_t i=0;i<scheduled.size();++i)
        require(scheduled_results[i].edge==scheduled[i].edge &&
                scheduled_results[i].count()>0u,
            "PCM routed worklist changed witness identity");
    producer->enqueue_gpu_pcm_box_contacts(local_limits,limit_results);
    producer->finish_gpu_pcm_box_contacts();
    producer->commit_gpu_step();
    require(producer->pcm_pair_upload_bytes()==
                local_limits.size()*sizeof(std::uint32_t) &&
            physx_gpu::SourceScDeviceIslandFixture::
                pcm_retained_pair_routing(*producer)==local_limits.size(),
        "PCM schedule expansion rebuilt retained routing");
    for(std::size_t i=0;i<local_limits.size();++i)
        require(limit_results[i].edge==local_limits[i].edge &&
                limit_results[i].count()>0u,
            "PCM expanded worklist changed witness identity");
    // Distant edits share the PCM command batch without retransferring
    // unchanged descriptors between their original Sc ordinals.
    for(const std::uint32_t i:{0u,11u}) {
        const Vec3 moved{5.f*float(i)+0.02f,1.f,0.f};
        cpu.set_position(moving_cpu[i],moved);
        gpu.set_position(moving_gpu[i],moved);
    }
    cpu.advance_collision();
    gpu.advance_collision();
    require(producer->pcm_pair_upload_bytes()==
                2u*sizeof(std::uint32_t) &&
            physx_gpu::SourceScDeviceIslandFixture::
                pcm_pair_upload_spans(*producer)==2u,
        "Distant Sc PCM edits reuploaded unchanged pair descriptors");
    check_transitions(0u,0u);
    check_ordinals();
    cpu.advance_collision(true);
    gpu.advance_collision(true);
    require(producer->pcm_pair_upload_bytes()==0u &&
            physx_gpu::SourceScDeviceIslandFixture::
                pcm_pair_upload_spans(*producer)==0u &&
            physx_gpu::SourceScDeviceIslandFixture::
                pcm_native_route_visits(*producer)==0u,
        "Unchanged PCM routing rebuilt its resident schedule");
    check_ordinals();
    // A new distant element changes the broadphase projection but none
    // of the existing finite contact routes.
    const auto old_projection=producer->source_handle_projection_count();
    cpu.add_static_box({0.5f,0.5f,0.5f},{1000.f,1.f,0.f});
    gpu.add_static_box({0.5f,0.5f,0.5f},{1000.f,1.f,0.f});
    cpu.advance_collision();
    gpu.advance_collision();
    require(producer->source_handle_projection_count()>old_projection &&
            producer->pcm_pair_upload_bytes()==0u &&
            physx_gpu::SourceScDeviceIslandFixture::
                pcm_retained_pair_routing(*producer)==12u &&
            physx_gpu::SourceScDeviceIslandFixture::
                pcm_native_route_visits(*producer)==0u,
        "Unrelated ElementSim admission changed existing PCM routes");
    check_transitions(0u,0u);
    check_ordinals();
    // Physically retire disjoint managers before their BP EdgeIndex
    // handles are reused. The simultaneous lost and later found sets
    // must remain ordered without a second Sc manifold comparison.
    constexpr std::array<std::uint32_t,3> interrupted{1u,6u,10u};
    for(const auto i:interrupted) {
        const Vec3 away{5.f*float(i)+2.5f,1.f,0.f};
        cpu.set_position(moving_cpu[i],away);
        gpu.set_position(moving_gpu[i],away);
    }
    cpu.advance_collision();
    gpu.advance_collision();
    check_transitions(0u,interrupted.size());
    check_ordinals();
    // Readmit two old contacts while losing a different touching pair.
    // Both event streams must remain independently sorted and disjoint.
    for(const auto i:std::array<std::uint32_t,2>{1u,10u}) {
        const Vec3 restored{5.f*float(i),1.f,0.f};
        cpu.set_position(moving_cpu[i],restored);
        gpu.set_position(moving_gpu[i],restored);
    }
    cpu.set_position(moving_cpu[4],{22.5f,1.f,0.f});
    gpu.set_position(moving_gpu[4],{22.5f,1.f,0.f});
    cpu.advance_collision();
    gpu.advance_collision();
    check_transitions(2u,1u);
    check_ordinals();
    for(const auto i:std::array<std::uint32_t,2>{4u,6u}) {
        const Vec3 restored{5.f*float(i),1.f,0.f};
        cpu.set_position(moving_cpu[i],restored);
        gpu.set_position(moving_gpu[i],restored);
    }
    cpu.advance_collision();
    gpu.advance_collision();
    check_transitions(2u,0u);
    check_ordinals();
    const auto retained_edge=gpu.contact_edge_index(
        {moving_gpu.back(),fixed_gpu.back()});
    require(retained_edge!=std::numeric_limits<std::uint32_t>::max(),
            "Sparse GPU PCM fixture has no retained Sc edge");
    for(std::uint32_t i=0u;i<11u;++i) {
        cpu.remove(moving_cpu[i]);
        gpu.remove(moving_gpu[i]);
    }
    cpu.advance_collision();
    gpu.advance_collision();
    require(cpu.contacts().size()==1u && gpu.contacts().size()==1u &&
            producer->pcm_contact_readback_bytes()==
                sizeof(physx_gpu::SourcePcmGpuContactStreamNative) &&
            gpu.contacts()[0].edge_handle==retained_edge &&
            cpu.contacts()[0].count==gpu.contacts()[0].count,
            "Sparse Sc contact stream misidentified surviving edge handle");
    check_ordinals();
    const auto c=cpu.contacts()[0].points[0];
    const auto g=gpu.contacts()[0].points[0];
    require(std::fabs(c.separation-g.separation)<0.002f &&
            std::fabs(c.position.x-g.position.x)<0.002f &&
            std::fabs(c.normal.x-g.normal.x)<0.002f,
            "Sparse Sc GPU contact stream changed the retained Gu witness");

    // Re-grow the GPU contact readback after the 12-pair -> 1-pair
    // retirement. The source PCM commands are now still outstanding
    // when Vulkan enlarges its cached staging buffer for this fetch.
    constexpr std::uint32_t added=16u;
    for(std::uint32_t i=0u;i<added;++i) {
        const Vec3 position{200.f+4.f*float(i),1.f,0.f};
        cpu.add_dynamic_box({0.5f,0.5f,0.5f},position,1.f);
        gpu.add_dynamic_box({0.5f,0.5f,0.5f},position,1.f);
        const Vec3 other{position.x+0.8f,position.y,position.z};
        cpu.add_static_box({0.5f,0.5f,0.5f},other);
        gpu.add_static_box({0.5f,0.5f,0.5f},other);
    }
    cpu.advance_collision();
    gpu.advance_collision();
    require(cpu.contacts().size()==added+1u &&
            gpu.contacts().size()==cpu.contacts().size() &&
            gpu.contact_edge_index(
                {moving_gpu.back(),fixed_gpu.back()})==retained_edge,
            "Growing source GPU PCM readback lost an existing Sc contact manager");
    require(producer->pcm_pair_upload_bytes()<=
                (added+1u)*(sizeof(physx_gpu::SourcePcmBoxPairNative)+sizeof(std::uint32_t)) &&
            producer->pcm_contact_readback_bytes()==
                (added+1u)*sizeof(physx_gpu::SourcePcmGpuContactStreamNative) &&
            producer->pcm_edge_history_copy_bytes()==12u*324u,
            "PCM pair or packed readback growth lost source manager descriptors");
    check_ordinals();
    bool recycled_element=false;
    for(std::size_t i=0;i<cpu.contacts().size();++i) {
        const auto& prior=cpu.contacts()[i];
        const auto& current=gpu.contacts()[i];
        const auto route=physx_gpu::SourceScDeviceIslandFixture::pcm_element_route(
            *producer,current.pair);
        recycled_element|=route!=current.pair;
        require(prior.pair==current.pair &&
                prior.count==current.count &&
                current.count>0u,
                "Expanded GPU PCM readback changed source Gu manager order/count");
        for(std::uint8_t j=0;j<prior.count;++j)
            require(std::fabs(prior.points[j].separation-
                              current.points[j].separation)<0.002f &&
                    std::fabs(prior.points[j].normal.x-
                              current.points[j].normal.x)<0.002f,
                    "Expanded source GPU PCM stream changed Gu contact geometry");
    }
    require(recycled_element,"PCM fixture did not exercise distinct recycled ElementSim handles");
    // Growing only the EdgeIndex arena must preserve the compact refresh list.
    std::vector<native::GpuPcmBoxPair> current_requests(gpu.contacts().size());
    for(const auto& manager:gpu.contacts())
        current_requests[manager.pcm_result_index]={
            manager.pair.a,manager.pair.b,manager.edge_handle,false};
    std::vector<native::GpuPcmBoxResult> current_results(current_requests.size());
    producer->enqueue_gpu_pcm_box_contacts(current_requests,current_results);
    producer->finish_gpu_pcm_box_contacts();
    producer->commit_gpu_step();
    const auto prior_edge_capacity=producer->device_pcm_touch_capacity();
    producer->enqueue_gpu_pcm_box_contacts(current_requests,current_results,prior_edge_capacity+64u);
    producer->finish_gpu_pcm_box_contacts();
    producer->commit_gpu_step();
    require(producer->pcm_pair_upload_bytes()==0u &&
            producer->device_pcm_touch_capacity()>=prior_edge_capacity+64u,
        "Growing resident PCM routing retransmitted the unchanged refresh list");
    for(std::size_t i=0u;i<current_results.size();++i)
        require(current_results[i].edge==current_requests[i].edge &&
                current_results[i].count()>0u &&
                current_results[i].touch_transition()==native::GpuPcmTouchTransition::Persists,
            "PCM route growth changed surviving refresh identity or touch");

    // Recycle a four-witness box manager as a single-witness sphere manager.
    cpu.set_position(moving_cpu.back(),{57.5f,1.f,0.f});
    gpu.set_position(moving_gpu.back(),{57.5f,1.f,0.f});
    cpu.advance_collision();
    gpu.advance_collision();
    check_transitions(0u,1u);
    const auto sphere_cpu=cpu.add_dynamic_sphere(0.5f,{55.f,1.f,0.f},1.f);
    const auto sphere_gpu=gpu.add_dynamic_sphere(0.5f,{55.f,1.f,0.f},1.f);
    cpu.advance_collision();
    gpu.advance_collision();
    check_transitions(1u,0u);
    check_ordinals();
    require(gpu.contact_edge_index({fixed_gpu.back(),sphere_gpu})==retained_edge,
        "Sphere admission did not recycle the retired box manager");
    const auto sphere_pair=std::find_if(gpu.contacts().begin(),gpu.contacts().end(),
        [&](const auto& contact){return contact.edge_handle==retained_edge;});
    const auto cpu_pair=std::find_if(cpu.contacts().begin(),cpu.contacts().end(),
        [&](const auto& contact){return contact.pair==native::Pair{fixed_cpu.back(),sphere_cpu};});
    require(sphere_pair!=gpu.contacts().end() && cpu_pair!=cpu.contacts().end() &&
            sphere_pair->count==1u && cpu_pair->count==1u &&
            std::fabs(sphere_pair->points[0].separation-
                      cpu_pair->points[0].separation)<0.002f,
        "Recycled PCM manager retained the previous geometry classification");

    // A rejected epoch without a journal leaves a full cache reset pending,
    // even if an empty device epoch is committed before Sc refreshes again.
    producer->invalidate_after_rollback();
    producer->enqueue_gpu_pcm_box_contacts({},{});
    producer->commit_gpu_step();
    cpu.advance_collision(true);
    gpu.advance_collision(true);
    check_transitions(0u,0u);
    check_ordinals();
    require(gpu.contact_edge_index({fixed_gpu.back(),sphere_gpu})==retained_edge,
        "PCM cache rebuild changed committed manager identity");
}

// Sc's dormant contact managers retain their own Gu publication. They
// must not force PCM device fetches when an unrelated manager changes.
void verify_dormant_contact_stream(
    fyzz::compute::Backend backend,const char* sap,const char* pcm) {
    using namespace fyzz;
    native::Scene cpu;
    native::Scene gpu;
    auto owner=std::make_unique<
        physx_gpu::SourceScOwnedGpuBroadphaseNative>(
            backend,load_native_gpu_sap_shaders(backend,sap),
            128u,128u,std::nullopt,
            load_native_gpu_pcm_shaders(backend,pcm));
    auto* producer=owner.get();
    gpu.set_gpu_broadphase(std::move(owner));
    std::array<BodyId,2> dormant_cpu{},dormant_gpu{},support_cpu{},support_gpu{};
    for(std::uint32_t i=0;i<2u;++i) {
        const float x=4.0f*float(i);
        support_cpu[i]=cpu.add_static_box({0.5f,0.5f,0.5f},{x,0.f,0.f});
        support_gpu[i]=gpu.add_static_box({0.5f,0.5f,0.5f},{x,0.f,0.f});
        dormant_cpu[i]=cpu.add_dynamic_box(
            {0.5f,0.5f,0.5f},{x+0.997f,0.f,0.f},1.f);
        dormant_gpu[i]=gpu.add_dynamic_box(
            {0.5f,0.5f,0.5f},{x+0.997f,0.f,0.f},1.f);
        RigidBodyDynamics dynamics{};
        dynamics.gravity_enabled=false;
        cpu.set_dynamics(dormant_cpu[i],dynamics);
        gpu.set_dynamics(dormant_gpu[i],dynamics);
    }
    // Source Dy sleepCheck publishes readiness; accurate IslandSim
    // consumes it on the following step without retiring Sc managers.
    for(std::uint32_t i=0;i<3u &&
        (!gpu.body_is_sleeping(dormant_gpu[0]) ||
         !gpu.body_is_sleeping(dormant_gpu[1]));++i) {
        cpu.step(0.5f);
        gpu.step(0.5f);
    }
    require(gpu.body_is_sleeping(dormant_gpu[0]) &&
            gpu.body_is_sleeping(dormant_gpu[1]) &&
            cpu.body_is_sleeping(dormant_cpu[0]) &&
            cpu.body_is_sleeping(dormant_cpu[1]) &&
            gpu.contacts().size()==2u,
        "Source dormant PCM fixture did not retain two sleeping Gu managers");
    const auto check=[&](std::size_t expected) {
        require(cpu.contacts().size()==expected &&
                gpu.contacts().size()==expected,
            "Dormant Sc GPU PCM changed live manager count");
        for(std::size_t i=0;i<expected;++i) {
            const auto& a=cpu.contacts()[i];
            const auto& b=gpu.contacts()[i];
            require(a.pair==b.pair && a.count==b.count && a.count>0u,
                "Dormant Sc GPU PCM changed Gu touch state");
            for(std::uint8_t j=0;j<a.count;++j)
                require(std::fabs(a.points[j].separation-
                                  b.points[j].separation)<0.002f &&
                        std::fabs(a.points[j].position.x-
                                  b.points[j].position.x)<0.002f &&
                        std::fabs(a.points[j].normal.x-
                                  b.points[j].normal.x)<0.002f,
                    "Dormant Sc GPU PCM lost the prior Gu witness");
        }
        require(cpu.found_contacts().size()==gpu.found_contacts().size() &&
                cpu.lost_contacts().size()==gpu.lost_contacts().size(),
            "Dormant PCM fabricated physical-touch transitions");
    };
    cpu.advance_collision(true);
    gpu.advance_collision(true);
    require(producer->pcm_contact_readback_bytes()==0u &&
            producer->pcm_pair_upload_bytes()==0u,
        "Sleeping Sc contact managers triggered GPU PCM transfer");
    check(2u);
    // An independent awake pair must not make dormant pairs pay the
    // full Sc PCM readback. This exercises sparse original EdgeIndex
    // order while the prior Gu manifolds are still published.
    const BodyId fixed_cpu=cpu.add_static_box(
        {0.5f,0.5f,0.5f},{8.f,0.f,0.f});
    const BodyId fixed_gpu=gpu.add_static_box(
        {0.5f,0.5f,0.5f},{8.f,0.f,0.f});
    const auto awake_cpu=cpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{8.997f,0.f,0.f},1.f);
    const auto awake_gpu=gpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{8.997f,0.f,0.f},1.f);
    require(fixed_cpu==fixed_gpu && awake_cpu==awake_gpu,
        "Sc sparse dormant fixture lost source actor admission order");
    cpu.advance_collision();
    gpu.advance_collision();
    require(producer->pcm_contact_readback_bytes()==
                sizeof(physx_gpu::SourcePcmGpuContactStreamNative) &&
            producer->pcm_edge_history_copy_bytes()==2u*324u &&
            gpu.contacts().size()==3u &&
            !gpu.body_is_sleeping(awake_gpu),
        "Awake Sc manager retransferred dormant GPU PCM manifolds");
    check(3u);
    // NpRigidDynamic::setGlobalPose wakes and invalidates the original
    // Sc manager even on an idempotent pose write. It must reenter the
    // resident GPU Gu cache and fetch exactly one additional manager.
    const auto pose=cpu.body_state(dormant_cpu[0]);
    cpu.set_position(dormant_cpu[0],pose.position);
    gpu.set_position(dormant_gpu[0],pose.position);
    cpu.advance_collision();
    gpu.advance_collision();
    require(!gpu.body_is_sleeping(dormant_gpu[0]) &&
            gpu.body_is_sleeping(dormant_gpu[1]) &&
            producer->pcm_contact_readback_bytes()==
                2u*sizeof(physx_gpu::SourcePcmGpuContactStreamNative) &&
            producer->pcm_edge_history_copy_bytes()==0u,
        "Woken Sc EdgeIndex failed to reenter GPU PCM while another slept");
    check(3u);
    // Moving a static endpoint must wake the old touching body before
    // SAP retires the manager, then unlink both endpoints on retirement.
    cpu.set_position(support_cpu[1],{4.f,3.f,0.f});
    gpu.set_position(support_gpu[1],{4.f,3.f,0.f});
    require(!cpu.body_is_sleeping(dormant_cpu[1]) &&
            !gpu.body_is_sleeping(dormant_gpu[1]),
        "Static pose edit did not wake its touching body");
    cpu.advance_collision();
    gpu.advance_collision();
    check(2u);
    require(gpu.contact_edge_index({support_gpu[1],dormant_gpu[1]})==
                std::numeric_limits<std::uint32_t>::max(),
        "Static pose edit did not retire the separated manager");
    cpu.set_position(support_cpu[1],{4.f,0.f,0.f});
    gpu.set_position(support_gpu[1],{4.f,0.f,0.f});
    cpu.advance_collision();
    gpu.advance_collision();
    check(3u);
}

// Speculative SAP overlap is not a physical Gu touch. Once the dynamic
// actor sleeps, the original zero-touch EdgeIndex can retain that result
// without repeating GPU PCM or downloading an empty contact stream.
void verify_dormant_empty_pcm(
    fyzz::compute::Backend backend,const char* sap,const char* pcm) {
    using namespace fyzz;
    native::Scene cpu,gpu;
    auto owner=std::make_unique<
        physx_gpu::SourceScOwnedGpuBroadphaseNative>(
            backend,load_native_gpu_sap_shaders(backend,sap),
            128u,128u,std::nullopt,
            load_native_gpu_pcm_shaders(backend,pcm));
    auto* producer=owner.get();
    gpu.set_gpu_broadphase(std::move(owner));
    const Vec3 center{1.5f,0.7f,0.f};
    const Vec3 half{1.f,0.1f,0.1f};
    const Quat turn{0.f,0.f,-0.382683432f,0.923879533f};
    const auto fixed_cpu=cpu.add_static_box(half,{0.f,0.f,0.f});
    const auto fixed_gpu=gpu.add_static_box(half,{0.f,0.f,0.f});
    const auto moving_cpu=cpu.add_dynamic_box(half,center,1.f);
    const auto moving_gpu=gpu.add_dynamic_box(half,center,1.f);
    cpu.set_pose(moving_cpu,center,turn);
    gpu.set_pose(moving_gpu,center,turn);
    RigidBodyDynamics dynamics{};
    dynamics.gravity_enabled=false;
    cpu.set_dynamics(moving_cpu,dynamics);
    gpu.set_dynamics(moving_gpu,dynamics);
    const auto check_empty=[&] {
        require(cpu.pairs().size()==1u && gpu.pairs().size()==1u &&
                cpu.contacts().empty() && gpu.contacts().empty() &&
                cpu.found_contacts().empty() && gpu.found_contacts().empty() &&
                cpu.lost_contacts().empty() && gpu.lost_contacts().empty(),
            "Dormant zero-touch source pair lost speculative SAT separation");
    };
    cpu.advance_collision(true);
    gpu.advance_collision(true);
    check_empty();
    const native::Pair separated_pair{fixed_gpu,moving_gpu};
    const auto separated_edge=gpu.contact_edge_index(separated_pair);
    require(separated_edge!=std::numeric_limits<std::uint32_t>::max() &&
            !gpu.contact_edge_connected(separated_pair),
        "Source speculative non-touch pair lost its original Sc EdgeIndex");
    require(producer->pcm_contact_readback_bytes()==
                sizeof(physx_gpu::SourcePcmGpuContactStreamNative),
        "Uninitialized zero-touch Sc edge did not run original GPU PCM");
    for(std::uint32_t i=0u;i<6u &&
        (!cpu.body_is_sleeping(moving_cpu) ||
         !gpu.body_is_sleeping(moving_gpu));++i) {
        cpu.step(0.5f);
        gpu.step(0.5f);
    }
    require(cpu.body_is_sleeping(moving_cpu) &&
            gpu.body_is_sleeping(moving_gpu),
        "Speculative zero-touch pair did not enter source Dy sleep");
    check_empty();
    cpu.advance_collision(true);
    gpu.advance_collision(true);
    check_empty();
    require(producer->pcm_contact_readback_bytes()==0u &&
            producer->pcm_pair_upload_bytes()==0u,
        "Cached non-touching sleeping Sc pair repeated GPU PCM readback");
    // An authored static-shape edit invalidates PCM even when the
    // dynamic partner remains asleep. Resolve and cache the same zero
    // result, then verify the next dormant frame needs no GPU readback.
    cpu.set_position(fixed_cpu,{0.f,0.f,0.f});
    gpu.set_position(fixed_gpu,{0.f,0.f,0.f});
    cpu.advance_collision(true);
    gpu.advance_collision(true);
    check_empty();
    require(gpu.body_is_sleeping(moving_gpu) &&
            producer->pcm_contact_readback_bytes()==
                sizeof(physx_gpu::SourcePcmGpuContactStreamNative),
        "Static Sc cache reset did not refresh zero-touch GPU PCM");
    cpu.advance_collision(true);
    gpu.advance_collision(true);
    require(producer->pcm_contact_readback_bytes()==0u,
        "Unchanged zero-touch Sc manager did not resume dormant reuse");
    // A separate active touching manager must not requeue the dormant
    // negative-contact manager or shift the source Gu edge ordinal.
    cpu.add_static_box({0.5f,0.5f,0.5f},{5.f,0.f,0.f});
    gpu.add_static_box({0.5f,0.5f,0.5f},{5.f,0.f,0.f});
    cpu.add_dynamic_box({0.5f,0.5f,0.5f},{5.997f,0.f,0.f},1.f);
    gpu.add_dynamic_box({0.5f,0.5f,0.5f},{5.997f,0.f,0.f},1.f);
    cpu.advance_collision(true);
    gpu.advance_collision(true);
    require(cpu.pairs().size()==2u && gpu.pairs().size()==2u &&
            cpu.contacts().size()==1u && gpu.contacts().size()==1u &&
            cpu.contacts()[0].pair==gpu.contacts()[0].pair &&
            producer->pcm_contact_readback_bytes()==
                sizeof(physx_gpu::SourcePcmGpuContactStreamNative),
        "Awake Sc manager requeued dormant zero-touch GPU PCM");
    // NpRigidDynamic::setGlobalPose wakes and invalidates the original
    // zero-touch manager even on an idempotent write. Both active pairs
    // now occupy the original ordered GPU PCM stream.
    cpu.set_position(moving_cpu,center);
    gpu.set_position(moving_gpu,center);
    cpu.advance_collision(true);
    gpu.advance_collision(true);
    require(!gpu.body_is_sleeping(moving_gpu) &&
            cpu.pairs().size()==gpu.pairs().size() &&
            cpu.contacts().size()==gpu.contacts().size() &&
            cpu.contacts().size()==1u &&
            producer->pcm_contact_readback_bytes()==
                2u*sizeof(physx_gpu::SourcePcmGpuContactStreamNative),
        "Woken zero-touch Sc manager did not reenter ordered GPU PCM");
    require(gpu.contact_edge_index(separated_pair)==separated_edge &&
            !gpu.contact_edge_connected(separated_pair),
        "Dormant negative-contact reuse replaced the original Sc edge");
    // The same original manager must now publish a real Gu contact
    // after an authored pose change. A stale negative result would hide
    // the new physical touch despite the speculative edge surviving.
    cpu.set_pose(moving_cpu,{0.5f,0.f,0.f},{});
    gpu.set_pose(moving_gpu,{0.5f,0.f,0.f},{});
    cpu.advance_collision(true);
    gpu.advance_collision(true);
    require(cpu.contacts().size()==2u && gpu.contacts().size()==2u &&
            gpu.contact_edge_index(separated_pair)==separated_edge &&
            gpu.contact_edge_connected(separated_pair) &&
            cpu.found_contacts().size()==gpu.found_contacts().size() &&
            producer->pcm_contact_readback_bytes()==
                2u*sizeof(physx_gpu::SourcePcmGpuContactStreamNative),
        "Authored Sc shape motion failed to turn cached absence into GPU touch");
}

// Coupled box contacts exercise source Sc manager identity and Dy's
// real contact partition/PGS path across multiple dependent bodies.
void verify_coupled_rigid_stack(
    fyzz::compute::Backend backend,const char* sap,const char* pcm) {
    using namespace fyzz;
    native::Scene cpu;
    native::Scene gpu;
    auto owner=std::make_unique<physx_gpu::SourceScOwnedGpuBroadphaseNative>(
        backend,load_native_gpu_sap_shaders(backend,sap),
        128u,128u,std::nullopt,
        load_native_gpu_pcm_shaders(backend,pcm));
    auto* producer=owner.get();
    gpu.set_gpu_broadphase(std::move(owner));
    cpu.add_static_box({0.5f,0.5f,0.5f},{0.f,-0.5f,0.f});
    const BodyId fixed_gpu=gpu.add_static_box(
        {0.5f,0.5f,0.5f},{0.f,-0.5f,0.f});
    std::array<BodyId,3> dynamic_cpu{},dynamic_gpu{};
    for(std::size_t i=0;i<dynamic_cpu.size();++i) {
        const Vec3 position{0.f,0.4f+0.9f*float(i),0.f};
        dynamic_cpu[i]=cpu.add_dynamic_box(
            {0.5f,0.5f,0.5f},position,1.f);
        dynamic_gpu[i]=gpu.add_dynamic_box(
            {0.5f,0.5f,0.5f},position,1.f);
    }
    constexpr float dt=1.f/120.f;
    bool coupled=false;
    for(std::uint32_t frame=0u;frame<12u;++frame) {
        cpu.step(dt);
        gpu.step(dt);
        if(frame==0u)
            native::GpuPcmFrictionAnchorFixture::verify_early_speculative_admission(
                cpu,gpu);
        require(cpu.pairs().size()==gpu.pairs().size() &&
                cpu.contacts().size()==gpu.contacts().size(),
                "GPU coupled rigid stack lost Sc contact-manager parity");
        for(const auto& contact:gpu.contacts())
            if(contact.pair.a!=fixed_gpu &&
               contact.pair.b!=fixed_gpu && contact.count>0u)
                coupled=true;
        for(std::size_t i=0;i<dynamic_cpu.size();++i) {
            const auto a=cpu.body_state(dynamic_cpu[i]);
            const auto b=gpu.body_state(dynamic_gpu[i]);
            require(std::fabs(a.position.x-b.position.x)<0.025f &&
                    std::fabs(a.position.y-b.position.y)<0.025f &&
                    std::fabs(a.position.z-b.position.z)<0.025f &&
                    std::fabs(a.velocity.x-b.velocity.x)<0.025f &&
                    std::fabs(a.velocity.y-b.velocity.y)<0.025f &&
                    std::fabs(a.velocity.z-b.velocity.z)<0.025f,
                    "GPU coupled rigid stack diverged from source Sc/Dy motion");
        }
        // CPU-owned island topology remains source-equivalent while
        // GPU Dy consumes its compact task and descriptor stream.
        for(std::size_t i=0;i<dynamic_cpu.size();++i)
            for(std::size_t j=i+1u;j<dynamic_cpu.size();++j) {
                const auto ca=dynamic_cpu[i],cb=dynamic_cpu[j];
                const auto ga=dynamic_gpu[i],gb=dynamic_gpu[j];
                require(
                    (cpu.accurate_island_id(ca)==cpu.accurate_island_id(cb))==
                    (gpu.accurate_island_id(ga)==gpu.accurate_island_id(gb)) &&
                    (cpu.speculative_island_id(ca)==cpu.speculative_island_id(cb))==
                    (gpu.speculative_island_id(ga)==gpu.speculative_island_id(gb)),
                    "GPU scene diverged from source Sc island membership");
            }
        require(gpu.solved_result_frame()==gpu.frame_index(),
                "GPU coupled rigid stack did not complete Dy solve");
    }
    require(coupled,
            "GPU coupled rigid stack never admitted dynamic-dynamic contacts");
}

void verify_world_device_island_admission(
    fyzz::compute::Backend backend,const char* sap,
    const char* pcm,const char* dy_shader) {
    using namespace fyzz;
    auto shader=load_native_gpu_dy_shaders(backend,dy_shader);
    WorldOptions options{ExecutionMode::NativePortableGpu};
    require(options.gpu_device_island_admission,
        "Portable GPU worlds must enable source device admission");
    auto gpu=create_native_gpu_world(
        backend,load_native_gpu_sap_shaders(backend,sap),
        load_native_gpu_pcm_shaders(backend,pcm),std::move(shader),options);
    World cpu(WorldOptions{ExecutionMode::NativeCpu});
    const auto ca=cpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{0.f,0.83f,0.f},1.f);
    const auto ga=gpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{0.f,0.83f,0.f},1.f);
    cpu.add_static_box({0.5f,0.5f,0.5f},{0.f,0.f,0.f});
    gpu.add_static_box({0.5f,0.5f,0.5f},{0.f,0.f,0.f});
    const auto cb=cpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{0.f,1.66f,0.f},1.f);
    const auto gb=gpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{0.f,1.66f,0.f},1.f);
    cpu.add_center_distance_constraint(ca,cb,0.83f);
    gpu.add_center_distance_constraint(ga,gb,0.83f);
    for(unsigned step=0;step<4u;++step) {
        cpu.step(1.f/120.f);
        gpu.step(1.f/120.f);
        for(const auto [reference,actual]:
            {std::pair{ca,ga},std::pair{cb,gb}}) {
            const auto a=cpu.body_state(reference);
            const auto b=gpu.body_state(actual);
            require(std::fabs(a.position.y-b.position.y)<0.03f &&
                    std::fabs(a.velocity.y-b.velocity.y)<0.03f,
                "Native GPU World lost resident Sc/Dy contact response");
        }
    }
}

void verify_gpu_single_island_hybrid_solver(
    fyzz::compute::Backend backend,const char* sap,
    const char* pcm,const char* dy_shader,bool resident_admission=false) {
    using namespace fyzz;
    auto shader=load_native_gpu_dy_shaders(backend,dy_shader);
    native::Scene cpu,gpu;
    auto owner=std::make_unique<physx_gpu::SourceScOwnedGpuBroadphaseNative>(
        backend,load_native_gpu_sap_shaders(backend,sap),
        128u,128u,std::nullopt,
        load_native_gpu_pcm_shaders(backend,pcm),std::move(shader));
    auto* producer=owner.get();
    gpu.set_gpu_broadphase(std::move(owner));
    gpu.set_gpu_dy_device_admission_enabled(resident_admission);
    cpu.add_static_box({0.5f,0.5f,0.5f},{0.f,0.f,0.f});
    gpu.add_static_box({0.5f,0.5f,0.5f},{0.f,0.f,0.f});
    std::array<BodyId,2> a{},b{};
    for(std::size_t i=0;i<a.size();++i) {
        const Vec3 p{0.f,0.83f+float(i)*0.83f,0.f};
        a[i]=cpu.add_dynamic_box({0.5f,0.5f,0.5f},p,1.f);
        b[i]=gpu.add_dynamic_box({0.5f,0.5f,0.5f},p,1.f);
    }
    // The joint preserves one responding island while independent
    // free-flight actors exercise CPU task grouping without GPU graph work.
    cpu.create_center_distance_constraint(a[0],a[1],0.83f);
    gpu.create_center_distance_constraint(b[0],b[1],0.83f);
    BodyId separate_cpu=0u,separate_gpu=0u;
    if(resident_admission) {
        cpu.add_static_box({0.5f,0.5f,0.5f},{5.f,0.f,0.f});
        gpu.add_static_box({0.5f,0.5f,0.5f},{5.f,0.f,0.f});
        separate_cpu=cpu.add_dynamic_box(
            {0.5f,0.5f,0.5f},{5.f,0.83f,0.f},1.f);
        separate_gpu=gpu.add_dynamic_box(
            {0.5f,0.5f,0.5f},{5.f,0.83f,0.f},1.f);
    }
    constexpr unsigned free_count=8u;
    std::array<BodyId,free_count+1u> free_cpu{},free_gpu{};
    RigidBodyDynamics free_dynamics{};
    free_dynamics.gravity_enabled=false;
    const auto add_free=[&](unsigned i) {
        const Vec3 p{20.f+4.f*float(i),5.f,0.f};
        free_cpu[i]=cpu.add_dynamic_box({0.3f,0.3f,0.3f},p,1.f);
        free_gpu[i]=gpu.add_dynamic_box({0.3f,0.3f,0.3f},p,1.f);
        cpu.set_dynamics(free_cpu[i],free_dynamics);
        gpu.set_dynamics(free_gpu[i],free_dynamics);
        cpu.set_velocity(free_cpu[i],{0.25f,0.f,0.f});
        gpu.set_velocity(free_gpu[i],{0.25f,0.f,0.f});
    };
    for(unsigned i=0u;i<free_count;++i)add_free(i);
    bool saw_pcm_contact=false,saw_retained_dynamic_refs=false;
    for(unsigned frame=0u;frame<6u;++frame) {
        if(resident_admission && frame==2u)add_free(free_count);
        const auto free_sources=free_count+unsigned(resident_admission && frame>=2u);
        cpu.step(1.f/120.f);
        gpu.step(1.f/120.f);
        const auto schedule=producer->dy_launch_stats();
        saw_retained_dynamic_refs|=schedule.retained_dynamic_contact_refs!=0u;
        if(resident_admission) {
            require(native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(gpu) &&
                    !native::GpuPcmFrictionAnchorFixture::has_early_speculative_publication(gpu),
                "Compact device integration waited for host free-flight admission");
            native::GpuPcmFrictionAnchorFixture::
                verify_pre_witness_device_admission(gpu);
        }
        saw_pcm_contact|=producer->dy_pcm_device_contact_rows()>0u;
        for(const auto& contact:gpu.contacts())
            for(const auto& point:contact.points)
                require(std::isfinite(point.position.x) &&
                        std::isfinite(point.position.y) &&
                        std::isfinite(point.position.z) &&
                        std::isfinite(point.separation) &&
                        point.position.y>0.1f,
                    "GPU Dy returned unpublished PCM world witnesses");
        require(gpu.largest_accurate_island_size()==2u &&
                cpu.contacts().size()==gpu.contacts().size() &&
                gpu.active_accurate_island_count()>1u &&
                producer->dy_gpu_integrated_body_count()==
                    2u+free_sources+(resident_admission?1u:0u) &&
                schedule.device_colored_tasks>0u &&
                schedule.device_colored_descriptors>0u &&
                schedule.host_descriptor_inputs==
                    (resident_admission?0u:schedule.device_colored_descriptors) &&
                schedule.device_island_indirect_dispatches==
                    (resident_admission?1u:0u) &&
                (resident_admission
                    ?schedule.device_admitted_tasks>=2u &&
                     schedule.device_admitted_descriptors>=2u
                    :schedule.device_admitted_tasks==0u),
            "Accurate islands did not use the selected numerical task admission");
        for(std::size_t i=0;i<a.size();++i)
            test::compound_compare_state(
                gpu.body_state(b[i]),cpu.body_state(a[i]),0.03f,
                "Single-island hybrid GPU Dy diverged from CPU PGS");
        if(resident_admission)
            test::compound_compare_state(
                gpu.body_state(separate_gpu),cpu.body_state(separate_cpu),
                0.03f,"Device-admitted independent contact island diverged");
        for(unsigned i=0u;i<free_sources;++i)
            test::compound_compare_state(
                gpu.body_state(free_gpu[i]),cpu.body_state(free_cpu[i]),
                0.003f,"Hybrid GPU free-flight integration diverged");
        if(frame==0u)
            std::cout<<"FYZZXYZZY_METRIC suite=sc_pcm case=single_island"
                     <<" dy_dispatches="<<schedule.dispatches
                     <<" island_indirect_dispatches="
                     <<schedule.device_island_indirect_dispatches
                     <<" descriptor_upload_bytes="
                     <<schedule.source_descriptor_upload_bytes<<'\n';
    }
    require(saw_pcm_contact,
        "Single-island hybrid solver never processed GPU PCM contacts");
    require(!resident_admission || saw_retained_dynamic_refs,
        "Stable dynamic contact sources rebuilt their deferred endpoint tags");
}
// One connected island reuses its pre-witness source graph even when
// Sc's host task grouping would produce the same number of tasks.
void verify_connected_pre_witness_island_admission(
    fyzz::compute::Backend backend,const char* sap,
    const char* pcm,const char* dy_shader) {
    using namespace fyzz;
    auto shader=load_native_gpu_dy_shaders(backend,dy_shader);
    native::Scene cpu,gpu;
    auto owner=std::make_unique<
        physx_gpu::SourceScOwnedGpuBroadphaseNative>(
        backend,load_native_gpu_sap_shaders(backend,sap),
        128u,128u,std::nullopt,
        load_native_gpu_pcm_shaders(backend,pcm),std::move(shader));
    auto* producer=owner.get();
    gpu.set_gpu_broadphase(std::move(owner));
    gpu.set_gpu_dy_device_admission_enabled(true);
    cpu.add_static_box({0.5f,0.5f,0.5f},{0.f,0.f,0.f});
    gpu.add_static_box({0.5f,0.5f,0.5f},{0.f,0.f,0.f});
    std::array<BodyId,2> cpu_ids{},gpu_ids{};
    for(std::size_t i=0u;i<cpu_ids.size();++i) {
        const Vec3 position{0.f,0.83f+0.83f*float(i),0.f};
        cpu_ids[i]=cpu.add_dynamic_box(
            {0.5f,0.5f,0.5f},position,1.f);
        gpu_ids[i]=gpu.add_dynamic_box(
            {0.5f,0.5f,0.5f},position,1.f);
    }
    cpu.create_center_distance_constraint(cpu_ids[0],cpu_ids[1],0.83f);
    gpu.create_center_distance_constraint(gpu_ids[0],gpu_ids[1],0.83f);
    // A zero-impulse dynamic bridge connects a second responding region
    // without contributing contact response rows of its own.
    const auto add_bridge=[](native::Scene& scene) {
        scene.add_static_box({0.5f,0.5f,0.5f},{1.8f,0.f,0.f});
        const auto bridge=scene.add_dynamic_box(
            {0.5f,0.5f,0.5f},{0.9f,0.83f,0.f},1.f);
        const auto responding=scene.add_dynamic_box(
            {0.5f,0.5f,0.5f},{1.8f,0.83f,0.f},1.f);
        RigidBodyDynamics dynamics{};
        dynamics.gravity_enabled=false;
        dynamics.max_contact_impulse=0.f;
        scene.set_dynamics(bridge,dynamics);
        scene.set_velocity(bridge,{0.02f,0.f,0.f});
        return std::array<BodyId,2>{bridge,responding};
    };
    const auto bridge_cpu=add_bridge(cpu),bridge_gpu=add_bridge(gpu);
    std::array<BodyId,2> free_cpu{},free_gpu{};
    for(std::uint32_t frame=0u;frame<5u;++frame) {
        const auto free_count=std::min<std::size_t>(frame,free_gpu.size());
        if(frame && frame<=free_gpu.size()) {
            const auto i=frame-1u;
            const Vec3 position{20.f+5.f*float(i),5.f,0.f};
            free_cpu[i]=cpu.add_dynamic_box({0.25f,0.25f,0.25f},position,1.f);
            free_gpu[i]=gpu.add_dynamic_box({0.25f,0.25f,0.25f},position,1.f);
            // Repeated authored activation must not duplicate free-body sources.
            for(unsigned edit=0u;edit<3u;++edit) {
                cpu.set_velocity(free_cpu[i],{1.f,0.f,0.f});
                gpu.set_velocity(free_gpu[i],{1.f,0.f,0.f});
            }
        }
        if(frame)
            native::GpuPcmFrictionAnchorFixture::poison_integration_scratch(gpu);
        cpu.step(1.f/120.f);
        gpu.step(1.f/120.f);
        if(frame)
            native::GpuPcmFrictionAnchorFixture::
                verify_integration_scratch_reused(gpu);
        if(!native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(gpu))
            throw std::runtime_error(
                "Compact awake numerical work waited for PCM publication at frame "+
                std::to_string(frame));
        native::GpuPcmFrictionAnchorFixture::
            verify_pre_witness_device_admission(gpu);
        native::GpuPcmFrictionAnchorFixture::
            verify_device_numerical_response_ownership(gpu);
        const auto stats=producer->dy_launch_stats();
        const auto root=gpu.accurate_island_id(gpu_ids[0]);
        const auto expected_descriptors=frame<3u?4u:
            native::GpuPcmFrictionAnchorFixture::cpu_responding_descriptor_count(cpu);
        if(gpu.contacts().size()!=cpu.contacts().size() ||
           stats.device_island_indirect_dispatches!=1u ||
           stats.device_admitted_tasks!=1u ||
           stats.device_admitted_bodies!=4u ||
           stats.device_admitted_descriptors!=expected_descriptors ||
           producer->dy_gpu_integrated_body_count()!=4u+free_count ||
           root!=gpu.accurate_island_id(gpu_ids[1]) ||
           root!=gpu.accurate_island_id(bridge_gpu[0]) ||
           root!=gpu.accurate_island_id(bridge_gpu[1]))
            throw std::runtime_error(
                "Connected bridge admission mismatch: frame="+std::to_string(frame)+
                " cpu_contacts="+std::to_string(cpu.contacts().size())+
                " gpu_contacts="+std::to_string(gpu.contacts().size())+
                " launches="+std::to_string(stats.device_island_indirect_dispatches)+
                " tasks="+std::to_string(stats.device_admitted_tasks)+
                " bodies="+std::to_string(stats.device_admitted_bodies)+
                " descriptors="+std::to_string(stats.device_admitted_descriptors)+
                " expected_descriptors="+std::to_string(expected_descriptors)+
                " integrated="+std::to_string(producer->dy_gpu_integrated_body_count())+
                " roots="+std::to_string(root)+","+
                    std::to_string(gpu.accurate_island_id(gpu_ids[1]))+","+
                    std::to_string(gpu.accurate_island_id(bridge_gpu[0]))+","+
                    std::to_string(gpu.accurate_island_id(bridge_gpu[1])));
        for(std::size_t i=0u;i<free_count;++i)
            test::compound_compare_state(
                gpu.body_state(free_gpu[i]),cpu.body_state(free_cpu[i]),0.003f,
                "Independent free-flight source diverged during early solve");
        for(std::size_t i=0u;i<bridge_gpu.size();++i)
            test::compound_compare_state(
                gpu.body_state(bridge_gpu[i]),cpu.body_state(bridge_cpu[i]),
                0.03f,"Response-disabled bridge motion diverged from CPU PGS");
        for(std::size_t i=0u;i<cpu_ids.size();++i)
            test::compound_compare_state(
                gpu.body_state(gpu_ids[i]),cpu.body_state(cpu_ids[i]),
                0.03f,"Connected resident GPU island diverged from CPU PGS");
    }
}
// A one-body contact can use the same pre-witness graph as multi-body
// islands; a speculative pair without physical touch cannot create Dy work.
void verify_single_body_pre_witness_contact(
    fyzz::compute::Backend backend,const char* sap,
    const char* pcm,const char* dy_shader) {
    using namespace fyzz;
    auto shader=load_native_gpu_dy_shaders(backend,dy_shader);
    native::Scene cpu,gpu;
    auto owner=std::make_unique<
        physx_gpu::SourceScOwnedGpuBroadphaseNative>(
        backend,load_native_gpu_sap_shaders(backend,sap),
        128u,128u,std::nullopt,
        load_native_gpu_pcm_shaders(backend,pcm),shader);
    auto* producer=owner.get();
    gpu.set_gpu_broadphase(std::move(owner));
    gpu.set_gpu_dy_device_admission_enabled(true);
    cpu.add_static_box({0.5f,0.5f,0.5f},{0.f,0.f,0.f});
    gpu.add_static_box({0.5f,0.5f,0.5f},{0.f,0.f,0.f});
    const auto cpu_body=cpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{0.f,0.83f,0.f},1.f);
    const auto gpu_body=gpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{0.f,0.83f,0.f},1.f);
    for(std::uint32_t frame=0u;frame<3u;++frame) {
        cpu.step(1.f/120.f);
        gpu.step(1.f/120.f);
        native::GpuPcmFrictionAnchorFixture::
            verify_pre_witness_device_admission(gpu);
        native::GpuPcmFrictionAnchorFixture::
            verify_device_numerical_response_ownership(gpu);
        const auto stats=producer->dy_launch_stats();
        require(gpu.pairs().size()==1u &&
                gpu.contacts().size()==1u &&
                cpu.contacts().size()==1u &&
                stats.device_island_indirect_dispatches==1u &&
                stats.device_admitted_tasks==1u &&
                stats.device_admitted_descriptors==1u &&
                gpu.solved_normal_impulses().size()==
                    cpu.solved_normal_impulses().size(),
            "Single-body PCM contact did not retain device numerical admission");
        test::compound_compare_state(
            gpu.body_state(gpu_body),cpu.body_state(cpu_body),0.03f,
            "Single-body resident GPU contact diverged from CPU PGS");
    }

    native::Scene empty_cpu,empty_gpu;
    auto empty_owner=std::make_unique<
        physx_gpu::SourceScOwnedGpuBroadphaseNative>(
        backend,load_native_gpu_sap_shaders(backend,sap),
        128u,128u,std::nullopt,
        load_native_gpu_pcm_shaders(backend,pcm),std::move(shader));
    auto* empty_producer=empty_owner.get();
    empty_gpu.set_gpu_broadphase(std::move(empty_owner));
    empty_gpu.set_gpu_dy_device_admission_enabled(true);
    const auto dormant_cpu=empty_cpu.add_dynamic_box(
        {0.25f,0.25f,0.25f},{30.f,5.f,0.f},1.f);
    const auto dormant_gpu=empty_gpu.add_dynamic_box(
        {0.25f,0.25f,0.25f},{30.f,5.f,0.f},1.f);
    RigidBodyDynamics dormant_dynamics{};
    dormant_dynamics.gravity_enabled=false;
    empty_cpu.set_dynamics(dormant_cpu,dormant_dynamics);
    empty_gpu.set_dynamics(dormant_gpu,dormant_dynamics);
    for(unsigned i=0u;i<3u &&
        (!empty_cpu.body_is_sleeping(dormant_cpu) ||
         !empty_gpu.body_is_sleeping(dormant_gpu));++i) {
        empty_cpu.step(0.5f);
        empty_gpu.step(0.5f);
    }
    require(empty_cpu.body_is_sleeping(dormant_cpu) &&
            empty_gpu.body_is_sleeping(dormant_gpu),
        "Independent integration source did not enter sleep");
    const Vec3 center{10.f,1.f,0.f};
    const Vec3 other{11.08f,2.08f,0.f};
    const Quat tilt{0.f,0.f,0.382683432f,0.923879533f};
    const auto expected=empty_cpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},center,1.f);
    const auto actual=empty_gpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},center,1.f);
    const auto fixed_cpu=empty_cpu.add_static_box(
        {0.5f,0.5f,0.5f},other);
    const auto fixed_gpu=empty_gpu.add_static_box(
        {0.5f,0.5f,0.5f},other);
    empty_cpu.set_pose(fixed_cpu,other,tilt);
    empty_gpu.set_pose(fixed_gpu,other,tilt);
    RigidBodyDynamics dynamics{};
    dynamics.gravity_enabled=false;
    empty_cpu.set_dynamics(expected,dynamics);
    empty_gpu.set_dynamics(actual,dynamics);
    empty_cpu.step(1.f/120.f);
    empty_gpu.step(1.f/120.f);
    const auto stats=empty_producer->dy_launch_stats();
    require(empty_gpu.pairs().size()==1u &&
            empty_gpu.contacts().empty() &&
            empty_cpu.contacts().empty() &&
            stats.device_admitted_tasks==0u &&
            stats.device_admitted_descriptors==0u,
        "Non-touching PCM candidate incorrectly admitted one-body Dy work");
    test::compound_compare_state(
        empty_gpu.body_state(actual),empty_cpu.body_state(expected),0.003f,
        "Non-touching PCM candidate changed free-flight motion");

    // An actual contact exercises early numerical admission without
    // allocating an integration slot for the unrelated sleeping actor.
    const Vec3 contact_pose{10.f,0.17f,0.f};
    empty_cpu.set_pose(fixed_cpu,contact_pose,{});
    empty_gpu.set_pose(fixed_gpu,contact_pose,{});
    for(unsigned frame=0u;frame<2u;++frame) {
        if(frame==1u) {
            empty_cpu.set_velocity(dormant_cpu,{1.f,0.f,0.f});
            empty_gpu.set_velocity(dormant_gpu,{1.f,0.f,0.f});
        }
        empty_cpu.step(1.f/120.f);
        empty_gpu.step(1.f/120.f);
        const auto admission=empty_producer->dy_launch_stats();
        native::GpuPcmFrictionAnchorFixture::verify_compact_body_results(empty_gpu,admission);
        if(!native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(empty_gpu) ||
           empty_gpu.contacts().size()!=1u ||
           empty_cpu.contacts().size()!=1u ||
           admission.device_island_indirect_dispatches!=1u ||
           admission.device_admitted_tasks!=1u ||
           admission.device_admitted_bodies!=1u ||
           admission.device_admitted_descriptors!=1u ||
           empty_producer->dy_gpu_integrated_body_count()!=1u+frame)
            throw std::runtime_error(
                "Independent dormant admission mismatch: frame="+
                std::to_string(frame)+
                " early="+std::to_string(native::GpuPcmFrictionAnchorFixture::
                    has_prewitness_solve(empty_gpu))+
                " cpu_contacts="+std::to_string(empty_cpu.contacts().size())+
                " gpu_contacts="+std::to_string(empty_gpu.contacts().size())+
                " launches="+std::to_string(admission.device_island_indirect_dispatches)+
                " tasks="+std::to_string(admission.device_admitted_tasks)+
                " bodies="+std::to_string(admission.device_admitted_bodies)+
                " descriptors="+std::to_string(admission.device_admitted_descriptors)+
                " integrated="+std::to_string(empty_producer->dy_gpu_integrated_body_count()));
        require(empty_cpu.body_is_sleeping(dormant_cpu)==(frame==0u) &&
                empty_gpu.body_is_sleeping(dormant_gpu)==(frame==0u),
            "Independent dormant actor changed activation incorrectly");
        test::compound_compare_state(
            empty_gpu.body_state(dormant_gpu),empty_cpu.body_state(dormant_cpu),
            0.003f,"Independent dormant or reactivated source diverged");
        test::compound_compare_state(
            empty_gpu.body_state(actual),empty_cpu.body_state(expected),
            0.03f,"Contact motion diverged alongside independent dormant source");
    }
}
// One PCM manager and two disconnected joint-only islands admit
// three independent numerical tasks before Sc joins contact witnesses.
void verify_single_pcm_joint_island_admission(
    fyzz::compute::Backend backend,const char* sap,
    const char* pcm,const char* dy_shader) {
    using namespace fyzz;
    auto shader=load_native_gpu_dy_shaders(backend,dy_shader);
    native::Scene cpu,gpu;
    // Match device island-local iteration counts in the CPU reference.
    cpu.set_enhanced_determinism(true);
    auto owner=std::make_unique<
        physx_gpu::SourceScOwnedGpuBroadphaseNative>(
            backend,load_native_gpu_sap_shaders(backend,sap),
            128u,128u,std::nullopt,
            load_native_gpu_pcm_shaders(backend,pcm),std::move(shader));
    auto* producer=owner.get();
    gpu.set_gpu_broadphase(std::move(owner));
    gpu.set_gpu_dy_device_admission_enabled(true);
    cpu.add_static_box({0.5f,0.5f,0.5f},{0.f,0.f,0.f});
    gpu.add_static_box({0.5f,0.5f,0.5f},{0.f,0.f,0.f});
    const auto contact_cpu=cpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{0.f,0.83f,0.f},1.f);
    const auto contact_gpu=gpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{0.f,0.83f,0.f},1.f);
    std::array<BodyId,4> joints_cpu{},joints_gpu{};
    for(std::uint32_t i=0u;i<4u;++i) {
        const Vec3 center{10.f+float(i/2u)*10.f+
            float(i%2u)*3.f,4.f,0.f};
        joints_cpu[i]=cpu.add_dynamic_box(
            {0.3f,0.3f,0.3f},center,1.f);
        joints_gpu[i]=gpu.add_dynamic_box(
            {0.3f,0.3f,0.3f},center,1.f);
        RigidBodyDynamics dynamics{};
        dynamics.gravity_enabled=false;
        cpu.set_dynamics(joints_cpu[i],dynamics);
        gpu.set_dynamics(joints_gpu[i],dynamics);
    }
    for(std::size_t i=0u;i<joints_cpu.size();i+=2u) {
        cpu.create_center_distance_constraint(
            joints_cpu[i],joints_cpu[i+1u],2.8f);
        gpu.create_center_distance_constraint(
            joints_gpu[i],joints_gpu[i+1u],2.8f);
    }
    // This speculative PCM overlap has no physical touch. Sc's device
    // task stream must exclude it without a host-authored endpoint row.
    constexpr Vec3 empty_center{40.f,1.f,0.f};
    constexpr Vec3 empty_other{41.08f,2.08f,0.f};
    constexpr Quat empty_tilt{0.f,0.f,0.382683432f,0.923879533f};
    const auto empty_cpu=cpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},empty_center,1.f);
    const auto empty_gpu=gpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},empty_center,1.f);
    const auto fixed_cpu=cpu.add_static_box(
        {0.5f,0.5f,0.5f},empty_other);
    const auto fixed_gpu=gpu.add_static_box(
        {0.5f,0.5f,0.5f},empty_other);
    cpu.set_pose(fixed_cpu,empty_other,empty_tilt);
    gpu.set_pose(fixed_gpu,empty_other,empty_tilt);
    RigidBodyDynamics no_gravity{};
    no_gravity.gravity_enabled=false;
    cpu.set_dynamics(empty_cpu,no_gravity);
    gpu.set_dynamics(empty_gpu,no_gravity);
    const auto free_cpu=cpu.add_dynamic_box({0.5f,0.5f,0.5f},{60.f,5.f,0.f},1.f);
    const auto free_gpu=gpu.add_dynamic_box({0.5f,0.5f,0.5f},{60.f,5.f,0.f},1.f);
    cpu.set_dynamics(free_cpu,no_gravity);
    gpu.set_dynamics(free_gpu,no_gravity);
    cpu.set_velocity(free_cpu,{1.f,0.f,0.f});
    gpu.set_velocity(free_gpu,{1.f,0.f,0.f});
    const auto extra_cpu=cpu.add_dynamic_box({0.5f,0.5f,0.5f},empty_other,1.f);
    const auto extra_gpu=gpu.add_dynamic_box({0.5f,0.5f,0.5f},empty_other,1.f);
    cpu.set_pose(extra_cpu,empty_other,empty_tilt);
    gpu.set_pose(extra_gpu,empty_other,empty_tilt);
    cpu.set_kinematic(extra_cpu,true);
    gpu.set_kinematic(extra_gpu,true);
    cpu.set_shape_simulation_enabled(extra_cpu,false);
    gpu.set_shape_simulation_enabled(extra_gpu,false);
    std::uint64_t graph_revision=0u,wake_revision=0u;
    for(std::uint32_t frame=0u;frame<3u;++frame) {
        if(frame==1u) {
            cpu.set_position(free_cpu,{60.f,6.f,0.f});
            gpu.set_position(free_gpu,{60.f,6.f,0.f});
        }else if(frame==2u) {
            RigidBodyDynamics iterations{};
            iterations.gravity_enabled=false;
            iterations.position_iterations=6u;
            cpu.set_dynamics(joints_cpu[0],iterations);
            gpu.set_dynamics(joints_gpu[0],iterations);
            cpu.update_mass_properties(joints_cpu[0],1.5f);
            gpu.update_mass_properties(joints_gpu[0],1.5f);
        }
        cpu.step(1.f/120.f);
        gpu.step(1.f/120.f);
        native::GpuPcmFrictionAnchorFixture::
            verify_pre_witness_device_admission(gpu);
        native::GpuPcmFrictionAnchorFixture::
            verify_device_numerical_response_ownership(gpu);
        require(native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(gpu) &&
                !native::GpuPcmFrictionAnchorFixture::has_early_speculative_publication(gpu),
            "Compact mixed device graph depended on host speculative publication");
        const auto stats=producer->dy_launch_stats();
        if(frame==1u)
            require(!native::GpuPcmFrictionAnchorFixture::reused_activity(gpu) &&
                    native::GpuPcmFrictionAnchorFixture::prewitness_actor_bypasses(gpu)<
                        producer->dy_gpu_integrated_body_count(),
                "Activity establishment did not exercise an authored pose upload");
        if(frame==2u)
            require(native::GpuPcmFrictionAnchorFixture::reused_activity(gpu),
                "Authored pose upload invalidated established activity ownership");
        test::compound_compare_state(gpu.body_state(free_gpu),
            cpu.body_state(free_cpu),0.003f,
            "Authored pose upload changed independent motion");
        require(native::GpuPcmFrictionAnchorFixture::prepared_joint_admission(gpu)==0u &&
                stats.joint_admission_validation_visits==0u &&
                stats.joint_admission_upload_bytes==
                    (frame==0u?3u*sizeof(std::uint32_t):0u),
            "Dy revisited retained joint admission after actor-only mutations");
        const auto revision=native::GpuPcmFrictionAnchorFixture::early_graph_revision(gpu);
        const auto edge_bytes=native::GpuPcmFrictionAnchorFixture::candidate_source_bytes(gpu);
        const auto retained=producer->sc_island_source_retained_bytes();
        const auto expected_retained=frame==0u?0u:edge_bytes;
        const auto current_wake_revision=
            native::GpuPcmFrictionAnchorFixture::early_wake_revision(gpu);
        const bool canonical=native::GpuPcmFrictionAnchorFixture::early_graph_valid(gpu);
        if(!canonical || revision==0u ||
           (frame!=0u && (revision!=graph_revision ||
                          current_wake_revision!=wake_revision)) ||
           retained!=expected_retained ||
           native::GpuPcmFrictionAnchorFixture::cached_node_preparation(gpu)!=(frame!=0u))
            throw std::runtime_error(
                "Sc candidate graph retention: frame="+std::to_string(frame)+
                " canonical="+std::to_string(canonical)+
                " edge_revision="+std::to_string(revision)+
                " previous_edge_revision="+std::to_string(graph_revision)+
                " wake_revision="+std::to_string(current_wake_revision)+
                " retained="+std::to_string(retained)+
                " expected="+std::to_string(expected_retained));
        graph_revision=revision;
        wake_revision=current_wake_revision;
        physx_gpu::SourceScDeviceIslandFixture::verify_shared_pcm_order(*producer,gpu,
            native::GpuPcmFrictionAnchorFixture::candidate_records(gpu));
        if(frame==2u)
            require((physx_gpu::SourceScDeviceIslandFixture::candidate_actor_word(
                        *producer,joints_gpu[0])&0xffu)==6u,
                "Resident candidate actor lost its authored iteration count");
        require(gpu.pairs().size()==2u && gpu.contacts().size()==1u &&
                cpu.contacts().size()==1u &&
                stats.device_island_indirect_dispatches==1u &&
                stats.device_admitted_tasks==3u &&
                stats.device_admitted_descriptors==3u &&
                stats.prewitness_joint_source_upload_bytes==
                    (frame==0u?2u*sizeof(native::GpuDyJointInput):0u) &&
                stats.device_joint_metadata_upload_bytes==
                    stats.prewitness_joint_source_upload_bytes &&
                stats.device_joint_geometry_count==2u &&
                native::GpuPcmFrictionAnchorFixture::prepared_joint_geometry(gpu)==
                    (frame==0u?2u:0u) &&
                stats.joint_row_input_bytes==0u &&
                stats.compact_joint_source_bytes==0u &&
                stats.joint_source_relocations==0u &&
                (frame!=0u ||
                    (stats.prewitness_actor_local_upload_bytes>=
                        offsetof(physx_gpu::SourceDyActorLocalNative,
                                 linear_velocity) &&
                     stats.prewitness_actor_local_upload_spans>0u)) &&
                gpu.accurate_island_id(joints_gpu[0])==
                    gpu.accurate_island_id(joints_gpu[1]) &&
                gpu.accurate_island_id(joints_gpu[2])==
                    gpu.accurate_island_id(joints_gpu[3]) &&
                gpu.accurate_island_id(joints_gpu[0])!=
                    gpu.accurate_island_id(joints_gpu[2]) &&
                gpu.accurate_island_id(contact_gpu)!=
                    gpu.accurate_island_id(joints_gpu[0]),
            "PCM and multiple joint sources lost independent device tasks");
        test::compound_compare_state(
            gpu.body_state(empty_gpu),cpu.body_state(empty_cpu),0.003f,
            "Non-touching GPU PCM candidate acquired a numerical response");
        test::compound_compare_state(
            gpu.body_state(contact_gpu),cpu.body_state(contact_cpu),0.03f,
            "Single PCM island diverged from CPU PGS");
        for(std::size_t i=0u;i<joints_cpu.size();++i)
            test::compound_compare_state(
                gpu.body_state(joints_gpu[i]),cpu.body_state(joints_cpu[i]),
                0.03f,"Joint-only island diverged from CPU PGS");
    }
    // A new pair sorts before the separated candidate, but the new
    // participating actor follows the retained numerical roster.
    const auto prior=native::GpuPcmFrictionAnchorFixture::early_actor_roster(gpu);
    std::vector<BodyId> expected(prior.begin(),prior.end());
    // A second speculative contact changes the surviving manager's
    // isolation classification without admitting another dynamic actor.
    cpu.set_shape_simulation_enabled(extra_cpu,true);
    gpu.set_shape_simulation_enabled(extra_gpu,true);
    cpu.step(1.f/120.f);
    gpu.step(1.f/120.f);
    require(gpu.pairs().size()==3u && gpu.found_pairs().size()==1u &&
            gpu.lost_pairs().empty() && gpu.contacts().size()==1u &&
            native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(gpu),
        "Shared endpoint contact insertion lost device admission");
    require(native::GpuPcmFrictionAnchorFixture::reused_contact_preps(gpu,1.f/120.f)==2u,
        "PCM insertion rebuilt surviving numerical preparation");
    native::GpuPcmFrictionAnchorFixture::verify_pcm_reservation_aggregates(gpu,2u);
    native::GpuPcmFrictionAnchorFixture::verify_pre_witness_device_admission(gpu);
    native::GpuPcmFrictionAnchorFixture::verify_device_numerical_response_ownership(gpu);
    const auto verify_roster_transfer=[&] {
        const auto source_bytes=native::GpuPcmFrictionAnchorFixture::candidate_source_bytes(gpu);
        const auto edited=physx_gpu::SourceScDeviceIslandFixture::contact_topology_upload_bytes(*producer);
        const auto inserted=gpu.found_pairs().size()*sizeof(std::uint32_t);
        require(physx_gpu::SourceScDeviceIslandFixture::contact_order_upload_bytes(*producer)==inserted &&
                producer->sc_island_source_retained_bytes()==source_bytes-inserted-edited,
                "Contact membership edit retransferred retained source inputs");
        physx_gpu::SourceScDeviceIslandFixture::verify_shared_pcm_order(*producer,gpu,
            native::GpuPcmFrictionAnchorFixture::candidate_records(gpu));
    };
    verify_roster_transfer();
    // Sparse retirement and full membership readmission preserve surviving edge owners.
    for(const bool enabled:{false,true}) {
        require(native::GpuPcmFrictionAnchorFixture::early_graph_valid(gpu),
            "Isolation transition fixture lost its retained graph");
        const native::Pair surviving{empty_gpu,extra_gpu};
        const auto prior_edge=native::GpuPcmFrictionAnchorFixture::pcm_numerical_edge(gpu,surviving);
        const auto prior_prep=native::GpuPcmFrictionAnchorFixture::verify_retained_numerical_material(gpu,surviving);
        cpu.set_shape_simulation_enabled(fixed_cpu,enabled);
        gpu.set_shape_simulation_enabled(fixed_gpu,enabled);
        if(enabled)
            native::GpuPcmFrictionAnchorFixture::invalidate_pcm_refresh_membership(gpu);
        cpu.step(1.f/120.f);
        gpu.step(1.f/120.f);
        require(gpu.pairs().size()==(enabled?3u:2u) &&
                gpu.found_pairs().size()==(enabled?1u:0u) &&
                gpu.lost_pairs().size()==(enabled?0u:1u) &&
                gpu.contacts().size()==1u &&
                native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(gpu),
            "Isolation threshold transition changed contact ownership");
        require(native::GpuPcmFrictionAnchorFixture::reused_contact_preps(gpu,1.f/120.f)==2u,
            "PCM reservation edit rebuilt surviving numerical preparation");
        verify_roster_transfer();
        require(native::GpuPcmFrictionAnchorFixture::pcm_numerical_edge(gpu,surviving)==prior_edge &&
                native::GpuPcmFrictionAnchorFixture::verify_retained_numerical_material(gpu,surviving)==prior_prep,
            "PCM reservation edit displaced an unrelated edge record");
        if(enabled) {
            require(native::GpuPcmFrictionAnchorFixture::skipped_pcm_preps(gpu)==0u,
                "Full PCM membership readmission skipped numerical owners");
            native::GpuPcmFrictionAnchorFixture::pcm_numerical_edge(gpu,{empty_gpu,fixed_gpu});
        }
        native::GpuPcmFrictionAnchorFixture::verify_pcm_reservation_aggregates(gpu,2u);
        native::GpuPcmFrictionAnchorFixture::verify_pre_witness_device_admission(gpu);
        native::GpuPcmFrictionAnchorFixture::verify_device_numerical_response_ownership(gpu);
        test::compound_compare_state(gpu.body_state(empty_gpu),
            cpu.body_state(empty_cpu),0.003f,
            "Isolation threshold transition changed free-flight motion");
    }
    // Replace the last separated candidate in place, then retire the earlier one.
    wake_revision=native::GpuPcmFrictionAnchorFixture::early_wake_revision(gpu);
    const Vec3 replacement{38.92f,-0.08f,0.f};
    const auto replacement_cpu=cpu.add_static_box({0.5f,0.5f,0.5f},replacement);
    const auto replacement_gpu=gpu.add_static_box({0.5f,0.5f,0.5f},replacement);
    cpu.set_pose(replacement_cpu,replacement,empty_tilt);
    gpu.set_pose(replacement_gpu,replacement,empty_tilt);
    cpu.set_shape_simulation_enabled(extra_cpu,false);
    gpu.set_shape_simulation_enabled(extra_gpu,false);
    cpu.step(1.f/120.f);
    gpu.step(1.f/120.f);
    require(gpu.pairs().size()==3u && gpu.found_pairs().size()==1u &&
            gpu.lost_pairs().size()==1u && gpu.contacts().size()==1u &&
            physx_gpu::SourceScDeviceIslandFixture::contact_order_copy_bytes(*producer)==0u,
        "Equal-rank candidate replacement moved retained handles");
    verify_roster_transfer();
    native::GpuPcmFrictionAnchorFixture::verify_pre_witness_device_admission(gpu);
    native::GpuPcmFrictionAnchorFixture::verify_device_numerical_response_ownership(gpu);
    cpu.set_shape_simulation_enabled(fixed_cpu,false);
    gpu.set_shape_simulation_enabled(fixed_gpu,false);
    cpu.step(1.f/120.f);
    gpu.step(1.f/120.f);
    const auto replaced_roster=native::GpuPcmFrictionAnchorFixture::early_actor_roster(gpu);
    require(gpu.pairs().size()==2u && gpu.found_pairs().empty() &&
            gpu.lost_pairs().size()==1u && gpu.contacts().size()==1u &&
            replaced_roster.size()==expected.size() &&
            std::equal(replaced_roster.begin(),replaced_roster.end(),expected.begin()) &&
            native::GpuPcmFrictionAnchorFixture::cached_node_preparation(gpu) &&
            native::GpuPcmFrictionAnchorFixture::early_wake_revision(gpu)==wake_revision &&
            native::GpuPcmFrictionAnchorFixture::staged_integration_order_current(gpu) &&
            native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(gpu),
        "Contact replacement invalidated unchanged node preparation");
    verify_roster_transfer();
    native::GpuPcmFrictionAnchorFixture::verify_pre_witness_device_admission(gpu);
    native::GpuPcmFrictionAnchorFixture::verify_device_numerical_response_ownership(gpu);
    test::compound_compare_state(
        gpu.body_state(empty_gpu),cpu.body_state(empty_cpu),0.003f,
        "Replacement separated candidate acquired a numerical response");
    test::compound_compare_state(
        gpu.body_state(free_gpu),cpu.body_state(free_cpu),0.003f,
        "Contact replacement lost independent free-flight integration");
    const auto free_slot=native::GpuPcmFrictionAnchorFixture::independent_slot(gpu,free_gpu);
    const auto free_record_slot=physx_gpu::SourceScDeviceIslandFixture::independent_record_slot(
        *producer,free_slot,free_gpu);
    const Vec3 added_position{-0.98f,-0.5f,0.f};
    const auto added_cpu=cpu.add_dynamic_box({0.5f,0.5f,0.5f},added_position,1.f);
    const auto added_gpu=gpu.add_dynamic_box({0.5f,0.5f,0.5f},added_position,1.f);
    cpu.set_dynamics(added_cpu,no_gravity);
    gpu.set_dynamics(added_gpu,no_gravity);
    expected.push_back(added_gpu);
    for(unsigned frame=0u;frame<3u;++frame) {
        if(frame==1u) {
            cpu.set_shape_simulation_enabled(empty_cpu,false);
            gpu.set_shape_simulation_enabled(empty_gpu,false);
            require(expected.size()>=2u && expected[expected.size()-2u]==empty_gpu,
                "Actor roster fixture lost its nonterminal retirement");
            expected[expected.size()-2u]=expected.back();
            expected.pop_back();
        }else if(frame==2u) {
            cpu.set_position(added_cpu,{-10.f,-0.5f,0.f});
            gpu.set_position(added_gpu,{-10.f,-0.5f,0.f});
            expected.pop_back();
        }
        cpu.step(1.f/120.f);
        gpu.step(1.f/120.f);
        const auto roster=native::GpuPcmFrictionAnchorFixture::early_actor_roster(gpu);
        require(roster.size()==expected.size() &&
                std::equal(roster.begin(),roster.end(),expected.begin()),
            "Contact lifecycle displaced retained numerical actor identities");
        require(native::GpuPcmFrictionAnchorFixture::independent_slot(gpu,free_gpu)==free_slot,
            "Graph roster mutation displaced independent motion ownership");
        require(physx_gpu::SourceScDeviceIslandFixture::independent_record_slot(
            *producer,free_slot,free_gpu)==free_record_slot,
            "Graph roster mutation displaced independent numerical record");
        test::compound_compare_state(
            gpu.body_state(free_gpu),cpu.body_state(free_cpu),0.003f,
            "Graph roster mutation changed independent motion");
        native::GpuPcmFrictionAnchorFixture::verify_graph_roster_metadata(gpu,1u);
        native::GpuPcmFrictionAnchorFixture::verify_pcm_reservation_aggregates(gpu,1u);
        require(gpu.pairs().size()==3u-frame &&
                gpu.contacts().size()==cpu.contacts().size() &&
                native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(gpu),
            "Actor roster mutation lost pre-witness numerical ownership");
        native::GpuPcmFrictionAnchorFixture::verify_pre_witness_device_admission(gpu);
        native::GpuPcmFrictionAnchorFixture::verify_device_numerical_response_ownership(gpu);
        require(native::GpuPcmFrictionAnchorFixture::prepared_joint_admission(gpu)==0u,
            "Contact lifecycle rebuilt stable joint numerical descriptors");
        test::compound_compare_state(
            gpu.body_state(added_gpu),cpu.body_state(added_cpu),0.03f,
            "Actor roster mutation diverged from CPU PGS");
        for(std::size_t i=0u;i<joints_cpu.size();++i)
            test::compound_compare_state(
                gpu.body_state(joints_gpu[i]),cpu.body_state(joints_cpu[i]),
                0.03f,"Retained joint island diverged during contact lifecycle changes");
    }
    // A response edit changes one live manager without moving the
    // actor roster or the current contact membership.
    for(const bool responding:{false,true}) {
        require(native::GpuPcmFrictionAnchorFixture::early_graph_valid(gpu),
            "Response edit fixture lost its retained graph");
        RigidBodyDynamics dynamics{};
        if(!responding)dynamics.max_contact_impulse=0.f;
        cpu.set_position(contact_cpu,{0.f,0.83f,0.f});
        gpu.set_position(contact_gpu,{0.f,0.83f,0.f});
        cpu.set_velocity(contact_cpu,{});
        gpu.set_velocity(contact_gpu,{});
        cpu.set_dynamics(contact_cpu,dynamics);
        gpu.set_dynamics(contact_gpu,dynamics);
        require(native::GpuPcmFrictionAnchorFixture::early_graph_valid(gpu),
            "Response-only mutation invalidated the canonical actor roster");
        cpu.step(1.f/120.f);
        gpu.step(1.f/120.f);
        require(gpu.found_pairs().empty() && gpu.lost_pairs().empty() &&
                gpu.pairs().size()==1u && gpu.contacts().size()==1u &&
                gpu.contacts().size()==cpu.contacts().size() &&
                native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(gpu) &&
                physx_gpu::SourceScDeviceIslandFixture::contact_topology_upload_bytes(*producer)==0u &&
                physx_gpu::SourceScDeviceIslandFixture::contact_order_upload_bytes(*producer)==0u &&
                producer->sc_island_source_retained_bytes()==
                    native::GpuPcmFrictionAnchorFixture::candidate_source_bytes(gpu),
            "Response-only mutation retransferred unchanged topology inputs");
        require(producer->dy_launch_stats().device_admitted_descriptors==
                    (responding?3u:2u),
            "Response edit changed the numerical descriptor extent");
        native::GpuPcmFrictionAnchorFixture::verify_pre_witness_device_admission(gpu);
        native::GpuPcmFrictionAnchorFixture::verify_pcm_reservation_aggregates(gpu,1u);
        test::compound_compare_state(gpu.body_state(contact_gpu),cpu.body_state(contact_cpu),
            0.03f,"Response edit diverged from CPU PGS");
    }
}
void verify_retained_dormant_contact_admission(
    fyzz::compute::Backend backend,const char* sap,
    const char* pcm,const char* dy_shader) {
    using namespace fyzz;
    native::Scene cpu,gpu;
    auto owner=std::make_unique<
        physx_gpu::SourceScOwnedGpuBroadphaseNative>(
        backend,load_native_gpu_sap_shaders(backend,sap),
        128u,128u,std::nullopt,
        load_native_gpu_pcm_shaders(backend,pcm),
        load_native_gpu_dy_shaders(backend,dy_shader));
    auto* producer=owner.get();
    gpu.set_gpu_broadphase(std::move(owner));
    gpu.set_gpu_dy_device_admission_enabled(true);
    const Vec3 prefix_half{1.f,0.1f,0.1f};
    const Vec3 prefix_miss{-22.5f,0.7f,0.f};
    const Quat prefix_turn{0.f,0.f,-0.382683432f,0.923879533f};
    const auto prefix_fixed_cpu=cpu.add_static_box(prefix_half,{-24.f,0.f,0.f});
    const auto prefix_fixed_gpu=gpu.add_static_box(prefix_half,{-24.f,0.f,0.f});
    const auto prefix_cpu=cpu.add_dynamic_box(prefix_half,prefix_miss,1.f);
    const auto prefix_gpu=gpu.add_dynamic_box(prefix_half,prefix_miss,1.f);
    cpu.set_pose(prefix_cpu,prefix_miss,prefix_turn);
    gpu.set_pose(prefix_gpu,prefix_miss,prefix_turn);
    const auto dormant_fixed_cpu=cpu.create_body({},false);
    const auto dormant_fixed_gpu=gpu.create_body({},false);
    const auto dormant_shape_cpu=cpu.attach_box(dormant_fixed_cpu,{0.5f,0.5f,0.5f},{});
    const auto dormant_shape_gpu=gpu.attach_box(dormant_fixed_gpu,{0.5f,0.5f,0.5f},{});
    const auto dormant_cpu=cpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{0.997f,0.f,0.f},1.f);
    const auto dormant_gpu=gpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{0.997f,0.f,0.f},1.f);
    cpu.add_static_box({0.5f,0.5f,0.5f},{8.f,0.f,0.f});
    const auto awake_fixed_gpu=gpu.add_static_box({0.5f,0.5f,0.5f},{8.f,0.f,0.f});
    const auto awake_cpu=cpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{8.f,4.f,0.f},1.f);
    const auto awake_gpu=gpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{8.f,4.f,0.f},1.f);
    cpu.add_static_box({0.5f,0.5f,0.5f},{16.f,0.f,0.f});
    const auto tail_fixed_gpu=gpu.add_static_box({0.5f,0.5f,0.5f},{16.f,0.f,0.f});
    const auto tail_cpu=cpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{16.997f,0.f,0.f},1.f);
    const auto tail_gpu=gpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{16.997f,0.f,0.f},1.f);
    const Vec3 half{1.f,0.1f,0.1f};
    const Vec3 miss{25.5f,0.7f,0.f};
    const Quat turn{0.f,0.f,-0.382683432f,0.923879533f};
    const auto empty_fixed_cpu=cpu.add_static_box(half,{24.f,0.f,0.f});
    const auto empty_fixed_gpu=gpu.add_static_box(half,{24.f,0.f,0.f});
    const auto empty_cpu=cpu.add_dynamic_box(half,miss,1.f);
    const auto empty_gpu=gpu.add_dynamic_box(half,miss,1.f);
    cpu.set_pose(empty_cpu,miss,turn);
    gpu.set_pose(empty_gpu,miss,turn);
    const auto added_fixed_cpu=cpu.add_static_box(half,{48.f,0.f,0.f});
    const auto added_fixed_gpu=gpu.add_static_box(half,{48.f,0.f,0.f});
    RigidBodyDynamics dynamics{};
    dynamics.gravity_enabled=false;
    for(const auto id:{prefix_cpu,dormant_cpu,awake_cpu,tail_cpu,empty_cpu})
        cpu.set_dynamics(id,dynamics);
    for(const auto id:{prefix_gpu,dormant_gpu,awake_gpu,tail_gpu,empty_gpu})
        gpu.set_dynamics(id,dynamics);
    for(unsigned i=0u;i<12u &&
        (!cpu.body_is_sleeping(prefix_cpu) ||
         !gpu.body_is_sleeping(prefix_gpu) ||
         !cpu.body_is_sleeping(dormant_cpu) ||
         !gpu.body_is_sleeping(dormant_gpu) ||
         !cpu.body_is_sleeping(tail_cpu) || !gpu.body_is_sleeping(tail_gpu) ||
         !cpu.body_is_sleeping(empty_cpu) || !gpu.body_is_sleeping(empty_gpu));++i) {
        cpu.step(0.5f);
        gpu.step(0.5f);
    }
    require(cpu.body_is_sleeping(prefix_cpu) &&
            gpu.body_is_sleeping(prefix_gpu) &&
            cpu.body_is_sleeping(dormant_cpu) &&
            gpu.body_is_sleeping(dormant_gpu) &&
            cpu.body_is_sleeping(tail_cpu) && gpu.body_is_sleeping(tail_gpu) &&
            cpu.body_is_sleeping(empty_cpu) && gpu.body_is_sleeping(empty_gpu) &&
            cpu.contacts().size()==2u && gpu.contacts().size()==2u &&
            cpu.pairs().size()==4u && gpu.pairs().size()==4u,
        "Sparse PCM fixture requires dormant touching and separated managers");
    // Complete SAP convergence, then step unchanged sleeping geometry.
    cpu.step(0.5f);
    gpu.step(0.5f);
    const auto quiet_epoch=native::GpuPcmFrictionAnchorFixture::contact_epoch(gpu);
    cpu.step(0.5f);
    gpu.step(0.5f);
    require(native::GpuPcmFrictionAnchorFixture::contact_epoch(gpu)==quiet_epoch &&
            gpu.contacts().size()==2u && gpu.found_contacts().empty() &&
            gpu.lost_contacts().empty() &&
            gpu.body_is_sleeping(awake_gpu) && gpu.body_is_sleeping(dormant_gpu) &&
            !native::GpuPcmFrictionAnchorFixture::actor_has_selected_source(gpu,dormant_fixed_gpu),
        "Quiet dormant geometry staged an unused numerical contact endpoint");
    const auto dormant_pose=gpu.body_state(dormant_gpu);
    const auto dormant_prep=native::GpuPcmFrictionAnchorFixture::verify_retained_numerical_material(
        gpu,{dormant_fixed_gpu,dormant_gpu});
    auto dormant_seed=native::GpuPcmFrictionAnchorFixture::retained_patch_seed(
        gpu,{dormant_fixed_gpu,dormant_gpu});
    const auto tail_pose=gpu.body_state(tail_gpu);
    const auto empty_pose=gpu.body_state(empty_gpu);
    cpu.set_position(awake_cpu,{8.f,0.83f,0.f});
    gpu.set_position(awake_gpu,{8.f,0.83f,0.f});
    std::array<std::uint32_t,2> stable_edges{};
    for(unsigned frame=0u;frame<9u;++frame) {
        if(frame==2u) {
            Material material{};
            material.restitution=0.5f;
            material.disable_friction=true;
            cpu.set_material(tail_cpu,material);
            gpu.set_material(tail_gpu,material);
        }
        if(frame==4u) {
            // New speculative miss beside an unchanged sparse refresh schedule.
            cpu.set_position(added_fixed_cpu,{24.f,0.f,0.f});
            gpu.set_position(added_fixed_gpu,{24.f,0.f,0.f});
        }
        if(frame==3u) {
            // Invalidate the dormant miss without moving its dynamic endpoint.
            cpu.set_position(empty_fixed_cpu,{24.f,0.f,0.f});
            gpu.set_position(empty_fixed_gpu,{24.f,0.f,0.f});
        }
        if(frame==5u) {
            cpu.set_shape_local_pose(dormant_shape_cpu,{});
            gpu.set_shape_local_pose(dormant_shape_gpu,{});
            require(!cpu.body_is_sleeping(dormant_cpu) &&
                    !gpu.body_is_sleeping(dormant_gpu),
                "Authored shape edit did not wake its touching partner");
        }
        if(frame==6u) {
            cpu.set_shape_simulation_enabled(tail_cpu,false);
            gpu.set_shape_simulation_enabled(tail_gpu,false);
        }
        if(frame==7u) {
            // A lost speculative miss has no physical touch to retire.
            cpu.set_shape_simulation_enabled(empty_cpu,false);
            gpu.set_shape_simulation_enabled(empty_gpu,false);
        }
        if(frame==8u) {
            // Retire an unrefreshed prefix manager without changing the
            // finite element projection or the surviving refresh stream.
            cpu.set_position(prefix_fixed_cpu,{-48.f,0.f,0.f});
            gpu.set_position(prefix_fixed_gpu,{-48.f,0.f,0.f});
        }
        cpu.step(1.f/120.f);
        gpu.step(1.f/120.f);
        const auto stats=producer->dy_launch_stats();
        native::GpuPcmFrictionAnchorFixture::verify_pre_witness_device_admission(gpu);
        native::GpuPcmFrictionAnchorFixture::verify_device_numerical_response_ownership(gpu);
        require(native::GpuPcmFrictionAnchorFixture::verify_retained_numerical_material(
            gpu,{dormant_fixed_gpu,dormant_gpu})==dormant_prep,
            "PCM refresh membership displaced the dormant packed source");
        const std::array edges{
            native::GpuPcmFrictionAnchorFixture::pcm_numerical_edge(gpu,{dormant_fixed_gpu,dormant_gpu}),
            native::GpuPcmFrictionAnchorFixture::pcm_numerical_edge(gpu,{awake_fixed_gpu,awake_gpu})};
        if(frame==0u)stable_edges=edges;
        else require(edges==stable_edges,
            "Unchanged touching reservations moved when refresh membership changed");
        if(frame<5u) {
            const auto seed=native::GpuPcmFrictionAnchorFixture::retained_patch_seed(
                gpu,{dormant_fixed_gpu,dormant_gpu});
            if(frame==0u) {
                // History validity may change at the first dormant reservation.
                constexpr auto layout=0x80000000u|native::gpu_dy_pcm_single_anchor;
                require(seed[0]==dormant_seed[0] && seed[2]==dormant_seed[2] &&
                        seed[3]==dormant_seed[3] && (seed[1]&layout)==(dormant_seed[1]&layout),
                    "Dormant reservation changed material or row capacity");
                dormant_seed=seed;
            }else require(seed==dormant_seed,
                "PCM refresh membership displaced the dormant patch seed");
        }
        const auto active=frame>=5u?2u:1u;
        const auto contacts=frame>=6u?2u:3u;
        const auto pairs=contacts+(frame<7u?1u:0u)+(frame>=4u && frame<7u?1u:0u)+
            (frame<8u?1u:0u);
        require(native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(gpu) &&
                gpu.contacts().size()==contacts && cpu.contacts().size()==contacts &&
                gpu.pairs().size()==pairs && cpu.pairs().size()==pairs &&
                stats.device_admitted_tasks==active &&
                stats.device_admitted_bodies==active &&
                stats.device_admitted_descriptors==active &&
                producer->dy_gpu_integrated_body_count()==active &&
                producer->dy_cpu_gu_geometry_bytes()==0u &&
                (frame==6u || producer->pcm_early_gu_touch_bytes()==0u),
            "Retained dormant contact changed current numerical admission");
        require(gpu.body_is_sleeping(dormant_gpu)==(frame<5u) &&
                cpu.body_is_sleeping(dormant_cpu)==(frame<5u),
            "Retained contact changed independent island activation");
        test::compound_compare_state(gpu.body_state(awake_gpu),
            cpu.body_state(awake_cpu),0.03f,
            "Independent active PCM diverged beside a retained contact");
        test::compound_compare_state(gpu.body_state(dormant_gpu),
            cpu.body_state(dormant_cpu),0.03f,
            "Retained or reactivated contact motion diverged");
        if(frame<5u)
            test::compound_compare_state(gpu.body_state(dormant_gpu),
                dormant_pose,0.000001f,
                "Dormant contact acquired a motion result");
        require(native::GpuPcmFrictionAnchorFixture::retains_pcm_pair(
                    gpu,{dormant_fixed_gpu,dormant_gpu})==(frame<5u) &&
                native::GpuPcmFrictionAnchorFixture::retains_pcm_pair(
                    gpu,{empty_fixed_gpu,empty_gpu})==(frame!=3u && frame<7u),
            "PCM retained classification lost its candidate during refresh or retirement");
        require(native::GpuPcmFrictionAnchorFixture::refreshes_pcm_pair(
                    gpu,{empty_fixed_gpu,empty_gpu})==(frame==3u) &&
                native::GpuPcmFrictionAnchorFixture::refreshes_pcm_pair(
                    gpu,{empty_gpu,added_fixed_gpu})==(frame==4u) &&
                native::GpuPcmFrictionAnchorFixture::pcm_refresh_count(gpu)==
                    active+(frame==3u || frame==4u?1u:0u),
            "Dormant miss refresh nomination did not follow cache invalidation");
        if(frame==8u)
            physx_gpu::SourceScDeviceIslandFixture::verify_shared_pcm_order(*producer,gpu,
                native::GpuPcmFrictionAnchorFixture::candidate_records(gpu));
        else
            physx_gpu::SourceScDeviceIslandFixture::verify_partial_pcm_order(*producer,
                native::GpuPcmFrictionAnchorFixture::pcm_refresh_count(gpu));
        if(frame>=2u && frame<=5u)
            require(native::GpuPcmFrictionAnchorFixture::pcm_route_visits(gpu)==
                        (frame==2u?0u:frame==5u?3u:frame-1u),
                "Resident PCM refresh revisited unchanged candidate membership");
        native::GpuPcmFrictionAnchorFixture::verify_pcm_recheck_membership(gpu);
        if(frame==8u)
            require(gpu.lost_pairs().size()==1u &&
                    gpu.lost_pairs().front()==native::Pair{prefix_fixed_gpu,prefix_gpu} &&
                    gpu.found_pairs().empty() &&
                    physx_gpu::SourceScDeviceIslandFixture::
                        pcm_native_route_visits(*producer)==0u,
                "Retiring an omitted PCM manager rebuilt the unchanged refresh stream");
        if(frame==3u || frame==4u) {
            require(native::GpuPcmFrictionAnchorFixture::skipped_pcm_preps(gpu)>=1u,
                "Sparse reservation edit rebuilt unrelated numerical contacts");
            native::GpuPcmFrictionAnchorFixture::verify_pcm_reservation_aggregates(gpu);
        }
        if(frame==2u) {
            const native::Pair edited{tail_fixed_gpu,tail_gpu};
            native::GpuPcmFrictionAnchorFixture::verify_retained_numerical_material(gpu,edited);
            const auto seed=native::GpuPcmFrictionAnchorFixture::retained_patch_seed(gpu,edited);
            require(native::GpuPcmFrictionAnchorFixture::skipped_pcm_preps(gpu)==2u &&
                    !native::GpuPcmFrictionAnchorFixture::refreshes_pcm_pair(gpu,edited) &&
                    (seed[1]&0x80000000u)==0u &&
                    stats.sc_pcm_capacity && stats.contact_prep_upload_bytes==sizeof(native::GpuDyPackedContactPrep) &&
                    !native::GpuPcmFrictionAnchorFixture::actor_has_selected_source(gpu,dormant_fixed_gpu) &&
                    !native::GpuPcmFrictionAnchorFixture::actor_has_selected_source(gpu,awake_fixed_gpu),
                "Dormant material mutation rebuilt unrelated reservations or refreshed geometry");
        }
        require(gpu.body_is_sleeping(empty_gpu) &&
                gpu.body_is_sleeping(tail_gpu) &&
                gpu.lost_contacts().size()==(frame==6u?1u:0u),
            "Sparse PCM publication fabricated a wake or lost-touch event");
        test::compound_compare_state(gpu.body_state(empty_gpu),empty_pose,
            0.000001f,"Dormant separated PCM acquired motion");
        test::compound_compare_state(gpu.body_state(tail_gpu),tail_pose,
            0.000001f,"Dormant trailing PCM acquired motion");
        const auto actual=gpu.contacts(),reference=cpu.contacts();
        std::size_t offset=0u;
        for(std::size_t i=0u;i<actual.size();++i) {
            require(actual[i].pair==reference[i].pair &&
                    actual[i].count==reference[i].count &&
                    actual[i].contact_offset==offset &&
                    actual[i].points.size()==actual[i].count &&
                    actual[i].candidate_ordinal<gpu.pairs().size() &&
                    gpu.pairs()[actual[i].candidate_ordinal]==actual[i].pair,
                "Sparse PCM publication lost canonical contact windows or candidate ownership");
            offset+=actual[i].count;
        }
    }

    // A new physical touch must admit an existing dormant PCM manager
    // without refreshing that manager's unchanged geometry.
    const auto wake_fixed_cpu=cpu.add_static_box({0.5f,0.5f,0.5f},{0.f,40.f,0.f});
    const auto wake_fixed_gpu=gpu.add_static_box({0.5f,0.5f,0.5f},{0.f,40.f,0.f});
    cpu.set_pose(dormant_cpu,{0.997f,0.f,0.f},{});
    gpu.set_pose(dormant_gpu,{0.997f,0.f,0.f},{});
    for(unsigned frame=0u;frame<12u &&
        (!cpu.body_is_sleeping(dormant_cpu) ||
         !gpu.body_is_sleeping(dormant_gpu));++frame) {
        cpu.step(0.5f);
        gpu.step(0.5f);
    }
    require(cpu.body_is_sleeping(dormant_cpu) && gpu.body_is_sleeping(dormant_gpu),
        "Physical wake fixture did not return to sleep");
    const auto wake_position=gpu.body_state(dormant_gpu).position;
    const Vec3 wake_touch{wake_position.x,wake_position.y+0.997f,wake_position.z};
    cpu.set_position(wake_fixed_cpu,wake_touch);
    gpu.set_position(wake_fixed_gpu,wake_touch);
    require(cpu.body_is_sleeping(dormant_cpu) && gpu.body_is_sleeping(dormant_gpu),
        "Static edit woke retained contact before physical admission");
    cpu.step(1.f/120.f);
    gpu.step(1.f/120.f);
    require(!cpu.body_is_sleeping(dormant_cpu) && !gpu.body_is_sleeping(dormant_gpu) &&
            native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(gpu),
        "Physical wake did not execute resident numerical admission");
    const auto contacts=gpu.contacts();
    const auto retained=std::find_if(contacts.begin(),contacts.end(),[&](const auto& contact) {
        return contact.pair==native::Pair{dormant_fixed_gpu,dormant_gpu};
    });
    const auto refreshed=std::find_if(contacts.begin(),contacts.end(),[&](const auto& contact) {
        return contact.pair==native::Pair{dormant_gpu,wake_fixed_gpu};
    });
    const auto admitted=producer->gpu_dy_admitted_contact_sources();
    require(retained!=contacts.end() && refreshed!=contacts.end() &&
            retained->pcm_result_index==0xffffffffu &&
            refreshed->pcm_result_index!=0xffffffffu &&
            retained->edge_handle/32u<admitted.size() &&
            (admitted[retained->edge_handle/32u]&
                (1u<<(retained->edge_handle%32u)))!=0u,
        "Physical wake refreshed or omitted the retained numerical response");
    native::GpuPcmFrictionAnchorFixture::verify_pre_witness_device_admission(gpu);
    native::GpuPcmFrictionAnchorFixture::verify_device_numerical_response_ownership(gpu);
    native::GpuPcmFrictionAnchorFixture::verify_device_admitted_contact_sources(gpu);
    test::compound_compare_state(gpu.body_state(dormant_gpu),
        cpu.body_state(dormant_cpu),0.03f,
        "Resident physical wake diverged from CPU PGS");

    // Wake a dormant contact through its joint partner, without moving
    // either contact endpoint or generating any new geometry witnesses.
    native::Scene joint_cpu,joint_gpu;
    auto joint_owner=std::make_unique<physx_gpu::SourceScOwnedGpuBroadphaseNative>(
        backend,load_native_gpu_sap_shaders(backend,sap),128u,128u,std::nullopt,
        load_native_gpu_pcm_shaders(backend,pcm),
        load_native_gpu_dy_shaders(backend,dy_shader));
    auto* joint_producer=joint_owner.get();
    joint_gpu.set_gpu_broadphase(std::move(joint_owner));
    joint_gpu.set_gpu_dy_device_admission_enabled(true);
    const auto make_joint_contact=[&](native::Scene& scene) {
        scene.add_static_box({0.5f,0.5f,0.5f},{0.f,0.f,0.f});
        const auto contact=scene.add_dynamic_box({0.5f,0.5f,0.5f},{1.f,0.f,0.f},1.f);
        const auto partner=scene.add_dynamic_box({0.5f,0.5f,0.5f},{4.f,0.f,0.f},1.f);
        scene.set_dynamics(contact,dynamics);
        scene.set_dynamics(partner,dynamics);
        scene.create_center_distance_constraint(contact,partner,3.f);
        scene.add_static_box({0.5f,0.5f,0.5f},{16.f,0.f,0.f});
        const auto independent=scene.add_dynamic_box({0.5f,0.5f,0.5f},{16.997f,0.f,0.f},1.f);
        scene.set_dynamics(independent,dynamics);
        return std::array{contact,partner,independent};
    };
    const auto jc=make_joint_contact(joint_cpu),jg=make_joint_contact(joint_gpu);
    for(unsigned frame=0u;frame<40u;++frame) {
        joint_cpu.step(1.f/30.f);
        joint_gpu.step(1.f/30.f);
        if(joint_cpu.body_is_sleeping(jc[0]) && joint_cpu.body_is_sleeping(jc[1]) &&
           joint_cpu.body_is_sleeping(jc[2]) && joint_gpu.body_is_sleeping(jg[0]) &&
           joint_gpu.body_is_sleeping(jg[1]) && joint_gpu.body_is_sleeping(jg[2]))break;
    }
    require(joint_cpu.body_is_sleeping(jc[0]) && joint_cpu.body_is_sleeping(jc[1]) &&
            joint_cpu.body_is_sleeping(jc[2]) && joint_gpu.body_is_sleeping(jg[2]) &&
            joint_gpu.body_is_sleeping(jg[0]) && joint_gpu.body_is_sleeping(jg[1]) &&
            joint_cpu.contacts().size()==2u && joint_gpu.contacts().size()==2u,
        "Zero-refresh fixture lacks a dormant physical contact");
    joint_cpu.set_velocity(jc[1],{-0.1f,0.f,0.f});
    joint_gpu.set_velocity(jg[1],{-0.1f,0.f,0.f});
    joint_cpu.step(1.f/120.f);
    joint_gpu.step(1.f/120.f);
    const auto joint_stats=joint_producer->dy_launch_stats();
    require(joint_gpu.contacts().size()==2u && joint_cpu.contacts().size()==2u &&
            joint_gpu.pairs().size()==2u &&
            native::GpuPcmFrictionAnchorFixture::pcm_refresh_count(joint_gpu)==0u &&
            native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(joint_gpu) &&
            joint_stats.sc_pcm_preps && joint_stats.device_admitted_descriptors==2u &&
            joint_producer->dy_cpu_gu_geometry_bytes()==0u &&
            joint_producer->dy_gpu_integrated_body_count()==2u &&
            !joint_gpu.body_is_sleeping(jg[0]) && !joint_cpu.body_is_sleeping(jc[0]),
        "Retained contact did not execute in a zero-refresh numerical epoch");
    native::GpuPcmFrictionAnchorFixture::verify_pre_witness_device_admission(joint_gpu);
    native::GpuPcmFrictionAnchorFixture::verify_device_numerical_response_ownership(joint_gpu);
    native::GpuPcmFrictionAnchorFixture::verify_device_admitted_contact_sources(joint_gpu);
    for(std::size_t i=0u;i<jc.size();++i)
        test::compound_compare_state(joint_gpu.body_state(jg[i]),joint_cpu.body_state(jc[i]),
            0.003f,"Zero-refresh joint wake diverged from CPU PGS");
    joint_cpu.step(1.f/120.f);
    joint_gpu.step(1.f/120.f);
    require(native::GpuPcmFrictionAnchorFixture::pcm_refresh_count(joint_gpu)==1u &&
            native::GpuPcmFrictionAnchorFixture::pcm_route_visits(joint_gpu)==1u &&
            joint_gpu.body_is_sleeping(jg[2]) && joint_cpu.body_is_sleeping(jc[2]),
        "Published joint wake revisited an independent dormant manager");
    require(native::GpuPcmFrictionAnchorFixture::skipped_pcm_preps(joint_gpu)==1u,
        "Joint wake rebuilt the independent dormant numerical reservation");
    const auto refreshed_stats=joint_producer->dy_launch_stats();
    require(refreshed_stats.retained_integration_prefix_records>=1u,
        "Joint wake refresh rebuilt independent dormant actor integration");
    require(joint_stats.device_manager_seed_bytes==0u &&
            refreshed_stats.device_manager_seed_bytes==0u &&
            joint_stats.sc_pcm_capacity && refreshed_stats.sc_pcm_capacity &&
            joint_stats.local_normal_rows==4u && joint_stats.local_friction_rows==4u &&
            refreshed_stats.local_normal_rows==joint_stats.local_normal_rows &&
            refreshed_stats.local_friction_rows==joint_stats.local_friction_rows,
        "Joint wake changed PCM numerical capacity or uploaded redundant manager indices");
    native::GpuPcmFrictionAnchorFixture::verify_device_numerical_response_ownership(joint_gpu);
    for(std::size_t i=0u;i<jc.size();++i)
        test::compound_compare_state(joint_gpu.body_state(jg[i]),joint_cpu.body_state(jc[i]),
            0.003f,"Published joint wake refresh diverged from CPU PGS");
}

// A newly touching GPU PCM pair can wake a sleeping solver body without
// requiring Sc to authorize a speculative contact before device admission.
void verify_retired_bridge_wake_admission(
    fyzz::compute::Backend backend,const char* sap,
    const char* pcm,const char* dy_shader,bool gu_only=false) {
    using namespace fyzz;
    constexpr float seconds=1.f/30.f;
    RigidBodyDynamics dynamics{};
    dynamics.gravity_enabled=false;
    // A chain of retired speculative bridges preserves wake reach until
    // the third pass, even when detached actors have no numerical edges.
    native::Scene bridge_cpu,bridge_gpu;
    if(gu_only) {
        bridge_cpu.set_pcm_box_box(false);
        bridge_gpu.set_pcm_box_box(false);
        bridge_cpu.set_pcm_plane_box(false);
        bridge_gpu.set_pcm_plane_box(false);
    }
    auto bridge_owner=std::make_unique<
        physx_gpu::SourceScOwnedGpuBroadphaseNative>(
        backend,load_native_gpu_sap_shaders(backend,sap),
        128u,128u,std::nullopt,
        load_native_gpu_pcm_shaders(backend,pcm),
        load_native_gpu_dy_shaders(backend,dy_shader));
    auto* bridge_producer=bridge_owner.get();
    bridge_gpu.set_gpu_broadphase(std::move(bridge_owner));
    bridge_gpu.set_gpu_dy_device_admission_enabled(true);
    const auto make_bridge=[&](native::Scene& scene,float x) {
        const auto seed=scene.add_dynamic_sphere(0.5f,{x,1.f,0.f},1.f);
        const auto detached=scene.add_dynamic_sphere(
            0.5f,{x+0.85f,1.85f,0.f},1.f);
        const auto tail=scene.add_dynamic_sphere(
            0.5f,{x+1.7f,2.7f,0.f},1.f);
        const auto fixed=scene.add_static_sphere(0.5f,{x,8.f,0.f});
        scene.set_dynamics(seed,dynamics);
        scene.set_dynamics(detached,dynamics);
        scene.set_dynamics(tail,dynamics);
        return std::array<BodyId,4>{seed,detached,tail,fixed};
    };
    const std::array bridges_cpu{make_bridge(bridge_cpu,0.f),
                                 make_bridge(bridge_cpu,20.f),
                                 make_bridge(bridge_cpu,40.f)};
    const std::array bridges_gpu{make_bridge(bridge_gpu,0.f),
                                 make_bridge(bridge_gpu,20.f),
                                 make_bridge(bridge_gpu,40.f)};
    for(unsigned frame=0u;frame<40u;++frame) {
        bridge_cpu.step(seconds);
        bridge_gpu.step(seconds);
        bool sleeping=true;
        for(std::size_t i=0u;i<bridges_cpu.size();++i)
            for(std::size_t j=0u;j<3u;++j)
                sleeping &= bridge_cpu.body_is_sleeping(bridges_cpu[i][j]) &&
                            bridge_gpu.body_is_sleeping(bridges_gpu[i][j]);
        if(sleeping)break;
    }
    require(bridge_cpu.contacts().empty() && bridge_gpu.contacts().empty() &&
            bridge_gpu.pairs().size()==6u,
        "Retired bridge fixture lacks separated speculative pairs");
    for(std::size_t i=0u;i<bridges_cpu.size();++i) {
        const auto& a=bridges_cpu[i];
        const auto& b=bridges_gpu[i];
        for(std::size_t j=1u;j<3u;++j) {
            require(bridge_cpu.body_is_sleeping(a[0]) &&
                    bridge_cpu.body_is_sleeping(a[j]) &&
                    bridge_gpu.body_is_sleeping(b[0]) &&
                    bridge_gpu.body_is_sleeping(b[j]) &&
                    bridge_gpu.speculative_island_id(b[0])==
                        bridge_gpu.speculative_island_id(b[j]) &&
                    bridge_gpu.accurate_island_id(b[0])!=
                        bridge_gpu.accurate_island_id(b[j]),
                "Retired bridge fixture lost dormant speculative membership");
            bridge_cpu.set_shape_simulation_enabled(a[j],false);
            bridge_gpu.set_shape_simulation_enabled(b[j],false);
        }
        // The third retired component has no new wake source.
        if(i==2u)continue;
        const Vec3 position=i==0u?Vec3{-0.85f,1.f,0.f}:
                                  Vec3{19.15f,1.85f,0.f};
        bridge_cpu.set_position(a[3],position);
        bridge_gpu.set_position(b[3],position);
    }
    bridge_cpu.step(seconds);
    bridge_gpu.step(seconds);
    const auto bridge_schedule=bridge_producer->dy_launch_stats();
    require(bridge_cpu.contacts().size()==1u &&
            bridge_gpu.contacts().size()==1u &&
            bridge_gpu.pairs().size()==2u &&
            native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(bridge_gpu) &&
            !native::GpuPcmFrictionAnchorFixture::has_early_speculative_publication(bridge_gpu) &&
            bridge_schedule.device_admitted_tasks==1u &&
            bridge_schedule.device_admitted_bodies==1u &&
            bridge_schedule.device_admitted_descriptors==1u &&
            bridge_schedule.host_descriptor_inputs==0u &&
            bridge_schedule.device_task_readback_bytes==0u &&
            bridge_producer->dy_gpu_integrated_body_count()==3u,
        "Retired speculative bridge did not admit conditional free motion");
    for(std::size_t i=0u;i<bridges_cpu.size();++i)
        for(std::size_t j=0u;j<3u;++j) {
            const auto a=bridges_cpu[i][j],b=bridges_gpu[i][j];
            require(native::GpuPcmFrictionAnchorFixture::actor_has_selected_source(bridge_gpu,b),
                "Retired dynamic endpoint omitted from device wake graph");
            require(bridge_cpu.body_is_sleeping(a)==(i!=0u) &&
                    bridge_gpu.body_is_sleeping(b)==(i!=0u) &&
                    std::fabs(bridge_cpu.body_wake_counter(a)-
                              bridge_gpu.body_wake_counter(b))<1.e-5f,
                "Retired bridge wake propagated without a physical touch or lost a member");
            test::compound_compare_state(
                bridge_gpu.body_state(b),bridge_cpu.body_state(a),0.04f,
                "Retired bridge conditional integration diverged from CPU PGS");
        }
}

void verify_sleeping_new_touch_device_admission(
    fyzz::compute::Backend backend,const char* sap,
    const char* pcm,const char* dy_shader) {
    using namespace fyzz;
    auto shader=load_native_gpu_dy_shaders(backend,dy_shader);
    native::Scene cpu,gpu;
    auto owner=std::make_unique<
        physx_gpu::SourceScOwnedGpuBroadphaseNative>(
        backend,load_native_gpu_sap_shaders(backend,sap),
        128u,128u,std::nullopt,
        load_native_gpu_pcm_shaders(backend,pcm),shader);
    auto* producer=owner.get();
    gpu.set_gpu_broadphase(std::move(owner));
    gpu.set_gpu_dy_device_admission_enabled(true);
    const auto fixed_cpu=cpu.add_static_box(
        {0.5f,0.5f,0.5f},{0.f,0.f,0.f});
    const auto fixed_gpu=gpu.add_static_box(
        {0.5f,0.5f,0.5f},{0.f,0.f,0.f});
    const auto moving_cpu=cpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{0.f,2.5f,0.f},1.f);
    const auto moving_gpu=gpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{0.f,2.5f,0.f},1.f);
    RigidBodyDynamics dynamics{};
    dynamics.gravity_enabled=false;
    cpu.set_dynamics(moving_cpu,dynamics);
    gpu.set_dynamics(moving_gpu,dynamics);
    const auto isolated_cpu=cpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{100.f,2.5f,0.f},1.f);
    const auto isolated_gpu=gpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{100.f,2.5f,0.f},1.f);
    cpu.set_dynamics(isolated_cpu,dynamics);
    gpu.set_dynamics(isolated_gpu,dynamics);
    constexpr float seconds=1.f/30.f;
    for(unsigned frame=0u;frame<40u &&
        (!cpu.body_is_sleeping(moving_cpu) ||
         !gpu.body_is_sleeping(moving_gpu));++frame) {
        cpu.step(seconds);
        gpu.step(seconds);
    }
    require(cpu.body_is_sleeping(moving_cpu) &&
            gpu.body_is_sleeping(moving_gpu) &&
            cpu.body_is_sleeping(isolated_cpu) &&
            gpu.body_is_sleeping(isolated_gpu) &&
            cpu.contacts().empty() && gpu.contacts().empty(),
        "Free rigid bodies did not enter sleep before first contact");

    // A refreshed speculative candidate without touch must leave the
    // dormant source inactive, including its sleep counter.
    const Vec3 miss_pose{1.08f,3.58f,0.f};
    const Quat tilt{0.f,0.f,0.382683432f,0.923879533f};
    cpu.set_pose(fixed_cpu,miss_pose,tilt);
    gpu.set_pose(fixed_gpu,miss_pose,tilt);
    cpu.step(seconds);
    gpu.step(seconds);
    require(gpu.pairs().size()==1u &&
            cpu.contacts().empty() && gpu.contacts().empty() &&
            cpu.body_is_sleeping(moving_cpu) && gpu.body_is_sleeping(moving_gpu) &&
            gpu.body_wake_counter(moving_gpu)==0.f &&
            native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(gpu) &&
            producer->dy_gpu_integrated_body_count()==0u,
        "Non-touching dormant PCM candidate executed integration");
    test::compound_compare_state(
        gpu.body_state(moving_gpu),cpu.body_state(moving_cpu),0.003f,
        "Non-touching dormant PCM candidate changed motion");

    native::GpuPcmFrictionAnchorFixture::verify_compact_body_results(
        gpu,producer->dy_launch_stats());
    native::GpuPcmFrictionAnchorFixture::verify_pre_witness_device_admission(gpu);
    native::GpuPcmFrictionAnchorFixture::verify_singleton_wake_admission(gpu);
    const auto dormant_graph_revision=
        native::GpuPcmFrictionAnchorFixture::early_graph_revision(gpu);
    const Vec3 contact_pose{0.f,2.1f,0.f};
    cpu.set_pose(fixed_cpu,contact_pose,{});
    gpu.set_pose(fixed_gpu,contact_pose,{});
    require(cpu.body_is_sleeping(moving_cpu) &&
            gpu.body_is_sleeping(moving_gpu),
        "Static shape edit woke the isolated actor before physical touch");

    cpu.step(seconds);
    gpu.step(seconds);
    const auto schedule=producer->dy_launch_stats();
    require(cpu.contacts().size()==1u &&
            gpu.contacts().size()==1u &&
            cpu.found_contacts().size()==1u &&
            gpu.found_contacts().size()==1u &&
            !cpu.body_is_sleeping(moving_cpu) &&
            !gpu.body_is_sleeping(moving_gpu) &&
            native::GpuPcmFrictionAnchorFixture::
                has_early_device_admission(gpu) &&
            schedule.device_island_indirect_dispatches==1u &&
            schedule.device_admitted_tasks==1u &&
            schedule.device_admitted_descriptors==1u &&
            native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(gpu) &&
            producer->dy_gpu_integrated_body_count()==1u &&
            std::fabs(gpu.body_wake_counter(moving_gpu)-
                      cpu.body_wake_counter(moving_cpu))<1.e-5f,
        "New physical touch did not wake an early device-admitted island");
    native::GpuPcmFrictionAnchorFixture::
        verify_pre_witness_device_admission(gpu);
    native::GpuPcmFrictionAnchorFixture::verify_singleton_wake_admission(gpu);
    require(dormant_graph_revision!=0u &&
            native::GpuPcmFrictionAnchorFixture::early_graph_revision(gpu)==
                dormant_graph_revision &&
            producer->sc_island_source_retained_bytes()>=
                sizeof(native::GpuDyCandidateContact)+sizeof(std::uint32_t),
        "New touch on a retained dormant candidate rebuilt its source graph");
    require(!native::GpuPcmFrictionAnchorFixture::
                actor_has_selected_source(gpu,moving_gpu),
        "Retained dormant actor repeated pre-witness staging on physical wake");
    test::compound_compare_state(
        gpu.body_state(moving_gpu),cpu.body_state(moving_cpu),0.04f,
        "Sleeping first-touch device admission diverged from CPU PGS");

    // Retired contact endpoints must not be staged from stale Gu history.
    cpu.set_position(fixed_cpu,{0.f,-20.f,0.f});
    gpu.set_position(fixed_gpu,{0.f,-20.f,0.f});
    cpu.step(seconds);
    gpu.step(seconds);
    require(cpu.contacts().empty() && gpu.contacts().empty() &&
            gpu.pairs().empty() &&
            native::GpuPcmFrictionAnchorFixture::pcm_refresh_count(gpu)==0u &&
            !native::GpuPcmFrictionAnchorFixture::
                actor_has_selected_source(gpu,fixed_gpu) &&
            producer->dy_gpu_integrated_body_count()==1u,
        "Retired Gu endpoint consumed an actor-local staging slot");
    test::compound_compare_state(
        gpu.body_state(moving_gpu),cpu.body_state(moving_cpu),0.04f,
        "Retired contact changed free-flight motion");

    // An awake non-touching PCM candidate retains complete routing
    // even while an independent actor has no active numerical source.
    cpu.set_pose(moving_cpu,{0.f,2.5f,0.f},{});
    gpu.set_pose(moving_gpu,{0.f,2.5f,0.f},{});
    cpu.set_velocity(moving_cpu,{});
    gpu.set_velocity(moving_gpu,{});
    cpu.set_pose(fixed_cpu,miss_pose,tilt);
    gpu.set_pose(fixed_gpu,miss_pose,tilt);
    for(unsigned frame=0u;frame<4u;++frame) {
        cpu.step(seconds);
        gpu.step(seconds);
        require(cpu.pairs().size()==1u && gpu.pairs().size()==1u &&
                cpu.contacts().empty() && gpu.contacts().empty() &&
                !cpu.body_is_sleeping(moving_cpu) &&
                !gpu.body_is_sleeping(moving_gpu) &&
                cpu.body_is_sleeping(isolated_cpu) &&
                gpu.body_is_sleeping(isolated_gpu) &&
                native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(gpu) &&
                producer->dy_gpu_integrated_body_count()==1u,
            "Independent sleep changed complete PCM candidate admission");
        test::compound_compare_state(
            gpu.body_state(moving_gpu),cpu.body_state(moving_cpu),0.003f,
            "Retained mixed-population PCM routing changed free flight");
    }
    require(native::GpuPcmFrictionAnchorFixture::pcm_route_visits(gpu)==0u,
        "Independent sleeping actor forced complete PCM route reconstruction");

    native::Scene speculative_cpu,speculative_gpu;
    auto speculative_owner=std::make_unique<
        physx_gpu::SourceScOwnedGpuBroadphaseNative>(
        backend,load_native_gpu_sap_shaders(backend,sap),
        128u,128u,std::nullopt,
        load_native_gpu_pcm_shaders(backend,pcm),shader);
    auto* speculative_producer=speculative_owner.get();
    speculative_gpu.set_gpu_broadphase(std::move(speculative_owner));
    speculative_gpu.set_gpu_dy_device_admission_enabled(true);
    const auto make_joint=[&](native::Scene& scene,float x) {
        const auto a=scene.add_dynamic_box(
            {0.5f,0.5f,0.5f},{x,1.f,0.f},1.f);
        const auto b=scene.add_dynamic_box(
            {0.5f,0.5f,0.5f},{x-3.f,1.f,0.f},1.f);
        scene.set_dynamics(a,dynamics);
        scene.set_dynamics(b,dynamics);
        scene.create_center_distance_constraint(a,b,3.f);
        return std::array<BodyId,2>{a,b};
    };
    const auto joint_cpu=make_joint(speculative_cpu,0.f);
    const auto joint_gpu=make_joint(speculative_gpu,0.f);
    const auto dormant_cpu=make_joint(speculative_cpu,40.f);
    const auto dormant_gpu=make_joint(speculative_gpu,40.f);
    for(unsigned frame=0u;frame<40u &&
        (!speculative_cpu.body_is_sleeping(joint_cpu[0]) ||
         !speculative_gpu.body_is_sleeping(joint_gpu[0]) ||
         !speculative_cpu.body_is_sleeping(dormant_cpu[0]) ||
         !speculative_gpu.body_is_sleeping(dormant_gpu[0]));++frame) {
        speculative_cpu.step(seconds);
        speculative_gpu.step(seconds);
    }
    for(std::size_t i=0u;i<joint_cpu.size();++i)
        require(speculative_cpu.body_is_sleeping(joint_cpu[i]) &&
                speculative_gpu.body_is_sleeping(joint_gpu[i]),
            "Speculative activation fixture joint did not sleep");
    for(std::size_t i=0u;i<dormant_cpu.size();++i)
        require(speculative_cpu.body_is_sleeping(dormant_cpu[i]) &&
                speculative_gpu.body_is_sleeping(dormant_gpu[i]),
            "Independent joint component did not sleep");
    const auto add_candidate=[&](native::Scene& scene) {
        const Vec3 p{1.08f,2.08f,0.f};
        const Quat q{0.f,0.f,0.382683432f,0.923879533f};
        const auto id=scene.add_dynamic_box({0.5f,0.5f,0.5f},p,1.f);
        scene.set_dynamics(id,dynamics);
        scene.set_pose(id,p,q);
        return id;
    };
    const auto candidate_cpu=add_candidate(speculative_cpu);
    const auto candidate_gpu=add_candidate(speculative_gpu);
    speculative_cpu.step(seconds);
    speculative_gpu.step(seconds);
    const auto projected=speculative_producer->dy_launch_stats();
    require(speculative_gpu.pairs().size()==1u &&
            speculative_gpu.contacts().empty() &&
            speculative_cpu.contacts().empty() &&
            projected.device_island_indirect_dispatches==1u &&
            projected.device_admitted_tasks==1u &&
            projected.device_admitted_bodies==2u &&
            projected.device_admitted_descriptors==1u &&
            projected.device_joint_geometry_count==2u &&
            speculative_producer->dy_gpu_integrated_body_count()==3u &&
            native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(speculative_gpu),
        "SAP-only wake did not admit dormant joint bodies before Gu publication");
    native::GpuPcmFrictionAnchorFixture::
        verify_pre_witness_device_admission(speculative_gpu);
    for(std::size_t i=0u;i<joint_cpu.size();++i) {
        require(!speculative_cpu.body_is_sleeping(joint_cpu[i]) &&
                !speculative_gpu.body_is_sleeping(joint_gpu[i]) &&
                std::fabs(speculative_gpu.body_wake_counter(joint_gpu[i])-
                          speculative_cpu.body_wake_counter(joint_cpu[i]))<1.e-5f,
            "Speculative wake did not reach the retained joint component");
        test::compound_compare_state(
            speculative_gpu.body_state(joint_gpu[i]),
            speculative_cpu.body_state(joint_cpu[i]),0.003f,
            "Speculative joint activation changed numerical motion");
    }
    for(std::size_t i=0u;i<dormant_cpu.size();++i) {
        require(speculative_gpu.body_is_sleeping(dormant_gpu[i]) &&
                speculative_cpu.body_is_sleeping(dormant_cpu[i]),
            "Device admission activated an unrelated dormant joint component");
        test::compound_compare_state(
            speculative_gpu.body_state(dormant_gpu[i]),
            speculative_cpu.body_state(dormant_cpu[i]),0.003f,
            "Dormant device joint changed numerical motion");
    }
    test::compound_compare_state(
        speculative_gpu.body_state(candidate_gpu),
        speculative_cpu.body_state(candidate_cpu),0.003f,
        "Speculative activation changed unrelated free-flight motion");

    // A new static touch wakes two separate accurate components.
    const auto static_cpu=speculative_cpu.add_static_box(
        {0.5f,0.5f,0.5f},{10.f,10.f,0.f});
    const auto static_gpu=speculative_gpu.add_static_box(
        {0.5f,0.5f,0.5f},{10.f,10.f,0.f});
    for(unsigned frame=0u;frame<40u &&
        (!speculative_cpu.body_is_sleeping(candidate_cpu) ||
         !speculative_gpu.body_is_sleeping(candidate_gpu) ||
         !speculative_cpu.body_is_sleeping(joint_cpu[0]) ||
         !speculative_gpu.body_is_sleeping(joint_gpu[0]));++frame) {
        speculative_cpu.step(seconds);
        speculative_gpu.step(seconds);
    }
    require(speculative_cpu.body_is_sleeping(candidate_cpu) &&
            speculative_gpu.body_is_sleeping(candidate_gpu) &&
            speculative_cpu.body_is_sleeping(joint_cpu[0]) &&
            speculative_gpu.body_is_sleeping(joint_gpu[0]),
        "Physical-touch propagation fixture did not sleep");
    // Refresh an invalidated static candidate while the group sleeps.
    // The unchanged internal speculative miss requires no PCM work.
    const Vec3 group_miss{2.16f,3.16f,0.f};
    std::uint64_t group_wake_revision=0u;
    for(unsigned frame=0u;frame<2u;++frame) {
        speculative_cpu.set_pose(static_cpu,group_miss,{});
        speculative_gpu.set_pose(static_gpu,group_miss,{});
        speculative_cpu.step(seconds);
        speculative_gpu.step(seconds);
        const auto revision=native::GpuPcmFrictionAnchorFixture::
            early_wake_revision(speculative_gpu);
        require(speculative_gpu.pairs().size()==2u &&
                speculative_gpu.contacts().empty() &&
                speculative_cpu.contacts().empty() &&
                speculative_gpu.body_is_sleeping(candidate_gpu) &&
                speculative_gpu.body_is_sleeping(joint_gpu[0]) &&
                native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(speculative_gpu) &&
                native::GpuPcmFrictionAnchorFixture::pcm_refresh_count(speculative_gpu)==1u &&
                speculative_producer->dy_gpu_integrated_body_count()==0u,
            "Speculative wake group integrated without a physical touch");
        const auto nodes=native::GpuPcmFrictionAnchorFixture::
            early_actor_roster(speculative_gpu).size();
        physx_gpu::SourceScDeviceIslandFixture::verify_island_source_extent(
            *speculative_producer,nodes,0u);
        if(frame==0u)group_wake_revision=revision;
        else {
            require(revision==group_wake_revision &&
                    speculative_producer->sc_island_source_retained_bytes()==
                       native::GpuPcmFrictionAnchorFixture::candidate_source_bytes(speculative_gpu),
                "Unchanged speculative wake membership was retransferred");
            const auto stats=speculative_producer->dy_launch_stats();
            require(stats.retained_integration_prefix_records==nodes &&
                    stats.integration_admission_visits==0u &&
                    stats.integration_packing_visits==0u &&
                    stats.integration_record_upload_bytes==0u &&
                    stats.motion_report_readback_bytes==16u &&
                    speculative_producer->gpu_dy_deactivated_motion_sources().empty(),
                "Unchanged dormant graph repeated numerical preparation or published sleep events");
            for(const auto id:native::GpuPcmFrictionAnchorFixture::
                    early_actor_roster(speculative_gpu))
                require(!native::GpuPcmFrictionAnchorFixture::
                            actor_has_selected_source(speculative_gpu,id),
                    "Retained dormant graph repeated pre-witness actor staging");
        }
        native::GpuPcmFrictionAnchorFixture::
            verify_pre_witness_device_admission(speculative_gpu);
    }
    // A dormant numerical-property edit needs no pre-witness actor
    // traversal, even when the next physical touch wakes the component.
    auto dormant_dynamics=dynamics;
    dormant_dynamics.linear_damping=0.125f;
    speculative_cpu.set_dynamics(joint_cpu[0],dormant_dynamics);
    speculative_gpu.set_dynamics(joint_gpu[0],dormant_dynamics);
    speculative_cpu.set_pose(static_cpu,group_miss,{});
    speculative_gpu.set_pose(static_gpu,group_miss,{});
    speculative_cpu.step(seconds);
    speculative_gpu.step(seconds);
    const auto edited=speculative_producer->dy_launch_stats();
    const auto dormant_nodes=native::GpuPcmFrictionAnchorFixture::
        early_actor_roster(speculative_gpu).size();
    require(native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(speculative_gpu) &&
            speculative_producer->dy_gpu_integrated_body_count()==0u &&
            edited.retained_integration_prefix_records==dormant_nodes-1u &&
            edited.integration_admission_visits==1u &&
            edited.integration_packing_visits==1u,
        "Dormant property edit reconsidered unrelated numerical sources");
    const Vec3 new_touch{1.08f,2.75f,0.f};
    speculative_cpu.set_pose(static_cpu,new_touch,{});
    speculative_gpu.set_pose(static_gpu,new_touch,{});
    speculative_cpu.step(seconds);
    speculative_gpu.step(seconds);
    const auto physical_wake=speculative_producer->dy_launch_stats();
    require(speculative_cpu.contacts().size()==1u &&
            speculative_gpu.contacts().size()==1u &&
            speculative_gpu.accurate_island_id(candidate_gpu)!=
                speculative_gpu.accurate_island_id(joint_gpu[0]) &&
            physical_wake.device_island_indirect_dispatches==1u &&
            physical_wake.device_admitted_tasks==2u &&
            physical_wake.device_admitted_bodies==3u &&
            physical_wake.device_admitted_descriptors==2u &&
            native::GpuPcmFrictionAnchorFixture::pcm_refresh_count(speculative_gpu)==1u &&
            speculative_producer->dy_gpu_integrated_body_count()==3u &&
            native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(speculative_gpu),
        "Resident physical touch failed to activate separate accurate islands");
    native::GpuPcmFrictionAnchorFixture::
        verify_pre_witness_device_admission(speculative_gpu);
    for(std::size_t i=0u;i<joint_cpu.size();++i) {
        require(std::fabs(speculative_gpu.body_wake_counter(joint_gpu[i])-
                          speculative_cpu.body_wake_counter(joint_cpu[i]))<1.e-5f,
            "Physical-touch propagation lost joint wake state");
        test::compound_compare_state(
            speculative_gpu.body_state(joint_gpu[i]),
            speculative_cpu.body_state(joint_cpu[i]),0.003f,
            "Physical-touch speculative wake changed joint motion");
    }
    require(std::fabs(speculative_gpu.body_wake_counter(candidate_gpu)-
                      speculative_cpu.body_wake_counter(candidate_cpu))<1.e-5f,
        "Physical-touch propagation lost contact wake state");
    test::compound_compare_state(
        speculative_gpu.body_state(candidate_gpu),
        speculative_cpu.body_state(candidate_cpu),0.04f,
        "Physical-touch speculative wake changed contact motion");

    verify_retired_bridge_wake_admission(backend,sap,pcm,dy_shader);

    // Dormant CPU Gu contacts are numerical candidates, not wake authority.
    // A new PCM touch activates only the first of two sleeping components.
    native::Scene mixed_cpu,mixed_gpu;
    mixed_cpu.set_pcm_plane_box(false);
    mixed_gpu.set_pcm_plane_box(false);
    auto mixed_owner=std::make_unique<
        physx_gpu::SourceScOwnedGpuBroadphaseNative>(
        backend,load_native_gpu_sap_shaders(backend,sap),
        128u,128u,std::nullopt,
        load_native_gpu_pcm_shaders(backend,pcm),shader);
    auto* mixed_producer=mixed_owner.get();
    mixed_gpu.set_gpu_broadphase(std::move(mixed_owner));
    mixed_gpu.set_gpu_dy_device_admission_enabled(true);
    mixed_cpu.add_static_floor(0.f);
    mixed_gpu.add_static_floor(0.f);
    const auto make_mixed=[&](native::Scene& scene,float x) {
        const auto body=scene.add_dynamic_box(
            {0.5f,0.5f,0.5f},{x,0.5f,0.f},1.f);
        const auto fixed=scene.add_static_box(
            {0.5f,0.5f,0.5f},{x,8.f,0.f});
        scene.set_dynamics(body,dynamics);
        return std::array<BodyId,2>{body,fixed};
    };
    const std::array mixed_c{make_mixed(mixed_cpu,0.f),
                             make_mixed(mixed_cpu,20.f),
                             make_mixed(mixed_cpu,40.f)};
    const std::array mixed_g{make_mixed(mixed_gpu,0.f),
                             make_mixed(mixed_gpu,20.f),
                             make_mixed(mixed_gpu,40.f)};
    bool staggered_retirement=false, reinserted=false;
    for(unsigned frame=0u;frame<40u;++frame) {
        // Retire the first contact group while both later groups remain
        // active, then append the same retained contact group on wake.
        if(frame>0u && frame<5u)
            for(std::size_t i=1u;i<mixed_g.size();++i) {
                mixed_cpu.set_velocity(mixed_c[i][0],{});
                mixed_gpu.set_velocity(mixed_g[i][0],{});
            }
        const bool wake=staggered_retirement && !reinserted;
        if(wake) {
            mixed_cpu.set_velocity(mixed_c[0][0],{});
            mixed_gpu.set_velocity(mixed_g[0][0],{});
        }
        mixed_cpu.step(seconds);
        mixed_gpu.step(seconds);
        native::GpuPcmFrictionAnchorFixture::verify_active_manager_order(mixed_gpu);
        if(wake) {
            require(!mixed_gpu.body_is_sleeping(mixed_g[0][0]) &&
                    native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(mixed_gpu),
                "Retained contact group did not reenter submitted publication");
            reinserted=true;
        }
        if(mixed_gpu.body_is_sleeping(mixed_g[0][0]) &&
           !mixed_gpu.body_is_sleeping(mixed_g[1][0]) &&
           !mixed_gpu.body_is_sleeping(mixed_g[2][0]))
            staggered_retirement=true;
        if(frame==0u) {
            const auto stats=mixed_producer->dy_launch_stats();
            require(native::GpuPcmFrictionAnchorFixture::pcm_refresh_count(mixed_gpu)==0u &&
                    native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(mixed_gpu) &&
                    stats.device_admitted_tasks==mixed_g.size() &&
                    stats.host_descriptor_inputs==0u &&
                    stats.device_task_readback_bytes==0u,
                "Gu-only membership waited for PCM despite having no PCM candidates");
        }
        bool sleeping=true;
        for(std::size_t i=0u;i<mixed_c.size();++i)
            sleeping &= mixed_cpu.body_is_sleeping(mixed_c[i][0]) &&
                        mixed_gpu.body_is_sleeping(mixed_g[i][0]);
        if(sleeping)break;
    }
    require(staggered_retirement && reinserted,
        "Mixed contact fixture did not exercise ordered retirement and reinsertion");
    require(mixed_cpu.contacts().size()==mixed_c.size() &&
            mixed_gpu.contacts().size()==mixed_g.size(),
        "Mixed wake fixture lost its dormant Gu floor contacts");
    for(std::size_t i=0u;i<mixed_c.size();++i)
        require(mixed_cpu.body_is_sleeping(mixed_c[i][0]) &&
                mixed_gpu.body_is_sleeping(mixed_g[i][0]),
            "Mixed wake fixture did not sleep");
    mixed_cpu.set_position(mixed_c[0][1],{-0.85f,0.5f,0.f});
    mixed_gpu.set_position(mixed_g[0][1],{-0.85f,0.5f,0.f});
    const Vec3 miss_position{21.08f,1.58f,0.f};
    const Quat miss_rotation{0.f,0.f,0.382683432f,0.923879533f};
    mixed_cpu.set_pose(mixed_c[1][1],miss_position,miss_rotation);
    mixed_gpu.set_pose(mixed_g[1][1],miss_position,miss_rotation);
    require(mixed_gpu.body_is_sleeping(mixed_g[0][0]) &&
            mixed_gpu.body_is_sleeping(mixed_g[1][0]),
        "Static edit woke mixed Gu candidates before physical touch");
    mixed_cpu.step(seconds);
    mixed_gpu.step(seconds);
    const auto mixed_schedule=mixed_producer->dy_launch_stats();
    require(mixed_cpu.contacts().size()==mixed_c.size()+1u &&
            mixed_gpu.contacts().size()==mixed_g.size()+1u &&
            native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(mixed_gpu) &&
            mixed_schedule.device_admitted_tasks==1u &&
            mixed_schedule.device_admitted_bodies==1u &&
            mixed_schedule.device_admitted_descriptors==2u &&
            mixed_schedule.host_descriptor_inputs==0u &&
            mixed_schedule.device_task_readback_bytes==0u &&
            mixed_producer->dy_gpu_integrated_body_count()==1u &&
            mixed_producer->dy_cpu_gu_geometry_bytes()>0u &&
            !mixed_cpu.body_is_sleeping(mixed_c[0][0]) &&
            !mixed_gpu.body_is_sleeping(mixed_g[0][0]) &&
            mixed_cpu.body_is_sleeping(mixed_c[1][0]) &&
            mixed_gpu.body_is_sleeping(mixed_g[1][0]) &&
            mixed_cpu.body_is_sleeping(mixed_c[2][0]) &&
            mixed_gpu.body_is_sleeping(mixed_g[2][0]),
        "Mixed dormant Gu sources did not follow device wake authorization");
    native::GpuPcmFrictionAnchorFixture::verify(mixed_cpu,mixed_gpu);
    native::GpuPcmFrictionAnchorFixture::verify_pcm_contact_arena(mixed_gpu);
    native::GpuPcmFrictionAnchorFixture::
        verify_device_admitted_contact_sources(mixed_gpu);
    for(const auto& manager:mixed_gpu.contacts())
        if(manager.pair.a==mixed_g[1][0] || manager.pair.b==mixed_g[1][0] ||
           manager.pair.a==mixed_g[2][0] || manager.pair.b==mixed_g[2][0])
            require(manager.friction_patch_count==0u,
                "Unactivated Gu candidate published friction history");
    for(std::size_t i=0u;i<mixed_c.size();++i) {
        require(std::fabs(mixed_cpu.body_wake_counter(mixed_c[i][0])-
                          mixed_gpu.body_wake_counter(mixed_g[i][0]))<1.e-5f,
            "Mixed Gu wake counter diverged");
        test::compound_compare_state(
            mixed_gpu.body_state(mixed_g[i][0]),
            mixed_cpu.body_state(mixed_c[i][0]),0.04f,
            "Mixed conditional Gu response diverged from CPU PGS");
    }

    // Removing the finite candidates leaves active Gu and dormant Gu
    // in a scene that still enables finite PCM.
    for(std::size_t i=0u;i<2u;++i) {
        const Vec3 remote{20.f*float(i),8.f,0.f};
        mixed_cpu.set_position(mixed_c[i][1],remote);
        mixed_gpu.set_position(mixed_g[i][1],remote);
    }
    mixed_cpu.step(seconds);
    mixed_gpu.step(seconds);
    const auto gu_schedule=mixed_producer->dy_launch_stats();
    require(native::GpuPcmFrictionAnchorFixture::pcm_refresh_count(mixed_gpu)==0u &&
            native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(mixed_gpu) &&
            gu_schedule.device_admitted_tasks==1u &&
            gu_schedule.device_admitted_descriptors==1u &&
            gu_schedule.host_descriptor_inputs==0u &&
            gu_schedule.device_task_readback_bytes==0u &&
            mixed_gpu.contacts().size()==mixed_g.size() &&
            mixed_cpu.contacts().size()==mixed_c.size() &&
            mixed_gpu.lost_contacts().size()==1u &&
            mixed_producer->dy_gpu_integrated_body_count()==1u,
        "Retiring the last PCM candidates restored host numerical scheduling");
    native::GpuPcmFrictionAnchorFixture::verify_pcm_contact_arena(mixed_gpu);
    native::GpuPcmFrictionAnchorFixture::verify_device_admitted_contact_sources(mixed_gpu);
    for(std::size_t i=0u;i<mixed_c.size();++i) {
        require(mixed_cpu.body_is_sleeping(mixed_c[i][0])==
                    mixed_gpu.body_is_sleeping(mixed_g[i][0]),
            "Gu-only membership changed dormant component activity");
        test::compound_compare_state(
            mixed_gpu.body_state(mixed_g[i][0]),
            mixed_cpu.body_state(mixed_c[i][0]),0.04f,
            "Gu-only membership after PCM retirement diverged from CPU PGS");
    }

    native::Scene ready_cpu,ready_gpu;
    auto ready_owner=std::make_unique<
        physx_gpu::SourceScOwnedGpuBroadphaseNative>(
        backend,load_native_gpu_sap_shaders(backend,sap),
        128u,128u,std::nullopt,
        load_native_gpu_pcm_shaders(backend,pcm),std::move(shader));
    auto* ready_producer=ready_owner.get();
    ready_gpu.set_gpu_broadphase(std::move(ready_owner));
    ready_gpu.set_gpu_dy_device_admission_enabled(true);
    const auto make_ready_chain=[&](native::Scene& scene) {
        std::array<BodyId,4> ids{};
        for(unsigned i=0u;i<3u;++i) {
            ids[i]=scene.add_dynamic_box(
                {0.5f,0.5f,0.5f},{3.f*i,1.f,0.f},1.f);
            scene.set_dynamics(ids[i],dynamics);
        }
        ids[3]=scene.add_static_box({0.5f,0.5f,0.5f},{20.f,20.f,0.f});
        scene.create_center_distance_constraint(ids[0],ids[1],3.f);
        scene.create_center_distance_constraint(ids[1],ids[2],3.f);
        // A zero-response PCM manager keeps the early numerical epoch live.
        auto contact_dynamics=dynamics;
        contact_dynamics.max_contact_impulse=0.f;
        scene.set_dynamics(ids[2],contact_dynamics);
        scene.add_static_box({0.5f,0.5f,0.5f},{6.f,0.003f,0.f});
        return ids;
    };
    const auto ready_c=make_ready_chain(ready_cpu);
    const auto ready_g=make_ready_chain(ready_gpu);
    const auto add_awake_free=[&](native::Scene& scene) {
        const auto id=scene.add_dynamic_box({0.5f,0.5f,0.5f},{0.f,30.f,0.f},1.f);
        scene.set_dynamics(id,dynamics);
        scene.set_velocity(id,{4.f,0.f,0.f});
        return id;
    };
    const auto free_c=add_awake_free(ready_cpu);
    const auto free_g=add_awake_free(ready_gpu);
    bool mixed_ready=false;
    for(unsigned frame=0u;frame<20u;++frame) {
        ready_cpu.set_velocity(ready_c[0],{});
        ready_gpu.set_velocity(ready_g[0],{});
        const Vec3 remote{20.f+0.01f*frame,20.f,0.f};
        ready_cpu.set_pose(ready_c[3],remote,{});
        ready_gpu.set_pose(ready_g[3],remote,{});
        ready_cpu.step(seconds);
        ready_gpu.step(seconds);
        for(unsigned i=0u;i<3u;++i) {
            require(!ready_cpu.body_is_sleeping(ready_c[i]) &&
                    !ready_gpu.body_is_sleeping(ready_g[i]) &&
                    ready_cpu.body_ready_for_sleep(ready_c[i])==
                        ready_gpu.body_ready_for_sleep(ready_g[i]),
                "Ready member prematurely deactivated its joint component");
            test::compound_compare_state(
                ready_gpu.body_state(ready_g[i]),ready_cpu.body_state(ready_c[i]),
                0.003f,"Mixed-readiness joint motion diverged");
        }
        if(ready_gpu.body_ready_for_sleep(ready_g[1]) &&
           ready_gpu.body_ready_for_sleep(ready_g[2])) {
            const auto active=ready_producer->dy_launch_stats();
            require(!ready_gpu.body_ready_for_sleep(ready_g[0]) &&
                    active.device_island_indirect_dispatches==1u &&
                    active.device_admitted_tasks==1u &&
                    active.device_admitted_bodies==3u &&
                    active.device_admitted_descriptors==2u,
                "Sleep-ready joint members prevented device admission");
            native::GpuPcmFrictionAnchorFixture::
                verify_pre_witness_device_admission(ready_gpu);
            mixed_ready=true;
            break;
        }
    }
    require(mixed_ready,"Joint component never reached mixed sleep readiness");
    const auto publication=native::GpuPcmFrictionAnchorFixture::island_activity_identity(ready_gpu);
    const auto wake_revision=native::GpuPcmFrictionAnchorFixture::early_wake_revision(ready_gpu);
    ready_cpu.set_velocity(ready_c[0],{});
    ready_gpu.set_velocity(ready_g[0],{});
    ready_cpu.step(seconds);
    ready_gpu.step(seconds);
    require(native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(ready_gpu) &&
            ready_producer->dy_gpu_integrated_body_count()==4u,
        "Mixed-readiness component waited for Sc integration authorization");
    require(native::GpuPcmFrictionAnchorFixture::early_wake_revision(ready_gpu)==wake_revision &&
            native::GpuPcmFrictionAnchorFixture::reused_activity(ready_gpu) &&
            ready_producer->dy_launch_stats().retained_integration_prefix_records==1u &&
            ready_producer->dy_launch_stats().integration_admission_visits==3u,
        "Readiness changes invalidated unrelated resident integration records");
    test::compound_compare_state(ready_gpu.body_state(free_g),ready_cpu.body_state(free_c),
        0.003f,"Readiness changes disturbed independent free-flight motion");
    const auto published=native::GpuPcmFrictionAnchorFixture::island_activity_identity(ready_gpu);
    require(std::get<0>(publication)==std::get<0>(published) &&
            std::get<2>(publication)==std::get<2>(published) &&
            std::get<3>(publication)==std::get<3>(published),
        "Unchanged mixed-readiness component repeated accurate activity or publication preparation");
    for(unsigned i=0u;i<3u;++i)
        test::compound_compare_state(
            ready_gpu.body_state(ready_g[i]),ready_cpu.body_state(ready_c[i]),
            0.003f,"Early mixed-readiness motion diverged");
    ready_cpu.set_velocity(ready_c[0],{});
    ready_gpu.set_velocity(ready_g[0],{});
    ready_cpu.step(seconds);
    ready_gpu.step(seconds);
    const auto stable_ready=ready_producer->dy_launch_stats();
    require(native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(ready_gpu) &&
            ready_producer->dy_gpu_integrated_body_count()==4u &&
            native::GpuPcmFrictionAnchorFixture::reused_activity(ready_gpu) &&
            native::GpuPcmFrictionAnchorFixture::only_actor_edits(ready_gpu,{ready_g[0]}) &&
            stable_ready.retained_integration_prefix_records==3u &&
            stable_ready.integration_admission_visits==1u &&
            stable_ready.motion_report_readback_bytes==24u,
        "Unchanged conditional integration records were reconsidered");
    for(unsigned i=0u;i<3u;++i) {
        require(ready_gpu.body_ready_for_sleep(ready_g[i])==
                    ready_cpu.body_ready_for_sleep(ready_c[i]) &&
                !ready_gpu.body_is_sleeping(ready_g[i]),
            "Retained conditional record changed component readiness");
        test::compound_compare_state(
            ready_gpu.body_state(ready_g[i]),ready_cpu.body_state(ready_c[i]),
            0.003f,"Retained conditional integration diverged");
    }
    // An authored wake removes one retained conditional classification.
    ready_cpu.set_velocity(ready_c[1],{});
    ready_gpu.set_velocity(ready_g[1],{});
    ready_cpu.step(seconds);
    ready_gpu.step(seconds);
    require(!ready_gpu.body_ready_for_sleep(ready_g[1]) &&
            ready_gpu.body_ready_for_sleep(ready_g[2]) &&
            ready_producer->dy_gpu_integrated_body_count()==4u &&
            ready_producer->dy_launch_stats().integration_admission_visits==2u,
        "Authored wake lost retained conditional ownership");
    bool slept=false;
    for(unsigned frame=0u;frame<20u;++frame) {
        const Vec3 remote{21.f+0.01f*frame,20.f,0.f};
        ready_cpu.set_pose(ready_c[3],remote,{});
        ready_gpu.set_pose(ready_g[3],remote,{});
        ready_cpu.step(seconds);
        ready_gpu.step(seconds);
        for(unsigned i=0u;i<3u;++i)
            require(ready_cpu.body_is_sleeping(ready_c[i])==
                    ready_gpu.body_is_sleeping(ready_g[i]),
                "Joint component sleep arbitration diverged");
        if(ready_gpu.body_is_sleeping(ready_g[0])) {
            require(ready_gpu.body_is_sleeping(ready_g[1]) &&
                    ready_gpu.body_is_sleeping(ready_g[2]),
                "Ready component did not deactivate together");
            require(native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(ready_gpu) &&
                    ready_producer->dy_gpu_integrated_body_count()==1u &&
                    ready_producer->dy_launch_stats().device_admitted_tasks==0u &&
                    !ready_gpu.body_is_sleeping(free_g),
                "Inactive accurate component executed numerical integration");
            const auto sources=ready_producer->gpu_dy_deactivated_motion_sources();
            const auto deactivated=ready_gpu.deactivating_accurate_nodes();
            const auto cpu_deactivated=ready_cpu.deactivating_accurate_nodes();
            require(sources.size()==3u && deactivated.size()==3u &&
                    ready_producer->dy_launch_stats().motion_report_readback_bytes==28u &&
                    std::ranges::equal(deactivated,cpu_deactivated),
                "Device sleep admission did not publish the complete component in source order");
            native::GpuPcmFrictionAnchorFixture::verify_active_manager_order(ready_gpu);
            slept=true;
            break;
        }
    }
    require(slept,"Fully ready joint component did not deactivate");
    // The unchanged numerical roster retains the dormant graph and free flight.
    for(unsigned frame=0u;frame<2u;++frame) {
        const auto activity=native::GpuPcmFrictionAnchorFixture::island_activity_identity(ready_gpu);
        const Vec3 remote{22.f+0.01f*frame,20.f,0.f};
        ready_cpu.set_pose(ready_c[3],remote,{});
        ready_gpu.set_pose(ready_g[3],remote,{});
        ready_cpu.step(seconds);
        ready_gpu.step(seconds);
        const auto stats=ready_producer->dy_launch_stats();
        require(native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(ready_gpu) &&
                ready_producer->dy_gpu_integrated_body_count()==1u &&
                stats.device_admitted_tasks==0u &&
                stats.motion_report_readback_bytes==16u &&
                ready_producer->gpu_dy_deactivated_motion_sources().empty(),
            "Dormant joint component executed or republished sleep beside independent free flight");
        require(native::GpuPcmFrictionAnchorFixture::pcm_refresh_count(ready_gpu)==0u &&
                native::GpuPcmFrictionAnchorFixture::reused_contact_preps(ready_gpu,seconds)==1u,
            "Dormant zero-response PCM invalidated its retained numerical reservation");
        if(frame==1u)
            require(native::GpuPcmFrictionAnchorFixture::reused_activity(ready_gpu) &&
                    native::GpuPcmFrictionAnchorFixture::only_actor_edits(ready_gpu,{}) &&
                    stats.retained_integration_prefix_records==4u &&
                    stats.integration_admission_visits==0u &&
                    stats.integration_packing_visits==0u &&
                    activity==native::GpuPcmFrictionAnchorFixture::island_activity_identity(ready_gpu),
                "Mixed awake and dormant activity repeated island or numerical preparation");
        for(unsigned i=0u;i<3u;++i) {
            require(ready_gpu.body_is_sleeping(ready_g[i]) &&
                    ready_cpu.body_is_sleeping(ready_c[i]),
                "Retained dormant graph changed component activity");
            test::compound_compare_state(
                ready_gpu.body_state(ready_g[i]),ready_cpu.body_state(ready_c[i]),
                0.003f,"Retained dormant graph changed body state");
        }
        test::compound_compare_state(ready_gpu.body_state(free_g),ready_cpu.body_state(free_c),
            0.003f,"Independent free-flight motion diverged beside dormant graph");
    }
    // A dormant property edit and independent velocity edit retain unrelated records.
    auto dormant_edit=dynamics;
    dormant_edit.linear_damping=0.125f;
    ready_cpu.set_dynamics(ready_c[0],dormant_edit);
    ready_gpu.set_dynamics(ready_g[0],dormant_edit);
    ready_cpu.set_velocity(free_c,{3.f,0.f,0.f});
    ready_gpu.set_velocity(free_g,{3.f,0.f,0.f});
    ready_cpu.step(seconds);
    ready_gpu.step(seconds);
    const auto mixed_edit=ready_producer->dy_launch_stats();
    require(native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(ready_gpu) &&
            native::GpuPcmFrictionAnchorFixture::reused_activity(ready_gpu) &&
            native::GpuPcmFrictionAnchorFixture::only_actor_edits(
                ready_gpu,{ready_g[0],free_g}) &&
            mixed_edit.retained_integration_prefix_records==2u &&
            mixed_edit.integration_admission_visits==2u &&
            ready_producer->dy_gpu_integrated_body_count()==1u &&
            ready_producer->gpu_dy_deactivated_motion_sources().empty(),
        "Sparse mixed-activity edits reconsidered unrelated actors");
    test::compound_compare_state(ready_gpu.body_state(free_g),ready_cpu.body_state(free_c),
        0.003f,"Sparse mixed-activity edit changed free flight");
    // An independently sleeping actor has no numerical source until an authored wake.
    const auto add_isolated=[&](native::Scene& scene) {
        const auto id=scene.add_dynamic_box({0.5f,0.5f,0.5f},{0.f,80.f,0.f},1.f);
        scene.set_dynamics(id,dynamics);
        return id;
    };
    const auto isolated_c=add_isolated(ready_cpu);
    const auto isolated_g=add_isolated(ready_gpu);
    for(unsigned frame=0u;frame<40u &&
        (!ready_cpu.body_is_sleeping(isolated_c) ||
         !ready_gpu.body_is_sleeping(isolated_g));++frame) {
        ready_cpu.step(seconds);
        ready_gpu.step(seconds);
    }
    require(ready_cpu.body_is_sleeping(isolated_c) &&
            ready_gpu.body_is_sleeping(isolated_g),
        "Independent actor did not sleep beside the retained graph");
    for(unsigned frame=0u;frame<3u;++frame) {
        ready_cpu.step(seconds);
        ready_gpu.step(seconds);
    }
    const auto partial=ready_producer->dy_launch_stats();
    require(native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(ready_gpu) &&
            native::GpuPcmFrictionAnchorFixture::reused_activity(ready_gpu) &&
            native::GpuPcmFrictionAnchorFixture::only_actor_edits(ready_gpu,{}) &&
            native::GpuPcmFrictionAnchorFixture::prewitness_actor_bypasses(ready_gpu)==0u &&
            partial.retained_integration_prefix_records==4u &&
            partial.integration_admission_visits==0u &&
            ready_producer->dy_gpu_integrated_body_count()==1u,
        "Unrelated sleeping actor invalidated retained numerical ownership");
    native::GpuPcmFrictionAnchorFixture::verify_pre_witness_device_admission(ready_gpu);
    ready_cpu.set_velocity(isolated_c,{1.f,0.f,0.f});
    ready_gpu.set_velocity(isolated_g,{1.f,0.f,0.f});
    ready_cpu.step(seconds);
    ready_gpu.step(seconds);
    const auto appended=ready_producer->dy_launch_stats();
    require(native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(ready_gpu) &&
            native::GpuPcmFrictionAnchorFixture::reused_activity(ready_gpu) &&
            native::GpuPcmFrictionAnchorFixture::only_actor_edits(ready_gpu,{isolated_g}) &&
            appended.retained_integration_prefix_records==4u &&
            appended.integration_admission_visits==1u &&
            native::GpuPcmFrictionAnchorFixture::sparse_singleton_activity(
                ready_gpu,isolated_g,true) &&
            ready_producer->dy_gpu_integrated_body_count()==2u,
        "Independent wake rebuilt the retained numerical prefix");
    native::GpuPcmFrictionAnchorFixture::verify_pre_witness_device_admission(ready_gpu);
    test::compound_compare_state(ready_gpu.body_state(isolated_g),ready_cpu.body_state(isolated_c),
        0.003f,"Sparse independent wake changed motion");
    // Deactivate the earlier free source while its successor remains awake.
    ready_cpu.set_velocity(free_c,{});
    ready_gpu.set_velocity(free_g,{});
    bool free_slept=false;
    for(unsigned frame=0u;frame<40u;++frame) {
        ready_cpu.step(seconds);
        ready_gpu.step(seconds);
        require(ready_gpu.body_is_sleeping(free_g)==ready_cpu.body_is_sleeping(free_c) &&
                ready_gpu.body_ready_for_sleep(free_g)==ready_cpu.body_ready_for_sleep(free_c) &&
                !ready_gpu.body_is_sleeping(isolated_g),
            "Independent sleep arbitration diverged");
        if(!ready_gpu.body_is_sleeping(free_g))continue;
        const auto stats=ready_producer->dy_launch_stats();
        require(native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(ready_gpu) &&
                native::GpuPcmFrictionAnchorFixture::reused_activity(ready_gpu) &&
                stats.retained_integration_prefix_records==4u &&
                stats.integration_admission_visits==1u &&
                ready_producer->dy_gpu_integrated_body_count()==1u &&
                ready_producer->gpu_dy_deactivated_motion_sources().size()==1u &&
                native::GpuPcmFrictionAnchorFixture::sparse_singleton_activity(
                    ready_gpu,free_g,false) &&
                std::ranges::equal(ready_gpu.deactivating_accurate_nodes(),
                                   ready_cpu.deactivating_accurate_nodes()),
            "Independent sleep rebuilt the numerical roster or omitted its event");
        free_slept=true;
        break;
    }
    require(free_slept,"Independent free source did not deactivate");
    ready_cpu.step(seconds);
    ready_gpu.step(seconds);
    const auto compacted=ready_producer->dy_launch_stats();
    require(native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(ready_gpu) &&
            native::GpuPcmFrictionAnchorFixture::reused_activity(ready_gpu) &&
            compacted.retained_integration_prefix_records==3u &&
            compacted.integration_admission_visits==1u &&
            ready_producer->dy_gpu_integrated_body_count()==1u &&
            ready_producer->gpu_dy_deactivated_motion_sources().empty(),
        "Free-flight retirement reconsidered unrelated numerical records");
    native::GpuPcmFrictionAnchorFixture::verify_pre_witness_device_admission(ready_gpu);
    test::compound_compare_state(ready_gpu.body_state(isolated_g),ready_cpu.body_state(isolated_c),
        0.003f,"Free-flight compaction changed the displaced actor's motion");
    const auto compacted_activity=
        native::GpuPcmFrictionAnchorFixture::island_activity_identity(ready_gpu);
    ready_cpu.step(seconds);
    ready_gpu.step(seconds);
    require(ready_producer->dy_launch_stats().retained_integration_prefix_records==4u &&
            ready_producer->dy_launch_stats().integration_admission_visits==0u &&
            compacted_activity==
                native::GpuPcmFrictionAnchorFixture::island_activity_identity(ready_gpu),
        "Compacted free-flight membership repeated island or numerical preparation");
    // Multiple edits of a dormant actor share one pending identity.
    auto edited_dynamics=dynamics;
    edited_dynamics.position_iterations=dynamics.position_iterations==1u?2u:1u;
    for(unsigned edit=0u;edit<64u;++edit)
        ready_gpu.set_dynamics(ready_g[1],edit&1u?dynamics:edited_dynamics);
    ready_cpu.set_velocity(ready_c[1],{});
    ready_gpu.set_velocity(ready_g[1],{});
    ready_cpu.step(seconds);
    ready_gpu.step(seconds);
    require(native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(ready_gpu) &&
            ready_producer->dy_launch_stats().device_admitted_bodies==3u,
        "Authored wake did not reach resident candidate activity");
    for(unsigned i=0u;i<3u;++i) {
        require(!ready_gpu.body_is_sleeping(ready_g[i]) &&
                !ready_cpu.body_is_sleeping(ready_c[i]),
            "Authored wake omitted a dormant joint member");
        test::compound_compare_state(
            ready_gpu.body_state(ready_g[i]),ready_cpu.body_state(ready_c[i]),
            0.003f,"Resident activity wake motion diverged");
    }
}

void verify_early_pcm_island_pipeline(
    fyzz::compute::Backend backend,const char* sap,
    const char* pcm,const char* dy_shader,
    bool with_sphere=false,bool with_joints=false,
    bool enhanced_determinism=false,bool identity_order=false) {
    using namespace fyzz;
    auto shader=load_native_gpu_dy_shaders(backend,dy_shader);
    native::Scene cpu,gpu;
    auto producer=std::make_unique<
        physx_gpu::SourceScOwnedGpuBroadphaseNative>(
            backend,load_native_gpu_sap_shaders(backend,sap),
            128u,128u,std::nullopt,
            load_native_gpu_pcm_shaders(backend,pcm),std::move(shader));
    auto* device=producer.get();
    gpu.set_gpu_broadphase(std::move(producer));
    gpu.set_gpu_dy_device_admission_enabled(true);
    cpu.set_enhanced_determinism(enhanced_determinism);
    gpu.set_enhanced_determinism(enhanced_determinism);
    // Inert scene actors cannot inflate the numerical graph allocation.
    for(std::uint32_t i=0u;i<140u;++i) {
        const Transform pose{{1000.f+float(i),0.f,0.f},{}};
        cpu.create_body(pose,false);
        gpu.create_body(pose,false);
    }
    std::array<BodyId,2> a{},b{},fixed_cpu{},fixed_gpu{};
    for(std::uint32_t i=0u;i<a.size();++i) {
        const float x=5.f*i;
        fixed_cpu[i]=cpu.add_static_box({0.5f,0.5f,0.5f},{x,0.f,0.f});
        fixed_gpu[i]=gpu.add_static_box({0.5f,0.5f,0.5f},{x,0.f,0.f});
        a[i]=cpu.add_dynamic_box(
            {0.5f,0.5f,0.5f},{x,0.83f,0.f},1.f);
        b[i]=gpu.add_dynamic_box(
            {0.5f,0.5f,0.5f},{x,0.83f,0.f},1.f);
    }
    if(with_joints)
        for(std::size_t i=0u;i<a.size();++i) {
            cpu.create_center_distance_constraint(fixed_cpu[i],a[i],0.83f);
            gpu.create_center_distance_constraint(fixed_gpu[i],b[i],0.83f);
        }
    // A speculative candidate that separates in Gu must not acquire a
    // GPU numerical task or consume a dense solver-row identity.
    const auto add_non_touching=[](native::Scene& scene) {
        const Vec3 center{10.f,1.f,0.f};
        const Vec3 other{11.08f,2.08f,0.f};
        const Quat tilt{0.f,0.f,0.382683432f,0.923879533f};
        const auto moving=scene.add_dynamic_box(
            {0.5f,0.5f,0.5f},center,1.f);
        const auto fixed=scene.add_static_box(
            {0.5f,0.5f,0.5f},other);
        scene.set_pose(fixed,other,tilt);
        RigidBodyDynamics dynamics{};
        dynamics.gravity_enabled=false;
        scene.set_dynamics(moving,dynamics);
    };
    if(!identity_order) {
        add_non_touching(cpu);
        add_non_touching(gpu);
    }
    BodyId host_cpu=0u,host_gpu=0u;
    if(with_sphere) {
        cpu.add_static_sphere(0.5f,{15.f,0.f,0.f});
        gpu.add_static_sphere(0.5f,{15.f,0.f,0.f});
        host_cpu=cpu.add_dynamic_sphere(0.5f,{15.f,0.83f,0.f},1.f);
        host_gpu=gpu.add_dynamic_sphere(0.5f,{15.f,0.83f,0.f},1.f);
    }
    // Static actors separate stable ActorIDs from the dense Dy rows.
    // Only physically touching candidates acquire numerical task ranges.
    for(std::uint32_t frame=0u;frame<3u;++frame) {
        native::GpuPcmFrictionAnchorFixture::set_contact_publication_parallelism(
            gpu,frame!=1u);
        if(frame==1u) {
            Material material{};
            material.static_friction=0.35f;
            material.dynamic_friction=0.2f;
            cpu.set_material(a[0],material);
            gpu.set_material(b[0],material);
            native::GpuPcmFrictionAnchorFixture::release_pcm_point_scratch(gpu);
        }
        cpu.step(1.f/120.f);
        gpu.step(1.f/120.f);
        if(!enhanced_determinism)
            require(native::GpuPcmFrictionAnchorFixture::concurrent_contact_publications(gpu)==
                        (frame==2u?2u:1u),
                "Deferred PCM contact publication lost its independent range dispatch");
        native::GpuPcmFrictionAnchorFixture::verify_pcm_contact_arena(gpu);
        native::GpuPcmFrictionAnchorFixture::
            verify_pcm_candidate_ownership(gpu);
        if(enhanced_determinism)
            require(!native::GpuPcmFrictionAnchorFixture::
                        has_early_device_admission(gpu),
                "Deterministic Sc task grouping submitted redundant GPU admission");
        else
            native::GpuPcmFrictionAnchorFixture::
                verify_pre_witness_device_admission(gpu);
        const auto schedule=device->dy_launch_stats();
        require(schedule.host_contact_source_bytes==
                    native::GpuPcmFrictionAnchorFixture::
                        compact_contact_source_bytes(gpu),
            "Scene uploaded full inline body source records to GPU Dy");
        require(schedule.resident_immovable_contact_bodies>=2u &&
                schedule.inline_contact_body_bytes==0u,
            "GPU PCM contact preparation uploaded repeated static body records");
        native::GpuPcmFrictionAnchorFixture::
            verify_gpu_source_candidate_descriptors(gpu);
        native::GpuPcmFrictionAnchorFixture::
            verify_early_pcm_numerical_materials(gpu);
        const auto responding=with_sphere?3u:2u;
        if(!enhanced_determinism) {
            native::GpuPcmFrictionAnchorFixture::verify_device_publication_sources(
                gpu,schedule.anchor_position_result_bytes,
                schedule.device_body_admission_readback_bytes);
            const auto source_capacity=responding+
                (identity_order?0u:1u);
            require(schedule.device_colored_tasks==source_capacity &&
                    schedule.device_admitted_tasks==responding,
                "Pre-witness Sc tasks were sized from host touch results");
            native::GpuPcmFrictionAnchorFixture::
                verify_pre_witness_pcm_capacity(gpu,
                    4u*(identity_order?2u:3u)+(with_sphere?1u:0u));
            native::GpuPcmFrictionAnchorFixture::
                verify_device_contact_order(gpu,true,false);
        }
        require(gpu.pairs().size()==responding+(identity_order?0u:1u) &&
                gpu.contacts().size()==responding &&
                cpu.contacts().size()==responding &&
                schedule.device_packed_only==(!enhanced_determinism && !with_joints) &&
                schedule.device_island_indirect_dispatches==
                    (!enhanced_determinism && with_joints?1u:0u) &&
                schedule.device_admitted_tasks==
                    (enhanced_determinism?0u:responding) &&
                schedule.device_admitted_descriptors==
                    (enhanced_determinism?0u:
                        responding+(with_joints?2u:0u)) &&
                device->pcm_host_contact_upload_bytes()==0u &&
                device->dy_cpu_gu_geometry_bytes()==0u &&
                (!with_sphere || device->dy_pcm_device_contact_rows()>=3u),
            "Pre-witness mixed PCM topology did not reach production device Dy");
        if(identity_order)
            require(native::GpuPcmFrictionAnchorFixture::
                        has_identity_device_body_order(gpu) &&
                    device->sc_island_remap_dispatch_count()==0u &&
                    !device->sc_island_deferred_body_remap() &&
                    !device->sc_island_deferred_joint_remap(),
                "Identity-ordered source Sc bodies still uploaded and dispatched a remap");
        else if(!enhanced_determinism) {
            require(device->sc_island_remap_dispatch_count()==0u &&
                    !device->sc_island_deferred_joint_remap(),
                "Distance joints requested an unneeded device remap dispatch");
            require(native::GpuPcmFrictionAnchorFixture::
                        has_source_body_order(gpu) &&
                    !device->sc_island_deferred_body_remap(),
                "Device Sc bodies still requested a host solver-row map");
        }
        const auto expected_found=frame==0u?responding:0u;
        require(gpu.found_contacts().size()==expected_found &&
                gpu.lost_contacts().empty() &&
                cpu.found_contacts().size()==gpu.found_contacts().size() &&
                cpu.lost_contacts().size()==gpu.lost_contacts().size(),
            "Deferred Sc PCM witness publication changed contact event lifetime");
        if(with_sphere)
            test::compound_compare_state(
                gpu.body_state(host_gpu),cpu.body_state(host_cpu),0.03f,
                "Pre-witness GPU PCM sphere contact diverged from CPU PGS");
        for(std::size_t i=0u;i<a.size();++i)
            test::compound_compare_state(
                gpu.body_state(b[i]),cpu.body_state(a[i]),0.03f,
                "Early device Sc actor remap changed rigid contact response");
    }
    if(!with_joints) {
        // A retired PCM contact must publish one lost transition after
        // a frame whose source witness join was deferred.
        cpu.set_pose(a[1],{5.f,3.f,0.f},{});
        gpu.set_pose(b[1],{5.f,3.f,0.f},{});
        cpu.step(1.f/120.f);
        gpu.step(1.f/120.f);
        require(gpu.lost_contacts().size()==1u &&
                cpu.lost_contacts().size()==1u &&
                gpu.found_contacts().empty() &&
                cpu.found_contacts().empty() &&
                gpu.contacts().size()==(with_sphere?2u:1u) &&
                cpu.contacts().size()==gpu.contacts().size(),
            "Deferred PCM witness publication retained a lost Sc contact");
        for(std::size_t i=0u;i<a.size();++i)
            test::compound_compare_state(
                gpu.body_state(b[i]),cpu.body_state(a[i]),0.03f,
                "Deferred PCM touch retirement changed rigid body state");
    }
}

// A large set of independent speculative contacts must not be routed
// through CPU numerical descriptor construction merely because the total
// source graph exceeds the connected-island tiling threshold.
void verify_sparse_large_device_response_graph(
    fyzz::compute::Backend backend,const char* sap,
    const char* pcm,const char* dy_shader) {
    using namespace fyzz;
    auto shader=load_native_gpu_dy_shaders(backend,dy_shader);
    native::Scene cpu,gpu;
    auto producer=std::make_unique<
        physx_gpu::SourceScOwnedGpuBroadphaseNative>(
            backend,load_native_gpu_sap_shaders(backend,sap),
            native::gpu_dy_wide_task_threshold+16u,128u,std::nullopt,
            load_native_gpu_pcm_shaders(backend,pcm),std::move(shader));
    auto* device=producer.get();
    gpu.set_gpu_broadphase(std::move(producer));
    gpu.set_gpu_dy_device_admission_enabled(true);
    std::array<BodyId,2> cpu_responders{},gpu_responders{},cpu_supports{},gpu_supports{};
    for(std::uint32_t i=0u;i<2u;++i) {
        const float x=5.f*float(i);
        cpu_supports[i]=cpu.add_static_box({0.5f,0.5f,0.5f},{x,0.f,0.f});
        gpu_supports[i]=gpu.add_static_box({0.5f,0.5f,0.5f},{x,0.f,0.f});
        cpu_responders[i]=cpu.add_dynamic_box(
            {0.5f,0.5f,0.5f},{x,0.83f,0.f},1.f);
        gpu_responders[i]=gpu.add_dynamic_box(
            {0.5f,0.5f,0.5f},{x,0.83f,0.f},1.f);
    }
    constexpr auto inactive=native::gpu_dy_wide_task_threshold+8u;
    const auto add_candidates=[&](native::Scene& scene) {
        std::array<BodyId,inactive> ids{};
        for(std::uint32_t i=0u;i<inactive;++i) {
            const float x=20.f+5.f*float(i);
            const auto moving=scene.add_dynamic_sphere(
                0.5f,{x,1.f,0.f},1.f);
            scene.add_static_sphere(
                0.5f,{x+0.85f,1.85f,0.f});
            RigidBodyDynamics dynamics{};
            dynamics.gravity_enabled=false;
            scene.set_dynamics(moving,dynamics);
            ids[i]=moving;
        }
        return ids;
    };
    const auto cpu_candidates=add_candidates(cpu);
    const auto gpu_candidates=add_candidates(gpu);
    constexpr std::size_t free_count=8u;
    const auto add_free=[](native::Scene& scene) {
        std::array<BodyId,free_count> ids{};
        for(std::size_t i=0u;i<ids.size();++i) {
            ids[i]=scene.add_dynamic_box({0.25f,0.25f,0.25f},
                {5.f*float(i),10.f,0.f},1.f);
        }
        return ids;
    };
    const auto free_cpu=add_free(cpu),free_gpu=add_free(gpu);
    constexpr float dt=1.f/120.f;
    cpu.step(dt);
    gpu.step(dt);
    native::GpuPcmFrictionAnchorFixture::
        verify_device_numerical_response_ownership(gpu);
    const auto schedule=device->dy_launch_stats();
    native::GpuPcmFrictionAnchorFixture::verify_device_publication_sources(
        gpu,schedule.anchor_position_result_bytes,
        schedule.device_body_admission_readback_bytes);
    require(gpu.pairs().size()==inactive+2u &&
            gpu.contacts().size()==2u &&
            cpu.contacts().size()==gpu.contacts().size() &&
            schedule.device_colored_tasks==inactive+2u &&
            schedule.device_admitted_tasks==2u &&
            schedule.device_admitted_descriptors==2u &&
            schedule.pcm_history_rechecks==0u &&
            schedule.device_anchor_publication &&
            schedule.friction_row_map_bytes==0u &&
            schedule.anchor_position_result_bytes!=0u &&
            schedule.omitted_contact_result_bytes>=inactive*4u &&
            schedule.contact_result_download_spans<=6u &&
            schedule.pcm_result_source_visits==2u &&
            schedule.device_manager_seed_bytes==0u &&
            schedule.device_manager_storage_bytes==gpu.pairs().size()*sizeof(native::GpuDyContactManifold) &&
            schedule.device_manager_authored_count==2u &&
            schedule.device_patch_seed_bytes==
                native::GpuPcmFrictionAnchorFixture::packed_contact_prep_count(gpu,true)*
                    sizeof(physx_gpu::SourceDyPcmPatchSeedNative) &&
            schedule.device_patch_storage_bytes==gpu.pairs().size()*sizeof(native::GpuDyContactPatch) &&
            schedule.host_descriptor_inputs==0u &&
            schedule.device_task_readback_bytes==0u &&
            schedule.device_epoch_error_readback_bytes==8u &&
            schedule.device_packed_only &&
            schedule.packed_local_contact_dispatches==1u &&
            schedule.device_island_indirect_dispatches==0u &&
            schedule.device_packed_indirect_dispatches==1u &&
            schedule.compact_color_dispatches==0u &&
            schedule.compact_preparation_dispatches==0u &&
            schedule.independent_dispatches==0u &&
            schedule.compact_integration_dispatches==0u &&
            schedule.omitted_partition_scratch_bytes==0u &&
            schedule.solver_body_numerical_bytes==0u &&
            schedule.world_inertia_numerical_bytes==0u &&
            schedule.device_initialization_dispatches==0u &&
            schedule.wide_tasks==0u &&
            native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(gpu) &&
            device->dy_gpu_integrated_body_count()==inactive+2u+free_count,
        "Large independent PCM graph waited for host numerical admission");
    for(std::size_t i=0u;i<cpu_responders.size();++i)
        test::compound_compare_state(
            gpu.body_state(gpu_responders[i]),
            cpu.body_state(cpu_responders[i]),0.03f,
            "Large sparse device response changed rigid contact dynamics");
    for(std::size_t i=0u;i<cpu_candidates.size();++i)
        test::compound_compare_state(
            gpu.body_state(gpu_candidates[i]),cpu.body_state(cpu_candidates[i]),
            0.003f,"Large sparse candidate changed free-flight motion");
    // Stable non-touching candidates retain their authored numerical records,
    // but the frame coefficients must follow the new timestep.
    cpu.step(dt*0.5f);
    gpu.step(dt*0.5f);
    require(native::GpuPcmFrictionAnchorFixture::reused_contact_preps(gpu,dt*0.5f)>=inactive &&
            device->dy_launch_stats().contact_material_table_reused,
        "Stable sparse PCM sources rebuilt their numerical preparation");
    native::GpuPcmFrictionAnchorFixture::verify_early_pcm_numerical_materials(gpu);
    // Complete PCM membership needs no separate numerical manager map.
    require(device->dy_launch_stats().device_manager_seed_bytes==0u,
        "Complete PCM schedule uploaded redundant manager indices");
    native::GpuPcmFrictionAnchorFixture::verify_pcm_history_source_count(
        gpu,device->dy_launch_stats().device_friction_history_sources);
    bool retained_numerical_records=false;
    bool retained_activity=native::GpuPcmFrictionAnchorFixture::reused_activity(gpu);
    std::size_t retained_integration_records=device->dy_launch_stats().retained_integration_prefix_records;
    bool reused_manager_layout=device->dy_launch_stats().manager_source_visits==0u &&
        device->dy_launch_stats().fused_pcm_source_visits==0u;
    bool retained_complete_schedule=
        native::GpuPcmFrictionAnchorFixture::pcm_route_visits(gpu)==0u;
    std::size_t retained_patch_bytes=device->dy_launch_stats().retained_patch_seed_bytes;
    std::size_t reused_seed_pairs=native::GpuPcmFrictionAnchorFixture::reused_pcm_seed_pairs(gpu);
    std::size_t skipped_preps=native::GpuPcmFrictionAnchorFixture::skipped_pcm_preps(gpu);
    std::size_t persistent_probes=
        native::GpuPcmFrictionAnchorFixture::verify_pcm_recheck_membership(gpu);
    bool retained_island_activity=false;
    for(unsigned frame=0u;frame<2u;++frame) {
        const auto activity=native::GpuPcmFrictionAnchorFixture::island_activity_identity(gpu);
        cpu.step(dt*0.5f);
        gpu.step(dt*0.5f);
        retained_island_activity|=
            activity==native::GpuPcmFrictionAnchorFixture::island_activity_identity(gpu);
        const auto stable=device->dy_launch_stats();
        retained_activity|=native::GpuPcmFrictionAnchorFixture::reused_activity(gpu);
        retained_integration_records=std::max(retained_integration_records,
            stable.retained_integration_prefix_records);
        retained_numerical_records|=stable.retained_contact_prep_bytes==
            gpu.pairs().size()*sizeof(native::GpuDyPackedContactPrep) &&
            stable.retained_contact_material_bytes==stable.contact_material_bytes &&
            stable.contact_material_bytes!=0u;
        native::GpuPcmFrictionAnchorFixture::verify_pcm_history_source_count(
            gpu,stable.device_friction_history_sources);
        reused_manager_layout|=stable.manager_source_visits==0u &&
            stable.fused_pcm_source_visits==0u;
        retained_complete_schedule|=
            native::GpuPcmFrictionAnchorFixture::pcm_route_visits(gpu)==0u;
        require(stable.sc_pcm_capacity &&
                stable.device_manager_seed_bytes==0u &&
                stable.retained_manager_seed_bytes==0u,
            "Complete PCM schedule retained a redundant manager map");
        retained_patch_bytes=std::max(retained_patch_bytes,stable.retained_patch_seed_bytes);
        reused_seed_pairs=std::max(reused_seed_pairs,
            native::GpuPcmFrictionAnchorFixture::reused_pcm_seed_pairs(gpu));
        skipped_preps=std::max(skipped_preps,
            native::GpuPcmFrictionAnchorFixture::skipped_pcm_preps(gpu));
        persistent_probes+=
            native::GpuPcmFrictionAnchorFixture::verify_pcm_recheck_membership(gpu);
        require(stable.retained_patch_seed_bytes<=stable.device_patch_seed_bytes &&
                device->dy_upload_span_count()==1u &&
                stable.mapped_input_bytes+stable.integration_record_upload_bytes+
                    stable.actor_numerical_upload_bytes+stable.contact_prep_upload_bytes+
                    stable.contact_material_upload_bytes+stable.pcm_patch_seed_upload_bytes==
                        device->dy_distance_transfer_bytes().first,
            "Retained PCM manager suffix fragmented numerical transfer accounting");
        native::GpuPcmFrictionAnchorFixture::verify_pcm_contact_arena(gpu);
    }
    require(retained_numerical_records,"Stable PCM graph reuploaded immutable numerical records");
    require(retained_activity,"Stable awake schedule rebuilt Sc actor selection");
    require(retained_island_activity,
        "Stable device motion repeated host island activity or publication preparation");
    require(retained_integration_records>=inactive+free_count,
        "Stable PCM graph revisited unchanged free-flight integration sources");
    require(reused_manager_layout,"Stable PCM graph rebuilt its numerical manager layout");
    require(retained_complete_schedule,"Stable awake PCM graph rescanned its candidate membership");
    require(retained_patch_bytes>=inactive*sizeof(physx_gpu::SourceDyPcmPatchSeedNative),
        "Stable sparse PCM graph reuploaded its unchanged patch suffix");
    require(reused_seed_pairs>=inactive,
        "Stable sparse PCM graph reconstructed history-free seed pairs");
    require(skipped_preps>inactive,
        "Stable PCM graph revisited unchanged touching numerical sources");
    require(persistent_probes!=0u,
        "Stable PCM graph did not exercise device-owned persistent history");
    Material changed{};
    changed.restitution=0.5f;
    cpu.set_material(cpu_candidates[0],changed);
    gpu.set_material(gpu_candidates[0],changed);
    cpu.set_velocity(free_cpu[0],{1.f,0.f,0.f});
    gpu.set_velocity(free_gpu[0],{1.f,0.f,0.f});
    require(native::GpuPcmFrictionAnchorFixture::invalidated_contact_materials(gpu)==1u,
        "Authored material edit invalidated unrelated PCM sources");
    cpu.step(dt);
    gpu.step(dt);
    require(native::GpuPcmFrictionAnchorFixture::reused_contact_preps(gpu,dt)>=inactive-1u &&
            native::GpuPcmFrictionAnchorFixture::reused_pcm_seed_pairs(gpu)>=inactive-1u &&
            native::GpuPcmFrictionAnchorFixture::skipped_pcm_preps(gpu)>=inactive-1u &&
            !device->dy_launch_stats().contact_material_table_reused &&
            device->dy_launch_stats().contact_prep_upload_bytes==sizeof(native::GpuDyPackedContactPrep) &&
            device->dy_launch_stats().contact_material_upload_bytes==sizeof(native::GpuDyNumericalMaterial) &&
            device->dy_launch_stats().contact_source_upload_spans==2u &&
            device->dy_launch_stats().manager_source_visits==0u &&
            device->dy_launch_stats().sc_pcm_capacity &&
            device->dy_launch_stats().sc_pcm_preps &&
            device->dy_launch_stats().fused_pcm_source_visits==0u &&
            native::GpuPcmFrictionAnchorFixture::pcm_route_visits(gpu)==0u &&
            device->dy_launch_stats().retained_manager_seed_bytes==0u,
        "Authored material edit rebuilt unrelated numerical records");
    native::GpuPcmFrictionAnchorFixture::verify_early_pcm_numerical_materials(gpu);
    for(std::size_t i=0u;i<cpu_responders.size();++i)
        test::compound_compare_state(
            gpu.body_state(gpu_responders[i]),
            cpu.body_state(cpu_responders[i]),0.03f,
            "Reused numerical preparation changed contact dynamics");
    for(std::size_t i=0u;i<cpu_candidates.size();++i)
        test::compound_compare_state(
            gpu.body_state(gpu_candidates[i]),cpu.body_state(cpu_candidates[i]),
            0.003f,"Reused numerical preparation changed free-flight motion");
    native::GpuPcmFrictionAnchorFixture::verify_compact_body_results(
        gpu,device->dy_launch_stats());
    for(std::size_t i=0u;i<free_gpu.size();++i)
        test::compound_compare_state(
            gpu.body_state(free_gpu[i]),cpu.body_state(free_cpu[i]),0.003f,
            "Retained free-flight source lost authored or integrated motion");
    require(native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(gpu) &&
            native::GpuPcmFrictionAnchorFixture::reused_activity(gpu) &&
            native::GpuPcmFrictionAnchorFixture::only_actor_edits(gpu,{free_gpu[0]}),
        "Sparse free-flight mutation rebuilt or bypassed Sc activity");
    auto edited_dynamics=RigidBodyDynamics{};
    edited_dynamics.linear_damping=0.25f;
    cpu.set_dynamics(free_cpu[2],edited_dynamics);
    gpu.set_dynamics(free_gpu[2],edited_dynamics);
    const auto pose=cpu.body_state(free_cpu[2]);
    const Vec3 position{pose.position.x,pose.position.y+0.125f,pose.position.z};
    cpu.set_pose(free_cpu[2],position,pose.orientation);
    gpu.set_pose(free_gpu[2],position,pose.orientation);
    // Change one contact's friction history in the same authored epoch.
    const native::Pair edited_pair{gpu_supports[0],gpu_responders[0]};
    const auto move_contact=[](native::Scene& scene,BodyId body) {
        auto position=scene.body_state(body).position;
        position.x+=0.01f;
        scene.set_position(body,position);
    };
    move_contact(cpu,cpu_responders[0]);
    move_contact(gpu,gpu_responders[0]);
    cpu.step(dt);
    gpu.step(dt);
    require(native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(gpu) &&
            native::GpuPcmFrictionAnchorFixture::reused_activity(gpu) &&
            native::GpuPcmFrictionAnchorFixture::only_actor_edits(
                gpu,{free_gpu[2],gpu_responders[0]}),
        "Pose and dynamics edits did not share sparse actor ownership");
    test::compound_compare_state(gpu.body_state(free_gpu[2]),
        cpu.body_state(free_cpu[2]),0.003f,"Sparse authored actor metadata changed motion");
    const auto edited_seed=native::GpuPcmFrictionAnchorFixture::retained_patch_seed(
        gpu,edited_pair);
    require(gpu.pairs().size()==inactive+2u && gpu.contacts().size()==2u &&
            native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(gpu) &&
            native::GpuPcmFrictionAnchorFixture::skipped_pcm_preps(gpu)>=inactive &&
            native::GpuPcmFrictionAnchorFixture::pcm_route_visits(gpu)==0u &&
            (edited_seed[1]&(native::gpu_dy_pcm_resident_history|
                             native::gpu_dy_pcm_probe_history))==0u &&
            device->dy_launch_stats().contact_prep_upload_bytes==0u,
        "Authored friction reset rebuilt unchanged numerical reservations or reused revoked history");
    native::GpuPcmFrictionAnchorFixture::verify_pcm_history_source_count(
        gpu,device->dy_launch_stats().device_friction_history_sources);
    for(std::size_t i=0u;i<gpu_responders.size();++i)
        test::compound_compare_state(gpu.body_state(gpu_responders[i]),
            cpu.body_state(cpu_responders[i]),0.03f,
            "Local friction reset changed independent contact response");
    // Retiring a middle source changes the dense suffix order.
    cpu.remove(free_cpu[1]);
    gpu.remove(free_gpu[1]);
    for(unsigned frame=0u;frame<2u;++frame) {
        cpu.step(dt);
        gpu.step(dt);
        require(native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(gpu),
            "Free-flight retirement lost pre-witness numerical ownership");
        for(std::size_t i=0u;i<free_gpu.size();++i) {
            if(i==1u)continue;
            test::compound_compare_state(
                gpu.body_state(free_gpu[i]),cpu.body_state(free_cpu[i]),0.003f,
                "Free-flight retirement changed surviving actor motion");
        }
    }
    // Retire a middle non-touching manager without contracting EdgeIndex
    // storage. The remaining witnesses must still bound numerical DMA.
    struct RetainedPrep {
        native::Pair pair;
        native::GpuDyPackedContactPrep prep;
        std::uint32_t edge;
    };
    std::vector<RetainedPrep> retained_preps;
    retained_preps.reserve(gpu.pairs().size());
    for(const auto pair:gpu.pairs())
        retained_preps.push_back({pair,
            native::GpuPcmFrictionAnchorFixture::verify_retained_numerical_material(gpu,pair),
            native::GpuPcmFrictionAnchorFixture::pcm_numerical_edge(gpu,pair)});
    cpu.set_shape_simulation_enabled(cpu_candidates[inactive/2u],false);
    gpu.set_shape_simulation_enabled(gpu_candidates[inactive/2u],false);
    cpu.step(dt);
    gpu.step(dt);
    const auto sparse=device->dy_launch_stats();
    require(physx_gpu::SourceScDeviceIslandFixture::contact_order_upload_bytes(*device)==0u &&
            physx_gpu::SourceScDeviceIslandFixture::contact_topology_upload_bytes(*device)==0u,
            "Middle candidate retirement retransferred surviving topology records");
    if(!(gpu.pairs().size()==inactive+1u &&
         gpu.found_pairs().empty() && gpu.lost_pairs().size()==1u &&
         gpu.contacts().size()==2u &&
         cpu.contacts().size()==gpu.contacts().size() &&
         native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(gpu) &&
         sparse.device_patch_seed_bytes>
             gpu.pairs().size()*sizeof(native::GpuDyPcmPatchSeed) &&
         sparse.omitted_contact_result_bytes>=(inactive-1u)*4u &&
         sparse.contact_result_download_spans<=6u &&
         sparse.pcm_result_source_visits==2u &&
         native::GpuPcmFrictionAnchorFixture::reused_contact_preps(gpu,dt)==inactive+1u &&
         native::GpuPcmFrictionAnchorFixture::skipped_pcm_preps(gpu)>=inactive-1u))
        throw std::runtime_error(
            "Sparse EdgeIndex patch storage disabled compact numerical DMA: pairs="+
            std::to_string(gpu.pairs().size())+
            " cpu_contacts="+std::to_string(cpu.contacts().size())+
            " gpu_contacts="+std::to_string(gpu.contacts().size())+
            " prewitness="+std::to_string(
                native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(gpu))+
            " patch_seed_bytes="+std::to_string(sparse.device_patch_seed_bytes)+
            " omitted_result_bytes="+std::to_string(sparse.omitted_contact_result_bytes)+
            " download_spans="+std::to_string(sparse.contact_result_download_spans)+
            " pcm_result_visits="+std::to_string(sparse.pcm_result_source_visits)+
            " reused_preps="+std::to_string(
                native::GpuPcmFrictionAnchorFixture::reused_contact_preps(gpu,dt))+
            " skipped_preps="+std::to_string(
                native::GpuPcmFrictionAnchorFixture::skipped_pcm_preps(gpu)));
    for(std::size_t i=0u;i<cpu_responders.size();++i)
        test::compound_compare_state(gpu.body_state(gpu_responders[i]),
            cpu.body_state(cpu_responders[i]),0.03f,
            "Sparse EdgeIndex numerical publication changed contact response");
    const auto removed=std::find_if(retained_preps.begin(),retained_preps.end(),
        [&](const auto& source) {return source.pair==gpu.lost_pairs().front();});
    require(removed!=retained_preps.end(),"Retired PCM manager has no prior reservation");
    for(const auto& [pair,prep,edge]:retained_preps) {
        if(pair==removed->pair)continue;
        require(native::GpuPcmFrictionAnchorFixture::pcm_numerical_edge(gpu,pair)==edge &&
                native::GpuPcmFrictionAnchorFixture::verify_retained_numerical_material(
                    gpu,pair)==prep,
            "Middle candidate retirement displaced a surviving PCM edge record");
    }
    native::GpuPcmFrictionAnchorFixture::verify_pcm_reservation_aggregates(gpu);
    // The static endpoint also owns speculative adjacency. Offset edits
    // must invalidate this manager without invalidating independent materials.
    cpu.set_shape_offsets(cpu_supports[0],0.03f,0.005f);
    gpu.set_shape_offsets(gpu_supports[0],0.03f,0.005f);
    require(native::GpuPcmFrictionAnchorFixture::invalidated_contact_materials(gpu)==1u,
        "Static shape offsets invalidated unrelated numerical materials");
    const auto report_membership=[](const native::Scene& scene,
                                   const std::array<BodyId,2>& responders) {
        std::string result=" pairs="+std::to_string(scene.pairs().size())+
            " contacts="+std::to_string(scene.contacts().size());
        for(const auto& contact:scene.contacts())
            result+=" ["+std::to_string(contact.pair.a)+","+
                std::to_string(contact.pair.b)+"]";
        for(const auto body:responders) {
            const auto state=scene.body_state(body);
            result+=" body="+std::to_string(body)+
                " y="+std::to_string(state.position.y)+
                " vy="+std::to_string(state.velocity.y);
        }
        return result;
    };
    cpu.step(dt);
    gpu.step(dt);
    // The unedited responder can separate during this frame. Compare
    // actual contact identities rather than require both touches to persist.
    if(!std::equal(cpu.pairs().begin(),cpu.pairs().end(),
                   gpu.pairs().begin(),gpu.pairs().end()) ||
       !std::equal(cpu.contacts().begin(),cpu.contacts().end(),
                   gpu.contacts().begin(),gpu.contacts().end(),
                   [](const auto& a,const auto& b) {return a.pair==b.pair;}) ||
       std::none_of(gpu.contacts().begin(),gpu.contacts().end(),
                   [&](const auto& contact) {return contact.pair==edited_pair;}))
        throw std::runtime_error(
            "Static shape offset edit changed unrelated contact membership: CPU"+
            report_membership(cpu,cpu_responders)+" GPU"+
            report_membership(gpu,gpu_responders));
    for(std::size_t i=0u;i<cpu_responders.size();++i)
        test::compound_compare_state(gpu.body_state(gpu_responders[i]),
            cpu.body_state(cpu_responders[i]),0.03f,
            "Local static shape offsets changed contact response");
    // Reestablish the supported contacts after the geometry and retirement
    // checks. Response-only edits require a committed, reusable schedule.
    for(std::size_t i=0u;i<gpu_responders.size();++i) {
        const Vec3 position{5.f*float(i),0.83f,0.f};
        cpu.set_position(cpu_responders[i],position);
        gpu.set_position(gpu_responders[i],position);
        cpu.set_velocity(cpu_responders[i],{});
        gpu.set_velocity(gpu_responders[i],{});
    }
    for(unsigned frame=0u;frame<2u;++frame) {
        cpu.step(dt*0.5f);
        gpu.step(dt*0.5f);
    }
    require(gpu.pairs().size()==inactive+1u && gpu.contacts().size()==2u &&
            native::GpuPcmFrictionAnchorFixture::pcm_schedule_reusable(gpu),
        "Response edit fixture lacks a reusable PCM schedule");
    // Change the terminal immovable reservation without changing geometry.
    for(const bool responding:{false,true}) {
        RigidBodyDynamics dynamics{};
        dynamics.gravity_enabled=false;
        if(!responding)dynamics.max_contact_impulse=0.f;
        cpu.set_dynamics(cpu_candidates.back(),dynamics);
        gpu.set_dynamics(gpu_candidates.back(),dynamics);
        require(native::GpuPcmFrictionAnchorFixture::pcm_schedule_reusable(gpu),
            "Response edit invalidated the PCM refresh schedule");
        cpu.step(dt*0.5f);
        gpu.step(dt*0.5f);
        native::GpuPcmFrictionAnchorFixture::verify_pcm_reservation_aggregates(gpu,1u);
        require(gpu.found_pairs().empty() && gpu.lost_pairs().empty() &&
                native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(gpu),
            "Response edit fixture changed candidate membership or admission");
        require(native::GpuPcmFrictionAnchorFixture::pcm_route_visits(gpu)==0u,
            "Response edit repeated PCM routing");
        require(native::GpuPcmFrictionAnchorFixture::skipped_pcm_preps(gpu)>=inactive-2u,
            "Response edit revisited unrelated PCM reservations");
        require(physx_gpu::SourceScDeviceIslandFixture::contact_topology_upload_bytes(*device)==0u &&
                physx_gpu::SourceScDeviceIslandFixture::contact_order_upload_bytes(*device)==0u,
            "Response edit retransferred unchanged candidate topology");
        test::compound_compare_state(gpu.body_state(gpu_candidates.back()),
            cpu.body_state(cpu_candidates.back()),0.003f,
            "Response edit changed separated candidate motion");
    }
    std::cout<<"FYZZXYZZY_METRIC sparse_device_response candidates="
             <<gpu.pairs().size()
             <<" admitted_tasks="<<schedule.device_admitted_tasks
             <<" task_capacity="<<schedule.device_colored_tasks
             <<" host_descriptors="<<schedule.host_descriptor_inputs<<'\n';
}

void verify_low_degree_resident_schedule(
    fyzz::compute::Backend backend,const char* sap,
    const char* pcm,const char* dy_shader) {
    using namespace fyzz;
    constexpr auto count=native::gpu_dy_wide_task_threshold;
    native::Scene cpu,gpu;
    cpu.set_enhanced_determinism(true);
    auto owner=std::make_unique<physx_gpu::SourceScOwnedGpuBroadphaseNative>(
        backend,load_native_gpu_sap_shaders(backend,sap),
        2048u,128u,std::nullopt,load_native_gpu_pcm_shaders(backend,pcm),
        load_native_gpu_dy_shaders(backend,dy_shader));
    auto* producer=owner.get();
    gpu.set_gpu_broadphase(std::move(owner));
    gpu.set_gpu_dy_device_admission_enabled(true);
    const auto assemble=[](native::Scene& scene) {
        std::array<BodyId,count> ids{};
        RigidBodyDynamics dynamics{};
        dynamics.position_iterations=2u;
        dynamics.velocity_iterations=1u;
        for(std::uint32_t i=0u;i<count;++i) {
            const float x=1.25f*float(i);
            scene.add_static_box({0.5f,0.5f,0.5f},{x,0.f,0.f});
            ids[i]=scene.add_dynamic_box({0.5f,0.5f,0.5f},{x,0.83f,0.f},1.f);
            if(i)scene.create_center_distance_constraint(ids[i-1u],ids[i],1.25f);
            scene.set_dynamics(ids[i],dynamics);
            if(i%2u) {
                Material material{};
                material.restitution=0.3f;
                scene.set_material(ids[i],material);
            }
            scene.set_velocity(ids[i],{i%2u?0.02f:-0.02f,0.f,0.01f});
        }
        return ids;
    };
    const auto a=assemble(cpu),b=assemble(gpu);
    cpu.step(1.f/120.f);
    gpu.step(1.f/120.f);
    const auto schedule=producer->dy_launch_stats();
    require(schedule.resident_wide_schedule && schedule.wide_tasks==1u &&
            schedule.device_admitted_descriptors==2u*count-1u &&
            schedule.wide_initial_dispatches>0u &&
            schedule.wide_initial_dispatches<=5u &&
            schedule.device_partition_indirect_dispatches<=15u &&
            schedule.host_descriptor_inputs==0u &&
            schedule.device_task_readback_bytes==0u,
        "Low-degree resident island reserved excess partition launches");
    require(schedule.device_manager_seed_bytes==0u &&
            schedule.device_manager_storage_bytes==gpu.pairs().size()*sizeof(native::GpuDyContactManifold) &&
            schedule.device_manager_authored_count==count &&
            schedule.device_patch_seed_bytes==
                native::GpuPcmFrictionAnchorFixture::packed_contact_prep_count(gpu,true)*
                    sizeof(physx_gpu::SourceDyPcmPatchSeedNative) &&
            schedule.device_patch_storage_bytes==gpu.pairs().size()*sizeof(native::GpuDyContactPatch),
        "Resident PCM numerical managers retained full host upload");
    require(schedule.omitted_pcm_anchor_reservation_bytes>0u &&
            schedule.sc_pcm_capacity && schedule.sc_pcm_preps &&
            schedule.fused_pcm_source_visits==0u && schedule.manager_source_visits==0u &&
            schedule.local_friction_source_visits==0u &&
            schedule.host_anchor_input_patches==0u &&
            schedule.cpu_gu_manager_fixups==0u,
        "Connected PCM island retained irrelevant host numerical fixups");
    require(schedule.contact_material_bytes==2u*sizeof(physx_gpu::SourceDyContactMaterialNative),
        "Resident contact managers did not share exact numerical materials");
    require(schedule.shared_friction_basis_bytes==count*24u &&
            schedule.friction_numerical_bytes==count*184u &&
            schedule.device_anchor_publication &&
            schedule.friction_row_map_bytes==0u,
        "Connected PCM patches retained host friction addressing");
    require(gpu.contacts().size()==count && cpu.contacts().size()==count,
        "Low-degree resident island changed contact membership");
    for(std::uint32_t i=0u;i<count;++i)
        test::compound_compare_state(gpu.body_state(b[i]),cpu.body_state(a[i]),
            0.03f,"Low-degree resident schedule changed body motion");
}

void verify_resident_wide_device_response(
    fyzz::compute::Backend backend,const char* sap,
    const char* pcm,const char* dy_shader) {
    using namespace fyzz;
    auto shader=load_native_gpu_dy_shaders(backend,dy_shader);
    native::Scene cpu,gpu;
    // Compare component-local iteration budgets rather than CPU batch maxima.
    cpu.set_enhanced_determinism(true);
    auto owner=std::make_unique<
        physx_gpu::SourceScOwnedGpuBroadphaseNative>(
            backend,load_native_gpu_sap_shaders(backend,sap),
            2048u,128u,std::nullopt,
            load_native_gpu_pcm_shaders(backend,pcm),std::move(shader));
    auto* producer=owner.get();
    gpu.set_gpu_broadphase(std::move(owner));
    gpu.set_gpu_dy_device_admission_enabled(true);
    constexpr auto count=native::gpu_dy_wide_task_threshold;
    constexpr std::uint32_t spokes=192u;
    constexpr std::uint32_t extra_singletons=128u;
    constexpr auto cross_group=native::gpu_dy_cross_group_color_min;
    RigidBodyDynamics dynamics{};
    dynamics.position_iterations=1u;
    dynamics.velocity_iterations=0u;
    const auto assemble=[&](native::Scene& scene,BodyId& isolated_support) {
        std::array<BodyId,2u*count+1u+extra_singletons> ids{};
        for(std::uint32_t i=0u;i<=count;++i) {
            const float x=i==count?-8.f:1.25f*float(i);
            const auto support=scene.add_static_box({0.5f,0.5f,0.5f},{x,0.f,0.f});
            if(i==count)isolated_support=support;
            ids[i]=scene.add_dynamic_box(
                {0.5f,0.5f,0.5f},{x,0.83f,0.f},1.f);
            if(i && i<count)
                scene.create_center_distance_constraint(ids[i-1u],ids[i],1.25f);
            scene.set_dynamics(ids[i],dynamics);
            scene.set_velocity(ids[i],{i%2u?0.02f:-0.02f,0.f,0.01f});
        }
        for(std::uint32_t i=2u;i<2u+spokes;++i)
            scene.create_center_distance_constraint(ids[0],ids[i],1.25f*i);
        // A hub with a static contact and hundreds of spokes has
        // only one useful lane per color, regardless of its degree.
        scene.add_static_box({0.5f,0.5f,0.5f},{0.f,0.f,8.f});
        const auto hub=scene.add_dynamic_box(
            {0.5f,0.5f,0.5f},{0.f,0.83f,8.f},1.f);
        ids[count+1u]=hub;
        auto hub_dynamics=dynamics;
        hub_dynamics.position_iterations=3u;
        hub_dynamics.velocity_iterations=2u;
        scene.set_dynamics(hub,hub_dynamics);
        for(std::uint32_t i=1u;i<count;++i) {
            const float x=1.5f*float(i);
            const auto leaf=scene.add_dynamic_box(
                {0.3f,0.3f,0.3f},{x,0.83f,8.f},1.f);
            ids[count+1u+i]=leaf;
            scene.create_center_distance_constraint(hub,leaf,x);
            scene.set_dynamics(leaf,hub_dynamics);
            scene.set_velocity(leaf,{0.f,0.f,0.01f});
        }
        for(std::uint32_t i=0u;i<extra_singletons;++i) {
            const float x=-10.f-2.f*float(i);
            scene.add_static_box({0.5f,0.5f,0.5f},{x,0.f,0.f});
            const auto body=scene.add_dynamic_box(
                {0.5f,0.5f,0.5f},{x,0.83f,0.f},1.f);
            ids[2u*count+1u+i]=body;
            auto compact_dynamics=dynamics;
            compact_dynamics.position_iterations=8u;
            compact_dynamics.velocity_iterations=4u;
            scene.set_dynamics(body,compact_dynamics);
            scene.set_velocity(body,{i%2u?0.02f:-0.02f,0.f,0.01f});
        }
        return ids;
    };
    BodyId support_cpu{},support_gpu{};
    const auto a=assemble(cpu,support_cpu),b=assemble(gpu,support_gpu);
    constexpr float dt=1.f/120.f;
    cpu.step(dt);
    gpu.step(dt);
    const auto schedule=producer->dy_launch_stats();
    const auto [uploaded,downloaded]=producer->dy_distance_transfer_bytes();
    require(!native::GpuPcmFrictionAnchorFixture::has_host_schedule(gpu),
        "Resident Dy allocated host task or ordinal records");
    require(schedule.mapped_input_bytes+schedule.integration_record_upload_bytes+
                schedule.actor_numerical_upload_bytes+schedule.contact_prep_upload_bytes+
                schedule.contact_material_upload_bytes+schedule.pcm_patch_seed_upload_bytes==uploaded &&
            schedule.mapped_result_bytes!=0u &&
            schedule.mapped_result_bytes+
                schedule.device_contact_admission_readback_bytes+
                schedule.device_body_admission_readback_bytes==downloaded &&
            schedule.numerical_arena_bytes<=schedule.numerical_arena_capacity &&
            schedule.numerical_arena_padding_bytes<=18u*16u &&
            schedule.aliased_partition_scratch_bytes==
                schedule.device_initialized_bodies*12u &&
            schedule.omitted_partition_scratch_bytes==
                schedule.device_source_descriptors*20u+
                3u*(schedule.device_source_descriptors/cross_group)*4u+
                schedule.device_initialized_bodies*12u,
        "Resident Dy input or result staging includes redundant host storage");
    require(native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(gpu) &&
            !native::GpuPcmFrictionAnchorFixture::has_early_speculative_publication(gpu) &&
            producer->gpu_dy_candidate_wide_bounds().stages!=0u &&
            schedule.resident_wide_schedule &&
            schedule.wide_tasks==1u &&
            schedule.resident_wide_task_list_bytes>=sizeof(std::uint32_t) &&
            schedule.resident_wide_task_list_bytes<=
                (schedule.device_initialized_bodies/native::gpu_dy_wide_task_threshold)*
                    sizeof(std::uint32_t) &&
            schedule.device_admitted_tasks==3u+extra_singletons &&
            schedule.resident_fused_workgroups==3u &&
            schedule.compact_integration_dispatches==1u &&
            schedule.compact_preparation_dispatches==1u &&
            schedule.independent_dispatches==2u &&
            schedule.wide_initial_dispatches>0u &&
            schedule.device_packed_indirect_dispatches==2u &&
            schedule.packed_contact_dispatches==1u &&
            schedule.packed_joint_dispatches==1u &&
            schedule.motion_capture_dispatches==0u &&
            schedule.device_admitted_bodies==b.size() &&
            schedule.device_admitted_descriptors==3u*count+spokes+extra_singletons &&
            schedule.max_partition_groups==(count+127u)/128u+1u &&
            schedule.device_partition_tile_bytes>0u &&
            schedule.device_partition_tile_bytes<=
                4u*(schedule.device_source_descriptors/128u)*16u &&
            (2u*(spokes+2u)-1u)*schedule.max_partition_groups>
                schedule.device_admitted_descriptors &&
            schedule.host_descriptor_inputs==0u &&
            schedule.host_degree_scanned_descriptors==0u &&
            schedule.device_task_readback_bytes==0u &&
            schedule.constraint_preparation_dispatches==0u &&
            schedule.device_partition_indirect_dispatches>0u &&
            schedule.device_partition_indirect_dispatches<=
                2u*(2u*((2u*count-1u+spokes)/cross_group)+1u) &&
            producer->dy_gpu_integrated_body_count()==b.size(),
        "Resident wide component lost bounded device-authored scheduling");
    require(cpu.contacts().size()==count+2u+extra_singletons &&
            gpu.contacts().size()==cpu.contacts().size(),
        "Resident wide execution changed contact publication");
    const auto check_impulses=[&] {
        const auto reference=cpu.solved_normal_impulses();
        const auto actual=gpu.solved_normal_impulses();
        require(reference.size()==actual.size() &&
                cpu.contacts().size()==gpu.contacts().size(),
            "Resident wide numerical owners lost normal impulse output");
        for(std::size_t i=0u;i<cpu.contacts().size();++i) {
            const auto& c=cpu.contacts()[i];
            const auto& g=gpu.contacts()[i];
            require(c.pair==g.pair && c.count==g.count &&
                    std::size_t(c.contact_offset)+c.count<=reference.size() &&
                    std::size_t(g.contact_offset)+g.count<=actual.size(),
                "Resident wide normal impulses lost manager identity");
            double expected_sum=0.0,actual_sum=0.0;
            for(std::size_t j=0u;j<c.count;++j) {
                expected_sum+=reference[c.contact_offset+j];
                const auto impulse=actual[g.contact_offset+j];
                require(std::isfinite(impulse) && impulse>=0.0,
                    "Resident wide numerical owner published an invalid impulse");
                actual_sum+=impulse;
            }
            require(std::abs(expected_sum-actual_sum)<0.06*c.count+1.e-6,
                "Resident wide numerical owner changed manifold normal impulse");
        }
    };
    check_impulses();
    for(std::size_t i=0u;i<b.size();++i)
        test::compound_compare_state(gpu.body_state(b[i]),cpu.body_state(a[i]),
            0.03f,"Resident wide device schedule changed body motion");
    const auto reset=[&](native::Scene& scene,const auto& ids) {
        for(std::uint32_t i=0u;i<=count;++i) {
            const float x=i==count?-8.f:1.25f*float(i);
            scene.set_pose(ids[i],{x,0.83f,0.f},{});
            scene.set_velocity(ids[i],{i%2u?0.02f:-0.02f,0.f,0.01f});
            scene.set_angular_velocity(ids[i],{});
        }
        scene.set_pose(ids[count+1u],{0.f,0.83f,8.f},{});
        scene.set_velocity(ids[count+1u],{});
        scene.set_angular_velocity(ids[count+1u],{});
        for(std::uint32_t i=1u;i<count;++i) {
            scene.set_pose(ids[count+1u+i],{1.5f*float(i),0.83f,8.f},{});
            scene.set_velocity(ids[count+1u+i],{0.f,0.f,0.01f});
            scene.set_angular_velocity(ids[count+1u+i],{});
        }
        for(std::uint32_t i=0u;i<extra_singletons;++i) {
            const auto body=ids[2u*count+1u+i];
            scene.set_pose(body,{-10.f-2.f*float(i),0.83f,0.f},{});
            scene.set_velocity(body,{i%2u?0.02f:-0.02f,0.f,0.01f});
            scene.set_angular_velocity(body,{});
        }
    };
    bool reused=false;
    std::size_t partition_dispatches=0u;
    auto edited=dynamics;
    edited.position_iterations=2u;
    for(std::size_t frame=0u;frame<2u;++frame) {
        reset(cpu,a);
        reset(gpu,b);
        if(frame==1u) {
            require(native::GpuPcmFrictionAnchorFixture::has_retained_wide_topology(gpu),
                "Wide candidate topology was not retained");
            cpu.set_dynamics(a[0],edited);
            gpu.set_dynamics(b[0],edited);
            require(native::GpuPcmFrictionAnchorFixture::has_retained_wide_topology(gpu),
                "Iteration edit invalidated wide candidate topology");
        }
        cpu.step(dt);
        gpu.step(dt);
        const auto next=producer->dy_launch_stats();
        require(next.resident_wide_schedule &&
                next.device_admitted_tasks==schedule.device_admitted_tasks &&
                next.resident_fused_workgroups==schedule.resident_fused_workgroups &&
                next.compact_integration_dispatches==schedule.compact_integration_dispatches &&
                next.compact_preparation_dispatches==schedule.compact_preparation_dispatches &&
                next.independent_dispatches==schedule.independent_dispatches &&
                next.wide_initial_dispatches==schedule.wide_initial_dispatches &&
                next.device_packed_indirect_dispatches==
                    schedule.device_packed_indirect_dispatches &&
                next.motion_capture_dispatches==0u &&
                next.constraint_preparation_dispatches==0u &&
                next.device_admitted_descriptors==schedule.device_admitted_descriptors,
                "Repeated resident frame changed numerical membership");
        if(next.resident_schedule_reuse_candidate)
            require(next.resident_schedule_reused,
                    "Stable resident endpoints rebuilt their retained schedule");
        reused|=next.resident_schedule_reused;
        if(frame==1u)
            require(next.device_partition_indirect_dispatches*2u==partition_dispatches*3u &&
                    !native::GpuPcmFrictionAnchorFixture::has_early_speculative_publication(gpu),
                "Retained topology did not use the edited iteration budget");
        partition_dispatches=next.device_partition_indirect_dispatches;
        check_impulses();
        for(std::size_t i=0u;i<b.size();++i)
            test::compound_compare_state(gpu.body_state(b[i]),cpu.body_state(a[i]),
                0.03f,"Retained wide schedule changed body motion");
    }
    require(reused,"Repeated resident frames did not retain coloring and tiles");
    reset(cpu,a);
    reset(gpu,b);
    cpu.set_dynamics(a[0],dynamics);
    gpu.set_dynamics(b[0],dynamics);
    cpu.set_position(support_cpu,{-8.f,-8.f,0.f});
    gpu.set_position(support_gpu,{-8.f,-8.f,0.f});
    cpu.step(dt);
    gpu.step(dt);
    const auto changed=producer->dy_launch_stats();
    require(changed.resident_wide_schedule &&
            native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(gpu) &&
            !native::GpuPcmFrictionAnchorFixture::has_early_speculative_publication(gpu) &&
            changed.device_admitted_descriptors+1u==schedule.device_admitted_descriptors &&
            changed.wide_tasks==schedule.wide_tasks &&
            changed.max_partition_groups==schedule.max_partition_groups &&
            changed.device_partition_indirect_dispatches*3u==partition_dispatches*2u &&
            gpu.lost_contacts().size()==1u &&
            producer->dy_gpu_integrated_body_count()==b.size(),
        "Independent contact retirement or iteration edit changed wide scheduling ownership");
    check_impulses();
    for(std::size_t i=0u;i<b.size();++i)
        test::compound_compare_state(gpu.body_state(b[i]),cpu.body_state(a[i]),
            0.03f,"Edited resident wide iteration budget changed body motion");
    // A far plane changes only candidate membership. The actual star
    // remains narrow, but a possible plane response at every leaf
    // requires the producer to include that component in its envelope.
    const auto plane_cpu=cpu.add_static_floor(-100.f);
    const auto plane_gpu=gpu.add_static_floor(-100.f);
    reset(cpu,a);
    reset(gpu,b);
    cpu.step(dt);
    gpu.step(dt);
    const auto plane_bounds=producer->gpu_dy_candidate_wide_bounds();
    require(plane_bounds.nodes==2u*count && plane_bounds.iterations==5u &&
            producer->dy_launch_stats().wide_tasks==1u &&
            !native::GpuPcmFrictionAnchorFixture::has_early_speculative_publication(gpu),
        "Implicit plane candidates did not expand the device command envelope");
    check_impulses();
    cpu.remove(plane_cpu);
    gpu.remove(plane_gpu);
    reset(cpu,a);
    reset(gpu,b);
    cpu.step(dt);
    gpu.step(dt);
    const auto retired_bounds=producer->gpu_dy_candidate_wide_bounds();
    require(retired_bounds.nodes==count && retired_bounds.iterations==2u &&
            !native::GpuPcmFrictionAnchorFixture::has_early_speculative_publication(gpu),
        "Plane retirement retained an obsolete device command envelope");
    check_impulses();
    std::cout<<"FYZZXYZZY_METRIC resident_wide tasks="
             <<schedule.device_admitted_tasks
             <<" tiled="<<schedule.wide_tasks
             <<" fused_workgroups="<<schedule.resident_fused_workgroups
             <<" preparation_dispatches="<<schedule.constraint_preparation_dispatches
             <<" motion_dispatches="<<schedule.motion_capture_dispatches
             <<" host_descriptors="<<schedule.host_descriptor_inputs
             <<" indirect_partitions="<<schedule.device_partition_indirect_dispatches
             <<'\n';
}

// Source Gu PCM rows, friction patches, and 1D joints share the same
// production Dy task partitions and device execution on both backends.
void verify_gpu_coupled_solver(
    fyzz::compute::Backend backend,const char* sap,
    const char* pcm,const char* dy_shader,
    std::uint32_t spring_mode) {
    using namespace fyzz;
    auto shader=load_native_gpu_dy_shaders(backend,dy_shader);
    native::Scene cpu,gpu;
    cpu.set_enhanced_determinism(true);
    gpu.set_enhanced_determinism(true);
    auto owner=std::make_unique<
        physx_gpu::SourceScOwnedGpuBroadphaseNative>(
            backend,load_native_gpu_sap_shaders(backend,sap),
            128u,128u,std::nullopt,
            load_native_gpu_pcm_shaders(backend,pcm),std::move(shader));
    auto* producer=owner.get();
    require(producer->has_gpu_pcm_box() && producer->has_gpu_dy_distance(),
            "Source coupled GPU PCM/Dy stages were not installed");
    gpu.set_gpu_broadphase(std::move(owner));
    const auto floor_cpu=cpu.add_static_box(
        {0.5f,0.5f,0.5f},{0.0f,0.0f,0.0f});
    const auto floor_gpu=gpu.add_static_box(
        {0.5f,0.5f,0.5f},{0.0f,0.0f,0.0f});
    // Exercise non-identity static and dynamic anchor frames.
    constexpr Quat floor_turn{0.0f,0.0998334166f,0.0f,0.9950041653f};
    cpu.set_pose(floor_cpu,{0.0f,0.0f,0.0f},floor_turn);
    gpu.set_pose(floor_gpu,{0.0f,0.0f,0.0f},floor_turn);
    std::array<BodyId,2> a{},b{};
    for(std::size_t i=0;i<a.size();++i) {
        const Vec3 p{0.0f,0.83f+0.83f*float(i),0.0f};
        a[i]=cpu.add_dynamic_box({0.5f,0.5f,0.5f},p,1.f);
        b[i]=gpu.add_dynamic_box({0.5f,0.5f,0.5f},p,1.f);
    }
    constexpr Quat body_turn{0.0f,0.0499791693f,0.0f,0.9987502604f};
    cpu.set_pose(a[0],{0.0f,0.83f,0.0f},body_turn);
    gpu.set_pose(b[0],{0.0f,0.83f,0.0f},body_turn);
    cpu.create_center_distance_constraint(a[0],a[1],0.82f);
    gpu.create_center_distance_constraint(b[0],b[1],0.82f);
    if(spring_mode) {
        Material spring{};
        spring.restitution=-100.0f;
        spring.damping=2.0f;
        spring.compliant_acceleration_spring=spring_mode==2u;
        for(std::size_t i=0;i<a.size();++i) {
            cpu.set_material(a[i],spring);
            gpu.set_material(b[i],spring);
        }
    }
    // Zero-impulse Gu managers retain contact geometry but deliberately
    // prepare no Dy solver rows. Coexist with an independently live
    // contact and switch the same manager between zero/live responses.
    cpu.add_static_box({0.5f,0.5f,0.5f},{10.f,0.f,0.f});
    const auto capped_fixed_gpu=gpu.add_static_box(
        {0.5f,0.5f,0.5f},{10.f,0.f,0.f});
    const auto capped_cpu=cpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{10.f,0.84f,0.f},1.f);
    const auto capped_gpu=gpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{10.f,0.84f,0.f},1.f);
    RigidBodyDynamics capped_dynamics{};
    capped_dynamics.gravity_enabled=false;
    capped_dynamics.max_contact_impulse=0.f;
    cpu.set_dynamics(capped_cpu,capped_dynamics);
    gpu.set_dynamics(capped_gpu,capped_dynamics);
    // A vertical-only approach uses the source fallback tangent axis;
    // the other material modes exercise velocity-aligned tangents.
    const Vec3 initial_velocity=spring_mode==1u
        ? Vec3{0.0f,-0.1f,0.0f}
        : Vec3{0.25f,-0.1f,0.12f};
    cpu.set_velocity(a[0],initial_velocity);
    gpu.set_velocity(b[0],initial_velocity);
    constexpr float dt=1.f/120.f;
    bool saw_contact=false,saw_force=false,saw_friction=false;
    bool saw_correlated_multi_point=false;
    bool saw_early_pcm_history=false;
    bool saw_resident_friction_history=false;
    bool saw_device_pcm_contact_rows=false;
    bool saw_compact_prep=false;
    std::int64_t saved_prep_bytes=0;
    double max_normal_error=0.0,max_friction_error=0.0;
    float max_position_error=0.f,max_velocity_error=0.f;
    std::size_t uploaded_bytes=0,downloaded_bytes=0;
    std::array<double,11> cpu_step_ms{},gpu_step_ms{};
    for(std::uint32_t frame=0;frame<12u;++frame) {
        if(frame==4u || frame==8u) {
            capped_dynamics.max_contact_impulse=frame==4u
                ? std::numeric_limits<float>::max():0.f;
            cpu.set_dynamics(capped_cpu,capped_dynamics);
            gpu.set_dynamics(capped_gpu,capped_dynamics);
        }
        if(frame==2u) {
            // An authored dynamics edit refreshes only its resident actor.
            capped_dynamics.linear_damping=0.25f;
            cpu.set_dynamics(capped_cpu,capped_dynamics);
            gpu.set_dynamics(capped_gpu,capped_dynamics);
            require(!producer->gpu_dy_actor_metadata().contains(capped_gpu) &&
                    producer->gpu_dy_actor_metadata().contains(b[0]),
                "Authored dynamics did not invalidate only its own metadata");
        }
        if(frame==6u) {
            // An authored edit invalidates this contact body's device
            // pose without evicting the other active contact bodies.
            const auto original=cpu.body_state(capped_cpu);
            const auto current=gpu.body_state(capped_gpu);
            cpu.set_pose(capped_cpu,
                {original.position.x+0.12f,original.position.y,
                 original.position.z},original.orientation);
            gpu.set_pose(capped_gpu,
                {current.position.x+0.12f,current.position.y,
                 current.position.z},current.orientation);
        }
        const auto start_step=std::chrono::steady_clock::now();
        cpu.step(dt);
        const auto cpu_done=std::chrono::steady_clock::now();
        native::GpuPcmFrictionAnchorFixture::poison_normal_impulse_scratch(gpu);
        const auto gpu_start=std::chrono::steady_clock::now();
        gpu.step(dt);
        const bool capped_immovable_staged=
            native::GpuPcmFrictionAnchorFixture::actor_has_selected_source(
                gpu,capped_fixed_gpu);
        require(capped_immovable_staged==(frame>=4u && frame<8u),
            "Response-disabled PCM staged an immovable numerical actor");
        if(frame>0u) {
            const auto gpu_done=std::chrono::steady_clock::now();
            cpu_step_ms[frame-1u]=
                std::chrono::duration<double,std::milli>(
                    cpu_done-start_step).count();
            gpu_step_ms[frame-1u]=
                std::chrono::duration<double,std::milli>(
                    gpu_done-gpu_start).count();
        }
        native::GpuPcmFrictionAnchorFixture::
            verify_compact_gpu_contact_admission(gpu);
        native::GpuPcmFrictionAnchorFixture::verify(cpu,gpu);
        saw_early_pcm_history |=
            native::GpuPcmFrictionAnchorFixture::
                had_early_friction_history(gpu);
        saw_resident_friction_history |=
            producer->dy_launch_stats().device_friction_history_sources!=0u;
        require(producer->source_handle_projection_count()==1u,
            "Source GPU SAP remapped unchanged Sc ElementSim handles");
        if(frame>0u)
            require(producer->last_frame().device_cached_box_count>0u,
                "Source Dy integrated Sc pose was reuploaded to GPU SAP");
        const auto integrated=producer->dy_gpu_integrated_body_count();
        const auto resident=producer->dy_resident_pose_count();
        const auto host_pose_bytes=producer->dy_host_pose_upload_bytes();
        require(integrated>=3u && resident<=integrated &&
                host_pose_bytes==0u,
            "GPU Dy resident contact poses have inconsistent transfer accounting");
        if(frame==0u)
            require(resident==0u &&
                    producer->dy_launch_stats().prewitness_actor_local_upload_bytes>=
                        2u*offsetof(physx_gpu::SourceDyActorLocalNative,
                                    linear_velocity),
                "Initial coupled actors were not staged during GPU PCM");
        else if(frame==6u)
            require(resident>=2u && resident<integrated &&
                    (producer->dy_launch_stats().prewitness_actor_local_upload_bytes>=
                        sizeof(physx_gpu::SourceDyHostPoseNative) &&
                     producer->dy_launch_stats().prewitness_actor_local_upload_bytes<
                        sizeof(physx_gpu::SourceDyActorLocalNative)),
                "Authored Sc contact pose was not staged as a compact source update");
        else
            require(resident>=2u && host_pose_bytes==0u,
                "Active GPU contact bodies still upload authored mass poses");
        const auto [uploaded,downloaded]=producer->dy_distance_transfer_bytes();
        const auto schedule=producer->dy_launch_stats();
        if(frame>0u)
            require(schedule.prewitness_actor_metadata_reuses+
                        native::GpuPcmFrictionAnchorFixture::prewitness_actor_bypasses(gpu)>=2u,
                "Unchanged actor metadata was repacked during staging");
        require(producer->gpu_dy_actor_metadata().contains(capped_gpu),
            "Numerical admission did not restore authored actor metadata");
        require(schedule.device_colored_tasks>0u &&
                schedule.device_colored_descriptors>0u &&
                schedule.host_degree_scanned_descriptors==0u &&
                schedule.device_island_indirect_dispatches==0u &&
                schedule.device_admitted_tasks==0u &&
                schedule.source_descriptor_upload_bytes==
                    schedule.device_colored_descriptors*sizeof(std::uint32_t),
            "Coupled Dy retained redundant host constraint-degree scanning");
        require(schedule.device_source_descriptors==
                    schedule.device_colored_descriptors &&
                schedule.source_descriptor_upload_bytes<
                    schedule.device_colored_descriptors*
                        sizeof(native::GpuDyDistanceDescriptor),
            "Source Sc still uploads complete contact/constraint descriptors");
        require(schedule.device_initialized_bodies>0u &&
                schedule.device_world_motion_bodies>0u &&
                schedule.device_world_motion_bodies<=
                    schedule.device_initialized_bodies &&
                schedule.device_body_upload_bytes==0u &&
                schedule.device_world_inertia_bodies>0u &&
                schedule.host_inertia_upload_bytes==0u &&
                schedule.device_inertia_generated_bytes==
                    schedule.device_initialized_bodies*6u*sizeof(float) &&
                schedule.world_inertia_numerical_bytes==
                    schedule.device_inertia_generated_bytes,
            "Coupled Dy failed device-resident motion and inertia publication");
        const auto prep_saving=producer->dy_contact_prep_upload_saving();
        require(downloaded>0u &&
                downloaded==native::GpuPcmFrictionAnchorFixture::
                    compact_host_schedule_result_bytes(gpu),
            "Source coupled GPU Dy writeback did not use compact output");
        uploaded_bytes+=uploaded;
        downloaded_bytes+=downloaded;
        const auto device_rows=producer->dy_pcm_device_contact_rows();
        saw_device_pcm_contact_rows |= device_rows>0u;
        saved_prep_bytes+=prep_saving;
        saw_compact_prep|=prep_saving>0u;
        require(producer->dy_upload_span_count()==1u &&
                producer->dy_cpu_gu_geometry_bytes()==0u,
            "PCM-only Dy source stage fragmented its HtoD upload");
        require(producer->dy_friction_prepared_rows()>0u &&
                producer->dy_friction_anchor_upload_bytes()==0u,
            "Resident PCM friction anchors were retransferred to GPU Dy");
        require(producer->dy_friction_writeback_bytes()*2u==
                    producer->dy_friction_prepared_rows()*sizeof(native::GpuDyFrictionAnchorResult),
            "Source GPU Dy downloaded tangent rows instead of anchor impulses");
        require(producer->dy_pcm_contact_upload_bytes_saved()==
                    device_rows*sizeof(native::GpuDyContactPoint),
                "Source PCM-derived Dy contacts still upload CPU shadow rows");
        if(device_rows)
            native::GpuPcmFrictionAnchorFixture::verify_device_contact_order(
                gpu,true,false);
        require(producer->dy_distance_dispatch_count()==frame+1u &&
                producer->dy_gpu_integrated_body_count()>0u,
            "Source coupled Sc scene never published GPU-integrated poses");
        require(cpu.contacts().size()==gpu.contacts().size() &&
                cpu.solved_normal_impulses().size()==
                    gpu.solved_normal_impulses().size() &&
                cpu.solved_friction_patches().size()==
                    gpu.solved_friction_patches().size(),
            "GPU Dy contact/friction writeback has wrong source ownership");
        saw_contact |= !gpu.contacts().empty();
        bool found_capped=false;
        for(const auto& contact:gpu.contacts()) {
            const native::Pair capped_pair{capped_fixed_gpu,capped_gpu};
            if(!(contact.pair==capped_pair)) {
                saw_correlated_multi_point |= contact.count>1u;
                continue;
            }
            found_capped=true;
            if(frame<4u || frame>=8u)
                for(std::size_t k=0;k<contact.count;++k)
                    require(gpu.solved_normal_impulses()[
                                contact.contact_offset+k]==0.0,
                        "Zero-cap GPU Gu manager generated a Dy contact impulse");
        }
        require(found_capped,
            "Zero-cap source Gu manager lost its Sc contact identity");
        // The same manager alternates between excluded and live Dy rows.
        // Excluded writeback slots must retain Sc's original source state.
        const auto capped_expected=cpu.body_state(capped_cpu);
        const auto capped_actual=gpu.body_state(capped_gpu);
        require(std::fabs(capped_expected.position.y-
                          capped_actual.position.y)<0.02f &&
                std::fabs(capped_expected.velocity.y-
                          capped_actual.velocity.y)<0.02f,
                "GPU Dy wrote an excluded contact-manager result");
        for(std::size_t i=0;i<cpu.solved_normal_impulses().size();++i) {
            const auto force=cpu.solved_normal_impulses()[i];
            const auto actual=gpu.solved_normal_impulses()[i];
            saw_force |= force>0.0;
            max_normal_error=std::max(max_normal_error,std::fabs(force-actual));
            require(std::fabs(force-actual)<0.06,
                "Source GPU Dy normal impulse differs from CPU PGS");
        }
        for(std::size_t i=0;i<cpu.solved_friction_patches().size();++i) {
            const auto& ref=cpu.solved_friction_patches()[i];
            const auto& actual=gpu.solved_friction_patches()[i];
            require(ref.anchor_count==actual.anchor_count &&
                    ref.broken==actual.broken,
                "Source Dy GPU friction patch lost anchor or break state");
            saw_friction |= ref.anchor_count>0;
            for(std::size_t k=0;k<ref.anchor_count;++k) {
                const double dx=std::fabs(ref.anchor_impulses[k].x-
                                           actual.anchor_impulses[k].x);
                const double dy=std::fabs(ref.anchor_impulses[k].y-
                                           actual.anchor_impulses[k].y);
                max_friction_error=std::max({max_friction_error,dx,dy});
                if(!(dx<0.06 && dy<0.06))
                    std::cerr<<"Source Dy friction mismatch: spring="
                             <<spring_mode<<" frame="<<frame
                             <<" patch="<<i<<" anchor="<<k
                             <<" cpu=("<<ref.anchor_impulses[k].x<<","
                             <<ref.anchor_impulses[k].y<<") gpu=("
                             <<actual.anchor_impulses[k].x<<","
                             <<actual.anchor_impulses[k].y<<")\n";
                require(dx<0.06 && dy<0.06,
                    "Source Dy GPU friction impulses differ from CPU PGS");
            }
        }
        for(std::size_t i=0;i<a.size();++i) {
            const auto expected=cpu.body_state(a[i]);
            const auto actual=gpu.body_state(b[i]);
            const float position_error=std::max(
                std::fabs(expected.position.x-actual.position.x),
                std::fabs(expected.position.y-actual.position.y));
            const float velocity_error=std::max(
                std::fabs(expected.velocity.x-actual.velocity.x),
                std::fabs(expected.velocity.y-actual.velocity.y));
            max_position_error=std::max(max_position_error,position_error);
            max_velocity_error=std::max(max_velocity_error,velocity_error);
            require(position_error<0.03f && velocity_error<0.03f,
                "Coupled GPU Gu PCM/1D/contact/friction diverged from CPU Dy");
        }
    }
    require(saw_device_pcm_contact_rows,
        "Source Dy did not consume device-owned PCM contact rows");
    if(spring_mode==0u)
        require(saw_early_pcm_history && saw_resident_friction_history,
            "Persistent PCM friction history did not use resident geometric correlation");
    require(saw_compact_prep,
        "Source Dy contact prep did not reuse GPU-resident body inputs");
    require(saw_contact && saw_force && saw_friction &&
            saw_correlated_multi_point,
        "Source coupled GPU test never exercised multi-point contact/friction");
    std::sort(cpu_step_ms.begin(),cpu_step_ms.end());
    std::sort(gpu_step_ms.begin(),gpu_step_ms.end());
    std::cout<<"FYZZXYZZY_METRIC suite=dy_pgs spring_mode="<<spring_mode
             <<" sampled_frames=11"
             <<" cpu_step_p50_ms="<<cpu_step_ms[5]
             <<" gpu_step_p50_ms="<<gpu_step_ms[5]
             <<" cpu_step_p90_ms="<<cpu_step_ms[9]
             <<" gpu_step_p90_ms="<<gpu_step_ms[9]<<'\n';
    std::cout<<"FYZZXYZZY_METRIC suite=dy_pgs spring_mode="<<spring_mode
             <<" frames=12 gpu_dispatches="
             <<producer->dy_distance_dispatch_count()
             <<" max_normal_abs_error="<<max_normal_error
             <<" max_friction_abs_error="<<max_friction_error
             <<" max_position_abs_error="<<max_position_error
             <<" max_velocity_abs_error="<<max_velocity_error
             <<" host_upload_bytes="<<uploaded_bytes
             <<" host_contact_prep_bytes_saved="<<saved_prep_bytes
             <<" host_download_bytes="<<downloaded_bytes<<'\n';
    if(spring_mode==0u) {
        // A moving kinematic contact supplies read-only solver velocity.
        // Its body ordinal must survive the native GPU descriptor
        // reconstruction even though it owns no writable PGS endpoint.
        const Vec3 kinematic_position{30.f,2.f,0.f};
        const Vec3 dynamic_position{30.8f,2.f,0.f};
        const Vec3 extents{0.5f,0.5f,0.5f};
        const auto kinematic_cpu=cpu.add_dynamic_box(
            extents,kinematic_position,1.f);
        const auto kinematic_gpu=gpu.add_dynamic_box(
            extents,kinematic_position,1.f);
        const auto responder_cpu=cpu.add_dynamic_box(
            extents,dynamic_position,1.f);
        const auto responder_gpu=gpu.add_dynamic_box(
            extents,dynamic_position,1.f);
        cpu.set_kinematic(kinematic_cpu,true);
        gpu.set_kinematic(kinematic_gpu,true);
        RigidBodyDynamics dynamics{};
        dynamics.gravity_enabled=false;
        cpu.set_dynamics(responder_cpu,dynamics);
        gpu.set_dynamics(responder_gpu,dynamics);
        constexpr Quat identity{0.f,0.f,0.f,1.f};
        std::uint32_t moving_kinematic_frame=0u;
        for(float target_x:{30.1f,30.25f}) {
            cpu.set_kinematic_target(
                kinematic_cpu,{target_x,2.f,0.f},identity);
            gpu.set_kinematic_target(
                kinematic_gpu,{target_x,2.f,0.f},identity);
            cpu.step(dt);
            gpu.step(dt);
            const auto schedule=producer->dy_launch_stats();
            require(schedule.device_source_descriptors>0u &&
                    schedule.device_island_indirect_dispatches==0u &&
                    schedule.source_descriptor_upload_bytes==
                        schedule.device_source_descriptors*sizeof(std::uint32_t) &&
                    schedule.resident_immovable_contact_bodies>0u &&
                    schedule.inline_contact_body_bytes==0u &&
                    (moving_kinematic_frame++==0u ||
                     schedule.prewitness_actor_local_upload_bytes>=
                         sizeof(physx_gpu::SourceDyPreparedVelocityNative)),
                "Moving kinematic contact did not stage its velocity before Dy");
            const native::Pair pair{kinematic_cpu,responder_cpu};
            const auto contains=[&](const native::Scene& scene) {
                const auto pairs=scene.pairs();
                return std::find(pairs.begin(),pairs.end(),pair)!=pairs.end();
            };
            require(contains(cpu) && contains(gpu) &&
                    std::any_of(gpu.contacts().begin(),gpu.contacts().end(),
                        [&](const auto& contact) {
                            return contact.pair==pair && contact.count>0u;
                        }),
                "Moving kinematic contact was omitted from Sc GPU admission");
            const auto actual=gpu.body_state(responder_gpu);
            const auto expected=cpu.body_state(responder_cpu);
            require(std::fabs(actual.position.x-expected.position.x)<0.03f &&
                    std::fabs(actual.velocity.x-expected.velocity.x)<0.03f &&
                    std::fabs(actual.velocity.y-expected.velocity.y)<0.03f,
                "GPU contact descriptor lost moving kinematic solver velocity");
        }

        // Refiltering a previously ineligible finite BP overlap does
        // not require invalidating or rebuilding the device SAP history.
        // The device finite-pair roster retains that overlap while Sc's
        // shared contact EdgeIndex follows the source motion-class rules.
        const Vec3 left{60.f,2.f,0.f},right{60.75f,2.f,0.f};
        const auto left_cpu=cpu.add_dynamic_box(extents,left,1.f);
        const auto left_gpu=gpu.add_dynamic_box(extents,left,1.f);
        const auto right_cpu=cpu.add_dynamic_box(extents,right,1.f);
        const auto right_gpu=gpu.add_dynamic_box(extents,right,1.f);
        cpu.set_kinematic(left_cpu,true);
        gpu.set_kinematic(left_gpu,true);
        cpu.set_kinematic(right_cpu,true);
        gpu.set_kinematic(right_gpu,true);
        const native::Pair pair{left_gpu,right_gpu};
        const auto admitted=[&](const native::Scene& scene) {
            const auto current=scene.pairs();
            return std::find(current.begin(),current.end(),pair)!=current.end();
        };
        cpu.advance_collision();
        gpu.advance_collision();
        require(!admitted(cpu) && !admitted(gpu) &&
                physx_gpu::SourceScDeviceIslandFixture::finite_membership_contains(*producer,pair) &&
                native::GpuPcmFrictionAnchorFixture::source_bp_empty(gpu),
            "Device BP membership or Sc ownership incorrect before refiltering");
        const auto projection_count=producer->source_handle_projection_count();
        cpu.set_kinematic(left_cpu,false);
        gpu.set_kinematic(left_gpu,false);
        cpu.advance_collision();
        gpu.advance_collision();
        require(admitted(cpu) && admitted(gpu),
            "Sparse Sc refilter did not admit a previously ineligible overlap");
        const auto edge=native::GpuPcmFrictionAnchorFixture::
            contact_manager_edge(gpu,pair);
        require(edge!=std::numeric_limits<std::uint32_t>::max(),
            "Refiltered manager has no shared Sc EdgeIndex");
        cpu.set_kinematic(right_cpu,false);
        gpu.set_kinematic(right_gpu,false);
        cpu.advance_collision();
        gpu.advance_collision();
        require(admitted(cpu) && admitted(gpu) &&
                native::GpuPcmFrictionAnchorFixture::
                    contact_manager_edge(gpu,pair)==edge,
            "Refiltering replaced an unchanged Sc contact manager");
        cpu.set_kinematic(left_cpu,true);
        gpu.set_kinematic(left_gpu,true);
        cpu.advance_collision();
        gpu.advance_collision();
        require(admitted(cpu) && admitted(gpu) &&
                native::GpuPcmFrictionAnchorFixture::
                    contact_manager_edge(gpu,pair)==edge,
            "Motion-class edit retired a live Sc contact EdgeIndex");
        cpu.set_kinematic(right_cpu,true);
        gpu.set_kinematic(right_gpu,true);
        cpu.advance_collision();
        gpu.advance_collision();
        require(!admitted(cpu) && !admitted(gpu) &&
                physx_gpu::SourceScDeviceIslandFixture::finite_membership_contains(*producer,pair) &&
                native::GpuPcmFrictionAnchorFixture::source_bp_empty(gpu),
            "Kinematic-only refilter lost device BP membership or populated the Sc hash");
        require(producer->source_handle_projection_count()==projection_count,
            "Motion-class refilter rebuilt source SAP handles");
    }
}

// The optional legacy Gu generator remains the source authority when
// selected before admission. Its CPU-prepared rows must still be uploaded
// to the same actual GPU Dy solver, without PCM-origin row omission.
void verify_cpu_gu_gpu_dy_solver(
    fyzz::compute::Backend backend,const char* sap,
    const char* pcm,const char* dy_shader) {
    using namespace fyzz;
    auto shader=load_native_gpu_dy_shaders(backend,dy_shader);
    native::Scene cpu,gpu;
    cpu.set_pcm_box_box(false);
    gpu.set_pcm_box_box(false);
    cpu.set_pcm_plane_box(false);
    gpu.set_pcm_plane_box(false);
    auto owner=std::make_unique<
        physx_gpu::SourceScOwnedGpuBroadphaseNative>(
            backend,load_native_gpu_sap_shaders(backend,sap),
            128u,128u,std::nullopt,
            load_native_gpu_pcm_shaders(backend,pcm),std::move(shader));
    auto* producer=owner.get();
    require(producer->has_gpu_pcm_box() && producer->has_gpu_dy_distance(),
        "Source legacy Gu/GPU Dy regression has no installed GPU solver");
    gpu.set_gpu_broadphase(std::move(owner));
    const auto fixed_cpu=cpu.add_static_box(
        {0.5f,0.5f,0.5f},{0.f,0.f,0.f});
    const auto fixed_gpu=gpu.add_static_box(
        {0.5f,0.5f,0.5f},{0.f,0.f,0.f});
    const auto moving_cpu=cpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{0.f,0.84f,0.f},1.f);
    const auto moving_gpu=gpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{0.f,0.84f,0.f},1.f);
    constexpr float dt=1.f/120.f;
    bool saw_contact=false;
    for(std::uint32_t frame=0;frame<4u;++frame) {
        cpu.step(dt);
        gpu.step(dt);
        const native::Pair expected_cpu{fixed_cpu,moving_cpu};
        const native::Pair expected_gpu{fixed_gpu,moving_gpu};
        const auto touching=[](auto contacts,native::Pair pair) {
            return std::any_of(contacts.begin(),contacts.end(),
                [pair](const auto& m) {
                    return m.pair==pair && m.count>0u;
                });
        };
        const bool reference=touching(cpu.contacts(),expected_cpu);
        const bool actual=touching(gpu.contacts(),expected_gpu);
        saw_contact|=actual;
        require(reference==actual,
            "Source GPU Dy legacy Gu touch differs from CPU");
        require(producer->dy_pcm_device_contact_rows()==0u &&
                producer->dy_pcm_contact_upload_bytes_saved()==0u &&
                producer->dy_upload_span_count()==1u &&
                producer->dy_cpu_gu_geometry_bytes()>0u &&
                producer->dy_cpu_gu_geometry_bytes()%sizeof(
                    native::GpuDyGuContactInput)==0u,
            "CPU Gu inputs did not use compact single-batch source upload");
        native::GpuPcmFrictionAnchorFixture::verify_device_contact_order(
            gpu,false,false);
        require(producer->dy_friction_anchor_upload_bytes()==
                    producer->dy_friction_prepared_rows()*
                        sizeof(native::GpuDyFrictionAnchorInput)/2u,
            "CPU Gu solver staged complete friction rows");
        require(producer->dy_friction_writeback_bytes()*2u==
                    producer->dy_friction_prepared_rows()*sizeof(native::GpuDyFrictionAnchorResult),
            "CPU Gu GPU Dy returned tangent rows instead of anchor impulses");
        require(producer->dy_contact_prep_upload_saving()==
                    std::int64_t(sizeof(native::GpuDyContactPrepPair)-
                    sizeof(physx_gpu::SourceDyPackedContactPrepNative)-
                    physx_gpu::source_dy_contact_frame_bytes-
                    sizeof(physx_gpu::SourceDyContactMaterialNative)) &&
                producer->dy_launch_stats().contact_material_bytes==
                    sizeof(physx_gpu::SourceDyContactMaterialNative) &&
                producer->dy_launch_stats().resident_immovable_contact_bodies==1u &&
                producer->dy_launch_stats().inline_contact_body_bytes==0u,
            "CPU Gu contact preparation retained an inline static body");
        require(producer->dy_distance_dispatch_count()==frame+1u,
            "CPU Gu contact rows did not enter source GPU Dy solver");
        const auto a=cpu.body_state(moving_cpu);
        const auto b=gpu.body_state(moving_gpu);
        require(std::fabs(a.position.y-b.position.y)<0.002f &&
                std::fabs(a.velocity.y-b.velocity.y)<0.002f,
            "Source GPU Dy legacy Gu contact solve diverged from CPU");
    }
    require(saw_contact,"Source legacy Gu fixture never generated a contact");
    // Keep a non-touching SAP candidate between the responding managers.
    const Vec3 center{16.f,1.f,0.f},other{17.08f,2.08f,0.f};
    const Quat rotation{0.f,0.f,0.382683432f,0.923879533f};
    const auto sparse_cpu=cpu.add_dynamic_box({0.5f,0.5f,0.5f},center,1.f);
    const auto sparse_gpu=gpu.add_dynamic_box({0.5f,0.5f,0.5f},center,1.f);
    const auto sparse_fixed_cpu=cpu.add_static_box({0.5f,0.5f,0.5f},other);
    const auto sparse_fixed_gpu=gpu.add_static_box({0.5f,0.5f,0.5f},other);
    cpu.set_pose(sparse_fixed_cpu,other,rotation);
    gpu.set_pose(sparse_fixed_gpu,other,rotation);
    // Both CPU Gu contacts own exact EdgeIndex extents. The accurate
    // device graph partitions their independent response islands.
    const auto another_fixed_cpu=cpu.add_static_box(
        {0.5f,0.5f,0.5f},{8.f,0.f,0.f});
    const auto another_fixed_gpu=gpu.add_static_box(
        {0.5f,0.5f,0.5f},{8.f,0.f,0.f});
    const auto another_cpu=cpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{8.f,0.84f,0.f},1.f);
    const auto another_gpu=gpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{8.f,0.84f,0.f},1.f);
    gpu.set_gpu_dy_device_admission_enabled(true);
    std::uint32_t cpu_contact_edge=0xffffffffu;
    std::uint32_t gpu_contact_edge=0xffffffffu;
    for(std::uint32_t frame=0u;frame<4u;++frame) {
        if(frame==2u) {
            cpu.set_position(another_cpu,{8.f,3.f,0.f});
            gpu.set_position(another_gpu,{8.f,3.f,0.f});
            cpu.set_position(sparse_cpu,{20.f,3.f,0.f});
            gpu.set_position(sparse_gpu,{20.f,3.f,0.f});
        }
        cpu.step(dt);
        gpu.step(dt);
        const bool device_graph=frame<2u;
        if(frame==0u)
            native::GpuPcmFrictionAnchorFixture::
                verify_pre_witness_device_admission(gpu);
        const auto stats=producer->dy_launch_stats();
        const auto expected=frame<2u?2u:1u;
        require(native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(gpu)==device_graph &&
                stats.device_task_readback_bytes==0u &&
                stats.device_packed_only==device_graph &&
                stats.device_island_indirect_dispatches==0u &&
                stats.device_packed_indirect_dispatches==(device_graph?1u:0u) &&
                stats.device_admitted_tasks==(device_graph?expected:0u) &&
                stats.device_admitted_descriptors==(device_graph?expected:0u) &&
                producer->dy_pcm_device_contact_rows()==0u &&
                producer->dy_cpu_gu_geometry_bytes()>0u &&
                gpu.contacts().size()==expected &&
                cpu.contacts().size()==expected &&
                gpu.lost_contacts().size()==cpu.lost_contacts().size() &&
                (frame!=2u || gpu.lost_contacts().size()==1u),
            "CPU Gu-only device admission retained an invalid contact response");
        if(device_graph) {
            require(gpu.pairs().size()==expected+1u &&
                    stats.device_manager_storage_bytes==
                        expected*sizeof(native::GpuDyContactManifold),
                "CPU Gu numerical manager storage includes unreserved candidates");
            native::GpuPcmFrictionAnchorFixture::
                verify_device_admitted_contact_sources(gpu);
        }
        test::compound_compare_state(
            gpu.body_state(moving_gpu),cpu.body_state(moving_cpu),0.003f,
            "CPU Gu device island admission changed existing contact motion");
        test::compound_compare_state(
            gpu.body_state(another_gpu),cpu.body_state(another_cpu),0.003f,
            "CPU Gu device island admission changed new contact motion");
        const auto current_cpu=cpu.contact_edge_index(
            {another_fixed_cpu,another_cpu});
        const auto current_gpu=gpu.contact_edge_index(
            {another_fixed_gpu,another_gpu});
        if(frame==0u) {
            cpu_contact_edge=current_cpu;
            gpu_contact_edge=current_gpu;
            require(cpu_contact_edge!=0xffffffffu &&
                    gpu_contact_edge!=0xffffffffu,
                "CPU Gu-only numerical admission omitted live contact identity");
        }
        require(frame<2u
                    ?current_cpu==cpu_contact_edge &&
                     current_gpu==gpu_contact_edge
                    :current_cpu==0xffffffffu &&
                     current_gpu==0xffffffffu,
            "CPU Gu-only numerical admission did not preserve or retire contact identity");
    }
}

// An already-admitted native scene can change numerical executor while
// retaining its independent SAP, PCM and contact-edge publication.


void verify_aggregate_snapshot_in_producer_submission(
    fyzz::compute::Backend backend,const char* sap,const char* aggregate) {
    using namespace fyzz;
    native::Scene gpu;
    auto owner=std::make_unique<physx_gpu::SourceScOwnedGpuBroadphaseNative>(
        backend,load_native_gpu_sap_shaders(backend,sap),128u,128u,
        load_native_gpu_aggregate_shaders(backend,aggregate));
    auto* producer=owner.get();
    gpu.set_gpu_broadphase(std::move(owner));
    const auto group=gpu.create_aggregate(2u,false);
    const auto actor=gpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{0.f,0.83f,0.f},1.f,group);
    const auto support=gpu.add_static_box(
        {0.5f,0.5f,0.5f},{0.f,0.f,0.f});
    const auto before=producer->stream_submission_stats();
    gpu.advance_collision(true);
    const auto after=producer->stream_submission_stats();
    require(after.fused_readbacks==before.fused_readbacks+1u &&
            after.readback_submissions==before.readback_submissions,
            "Aggregate SAP snapshot used a second GPU readback submission");
    require(std::any_of(gpu.contacts().begin(),gpu.contacts().end(),
                        [actor,support](const auto& contact) {
                            return contact.pair==native::Pair{
                                std::min(actor,support),std::max(actor,support)};
                        }),
            "Fused aggregate SAP snapshot lost Sc contact membership");
}

void verify_integrated_aggregate_gpu_pipeline(
    fyzz::compute::Backend backend,const char* sap,const char* pcm,
    const char* dy_path,const char* convex_path,const char* aggregate) {
    using namespace fyzz;
    const auto compiled=[backend](const char* path) {
        return load_native_gpu_dy_shaders(backend,path);
    };
    World gpu=create_native_gpu_world(
        backend,NativeGpuPipelineShaders{
            .sap=load_native_gpu_sap_shaders(backend,sap),
            .aggregates=load_native_gpu_aggregate_shaders(backend,aggregate),
            .pcm=load_native_gpu_pcm_shaders(backend,pcm),
            .dy=compiled(dy_path),.convex_dy=compiled(convex_path)},
        {.execution=ExecutionMode::NativePortableGpu,
         .contact_notifications=true});
    World cpu({.execution=ExecutionMode::NativeCpu,
               .contact_notifications=true});
    const auto group=gpu.create_aggregate(3u,false);
    const auto a=gpu.add_dynamic_box_to_aggregate(
        group,{0.5f,0.5f,0.5f},{0.f,0.83f,0.f},1.f);
    const auto ca=cpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{0.f,0.83f,0.f},1.f);
    const auto support=gpu.add_static_box(
        {0.5f,0.5f,0.5f},{0.f,0.f,0.f});
    const auto csupport=cpu.add_static_box(
        {0.5f,0.5f,0.5f},{0.f,0.f,0.f});
    const auto b=gpu.add_dynamic_box_to_aggregate(
        group,{0.5f,0.5f,0.5f},{12.f,4.f,0.f},1.f);
    const auto cb=cpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{12.f,4.f,0.f},1.f);
    const auto contains=[](std::span<const ContactEvent> events,
                           BodyId x,BodyId y,ContactEventKind kind) {
        return std::any_of(events.begin(),events.end(),
            [&](const ContactEvent& e) {
                return e.kind==kind &&
                    ((e.body0==x && e.body1==y) ||
                     (e.body0==y && e.body1==x));
            });
    };
    bool found=false,lost=false,found_again=false;
    for(unsigned frame=0u;frame<6u;++frame) {
        if(frame==2u) {
            gpu.set_body_position(support,{20.f,0.f,0.f});
            cpu.set_body_position(csupport,{20.f,0.f,0.f});
        }
        if(frame==4u) {
            const float height=cpu.body_state(ca).position.y-0.83f;
            gpu.set_body_position(support,{0.f,height,0.f});
            cpu.set_body_position(csupport,{0.f,height,0.f});
        }
        gpu.set_gpu_dy_enabled(frame!=3u);
        cpu.step(1.f/120.f);
        gpu.step(1.f/120.f);
        found|=contains(gpu.contact_events(),a,support,
                        ContactEventKind::Found) && frame<2u;
        lost|=contains(gpu.contact_events(),a,support,
                       ContactEventKind::Lost) && frame>=2u;
        found_again|=contains(gpu.contact_events(),a,support,
                              ContactEventKind::Found) && frame>=4u;
        require(gpu.contact_events().size()==cpu.contact_events().size(),
                "Integrated GPU aggregate changed Sc contact publication");
        test::compound_compare_state(
            gpu.body_state(a),cpu.body_state(ca),0.035f,
            "Integrated aggregate PCM/Dy responding body diverged");
        test::compound_compare_state(
            gpu.body_state(b),cpu.body_state(cb),0.035f,
            "Integrated aggregate free-body motion diverged");
    }
    require(found && lost && found_again,
            "Integrated aggregate PCM/Dy lost contact lifecycle transitions");
    gpu.remove_actor_from_aggregate(group,b);
    gpu.destroy_aggregate(group);
    gpu.step(1.f/120.f);
    require(gpu.body_state(a).position.y<3.f,
            "Integrated aggregate release invalidated live body state");
}

void verify_plane_pcm_without_finite_pcm(
    fyzz::compute::Backend backend,const char* sap,
    const char* pcm,const char* dy_shader) {
    using namespace fyzz;
    auto shader=load_native_gpu_dy_shaders(backend,dy_shader);
    native::Scene cpu,gpu;
    cpu.set_pcm_box_box(false);
    gpu.set_pcm_box_box(false);
    auto producer=std::make_unique<physx_gpu::SourceScOwnedGpuBroadphaseNative>(
        backend,load_native_gpu_sap_shaders(backend,sap),
        128u,128u,std::nullopt,
        load_native_gpu_pcm_shaders(backend,pcm),std::move(shader));
    auto* source=producer.get();
    gpu.set_gpu_broadphase(std::move(producer));
    const auto floor_cpu=cpu.add_static_floor(0.f);
    const auto floor_gpu=gpu.add_static_floor(0.f);
    cpu.add_static_box({0.5f,0.5f,0.5f},{5.f,2.f,0.f});
    const auto box_support=gpu.add_static_box(
        {0.5f,0.5f,0.5f},{5.f,2.f,0.f});
    cpu.add_static_sphere(0.5f,{10.f,2.f,0.f});
    const auto sphere_support=gpu.add_static_sphere(
        0.5f,{10.f,2.f,0.f});
    const std::array<BodyId,3> c{
        cpu.add_dynamic_box({0.5f,0.5f,0.5f},{0.f,0.43f,0.f},1.f),
        cpu.add_dynamic_box({0.5f,0.5f,0.5f},{5.4f,2.f,0.f},1.f),
        cpu.add_dynamic_sphere(0.5f,{10.75f,2.f,0.f},1.f)};
    const std::array<BodyId,3> g{
        gpu.add_dynamic_box({0.5f,0.5f,0.5f},{0.f,0.43f,0.f},1.f),
        gpu.add_dynamic_box({0.5f,0.5f,0.5f},{5.4f,2.f,0.f},1.f),
        gpu.add_dynamic_sphere(0.5f,{10.75f,2.f,0.f},1.f)};
    // Collision-only publication must advance CPU Gu physical touch
    // on the same resident EdgeIndex journal used by GPU PCM and Dy.
    // No solver step has run at this point.
    cpu.advance_collision(true);
    gpu.advance_collision(true);
    native::GpuPcmFrictionAnchorFixture::verify_pcm_contact_arena(gpu);
    const auto plane_edge=native::GpuPcmFrictionAnchorFixture::
        contact_manager_edge(gpu,{floor_gpu,g[0]});
    // Move the plane and edit both contact offsets before a Gu refresh.
    // The existing manager owns the new route immediately, not its refresh rank.
    cpu.set_position(floor_cpu,{0.f,0.03f,0.f});
    gpu.set_position(floor_gpu,{0.f,0.03f,0.f});
    cpu.set_shape_offsets(floor_cpu,0.06f,0.f);
    gpu.set_shape_offsets(floor_gpu,0.06f,0.f);
    cpu.set_shape_offsets(c[0],0.04f,0.f);
    gpu.set_shape_offsets(g[0],0.04f,0.f);
    physx_gpu::SourceScDeviceIslandFixture::verify_plane_route(
        *source,plane_edge,0.03f,0.06f+0.04f,true);
    cpu.advance_collision(true);
    gpu.advance_collision(true);
    require(native::GpuPcmFrictionAnchorFixture::
                contact_manager_edge(gpu,{floor_gpu,g[0]})==plane_edge,
            "Authored plane geometry replaced its contact manager");
    physx_gpu::SourceScDeviceIslandFixture::verify_plane_route(
        *source,plane_edge,0.03f,0.06f+0.04f,false);
    require(cpu.contacts().size()==gpu.contacts().size(),
        "Authored plane route changed contact membership");
    const auto box_edge=native::GpuPcmFrictionAnchorFixture::
        contact_manager_edge(gpu,{box_support,g[1]});
    const auto sphere_edge=native::GpuPcmFrictionAnchorFixture::
        contact_manager_edge(gpu,{sphere_support,g[2]});
    const auto expected_gu_touch=[&](std::uint32_t edge,
                                     std::uint32_t prior) {
        for(const auto& manager:gpu.contacts())
            if(manager.edge_handle==edge) {
                require(manager.count>0u && manager.count<=255u,
                    "Finite Gu numerical contact extent is invalid");
                return std::array<std::uint32_t,2>{
                    0x20001u |
                        (static_cast<std::uint32_t>(manager.count)<<8u),
                    physx_gpu::SourceScDeviceIslandFixture::producer_stamp(*source,prior)};
            }
        throw std::runtime_error("Finite Gu contact manager was not published");
    };
    require(box_edge!=std::numeric_limits<std::uint32_t>::max() &&
            sphere_edge!=std::numeric_limits<std::uint32_t>::max() &&
            physx_gpu::SourceScDeviceIslandFixture::touch(
                *source,box_edge)==expected_gu_touch(box_edge,1u) &&
            physx_gpu::SourceScDeviceIslandFixture::touch(
                *source,sphere_edge)==expected_gu_touch(sphere_edge,1u),
        "Collision-only Scene did not publish finite Gu touch to device history");
    cpu.advance_collision(true);
    gpu.advance_collision(true);
    require(physx_gpu::SourceScDeviceIslandFixture::touch(
                *source,box_edge)==expected_gu_touch(box_edge,1u) &&
            physx_gpu::SourceScDeviceIslandFixture::touch(
                *source,sphere_edge)==expected_gu_touch(sphere_edge,1u),
        "Collision-only Scene did not preserve finite Gu touch history");
    for(unsigned frame=0u;frame<3u;++frame) {
        cpu.step(1.f/120.f);
        gpu.step(1.f/120.f);
        native::GpuPcmFrictionAnchorFixture::
            verify_pcm_candidate_ownership(gpu);
        native::GpuPcmFrictionAnchorFixture::
            verify_early_pcm_numerical_materials(gpu);
        require(source->pcm_host_contact_upload_bytes()==0u &&
                source->dy_cpu_gu_geometry_bytes()>0u &&
                cpu.contacts().size()==3u &&
                cpu.contacts().size()==gpu.contacts().size(),
            "Plane-only PCM did not preserve finite legacy Gu contacts");
        for(std::size_t i=0u;i<c.size();++i)
            test::compound_compare_state(gpu.body_state(g[i]),
                cpu.body_state(c[i]),0.035f,
                "Plane-only GPU PCM and finite Gu motion diverged");
    }
    // Retire a physically touching finite Gu manager through BP while
    // the independent plane PCM producer remains live in this epoch.
    cpu.set_position(c[1],{8.f,2.f,0.f});
    gpu.set_position(g[1],{8.f,2.f,0.f});
    cpu.advance_collision();
    gpu.advance_collision();
    const auto retired_touch=physx_gpu::SourceScDeviceIslandFixture::touch(*source,box_edge);
    require(retired_touch==std::array<std::uint32_t,2>{0u,
                physx_gpu::SourceScDeviceIslandFixture::producer_stamp(*source,1u)},
        "BP-retired Gu manager retained physical touch on the device");
    cpu.advance_collision(true);
    gpu.advance_collision(true);
    require(physx_gpu::SourceScDeviceIslandFixture::touch(
                *source,box_edge)==retired_touch,
        "Retired Gu EdgeIndex unexpectedly advanced without a contact producer");
    // Reusing the retired handle must admit a fresh Found touch. The
    // generation's first observation replaces both history words;
    // the previous generation's Lost state cannot leak into the new one.
    cpu.set_position(c[1],{5.4f,2.f,0.f});
    gpu.set_position(g[1],{5.4f,2.f,0.f});
    cpu.advance_collision();
    gpu.advance_collision();
    require(native::GpuPcmFrictionAnchorFixture::
                contact_manager_edge(gpu,{box_support,g[1]})==box_edge &&
            physx_gpu::SourceScDeviceIslandFixture::touch(
                *source,box_edge)==expected_gu_touch(box_edge,0u),
        "Recycled Gu EdgeIndex retained the retired manager's prior touch");
    cpu.advance_collision(true);
    gpu.advance_collision(true);
    require(physx_gpu::SourceScDeviceIslandFixture::touch(
                *source,box_edge)==expected_gu_touch(box_edge,1u),
        "Recycled Gu EdgeIndex did not preserve its new touching generation");
}
void verify_pcm_friction_normal_revalidation(
    fyzz::compute::Backend backend,const char* sap,
    const char* pcm,const char* dy_shader) {
    using namespace fyzz;
    std::size_t friction_step=0u;
    auto shader=load_native_gpu_dy_shaders(backend,dy_shader);
    native::Scene cpu,gpu;
    auto owner=std::make_unique<physx_gpu::SourceScOwnedGpuBroadphaseNative>(
        backend,load_native_gpu_sap_shaders(backend,sap),
        128u,128u,std::nullopt,load_native_gpu_pcm_shaders(backend,pcm),
        std::move(shader));
    auto* producer=owner.get();
    gpu.set_gpu_broadphase(std::move(owner));
    gpu.set_gpu_dy_device_admission_enabled(false);
    const Vec3 half{0.5f,0.5f,0.5f};
    const Vec3 fixed{0.f,1.f,0.f};
    const auto cs=cpu.add_static_box(half,fixed);
    const auto gs=gpu.add_static_box(half,fixed);
    const auto cb=cpu.add_dynamic_box(half,{0.f,1.8f,0.f},1.f);
    const auto gb=gpu.add_dynamic_box(half,{0.f,1.8f,0.f},1.f);
    const std::array<Vec3,3> positions{{
        {0.f,1.8f,0.f},{0.8f,1.f,0.f},{0.f,1.8f,0.f}
    }};
    const std::array<Quat,3> rotations{{
        {0.f,0.f,0.f,1.f},
        {0.f,0.f,std::sin(0.1f),std::cos(0.1f)},
        {0.f,0.f,0.f,1.f}
    }};
    Vec3 previous_normal{};
    for(std::size_t i=0u;i<positions.size();++i) {
        if(i!=0u) {
            cpu.set_pose(cb,positions[i],rotations[i]);
            gpu.set_pose(gb,positions[i],rotations[i]);
        }
        cpu.step(1.f/120.f);
        report_pcm_friction_progress("normal-begin",friction_step);
        gpu.step(1.f/120.f);
        report_pcm_friction_progress("normal-end",friction_step++);
        require(cpu.contacts().size()==1u && gpu.contacts().size()==1u &&
                !gpu.solved_friction_patches().empty() &&
                producer->pcm_host_contact_upload_bytes()==0u &&
                producer->dy_launch_stats().device_island_indirect_dispatches==0u &&
                gpu.contacts()[0].count!=0u &&
                producer->dy_launch_stats().normal_numerical_bytes==
                    gpu.contacts()[0].count*44u &&
                cpu.contacts()[0].count==gpu.contacts()[0].count &&
                gpu.solved_normal_impulses().size()==
                    cpu.solved_normal_impulses().size(),
            "Host-scheduled GPU Dy lost device PCM numerical contact extent");
        const auto normal=gpu.contacts()[0].points.front().normal;
        if(i!=0u)
            require(normal.x*previous_normal.x+
                    normal.y*previous_normal.y+
                    normal.z*previous_normal.z<0.5f,
                "PCM friction fixture did not change the contact normal");
        previous_normal=normal;
        const auto& friction=gpu.solved_friction_patches()[0];
        require(friction.anchor_count>0u,
            "GPU PCM did not regenerate its friction anchors");
        if(i!=0u)
            for(std::size_t anchor=0u;anchor<friction.anchor_count;++anchor) {
                const auto& world=friction.anchor_positions[anchor];
                float best=std::numeric_limits<float>::max();
                for(const auto& point:gpu.contacts()[0].points) {
                    const float dx=world.x-point.position.x;
                    const float dy=world.y-point.position.y;
                    const float dz=world.z-point.position.z;
                    best=std::min(best,dx*dx+dy*dy+dz*dz);
                }
                require(best<0.04f,
                    "GPU PCM kept an anchor from an incompatible contact normal");
            }
        test::compound_compare_state(gpu.body_state(gb),cpu.body_state(cb),
            0.05f,"GPU PCM friction normal change diverged from CPU solve");
        require(gpu.contact_edge_index({gs,gb})!=0xffffffffu &&
                cpu.contact_edge_index({cs,cb})!=0xffffffffu,
            "PCM friction normal change retired the live Sc edge");
    }

    // One compatible retained patch needs no early normal DMA. The
    // resident numerical pass rejects an incompatible historical normal
    // and regenerates its anchors from the current contact witnesses.
    native::GpuPcmFrictionAnchorFixture::seed_multiple_friction_patches(
        gpu,{gs,gb});
    native::GpuPcmFrictionAnchorFixture::invalidate_multiple_friction_materials(
        gpu,{gs,gb},true);
    native::GpuPcmFrictionAnchorFixture::reverse_first_retained_normal(
        gpu,{gs,gb});
    cpu.step(1.f/120.f);
    report_pcm_friction_progress("normal-begin",friction_step);
    gpu.step(1.f/120.f);
    report_pcm_friction_progress("normal-end",friction_step++);
    require(gpu.contacts().size()==1u &&
            !gpu.solved_friction_patches().empty(),
        "PCM normal validation fixture has no published patch");
    const auto normal=gpu.contacts().front().points.front().normal;
    const auto& friction=gpu.solved_friction_patches().front();
    require(native::GpuPcmFrictionAnchorFixture::
                had_early_friction_history(gpu),
        "PCM normal validation lost geometric validity of cached friction");
    require(native::GpuPcmFrictionAnchorFixture::
                had_compatible_friction_history(gpu),
        "PCM normal validation lost material compatibility of cached friction");
    require(native::GpuPcmFrictionAnchorFixture::
                single_eligible_history_on_device(gpu),
        "PCM normal validation did not retain one device-validated patch");
    require(producer->pcm_header_join_bytes()==2u*sizeof(std::uint32_t) &&
            producer->pcm_deferred_point_bytes()==
                sizeof(Vec3)+gpu.contacts().front().count*
                    sizeof(native::GpuPcmBoxWorldPoint),
        "Unique cached PCM patch still fetched an early contact normal");
    require(cpu.contacts().size()==1u &&
            normal.x*cpu.contacts().front().points.front().normal.x+
                normal.y*cpu.contacts().front().points.front().normal.y+
                normal.z*cpu.contacts().front().points.front().normal.z>0.99f &&
            native::GpuPcmFrictionAnchorFixture::
                device_rejected_retained_normal(gpu),
        "Resident PCM did not reject the incompatible historical normal");
    require(friction.anchor_count>0u,
        "PCM did not regenerate a friction anchor after normal change");
    for(std::size_t anchor=0u;anchor<friction.anchor_count;++anchor) {
        const auto& world=friction.anchor_positions[anchor];
        float best=std::numeric_limits<float>::max();
        for(const auto& point:gpu.contacts()[0].points) {
            const auto dx=world.x-point.position.x;
            const auto dy=world.y-point.position.y;
            const auto dz=world.z-point.position.z;
            best=std::min(best,dx*dx+dy*dy+dz*dz);
        }
        require(best<0.04f,
            "Device PCM retained an anchor with a mismatched normal");
    }
    test::compound_compare_state(gpu.body_state(gb),cpu.body_state(cb),
        0.05f,"Unique-history device normal validation changed rigid response");

    // The sole compatible source need not occupy the first cached slot.
    // Sc uses the existing pre-witness eligibility mask rather than
    // revisiting each historical patch after PCM publication.
    native::GpuPcmFrictionAnchorFixture::seed_multiple_friction_patches(
        gpu,{gs,gb});
    native::GpuPcmFrictionAnchorFixture::reverse_first_retained_normal(
        gpu,{gs,gb});
    native::GpuPcmFrictionAnchorFixture::invalidate_first_friction_material(
        gpu,{gs,gb});
    cpu.step(1.f/120.f);
    report_pcm_friction_progress("normal-begin",friction_step);
    gpu.step(1.f/120.f);
    report_pcm_friction_progress("normal-end",friction_step++);
    if(!native::GpuPcmFrictionAnchorFixture::
            single_eligible_history_on_device(gpu,2u))
        throw std::runtime_error(
            "Second-slot PCM friction eligibility mask is incorrect: "+
            native::GpuPcmFrictionAnchorFixture::friction_history_state(gpu));
    require(producer->pcm_header_join_bytes()==
                2u*sizeof(std::uint32_t),
        "Second-slot PCM friction requested an early normal transfer");
    require(producer->dy_launch_stats().retained_friction_source_bytes==
                sizeof(native::GpuDyRetainedFrictionCandidate),
        "Second-slot host friction import did not preserve its exact local history");
    require(gpu.contacts().size()==1u &&
            !gpu.solved_friction_patches().empty(),
        "Second-slot PCM friction lost its published contact patch");
    require(gpu.solved_friction_patches().front().anchor_count>0u,
        "Second-slot PCM friction failed to retain or regenerate anchors");
    test::compound_compare_state(gpu.body_state(gb),cpu.body_state(cb),
        0.05f,"Second-slot PCM history changed the rigid-body response");
}

void verify_dy_execution_switch(
    fyzz::compute::Backend backend,const char* sap,
    const char* pcm,const char* dy_shader) {
    using namespace fyzz;
    auto shader=load_native_gpu_dy_shaders(backend,dy_shader);
    native::Scene cpu,gpu;
    cpu.set_enhanced_determinism(true);
    gpu.set_enhanced_determinism(true);
    cpu.set_pcm_plane_box(false);
    gpu.set_pcm_plane_box(false);
    cpu.set_contact_notifications(true);
    gpu.set_contact_notifications(true);
    auto owner=std::make_unique<physx_gpu::SourceScOwnedGpuBroadphaseNative>(
        backend,load_native_gpu_sap_shaders(backend,sap),
        128u,128u,std::nullopt,
        load_native_gpu_pcm_shaders(backend,pcm),std::move(shader));
    auto* producer=owner.get();
    gpu.set_gpu_broadphase(std::move(owner));
    cpu.add_static_floor(0.f);
    gpu.add_static_floor(0.f);
    cpu.add_static_box({0.5f,0.5f,0.5f},{5.f,10.f,0.f});
    gpu.add_static_box({0.5f,0.5f,0.5f},{5.f,10.f,0.f});
    std::array<BodyId,3> a{},b{};
    for(std::size_t i=0u;i<2u;++i) {
        const Vec3 p=i==0u?Vec3{0.f,0.43f,0.f}:
                               Vec3{5.f,10.84f,0.f};
        a[i]=cpu.add_dynamic_box({0.5f,0.5f,0.5f},p,1.f);
        b[i]=gpu.add_dynamic_box({0.5f,0.5f,0.5f},p,1.f);
    }
    a[2]=cpu.add_dynamic_box({0.25f,0.25f,0.25f},
                             {20.f,5.f,0.f},1.f);
    b[2]=gpu.add_dynamic_box({0.25f,0.25f,0.25f},
                             {20.f,5.f,0.f},1.f);
    constexpr std::array<bool,6> schedule{true,false,true,true,false,true};
    std::uint64_t gpu_dispatches=0u;
    for(std::size_t frame=0u;frame<schedule.size();++frame) {
        gpu.set_gpu_dy_enabled(schedule[frame]);
        cpu.step(1.f/120.f);
        gpu.step(1.f/120.f);
        gpu_dispatches+=schedule[frame]?1u:0u;
        if(schedule[frame])
            native::GpuPcmFrictionAnchorFixture::
                verify_early_pcm_numerical_materials(gpu);
        else
            native::GpuPcmFrictionAnchorFixture::
                verify_cpu_dy_omits_device_materials(gpu);
        require(producer->dy_distance_dispatch_count()==gpu_dispatches &&
                (!schedule[frame] ||
                 producer->dy_pcm_device_contact_rows()>0u),
            "CPU/GPU Dy selection lost numerical ownership or GPU PCM input");
        require(cpu.contacts().size()==gpu.contacts().size() &&
                cpu.solved_normal_impulses().size()==
                    gpu.solved_normal_impulses().size() &&
                cpu.contact_events().size()==gpu.contact_events().size(),
            "Switching Dy execution changed Sc contact publication");
        for(std::size_t i=0u;i<a.size();++i)
            test::compound_compare_state(
                gpu.body_state(b[i]),cpu.body_state(a[i]),0.03f,
                "GPU SAP/PCM and switched CPU/GPU Dy diverged");
    }
    // A rejected CPU Dy frame must roll back the same GPU SAP/PCM
    // transaction before numerical execution returns to the device.
    // The kinematic target velocity is prepared while PCM runs; rejecting
    // this epoch must restore its previous velocity and retain the target.
    const auto ck=cpu.add_dynamic_box(
        {0.25f,0.25f,0.25f},{40.f,5.f,0.f},1.f);
    const auto gk=gpu.add_dynamic_box(
        {0.25f,0.25f,0.25f},{40.f,5.f,0.f},1.f);
    cpu.set_kinematic(ck,true);
    gpu.set_kinematic(gk,true);
    const Quat identity{0.f,0.f,0.f,1.f};
    cpu.set_kinematic_target(ck,{41.f,5.f,0.f},identity);
    gpu.set_kinematic_target(gk,{41.f,5.f,0.f},identity);
    const auto prior_kinematic=gpu.body_state(gk);
    gpu.set_gpu_dy_enabled(false);
    const auto published=gpu.body_state(b[2]);
    const auto frame=gpu.frame_index();
    const auto solved=gpu.solved_result_frame();
    const auto prior_contacts=gpu.contacts().size();
    const float extreme=std::numeric_limits<float>::max()*0.75f;
    gpu.set_angular_velocity(b[2],{extreme,0.f,0.f});
    gpu.add_spatial_velocity_mod(
        b[2],{extreme,0.f,0.f},ForceMode::VelocityChange,true);
    bool rejected=false;
    try {gpu.step(1.f/120.f);}
    catch(const std::overflow_error&) {rejected=true;}
    require(rejected && gpu.frame_index()==frame &&
            gpu.solved_result_frame()==solved &&
            gpu.contacts().size()==prior_contacts &&
            producer->dy_distance_dispatch_count()==gpu_dispatches &&
            gpu.body_state(b[2]).position.x==published.position.x &&
            gpu.body_state(gk).position.x==prior_kinematic.position.x &&
            gpu.body_state(gk).velocity.x==prior_kinematic.velocity.x,
        "Rejected CPU Dy frame corrupted GPU contact or numerical lifetime");
    native::GpuPcmFrictionAnchorFixture::verify_active_reverse_indices(gpu);
    gpu.clear_spatial_velocity_mod(
        b[2],ForceMode::VelocityChange,true);
    gpu.set_angular_velocity(b[2],published.angular_velocity);
    gpu.set_gpu_dy_enabled(true);
    cpu.step(1.f/120.f);
    gpu.step(1.f/120.f);
    native::GpuPcmFrictionAnchorFixture::verify_active_reverse_indices(gpu);
    require(producer->dy_distance_dispatch_count()==gpu_dispatches+1u &&
            cpu.contacts().size()==gpu.contacts().size() &&
            cpu.contact_events().size()==gpu.contact_events().size(),
        "CPU Dy rollback prevented subsequent GPU PCM/Dy execution");
    test::compound_compare_state(
        gpu.body_state(gk),cpu.body_state(ck),0.03f,
        "Kinematic velocity preintegration did not survive retry");
    for(std::size_t i=0u;i<a.size();++i)
        test::compound_compare_state(
            gpu.body_state(b[i]),cpu.body_state(a[i]),0.03f,
            "Recovered GPU Dy frame diverged after CPU Dy rollback");
}
 
// Explicit diagnostic plane Gu combines with device box PCM inside
// one Dy task. Default GPU plane PCM is verified separately; the
// diagnostic selection preserves CPU-origin Gu upload coverage.
void verify_mixed_gu_pcm_gpu_dy_solver(
    fyzz::compute::Backend backend,const char* sap,
    const char* pcm,const char* dy_shader,
    bool device_admission=false,bool with_joint=false) {
    using namespace fyzz;
    const auto shaders=load_native_gpu_dy_shaders(backend,dy_shader);
    for(const bool plane_first:{true,false}) {
        auto shader=shaders;
        native::Scene cpu,gpu;
        cpu.set_enhanced_determinism(!device_admission);
        gpu.set_enhanced_determinism(!device_admission);
        // Retain a real CPU Gu producer for the mixed-input regression.
        cpu.set_pcm_plane_box(false);
        gpu.set_pcm_plane_box(false);
        auto owner=std::make_unique<
            physx_gpu::SourceScOwnedGpuBroadphaseNative>(
                backend,load_native_gpu_sap_shaders(backend,sap),
                128u,128u,std::nullopt,
                load_native_gpu_pcm_shaders(backend,pcm),std::move(shader));
        auto* producer=owner.get();
        gpu.set_gpu_broadphase(std::move(owner));
        gpu.set_gpu_dy_device_admission_enabled(device_admission);
        std::array<BodyId,2> moving_cpu{},moving_gpu{};
        BodyId floor_cpu{},floor_gpu{},pcm_static_cpu{},pcm_static_gpu{};
        // A non-touching source candidate precedes both responding
        // managers, so the device ordinal differs from the Gu index.
        if(device_admission && !plane_first) {
            const Vec3 center{80.f,1.f,0.f};
            const Vec3 other{81.08f,2.08f,0.f};
            const Quat rotation{0.f,0.f,0.382683432f,0.923879533f};
            cpu.add_dynamic_box({0.5f,0.5f,0.5f},center,1.f);
            gpu.add_dynamic_box({0.5f,0.5f,0.5f},center,1.f);
            const auto cpu_shape=cpu.add_static_box(
                {0.5f,0.5f,0.5f},other);
            const auto gpu_shape=gpu.add_static_box(
                {0.5f,0.5f,0.5f},other);
            cpu.set_pose(cpu_shape,other,rotation);
            gpu.set_pose(gpu_shape,other,rotation);
        }
        const auto add_plane_contact=[&] {
            floor_cpu=cpu.add_static_floor(0.f);
            floor_gpu=gpu.add_static_floor(0.f);
            moving_cpu[0]=cpu.add_dynamic_box(
                {0.5f,0.5f,0.5f},{0.f,0.43f,0.f},1.f);
            moving_gpu[0]=gpu.add_dynamic_box(
                {0.5f,0.5f,0.5f},{0.f,0.43f,0.f},1.f);
        };
        const auto add_pcm_contact=[&] {
            pcm_static_cpu=cpu.add_static_box(
                {0.5f,0.5f,0.5f},{5.f,10.f,0.f});
            pcm_static_gpu=gpu.add_static_box(
                {0.5f,0.5f,0.5f},{5.f,10.f,0.f});
            moving_cpu[1]=cpu.add_dynamic_box(
                {0.5f,0.5f,0.5f},{5.f,10.84f,0.f},1.f);
            moving_gpu[1]=gpu.add_dynamic_box(
                {0.5f,0.5f,0.5f},{5.f,10.84f,0.f},1.f);
        };
        if(plane_first) {
            add_plane_contact();
            add_pcm_contact();
        } else {
            add_pcm_contact();
            add_plane_contact();
        }
        // Plane candidates are speculative even without physical touch.
        // The untouched floor must not acquire a pre-witness actor input.
        cpu.add_static_floor(-100.f);
        const auto unused_floor_gpu=gpu.add_static_floor(-100.f);
        if(with_joint) {
            cpu.create_center_distance_constraint(
                pcm_static_cpu,moving_cpu[1],0.84f);
            gpu.create_center_distance_constraint(
                pcm_static_gpu,moving_gpu[1],0.84f);
        }
        // A speculative GPU PCM pair with no physical touch reserves
        // no published Gu rows, even when mixed legacy Gu generation
        // runs after a different GPU pair in source order.
        const Vec3 empty_center{60.f,1.f,0.f};
        const Vec3 empty_fixed{61.08f,2.08f,0.f};
        const Quat empty_rotation{
            0.f,0.f,0.382683432f,0.923879533f};
        const auto empty_cpu=cpu.add_dynamic_box(
            {0.5f,0.5f,0.5f},empty_center,1.f);
        const auto empty_gpu=gpu.add_dynamic_box(
            {0.5f,0.5f,0.5f},empty_center,1.f);
        const auto fixed_empty_cpu=cpu.add_static_box(
            {0.5f,0.5f,0.5f},empty_fixed);
        const auto fixed_empty_gpu=gpu.add_static_box(
            {0.5f,0.5f,0.5f},empty_fixed);
        cpu.set_pose(fixed_empty_cpu,empty_fixed,empty_rotation);
        gpu.set_pose(fixed_empty_gpu,empty_fixed,empty_rotation);
        RigidBodyDynamics free_dynamics{};
        free_dynamics.gravity_enabled=false;
        cpu.set_dynamics(empty_cpu,free_dynamics);
        gpu.set_dynamics(empty_gpu,free_dynamics);
        constexpr float dt=1.f/120.f;
        bool reused_sparse_pcm=false;
        for(std::uint32_t frame=0;frame<4u;++frame) {
            if(with_joint && frame==2u) {
                const Vec3 edited{5.02f,10.f,0.f};
                native::GpuPcmFrictionAnchorFixture::move_with_local_friction_invalidation(
                    cpu,pcm_static_cpu,edited,{pcm_static_cpu,moving_cpu[1]},
                    {floor_cpu,moving_cpu[0]});
                native::GpuPcmFrictionAnchorFixture::move_with_local_friction_invalidation(
                    gpu,pcm_static_gpu,edited,{pcm_static_gpu,moving_gpu[1]},
                    {floor_gpu,moving_gpu[0]});
            }
            cpu.step(dt);
            gpu.step(dt);
            reused_sparse_pcm|=native::GpuPcmFrictionAnchorFixture::pcm_route_visits(gpu)==0u &&
                native::GpuPcmFrictionAnchorFixture::skipped_pcm_preps(gpu)>0u &&
                producer->dy_launch_stats().sc_pcm_preps;
            native::GpuPcmFrictionAnchorFixture::
                verify_pre_witness_immovable_sources(gpu);
            const native::Pair unused_pair{moving_gpu[0],unused_floor_gpu};
            require(gpu.contact_edge_index(unused_pair)!=0xffffffffu,
                "Unused Gu floor is not a speculative Sc candidate");
            require(!gpu.contact_edge_connected(unused_pair),
                "Unused Gu floor unexpectedly published physical contact");
            require(!native::GpuPcmFrictionAnchorFixture::
                        actor_has_selected_source(gpu,unused_floor_gpu),
                "Non-touching CPU Gu candidate staged an immovable actor");
            if(with_joint) {
                const auto transferred=(frame==0u || frame==2u)
                    ?sizeof(native::GpuDyJointInput):0u;
                const auto schedule=producer->dy_launch_stats();
                require(schedule.prewitness_joint_source_upload_bytes==
                            transferred &&
                        schedule.device_joint_metadata_upload_bytes==
                            transferred,
                    "Authored joint source was re-uploaded after SAP admission");
            }
            native::GpuPcmFrictionAnchorFixture::
                verify_pcm_contact_arena(gpu);
            native::GpuPcmFrictionAnchorFixture::
                verify_pcm_candidate_ownership(gpu);
            native::GpuPcmFrictionAnchorFixture::
                verify_early_pcm_numerical_materials(gpu);
            if(device_admission) {
                if(frame==0u)
                    require(native::GpuPcmFrictionAnchorFixture::
                            has_early_device_admission(gpu) &&
                            native::GpuPcmFrictionAnchorFixture::
                                has_prewitness_solve(gpu) &&
                            producer->dy_launch_stats().host_descriptor_inputs==0u &&
                            producer->dy_launch_stats().sc_pcm_preps &&
                            producer->dy_launch_stats().sc_pcm_capacity &&
                            producer->dy_launch_stats().fused_pcm_source_visits==0u,
                        "Mixed CPU Gu/PCM numerical execution rebuilt PCM source records");
                if(native::GpuPcmFrictionAnchorFixture::
                        has_early_device_admission(gpu))
                    native::GpuPcmFrictionAnchorFixture::
                        verify_pre_witness_device_admission(gpu);
                else
                    native::GpuPcmFrictionAnchorFixture::
                        verify_device_partition_source(gpu);
                native::GpuPcmFrictionAnchorFixture::
                    verify_device_admitted_contact_sources(gpu);
                if(with_joint) {
                    const auto contact_bits=
                        producer->gpu_dy_admitted_contact_sources();
                    std::size_t contacts=0u;
                    for(const auto bits:contact_bits)
                        contacts+=std::popcount(bits);
                    require(producer->dy_launch_stats().
                                device_admitted_descriptors==contacts+1u,
                        "Mixed CPU Gu/PCM admission lost its joint response");
                }
            }
            if(device_admission && !plane_first && frame==0u) {
                bool shifted=false;
                for(std::size_t i=0u;i<gpu.contacts().size();++i) {
                    const auto& manager=gpu.contacts()[i];
                    shifted |= manager.candidate_ordinal!=i;
                    require(manager.candidate_ordinal<gpu.pairs().size() &&
                            gpu.pairs()[manager.candidate_ordinal]==manager.pair,
                        "Resident contact source lost its pre-PCM pair ordinal");
                }
                require(shifted,
                    "Device admission did not exercise sparse contact candidates");
            }
            if(frame==0u)
                require(producer->pcm_early_gu_touch_bytes()>=
                            sizeof(native::GpuGuTouchRecord),
                    "CPU Gu touch journal waited for Sc PCM witness");
            if(frame>0u)
                require(producer->last_frame().device_cached_box_count>0u,
                    "Mixed Gu/PCM Dy body still uploaded its solved Sc pose");
            require(producer->dy_distance_dispatch_count()==frame+1u &&
                    producer->dy_pcm_device_contact_rows()>0u &&
                    producer->dy_cpu_gu_geometry_bytes()>=
                        sizeof(native::GpuDyGuContactInput) &&
                    producer->dy_upload_span_count()==1u &&
                    producer->dy_launch_stats().device_island_indirect_dispatches==
                        (device_admission && !producer->dy_launch_stats().device_packed_only?1u:0u) &&
                    (!producer->dy_launch_stats().device_packed_only ||
                     producer->dy_launch_stats().device_packed_indirect_dispatches==1u) &&
                    producer->dy_launch_stats().device_task_readback_bytes==0u &&
                    (device_admission
                        ?producer->dy_launch_stats().device_admitted_tasks>=2u &&
                         producer->dy_launch_stats().device_admitted_descriptors>=2u
                        :producer->dy_launch_stats().device_admitted_tasks==0u),
                "Mixed source Gu and PCM rows did not enter selected Dy tasks");
            native::GpuPcmFrictionAnchorFixture::verify_device_contact_order(
                gpu,true,true);
            const auto expected_cpu_anchors=
                native::GpuPcmFrictionAnchorFixture::cpu_gu_anchor_bytes(gpu);
            require(expected_cpu_anchors>0u &&
                    producer->dy_friction_anchor_upload_bytes()==
                        expected_cpu_anchors &&
                    expected_cpu_anchors<
                        producer->dy_friction_prepared_rows()*
                            sizeof(native::GpuDyFrictionAnchorInput)/2u,
                "Mixed Dy source upload still includes resident PCM anchors");
            require(producer->dy_friction_writeback_bytes()*2u==
                        producer->dy_friction_prepared_rows()*sizeof(native::GpuDyFrictionAnchorResult),
                "Mixed source Gu/PCM Dy returned tangent rows instead of anchors");
            native::GpuPcmFrictionAnchorFixture::verify(cpu,gpu);
            const auto source_count=native::GpuPcmFrictionAnchorFixture::
                expected_mixed_contact_source_count(gpu);
            const auto compact_count=native::GpuPcmFrictionAnchorFixture::
                numerical_prep_sizes(gpu)[0];
            const auto stats=producer->dy_launch_stats();
            const auto actual_count=compact_count+(stats.sc_pcm_preps?
                native::GpuPcmFrictionAnchorFixture::pcm_refresh_count(gpu):0u);
            const auto expected_bytes=native::GpuPcmFrictionAnchorFixture::
                compact_contact_source_bytes(gpu);
            if(stats.sc_pcm_preps) {
                require(actual_count<gpu.pairs().size() &&
                        stats.device_manager_storage_bytes==
                            actual_count*sizeof(native::GpuDyContactManifold),
                        "Resident Dy manager storage includes unreserved candidates");
                if(device_admission)
                    require(stats.device_manager_seed_bytes==
                        compact_count*sizeof(native::GpuDyContactManifold),
                        "Mixed Dy uploaded redundant manager indices");
            }
            const auto packed_bytes=native::GpuPcmFrictionAnchorFixture::
                packed_contact_prep_count(gpu,stats.sc_pcm_preps)*
                    sizeof(physx_gpu::SourceDyPackedContactPrepNative);
            const auto expected_saving=
                std::int64_t(source_count*sizeof(native::GpuDyContactPrepPair))-
                std::int64_t(packed_bytes)-
                std::int64_t(physx_gpu::source_dy_contact_frame_bytes)-
                std::int64_t(stats.contact_material_bytes)-
                std::int64_t(stats.retained_friction_source_bytes);
            if(actual_count!=source_count ||
               stats.host_contact_source_bytes!=expected_bytes ||
               stats.contact_prep_upload_bytes+stats.retained_contact_prep_bytes!=packed_bytes ||
               producer->dy_contact_prep_upload_saving()!=expected_saving ||
               stats.resident_immovable_contact_bodies!=source_count ||
               stats.inline_contact_body_bytes!=0u)
                throw std::runtime_error(
                    "Mixed Gu/PCM numerical source accounting"
                    " plane_first="+std::to_string(plane_first)+
                    " joint="+std::to_string(with_joint)+
                    " frame="+std::to_string(frame)+
                    " sources="+std::to_string(actual_count)+
                    "/"+std::to_string(source_count)+
                    " source_bytes="+std::to_string(stats.host_contact_source_bytes)+
                    "/"+std::to_string(expected_bytes)+
                    " saving="+std::to_string(producer->dy_contact_prep_upload_saving())+
                    "/"+std::to_string(expected_saving)+
                    " immovable_refs="+std::to_string(stats.resident_immovable_contact_bodies)+
                    " inline_bytes="+std::to_string(stats.inline_contact_body_bytes));
            require(cpu.contacts().size()==gpu.contacts().size() &&
                    cpu.solved_normal_impulses().size()==
                        gpu.solved_normal_impulses().size() &&
                    cpu.solved_friction_patches().size()==
                        gpu.solved_friction_patches().size(),
                "Mixed source Gu/PCM managers lost Sc solver row identity");
            bool saw_plane=false,saw_pcm=false;
            for(const auto& m:gpu.contacts()) {
                saw_plane |= m.pcm_result_index==
                    std::numeric_limits<std::uint32_t>::max() && m.count>0u;
                saw_pcm |= m.pcm_result_index!=
                    std::numeric_limits<std::uint32_t>::max() && m.count>0u;
            }
            require(saw_plane && saw_pcm &&
                    gpu.pairs().size()==cpu.pairs().size() &&
                    gpu.contact_edge_index({empty_gpu,fixed_empty_gpu})!=
                        0xffffffffu &&
                    !gpu.contact_edge_connected({empty_gpu,fixed_empty_gpu}) &&
                    !cpu.contact_edge_connected({empty_cpu,fixed_empty_cpu}),
                "Mixed Gu/PCM lost its separated speculative candidate");
            std::size_t contact_end=0u;
            for(const auto& manager:gpu.contacts()) {
                require(manager.contact_offset==contact_end,
                    "Mixed Gu/PCM publication left reserved witness gaps");
                contact_end+=manager.count;
            }
            require(std::is_sorted(gpu.found_contacts().begin(),
                                   gpu.found_contacts().end()) &&
                    std::is_sorted(gpu.lost_contacts().begin(),
                                   gpu.lost_contacts().end()),
                "Mixed Gu/PCM physical touch events lost source pair order");
            // Both producers publish to the same persistent device Gu
            // history. CPU-only plane contacts must not disappear from
            // the GPU accurate graph just because they lack a PCM slot.
            for(const auto& manager:gpu.contacts()) {
                if(manager.pcm_result_index!=0xffffffffu || !manager.count)
                    continue;
                const auto touch=physx_gpu::SourceScDeviceIslandFixture::
                    touch(*producer,manager.edge_handle);
                require(manager.count<=255u &&
                        touch[0]==(0x20001u|
                            (static_cast<std::uint32_t>(manager.count)<<8u)) &&
                        touch[1]==physx_gpu::SourceScDeviceIslandFixture::
                            producer_stamp(*producer,frame>0u?1u:0u),
                    "CPU Gu contact extent was not journaled to the shared GPU EdgeIndex");
            }
            for(std::size_t i=0;i<cpu.solved_normal_impulses().size();++i) {
                const auto expected=cpu.solved_normal_impulses()[i];
                const auto actual=gpu.solved_normal_impulses()[i];
                if(std::fabs(expected-actual)>=0.08) {
                    const auto admission=producer->dy_launch_stats();
                    throw std::runtime_error(
                        "Mixed CPU Gu/GPU PCM normal impulse lost source ordinal"
                        " plane_first="+std::to_string(plane_first)+
                        " frame="+std::to_string(frame)+
                        " index="+std::to_string(i)+
                        " cpu="+std::to_string(expected)+
                        " gpu="+std::to_string(actual)+
                        " task_count="+std::to_string(admission.device_admitted_tasks)+
                        " body_count="+std::to_string(admission.device_admitted_bodies)+
                        " response_count="+std::to_string(admission.device_admitted_descriptors)+
                        " source_count="+std::to_string(admission.device_colored_descriptors)+
                        " resident_contacts="+physx_gpu::SourceScDeviceIslandFixture::
                            contact_records(*producer)+
                        native::GpuPcmFrictionAnchorFixture::
                            describe_dy_force_ownership(gpu)+
                        [&] {
                            std::string values=" expected=";
                            for(const auto force:cpu.solved_normal_impulses())
                                values+=" "+std::to_string(force);
                            values+=" actual=";
                            for(const auto force:gpu.solved_normal_impulses())
                                values+=" "+std::to_string(force);
                            return values;
                        }()+
                        [&]{
                            std::string state;
                            for(const auto& manager:gpu.contacts()) {
                                const auto touch=physx_gpu::SourceScDeviceIslandFixture::
                                    touch(*producer,manager.edge_handle);
                                state+=" [edge="+std::to_string(manager.edge_handle)+
                                    " pcm="+std::to_string(
                                        manager.pcm_result_index!=0xffffffffu)+
                                    " rows="+std::to_string(manager.friction_patch_count)+
                                    " touch="+std::to_string(touch[0])+
                                    "/"+std::to_string(touch[1])+"]";
                            }
                            return state;
                        }());
                }
            }
            for(std::size_t i=0;i<cpu.solved_friction_patches().size();++i) {
                const auto& a=cpu.solved_friction_patches()[i];
                const auto& b=gpu.solved_friction_patches()[i];
                require(a.anchor_count==b.anchor_count && a.broken==b.broken,
                    "Mixed contact friction patch lost source correlation");
                for(std::size_t k=0;k<a.anchor_count;++k)
                    require(std::fabs(a.anchor_impulses[k].x-
                                      b.anchor_impulses[k].x)<0.08 &&
                            std::fabs(a.anchor_impulses[k].y-
                                      b.anchor_impulses[k].y)<0.08,
                        "Mixed source GPU friction impulse diverged from CPU Dy");
            }
            for(std::size_t i=0;i<moving_cpu.size();++i) {
                const auto a=cpu.body_state(moving_cpu[i]);
                const auto b=gpu.body_state(moving_gpu[i]);
                require(std::fabs(a.position.y-b.position.y)<0.02f &&
                        std::fabs(a.velocity.y-b.velocity.y)<0.02f,
                    "Mixed source Gu/PCM GPU Dy motion diverged from CPU");
            }
        }
        if(device_admission && !with_joint)
            require(reused_sparse_pcm,"Mixed Gu contact invalidated the sparse PCM reservation");
        // Lost and regained CPU Gu contacts must reach the resident
        // EdgeIndex journal before Sc consumes unrelated GPU witnesses.
        // Both source orders use the same producer and rollback contract.
        for(const auto [height,touching]:
            std::array<std::pair<float,bool>,2>{{{5.f,false},{0.43f,true}}}) {
            cpu.set_position(moving_cpu[0],{0.f,height,0.f});
            gpu.set_position(moving_gpu[0],{0.f,height,0.f});
            cpu.step(dt);
            gpu.step(dt);
            require(producer->pcm_early_gu_touch_bytes()>=
                        sizeof(native::GpuGuTouchRecord) &&
                    cpu.contact_edge_connected({floor_cpu,moving_cpu[0]})==
                        touching &&
                    gpu.contact_edge_connected({floor_gpu,moving_gpu[0]})==
                        touching,
                "Mixed CPU Gu loss/recontact waited for GPU PCM publication");
        }
        if(!plane_first) {
            // Reject after mixed PCM and Gu have prepared their shared
            // contact arena, then retry from the committed Sc epoch.
            gpu.set_gpu_dy_enabled(false);
            const auto before=gpu.body_state(empty_gpu);
            const auto previous_frame=gpu.frame_index();
            const auto previous_contacts=gpu.contacts().size();
            const auto previous_dispatches=producer->dy_distance_dispatch_count();
            const float extreme=std::numeric_limits<float>::max()*0.75f;
            gpu.set_angular_velocity(empty_gpu,{extreme,0.f,0.f});
            gpu.add_spatial_velocity_mod(
                empty_gpu,{extreme,0.f,0.f},ForceMode::VelocityChange,true);
            bool rejected=false;
            try {gpu.step(dt);}
            catch(const std::overflow_error&) {rejected=true;}
            require(rejected && gpu.frame_index()==previous_frame &&
                    gpu.contacts().size()==previous_contacts &&
                    producer->dy_distance_dispatch_count()==previous_dispatches &&
                    gpu.body_state(empty_gpu).position.x==before.position.x,
                "Mixed PCM/Gu rejected frame published incomplete contact state");
            native::GpuPcmFrictionAnchorFixture::verify_active_reverse_indices(gpu);
            gpu.clear_spatial_velocity_mod(
                empty_gpu,ForceMode::VelocityChange,true);
            gpu.set_angular_velocity(empty_gpu,before.angular_velocity);
            gpu.set_gpu_dy_enabled(true);
            cpu.step(dt);
            gpu.step(dt);
            require(producer->dy_distance_dispatch_count()==
                        previous_dispatches+1u &&
                    cpu.contacts().size()==gpu.contacts().size() &&
                    cpu.pairs().size()==gpu.pairs().size(),
                "Mixed PCM/Gu rollback lost a subsequent numerical epoch");
            for(std::size_t i=0u;i<moving_cpu.size();++i)
                test::compound_compare_state(
                    gpu.body_state(moving_gpu[i]),
                    cpu.body_state(moving_cpu[i]),0.04f,
                    "Mixed PCM/Gu retry diverged after rejected publication");
            test::compound_compare_state(
                gpu.body_state(empty_gpu),cpu.body_state(empty_cpu),0.04f,
                "Mixed PCM/Gu rollback retained rejected free-body motion");
        }
        // The plane has no finite GPU handle. Its simulation-flag and
        // actor retirement must still retire the same Sc contact edge
        // without changing the independent GPU PCM box manager.
        const auto has_pair=[](auto pairs,native::Pair pair) {
            return std::find(pairs.begin(),pairs.end(),pair)!=pairs.end();
        };
        const native::Pair plane_pair_cpu{
            std::min(floor_cpu,moving_cpu[0]),
            std::max(floor_cpu,moving_cpu[0])};
        const native::Pair plane_pair_gpu{
            std::min(floor_gpu,moving_gpu[0]),
            std::max(floor_gpu,moving_gpu[0])};
        const native::Pair pcm_pair_cpu{
            std::min(pcm_static_cpu,moving_cpu[1]),
            std::max(pcm_static_cpu,moving_cpu[1])};
        const native::Pair pcm_pair_gpu{
            std::min(pcm_static_gpu,moving_gpu[1]),
            std::max(pcm_static_gpu,moving_gpu[1])};
        // Finite GPU lost/found deltas must preserve the independent
        // plane contact edge without rebuilding its candidate product.
        const auto saved_cpu=cpu.body_state(moving_cpu[1]);
        const auto saved_gpu=gpu.body_state(moving_gpu[1]);
        cpu.set_position(moving_cpu[1],
            {30.f,saved_cpu.position.y,saved_cpu.position.z});
        gpu.set_position(moving_gpu[1],
            {30.f,saved_gpu.position.y,saved_gpu.position.z});
        cpu.advance_collision();
        gpu.advance_collision();
        require(has_pair(cpu.pairs(),plane_pair_cpu) &&
                has_pair(gpu.pairs(),plane_pair_gpu) &&
                !has_pair(cpu.pairs(),pcm_pair_cpu) &&
                !has_pair(gpu.pairs(),pcm_pair_gpu),
            "Finite lost report modified an independent Sc plane contact");
        cpu.set_position(moving_cpu[1],saved_cpu.position);
        gpu.set_position(moving_gpu[1],saved_gpu.position);
        cpu.advance_collision();
        gpu.advance_collision();
        require(has_pair(cpu.pairs(),plane_pair_cpu) &&
                has_pair(gpu.pairs(),plane_pair_gpu) &&
                has_pair(cpu.pairs(),pcm_pair_cpu) &&
                has_pair(gpu.pairs(),pcm_pair_gpu),
            "Finite found report failed to preserve Sc plane membership");
        cpu.set_shape_simulation_enabled(floor_cpu,false);
        gpu.set_shape_simulation_enabled(floor_gpu,false);
        cpu.advance_collision();
        gpu.advance_collision();
        require(!has_pair(cpu.pairs(),plane_pair_cpu) &&
                !has_pair(gpu.pairs(),plane_pair_gpu) &&
                has_pair(cpu.pairs(),pcm_pair_cpu) &&
                has_pair(gpu.pairs(),pcm_pair_gpu) &&
                cpu.contacts().size()==gpu.contacts().size(),
            "Disabling a Sc plane modified finite GPU contact membership");
        cpu.set_shape_simulation_enabled(floor_cpu,true);
        gpu.set_shape_simulation_enabled(floor_gpu,true);
        cpu.advance_collision();
        gpu.advance_collision();
        require(has_pair(cpu.pairs(),plane_pair_cpu) &&
                has_pair(gpu.pairs(),plane_pair_gpu) &&
                has_pair(cpu.pairs(),pcm_pair_cpu) &&
                has_pair(gpu.pairs(),pcm_pair_gpu),
            "Reenabling a Sc plane modified finite GPU contact membership");
        // The source rigid group transition refilters the original
        // finite BP registry and the independent plane candidate set.
        cpu.set_kinematic(moving_cpu[0],true);
        gpu.set_kinematic(moving_gpu[0],true);
        cpu.advance_collision();
        gpu.advance_collision();
        require(!has_pair(cpu.pairs(),plane_pair_cpu) &&
                !has_pair(gpu.pairs(),plane_pair_gpu) &&
                has_pair(cpu.pairs(),pcm_pair_cpu) &&
                has_pair(gpu.pairs(),pcm_pair_gpu),
            "Rigid-to-kinematic Sc refilter retained plane contact");
        cpu.set_kinematic(moving_cpu[0],false);
        gpu.set_kinematic(moving_gpu[0],false);
        cpu.advance_collision();
        gpu.advance_collision();
        require(has_pair(cpu.pairs(),plane_pair_cpu) &&
                has_pair(gpu.pairs(),plane_pair_gpu),
            "Kinematic-to-rigid Sc refilter lost plane admission");
        // A plane admitted after completed GPU frames has its own Sc
        // identity but no finite AABB. Both dynamic actors become
        // candidates, irrespective of actual Gu touch.
        const BodyId other_cpu=cpu.add_static_floor(-20.f);
        const BodyId other_gpu=gpu.add_static_floor(-20.f);
        const native::Pair other_pair_cpu{
            std::min(other_cpu,moving_cpu[1]),
            std::max(other_cpu,moving_cpu[1])};
        const native::Pair other_pair_gpu{
            std::min(other_gpu,moving_gpu[1]),
            std::max(other_gpu,moving_gpu[1])};
        const native::Pair other_first_cpu{
            std::min(other_cpu,moving_cpu[0]),
            std::max(other_cpu,moving_cpu[0])};
        const native::Pair other_first_gpu{
            std::min(other_gpu,moving_gpu[0]),
            std::max(other_gpu,moving_gpu[0])};
        cpu.advance_collision();
        gpu.advance_collision();
        require(has_pair(cpu.pairs(),other_pair_cpu) &&
                has_pair(gpu.pairs(),other_pair_gpu) &&
                has_pair(cpu.pairs(),other_first_cpu) &&
                has_pair(gpu.pairs(),other_first_gpu) &&
                has_pair(cpu.pairs(),plane_pair_cpu) &&
                has_pair(gpu.pairs(),plane_pair_gpu) &&
                has_pair(cpu.pairs(),pcm_pair_cpu) &&
                has_pair(gpu.pairs(),pcm_pair_gpu),
            "Second live Sc plane failed independent candidate admission");
        cpu.remove(other_cpu);
        gpu.remove(other_gpu);
        cpu.advance_collision();
        gpu.advance_collision();
        require(!has_pair(cpu.pairs(),other_pair_cpu) &&
                !has_pair(gpu.pairs(),other_pair_gpu) &&
                !has_pair(cpu.pairs(),other_first_cpu) &&
                !has_pair(gpu.pairs(),other_first_gpu) &&
                has_pair(cpu.pairs(),plane_pair_cpu) &&
                has_pair(gpu.pairs(),plane_pair_gpu),
            "Retiring one Sc plane modified surviving plane membership");
        cpu.remove(floor_cpu);
        gpu.remove(floor_gpu);
        cpu.advance_collision();
        gpu.advance_collision();
        require(!has_pair(cpu.pairs(),plane_pair_cpu) &&
                !has_pair(gpu.pairs(),plane_pair_gpu) &&
                has_pair(cpu.pairs(),pcm_pair_cpu) &&
                has_pair(gpu.pairs(),pcm_pair_gpu),
            "Retiring Sc plane modified surviving finite PCM membership");
    }
}

// The explicitly installed device Dy 1D stage must replace the
// production PGS solve, not merely compute a disconnected fixture result.
void verify_joint_only_device_admission(
    fyzz::compute::Backend backend,const char* sap,
    const char* pcm,const char* dy_shader) {
    using namespace fyzz;
    auto shader=load_native_gpu_dy_shaders(backend,dy_shader);
    native::Scene cpu,gpu;
    auto owner=std::make_unique<
        physx_gpu::SourceScOwnedGpuBroadphaseNative>(
            backend,load_native_gpu_sap_shaders(backend,sap),
            128u,128u,std::nullopt,
            load_native_gpu_pcm_shaders(backend,pcm),std::move(shader));
    auto* producer=owner.get();
    gpu.set_gpu_broadphase(std::move(owner));
    gpu.set_gpu_dy_device_admission_enabled(true);
    std::array<BodyId,6> a{},b{};
    std::array<ConstraintId,3> joints_cpu{},joints_gpu{};
    for(std::size_t i=0u;i<3u;++i) {
        const Vec3 p{float(i)*10.f,3.f,0.f};
        const Vec3 q{p.x+2.f,3.f,0.f};
        a[i*2u]=cpu.add_dynamic_box({0.25f,0.25f,0.25f},p,1.f);
        b[i*2u]=gpu.add_dynamic_box({0.25f,0.25f,0.25f},p,1.f);
        a[i*2u+1u]=cpu.add_dynamic_box({0.25f,0.25f,0.25f},q,1.f);
        b[i*2u+1u]=gpu.add_dynamic_box({0.25f,0.25f,0.25f},q,1.f);
        RigidBodyDynamics dynamics{};
        dynamics.gravity_enabled=false;
        for(const auto id:{a[i*2u],a[i*2u+1u]})
            cpu.set_dynamics(id,dynamics);
        for(const auto id:{b[i*2u],b[i*2u+1u]})
            gpu.set_dynamics(id,dynamics);
        if(i==1u) {
            // A multirow joint changes the following source row offset.
            const Transform anchor_a{{2.f,0.f,0.f},{}};
            const Transform anchor_b{};
            joints_cpu[i]=cpu.create_spherical_constraint(
                a[i*2u],a[i*2u+1u],anchor_a,anchor_b);
            joints_gpu[i]=gpu.create_spherical_constraint(
                b[i*2u],b[i*2u+1u],anchor_a,anchor_b);
        }else {
            joints_cpu[i]=cpu.create_center_distance_constraint(
                a[i*2u],a[i*2u+1u],1.5f);
            joints_gpu[i]=gpu.create_center_distance_constraint(
                b[i*2u],b[i*2u+1u],1.5f);
        }
    }
    constexpr float dt=1.f/120.f;
    for(std::uint32_t frame=0u;frame<5u;++frame) {
        if(frame==2u || frame==4u) {
            const auto index=frame==2u?1u:2u;
            cpu.retire_constraint(joints_cpu[index]);
            gpu.retire_constraint(joints_gpu[index]);
        }
        cpu.step(dt);
        gpu.step(dt);
        if(frame==0u)
            native::GpuPcmFrictionAnchorFixture::
                verify_pre_witness_device_admission(gpu);
        native::GpuPcmFrictionAnchorFixture::verify_resident_joint_rows(gpu);
        const auto responding=frame<2u?3u:frame<4u?2u:1u;
        const bool device_graph=responding>1u;
        const auto stats=producer->dy_launch_stats();
        require(!producer->sc_island_deferred_joint_remap() &&
                !producer->sc_island_deferred_body_remap() &&
                native::GpuPcmFrictionAnchorFixture::
                    has_source_body_order(gpu)==device_graph &&
                producer->sc_island_remap_dispatch_count()==0u,
            "Sc joint numerical admission retained a remap");
        require(native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(gpu)==device_graph &&
                stats.device_task_readback_bytes==0u &&
                stats.host_descriptor_inputs==(device_graph?0u:responding),
            "Joint-only Sc descriptor ownership differs from task admission");
        const auto contact_bits=producer->gpu_dy_admitted_contact_sources();
        require(stats.prewitness_joint_source_upload_bytes==
                    (frame==0u?3u*sizeof(native::GpuDyJointInput):0u) &&
                stats.device_joint_metadata_upload_bytes==
                    stats.prewitness_joint_source_upload_bytes &&
                native::GpuPcmFrictionAnchorFixture::joint_geometry_visits(gpu)==
                    (frame==0u?3u:0u),
            "Joint-only numerical sources were restaged after Sc admission");
        if(frame<4u)
            require(stats.joint_admission_validation_visits==0u &&
                    stats.joint_admission_upload_bytes==
                        (frame==0u || frame==2u
                            ?(responding+1u)*sizeof(std::uint32_t):0u),
                "Joint-only admission residency did not follow source retirement");
        require(cpu.contacts().empty() && gpu.contacts().empty() &&
                producer->pcm_header_join_bytes()==0u &&
                producer->dy_pcm_device_contact_rows()==0u &&
                stats.device_island_indirect_dispatches==(device_graph?1u:0u) &&
                stats.device_admitted_tasks==(device_graph?responding:0u) &&
                stats.device_admitted_descriptors==(device_graph?responding:0u) &&
                stats.device_contact_admission_readback_bytes==0u &&
                contact_bits.empty() &&
                std::all_of(contact_bits.begin(),contact_bits.end(),
                    [](std::uint32_t bits) {return bits==0u;}),
            "Joint-only Sc task ownership disagreed with numerical work");
        for(std::size_t i=0u;i<a.size();++i)
            test::compound_compare_state(
                gpu.body_state(b[i]),cpu.body_state(a[i]),0.003f,
                "Joint-only device admission diverged from CPU PGS");
    }
    cpu.retire_constraint(joints_cpu[0]);
    gpu.retire_constraint(joints_gpu[0]);

    const auto kcpu=cpu.add_dynamic_box(
        {0.25f,0.25f,0.25f},{80.f,3.f,0.f},1.f);
    const auto kgpu=gpu.add_dynamic_box(
        {0.25f,0.25f,0.25f},{80.f,3.f,0.f},1.f);
    cpu.set_kinematic(kcpu,true);
    gpu.set_kinematic(kgpu,true);
    std::array<BodyId,2> followers_cpu{},followers_gpu{};
    for(std::size_t i=0u;i<2u;++i) {
        const Vec3 position{77.f+6.f*float(i),3.f,0.f};
        followers_cpu[i]=cpu.add_dynamic_box(
            {0.25f,0.25f,0.25f},position,1.f);
        followers_gpu[i]=gpu.add_dynamic_box(
            {0.25f,0.25f,0.25f},position,1.f);
        RigidBodyDynamics dynamics{};
        dynamics.gravity_enabled=false;
        cpu.set_dynamics(followers_cpu[i],dynamics);
        gpu.set_dynamics(followers_gpu[i],dynamics);
        if(i==0u) {
            cpu.create_anchored_distance_constraint(
                kcpu,followers_cpu[i],{0.f,0.2f,0.f},{0.f,0.2f,0.f},3.f);
            gpu.create_anchored_distance_constraint(
                kgpu,followers_gpu[i],{0.f,0.2f,0.f},{0.f,0.2f,0.f},3.f);
        }else {
            cpu.create_spherical_constraint(followers_cpu[i],kcpu,
                {{-3.f,0.2f,0.f},{}},{{0.f,0.2f,0.f},{}});
            gpu.create_spherical_constraint(followers_gpu[i],kgpu,
                {{-3.f,0.2f,0.f},{}},{{0.f,0.2f,0.f},{}});
        }
    }
    for(unsigned frame=0u;frame<2u;++frame) {
        const Vec3 target{80.f+0.05f*float(frame+1u),3.f,0.f};
        cpu.set_kinematic_target(kcpu,target,Quat{});
        gpu.set_kinematic_target(kgpu,target,Quat{});
        cpu.step(dt);
        gpu.step(dt);
        native::GpuPcmFrictionAnchorFixture::
            verify_pre_witness_device_admission(gpu);
        native::GpuPcmFrictionAnchorFixture::
            verify_kinematic_joint_source(gpu,kgpu);
        const auto stats=producer->dy_launch_stats();
        require(native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(gpu) &&
                stats.device_task_readback_bytes==0u &&
                stats.device_admitted_tasks==2u &&
                stats.device_admitted_descriptors==2u &&
                stats.device_island_indirect_dispatches==1u &&
                !producer->sc_island_deferred_body_remap() &&
                !producer->sc_island_deferred_joint_remap() &&
                gpu.accurate_island_id(followers_gpu[0])!=
                    gpu.accurate_island_id(followers_gpu[1]),
            "Shared kinematic endpoint merged independent responding tasks");
        require(stats.prewitness_joint_source_upload_bytes==
                    (frame==0u?2u*sizeof(native::GpuDyJointInput):0u) &&
                stats.device_joint_metadata_reuses==(frame==0u?0u:2u) &&
                stats.joint_admission_validation_visits==0u &&
                stats.joint_admission_upload_bytes==
                    (frame==0u?3u*sizeof(std::uint32_t):0u) &&
                native::GpuPcmFrictionAnchorFixture::prepared_joint_geometry(gpu)==
                    (frame==0u?2u:0u),
            "Moving kinematic actor restaged unchanged joint geometry");
        for(std::size_t i=0u;i<2u;++i)
            test::compound_compare_state(
                gpu.body_state(followers_gpu[i]),
                cpu.body_state(followers_cpu[i]),0.003f,
                "Shared kinematic joint motion diverged from CPU PGS");
    }

    // Independent PCM and free motion share the early joint submission.
    cpu.add_static_box({0.5f,0.5f,0.5f},{100.f,0.f,0.f});
    gpu.add_static_box({0.5f,0.5f,0.5f},{100.f,0.f,0.f});
    cpu.add_static_box({0.5f,0.5f,0.5f},{110.f,0.f,0.f});
    gpu.add_static_box({0.5f,0.5f,0.5f},{110.f,0.f,0.f});
    const auto contact_cpu=cpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{100.f,0.83f,0.f},1.f);
    const auto contact_gpu=gpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},{100.f,0.83f,0.f},1.f);
    const auto free_cpu=cpu.add_dynamic_box(
        {0.25f,0.25f,0.25f},{110.f,3.f,0.f},1.f);
    const auto free_gpu=gpu.add_dynamic_box(
        {0.25f,0.25f,0.25f},{110.f,3.f,0.f},1.f);
    for(unsigned frame=0u;frame<5u;++frame) {
        const Vec3 target{80.15f+0.05f*float(frame),3.f,0.f};
        if(frame==3u) {
            cpu.set_velocity(free_cpu,{0.5f,0.f,0.f});
            gpu.set_velocity(free_gpu,{0.5f,0.f,0.f});
        }
        const float half_angle=0.005f*float(frame+1u);
        const Quat orientation{0.f,0.f,std::sin(half_angle),std::cos(half_angle)};
        cpu.set_kinematic_target(kcpu,target,orientation);
        gpu.set_kinematic_target(kgpu,target,orientation);
        cpu.step(dt);
        gpu.step(dt);
        native::GpuPcmFrictionAnchorFixture::
            verify_pre_witness_device_admission(gpu);
        const auto stats=producer->dy_launch_stats();
        require(native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(gpu) &&
                stats.device_admitted_tasks==3u &&
                stats.device_admitted_bodies==3u &&
                stats.device_admitted_descriptors==3u &&
                stats.host_descriptor_inputs==0u &&
                stats.device_task_readback_bytes==0u &&
                gpu.contacts().size()==1u && cpu.contacts().size()==1u &&
                gpu.accurate_island_id(followers_gpu[0])!=
                    gpu.accurate_island_id(followers_gpu[1]),
            "Mixed PCM and kinematic joints lost early numerical admission");
        native::GpuPcmFrictionAnchorFixture::verify_compact_body_results(gpu,stats);
        if(frame>=2u) {
            require(stats.motion_report_readback_bytes==0u,
                "Unconditional device motion reserved a conditional report");
            require(native::GpuPcmFrictionAnchorFixture::reused_activity(gpu) &&
                    stats.integration_admission_visits==(frame==2u?0u:1u) &&
                    stats.retained_integration_prefix_records==(frame==2u?10u:9u),
                "Kinematic motion forced a dynamic integration rebuild");
        }
        if(frame==3u)
            require(native::GpuPcmFrictionAnchorFixture::only_actor_edits(gpu,{free_gpu}),
                "Free-flight edit beside a kinematic joint lost sparse ownership");
        for(std::size_t i=0u;i<2u;++i)
            test::compound_compare_state(
                gpu.body_state(followers_gpu[i]),
                cpu.body_state(followers_cpu[i]),0.003f,
                "Early moving kinematic joint diverged from CPU PGS");
        test::compound_compare_state(
            gpu.body_state(kgpu),cpu.body_state(kcpu),0.003f,
            "Early Dy changed the authored kinematic target");
        test::compound_compare_state(
            gpu.body_state(contact_gpu),cpu.body_state(contact_cpu),0.04f,
            "Early kinematic joint admission changed PCM contact motion");
        test::compound_compare_state(
            gpu.body_state(free_gpu),cpu.body_state(free_cpu),0.003f,
            "Kinematic endpoint displaced an independent integration ordinal");
    }
    // SAP membership changes must not disturb actor-local joint endpoints.
    for(unsigned frame=0u;frame<2u;++frame) {
        const Vec3 position{110.f,frame==0u?0.65f:3.f,0.f};
        cpu.set_pose(free_cpu,position,Quat{});
        gpu.set_pose(free_gpu,position,Quat{});
        cpu.set_velocity(free_cpu,{});
        gpu.set_velocity(free_gpu,{});
        const Vec3 target{80.4f+0.05f*float(frame),3.f,0.f};
        cpu.set_kinematic_target(kcpu,target,Quat{});
        gpu.set_kinematic_target(kgpu,target,Quat{});
        cpu.step(dt);
        gpu.step(dt);
        const auto stats=producer->dy_launch_stats();
        require(native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(gpu) &&
                stats.device_admitted_bodies==(frame==0u?4u:3u) &&
                native::GpuPcmFrictionAnchorFixture::prepared_joint_admission(gpu)==0u &&
                stats.joint_admission_validation_visits==0u &&
                stats.joint_admission_upload_bytes==0u &&
                stats.retained_integration_prefix_records>=3u,
            "Unrelated contact membership rebuilt resident joint or actor admission");
        native::GpuPcmFrictionAnchorFixture::verify_kinematic_joint_source(gpu,kgpu);
        for(std::size_t i=0u;i<2u;++i)
            test::compound_compare_state(
                gpu.body_state(followers_gpu[i]),cpu.body_state(followers_cpu[i]),0.003f,
                "Kinematic joint lost its endpoint after a contact roster change");
        test::compound_compare_state(
            gpu.body_state(free_gpu),cpu.body_state(free_cpu),0.04f,
            "Contact roster change altered independent actor motion");
    }
    // Settling publishes zero velocity once; stationary joints retain actor-local
    // motion without staging until an authored pose edit.
    for(unsigned frame=0u;frame<4u;++frame) {
        if(frame==2u) {
            cpu.set_pose(kcpu,{80.55f,3.f,0.f},Quat{});
            gpu.set_pose(kgpu,{80.55f,3.f,0.f},Quat{});
        }
        cpu.step(dt);
        gpu.step(dt);
        using Fixture=native::GpuPcmFrictionAnchorFixture;
        Fixture::verify_kinematic_joint_source(gpu,kgpu);
        require(Fixture::has_prewitness_solve(gpu) &&
                Fixture::actor_has_selected_source(gpu,kgpu)==(frame==0u || frame==2u) &&
                Fixture::prepared_joint_geometry(gpu)==0u,
            "Stationary kinematic joint did not retain its actor-local source");
        for(std::size_t i=0u;i<2u;++i)
            test::compound_compare_state(
                gpu.body_state(followers_gpu[i]),cpu.body_state(followers_cpu[i]),0.003f,
                "Resident kinematic joint motion diverged from CPU PGS");
    }
}

void verify_gpu_distance_solver(
    fyzz::compute::Backend backend,const char* sap,
    const char* pcm,const char* dy_shader,
    bool device_admission=false) {
    using namespace fyzz;
    auto shader=load_native_gpu_dy_shaders(backend,dy_shader);

    native::Scene cpu,gpu;
    cpu.set_enhanced_determinism(true);
    gpu.set_enhanced_determinism(true);
    auto owner=std::make_unique<
        physx_gpu::SourceScOwnedGpuBroadphaseNative>(
            backend,load_native_gpu_sap_shaders(backend,sap),
            128u,128u,std::nullopt,
            load_native_gpu_pcm_shaders(backend,pcm),std::move(shader));
    auto* producer=owner.get();
    require(producer->has_gpu_dy_distance(),
            "Explicit source Dy distance stage was not installed");
    gpu.set_gpu_broadphase(std::move(owner));
    gpu.set_gpu_dy_device_admission_enabled(device_admission);
    constexpr float dt=1.f/120.f;
    std::array<BodyId,4> ids_cpu{},ids_gpu{};
    for(std::size_t i=0;i<ids_cpu.size();++i) {
        const Vec3 position{float(i)*4.0f,3.0f,0.0f};
        const Vec3 extents=i==0u
            ? Vec3{0.2f,0.45f,0.3f}:Vec3{0.3f,0.3f,0.3f};
        ids_cpu[i]=cpu.add_dynamic_box(extents,position,1.f);
        ids_gpu[i]=gpu.add_dynamic_box(extents,position,1.f);
        if(i==0u) {
            constexpr Quat turn{0.0f,0.258819045f,0.0f,0.965925826f};
            cpu.set_pose(ids_cpu[i],position,turn);
            gpu.set_pose(ids_gpu[i],position,turn);
        }
        RigidBodyDynamics d{};
        d.gravity_enabled=false;
        d.position_iterations=5;
        d.velocity_iterations=2;
        d.linear_damping=0.0f;
        d.angular_damping=0.0f;
        if(i==0u) {
            d.lock_flags=LockAngularX;
            d.max_angular_velocity=1.0f;
            d.gyroscopic_forces_enabled=true;
        }
        cpu.set_dynamics(ids_cpu[i],d);
        gpu.set_dynamics(ids_gpu[i],d);
    }
    // Two disconnected accurate islands must advance through independent
    // source task workgroups. Off-center anchors exercise angular Jacobians.
    cpu.create_anchored_distance_constraint(ids_cpu[0],ids_cpu[1],
        {0.0f,0.2f,0.0f},{0.0f,-0.2f,0.0f},3.7f);
    gpu.create_anchored_distance_constraint(ids_gpu[0],ids_gpu[1],
        {0.0f,0.2f,0.0f},{0.0f,-0.2f,0.0f},3.7f);
    const auto recycled_cpu=
        cpu.create_center_distance_constraint(ids_cpu[2],ids_cpu[3],3.5f);
    const auto recycled_gpu=
        gpu.create_center_distance_constraint(ids_gpu[2],ids_gpu[3],3.5f);
    // A source 1D joint against an immovable body must use the
    // original static-world sentinel, never a fabricated solver body.
    const auto fixed_cpu=cpu.add_static_box(
        {0.3f,0.3f,0.3f},{40.f,3.f,0.f});
    const auto fixed_gpu=gpu.add_static_box(
        {0.3f,0.3f,0.3f},{40.f,3.f,0.f});
    const auto anchored_cpu=cpu.add_dynamic_box(
        {0.3f,0.3f,0.3f},{44.f,3.f,0.f},1.f);
    const auto anchored_gpu=gpu.add_dynamic_box(
        {0.3f,0.3f,0.3f},{44.f,3.f,0.f},1.f);
    RigidBodyDynamics anchored_dynamics{};
    anchored_dynamics.gravity_enabled=false;
    anchored_dynamics.linear_damping=0.f;
    anchored_dynamics.angular_damping=0.f;
    cpu.set_dynamics(anchored_cpu,anchored_dynamics);
    gpu.set_dynamics(anchored_gpu,anchored_dynamics);
    cpu.create_center_distance_constraint(
        fixed_cpu,anchored_cpu,3.8f);
    gpu.create_center_distance_constraint(
        fixed_gpu,anchored_gpu,3.8f);
    cpu.set_velocity(ids_cpu[0],{0.4f,0.2f,0.0f});
    gpu.set_velocity(ids_gpu[0],{0.4f,0.2f,0.0f});
    // The original X angular component affects speed clamping and
    // gyroscopic torque before the final LockAngularX projection.
    cpu.set_angular_velocity(ids_cpu[0],{10.0f,1.0f,0.0f});
    gpu.set_angular_velocity(ids_gpu[0],{10.0f,1.0f,0.0f});
    cpu.set_velocity(ids_cpu[2],{-0.6f,0.0f,0.0f});
    gpu.set_velocity(ids_gpu[2],{-0.6f,0.0f,0.0f});
    std::size_t previous_cached=0u;
    for(int frame=0;frame<12;++frame) {
        if(frame==4 || frame==8) {
            // Idempotent setGlobalPose preserves device-resident bounds;
            // an actual pose edit invalidates only that ElementSim.
            // The second edit changes every solver body and requires
            // a complete Sc-authored transform upload.
            const bool change_all=frame==8;
            for(std::size_t i=0;i<ids_cpu.size();++i) {
                auto expected=cpu.body_state(ids_cpu[i]);
                auto actual=gpu.body_state(ids_gpu[i]);
                if(change_all || i==0u) {
                    expected.position.x+=0.12f;
                    actual.position.x+=0.12f;
                }
                cpu.set_pose(ids_cpu[i],expected.position,expected.orientation);
                gpu.set_pose(ids_gpu[i],actual.position,actual.orientation);
            }
            auto expected=cpu.body_state(anchored_cpu);
            auto actual=gpu.body_state(anchored_gpu);
            if(change_all) {
                expected.position.x+=0.12f;
                actual.position.x+=0.12f;
            }
            cpu.set_pose(anchored_cpu,expected.position,expected.orientation);
            gpu.set_pose(anchored_gpu,actual.position,actual.orientation);
        }
        cpu.step(dt);
        gpu.step(dt);
        native::GpuPcmFrictionAnchorFixture::
            verify_resident_joint_rows(gpu);
        native::GpuPcmFrictionAnchorFixture::
            verify_resident_mass_inputs(gpu);
        require(gpu.accurate_island_id(ids_gpu[0])==
                    gpu.accurate_island_id(ids_gpu[1]) &&
                gpu.accurate_island_id(ids_gpu[2])==
                    gpu.accurate_island_id(ids_gpu[3]) &&
                gpu.accurate_island_id(ids_gpu[0])!=
                    gpu.accurate_island_id(ids_gpu[2]) &&
                gpu.accurate_island_id(anchored_gpu)!=
                    gpu.accurate_island_id(ids_gpu[0]) &&
                gpu.accurate_island_id(anchored_gpu)!=
                    gpu.accurate_island_id(ids_gpu[2]),
            "Sc joint-only island membership lost authored constraints");
        const auto cached=producer->last_frame().device_cached_box_count;
        if(frame==0 || frame==8)
            require(cached==0u,
                "Source GPU SAP reused a newly admitted or authored Sc pose");
        else if(frame==4)
            require(cached>0u && cached<previous_cached,
                "Source GPU SAP did not invalidate only the edited Sc pose");
        else
            require(cached>0u,
                "Source GPU Dy shape residency did not resume after Sc edits");
        previous_cached=cached;
        require(cpu.contacts().empty() && gpu.contacts().empty(),
            "Source GPU Dy 1D fixture unexpectedly generated Gu contacts");
        require(producer->dy_distance_dispatch_count()==
                    static_cast<std::uint64_t>(frame+1) &&
                producer->dy_gpu_integrated_body_count()>0u &&
                producer->dy_launch_stats().device_joint_input_rows==3u &&
                producer->dy_launch_stats().device_joint_geometry_count==3u &&
                native::GpuPcmFrictionAnchorFixture::uses_canonical_joint_geometry(gpu) &&
                producer->dy_launch_stats().joint_row_input_bytes==0u &&
                producer->dy_launch_stats().compact_joint_source_bytes==72u &&
                (frame==0?producer->dy_launch_stats().device_joint_metadata_upload_bytes==
                    3u*sizeof(native::GpuDyJointInput)
                    :producer->dy_launch_stats().device_joint_metadata_upload_bytes==0u) &&
                producer->dy_launch_stats().device_joint_metadata_reuses==
                    (frame==0?0u:3u),
            "Source GPU 1D joint rows did not reach device preparation");
        const auto downloaded=producer->dy_distance_transfer_bytes().second;
        // Five dynamic solver bodies and three disjoint task reports.
        // Joint impulses stay in their device PGS rows, not the
        // completed Sc result stream.
        constexpr std::size_t numerical_output=
            5u*(52u+sizeof(native::GpuDyIntegratedPose))+
            3u*sizeof(std::uint32_t);
        const auto& admission=producer->dy_launch_stats();
        require(admission.host_lane_packed_tasks==3u &&
                admission.local_joint_rows==3u &&
                admission.joint_numerical_bytes==0u &&
                admission.solver_body_numerical_bytes==0u &&
                admission.world_inertia_numerical_bytes==0u &&
                admission.device_initialization_dispatches==0u,
            "Exclusive distance joints reserved unused numerical state");
        require(admission.device_island_indirect_dispatches==0u &&
                admission.device_admitted_tasks==0u,
            "Joint-only Scene duplicated CPU-authorized task admission");
        const std::size_t scheduling_output=admission.device_island_indirect_dispatches
            ?16u+admission.device_colored_tasks*sizeof(native::GpuDyDistanceTask)+
                 admission.device_world_motion_bodies*sizeof(std::uint32_t)
            :0u;
        require(downloaded==numerical_output+scheduling_output,
            "Source Dy GPU fetched transient joint row impulses");
        const auto fixed_expected=cpu.body_state(anchored_cpu);
        const auto fixed_actual=gpu.body_state(anchored_gpu);
        require(std::fabs(fixed_expected.position.x-
                          fixed_actual.position.x)<0.001f &&
                std::fabs(fixed_expected.velocity.x-
                          fixed_actual.velocity.x)<0.001f,
                "Static-world Dy GPU 1D constraint changed source dynamics");
        if(frame==0) {
            // The initial distance error moves the actor in the biased
            // phase without preserving that correction as final velocity.
            const float expected_correction=
                fixed_expected.position.x-44.f-fixed_expected.velocity.x*dt;
            const float actual_correction=
                fixed_actual.position.x-44.f-fixed_actual.velocity.x*dt;
            require(std::fabs(expected_correction)>0.01f &&
                    std::fabs(expected_correction-actual_correction)<0.002f,
                "Packed Dy integration conflated biased motion and final velocity");
        }
        for(std::size_t i=0;i<ids_cpu.size();++i) {
            const auto expected=cpu.body_state(ids_cpu[i]);
            const auto actual=gpu.body_state(ids_gpu[i]);
            require(std::fabs(expected.position.x-actual.position.x)<0.001f &&
                    std::fabs(expected.position.y-actual.position.y)<0.001f &&
                    std::fabs(expected.velocity.x-actual.velocity.x)<0.001f &&
                    std::fabs(expected.angular_velocity.y-
                              actual.angular_velocity.y)<0.001f &&
                    std::fabs(expected.angular_velocity.z-
                              actual.angular_velocity.z)<0.001f &&
                    std::fabs(expected.orientation.x-actual.orientation.x)<0.001f &&
                    std::fabs(expected.orientation.y-actual.orientation.y)<0.001f &&
                    std::fabs(expected.orientation.z-actual.orientation.z)<0.001f &&
                    std::fabs(expected.orientation.w-actual.orientation.w)<0.001f,
                "Source GPU Dy locked-axis integration diverged from CPU PGS");
        }
    }

    // A moving kinematic joint endpoint contributes target velocity
    // without entering the dynamic integration or mass-response pool.
    const auto kinematic_cpu=cpu.add_dynamic_box(
        {0.25f,0.25f,0.25f},{80.f,3.f,0.f},1.f);
    const auto kinematic_gpu=gpu.add_dynamic_box(
        {0.25f,0.25f,0.25f},{80.f,3.f,0.f},1.f);
    const auto follower_cpu=cpu.add_dynamic_box(
        {0.25f,0.25f,0.25f},{83.f,3.f,0.f},1.f);
    const auto follower_gpu=gpu.add_dynamic_box(
        {0.25f,0.25f,0.25f},{83.f,3.f,0.f},1.f);
    cpu.set_kinematic(kinematic_cpu,true);
    gpu.set_kinematic(kinematic_gpu,true);
    RigidBodyDynamics follower_dynamics{};
    follower_dynamics.gravity_enabled=false;
    follower_dynamics.linear_damping=0.0f;
    follower_dynamics.angular_damping=0.0f;
    cpu.set_dynamics(follower_cpu,follower_dynamics);
    gpu.set_dynamics(follower_gpu,follower_dynamics);
    const auto moving_cpu=cpu.create_anchored_distance_constraint(
        kinematic_cpu,follower_cpu,
        {0.f,0.2f,0.f},{0.f,-0.2f,0.f},3.f);
    const auto moving_gpu=gpu.create_anchored_distance_constraint(
        kinematic_gpu,follower_gpu,
        {0.f,0.2f,0.f},{0.f,-0.2f,0.f},3.f);
    for(unsigned frame=0u;frame<4u;++frame) {
        const Vec3 target{80.1f+0.1f*float(frame),3.f,0.f};
        const float half_angle=0.005f*float(frame+1u);
        const Quat orientation{
            0.f,0.f,std::sin(half_angle),std::cos(half_angle)};
        cpu.set_kinematic_target(kinematic_cpu,target,orientation);
        gpu.set_kinematic_target(kinematic_gpu,target,orientation);
        native::GpuPcmFrictionAnchorFixture::poison_integration_scratch(gpu);
        cpu.step(dt);
        gpu.step(dt);
        native::GpuPcmFrictionAnchorFixture::
            verify_integration_scratch_reused(gpu);
        native::GpuPcmFrictionAnchorFixture::
            verify_resident_joint_rows(gpu);
        native::GpuPcmFrictionAnchorFixture::
            verify_resident_mass_inputs(gpu);
        native::GpuPcmFrictionAnchorFixture::
            verify_kinematic_joint_source(gpu,kinematic_gpu);
        require(producer->dy_launch_stats().device_joint_input_rows>=4u &&
                producer->dy_launch_stats().device_joint_geometry_count>=4u &&
                producer->dy_launch_stats().device_joint_metadata_upload_bytes<=
                    (frame==0u?4u*sizeof(native::GpuDyJointInput):0u) &&
                (frame==0u ||
                 native::GpuPcmFrictionAnchorFixture::prepared_joint_geometry(gpu)==0u),
            "Native GPU Dy restaged moving kinematic joint geometry");
        const auto expected=cpu.body_state(follower_cpu);
        const auto actual=gpu.body_state(follower_gpu);
        require(std::abs(expected.position.x-actual.position.x)<0.003f &&
                std::abs(expected.velocity.x-actual.velocity.x)<0.003f &&
                std::abs(expected.angular_velocity.z-
                         actual.angular_velocity.z)<0.003f,
            "GPU 1D joint ignored kinematic target linear/angular velocity");
    }

    // End the moving-kinematic fixture before inspecting exact sparse
    // upload counts for an unrelated dynamic joint's source slot.
    cpu.retire_constraint(moving_cpu);
    gpu.retire_constraint(moving_gpu);
    // Sc IDTracker recycles the same constraint slot with a new generation.
    // The already-resident old definition must not alias a different
    // authored frame or distance, even when the bodies remain unchanged.
    cpu.retire_constraint(recycled_cpu);
    gpu.retire_constraint(recycled_gpu);
    cpu.step(dt);
    gpu.step(dt);
    require(gpu.accurate_island_id(ids_gpu[2])!=
                gpu.accurate_island_id(ids_gpu[3]),
        "Retired Sc joint retained a stale dynamic island link");
    cpu.create_anchored_distance_constraint(ids_cpu[2],ids_cpu[3],
        {0.0f,0.15f,0.0f},{0.0f,-0.15f,0.0f},3.2f);
    gpu.create_anchored_distance_constraint(ids_gpu[2],ids_gpu[3],
        {0.0f,0.15f,0.0f},{0.0f,-0.15f,0.0f},3.2f);
    for(unsigned frame=0u;frame<3u;++frame) {
        cpu.step(dt);
        gpu.step(dt);
        native::GpuPcmFrictionAnchorFixture::
            verify_resident_joint_rows(gpu);
        native::GpuPcmFrictionAnchorFixture::
            verify_resident_mass_inputs(gpu);
        require(gpu.accurate_island_id(ids_gpu[2])==
                    gpu.accurate_island_id(ids_gpu[3]),
            "Recycled joint did not reconnect the accurate island");
        const auto stats=producer->dy_launch_stats();
        if(!(stats.device_joint_geometry_count==3u &&
             stats.device_joint_metadata_upload_bytes==
                 (frame==0u?sizeof(native::GpuDyJointInput):0u) &&
             stats.device_joint_metadata_reuses==(frame==0u?2u:3u) &&
             native::GpuPcmFrictionAnchorFixture::prepared_joint_geometry(gpu)==
                 (frame==0u?1u:0u) &&
              native::GpuPcmFrictionAnchorFixture::joint_geometry_visits(gpu)==
                  (frame==0u?1u:0u)))
            throw std::runtime_error(
                "Recycled native joint slot residency mismatch: frame="+
                std::to_string(frame)+
                " joints="+std::to_string(stats.device_joint_geometry_count)+
                " upload="+std::to_string(stats.device_joint_metadata_upload_bytes)+
                " reuse="+std::to_string(stats.device_joint_metadata_reuses));
        for(const auto i:{2u,3u}) {
            const auto expected=cpu.body_state(ids_cpu[i]);
            const auto actual=gpu.body_state(ids_gpu[i]);
            require(std::abs(expected.position.x-actual.position.x)<0.002f &&
                    std::abs(expected.position.y-actual.position.y)<0.002f &&
                    std::abs(expected.velocity.x-actual.velocity.x)<0.002f &&
                    std::abs(expected.velocity.y-actual.velocity.y)<0.002f,
                "Recycled GPU joint diverged from source constraint response");
        }
    }
    // An active contact extends EdgeIndex friction history without
    // invalidating resident definitions of unrelated 1D joints.
    cpu.add_static_floor(0.f);
    gpu.add_static_floor(0.f);
    const auto touching_cpu=cpu.add_dynamic_box(
        {0.3f,0.3f,0.3f},{120.f,0.29f,0.f},1.f);
    const auto touching_gpu=gpu.add_dynamic_box(
        {0.3f,0.3f,0.3f},{120.f,0.29f,0.f},1.f);
    RigidBodyDynamics contact_dynamics{};
    contact_dynamics.gravity_enabled=false;
    cpu.set_dynamics(touching_cpu,contact_dynamics);
    gpu.set_dynamics(touching_gpu,contact_dynamics);
    cpu.step(dt);
    gpu.step(dt);
    const auto growth=producer->dy_launch_stats();
    require(!gpu.contacts().empty() &&
            cpu.contacts().size()==gpu.contacts().size() &&
            growth.device_joint_geometry_count==3u &&
            growth.device_joint_metadata_upload_bytes==0u &&
            growth.device_joint_metadata_reuses==3u &&
            native::GpuPcmFrictionAnchorFixture::prepared_joint_geometry(gpu)==0u,
        "PCM friction-history growth reuploaded unchanged joint sources");

    // Long axial joints have no positional residual at rest. A small
    // transverse offset retains its sub-ULP length error in the bias.
    const auto long_joints=[&](native::Scene& scene) {
        std::array<BodyId,2> bodies{};
        for(unsigned i=0u;i<bodies.size();++i) {
            const float length=i==0u?4239.f:8192.f;
            const float y=25.f+5.f*float(i);
            const auto fixed=scene.add_static_box(
                {0.3f,0.3f,0.3f},{length,y+(i==0u?0.f:2.f),0.f});
            bodies[i]=scene.add_dynamic_box(
                {0.3f,0.3f,0.3f},{0.f,y,0.f},1.f);
            scene.set_dynamics(bodies[i],anchored_dynamics);
            scene.create_center_distance_constraint(fixed,bodies[i],length);
        }
        return bodies;
    };
    const auto long_cpu=long_joints(cpu),long_gpu=long_joints(gpu);
    cpu.step(dt);
    gpu.step(dt);
    const float expected_shift=4.f/(std::sqrt(8192.f*8192.f+4.f)+8192.f);
    for(auto* scene:{&cpu,&gpu}) {
        const auto& ids=scene==&cpu?long_cpu:long_gpu;
        const auto axial=scene->body_state(ids[0]);
        const auto transverse=scene->body_state(ids[1]);
        require(std::abs(axial.position.x)<1e-6f &&
                std::abs(axial.velocity.x)<1e-6f,
            "Long distance joint generated motion at its exact rest length");
        require(std::abs(transverse.position.x-expected_shift)<2e-5f &&
                std::abs(transverse.velocity.x)<1e-5f,
            "Long distance joint lost its sub-ULP positional correction");
    }
}
} // namespace

// Sphere/box and sphere/sphere witnesses execute in the device PCM
// contact stream, then feed the same GPU Dy task as box PCM contacts.
// Sphere/plane also uses device PCM without a finite plane volume.
void verify_sphere_gpu_solver(
    fyzz::compute::Backend backend,const char* sap,
    const char* pcm,const char* dy_shader) {
    using namespace fyzz;
    auto shader=load_native_gpu_dy_shaders(backend,dy_shader);
    native::Scene cpu,gpu;
    auto owner=std::make_unique<
        physx_gpu::SourceScOwnedGpuBroadphaseNative>(
            backend,load_native_gpu_sap_shaders(backend,sap),
            128u,128u,std::nullopt,
            load_native_gpu_pcm_shaders(backend,pcm),std::move(shader));
    auto* producer=owner.get();
    gpu.set_gpu_broadphase(std::move(owner));
    const auto add_scene=[](native::Scene& scene) {
        std::array<BodyId,3> moving{};
        scene.add_static_floor(0.f);
        moving[0]=scene.add_dynamic_sphere(
            0.5f,{0.f,0.45f,0.f},1.f);
        scene.add_static_sphere(0.5f,{5.f,10.f,0.f});
        moving[1]=scene.add_dynamic_sphere(
            0.5f,{5.92f,10.f,0.f},1.f);
        scene.add_static_box({0.5f,0.5f,0.5f},{10.f,10.f,0.f});
        moving[2]=scene.add_dynamic_sphere(
            0.25f,{10.7f,10.f,0.f},1.f);
        RigidBodyDynamics dynamic{};
        dynamic.gravity_enabled=false;
        dynamic.position_iterations=6u;
        dynamic.velocity_iterations=3u;
        for(auto id:moving)scene.set_dynamics(id,dynamic);
        // Closing and tangential velocity exercise the normal/friction
        // dependency through both numerical phases.
        scene.set_velocity(moving[0],{0.25f,-2.f,0.15f});
        scene.set_velocity(moving[1],{-2.f,0.15f,0.25f});
        scene.set_velocity(moving[2],{-2.f,0.25f,0.15f});
        return moving;
    };
    const auto cpu_ids=add_scene(cpu);
    const auto gpu_ids=add_scene(gpu);
    constexpr float dt=1.f/120.f;
    bool touched_all=false,saw_device_bounds=false;
    for(std::uint32_t frame=0u;frame<8u;++frame) {
        if(frame==3u) {
            constexpr Quat rotate{0.f,0.0998334166f,0.f,0.9950041653f};
            for(std::size_t i=0;i<cpu_ids.size();++i) {
                auto a=cpu.body_state(cpu_ids[i]);
                auto b=gpu.body_state(gpu_ids[i]);
                cpu.set_pose(cpu_ids[i],a.position,rotate);
                gpu.set_pose(gpu_ids[i],b.position,rotate);
            }
        }
        cpu.step(dt);
        gpu.step(dt);
        require(producer->pcm_continuation_commands()==0u,
            "Sphere/plane PCM scheduled unnecessary GJK/EPA continuation");
        const auto integrated=producer->dy_gpu_integrated_body_count();
        const auto resident=producer->dy_resident_pose_count();
        const auto uploaded=producer->dy_host_pose_upload_bytes();
        require(integrated==gpu_ids.size() && resident<=integrated &&
                uploaded==0u,
            "GPU sphere mass poses have inconsistent source upload accounting");
        if(frame==0u)
            require(resident==0u,
                "New sphere actors reused unauthorised device mass poses");
        else if(frame==3u)
            require(resident<integrated &&
                    producer->dy_launch_stats().actor_local_upload_bytes+
                    producer->dy_launch_stats().prewitness_actor_local_upload_bytes>=
                        sizeof(physx_gpu::SourceDyHostPoseNative),
                "Authored sphere quaternion did not invalidate its device pose");
        else
            require(resident>=2u && uploaded==0u,
                "Sphere contact preparation still uploads mass poses");
        require(cpu.contacts().size()==gpu.contacts().size() &&
                cpu.solved_normal_impulses().size()==
                    gpu.solved_normal_impulses().size(),
            "GPU sphere scene changed Sc PCM/Gu manager identity");
        if(frame==0u) {
            const auto pcm_bytes=producer->pcm_contact_readback_bytes();
            const auto host_contact_bytes=
                producer->pcm_host_contact_upload_bytes();
            const auto pcm_rows=producer->dy_pcm_device_contact_rows();
            const auto cpu_bytes=producer->dy_cpu_gu_geometry_bytes();
            // Sc admits one speculative plane manager per dynamic
            // sphere. The two elevated spheres have no physical plane
            // touch, but their GPU PCM records still execute this frame.
            constexpr std::size_t pcm_managers=5u;
            if(gpu.contacts().size()!=3u || cpu_bytes!=0u ||
               pcm_rows!=3u || pcm_bytes==0u ||
               producer->pcm_header_join_bytes()!=
                   pcm_managers*2u*sizeof(std::uint32_t) ||
               host_contact_bytes!=0u) {
                throw std::runtime_error(
                    "Sphere GPU contact path: managers="+
                    std::to_string(gpu.contacts().size())+
                    " device_rows="+std::to_string(pcm_rows)+
                    " cpu_gu_bytes="+std::to_string(cpu_bytes)+
                    " pcm_readback_bytes="+std::to_string(pcm_bytes)+
                    " host_pcm_upload_bytes="+std::to_string(host_contact_bytes));
            }
            require(cpu.contacts().size()==3u,
                "Source sphere impact fixtures lost a contact manager");
            const auto& schedule=producer->dy_launch_stats();
            const auto reserved=producer->dy_friction_prepared_rows()/4u;
            require(schedule.single_anchor_pcm_patches==0u &&
                    reserved>=pcm_rows && reserved<=pcm_managers &&
                    producer->dy_friction_prepared_rows()==reserved*4u &&
                    schedule.normal_numerical_bytes+schedule.local_normal_rows*44u==
                        reserved*44u &&
                    schedule.local_normal_rows>0u,
                "Single-point strong friction lost its fixed source capacity");
            for(std::size_t j=0;j<cpu.contacts().size();++j) {
                const auto& source=cpu.contacts()[j];
                const auto& device=gpu.contacts()[j];
                require(source.count==1u && device.count==1u,
                    "Sphere impact must retain one Gu contact per manager");
                const double expected=cpu.solved_normal_impulses()[source.contact_offset];
                const double actual=gpu.solved_normal_impulses()[device.contact_offset];
                require(expected>0.001 && actual>0.001 &&
                        std::fabs(expected-actual)<0.05,
                    "GPU sphere impact did not produce source-equivalent normal impulse");
            }
            const auto cpu_friction=cpu.solved_friction_patches();
            const auto gpu_friction=gpu.solved_friction_patches();
            require(cpu_friction.size()==gpu_friction.size(),
                "Single-point contact changed friction patch publication");
            bool saw_tangent_impulse=false;
            for(std::size_t j=0;j<cpu_friction.size();++j) {
                const auto& expected=cpu_friction[j];
                const auto& actual=gpu_friction[j];
                require(expected.pair==actual.pair &&
                        expected.anchor_count==actual.anchor_count &&
                        expected.broken==actual.broken,
                    "Single-point contact changed friction anchor state");
                for(std::size_t k=0;k<expected.anchor_count;++k) {
                    const auto& x=expected.anchor_impulses[k];
                    const auto& y=actual.anchor_impulses[k];
                    saw_tangent_impulse|=std::fabs(x.x)+std::fabs(x.y)+
                                         std::fabs(x.z)>0.001;
                    require(std::fabs(x.x-y.x)<0.05 &&
                            std::fabs(x.y-y.y)<0.05 &&
                            std::fabs(x.z-y.z)<0.05,
                        "Single-point contact changed final tangent impulse");
                }
            }
            require(saw_tangent_impulse,
                "Sphere impacts did not exercise normal/friction coupling");
            touched_all=true;
        }
        require(producer->dy_distance_dispatch_count()==frame+1u &&
                producer->dy_gpu_integrated_body_count()>0u,
            "Source sphere bodies did not execute GPU Dy integration");
        // Cross-check Gu's actual surface witnesses and orientations,
        // not just agreement of the integrated body positions.
        for(std::size_t j=0;j<cpu.contacts().size();++j) {
            const auto& expected=cpu.contacts()[j];
            const auto& actual=gpu.contacts()[j];
            require(expected.pair==actual.pair && expected.count==actual.count,
                "Device sphere Gu changed Sc contact-manager geometry identity");
            for(std::uint32_t k=0;k<expected.count;++k) {
                const auto& a=expected.points[k],&b=actual.points[k];
                require(std::fabs(a.position.x-b.position.x)<0.0004f &&
                        std::fabs(a.position.y-b.position.y)<0.0004f &&
                        std::fabs(a.position.z-b.position.z)<0.0004f &&
                        std::fabs(a.normal.x-b.normal.x)<0.0004f &&
                        std::fabs(a.normal.y-b.normal.y)<0.0004f &&
                        std::fabs(a.normal.z-b.normal.z)<0.0004f &&
                        std::fabs(a.separation-b.separation)<0.0004f,
                    "Device sphere Gu witness diverged from source PCM");
            }
        }
        // Spherical geometry carries its own radius in the shared shape
        // cache; Dy publishes exact spherical bounds after integration.
        saw_device_bounds|=producer->last_frame().device_cached_box_count>0u;
        for(std::size_t i=0;i<cpu_ids.size();++i) {
            const auto a=cpu.body_state(cpu_ids[i]);
            const auto b=gpu.body_state(gpu_ids[i]);
            require(std::fabs(a.position.x-b.position.x)<0.035f &&
                    std::fabs(a.position.y-b.position.y)<0.035f &&
                    std::fabs(a.velocity.x-b.velocity.x)<0.04f &&
                    std::fabs(a.velocity.y-b.velocity.y)<0.04f,
                "Source sphere GPU Dy motion diverged from native CPU");
        }
    }
    require(touched_all,
        "GPU sphere scene did not publish all source contacts");
    require(saw_device_bounds,
        "GPU sphere integration did not retain a device-authored bounds cache");

    // The embedded-center exit-face rule selects Z before X/Y on a tie.
    // A GPU contact must retain the actual box witness, not approximate
    // the sphere's surface or introduce a CPU-only special case.
    cpu.add_static_box({0.5f,0.5f,0.5f},{20.f,10.f,0.f});
    gpu.add_static_box({0.5f,0.5f,0.5f},{20.f,10.f,0.f});
    cpu.add_dynamic_sphere(0.25f,{20.f,10.f,0.f},1.f);
    gpu.add_dynamic_sphere(0.25f,{20.f,10.f,0.f},1.f);
    const auto solved_before=producer->dy_distance_dispatch_count();
    const auto prior_numerical_preps=
        native::GpuPcmFrictionAnchorFixture::numerical_prep_sizes(gpu);
    cpu.advance_collision(true);
    gpu.advance_collision(true);
    require(producer->pcm_contact_readback_bytes()>0u &&
            producer->pcm_host_contact_upload_bytes()==0u &&
            producer->dy_distance_dispatch_count()==solved_before,
        "Collision-only GPU PCM unexpectedly dispatched numerical work");
    native::GpuPcmFrictionAnchorFixture::
        verify_collision_only_omits_numerical_preps(
            gpu,prior_numerical_preps);
    const auto embedded=[](const native::Scene& scene) -> native::ContactPoint {
        for(const auto& manager:scene.contacts())
            for(const auto& point:manager.points)
                if(std::fabs(point.separation+0.75f)<0.0004f)
                    return point;
        throw std::runtime_error("Embedded sphere/box PCM witness missing");
    };
    const auto expected=embedded(cpu),actual=embedded(gpu);
    require(std::fabs(expected.position.z-actual.position.z)<0.0004f &&
            std::fabs(expected.normal.z-actual.normal.z)<0.0004f &&
            std::fabs(actual.position.z-0.5f)<0.0004f,
        "GPU embedded sphere did not preserve source PCM exit-face witness");
}

void verify_exclusive_resident_normals(
    fyzz::compute::Backend backend,const char* sap,
    const char* pcm,const char* dy_shader) {
    using namespace fyzz;
    for(const auto [count,device_admission]:std::array{
            std::pair{std::size_t{1u},true},std::pair{std::size_t{2u},true},
            std::pair{std::size_t{2u},false}}) {
        auto shader=load_native_gpu_dy_shaders(backend,dy_shader);
        native::Scene cpu,gpu;
        auto owner=std::make_unique<physx_gpu::SourceScOwnedGpuBroadphaseNative>(
            backend,load_native_gpu_sap_shaders(backend,sap),128u,128u,
            std::nullopt,load_native_gpu_pcm_shaders(backend,pcm),std::move(shader));
        auto* producer=owner.get();
        gpu.set_gpu_broadphase(std::move(owner));
        gpu.set_gpu_dy_device_admission_enabled(device_admission);
        std::array<BodyId,2> reference{},actual{};
        const auto add=[](native::Scene& scene,std::size_t i) {
            const float x=8.f*static_cast<float>(i);
            scene.add_static_sphere(0.5f,{x,4.f,0.f});
            const auto id=scene.add_dynamic_sphere(0.5f,{x,4.9f,0.f},1.f+float(i));
            RigidBodyDynamics dynamics{};
            dynamics.gravity_enabled=false;
            scene.set_dynamics(id,dynamics);
            scene.set_velocity(id,{0.2f,-1.f,0.1f});
            return id;
        };
        for(std::size_t i=0u;i<count;++i) {
            reference[i]=add(cpu,i);
            actual[i]=add(gpu,i);
        }
        cpu.step(1.f/120.f);
        gpu.step(1.f/120.f);
        const auto schedule=producer->dy_launch_stats();
        if(device_admission)
            require(schedule.device_packed_only==(count>1u) &&
                    schedule.packed_local_contact_dispatches==(count>1u?1u:0u) &&
                    schedule.device_island_indirect_dispatches==(count>1u?0u:1u) &&
                    schedule.device_packed_indirect_dispatches==1u &&
                    schedule.packed_contact_dispatches==1u &&
                    schedule.packed_joint_dispatches==0u &&
                    schedule.compact_color_dispatches==(count>1u?0u:1u) &&
                    schedule.compact_preparation_dispatches==(count>1u?0u:1u) &&
                    schedule.independent_dispatches==(count>1u?0u:1u) &&
                    schedule.compact_integration_dispatches==(count>1u?0u:1u) &&
                    (count==1u ||
                     (schedule.omitted_partition_scratch_bytes==0u &&
                      schedule.solver_body_numerical_bytes==0u &&
                      schedule.world_inertia_numerical_bytes==0u &&
                      schedule.device_initialization_dispatches==0u)) &&
                    schedule.device_admitted_tasks==count &&
                    schedule.device_admitted_descriptors==count,
                "Exclusive resident normal solve lost device admission");
        else
            require(schedule.device_island_indirect_dispatches==0u &&
                    schedule.host_lane_packed_tasks==count &&
                    schedule.packed_host_contact_dispatches==1u &&
                    schedule.solver_body_numerical_bytes==0u &&
                    schedule.world_inertia_numerical_bytes==0u &&
                    schedule.device_initialization_dispatches==0u,
                "Exclusive host-admitted contacts retained global body preparation");
        require(schedule.packed_point_dispatches==(count>1u?1u:0u) &&
                schedule.packed_single_patch_dispatches==(count==1u?1u:0u),
            "Exclusive point contacts selected the wrong numerical program");
        require(schedule.local_normal_rows==count &&
                schedule.normal_numerical_bytes==0u &&
                schedule.local_friction_rows==count*4u &&
                schedule.local_friction_source_visits==(schedule.sc_pcm_capacity?0u:count) &&
                schedule.friction_numerical_bytes==0u &&
                schedule.friction_row_map_bytes==
                    (schedule.device_anchor_publication?0u:sizeof(std::uint32_t)) &&
                cpu.contacts().size()==count && gpu.contacts().size()==count,
            "Exclusive resident normal solve allocated global numerical rows");
        const auto cpu_friction=cpu.solved_friction_patches();
        const auto gpu_friction=gpu.solved_friction_patches();
        require(cpu_friction.size()==count && gpu_friction.size()==count,
                "Exclusive resident solve lost source friction patches");
        for(std::size_t i=0u;i<count;++i) {
            const auto& a=cpu_friction[i];
            const auto& b=gpu_friction[i];
            require(a.pair==b.pair && a.anchor_count==1u && b.anchor_count==1u &&
                    a.broken==b.broken,
                    "Exclusive resident solve changed anchor ownership");
            const auto x=a.anchor_impulses[0],y=b.anchor_impulses[0];
            require(std::fabs(x.x)+std::fabs(x.y)+std::fabs(x.z)>0.001f &&
                    std::fabs(x.x-y.x)<0.05f && std::fabs(x.y-y.y)<0.05f &&
                    std::fabs(x.z-y.z)<0.05f,
                    "Exclusive resident solve changed tangent impulse publication");
            test::compound_compare_state(gpu.body_state(actual[i]),
                cpu.body_state(reference[i]),0.03f,
                "Exclusive resident normal changed rigid contact motion");
            const auto expected=cpu.solved_normal_impulses()[cpu.contacts()[i].contact_offset];
            const auto force=gpu.solved_normal_impulses()[gpu.contacts()[i].contact_offset];
            require(expected>0.001f && std::fabs(expected-force)<0.05f,
                "Exclusive resident normal lost source force publication");
        }
        // Free bodies expand transient integration without creating
        // new EdgeIndex anchor history.
        if(count==1u) {
            std::array<BodyId,64> free_cpu{},free_gpu{};
            for(std::size_t i=0u;i<free_cpu.size();++i) {
                const Vec3 position{32.f+4.f*float(i),20.f,0.f};
                const auto ca=cpu.add_dynamic_sphere(0.25f,position,1.f);
                const auto ga=gpu.add_dynamic_sphere(0.25f,position,1.f);
                RigidBodyDynamics dynamics{};
                dynamics.gravity_enabled=true;
                cpu.set_dynamics(ca,dynamics);
                gpu.set_dynamics(ga,dynamics);
                const Vec3 velocity{0.25f,0.1f*float(i),-0.2f};
                cpu.set_velocity(ca,velocity);
                gpu.set_velocity(ga,velocity);
                free_cpu[i]=ca;
                free_gpu[i]=ga;
            }
            require(schedule.sc_pcm_preps,"Transient growth fixture lacks Sc numerical ownership");
            for(std::size_t step=0u;step<2u;++step) {
                cpu.step(1.f/120.f);
                gpu.step(1.f/120.f);
                const auto current=producer->dy_launch_stats();
                require(current.actor_numerical_upload_bytes<=
                            (step==0u?free_gpu.size()*sizeof(physx_gpu::SourceDyActorNumericalNative):0u),
                    "Transient Dy growth reuploaded unchanged actor properties");
                require(current.sc_pcm_preps && current.contact_prep_upload_bytes==0u &&
                        current.contact_material_upload_bytes==0u &&
                        current.contact_source_copy_bytes==0u &&
                        current.contact_prep_storage_capacity==schedule.contact_prep_storage_capacity &&
                        current.contact_material_storage_capacity==schedule.contact_material_storage_capacity,
                    "Transient Dy growth relocated immutable contact sources");
                for(std::size_t i=0u;i<free_cpu.size();++i)
                    test::compound_compare_state(gpu.body_state(free_gpu[i]),
                        cpu.body_state(free_cpu[i]),0.003f,
                        "Free flight lost prepared or committed velocity");
            }
            const auto grown=producer->dy_launch_stats();
            require(schedule.friction_history_bytes!=0u &&
                    grown.numerical_arena_capacity>schedule.numerical_arena_capacity &&
                    grown.friction_history_bytes==schedule.friction_history_bytes &&
                    grown.friction_history_capacity==schedule.friction_history_capacity &&
                    grown.friction_history_copy_bytes==0u &&
                    producer->dy_friction_prepared_rows()==4u &&
                    grown.pcm_history_rechecks==0u &&
                    cpu.contacts().size()==1u && gpu.contacts().size()==1u,
                "Transient Dy growth replaced resident anchor history");
            test::compound_compare_state(gpu.body_state(actual[0]),
                cpu.body_state(reference[0]),0.03f,
                "Transient Dy growth changed resident contact motion");
            const auto c=cpu.solved_friction_patches();
            const auto g=gpu.solved_friction_patches();
            require(c.size()==1u && g.size()==1u &&
                    c[0].anchor_count==g[0].anchor_count &&
                    c[0].broken==g[0].broken,
                "Transient Dy growth changed resident friction publication");
            for(std::size_t i=0u;i<c[0].anchor_count;++i) {
                const auto x=c[0].anchor_impulses[i],y=g[0].anchor_impulses[i];
                require(std::fabs(x.x-y.x)<0.05f && std::fabs(x.y-y.y)<0.05f &&
                        std::fabs(x.z-y.z)<0.05f,
                    "Transient Dy growth lost retained tangent impulse");
            }
        }
    }
}

void verify_scene_normal_only_multi_patch(
    fyzz::compute::Backend backend,const char* sap,
    const char* pcm,const char* dy_shader) {
    using namespace fyzz;
    std::size_t friction_step=0u;
    auto shader=load_native_gpu_dy_shaders(backend,dy_shader);
    native::Scene cpu,gpu;
    auto owner=std::make_unique<
        physx_gpu::SourceScOwnedGpuBroadphaseNative>(
            backend,load_native_gpu_sap_shaders(backend,sap),
            128u,128u,std::nullopt,
            load_native_gpu_pcm_shaders(backend,pcm),std::move(shader));
    auto* producer=owner.get();
    gpu.set_gpu_broadphase(std::move(owner));
    const auto make=[](native::Scene& scene) {
        const auto floor=scene.add_static_box(
            {3.f,0.5f,3.f},{0.f,-0.5f,0.f});
        const auto body=scene.add_dynamic_box(
            {0.5f,0.5f,0.5f},{0.f,0.48f,0.f},1.f);
        return std::array<BodyId,2>{floor,body};
    };
    const auto a=make(cpu),b=make(gpu);
    constexpr float seconds=1.f/120.f;
    cpu.step(seconds);
    report_pcm_friction_progress("multipatch-begin",friction_step);
    gpu.step(seconds);
    report_pcm_friction_progress("multipatch-end",friction_step++);
    require(cpu.contacts().size()==1u && gpu.contacts().size()==1u &&
            producer->dy_pcm_device_contact_rows()>0u,
        "Multi-patch Sc fixture did not establish physical GPU PCM contact");
    native::GpuPcmFrictionAnchorFixture::seed_multiple_friction_patches(
        gpu,{b[0],b[1]});
    native::GpuPcmFrictionAnchorFixture::reverse_first_retained_normal(
        gpu,{b[0],b[1]});
    cpu.step(seconds);
    report_pcm_friction_progress("multipatch-begin",friction_step);
    gpu.step(seconds);
    report_pcm_friction_progress("multipatch-end",friction_step++);
    constexpr auto metadata=2u*sizeof(std::uint32_t);
    const auto full=[&] {
        return offsetof(native::GpuPcmBoxResult,points)+
            gpu.contacts().front().count*sizeof(native::GpuPcmBoxWorldPoint);
    };
    require(gpu.contacts().size()==1u &&
            producer->pcm_header_join_bytes()==metadata &&
            producer->pcm_deferred_point_bytes()==full()-metadata &&
            producer->pcm_contact_readback_bytes()==full() &&
            producer->dy_pcm_device_contact_rows()>0u &&
            producer->dy_launch_stats().retained_friction_source_bytes==
                2u*sizeof(native::GpuDyRetainedFrictionCandidate) &&
            (producer->dy_launch_stats().prewitness_retained_friction_upload_bytes+
             producer->dy_launch_stats().prewitness_retained_friction_direct_bytes)==
                2u*sizeof(native::GpuDyRetainedFrictionCandidate) &&
            (producer->dy_launch_stats().prewitness_retained_friction_upload_bytes==0u ||
             producer->dy_launch_stats().prewitness_retained_friction_direct_bytes==0u) &&
            producer->dy_launch_stats().late_retained_friction_upload_bytes==0u &&
            producer->dy_launch_stats().late_retained_friction_direct_bytes==0u &&
            native::GpuPcmFrictionAnchorFixture::
                selected_second_retained_patch(gpu) &&
            native::GpuPcmFrictionAnchorFixture::
                had_early_friction_history(gpu) &&
            native::GpuPcmFrictionAnchorFixture::
                had_compatible_friction_history(gpu),
        "Device PCM did not select the matching retained friction source");
    require(cpu.contacts().size()==gpu.contacts().size() &&
            cpu.contacts()[0].count==gpu.contacts()[0].count &&
            std::isfinite(gpu.contacts()[0].points[0].separation) &&
            std::fabs(cpu.contacts()[0].points[0].normal.y-
                      gpu.contacts()[0].points[0].normal.y)<0.02f,
        "Normal-only Sc friction correlation changed published Gu contacts");
    const auto expected=cpu.body_state(a[1]);
    const auto actual=gpu.body_state(b[1]);
    require(std::fabs(expected.position.y-actual.position.y)<0.03f &&
            std::fabs(expected.velocity.y-actual.velocity.y)<0.03f,
        "Normal-only retained PCM friction changed rigid-body response");

    // Broken historical anchors cannot participate in strong-friction
    // correlation and must not force any early normal transfer.
    native::GpuPcmFrictionAnchorFixture::seed_multiple_friction_patches(
        gpu,{b[0],b[1]},true);
    report_pcm_friction_progress("multipatch-begin",friction_step);
    gpu.step(seconds);
    report_pcm_friction_progress("multipatch-end",friction_step++);
    require(gpu.contacts().size()==1u &&
            producer->pcm_header_join_bytes()==metadata &&
            producer->pcm_deferred_point_bytes()==full()-metadata &&
            producer->pcm_contact_readback_bytes()==full() &&
            std::isfinite(gpu.contacts()[0].points[0].separation),
        "Retired Sc friction history forced an early GPU normal readback");

    // An unbroken anchor may still fail the source relative-normal
    // test. Its failed history cannot require a host normal either.
    native::GpuPcmFrictionAnchorFixture::seed_multiple_friction_patches(
        gpu,{b[0],b[1]});
    native::GpuPcmFrictionAnchorFixture::invalidate_multiple_friction_normals(
        gpu,{b[0],b[1]});
    report_pcm_friction_progress("multipatch-begin",friction_step);
    gpu.step(seconds);
    report_pcm_friction_progress("multipatch-end",friction_step++);
    require(gpu.contacts().size()==1u &&
            producer->pcm_header_join_bytes()==metadata &&
            producer->pcm_deferred_point_bytes()==full()-metadata &&
            producer->pcm_contact_readback_bytes()==full() &&
            !native::GpuPcmFrictionAnchorFixture::
                had_early_friction_history(gpu) &&
            !native::GpuPcmFrictionAnchorFixture::
                had_compatible_friction_history(gpu) &&
            std::isfinite(gpu.contacts()[0].points[0].separation),
        "Invalid cached friction normals forced an unnecessary early DMA");

    // Valid prior anchors with incompatible material do not require
    // the current Gu normal for Sc correlation.
    native::GpuPcmFrictionAnchorFixture::seed_multiple_friction_patches(
        gpu,{b[0],b[1]});
    native::GpuPcmFrictionAnchorFixture::invalidate_multiple_friction_materials(
        gpu,{b[0],b[1]});
    report_pcm_friction_progress("multipatch-begin",friction_step);
    gpu.step(seconds);
    report_pcm_friction_progress("multipatch-end",friction_step++);
    require(gpu.contacts().size()==1u &&
            producer->pcm_header_join_bytes()==metadata &&
            producer->pcm_deferred_point_bytes()==full()-metadata &&
            producer->pcm_contact_readback_bytes()==full() &&
            native::GpuPcmFrictionAnchorFixture::
                had_early_friction_history(gpu) &&
            !native::GpuPcmFrictionAnchorFixture::
                had_compatible_friction_history(gpu) &&
            std::isfinite(gpu.contacts()[0].points[0].separation),
        "Incompatible retained PCM material forced an early normal transfer");

    require(producer->dy_launch_stats().retained_friction_source_capacity>0u,
        "Retained friction candidates did not allocate source storage");
    gpu.set_position(b[1],{0.f,20.f,0.f});
    gpu.set_velocity(b[1],{0.f,0.f,0.f});
    gpu.step(seconds);
    require(gpu.contacts().empty(),
        "Separated PCM fixture retained a physical contact");
    for(unsigned frame=0u;
        frame<physx_gpu::FrameWorkingSet::contraction_frames;++frame)
        gpu.step(seconds);
    require(gpu.contacts().empty() &&
            producer->dy_launch_stats().retained_friction_source_capacity==0u,
        "Empty Dy frames retained transient friction candidate storage");

    gpu.set_position(b[1],{0.f,0.48f,0.f});
    gpu.set_velocity(b[1],{0.f,0.f,0.f});
    gpu.step(seconds);
    require(gpu.contacts().size()==1u,
        "Dy failed to restore the separated PCM contact");
    native::GpuPcmFrictionAnchorFixture::seed_multiple_friction_patches(
        gpu,{b[0],b[1]});
    gpu.step(seconds);
    require(gpu.contacts().size()==1u &&
            producer->dy_launch_stats().retained_friction_source_capacity>0u,
        "Dy failed to reuse friction candidates after idle retirement");
}

void verify_zero_touch_gpu_pcm_transfer(
    fyzz::compute::Backend backend,const char* sap,
    const char* pcm,const char* dy_shader) {
    using namespace fyzz;
    auto shader=load_native_gpu_dy_shaders(backend,dy_shader);
    native::Scene cpu,gpu;
    auto owner=std::make_unique<
        physx_gpu::SourceScOwnedGpuBroadphaseNative>(
            backend,load_native_gpu_sap_shaders(backend,sap),
            128u,128u,std::nullopt,
            load_native_gpu_pcm_shaders(backend,pcm),std::move(shader));
    auto* producer=owner.get();
    gpu.set_gpu_broadphase(std::move(owner));
    const auto add=[](native::Scene& scene) {
        const Vec3 center{1.5f,0.7f,0.f};
        scene.add_static_box({1.f,0.1f,0.1f},{0.f,0.f,0.f});
        const auto moving=scene.add_dynamic_box(
            {1.f,0.1f,0.1f},center,1.f);
        scene.set_pose(moving,center,
            Quat{0.f,0.f,-0.382683432f,0.923879533f});
        RigidBodyDynamics dynamics{};
        dynamics.gravity_enabled=false;
        scene.set_dynamics(moving,dynamics);
    };
    add(cpu);
    add(gpu);
    cpu.step(1.f/120.f);
    gpu.step(1.f/120.f);
    require(cpu.pairs().size()==1u && gpu.pairs().size()==1u &&
            cpu.contacts().empty() && gpu.contacts().empty() &&
            producer->pcm_header_join_bytes()==2u*sizeof(std::uint32_t) &&
            producer->pcm_deferred_point_bytes()==0u &&
            producer->pcm_contact_readback_bytes()==
                2u*sizeof(std::uint32_t),
        "Zero-touch GPU PCM fetched world witnesses without a contact");
}

void verify_host_primitive_pcm_solver(
    fyzz::compute::Backend backend,const char* sap,
    const char* pcm,const char* dy_shader) {
    using namespace fyzz;
    auto dy=load_native_gpu_dy_shaders(backend,dy_shader);

    native::Scene cpu,gpu;
    auto owner=std::make_unique<physx_gpu::SourceScOwnedGpuBroadphaseNative>(
        backend,load_native_gpu_sap_shaders(backend,sap),128u,128u,
        std::nullopt,load_native_gpu_pcm_shaders(backend,pcm),std::move(dy));
    auto* producer=owner.get();
    gpu.set_gpu_broadphase(std::move(owner));
    gpu.set_gpu_dy_device_admission_enabled(true);
    const auto make=[](native::Scene& scene) {
        scene.add_static_floor(0.f);
        const auto box=scene.add_dynamic_box(
            {0.5f,0.5f,0.5f},{0.f,0.48f,0.f},1.f);
        const auto sphere=scene.add_dynamic_sphere(
            0.4f,{6.f,0.38f,0.f},1.f);
        RigidBodyDynamics dynamics{};
        dynamics.gravity_enabled=false;
        scene.set_dynamics(box,dynamics);
        scene.set_dynamics(sphere,dynamics);
        return std::array<BodyId,2>{box,sphere};
    };
    const auto actual=make(gpu);
    const auto expected=make(cpu);
    constexpr float dt=1.f/120.f;
    for(unsigned frame=0u;frame<5u;++frame) {
        if(frame==2u || frame==3u) {
            const Vec3 p=frame==2u
                ?Vec3{0.f,4.f,0.f}:Vec3{0.f,0.48f,0.f};
            cpu.set_position(expected[0],p);
            gpu.set_position(actual[0],p);
        }
        const auto before_fetch=producer->stream_submission_stats();
        cpu.step(dt);
        gpu.step(dt);
        if(frame==0u) {
            native::GpuPcmFrictionAnchorFixture::
                verify_pre_witness_device_admission(gpu);
            native::GpuPcmFrictionAnchorFixture::
                verify_device_numerical_response_ownership(gpu);
            const auto stats=producer->dy_launch_stats();
            require(stats.device_packed_only &&
                    stats.device_island_indirect_dispatches==0u &&
                    stats.device_packed_indirect_dispatches==1u &&
                    stats.device_admitted_descriptors==2u &&
                    stats.dispatches==2u,
                "Primitive-only contacts lost packed device numerical admission");
            const auto packed_bytes=native::GpuPcmFrictionAnchorFixture::
                packed_contact_prep_count(gpu,stats.sc_pcm_preps)*
                    sizeof(physx_gpu::SourceDyPackedContactPrepNative);
            const std::int64_t expected_saving=
                2*std::int64_t(sizeof(native::GpuDyContactPrepPair))-
                std::int64_t(packed_bytes)-
                std::int64_t(physx_gpu::source_dy_contact_frame_bytes)-
                std::int64_t(stats.contact_material_bytes);
            require(producer->dy_contact_prep_upload_saving()==expected_saving &&
                    stats.resident_immovable_contact_bodies==2u &&
                    stats.inline_contact_body_bytes==0u,
                "Two plane contact managers retained an inline static body");
        }
        const auto& completed=producer->stream_submission_stats();
        const auto indirect=
            producer->dy_launch_stats().device_island_indirect_dispatches;
        const auto fetch_batches=
            completed.fetch_batches-before_fetch.fetch_batches;
        const auto fetch_spans=
            completed.fetch_spans-before_fetch.fetch_spans;
        const auto fetch_bytes=
            completed.fetch_bytes-before_fetch.fetch_bytes;
        const auto numerical_bytes=producer->dy_distance_transfer_bytes().second;
        require(fetch_bytes>=numerical_bytes,
            "GPU numerical readback exceeds the recorded frame transfer");
        std::cout<<"FYZZXYZZY_METRIC primitive_pcm frame="<<frame
                 <<" readback_batches="<<fetch_batches
                 <<" readback_spans="<<fetch_spans
                 <<" total_readback_bytes="<<fetch_bytes
                 <<" dy_readback_bytes="<<numerical_bytes
                 <<" indirect_dispatches="<<indirect<<'\n';
        require(producer->pcm_header_join_bytes()==
                    2u*2u*sizeof(std::uint32_t) &&
                producer->pcm_host_contact_upload_bytes()==0u &&
                producer->dy_cpu_gu_geometry_bytes()==0u &&
                producer->dy_gpu_integrated_body_count()==2u,
            "Device primitive PCM returned to host-origin numerical preparation");
        require(cpu.contacts().size()==gpu.contacts().size(),
            "Deferred primitive PCM changed the Sc touch graph");
        require(std::ranges::equal(cpu.found_contacts(),gpu.found_contacts()) &&
                std::ranges::equal(cpu.lost_contacts(),gpu.lost_contacts()),
            "Deferred primitive PCM changed touch transitions");
        if(frame==2u)
            require(cpu.contacts().size()==1u,
                "Lifted source plane-box retained its physical touch");
        else
            require(cpu.contacts().size()==2u,
                "Restored source plane-box lost its physical touch");
        for(std::size_t i=0u;i<cpu.contacts().size();++i) {
            const auto& a=cpu.contacts()[i],&b=gpu.contacts()[i];
            require(a.pair==b.pair && a.count==b.count,
                "Deferred primitive Gu manager identity changed");
            for(std::size_t j=0u;j<a.count;++j) {
                const auto& x=a.points[j],&y=b.points[j];
                require(std::fabs(x.position.x-y.position.x)<0.003f &&
                        std::fabs(x.position.y-y.position.y)<0.003f &&
                        std::fabs(x.position.z-y.position.z)<0.003f &&
                        std::fabs(x.separation-y.separation)<0.003f,
                    "Deferred primitive Gu witnesses differ");
            }
        }
    }

    // Add a general box pair between primitive sources. All three retain
    // source-ordered device PCM history across admission and retirement.
    const auto add_general=[](native::Scene& scene) {
        scene.add_static_box({0.5f,0.5f,0.5f},{50.f,5.f,0.f});
        const auto moving=scene.add_dynamic_box(
            {0.5f,0.5f,0.5f},{50.997f,5.f,0.f},1.f);
        RigidBodyDynamics no_gravity{};
        no_gravity.gravity_enabled=false;
        scene.set_dynamics(moving,no_gravity);
        return moving;
    };
    const auto cpu_general=add_general(cpu);
    const auto gpu_general=add_general(gpu);
    // The remote sphere follows the general box pair in source order.
    const auto add_remote_sphere=[](native::Scene& scene) {
        scene.add_static_sphere(0.5f,{100.f,5.f,0.f});
        const auto moving=scene.add_dynamic_sphere(
            0.5f,{100.7f,5.f,0.f},1.f);
        RigidBodyDynamics no_gravity{};
        no_gravity.gravity_enabled=false;
        scene.set_dynamics(moving,no_gravity);
    };
    add_remote_sphere(cpu);
    add_remote_sphere(gpu);
    cpu.step(dt);
    gpu.step(dt);
    require(producer->pcm_header_join_bytes()>=
                3u*2u*sizeof(std::uint32_t) &&
            producer->pcm_deferred_point_bytes()>0u &&
            producer->pcm_contact_readback_bytes()>=
                producer->pcm_header_join_bytes()+
                producer->pcm_deferred_point_bytes() &&
            producer->pcm_host_contact_upload_bytes()==0u &&
            producer->dy_cpu_gu_geometry_bytes()==0u &&
            cpu.contacts().size()==gpu.contacts().size(),
        "Device PCM did not retain primitive and general witness ownership");
    native::GpuPcmFrictionAnchorFixture::verify(cpu,gpu);
    cpu.remove(cpu_general);
    gpu.remove(gpu_general);
    cpu.step(dt);
    gpu.step(dt);
    require(producer->pcm_header_join_bytes()>0u &&
            producer->pcm_host_contact_upload_bytes()==0u &&
            cpu.contacts().size()==gpu.contacts().size(),
        "Device PCM failed to retain primitive ownership after pair retirement");
    for(std::size_t i=0u;i<cpu.contacts().size();++i) {
        const auto& a=cpu.contacts()[i],&b=gpu.contacts()[i];
        require(a.pair==b.pair && a.count==b.count,
            "PCM producer transition changed Sc contact identity");
        for(std::size_t j=0u;j<a.count;++j)
            require(std::fabs(a.points[j].separation-
                              b.points[j].separation)<0.003f,
                "PCM producer transition reused stale Gu witnesses");
    }
}

void verify_compound_actor_gpu_solver(
    fyzz::compute::Backend backend,const char* sap,const char* pcm,const char* dy_shader) {
    using namespace fyzz;
    auto shader=load_native_gpu_dy_shaders(backend,dy_shader);
    auto gpu=create_native_gpu_world(backend,load_native_gpu_sap_shaders(backend,sap),
        load_native_gpu_pcm_shaders(backend,pcm),std::move(shader),
        {.execution=ExecutionMode::NativePortableGpu,.contact_notifications=true});
    World cpu({.execution=ExecutionMode::NativeCpu,.contact_notifications=true});
    const auto verify_stage=[&](const char* name,auto&& verify) {
        fyzz::tests::measure_gpu_case("sc_pcm.compound",name,
            std::forward<decltype(verify)>(verify));
    };
    verify_stage("compound_mass_and_motion",[&]{test::compound_mass_and_motion(gpu,&cpu);});
    verify_stage("compound_contact_lifetimes",[&]{test::compound_contact_lifetimes(gpu,&cpu);});
    verify_stage("compound_default_contact_response",[&]{test::compound_default_contact_response(gpu,&cpu);});
    verify_stage("compound_joint_response",[&]{test::compound_joint_response(gpu,&cpu);});
    verify_stage("fixed_joint_response",[&]{test::fixed_joint_response(gpu,&cpu);});
    verify_stage("spherical_joint_response",[&]{test::spherical_joint_response(gpu,&cpu);});
    verify_stage("revolute_joint_response",[&]{test::revolute_joint_response(gpu,&cpu);});
    verify_stage("prismatic_joint_response",[&]{test::prismatic_joint_response(gpu,&cpu);});
    verify_stage("compound_plane_box_device_pcm",[&]{test::compound_plane_box_device_pcm(gpu,&cpu);});
    verify_stage("compound_plane_sphere_device_pcm",[&]{test::compound_plane_sphere_device_pcm(gpu,&cpu);});
    // Native GPU and CPU World APIs query the same authored attachment
    // geometry, including shapes excluded from simulation collision.
    const auto gpu_body=gpu.create_static_body({{250.f,0.f,0.f},{}});
    const auto cpu_body=cpu.create_static_body({{250.f,0.f,0.f},{}});
    const auto gpu_shape=gpu.attach_sphere_shape(gpu_body,0.5f);
    const auto cpu_shape=cpu.attach_sphere_shape(cpu_body,0.5f);
    gpu.set_shape_simulation_enabled(gpu_shape,false);
    cpu.set_shape_simulation_enabled(cpu_shape,false);
    const auto gpu_hit=gpu.raycast({247.f,0.f,0.f},{1.f,0.f,0.f},10.f);
    const auto cpu_hit=cpu.raycast({247.f,0.f,0.f},{1.f,0.f,0.f},10.f);
    require(gpu_hit && cpu_hit && gpu_hit->shape==gpu_shape &&
            cpu_hit->shape==cpu_shape &&
            std::abs(gpu_hit->distance-cpu_hit->distance)<1.e-5f &&
            std::abs(gpu_hit->normal.x+1.f)<1.e-5f,
        "Native GPU World did not expose authored scene query geometry");
    gpu.remove_body(gpu_body);
    cpu.remove_body(cpu_body);
}

void verify_gpu_free_integration(
    fyzz::compute::Backend backend,const char* sap,const char* pcm,
    const char* dy_shader) {
    using namespace fyzz;
    auto shader=load_native_gpu_dy_shaders(backend,dy_shader);

    native::Scene cpu,gpu;
    cpu.set_enhanced_determinism(true);
    gpu.set_enhanced_determinism(true);
    auto owner=std::make_unique<physx_gpu::SourceScOwnedGpuBroadphaseNative>(
        backend,load_native_gpu_sap_shaders(backend,sap),1024u,128u,std::nullopt,
        load_native_gpu_pcm_shaders(backend,pcm),std::move(shader));
    auto* producer=owner.get();
    gpu.set_gpu_broadphase(std::move(owner));

    const auto assemble=[](native::Scene& scene,ShapeId& compound_shape) {
        std::vector<BodyId> bodies;
        scene.add_static_box({1.f,0.25f,1.f},{0.f,-0.25f,0.f});
        bodies.push_back(scene.add_dynamic_box(
            {0.25f,0.25f,0.25f},{0.f,0.8f,0.f},1.f));
        scene.set_velocity(bodies.front(),{0.f,-2.5f,0.f});
        RigidBodyDynamics free_motion{};
        free_motion.gravity_enabled=false;
        free_motion.angular_damping=0.0f;
        free_motion.lock_flags=LockLinearZ|LockAngularX;
        for(unsigned i=1;i<=260u;++i) {
            const float x=3.f*static_cast<float>(i);
            const auto body=scene.add_dynamic_box(
                {0.25f,0.4f,0.6f},{x,3.f,0.f},1.f);
            bodies.push_back(body);
            RigidBodyDynamics dynamics=free_motion;
            if(i==3u)dynamics.gyroscopic_forces_enabled=true;
            if(i==14u)dynamics.retain_accelerations=true;
            scene.set_dynamics(body,dynamics);
            scene.set_velocity(body,{0.2f,0.3f,1.f});
            scene.set_angular_velocity(body,{1.f,0.2f,-0.6f});
        }
        const auto compound=scene.create_body({{0.f,3.f,4.f},{}},true);
        compound_shape=scene.attach_box(
            compound,{0.2f,0.3f,0.4f},{{-0.5f,0.f,0.f},{}});
        scene.attach_sphere(compound,0.4f,{{0.7f,0.4f,0.f},{}});
        scene.update_mass_properties(compound,1.f);
        RigidBodyDynamics damped_motion=free_motion;
        damped_motion.angular_damping=0.05f;
        scene.set_dynamics(compound,damped_motion);
        scene.set_angular_velocity(compound,{0.f,0.5f,0.9f});
        bodies.push_back(compound);
        const auto shapeless=scene.create_body({{0.f,6.f,0.f},{}},true);
        scene.set_dynamics(shapeless,damped_motion);
        scene.set_velocity(shapeless,{0.4f,-0.3f,0.f});
        bodies.push_back(shapeless);
        return bodies;
    };
    ShapeId expected_shape{},actual_shape{};
    const auto expected=assemble(cpu,expected_shape);
    const auto actual=assemble(gpu,actual_shape);
    bool touched=false,released=false;
    for(unsigned frame=0;frame<12u;++frame) {
        if(frame==3u) {
            RigidBodyDynamics clamped{};
            clamped.gravity_enabled=false;
            clamped.angular_damping=0.0f;
            clamped.lock_flags=LockLinearZ|LockAngularX|LockLinearY;
            clamped.max_linear_velocity=0.4f;
            clamped.max_angular_velocity=0.5f;
            cpu.set_dynamics(expected[15],clamped);
            gpu.set_dynamics(actual[15],clamped);
        }
        if(frame==5u) {
            const Vec3 impulse{0.4f,-0.15f,0.f};
            const Vec3 acceleration{0.f,-1.0f,0.f};
            const Vec3 torque{0.f,0.15f,0.05f};
            for(auto* scene:{&cpu,&gpu}) {
                const auto& ids=scene==&cpu?expected:actual;
                scene->add_spatial_velocity_mod(ids[10],impulse,ForceMode::Impulse,false);
                scene->add_spatial_velocity_mod(ids[11],acceleration,ForceMode::Acceleration,false);
                scene->add_spatial_velocity_mod(ids[12],torque,ForceMode::VelocityChange,true);
                scene->add_spatial_velocity_mod(ids[13],torque,ForceMode::Force,true);
                scene->add_spatial_velocity_mod(ids[14],acceleration,ForceMode::Acceleration,false);
            }
        }
        if(frame==7u) {
            // An authored change to a steady free body must overwrite the
            // previous GPU velocity without changing its stable actor ID.
            cpu.set_velocity(expected[2],{1.f,0.7f,1.f});
            gpu.set_velocity(actual[2],{1.f,0.7f,1.f});
        }
        if(frame==8u) {
            for(auto* scene:{&cpu,&gpu}) {
                const auto id=scene==&cpu?expected[2]:actual[2];
                auto angular=scene->body_state(id).angular_velocity;
                angular.z=-0.8f;
                scene->set_angular_velocity(id,angular);
            }
        }
        if(frame==4u) {
            // Change the compound's mass and principal frame independently
            // of the unchanged actors' resident metadata.
            const Transform edited{{-0.35f,0.1f,0.05f},{}};
            cpu.set_shape_local_pose(expected_shape,edited);
            gpu.set_shape_local_pose(actual_shape,edited);
            cpu.update_mass_properties(expected[expected.size()-2u],1.25f);
            gpu.update_mass_properties(actual[actual.size()-2u],1.25f);
            require(!producer->gpu_dy_actor_metadata().contains(
                        actual[actual.size()-2u]) &&
                    producer->gpu_dy_actor_metadata().contains(actual[15]),
                "Compound mass edit did not invalidate only its own metadata");
        }
        if(frame)
            native::GpuPcmFrictionAnchorFixture::poison_integration_scratch(gpu);
        if(touched && !released) {
            cpu.set_position(expected.front(),{0.f,2.f,0.f});
            gpu.set_position(actual.front(),{0.f,2.f,0.f});
            cpu.set_velocity(expected.front(),{0.f,1.f,0.f});
            gpu.set_velocity(actual.front(),{0.f,1.f,0.f});
            released=true;
        }
        const auto accurate_nodes=gpu.active_accurate_nodes().data();
        const auto speculative_nodes=gpu.active_speculative_nodes().data();
        const auto accurate_islands=gpu.active_accurate_islands().data();
        const auto speculative_islands=gpu.active_speculative_islands().data();
        cpu.step(1.f/30.f);
        gpu.step(1.f/30.f);
        for(std::size_t i=1u;i<actual.size();++i)
            require(gpu.body_state(actual[i]).velocity.z==0.0f,
                "GPU Dy published a nonzero locked linear velocity");
        if(frame>=3u)
            require(gpu.body_state(actual[15]).velocity.y==0.0f,
                "GPU Dy did not apply the authored linear lock mutation");
        if(frame)
            native::GpuPcmFrictionAnchorFixture::verify_integration_scratch_reused(gpu);
        if(frame==1u)
            require(gpu.active_accurate_nodes().data()==accurate_nodes &&
                    gpu.active_speculative_nodes().data()==speculative_nodes &&
                    gpu.active_accurate_islands().data()==accurate_islands &&
                    gpu.active_speculative_islands().data()==speculative_islands,
                "Unchanged active lists rotated their published storage");
        require(producer->dy_distance_dispatch_count()==frame+1u &&
                producer->dy_gpu_integrated_body_count()==actual.size() &&
                producer->dy_upload_span_count()==1u,
                "GPU Dy did not integrate every active body in one upload batch");
        if(frame==1u) {
            require(native::GpuPcmFrictionAnchorFixture::
                        prewitness_actor_bypasses(gpu)>=actual.size()-1u,
                "Resident responding actors retained pre-witness payload preparation");
            for(const auto id:actual) {
                native::GpuPcmFrictionAnchorFixture::verify_motion_reuse(
                    gpu,id,native::gpu_dy_actor_motion_mask);
                native::GpuPcmFrictionAnchorFixture::verify_force_source(gpu,id,0u);
            }
        }
        if(frame==5u) {
            using F=native::GpuPcmFrictionAnchorFixture;
            F::verify_force_source(gpu,actual[11],16u);
            F::verify_force_source(gpu,actual[12],384u);
            F::verify_force_source(gpu,actual[14],16u);
        }
        if(frame==6u) {
            using F=native::GpuPcmFrictionAnchorFixture;
            F::verify_force_source(gpu,actual[11],0u);
            F::verify_force_source(gpu,actual[12],0u);
            F::verify_force_source(gpu,actual[14],16u);
        }
        if(frame==7u || frame==8u)
            native::GpuPcmFrictionAnchorFixture::verify_motion_reuse(
                gpu,actual[2],native::gpu_dy_reuse_actor_pose);
        const auto resident=producer->dy_resident_pose_count();
        const auto metadata=producer->dy_launch_stats();
        require(metadata.actor_view_bytes==
                    (std::size_t(*std::max_element(actual.begin(),actual.end()))+1u)*
                        sizeof(physx_gpu::SourceDyActorLocalNative) &&
                metadata.joint_view_bytes==0u &&
                metadata.integration_record_bytes==
                    actual.size()*sizeof(physx_gpu::SourceDyPackedIntegrationNative),
            "Free integration view exceeds its current actor sources");
        require(metadata.integration_admission_materializations==actual.size() &&
                metadata.integration_admission_visits==actual.size() &&
                metadata.integration_packing_visits==actual.size() &&
                metadata.integration_source_bytes==actual.size()*sizeof(native::GpuDySourceIdentity) &&
                (frame!=0u || metadata.actor_numerical_property_reads==actual.size()) &&
                (frame!=1u || metadata.actor_numerical_property_reads==0u) &&
                metadata.integration_record_upload_bytes<=metadata.integration_record_bytes &&
                (frame!=0u ||
                 (metadata.integration_record_upload_bytes==metadata.integration_record_bytes &&
                  metadata.integration_record_upload_spans==1u)) &&
                (frame!=1u || (metadata.integration_payload_reads==0u &&
                 metadata.resident_integration_records>=actual.size()-1u)) &&
                (frame!=2u || metadata.unchanged_integration_records>=actual.size()-2u) &&
                (frame!=0u || metadata.actor_numerical_upload_bytes==
                    actual.size()*sizeof(physx_gpu::SourceDyActorNumericalNative)) &&
                (frame!=1u || (metadata.actor_numerical_upload_bytes==0u &&
                 metadata.actor_numerical_reuses==actual.size())) &&
                (frame!=3u || metadata.actor_numerical_upload_bytes>=
                    sizeof(physx_gpu::SourceDyActorNumericalNative)),
            "Resident Dy numerical preparation retained redundant authored payloads");
        require(metadata.device_preintegrated_bodies==actual.size() &&
                metadata.device_sleep_bodies==actual.size() &&
                metadata.actor_publication_mirror_bytes==0u &&
                metadata.sleep_readback_bytes==
                    actual.size()*sizeof(native::GpuDySleepState) &&
                metadata.free_velocity_readback_bytes<=
                    actual.size()*sizeof(physx_gpu::SourceDyPreparedVelocityNative) &&
                (frame<5u?metadata.force_mod_upload_bytes==0u
                         :metadata.force_mod_upload_bytes>0u),
            "GPU Dy did not prepare rigid velocities and force streams");
        constexpr auto velocity_bytes=
            sizeof(physx_gpu::SourceDyPreparedVelocityNative);
        require(metadata.prepared_velocity_updated_bodies+
                    metadata.resident_velocity_reuses==actual.size() &&
                metadata.prepared_velocity_upload_bytes>=
                    metadata.prepared_velocity_updated_bodies*sizeof(float) &&
                metadata.prepared_velocity_upload_bytes<=
                    metadata.prepared_velocity_updated_bodies*velocity_bytes &&
                (frame==0u
                    ? metadata.prepared_velocity_upload_bytes==
                          actual.size()*velocity_bytes &&
                      metadata.resident_velocity_reuses==0u
                    : metadata.resident_velocity_reuses>=
                          (frame==7u?259u:260u)) &&
                (frame==0u || metadata.prepared_velocity_updated_bodies==0u ||
                 metadata.prepared_velocity_upload_bytes<
                     metadata.prepared_velocity_updated_bodies*velocity_bytes) &&
                (frame!=7u ||
                 (metadata.prepared_velocity_updated_bodies==1u &&
                  metadata.prepared_velocity_upload_bytes==3u*sizeof(float))) &&
                (frame!=8u ||
                 (metadata.prepared_velocity_updated_bodies==1u &&
                  metadata.prepared_velocity_upload_bytes==sizeof(float))),
            "Native Dy did not retain and compact exact GPU velocities");
        const auto resident_record_bytes=
            sizeof(physx_gpu::SourceDyActorLocalNative);
        const auto mass_frame_edits=(frame==3u || frame==4u)?1u:0u;
        const auto actor_upload_bytes=metadata.actor_local_upload_bytes+
            metadata.prewitness_actor_local_upload_bytes;
        if(frame==3u || frame==4u)
            require(metadata.prewitness_actor_local_upload_bytes>=
                        offsetof(physx_gpu::SourceDyActorLocalNative,
                                 linear_velocity),
                "Active free-flight actor metadata waited for the Dy join");
        const auto actor_upload_spans=metadata.actor_local_upload_spans+
            metadata.prewitness_actor_local_upload_spans;
        const auto transfer_error=
            std::string{"Source Dy actor-state refresh exceeded authored changes: frame="}+
            std::to_string(frame)+
            " bytes="+std::to_string(actor_upload_bytes)+
            " reuses="+std::to_string(metadata.reused_actor_local_poses)+
            " spans="+std::to_string(actor_upload_spans);
        require((frame==0u
                    ? actor_upload_bytes==
                          actual.size()*resident_record_bytes &&
                      actor_upload_spans>=1u && actor_upload_spans<=3u &&
                      metadata.reused_actor_local_poses==0u
                    : metadata.reused_actor_local_poses==
                          actual.size()-mass_frame_edits &&
                      actor_upload_bytes%sizeof(float)==0u &&
                      actor_upload_bytes<=6u*resident_record_bytes &&
                      actor_upload_spans<=12u &&
                      (mass_frame_edits==0u ||
                       actor_upload_bytes>=offsetof(
                           physx_gpu::SourceDyActorLocalNative,
                           linear_velocity))),
            transfer_error.c_str());
        require(resident<=actual.size() &&
                producer->dy_host_pose_upload_bytes()==0u &&
                (frame==0u?resident==0u:resident>=260u),
                "GPU Dy did not retain authorized Sc poses across frames");
        if(frame==1u)
            require(resident==actual.size(),
                "Shape-less native rigid actor did not reuse its GPU world pose");
        require(cpu.contacts().size()==gpu.contacts().size(),
                "Device-integrated free body changed contact admission");
        const bool contacts=producer->dy_pcm_device_contact_rows()!=0u;
        const auto schedule=producer->dy_launch_stats();
        require(schedule.device_world_inertia_bodies<=actual.size() &&
                (!contacts || schedule.device_world_inertia_bodies>0u),
            "Contact-only native Dy skipped resident world-inertia preparation");
        if(contacts) {
            require(!released &&
                    schedule.dispatches==2u+schedule.compact_color_dispatches+
                        schedule.device_packed_indirect_dispatches+
                        schedule.compact_integration_dispatches+
                        schedule.compact_preparation_dispatches+schedule.independent_dispatches &&
                    schedule.compact_integration_dispatches==1u &&
                    schedule.compact_preparation_dispatches==1u &&
                    schedule.independent_dispatches==1u &&
                    schedule.device_initialization_dispatches==0u &&
                    schedule.device_initialized_bodies>0u &&
                    schedule.device_world_motion_bodies>0u &&
                    schedule.device_world_motion_bodies<=
                        schedule.device_initialized_bodies &&
                    schedule.device_body_upload_bytes==0u,
                    "Mixed Dy skipped device initialization, PGS or free-body integration");
            touched=true;
        } else {
            require(schedule.dispatches==1u &&
                    schedule.device_initialized_bodies==0u &&
                    schedule.device_world_motion_bodies==0u &&
                    producer->dy_distance_transfer_bytes().second==
                        actual.size()*
                            (sizeof(native::GpuDyIntegratedPose)+
                             sizeof(physx_gpu::SourceDyPreparedVelocityNative)+
                             sizeof(native::GpuDySleepState)),
                    "Free-only Dy staged solver rows or dispatched PGS");
        }
        if(frame>0u)
            require(producer->last_frame().device_cached_box_count>=262u,
                    "Free body or compound shape lost resident bounds");
        for(std::size_t i=0;i<actual.size();++i) {
            test::compound_compare_state(gpu.body_state(actual[i]),
                cpu.body_state(expected[i]),0.002f,
                "GPU Dy free or transitioning body");
            require(std::fabs(cpu.body_wake_counter(expected[i])-
                              gpu.body_wake_counter(actual[i]))<0.0005f &&
                    cpu.body_ready_for_sleep(expected[i])==
                        gpu.body_ready_for_sleep(actual[i]),
                "GPU Dy sleep energy or wake-counter arbitration diverged");
        }
        // Query a moving, rotating body after Dy has published its pose.
        // The ray crosses the body's center, independent of its rotation.
        const auto cpu_position=cpu.body_state(expected[1]).position;
        const auto gpu_position=gpu.body_state(actual[1]).position;
        const auto cpu_hit=cpu.raycast(
            {cpu_position.x,cpu_position.y+2.f,cpu_position.z},
            {0.f,-1.f,0.f},3.f);
        const auto gpu_hit=gpu.raycast(
            {gpu_position.x,gpu_position.y+2.f,gpu_position.z},
            {0.f,-1.f,0.f},3.f);
        require(cpu_hit && gpu_hit &&
                cpu_hit->body==expected[1] && gpu_hit->body==actual[1] &&
                std::abs(cpu_hit->distance-gpu_hit->distance)<0.005f,
            "Device-integrated rigid pose did not publish its scene query");
    }
    require(touched && released,"Free body did not enter and leave GPU PCM response");
    // A retired Sc BodyId must never supply the metadata for a newly
    // admitted actor, even when the source device pool grows this frame.
    cpu.remove(expected.back());
    gpu.remove(actual.back());
    const auto replacement_cpu=cpu.add_dynamic_box(
        {0.2f,0.3f,0.4f},{1250.f,5.f,0.f},1.f);
    const auto replacement_gpu=gpu.add_dynamic_box(
        {0.2f,0.3f,0.4f},{1250.f,5.f,0.f},1.f);
    RigidBodyDynamics replacement_dynamics{};
    replacement_dynamics.gravity_enabled=false;
    cpu.set_dynamics(replacement_cpu,replacement_dynamics);
    gpu.set_dynamics(replacement_gpu,replacement_dynamics);
    cpu.step(1.f/30.f);
    gpu.step(1.f/30.f);
    const auto after_replacement=producer->dy_launch_stats();
    require(after_replacement.prepared_velocity_updated_bodies+
                after_replacement.resident_velocity_reuses==actual.size() &&
            after_replacement.prepared_velocity_upload_bytes<=
                after_replacement.prepared_velocity_updated_bodies*
                    sizeof(physx_gpu::SourceDyPreparedVelocityNative),
        "Retired native body contaminated resident velocity publication");
    require(after_replacement.actor_local_upload_bytes+
                after_replacement.prewitness_actor_local_upload_bytes==
                    sizeof(physx_gpu::SourceDyActorLocalNative) &&
            after_replacement.actor_local_upload_spans+
                after_replacement.prewitness_actor_local_upload_spans==1u &&
            after_replacement.reused_actor_local_poses==actual.size()-1u,
        "GPU Dy retired actor metadata leaked into newly admitted rigid");
    test::compound_compare_state(
        gpu.body_state(replacement_gpu),cpu.body_state(replacement_cpu),
        0.002f,"Resident GPU Dy actor replacement");

    // The source wake counter must reach IslandSim readiness on device,
    // then accept an authored wake without replaying old accumulators.
    const auto idle_cpu=cpu.add_dynamic_box(
        {0.2f,0.2f,0.2f},{2200.f,5.f,0.f},1.f);
    const auto idle_gpu=gpu.add_dynamic_box(
        {0.2f,0.2f,0.2f},{2200.f,5.f,0.f},1.f);
    RigidBodyDynamics idle_dynamics{};
    idle_dynamics.gravity_enabled=false;
    idle_dynamics.linear_damping=0.0f;
    idle_dynamics.angular_damping=0.0f;
    cpu.set_dynamics(idle_cpu,idle_dynamics);
    gpu.set_dynamics(idle_gpu,idle_dynamics);
    bool reached_sleep=false;
    for(unsigned frame=0u;frame<16u;++frame) {
        cpu.step(1.f/30.f);
        gpu.step(1.f/30.f);
        require(std::fabs(cpu.body_wake_counter(idle_cpu)-
                          gpu.body_wake_counter(idle_gpu))<0.0005f &&
                cpu.body_ready_for_sleep(idle_cpu)==
                    gpu.body_ready_for_sleep(idle_gpu) &&
                cpu.body_is_sleeping(idle_cpu)==
                    gpu.body_is_sleeping(idle_gpu),
            "GPU Dy idle wake-counter or island sleep transition diverged");
        reached_sleep|=cpu.body_is_sleeping(idle_cpu);
    }
    require(reached_sleep,
        "Source idle rigid did not reach IslandSim deactivation");
    cpu.set_velocity(idle_cpu,{0.1f,0.f,0.f});
    gpu.set_velocity(idle_gpu,{0.1f,0.f,0.f});
    cpu.step(1.f/30.f);
    gpu.step(1.f/30.f);
    require(!gpu.body_is_sleeping(idle_gpu) &&
            std::fabs(cpu.body_wake_counter(idle_cpu)-
                      gpu.body_wake_counter(idle_gpu))<0.0005f,
        "GPU Dy did not restore resident sleep state on authored wake");
    test::compound_compare_state(
        gpu.body_state(idle_gpu),cpu.body_state(idle_cpu),0.002f,
        "Resident GPU Dy sleep-to-wake response");
}

void verify_gpu_wide_island_solver(
    fyzz::compute::Backend backend,const char* sap,const char* pcm,
    const char* dy_shader,unsigned connected_bodies,bool diagnose=false,
    bool disable_friction=false,bool disable_strong_friction=false) {
    using namespace fyzz;
    auto shader=load_native_gpu_dy_shaders(backend,dy_shader);
    std::optional<NativeGpuDyShaders> diagnostic_shader;
    if(diagnose)diagnostic_shader=shader;

    native::Scene cpu,gpu;
    cpu.set_enhanced_determinism(true);
    gpu.set_enhanced_determinism(true);
    auto owner=std::make_unique<physx_gpu::SourceScOwnedGpuBroadphaseNative>(
        backend,load_native_gpu_sap_shaders(backend,sap),
        connected_bodies>768u ? 32768u : 4096u,128u,std::nullopt,
        load_native_gpu_pcm_shaders(backend,pcm),std::move(shader));
    auto* producer=owner.get();
    gpu.set_gpu_broadphase(std::move(owner));
    std::unique_ptr<native::Scene> pcm_cpu_dy;
    if(diagnose) {
        pcm_cpu_dy=std::make_unique<native::Scene>();
        pcm_cpu_dy->set_enhanced_determinism(true);
        pcm_cpu_dy->set_gpu_broadphase(
            std::make_unique<physx_gpu::SourceScOwnedGpuBroadphaseNative>(
                backend,load_native_gpu_sap_shaders(backend,sap),
                connected_bodies>768u ? 32768u : 4096u,128u,
                std::nullopt,load_native_gpu_pcm_shaders(backend,pcm),
                std::move(*diagnostic_shader)));
        pcm_cpu_dy->set_gpu_dy_enabled(false);
    }

    struct Assembly {
        std::vector<BodyId> bodies;
        ConstraintId split_joint=0;
    };
    const auto assemble=[connected_bodies,disable_friction,disable_strong_friction](
        native::Scene& scene) {
        Assembly out;
        const auto chain=[&](unsigned count,float z,std::uint8_t pos,std::uint8_t vel) {
            RigidBodyDynamics dynamics;
            dynamics.position_iterations=pos;
            dynamics.velocity_iterations=vel;
            BodyId previous=0;
            for(unsigned i=0;i<count;++i) {
                const float x=1.25f*static_cast<float>(i);
                scene.add_static_box({0.55f,0.25f,0.55f},{x,-0.25f,z});
                const auto body=scene.add_dynamic_box(
                    {0.4f,0.5f,0.4f},{x,0.48f,z},1.0f);
                out.bodies.push_back(body);
                if(disable_friction || disable_strong_friction) {
                    Material material{};
                    material.disable_friction=disable_friction;
                    material.disable_strong_friction=disable_strong_friction;
                    scene.set_material(body,material);
                }
                scene.set_dynamics(body,dynamics);
                scene.set_velocity(body,{0.08f,0.0f,i%2u ? -0.06f : 0.06f});
                if(i) {
                    const auto joint=i%64u==24u
                        ? scene.create_prismatic_constraint(previous,body,
                            {{0.625f,0.12f,0.0f},{}},{{-0.625f,0.12f,0.0f},{}})
                        : i%32u==12u
                        ? scene.create_revolute_constraint(previous,body,
                            {{0.625f,0.12f,0.0f},{}},{{-0.625f,0.12f,0.0f},{}})
                        : i%16u==4u
                        ? scene.create_spherical_constraint(previous,body,
                            {{0.625f,0.12f,0.0f},{}},{{-0.625f,0.12f,0.0f},{}})
                        : i%8u==0u
                            ? scene.create_fixed_constraint(previous,body,
                                {{0.625f,0.12f,0.0f},{}},{{-0.625f,0.12f,0.0f},{}})
                        : scene.create_anchored_distance_constraint(
                            previous,body,{0.1f,0.12f,0.0f},{-0.1f,-0.08f,0.0f},1.04f);
                    if(count==640u && i==count/2u)out.split_joint=joint;
                }
                previous=body;
            }
        };
        chain(connected_bodies,0.0f,5u,2u);
        chain(640u,4.0f,3u,2u);
        chain(2u,8.0f,4u,1u);
        return out;
    };
    const auto expected=assemble(cpu);
    const auto actual=assemble(gpu);
    std::optional<Assembly> diagnostic;
    if(pcm_cpu_dy)diagnostic=assemble(*pcm_cpu_dy);
    for(unsigned frame=0;frame<4u;++frame) {
        if(frame==2u) {
            cpu.retire_constraint(expected.split_joint);
            gpu.retire_constraint(actual.split_joint);
            if(pcm_cpu_dy)
                pcm_cpu_dy->retire_constraint(diagnostic->split_joint);
        }
        constexpr float dt=1.0f/120.0f;
        cpu.step(dt);
        if(pcm_cpu_dy)pcm_cpu_dy->step(dt);
        try {
            gpu.step(dt);
        } catch(const std::exception&) {
            std::cerr<<"Wide Dy island rejected frame "<<frame
                     <<" with "<<connected_bodies<<" connected bodies\n";
            throw;
        }
        const auto schedule=producer->dy_launch_stats();
        require(schedule.device_colored_tasks>=1u &&
                schedule.device_colored_descriptors>=connected_bodies &&
                schedule.host_degree_scanned_descriptors>=connected_bodies-2u &&
                schedule.device_joint_input_rows>=connected_bodies/2u &&
                schedule.device_joint_geometry_count>=connected_bodies/2u &&
                schedule.joint_row_input_bytes==0u &&
                schedule.compact_joint_source_bytes==
                    schedule.device_joint_geometry_count*24u &&
                schedule.joint_numerical_bytes==schedule.device_joint_input_rows*52u,
            "Wide Dy task lost compact device joint preparation or coloring");
        // Once the assembly moves, individual supports can lose touch.
        // Joint connectivity must still supply a wide partition.
        const auto width=frame==0u?connected_bodies-2u:connected_bodies/2u;
        const auto partition_groups=(width+127u)/128u;
        require(gpu.largest_accurate_island_size()==connected_bodies &&
                schedule.wide_tasks==(frame<2u?2u:1u) &&
                schedule.max_partition_groups>=partition_groups &&
                schedule.max_partition_groups<=
                    (connected_bodies+127u)/128u &&
                schedule.tile_bytes<=schedule.device_colored_descriptors*
                    sizeof(native::GpuDyDistanceDescriptor) &&
                schedule.dispatches>6u &&
                schedule.constraint_preparation_dispatches==1u &&
                schedule.device_partition_tile_bytes>0u &&
                schedule.device_partition_indirect_dispatches>0u &&
                schedule.device_initialization_dispatches==0u,
                "Connected Dy islands did not execute tiled conflict partitions");
        require(schedule.device_generated_bytes==
                    schedule.device_colored_descriptors*
                        (sizeof(native::GpuDyDistanceDescriptor)+
                         sizeof(std::uint32_t)) &&
                schedule.device_source_descriptors==
                    schedule.device_colored_descriptors &&
                schedule.source_descriptor_upload_bytes<=
                    schedule.device_colored_descriptors*
                        sizeof(std::uint32_t),
                "Source Sc did not materialize Dy descriptors on the device");
        require(schedule.device_upload_batches==1u &&
                producer->dy_upload_span_count()==1u &&
                schedule.aliased_partition_scratch_bytes>0u &&
                schedule.omitted_partition_scratch_bytes==
                    schedule.device_colored_descriptors*16u+
                    schedule.device_initialized_bodies*12u &&
                producer->dy_gpu_integrated_body_count()==actual.bodies.size() &&
                producer->dy_pcm_device_contact_rows()>=actual.bodies.size() &&
                producer->dy_cpu_gu_geometry_bytes()==0u,
                "Wide island lost GPU contact preparation or body integration");
        if(pcm_cpu_dy) {
            const auto max_axis_error=[](Vec3 a,Vec3 b) {
                return std::max({std::abs(double(a.x)-b.x),
                                 std::abs(double(a.y)-b.y),
                                 std::abs(double(a.z)-b.z)});
            };
            const auto max_force_error=[](auto lhs,auto rhs) {
                if(lhs.size()!=rhs.size())return -1.0;
                double difference=0.0;
                for(std::size_t k=0;k<lhs.size();++k)
                    difference=std::max(difference,
                        std::abs(double(lhs[k])-double(rhs[k])));
                return difference;
            };
            struct FrictionDifference {
                double impulse=0.0,anchor_position=0.0;
                std::size_t count_mismatch=0u,broken_mismatch=0u;
            };
            const auto friction_difference=[&](auto lhs,auto rhs) {
                FrictionDifference result{};
                if(lhs.size()!=rhs.size()) {
                    result.count_mismatch=std::max(lhs.size(),rhs.size());
                    return result;
                }
                for(std::size_t k=0u;k<lhs.size();++k) {
                    const auto& a=lhs[k];
                    const auto& b=rhs[k];
                    if(a.pair!=b.pair || a.anchor_count!=b.anchor_count) {
                        ++result.count_mismatch;
                        continue;
                    }
                    if(a.broken!=b.broken)++result.broken_mismatch;
                    for(std::size_t n=0u;n<a.anchor_count;++n) {
                        result.anchor_position=std::max(
                            result.anchor_position,
                            max_axis_error(a.anchor_positions[n],
                                           b.anchor_positions[n]));
                        const auto& x=a.anchor_impulses[n];
                        const auto& y=b.anchor_impulses[n];
                        result.impulse=std::max({
                            result.impulse,std::abs(x.x-y.x),
                            std::abs(x.y-y.y),std::abs(x.z-y.z)});
                    }
                }
                return result;
            };
            struct ContactDifference {
                double position=0.0,normal=0.0,separation=0.0;
                std::size_t topology_mismatches=0u;
            };
            const auto contact_difference=[&](auto lhs,auto rhs) {
                ContactDifference result{};
                if(lhs.size()!=rhs.size()) {
                    result.topology_mismatches=std::max(lhs.size(),rhs.size());
                    return result;
                }
                for(std::size_t k=0u;k<lhs.size();++k) {
                    const auto& a=lhs[k];
                    const auto& b=rhs[k];
                    if(a.pair!=b.pair || a.count!=b.count) {
                        ++result.topology_mismatches;
                        continue;
                    }
                    for(std::size_t j=0u;j<a.count;++j) {
                        result.position=std::max(result.position,
                            max_axis_error(a.points[j].position,b.points[j].position));
                        result.normal=std::max(result.normal,
                            max_axis_error(a.points[j].normal,b.points[j].normal));
                        result.separation=std::max(result.separation,
                            std::abs(double(a.points[j].separation)-
                                     double(b.points[j].separation)));
                    }
                }
                return result;
            };
            const auto contact_geometry=contact_difference(
                cpu.contacts(),pcm_cpu_dy->contacts());
            const auto solver_geometry=contact_difference(
                pcm_cpu_dy->contacts(),gpu.contacts());
            const auto contact_friction=friction_difference(
                cpu.solved_friction_patches(),
                pcm_cpu_dy->solved_friction_patches());
            const auto solver_friction=friction_difference(
                pcm_cpu_dy->solved_friction_patches(),
                gpu.solved_friction_patches());
            double contact_linear=0.0,contact_angular=0.0;
            double dy_linear=0.0,dy_angular=0.0;
            double contact_position=0.0,dy_position=0.0;
            for(std::size_t i=0;i<actual.bodies.size();++i) {
                const auto reference=cpu.body_state(expected.bodies[i]);
                const auto contact=pcm_cpu_dy->body_state(diagnostic->bodies[i]);
                const auto solved=gpu.body_state(actual.bodies[i]);
                contact_position=std::max(contact_position,
                    max_axis_error(reference.position,contact.position));
                contact_linear=std::max(contact_linear,
                    max_axis_error(reference.velocity,contact.velocity));
                contact_angular=std::max(contact_angular,
                    max_axis_error(reference.angular_velocity,
                                   contact.angular_velocity));
                dy_position=std::max(dy_position,
                    max_axis_error(contact.position,solved.position));
                dy_linear=std::max(dy_linear,
                    max_axis_error(contact.velocity,solved.velocity));
                dy_angular=std::max(dy_angular,
                    max_axis_error(contact.angular_velocity,
                                   solved.angular_velocity));
            }
            std::cout<<"FYZZXYZZY_METRIC suite=sc_pcm"
                     <<" case=wide_islands_diagnose frame="<<frame
                     <<" connected_bodies="<<connected_bodies
                     <<" disable_friction="<<disable_friction
                     <<" disable_strong_friction="<<disable_strong_friction
                     <<" cpu_vs_pcm_position="<<contact_position
                     <<" cpu_vs_pcm_linear="<<contact_linear
                     <<" cpu_vs_pcm_angular="<<contact_angular
                     <<" pcm_vs_gpu_position="<<dy_position
                     <<" pcm_vs_gpu_linear="<<dy_linear
                     <<" pcm_vs_gpu_angular="<<dy_angular
                     <<" cpu_vs_pcm_normal_force="<<max_force_error(
                         cpu.solved_normal_impulses(),
                         pcm_cpu_dy->solved_normal_impulses())
                     <<" pcm_vs_gpu_normal_force="<<max_force_error(
                         pcm_cpu_dy->solved_normal_impulses(),
                         gpu.solved_normal_impulses())
                     <<" cpu_vs_pcm_contact_position="<<contact_geometry.position
                     <<" pcm_vs_gpu_contact_position="<<solver_geometry.position
                     <<" cpu_vs_pcm_contact_normal="<<contact_geometry.normal
                     <<" pcm_vs_gpu_contact_normal="<<solver_geometry.normal
                     <<" cpu_vs_pcm_contact_separation="<<contact_geometry.separation
                     <<" pcm_vs_gpu_contact_separation="<<solver_geometry.separation
                     <<" cpu_vs_pcm_contact_topology_mismatch="<<contact_geometry.topology_mismatches
                     <<" pcm_vs_gpu_contact_topology_mismatch="<<solver_geometry.topology_mismatches
                     <<" cpu_vs_pcm_friction_impulse="<<contact_friction.impulse
                     <<" pcm_vs_gpu_friction_impulse="<<solver_friction.impulse
                     <<" cpu_vs_pcm_anchor_position="<<contact_friction.anchor_position
                     <<" pcm_vs_gpu_anchor_position="<<solver_friction.anchor_position
                     <<" cpu_vs_pcm_friction_count_mismatch="<<contact_friction.count_mismatch
                     <<" pcm_vs_gpu_friction_count_mismatch="<<solver_friction.count_mismatch
                     <<" cpu_vs_pcm_friction_broken_mismatch="<<contact_friction.broken_mismatch
                     <<" pcm_vs_gpu_friction_broken_mismatch="<<solver_friction.broken_mismatch
                     <<" cpu_contacts="<<cpu.contacts().size()
                     <<" pcm_contacts="<<pcm_cpu_dy->contacts().size()
                     <<" gpu_contacts="<<gpu.contacts().size()<<'\n';
        }
        for(std::size_t i=0;i<actual.bodies.size();++i) {
            const auto actual_state=gpu.body_state(actual.bodies[i]);
            const auto expected_state=cpu.body_state(expected.bodies[i]);
            try {
                test::compound_compare_state(
                    actual_state,expected_state,0.002f,
                    "Tiled Dy mixed contact and joint island");
            } catch(const std::runtime_error&) {
                const auto actual_forces=gpu.solved_normal_impulses();
                const auto expected_forces=cpu.solved_normal_impulses();
                double max_force_difference=0.0;
                if(actual_forces.size()==expected_forces.size())
                    for(std::size_t k=0;k<actual_forces.size();++k)
                        max_force_difference=std::max(
                            max_force_difference,
                            std::abs(actual_forces[k]-expected_forces[k]));
                std::cout<<"FYZZXYZZY_METRIC suite=sc_pcm case=wide_islands"
                         <<" phase=state_mismatch"
                         <<" frame="<<frame<<" body_index="<<i
                         <<" gpu_angular=("
                         <<actual_state.angular_velocity.x<<","
                         <<actual_state.angular_velocity.y<<","
                         <<actual_state.angular_velocity.z<<")"
                         <<" cpu_angular=("
                         <<expected_state.angular_velocity.x<<","
                         <<expected_state.angular_velocity.y<<","
                         <<expected_state.angular_velocity.z<<")"
                         <<" gpu_contacts="<<gpu.contacts().size()
                         <<" cpu_contacts="<<cpu.contacts().size()
                         <<" gpu_normal_rows="<<actual_forces.size()
                         <<" cpu_normal_rows="<<expected_forces.size()
                         <<" max_normal_force_error="
                         <<max_force_difference<<'\n';
                if(pcm_cpu_dy) {
                    const auto intermediate=pcm_cpu_dy->body_state(diagnostic->bodies[i]);
                    std::cout<<"FYZZXYZZY_METRIC suite=sc_pcm case=wide_islands_diagnose"
                             <<" phase=state_mismatch frame="<<frame
                             <<" body_index="<<i
                             <<" pcm_linear=("
                             <<intermediate.velocity.x<<","
                             <<intermediate.velocity.y<<","
                             <<intermediate.velocity.z<<")"
                             <<" pcm_angular=("
                             <<intermediate.angular_velocity.x<<","
                             <<intermediate.angular_velocity.y<<","
                             <<intermediate.angular_velocity.z<<")\n";
                }
                throw;
            }
        }
        if(frame==0u)
            std::cout<<"FYZZXYZZY_METRIC suite=sc_pcm case=wide_islands"
                     <<" bodies="<<actual.bodies.size()
                     <<" wide_tasks="<<schedule.wide_tasks
                     <<" max_partition_groups="<<schedule.max_partition_groups
                     <<" dy_dispatches="<<schedule.dispatches
                     <<" tile_bytes="<<schedule.tile_bytes<<'\n';
    }
}

// A chain of zero-response contacts shares an accurate island with
// responding joint bodies, but its contact-only actors do not enter
// the Dy integration-writeback ordinal list. Every colored descriptor
// must still have a tile, including those actors' contact managers.
void verify_gpu_zero_response_wide_island(
    fyzz::compute::Backend backend,const char* sap,const char* pcm,
    const char* dy_shader,unsigned joint_bodies,bool enhanced_determinism) {
    using namespace fyzz;
    auto shader=load_native_gpu_dy_shaders(backend,dy_shader);
    native::Scene cpu,gpu;
    cpu.set_enhanced_determinism(enhanced_determinism);
    gpu.set_enhanced_determinism(enhanced_determinism);
    auto owner=std::make_unique<physx_gpu::SourceScOwnedGpuBroadphaseNative>(
        backend,load_native_gpu_sap_shaders(backend,sap),8192u,128u,
        std::nullopt,load_native_gpu_pcm_shaders(backend,pcm),
        std::move(shader));
    auto* producer=owner.get();
    gpu.set_gpu_broadphase(std::move(owner));
    gpu.set_gpu_dy_device_admission_enabled(!enhanced_determinism);

    constexpr unsigned zero_contact_bodies=1024u;
    const auto assemble=[joint_bodies](native::Scene& scene) {
        std::vector<BodyId> ids;
        ids.reserve(joint_bodies+zero_contact_bodies);
        RigidBodyDynamics response{};
        response.gravity_enabled=false;
        response.position_iterations=4u;
        response.velocity_iterations=2u;
        BodyId previous=0u;
        for(unsigned i=0u;i<joint_bodies;++i) {
            const auto body=scene.add_dynamic_box(
                {0.35f,0.35f,0.35f},
                {1.4f*static_cast<float>(i),0.5f,0.f},1.f);
            ids.push_back(body);
            scene.set_dynamics(body,response);
            scene.set_velocity(body,{0.025f,0.f,0.f});
            if(i)scene.create_center_distance_constraint(
                previous,body,1.4f);
            previous=body;
        }
        RigidBodyDynamics zero=response;
        zero.max_contact_impulse=0.f;
        for(unsigned i=0u;i<zero_contact_bodies;++i) {
            const auto body=scene.add_dynamic_box(
                {0.41f,0.41f,0.41f},
                {0.75f*static_cast<float>(i),0.5f,
                 i==0u?0.7f:1.f},1.f);
            ids.push_back(body);
            scene.set_dynamics(body,zero);
            scene.set_velocity(body,{0.005f,0.f,0.f});
        }
        return ids;
    };
    const auto a=assemble(cpu),b=assemble(gpu);
    cpu.step(1.f/120.f);
    gpu.step(1.f/120.f);
    const auto schedule=producer->dy_launch_stats();
    const auto cpu_island=cpu.largest_accurate_island_size();
    const auto gpu_island=gpu.largest_accurate_island_size();
    std::cout<<"FYZZXYZZY_METRIC suite=sc_pcm case=zero_response_wide"
             <<" joint_bodies="<<joint_bodies
             <<" bodies="<<b.size()
             <<" cpu_island="<<cpu_island
             <<" gpu_island="<<gpu_island
             <<" cpu_contacts="<<cpu.contacts().size()
             <<" gpu_contacts="<<gpu.contacts().size()
             <<" wide_tasks="<<schedule.wide_tasks
             <<" descriptors="<<schedule.device_colored_descriptors
             <<" max_partition_groups="<<schedule.max_partition_groups
             <<" dy_dispatches="<<schedule.dispatches
             <<" tile_bytes="<<schedule.tile_bytes
             <<" device_generated_bytes="<<schedule.device_generated_bytes<<'\n';
    require(cpu_island>=joint_bodies+zero_contact_bodies &&
            gpu_island>=joint_bodies+zero_contact_bodies,
        "Zero-response fixture did not form the intended accurate island");
    if(joint_bodies-1u<native::gpu_dy_wide_task_threshold) {
        if(!native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(gpu) ||
           native::GpuPcmFrictionAnchorFixture::has_early_speculative_publication(gpu) ||
           schedule.resident_wide_schedule || schedule.wide_tasks!=0u ||
           schedule.device_partition_indirect_dispatches!=0u ||
           schedule.device_admitted_descriptors!=joint_bodies-1u)
            throw std::runtime_error(
                "Sparse response island required speculative host scheduling: prewitness="+
                std::to_string(native::GpuPcmFrictionAnchorFixture::has_prewitness_solve(gpu))+
                " speculative="+std::to_string(native::GpuPcmFrictionAnchorFixture::has_early_speculative_publication(gpu))+
                " resident_wide="+std::to_string(schedule.resident_wide_schedule)+
                " wide_tasks="+std::to_string(schedule.wide_tasks)+
                " partition_dispatches="+std::to_string(schedule.device_partition_indirect_dispatches)+
                " admitted="+std::to_string(schedule.device_admitted_descriptors));
    }else {
        require(schedule.wide_tasks==1u &&
                schedule.device_colored_descriptors>=
                    joint_bodies+zero_contact_bodies-2u &&
                schedule.device_generated_bytes==
                    schedule.device_colored_descriptors*20u,
            "Zero-response fixture did not produce wide contact/joint descriptors");
        require(schedule.max_partition_groups>=
                    (joint_bodies+zero_contact_bodies+127u)/128u,
            "Device Dy partition tiles omit zero-response contact endpoints");
        require(schedule.tile_bytes>0u &&
                schedule.device_partition_tile_bytes>0u &&
                schedule.device_partition_indirect_dispatches>0u &&
                schedule.tile_bytes<=schedule.device_colored_descriptors*
                    sizeof(native::GpuDyDistanceDescriptor),
            "Device Dy partition tile metadata exceeds its source workload");
    }
    require(cpu.contacts().size()==gpu.contacts().size(),
        "Device PCM changed zero-response contact publication");
    for(std::size_t i=0u;i<b.size();++i)
        test::compound_compare_state(gpu.body_state(b[i]),
            cpu.body_state(a[i]),0.003f,
            "Wide Dy zero-response contact and joint island");
}

// Two responding chains share one numerical task. A final constraint
// either remains exclusive or joins both chains at the ownership handoff.
void verify_owned_color_task(fyzz::native::GpuBroadphaseProducer& producer) {
    using namespace fyzz;
    constexpr std::uint32_t count=9u;
    constexpr std::uint32_t fixed=0xffffffffu;
    constexpr std::array<std::array<std::uint32_t,2>,9> independent{{
        {{0u,1u}},{{5u,6u}},{{2u,0u}},{{7u,5u}},
        {{0u,3u}},{{5u,8u}},{{4u,0u}},{{5u,fixed}},{{fixed,0u}}
    }};
    constexpr std::array<std::uint32_t,5> ends{{2u,4u,6u,8u,9u}};
    std::array<std::uint32_t,count> ordinals{};
    for(std::uint32_t i=0u;i<count;++i)ordinals[i]=i;
    for(const bool merge:{false,true}) {
        auto endpoints=independent;
        if(merge) {
            endpoints[7u][1]=8u;
            endpoints.back()[0]=5u;
        }
        std::array<native::GpuDyJointRow,independent.size()> initial_rows{};
        std::array<native::GpuDyDistanceDescriptor,independent.size()> authored{};
        for(std::uint32_t i=0u;i<endpoints.size();++i) {
            auto& row=initial_rows[i];
            row.axis[0]=1.f;
            row.inverse_mass_a=endpoints[i][0]==fixed?0.f:1.f;
            row.inverse_mass_b=endpoints[i][1]==fixed?0.f:1.f;
            row.angular_a[2]=0.125f*row.inverse_mass_a;
            row.angular_b[2]=0.25f*row.inverse_mass_b;
            row.velocity_multiplier=-0.375f;
            row.constant=0.025f*float(i+1u);
            row.unbiased_constant=-0.01f*float(i+1u);
            authored[i]={i,endpoints[i][0],endpoints[i][1],1u};
        }
        const auto solve=[&](bool colored,bool initialize,bool nonzero) {
            std::array<native::GpuDyDistanceBody,count> bodies{};
            std::array<native::GpuDyBodyIntegrationInput,count> integration{};
            std::array<native::GpuDyIntegratedPose,count> poses{};
            auto rows=initial_rows;
            auto descriptors=authored;
            for(std::uint32_t i=0u;i<count;++i) {
                bodies[i].inverse_mass=1.f;
                if(nonzero) {
                    bodies[i].linear_delta[0]=0.03125f*float(i);
                    bodies[i].angular_state[2]=-0.015625f*float(i);
                }
            }
            if(colored)
                for(auto& desc:descriptors)
                    desc.row_count|=(desc.row0==fixed?0u:0x100u)|
                                    (desc.row1==fixed?0u:0x200u);
            constexpr auto responses=static_cast<std::uint32_t>(independent.size());
            constexpr auto colors=static_cast<std::uint32_t>(ends.size());
            std::array<native::GpuDyDistanceTask,1> tasks{{
                {0u,responses,0u,colored?responses:colors,0u,count,5u,3u,0u}
            }};
            const std::array<native::GpuPcmBoxPair,0> no_pairs{};
            std::array<native::GpuPcmBoxResult,0> no_witness{};
            producer.enqueue_gpu_pcm_box_contacts(no_pairs,no_witness);
            producer.enqueue_gpu_dy_distance(
                bodies,rows,descriptors,
                colored?std::span<const std::uint32_t>{}:
                        std::span<const std::uint32_t>{ends},
                ordinals,tasks,{},{},{},{},{},{},{},{},integration,poses,
                colored,{},initialize);
            producer.finish_gpu_dy_distance();
            producer.commit_gpu_step();
            require(tasks[0].error==0u,"Owned numerical task rejected");
            return std::pair{bodies,rows};
        };
        for(const bool nonzero:{false,true}) {
            const auto [reference,reference_rows]=solve(false,false,nonzero);
            const auto [actual,actual_rows]=solve(true,!nonzero,nonzero);
            for(std::size_t i=0u;i<actual_rows.size();++i)
                require(std::fabs(actual_rows[i].applied_force-
                                  reference_rows[i].applied_force)<1e-6f,
                        "Owned color task changed accumulated joint impulse");
            for(std::uint32_t i=0u;i<count;++i) {
                const auto compare=[](const float* a,const float* b) {
                    for(unsigned k=0u;k<3u;++k)
                        require(std::fabs(a[k]-b[k])<1e-6f,
                                "Owned color task changed PGS body or motion state");
                };
                compare(actual[i].linear_delta,reference[i].linear_delta);
                compare(actual[i].angular_state,reference[i].angular_state);
                compare(actual[i].motion_linear_delta,
                        reference[i].motion_linear_delta);
                compare(actual[i].motion_angular_state,
                        reference[i].motion_angular_state);
            }
        }
    }
}


// Compact and streamed joint blocks use the same ordered row algebra.
// Compare exclusive device coloring with explicit partition execution.
void verify_exclusive_joint_blocks(fyzz::native::GpuBroadphaseProducer& producer) {
    using namespace fyzz;
    const std::array<std::uint32_t,2> ordinals{{0u,1u}};
    const std::array<std::uint32_t,1> ends{{1u}};
    const auto solve=[&](std::uint32_t count,bool colored,bool initialized) {
        std::array<native::GpuDyDistanceBody,2> bodies{};
        std::array<native::GpuDyBodyIntegrationInput,2> integration{};
        std::array<native::GpuDyIntegratedPose,2> poses{};
        std::array<native::GpuDyJointRow,6> rows{};
        for(auto& body:bodies)body.inverse_mass=1.f;
        if(!initialized) {
            bodies[0].linear_delta[0]=0.125f;
            bodies[1].angular_state[2]=-0.0625f;
        }
        for(std::uint32_t i=0u;i<count;++i) {
            auto& row=rows[i];
            row.axis[i%3u]=1.f;
            row.angular_a[(i+1u)%3u]=0.125f;
            row.angular_b[(i+2u)%3u]=0.25f;
            row.inverse_mass_a=row.inverse_mass_b=1.f;
            row.velocity_multiplier=-0.375f;
            row.constant=0.025f*float(i+1u);
            row.unbiased_constant=-0.01f*float(i+1u);
            row.applied_force=0.005f*float(i);
        }
        const std::array<native::GpuDyDistanceDescriptor,1> descriptors{{
            {0u,0u,1u,count|(colored?0x300u:0u)}
        }};
        std::array<native::GpuDyDistanceTask,1> tasks{{
            {0u,1u,0u,1u,0u,2u,6u,3u,0u}
        }};
        const std::array<native::GpuPcmBoxPair,0> no_pairs{};
        std::array<native::GpuPcmBoxResult,0> no_witness{};
        producer.enqueue_gpu_pcm_box_contacts(no_pairs,no_witness);
        producer.enqueue_gpu_dy_distance(
            bodies,std::span{rows}.first(count),descriptors,
            colored?std::span<const std::uint32_t>{}:
                    std::span<const std::uint32_t>{ends},
            ordinals,tasks,{},{},{},{},{},{},{},{},integration,poses,
            colored,{},colored && initialized);
        producer.finish_gpu_dy_distance();
        producer.commit_gpu_step();
        require(tasks[0].error==0u,"Exclusive joint block rejected");
        return bodies;
    };
    for(const auto count:{1u,3u,4u,5u,6u})
        for(const bool initialized:{false,true}) {
            const auto reference=solve(count,false,initialized);
            const auto actual=solve(count,true,initialized);
            for(std::size_t i=0u;i<actual.size();++i) {
                const auto compare=[](const float* a,const float* b) {
                    for(unsigned k=0u;k<3u;++k)
                        require(std::fabs(a[k]-b[k])<1e-6f,
                                "Exclusive joint block changed PGS body or motion state");
                };
                compare(actual[i].linear_delta,reference[i].linear_delta);
                compare(actual[i].angular_state,reference[i].angular_state);
                compare(actual[i].motion_linear_delta,
                        reference[i].motion_linear_delta);
                compare(actual[i].motion_angular_state,
                        reference[i].motion_angular_state);
            }
        }
}

// Hub and connected two-hub graphs exercise the source-order
// 32-color rollover. Mixed static contact and 1D rows reserve colors
// without writing one dynamic body from concurrent PGS lanes.
void verify_gpu_high_degree_coloring(
    fyzz::compute::Backend backend,const char* sap,const char* pcm,
    const char* dy_shader,unsigned leaves=36u,
    bool dual_hub=false,unsigned frames_override=0u,bool pure_hub=false) {
    using namespace fyzz;
    auto shader=load_native_gpu_dy_shaders(backend,dy_shader);
    native::Scene cpu,gpu;
    cpu.set_enhanced_determinism(true);
    gpu.set_enhanced_determinism(true);
    auto owner=std::make_unique<physx_gpu::SourceScOwnedGpuBroadphaseNative>(
        backend,load_native_gpu_sap_shaders(backend,sap),512u,128u,
        std::nullopt,load_native_gpu_pcm_shaders(backend,pcm),
        std::move(shader));
    auto* producer=owner.get();
    gpu.set_gpu_broadphase(std::move(owner));
    if(dual_hub) {
        verify_owned_color_task(*producer);
        verify_exclusive_joint_blocks(*producer);
    }
    const auto assemble=[leaves,dual_hub,pure_hub](native::Scene& scene) {
        std::vector<BodyId> ids;
        ids.reserve(leaves+1u+(dual_hub?1u:0u));
        const auto fixed=pure_hub?BodyId{}:scene.add_static_box(
            {0.4f,0.4f,0.4f},{-0.72f,3.f,0.f});
        const auto center=scene.add_dynamic_box(
            {0.4f,0.4f,0.4f},{0.f,3.f,0.f},1.f);
        ids.push_back(center);
        RigidBodyDynamics dynamics{};
        dynamics.gravity_enabled=false;
        dynamics.position_iterations=pure_hub?7u:4u;
        dynamics.velocity_iterations=pure_hub?4u:dual_hub?3u:1u;
        scene.set_dynamics(center,dynamics);
        scene.set_velocity(center,{0.05f,0.f,0.07f});
        if(!pure_hub)scene.create_center_distance_constraint(fixed,center,0.72f);
        BodyId second_center=0u;
        if(dual_hub) {
            second_center=scene.add_dynamic_box(
                {0.4f,0.4f,0.4f},{-3.f,3.f,0.f},1.f);
            ids.push_back(second_center);
            scene.set_dynamics(second_center,dynamics);
            scene.set_velocity(second_center,{-0.05f,0.f,0.07f});
            scene.create_center_distance_constraint(
                center,second_center,3.f);
        }
        // Unequal hub degrees produce concurrent colors and a serial tail.
        const unsigned split=leaves-leaves/4u;
        for(unsigned i=0u;i<leaves;++i) {
            const bool second=dual_hub && i>=split;
            const float x=second
                ?-6.f-1.5f*static_cast<float>(i-split)
                :3.f+1.5f*static_cast<float>(i);
            const auto anchor=second?second_center:center;
            const float rest=second?(-3.f-x):x;
            const auto body=scene.add_dynamic_box(
                {0.3f,0.3f,0.3f},{x,3.f,0.f},1.f);
            ids.push_back(body);
            scene.set_dynamics(body,dynamics);
            scene.set_velocity(body,
                {-0.03f,0.f,i%2u ? 0.02f:-0.02f});
            // Alternate endpoint order while preserving the distance row.
            if(i%2u)
                scene.create_center_distance_constraint(body,anchor,rest);
            else
                scene.create_center_distance_constraint(anchor,body,rest);
        }
        return ids;
    };
    if(dual_hub || leaves>=1024u || frames_override!=0u)
        std::cerr<<"FYZZXYZZY_METRIC suite=sc_pcm case="<<(dual_hub?"dual_hub":"star_island")
                 <<" spokes="<<leaves<<" phase=setup\n";
    const auto a=assemble(cpu);
    if(dual_hub || leaves>=1024u || frames_override!=0u)
        std::cerr<<"FYZZXYZZY_METRIC suite=sc_pcm case="<<(dual_hub?"dual_hub":"star_island")
                 <<" spokes="<<leaves<<" phase=cpu_assembled\n";
    const auto b=assemble(gpu);
    if(dual_hub || leaves>=1024u || frames_override!=0u)
        std::cerr<<"FYZZXYZZY_METRIC suite=sc_pcm case="<<(dual_hub?"dual_hub":"star_island")
                 <<" spokes="<<leaves<<" phase=gpu_assembled\n";
    const unsigned frames=frames_override?frames_override:
        leaves>=10000u?1u:leaves>=1024u?2u:leaves>=64u?1u:3u;
    for(unsigned frame=0u;frame<frames;++frame) {
        if(dual_hub && frame==1u) {
            // Couple the spoke chains through an additional responding edge.
            const float rest=9.f+1.5f*float(leaves/4u-1u);
            cpu.create_center_distance_constraint(a[2],a.back(),rest);
            gpu.create_center_distance_constraint(b[2],b.back(),rest);
        }
        const auto tick=std::chrono::steady_clock::now();
        cpu.step(1.f/120.f);
        const auto cpu_done=std::chrono::steady_clock::now();
        if(dual_hub || leaves>=1024u || frames_override!=0u)
            std::cerr<<"FYZZXYZZY_METRIC suite=sc_pcm case="<<(dual_hub?"dual_hub":"star_island")
                     <<" spokes="<<leaves
                     <<" frame="<<frame<<" phase=cpu"
                     <<" wall_ms="<<std::chrono::duration<double,std::milli>(
                          cpu_done-tick).count()<<'\n';
        gpu.step(1.f/120.f);
        const auto gpu_done=std::chrono::steady_clock::now();
        if(dual_hub || leaves>=1024u || frames_override!=0u)
            std::cerr<<"FYZZXYZZY_METRIC suite=sc_pcm case="<<(dual_hub?"dual_hub":"star_island")
                     <<" spokes="<<leaves
                     <<" frame="<<frame<<" phase=gpu"
                     <<" wall_ms="<<std::chrono::duration<double,std::milli>(
                          gpu_done-cpu_done).count()<<'\n';
        const auto schedule=producer->dy_launch_stats();
        require(schedule.device_colored_tasks>0u &&
                schedule.device_colored_descriptors>=leaves+(pure_hub?0u:1u) &&
                schedule.wide_tasks==0u &&
                schedule.max_partition_groups==1u &&
                schedule.tile_bytes==0u &&
                schedule.device_partition_tile_bytes==0u &&
                schedule.device_partition_indirect_dispatches==0u &&
                schedule.dispatches==
                    (b.size()<=128u?1u:2u)+
                        schedule.device_island_indirect_dispatches+
                        schedule.device_packed_indirect_dispatches+
                        schedule.compact_color_dispatches+
                        schedule.compact_integration_dispatches+
                        schedule.compact_preparation_dispatches+schedule.independent_dispatches &&
                schedule.compact_integration_dispatches==1u &&
                schedule.compact_preparation_dispatches==1u &&
                schedule.independent_dispatches==(pure_hub?1u:2u) &&
                schedule.device_initialization_dispatches==
                    (b.size()<=128u?0u:1u) &&
                producer->dy_gpu_integrated_body_count()==b.size() &&
                gpu.contacts().size()==cpu.contacts().size() &&
                (pure_hub?gpu.contacts().empty():!gpu.contacts().empty()) &&
                (!dual_hub ||
                 (gpu.largest_accurate_island_size()>=b.size() &&
                  cpu.largest_accurate_island_size()>=a.size())),
            "High-degree Dy task emitted empty tiled partitions");
        for(std::size_t i=0u;i<a.size();++i)
            test::compound_compare_state(gpu.body_state(b[i]),
                cpu.body_state(a[i]),0.015f,
                "GPU Dy multiwave dynamic/static constraint coloring");
        if(frame==0u && leaves>=1024u)
            std::cout<<"FYZZXYZZY_METRIC suite=sc_pcm case="<<(dual_hub?"dual_hub":"star_island")
                     <<" spokes="<<leaves
                     <<" dy_dispatches="<<schedule.dispatches
                     <<" wide_tasks="<<schedule.wide_tasks
                     <<" tile_bytes="<<schedule.tile_bytes<<'\n';
    }
}



void qualify_hardware_scene(
    fyzz::compute::Backend backend,const char* sap,const char* pcm,
    const char* dy_path,std::uint32_t body_count,bool gpu_first,
    bool spheres,bool disable_friction) {
    using namespace fyzz;
    const auto compiled=[backend](const char* path) {
        return load_native_gpu_dy_shaders(backend,path);
    };
    const auto create=[&](bool device_admission) {
        return create_native_gpu_world(
            backend,NativeGpuPipelineShaders{
                .sap=load_native_gpu_sap_shaders(backend,sap),
                .pcm=load_native_gpu_pcm_shaders(backend,pcm),
                .dy=compiled(dy_path)},
            {.execution=ExecutionMode::NativePortableGpu,
             .gpu_device_island_admission=device_admission});
    };
    const auto width=static_cast<std::uint32_t>(
        std::ceil(std::sqrt(static_cast<double>(body_count))));
    const float spacing=3.0f;
    const float origin=0.5f*float(width-1u)*spacing;
    const float platform_extent=float(width)*spacing*0.5f+1.f;
    constexpr float dt=1.f/120.f;
    constexpr std::uint32_t warmup=4u;
    const std::uint32_t measured=body_count>=10000u?16u:48u;
    const auto run=[&](bool gpu_dy,std::vector<double>& step_ms,
                       bool device_admission=false) {
        const auto setup_begin=std::chrono::steady_clock::now();
        World world=create(device_admission);
        const auto create_end=std::chrono::steady_clock::now();
        world.set_gpu_dy_enabled(gpu_dy);
        world.add_static_box(
            {platform_extent,0.5f,platform_extent},{0.f,-0.5f,0.f});
        std::vector<BodyId> ids;
        ids.reserve(body_count);
        for(std::uint32_t i=0u;i<body_count;++i) {
            const Vec3 position{
                float(i%width)*spacing-origin,0.48f,
                float(i/width)*spacing-origin};
            const auto id=spheres?world.add_dynamic_sphere(0.5f,position,1.f):
                world.add_dynamic_box({0.5f,0.5f,0.5f},position,1.f);
            if(disable_friction) {
                Material material{};
                material.disable_friction=true;
                world.set_body_material(id,material);
            }
            ids.push_back(id);
        }
        const auto setup_end=std::chrono::steady_clock::now();
        std::cout<<"FYZZXYZZY_METRIC suite=hardware_setup"
                 <<" bodies="<<body_count
                 <<" gpu_dy="<<gpu_dy
                 <<" device_admission="<<device_admission
                 <<" spheres="<<spheres
                 <<" disable_friction="<<disable_friction
                 <<" create_ms="<<std::chrono::duration<double,std::milli>(
                    create_end-setup_begin).count()
                 <<" assemble_ms="<<std::chrono::duration<double,std::milli>(
                    setup_end-create_end).count()<<'\n';
        step_ms.reserve(measured);
        for(std::uint32_t frame=0u;frame<warmup+measured;++frame) {
            const auto start=std::chrono::steady_clock::now();
            world.step(dt);
            if(frame>=warmup)
                step_ms.push_back(std::chrono::duration<double,std::milli>(
                    std::chrono::steady_clock::now()-start).count());
        }
        for(std::size_t sample=0u;sample<step_ms.size();++sample)
            std::cout<<"FYZZXYZZY_METRIC suite=hardware_step"
                     <<" bodies="<<body_count
                     <<" gpu_dy="<<gpu_dy
                     <<" device_admission="<<device_admission
                     <<" sample="<<sample
                     <<" step_ms="<<step_ms[sample]<<'\n';
        std::vector<BodyState> final_states;
        final_states.reserve(body_count);
        for(const BodyId id:ids)
            final_states.push_back(world.body_state(id));
        return final_states;
    };
    std::vector<double> cpu_ms,gpu_ms,admitted_ms;
    std::vector<BodyState> cpu_states,gpu_states,admitted_states;
    if(gpu_first) {
        admitted_states=run(true,admitted_ms,true);
        gpu_states=run(true,gpu_ms);
        cpu_states=run(false,cpu_ms);
    } else {
        cpu_states=run(false,cpu_ms);
        gpu_states=run(true,gpu_ms);
        admitted_states=run(true,admitted_ms,true);
    }
    float max_position_error=0.f,max_velocity_error=0.f;
    float max_admitted_position_error=0.f,max_admitted_velocity_error=0.f;
    for(std::uint32_t i=0u;i<body_count;++i) {
        const auto& a=cpu_states[i];
        const auto& b=gpu_states[i];
        const auto& c=admitted_states[i];
        for(const auto values:std::array<std::array<float,3>,6>{{
                {a.position.x,b.position.x,c.position.x},
                {a.position.y,b.position.y,c.position.y},
                {a.position.z,b.position.z,c.position.z},
                {a.velocity.x,b.velocity.x,c.velocity.x},
                {a.velocity.y,b.velocity.y,c.velocity.y},
                {a.velocity.z,b.velocity.z,c.velocity.z}}})
            require(std::isfinite(values[0]) && std::isfinite(values[1]) &&
                    std::isfinite(values[2]),
                    "Hardware scene published nonfinite rigid state");
        max_position_error=std::max({max_position_error,
            std::fabs(a.position.x-b.position.x),
            std::fabs(a.position.y-b.position.y),
            std::fabs(a.position.z-b.position.z)});
        max_velocity_error=std::max({max_velocity_error,
            std::fabs(a.velocity.x-b.velocity.x),
            std::fabs(a.velocity.y-b.velocity.y),
            std::fabs(a.velocity.z-b.velocity.z)});
        max_admitted_position_error=std::max({max_admitted_position_error,
            std::fabs(a.position.x-c.position.x),
            std::fabs(a.position.y-c.position.y),
            std::fabs(a.position.z-c.position.z)});
        max_admitted_velocity_error=std::max({max_admitted_velocity_error,
            std::fabs(a.velocity.x-c.velocity.x),
            std::fabs(a.velocity.y-c.velocity.y),
            std::fabs(a.velocity.z-c.velocity.z)});
        require(a.position.y>0.44f && b.position.y>0.44f &&
                c.position.y>0.44f,
                "Hardware scene lost physical platform contact");
    }
    require(max_position_error<0.05f && max_velocity_error<0.05f &&
            max_admitted_position_error<0.05f &&
            max_admitted_velocity_error<0.05f,
            "Hardware scene GPU numerical trajectories diverged from CPU");
    const auto percentile=[](std::vector<double>& values,double fraction) {
        std::sort(values.begin(),values.end());
        const double rank=(values.size()-1u)*fraction;
        const auto lo=static_cast<std::size_t>(std::floor(rank));
        const auto hi=static_cast<std::size_t>(std::ceil(rank));
        return values[lo]+(rank-double(lo))*(values[hi]-values[lo]);
    };
    std::cout<<"FYZZXYZZY_METRIC suite=hardware_scene"
             <<" bodies="<<body_count
             <<" samples="<<measured
             <<" gpu_first="<<gpu_first
             <<" cpu_step_p50_ms="<<percentile(cpu_ms,0.50)
             <<" gpu_step_p50_ms="<<percentile(gpu_ms,0.50)
             <<" cpu_step_p95_ms="<<percentile(cpu_ms,0.95)
             <<" gpu_step_p95_ms="<<percentile(gpu_ms,0.95)
             <<" admitted_step_p50_ms="<<percentile(admitted_ms,0.50)
             <<" admitted_step_p95_ms="<<percentile(admitted_ms,0.95)
             <<" admitted_step_p99_ms="<<percentile(admitted_ms,0.99)
             <<" cpu_step_p99_ms="<<percentile(cpu_ms,0.99)
             <<" gpu_step_p99_ms="<<percentile(gpu_ms,0.99)
             <<" max_position_abs_error="<<max_position_error
             <<" max_velocity_abs_error="<<max_velocity_error
             <<" max_admitted_position_abs_error="<<max_admitted_position_error
             <<" max_admitted_velocity_abs_error="<<max_admitted_velocity_error<<'\n';
}

void verify_host_lane_packed_islands(
    fyzz::compute::Backend backend,const char* sap,
    const char* pcm,const char* dy_shader,
    bool device_admission=false) {
    using namespace fyzz;
    auto shader=load_native_gpu_dy_shaders(backend,dy_shader);
    native::Scene cpu,gpu;
    // Match the packed solver's per-island iteration budgets.
    cpu.set_enhanced_determinism(true);
    auto owner=std::make_unique<physx_gpu::SourceScOwnedGpuBroadphaseNative>(
        backend,load_native_gpu_sap_shaders(backend,sap),
        512u,512u,std::nullopt,
        load_native_gpu_pcm_shaders(backend,pcm),std::move(shader));
    auto* producer=owner.get();
    gpu.set_gpu_broadphase(std::move(owner));
    gpu.set_gpu_dy_device_admission_enabled(device_admission);
    std::array<BodyId,129> cpu_bodies{},gpu_bodies{};
    for(std::size_t i=0;i<cpu_bodies.size();++i) {
        const Vec3 floor{static_cast<float>(i)*8.f,0.f,0.f};
        const Vec3 position{floor.x,0.86f,0.f};
        cpu.add_static_box({0.6f,0.5f,0.6f},floor);
        gpu.add_static_box({0.6f,0.5f,0.6f},floor);
        cpu_bodies[i]=cpu.add_dynamic_box({0.5f,0.5f,0.5f},position,1.f);
        gpu_bodies[i]=gpu.add_dynamic_box({0.5f,0.5f,0.5f},position,1.f);
        if(i==0u || i+1u==cpu_bodies.size()) {
            const Vec3 slide{0.15f,0.f,-0.1f};
            cpu.set_velocity(cpu_bodies[i],slide);
            gpu.set_velocity(gpu_bodies[i],slide);
        }
    }
    const Vec3 first{-16.f,1.0f,0.f};
    const Vec3 second{-16.f,1.82f,0.f};
    const BodyId pair_cpu_a=cpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},first,1.f);
    const BodyId pair_cpu_b=cpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},second,1.f);
    const BodyId pair_gpu_a=gpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},first,1.f);
    const BodyId pair_gpu_b=gpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},second,1.f);
    const Vec3 joint_first{-32.f,2.f,0.f};
    const Vec3 joint_second{-30.65f,2.f,0.f};
    const BodyId joint_cpu_a=cpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},joint_first,1.f);
    const BodyId joint_cpu_b=cpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},joint_second,1.f);
    const BodyId joint_gpu_a=gpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},joint_first,1.f);
    const BodyId joint_gpu_b=gpu.add_dynamic_box(
        {0.5f,0.5f,0.5f},joint_second,1.f);
    const Vec3 joint_anchor_a{0.12f,0.2f,-0.1f};
    const Vec3 joint_anchor_b{-0.08f,-0.15f,0.05f};
    cpu.create_anchored_distance_constraint(
        joint_cpu_a,joint_cpu_b,joint_anchor_a,joint_anchor_b,1.f);
    gpu.create_anchored_distance_constraint(
        joint_gpu_a,joint_gpu_b,joint_anchor_a,joint_anchor_b,1.f);
    RigidBodyDynamics joint_dynamics{};
    joint_dynamics.position_iterations=6u;
    joint_dynamics.velocity_iterations=3u;
    cpu.set_dynamics(joint_cpu_a,joint_dynamics);
    cpu.set_dynamics(joint_cpu_b,joint_dynamics);
    gpu.set_dynamics(joint_gpu_a,joint_dynamics);
    gpu.set_dynamics(joint_gpu_b,joint_dynamics);
    cpu.set_velocity(joint_cpu_a,{0.2f,0.1f,-0.05f});
    gpu.set_velocity(joint_gpu_a,{0.2f,0.1f,-0.05f});
    cpu.set_velocity(joint_cpu_b,{-0.15f,0.f,0.05f});
    gpu.set_velocity(joint_gpu_b,{-0.15f,0.f,0.05f});
    // Packed spherical and fixed joints share a scene with cooperative joints.
    const auto sphere_cpu_a=cpu.add_dynamic_box({0.3f,0.3f,0.3f},{-40.f,4.f,0.f},1.f);
    const auto sphere_cpu_b=cpu.add_dynamic_box({0.3f,0.3f,0.3f},{-38.f,4.f,0.f},1.f);
    const auto sphere_gpu_a=gpu.add_dynamic_box({0.3f,0.3f,0.3f},{-40.f,4.f,0.f},1.f);
    const auto sphere_gpu_b=gpu.add_dynamic_box({0.3f,0.3f,0.3f},{-38.f,4.f,0.f},1.f);
    cpu.create_spherical_constraint(sphere_cpu_a,sphere_cpu_b,{{2.f,0.f,0.f},{}},{});
    gpu.create_spherical_constraint(sphere_gpu_a,sphere_gpu_b,{{2.f,0.f,0.f},{}},{});
    for(const auto body:{sphere_cpu_a,sphere_cpu_b})cpu.set_dynamics(body,joint_dynamics);
    for(const auto body:{sphere_gpu_a,sphere_gpu_b})gpu.set_dynamics(body,joint_dynamics);
    cpu.set_velocity(sphere_cpu_b,{0.15f,0.05f,0.0f});
    gpu.set_velocity(sphere_gpu_b,{0.15f,0.05f,0.0f});
    const auto fixed_cpu_a=cpu.add_dynamic_box({0.3f,0.3f,0.3f},{-56.f,4.f,0.f},1.f);
    const auto fixed_cpu_b=cpu.add_dynamic_box({0.3f,0.3f,0.3f},{-54.f,4.f,0.f},1.f);
    const auto fixed_gpu_a=gpu.add_dynamic_box({0.3f,0.3f,0.3f},{-56.f,4.f,0.f},1.f);
    const auto fixed_gpu_b=gpu.add_dynamic_box({0.3f,0.3f,0.3f},{-54.f,4.f,0.f},1.f);
    cpu.create_fixed_constraint(fixed_cpu_a,fixed_cpu_b,{{2.f,0.f,0.f},{}},{});
    gpu.create_fixed_constraint(fixed_gpu_a,fixed_gpu_b,{{2.f,0.f,0.f},{}},{});
    for(const auto body:{fixed_cpu_a,fixed_cpu_b})cpu.set_dynamics(body,joint_dynamics);
    for(const auto body:{fixed_gpu_a,fixed_gpu_b})gpu.set_dynamics(body,joint_dynamics);
    cpu.set_velocity(fixed_cpu_b,{0.15f,0.05f,0.0f});
    gpu.set_velocity(fixed_gpu_b,{0.15f,0.05f,0.0f});
    cpu.set_angular_velocity(fixed_cpu_b,{0.1f,-0.2f,0.15f});
    gpu.set_angular_velocity(fixed_gpu_b,{0.1f,-0.2f,0.15f});
    // Three joint-connected bodies require a cooperative numerical task.
    std::array<BodyId,3> chain_cpu{},chain_gpu{};
    ConstraintId chain_joint_cpu{},chain_joint_gpu{};
    for(std::size_t i=0u;i<chain_cpu.size();++i) {
        const Vec3 position{-48.f+2.f*float(i),4.f,0.f};
        chain_cpu[i]=cpu.add_dynamic_box({0.3f,0.3f,0.3f},position,1.f);
        chain_gpu[i]=gpu.add_dynamic_box({0.3f,0.3f,0.3f},position,1.f);
        cpu.set_dynamics(chain_cpu[i],joint_dynamics);
        gpu.set_dynamics(chain_gpu[i],joint_dynamics);
        if(i==1u) {
            cpu.create_center_distance_constraint(chain_cpu[0],chain_cpu[1],1.8f);
            gpu.create_center_distance_constraint(chain_gpu[0],chain_gpu[1],1.8f);
        }else if(i==2u) {
            chain_joint_cpu=cpu.create_spherical_constraint(chain_cpu[2],chain_cpu[1],{},{{1.8f,0.f,0.f},{}});
            chain_joint_gpu=gpu.create_spherical_constraint(chain_gpu[2],chain_gpu[1],{},{{1.8f,0.f,0.f},{}});
        }
    }
    cpu.add_static_sphere(0.5f,{-64.f,4.f,0.f});
    gpu.add_static_sphere(0.5f,{-64.f,4.f,0.f});
    const auto contact_cpu=cpu.add_dynamic_sphere(0.5f,{-64.f,4.83f,0.f},1.f);
    const auto contact_gpu=gpu.add_dynamic_sphere(0.5f,{-64.f,4.83f,0.f},1.f);
    bool saw_dependent_task=false;
    for(unsigned frame=0;frame<3u;++frame) {
        if(device_admission && frame==2u) {
            cpu.retire_constraint(chain_joint_cpu);
            gpu.retire_constraint(chain_joint_gpu);
            cpu.create_center_distance_constraint(chain_cpu[1],chain_cpu[2],1.8f);
            const auto replacement=gpu.create_center_distance_constraint(chain_gpu[1],chain_gpu[2],1.8f);
            require(static_cast<std::uint32_t>(replacement)==static_cast<std::uint32_t>(chain_joint_gpu) &&
                    replacement!=chain_joint_gpu,
                "Cooperative joint did not recycle its authored constraint slot");
        }
        cpu.step(1.f/120.f);
        gpu.step(1.f/120.f);
        const auto schedule=producer->dy_launch_stats();
        native::GpuPcmFrictionAnchorFixture::
            verify_gpu_source_candidate_descriptors(gpu);
        const auto expected=frame==0u
            ?cpu_bodies.size()+2u:cpu_bodies.size();
        const bool valid=device_admission
            ?schedule.device_island_indirect_dispatches==1u &&
             schedule.device_packed_indirect_dispatches==2u &&
             schedule.packed_contact_dispatches==1u &&
             schedule.packed_local_contact_dispatches==0u &&
             schedule.packed_joint_dispatches==1u &&
             schedule.compact_color_dispatches==1u &&
             schedule.device_admitted_tasks>=expected &&
             schedule.device_admitted_descriptors>=expected &&
             producer->sc_island_dispatch_count()==1u &&
             producer->sc_island_remap_dispatch_count()==0u &&
             !producer->sc_island_deferred_joint_remap() &&
             schedule.wide_tasks==0u
            :schedule.host_lane_packed_tasks>=expected &&
             schedule.device_island_indirect_dispatches==0u &&
             schedule.wide_tasks==0u;
        if(!valid || !schedule.packed_contact_dispatches ||
           !schedule.packed_joint_dispatches)
            throw std::runtime_error(
                "Independent Sc islands lost their numerical task execution: frame="+
                std::to_string(frame)+
                " packed="+std::to_string(schedule.host_lane_packed_tasks)+
                " admitted="+std::to_string(schedule.device_admitted_tasks)+
                " descriptors="+std::to_string(schedule.device_admitted_descriptors)+
                " indirect="+
                    std::to_string(schedule.device_island_indirect_dispatches)+
                " wide="+std::to_string(schedule.wide_tasks)+
                " contacts="+std::to_string(gpu.contacts().size())+
                " largest_island="+
                    std::to_string(gpu.largest_accurate_island_size()));
        if(!device_admission &&
           schedule.host_lane_packed_tasks==schedule.device_colored_tasks)
            require(schedule.device_generated_bytes==0u,
                "Packed-only Dy allocated unused sorted descriptors or partitions");
        if(!device_admission)
            require(schedule.local_joint_rows==10u &&
                    schedule.joint_numerical_bytes==
                        (schedule.device_joint_input_rows-10u)*52u &&
                    schedule.joint_numerical_bytes==4u*52u,
                "Mixed packed and cooperative joints lost physical row ownership");
        else
            require(schedule.local_joint_rows==0u &&
                    schedule.device_joint_input_rows==(frame==2u?12u:14u) &&
                    schedule.joint_numerical_bytes==schedule.device_joint_input_rows*52u &&
                    schedule.compact_joint_source_bytes==0u &&
                    schedule.joint_admission_validation_visits==0u &&
                    schedule.joint_admission_upload_bytes==
                        (frame==1u?0u:6u*sizeof(std::uint32_t)),
                "Device joint row placement did not follow authored constraint recycling");
        if(frame==0u) {
            std::size_t contacts=0u;
            for(const auto& manager:gpu.contacts())contacts+=manager.count;
            require(schedule.local_normal_rows>=cpu_bodies.size()*4u+1u &&
                    (device_admission ||
                     schedule.normal_numerical_bytes+schedule.local_normal_rows*44u==contacts*44u) &&
                    schedule.local_friction_rows>=cpu_bodies.size()*4u+2u &&
                    schedule.friction_numerical_bytes+schedule.shared_friction_basis_bytes==
                        (producer->dy_friction_prepared_rows()-schedule.local_friction_rows)*
                            sizeof(native::GpuDyFrictionRow),
                "Packed single-patch contacts retained global numerical storage");
            const auto anchor_capacity=producer->dy_friction_prepared_rows()/2u;
            if(schedule.device_anchor_publication)
                require(schedule.friction_row_map_bytes==0u,
                    "Resident friction retained host addressing");
            else if(schedule.local_friction_rows && schedule.friction_numerical_bytes)
                require(schedule.friction_row_map_bytes>=2u*sizeof(std::uint32_t) &&
                        schedule.friction_row_map_bytes<=
                            (2u+3u*((anchor_capacity+31u)/32u))*sizeof(std::uint32_t),
                    "Mixed friction ownership retained a dense address map");
        }
        test::compound_compare_state(gpu.body_state(contact_gpu),cpu.body_state(contact_cpu),
            0.03f,"Packed single-point normal changed rigid contact motion");
        saw_dependent_task |= device_admission
            ?gpu.largest_accurate_island_size()>=3u
            :schedule.host_lane_packed_tasks<
                schedule.device_colored_tasks;
        require(cpu.contacts().size()>=cpu_bodies.size() &&
                cpu.contacts().size()==gpu.contacts().size() &&
                cpu.solved_normal_impulses().size()==
                    gpu.solved_normal_impulses().size(),
            "Packed CPU-admitted islands changed Sc contact publication");
        for(std::size_t i=0;i<cpu_bodies.size();++i)
            test::compound_compare_state(
                gpu.body_state(gpu_bodies[i]),cpu.body_state(cpu_bodies[i]),
                0.03f,"Packed GPU singleton diverged from CPU rigid contact");
        test::compound_compare_state(
            gpu.body_state(pair_gpu_a),cpu.body_state(pair_cpu_a),
            0.03f,"Packed GPU two-body contact changed the first response");
        test::compound_compare_state(
            gpu.body_state(pair_gpu_b),cpu.body_state(pair_cpu_b),
            0.03f,"Packed GPU two-body contact changed the second response");
        test::compound_compare_state(
            gpu.body_state(joint_gpu_a),cpu.body_state(joint_cpu_a),
            0.03f,"Packed GPU two-body joint changed the first response");
        test::compound_compare_state(
            gpu.body_state(joint_gpu_b),cpu.body_state(joint_cpu_b),
            0.03f,"Packed GPU two-body joint changed the second response");
        test::compound_compare_state(
            gpu.body_state(sphere_gpu_a),cpu.body_state(sphere_cpu_a),
            0.03f,"Packed multirow joint changed the first response");
        test::compound_compare_state(
            gpu.body_state(sphere_gpu_b),cpu.body_state(sphere_cpu_b),
            0.03f,"Packed multirow joint changed the second response");
        test::compound_compare_state(
            gpu.body_state(fixed_gpu_a),cpu.body_state(fixed_cpu_a),
            0.03f,"Packed fixed joint changed the first response");
        test::compound_compare_state(
            gpu.body_state(fixed_gpu_b),cpu.body_state(fixed_cpu_b),
            0.03f,"Packed fixed joint changed the second response");
        for(std::size_t i=0u;i<chain_cpu.size();++i)
            test::compound_compare_state(
                gpu.body_state(chain_gpu[i]),cpu.body_state(chain_cpu[i]),
                0.03f,"Cooperative joint chain changed body motion");
    }
    require(saw_dependent_task,
            "Mixed Sc contact/joint island did not exercise general GPU Dy");
}

int main(int argc,char** argv) {
    try {
        require(argc>=4 && argc<=7,
                "Expected SAP/PCM/Dy manifests, optional convex Dy manifest and scenario");
        const bool has_convex_shader=argc>=5 &&
            std::string_view(argv[4]).ends_with(".manifest");
        const std::string_view scenario=argc>=6?argv[5]:
            (argc==5 && !has_convex_shader?argv[4]:"all");
        const bool dense_scene=scenario=="hardware_dense_smoke" ||
            scenario=="hardware_dense_1k" || scenario=="hardware_dense_10k" ||
            scenario=="hardware_dense_100k";
        const bool hardware_scene=scenario=="hardware_scene_1k" ||
            scenario=="hardware_scene_10k" ||
            scenario=="hardware_scene_10k_spheres" ||
            scenario=="hardware_scene_10k_no_friction";
        if((hardware_scene || dense_scene) && argc==7)
            require(std::string_view(argv[6])=="gpu-first",
                    "Unknown hardware scenario execution-order selector");
        require(scenario=="all" || scenario=="scene" ||
                scenario=="sap_overlap" || scenario=="aggregate_coupled" ||
                scenario=="sparse_contacts" || scenario=="coupled_stack" ||
                scenario=="coupled_solver" || scenario=="single_island" ||
                scenario=="legacy_gu_solver" ||
                scenario=="mixed_solver" || scenario=="dy_switch" ||
                scenario=="plane_only_pcm" ||
                scenario=="distance_solver" || scenario=="host_packed" ||
                scenario=="compound_shapes" || scenario=="compound_solver" ||
                scenario=="sphere_solver" || scenario=="capsule_solver" || scenario=="convex_plane" ||
                scenario=="convex_finite" || scenario=="wide_islands" ||
                scenario=="wide_islands_10k" ||
                scenario=="zero_response_wide" ||
                scenario=="star_island" ||
                scenario=="dual_hub" ||
                scenario=="star_island_10k" ||
                scenario=="free_integration" ||
                scenario=="device_admission" ||
                scenario=="friction_normal" ||
                scenario=="device_admission_scene" ||
                scenario=="device_admission_mixed_scene" ||
                scenario=="device_admission_joint_scene" ||
                scenario=="indirect_api" ||
                hardware_scene || dense_scene ||
                scenario=="wide_islands_diagnose" ||
                scenario=="wide_islands_diagnose_no_friction" ||
                scenario=="wide_islands_diagnose_no_strong_friction" ||
                scenario=="wide_islands_diagnose_10k" ||
                scenario=="wide_islands_diagnose_10k_no_friction" ||
                scenario=="wide_islands_diagnose_10k_no_strong_friction",
                "Unknown GPU scene regression scenario");
#ifdef FYZZXYZZY_TEST_D3D12
        constexpr auto backend=fyzz::compute::Backend::D3D12;
#else
        constexpr auto backend=fyzz::compute::Backend::Vulkan;
#endif
        const auto adapters=fyzz::compute::enumerate_devices(backend);
        require(!adapters.empty(),"No compute adapter is available");
        const auto& adapter=adapters.front();
        std::cout<<"FYZZXYZZY_ADAPTER backend="
                 <<(backend==fyzz::compute::Backend::D3D12?"d3d12":"vulkan")
                 <<" ordinal="<<adapter.ordinal
                 <<" vendor_id="<<adapter.vendor_id
                 <<" device_id="<<adapter.device_id
                 <<" subgroup_size="<<adapter.subgroup_size
                 <<" max_workgroup_count_x="<<adapter.max_workgroup_count[0]
                 <<" unified_memory="<<adapter.unified_memory
                 <<" name=\""<<adapter.name<<"\"\n";
        verify_rigid_shader_requirements(backend,argv[3]);
        if(has_convex_shader)verify_rigid_shader_requirements(backend,argv[4]);
        if(scenario=="all" || scenario=="compound_shapes")
            fyzz::tests::measure_gpu_case("sc_pcm","compound_shapes",
                [&]{verify_compound_shape_gpu_pairs(backend,argv[1]);});
        if(scenario=="all" || scenario=="sap_overlap")
            fyzz::tests::measure_gpu_case("sc_pcm","sap_overlap",
                [&]{
                    verify_sap_overlap_rejection_rebuild(backend,argv[1]);
                    verify_sc_only_dirty_sap_skip(backend,argv[1]);
                });
        if(scenario=="all" || scenario=="compound_solver")
            fyzz::tests::measure_gpu_case("sc_pcm","compound_solver",
                [&]{verify_compound_actor_gpu_solver(backend,argv[1],argv[2],argv[3]);});
        if(scenario=="all" || scenario=="sphere_solver")
            fyzz::tests::measure_gpu_case("sc_pcm","sphere_solver",
                [&]{
                    verify_sphere_gpu_solver(
                        backend,argv[1],argv[2],argv[3]);
                    verify_exclusive_resident_normals(
                        backend,argv[1],argv[2],argv[3]);
                    verify_host_primitive_pcm_solver(
                        backend,argv[1],argv[2],argv[3]);
                    verify_zero_touch_gpu_pcm_transfer(
                        backend,argv[1],argv[2],argv[3]);
                });
        if(scenario=="all" || scenario=="capsule_solver")
            fyzz::tests::measure_gpu_case("sc_pcm","capsule_solver",[&]{
                using namespace fyzz;
                require(has_convex_shader,"Capsule convex case requires hull Dy shader");
                for(const bool device_admission:{false,true}) {
                    NativeGpuPipelineShaders stages{
                        .sap=load_native_gpu_sap_shaders(backend,argv[1]),
                        .pcm=load_native_gpu_pcm_shaders(backend,argv[2]),
                        .dy=load_native_gpu_dy_shaders(backend,argv[3])};
                    if(device_admission)
                        stages.convex_dy=load_native_gpu_dy_shaders(backend,argv[4]);
                    auto world=create_native_gpu_world(backend,std::move(stages),
                        {.execution=ExecutionMode::NativePortableGpu,
                         .contact_notifications=true,
                         .gpu_device_island_admission=device_admission});
                    test::capsule_plane(world);
                    test::capsule_contact_matrix(world,device_admission);
                }
            });
        if(scenario=="all" || scenario=="convex_plane")
            fyzz::tests::measure_gpu_case("sc_pcm","convex_plane",
                [&]{
                    require(has_convex_shader,
                        "Cooked convex GPU case requires compiled hull Dy shader");
                    verify_convex_plane_gpu_solver(
                        backend,argv[1],argv[2],argv[3],argv[4]);
                });
        if(scenario=="all" || scenario=="convex_finite")
            fyzz::tests::measure_gpu_case("sc_pcm","convex_finite",
                [&]{
                    require(has_convex_shader,
                        "Finite convex GPU case requires compiled hull Dy shader");
                    verify_convex_finite_gpu_solver(
                        backend,argv[1],argv[2],argv[3],argv[4]);
                    verify_convex_face_dispatch_window(
                        backend,argv[1],argv[2]);
                });
        if(scenario=="indirect_api")
            fyzz::tests::measure_gpu_case("sc_pcm","indirect_api",
                [&]{verify_device_sc_dy_indirect_api(
                    backend,argv[1],argv[2],argv[3]);});
        if(scenario=="device_admission")
            fyzz::tests::measure_gpu_case("sc_pcm","device_admission",
                [&]{
                    verify_device_sc_dy_task_admission(
                        backend,argv[1],argv[2],argv[3]);
                    verify_device_sc_dy_compact_contact_ranges(
                        backend,argv[1],argv[2],argv[3]);
                    verify_device_sc_dy_compact_contact_ranges(
                        backend,argv[1],argv[2],argv[3],true);
                    verify_mixed_pre_witness_numerical(
                        backend,argv[1],argv[2],argv[3]);
                    verify_device_sc_dy_sparse_task_windows(
                        backend,argv[1],argv[2],argv[3]);
                    verify_device_sc_dy_sparse_task_windows(
                        backend,argv[1],argv[2],argv[3],true);
                });
        if(scenario=="all" || scenario=="friction_normal")
            fyzz::tests::measure_gpu_case("sc_pcm","friction_normal",
                [&]{
                    verify_pcm_friction_normal_revalidation(
                        backend,argv[1],argv[2],argv[3]);
                    verify_scene_normal_only_multi_patch(
                        backend,argv[1],argv[2],argv[3]);
                });
        if(scenario=="device_admission_scene")
            fyzz::tests::measure_gpu_case("sc_pcm","device_admission_scene",
                [&]{
                    verify_gpu_single_island_hybrid_solver(
                        backend,argv[1],argv[2],argv[3],true);
                    verify_connected_pre_witness_island_admission(
                        backend,argv[1],argv[2],argv[3]);
                    verify_single_body_pre_witness_contact(
                        backend,argv[1],argv[2],argv[3]);
                    verify_retained_dormant_contact_admission(
                        backend,argv[1],argv[2],argv[3]);
                    verify_sleeping_new_touch_device_admission(
                        backend,argv[1],argv[2],argv[3]);
                    verify_world_device_island_admission(
                        backend,argv[1],argv[2],argv[3]);
                    verify_early_pcm_island_pipeline(
                        backend,argv[1],argv[2],argv[3]);
                    verify_early_pcm_island_pipeline(
                        backend,argv[1],argv[2],argv[3],true);
                    verify_early_pcm_island_pipeline(
                        backend,argv[1],argv[2],argv[3],false,true);
                    verify_early_pcm_island_pipeline(
                        backend,argv[1],argv[2],argv[3],true,true);
                    verify_early_pcm_island_pipeline(
                        backend,argv[1],argv[2],argv[3],
                        false,false,false,true);
                    verify_single_pcm_joint_island_admission(
                        backend,argv[1],argv[2],argv[3]);
                    verify_sparse_large_device_response_graph(
                        backend,argv[1],argv[2],argv[3]);
                    verify_resident_wide_device_response(
                        backend,argv[1],argv[2],argv[3]);
                    verify_low_degree_resident_schedule(
                        backend,argv[1],argv[2],argv[3]);
                    verify_early_pcm_island_pipeline(
                        backend,argv[1],argv[2],argv[3],
                        false,false,true);
                    verify_host_lane_packed_islands(
                        backend,argv[1],argv[2],argv[3],true);
                });
        if(scenario=="all" || scenario=="scene")
            fyzz::tests::measure_gpu_case("sc_pcm","scene",
                [&]{
                    fyzz::tests::measure_gpu_case("sc_pcm.scene","pcm",
                        [&]{verify(backend,argv[1],argv[2]);});
                    fyzz::tests::measure_gpu_case("sc_pcm.scene","queued_dy",
                        [&]{verify_queued_pcm_dy(backend,argv[1],argv[2],argv[3]);});
                    fyzz::tests::measure_gpu_case("sc_pcm.scene","device_admission",
                        [&]{verify_device_sc_dy_task_admission(
                            backend,argv[1],argv[2],argv[3]);});
                });
        if(scenario=="all" || scenario=="sparse_contacts")
            fyzz::tests::measure_gpu_case("sc_pcm","sparse_contacts",
                [&]{
                    verify_sparse_contact_stream(backend,argv[1],argv[2]);
                    verify_dormant_contact_stream(backend,argv[1],argv[2]);
                    verify_dormant_empty_pcm(backend,argv[1],argv[2]);
                });
        if(scenario=="all" || scenario=="coupled_stack")
            fyzz::tests::measure_gpu_case("sc_pcm","coupled_stack",
                [&]{verify_coupled_rigid_stack(backend,argv[1],argv[2]);});
        if(scenario=="all" || scenario=="single_island")
            fyzz::tests::measure_gpu_case("sc_pcm","single_island",
                [&]{verify_gpu_single_island_hybrid_solver(
                    backend,argv[1],argv[2],argv[3]);});
        if(scenario=="all" || scenario=="coupled_solver")
            fyzz::tests::measure_gpu_case("sc_pcm","coupled_solver",
                [&]{
                    for(std::uint32_t spring=0u;spring<3u;++spring)
                        verify_gpu_coupled_solver(
                            backend,argv[1],argv[2],argv[3],spring);
                });
        if(scenario=="all" || scenario=="legacy_gu_solver")
            fyzz::tests::measure_gpu_case("sc_pcm","legacy_gu_solver",
                [&]{
                    verify_cpu_gu_gpu_dy_solver(
                        backend,argv[1],argv[2],argv[3]);
                    verify_retired_bridge_wake_admission(
                        backend,argv[1],argv[2],argv[3],true);
                });
        if(scenario=="aggregate_coupled") {
            require(argc==7 && has_convex_shader,
                "Integrated aggregate scene needs the aggregate manifest");
            fyzz::tests::measure_gpu_case("sc_pcm","aggregate_coupled",
                [&]{
                    verify_aggregate_snapshot_in_producer_submission(
                        backend,argv[1],argv[6]);
                    verify_integrated_aggregate_gpu_pipeline(
                        backend,argv[1],argv[2],argv[3],argv[4],argv[6]);
                });
        }
        if(scenario=="all" || scenario=="plane_only_pcm")
            fyzz::tests::measure_gpu_case("sc_pcm","plane_only_pcm",
                [&]{verify_plane_pcm_without_finite_pcm(
                    backend,argv[1],argv[2],argv[3]);});
        if(scenario=="all" || scenario=="dy_switch")
            fyzz::tests::measure_gpu_case("sc_pcm","dy_switch",
                [&]{verify_dy_execution_switch(
                    backend,argv[1],argv[2],argv[3]);});
        if(scenario=="all" || scenario=="mixed_solver")
            fyzz::tests::measure_gpu_case("sc_pcm","mixed_solver",
                [&]{verify_mixed_gu_pcm_gpu_dy_solver(
                    backend,argv[1],argv[2],argv[3]);});
        if(scenario=="device_admission_mixed_scene")
            fyzz::tests::measure_gpu_case("sc_pcm","device_admission_mixed_scene",
                [&]{
                    verify_mixed_gu_pcm_gpu_dy_solver(
                        backend,argv[1],argv[2],argv[3],true);
                    verify_mixed_gu_pcm_gpu_dy_solver(
                        backend,argv[1],argv[2],argv[3],true,true);
                });
        if(scenario=="all" || scenario=="distance_solver")
            fyzz::tests::measure_gpu_case("sc_pcm","distance_solver",
                [&]{verify_gpu_distance_solver(
                    backend,argv[1],argv[2],argv[3]);});
        if(scenario=="device_admission_joint_scene")
            fyzz::tests::measure_gpu_case("sc_pcm","device_admission_joint_scene",
                [&]{
                    verify_joint_only_device_admission(
                        backend,argv[1],argv[2],argv[3]);
                    verify_gpu_distance_solver(
                        backend,argv[1],argv[2],argv[3],true);
                });
        if(scenario=="all" || scenario=="host_packed")
            fyzz::tests::measure_gpu_case("sc_pcm","host_packed",
                [&]{verify_host_lane_packed_islands(
                    backend,argv[1],argv[2],argv[3]);});
        if(scenario=="all" || scenario=="free_integration")
            fyzz::tests::measure_gpu_case("sc_pcm","free_integration",
                [&]{verify_gpu_free_integration(backend,argv[1],argv[2],argv[3]);});
        if(scenario=="zero_response_wide")
            fyzz::tests::measure_gpu_case("sc_pcm","zero_response_wide",
                [&]{
                    verify_gpu_zero_response_wide_island(
                        backend,argv[1],argv[2],argv[3],
                        fyzz::native::gpu_dy_cross_group_color_min+1u,false);
                    verify_gpu_zero_response_wide_island(
                        backend,argv[1],argv[2],argv[3],640u,true);
                });
        if(scenario=="all" || scenario=="wide_islands")
            fyzz::tests::measure_gpu_case("sc_pcm","multiwave_coloring",
                [&]{verify_gpu_high_degree_coloring(
                    backend,argv[1],argv[2],argv[3]);});
        if(scenario=="all" || scenario=="wide_islands")
            fyzz::tests::measure_gpu_case("sc_pcm","pure_dynamic_hub",
                [&]{verify_gpu_high_degree_coloring(
                    backend,argv[1],argv[2],argv[3],36u,false,2u,true);});
        if(scenario=="all" || scenario=="wide_islands" ||
           scenario=="star_island")
            fyzz::tests::measure_gpu_case("sc_pcm","star_island",
                [&]{verify_gpu_high_degree_coloring(
                    backend,argv[1],argv[2],argv[3],1024u);});
        if(scenario=="dual_hub")
            fyzz::tests::measure_gpu_case("sc_pcm","dual_hub",
                [&]{verify_gpu_high_degree_coloring(
                    backend,argv[1],argv[2],argv[3],68u,true,2u);});
        if(scenario=="star_island_10k")
            fyzz::tests::measure_gpu_case("sc_pcm","star_island_10k",
                [&]{verify_gpu_high_degree_coloring(
                    backend,argv[1],argv[2],argv[3],10000u);});
        if(scenario=="all" || scenario=="wide_islands" ||
           scenario=="wide_islands_10k" ||
           scenario=="wide_islands_diagnose" ||
           scenario=="wide_islands_diagnose_no_friction" ||
           scenario=="wide_islands_diagnose_no_strong_friction" ||
           scenario=="wide_islands_diagnose_10k" ||
           scenario=="wide_islands_diagnose_10k_no_friction" ||
           scenario=="wide_islands_diagnose_10k_no_strong_friction") {
            const bool large=scenario=="wide_islands_10k" ||
                scenario.starts_with("wide_islands_diagnose_10k");
            const bool diagnose=scenario.starts_with("wide_islands_diagnose");
            const bool no_friction=diagnose && scenario.ends_with("_no_friction");
            const bool no_strong_friction=
                diagnose && scenario.ends_with("_no_strong_friction");
            fyzz::tests::measure_gpu_case("sc_pcm",scenario=="all" ?
                "wide_islands" : scenario,
                [&]{verify_gpu_wide_island_solver(
                    backend,argv[1],argv[2],argv[3],
                    large ? 10240u : 768u,diagnose,
                    no_friction,no_strong_friction);});
        }
        if(dense_scene) {
            using namespace fyzz;
            const auto width=test::dense::width_for(scenario);
            // The lattice admits up to 26 neighboring AABBs per sphere,
            // plus wall pairs; reserve additional capacity for frame churn.
            const auto report_capacity=32u*width*width*width;
            if(scenario=="hardware_dense_smoke") {
                auto bounded=create_native_gpu_world(backend,
                    load_native_gpu_sap_shaders(backend,argv[1]),
                    {.execution=ExecutionMode::NativePortableGpu,
                     .gpu_sap_report_capacity=1u});
                for(unsigned i=0u;i<3u;++i)
                    bounded.add_dynamic_sphere(0.5f,{0.9f*float(i),0.f,0.f},1.f);
                bool rejected=false;
                try {bounded.step(1.f/120.f);}
                catch(const std::overflow_error& error) {
                    const std::string_view message{error.what()};
                    rejected=message.find("report capacity overflow: required ")!=std::string_view::npos &&
                        message.ends_with(", capacity 1");
                }
                require(rejected,"GPU world did not enforce its SAP report budget");
            }
            const bool gpu_first=argc==7 && std::string_view(argv[6])=="gpu-first";
            const auto run=[&](bool gpu_dy,bool device_admission,std::string_view executor) {
                auto world=create_native_gpu_world(
                    backend,NativeGpuPipelineShaders{
                        .sap=load_native_gpu_sap_shaders(backend,argv[1]),
                        .pcm=load_native_gpu_pcm_shaders(backend,argv[2]),
                        .dy=load_native_gpu_dy_shaders(backend,argv[3])},
                    {.execution=ExecutionMode::NativePortableGpu,
                     .gpu_device_island_admission=device_admission,
                     .gpu_sap_report_capacity=report_capacity});
                world.set_gpu_dy_enabled(gpu_dy);
                test::dense::run(world,scenario,executor,gpu_dy,device_admission);
            };
            if(gpu_first) {
                run(true,true,"gpu_device");
                run(true,false,"gpu_host");
                run(false,false,"hybrid_cpu_dy");
            } else {
                run(false,false,"hybrid_cpu_dy");
                run(true,false,"gpu_host");
                run(true,true,"gpu_device");
            }
        }
        if(hardware_scene)
            fyzz::tests::measure_gpu_case("hardware_scene",scenario,
                [&]{qualify_hardware_scene(
                    backend,argv[1],argv[2],argv[3],
                    scenario=="hardware_scene_1k"?1000u:10000u,
                    argc==7 && std::string_view(argv[6])=="gpu-first",
                    scenario=="hardware_scene_10k_spheres",
                    scenario=="hardware_scene_10k_no_friction");});
        std::cout<<"Native Sc GPU PCM scene "<<scenario<<" PASS\n";
        return 0;
    }catch(const std::exception& error) {
        std::cerr<<"Native Sc GPU PCM scene regression FAILED: "
                  <<error.what()<<'\n';
        return 1;
    }
}
