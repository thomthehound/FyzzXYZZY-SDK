// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "native/scene.h"
#include "hardware_profile.h"
#include "fyzzxyzzy/native_gpu_world.h"
#include "physx_gpu/source_native_view.h"
#include "physx_gpu/source_frame_input_arena_native.h"
#include "physx_gpu/frame_working_set.h"
#include "physx_gpu/source_sap_dma_native.h"
#include "physx_gpu/source_sc_device_islands_native.h"
#include "physx_gpu/source_pcm_box_candidates_native.h"
#include "physx_port/gpucommon/PxgCudaBuffer.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace fyzz::physx_gpu {

struct SourceDyShapeAdmission {
    void* owner=nullptr;
    std::uint32_t (*resolve)(void*,std::uint32_t,bool&)=nullptr;
};

// Device-authored PCM contact extent travels with the existing patch report.
inline constexpr auto source_dy_pcm_extent_valid_bit=native::gpu_dy_pcm_extent_valid_bit;
inline constexpr auto source_dy_pcm_extent_shift=native::gpu_dy_pcm_extent_shift;
inline constexpr auto source_dy_pcm_extent_count_mask=native::gpu_dy_pcm_extent_count_mask;
inline constexpr std::uint32_t source_dy_pcm_compacted_bit=1u<<28u;

using SourceDyPackedContactPrepNative=native::GpuDyPackedContactPrep;
using SourceDyContactMaterialNative=native::GpuDyNumericalMaterial;
using SourceDyContactMaterialHash=native::GpuDyNumericalMaterialHash;
static_assert(sizeof(SourceDyContactMaterialNative)==28u);
inline constexpr std::size_t source_dy_contact_frame_bytes=64u;
inline constexpr std::size_t source_dy_friction_history_stride=
    2u*sizeof(native::GpuDyFrictionHistoryRecord);
using SourceDyPcmPatchSeedNative=native::GpuDyPcmPatchSeed;
static_assert(sizeof(SourceDyPcmPatchSeedNative)==20u);
struct SourceDyExplicitPcmPatchNative {
    std::uint32_t row_offset;
    SourceDyPcmPatchSeedNative patch;
};
static_assert(sizeof(SourceDyExplicitPcmPatchNative)==24u);
using SourceDyManagerSeedNative=std::uint32_t;

// Numerical properties follow the actor slot, not solver ordering.
struct SourceDyActorNumericalNative {
    std::uint32_t shape_count_and_locks=0u;
    std::uint32_t source_element=0xffffffffu;
    std::uint32_t counted_interactions=0u;
    bool operator==(const SourceDyActorNumericalNative&) const=default;
};
static_assert(sizeof(SourceDyActorNumericalNative)==12u);

// Ordinal records carry only numerical addressing and per-step inputs.
struct SourceDyPackedIntegrationNative {
    float seconds=0.0f;
    std::uint32_t active=0u;
    std::uint32_t pose_index=0xffffffffu;
    std::uint32_t actor_slot=0xffffffffu;
    std::uint32_t velocity_offset=0xffffffffu;
    std::uint32_t force_offset=0xffffffffu;
};
static_assert(sizeof(SourceDyPackedIntegrationNative)==24u &&
              offsetof(SourceDyPackedIntegrationNative,active)==4u &&
              offsetof(SourceDyPackedIntegrationNative,pose_index)==8u &&
              offsetof(SourceDyPackedIntegrationNative,actor_slot)==12u &&
              offsetof(SourceDyPackedIntegrationNative,velocity_offset)==16u &&
              offsetof(SourceDyPackedIntegrationNative,force_offset)==20u);
struct SourceDyMotionReportNative {
    std::uint32_t integrated_count=0u,deactivation_count=0u;
    std::uint32_t rejected_ordinal=0xffffffffu,deactivation_capacity=0u;
};
static_assert(sizeof(SourceDyMotionReportNative)==16u);
inline constexpr std::uint32_t source_dy_device_inertia_flag=0x4000u;
inline constexpr std::uint32_t source_dy_conditional_integration_flag=0x8000u;
inline constexpr std::uint32_t source_dy_wake_integration_flag=0x10000000u;
inline constexpr std::uint32_t source_dy_compact_result_flag=0x20000000u;
static_assert(((source_dy_device_inertia_flag|source_dy_conditional_integration_flag|
                source_dy_wake_integration_flag|source_dy_compact_result_flag)&
    ((63u<<8u)|(4095u<<16u)|1u|8u|16u|32u|64u|128u))==0u);
struct SourceDyPreparedVelocityNative {
    float linear[3]{},angular[3]{};
};
static_assert(sizeof(SourceDyPreparedVelocityNative)==24u);
struct SourceDyHostPoseNative {
    float position[3]{},orientation[4]{};
};
static_assert(sizeof(SourceDyHostPoseNative)==28u);
struct SourceDyActorLocalNative {
    float position[3]{},orientation[4]{};
    float inverse_mass=0.0f;
    // Stable authored dynamics precede GPU-owned motion and sleep state.
    float linear_damping=0.0f,angular_damping=0.0f;
    float max_linear_speed_squared=0.0f,max_angular_speed_squared=0.0f;
    float inverse_inertia_local[3]{};
    std::uint32_t dynamics_flags=0u;
    float linear_velocity[3]{},angular_velocity[3]{};
    // Dy owns wake arbitration across frames. Sc mirrors this state
    // after a validated device solve for rollback and public queries.
    float wake_counter=0.4f;
    float sleep_linear_acc[3]{},sleep_angular_acc[3]{};
    // Dy integrates the actor frame independently of attached shape storage.
    float world_position[3]{},world_orientation[4]{};
};
static_assert(sizeof(SourceDyActorLocalNative)==native::gpu_dy_actor_local_stride &&
              offsetof(SourceDyActorLocalNative,inverse_mass)==28u &&
              offsetof(SourceDyActorLocalNative,linear_damping)==32u &&
              offsetof(SourceDyActorLocalNative,dynamics_flags)==60u &&
              offsetof(SourceDyActorLocalNative,linear_velocity)==64u &&
              offsetof(SourceDyActorLocalNative,angular_velocity)==76u &&
              offsetof(SourceDyActorLocalNative,wake_counter)==88u &&
              offsetof(SourceDyActorLocalNative,sleep_linear_acc)==92u &&
              offsetof(SourceDyActorLocalNative,sleep_angular_acc)==104u &&
              offsetof(SourceDyActorLocalNative,world_position)==116u &&
              offsetof(SourceDyActorLocalNative,world_orientation)==128u);

struct SourceDyLaunchStats {
    std::size_t device_colored_tasks=0u;
    std::size_t device_colored_descriptors=0u;
    // Only wide-task candidates require a host degree analysis.
    std::size_t host_degree_scanned_descriptors=0u;
    std::size_t wide_tasks=0u;
    std::size_t max_partition_groups=0u;
    std::size_t dispatches=0u;
    std::size_t constraint_preparation_dispatches=0u;
    std::size_t motion_capture_dispatches=0u;
    // Cooperative numerical launches and packed launches are counted separately.
    std::size_t device_island_indirect_dispatches=0u;
    std::size_t device_packed_indirect_dispatches=0u;
    std::size_t packed_contact_dispatches=0u,packed_joint_dispatches=0u;
    std::size_t packed_local_contact_dispatches=0u,packed_host_contact_dispatches=0u;
    std::size_t packed_point_dispatches=0u,packed_single_patch_dispatches=0u;
    bool device_packed_only=false;
    std::size_t compact_color_dispatches=0u,compact_integration_dispatches=0u;
    std::size_t compact_preparation_dispatches=0u,independent_dispatches=0u;
    std::size_t wide_initial_dispatches=0u;
    std::size_t host_lane_packed_tasks=0u;
    std::size_t device_admitted_tasks=0u;
    std::size_t device_admitted_bodies=0u;
    std::size_t device_admitted_descriptors=0u;
    std::size_t device_task_readback_bytes=0u;
    std::size_t device_epoch_error_readback_bytes=0u;
    std::size_t device_contact_admission_readback_bytes=0u;
    std::size_t device_body_admission_readback_bytes=0u;
    std::size_t anchor_position_result_bytes=0u;
    bool device_anchor_publication=false;
    std::size_t omitted_contact_result_bytes=0u,contact_result_download_spans=0u;
    std::size_t pcm_result_source_visits=0u;
    std::size_t tile_bytes=0u;
    std::size_t device_partition_tile_bytes=0u;
    std::size_t resident_wide_task_list_bytes=0u;
    std::size_t mapped_result_bytes=0u;
    std::size_t body_result_bytes=0u,omitted_inactive_result_bytes=0u;
    std::size_t integration_record_bytes=0u,retained_integration_prefix_records=0u;
    std::size_t actor_numerical_bytes=0u,actor_numerical_upload_bytes=0u;
    std::size_t actor_numerical_upload_spans=0u;
    std::size_t actor_numerical_reuses=0u;
    std::size_t actor_publication_mirror_bytes=0u,motion_report_readback_bytes=0u;
    std::size_t integration_admission_visits=0u,integration_packing_visits=0u;
    std::size_t integration_admission_materializations=0u;
    std::size_t integration_source_bytes=0u,actor_numerical_property_reads=0u;
    std::size_t integration_record_upload_bytes=0u;
    std::size_t integration_record_upload_spans=0u;
    std::size_t integration_payload_reads=0u;
    std::size_t resident_integration_records=0u,unchanged_integration_records=0u;
    std::size_t actor_view_bytes=0u,joint_view_bytes=0u;
    std::size_t free_candidate_scan_rows=0u,free_candidate_ordinal_bytes=0u;
    std::size_t mapped_input_bytes=0u;
    std::size_t contact_material_bytes=0u;
    std::size_t retained_contact_prep_bytes=0u,retained_contact_material_bytes=0u;
    std::size_t contact_prep_upload_bytes=0u,contact_material_upload_bytes=0u;
    std::size_t contact_source_upload_spans=0u,contact_source_copy_bytes=0u;
    std::size_t contact_prep_storage_capacity=0u,contact_material_storage_capacity=0u;
    bool contact_material_table_reused=false;
    std::size_t retained_dynamic_contact_refs=0u;
    std::size_t manager_source_visits=0u,pcm_history_rechecks=0u;
    std::size_t fused_pcm_source_visits=0u;
    bool sc_pcm_capacity=false,sc_pcm_preps=false;
    std::size_t device_friction_history_sources=0u;
    std::size_t local_friction_source_visits=0u,host_anchor_input_patches=0u;
    std::size_t omitted_pcm_anchor_reservation_bytes=0u;
    std::size_t cpu_gu_manager_fixups=0u;
    std::size_t device_manager_seed_bytes=0u,device_manager_storage_bytes=0u;
    std::size_t retained_manager_seed_bytes=0u;
    std::size_t device_manager_authored_count=0u;
    std::size_t device_patch_seed_bytes=0u,device_patch_storage_bytes=0u;
    std::size_t retained_patch_seed_bytes=0u,pcm_patch_seed_upload_bytes=0u;
    std::size_t numerical_arena_capacity=0u;
    std::size_t numerical_arena_bytes=0u;
    std::size_t solver_body_numerical_bytes=0u;
    std::size_t numerical_arena_padding_bytes=0u;
    std::size_t friction_history_bytes=0u,friction_history_capacity=0u;
    std::size_t friction_history_copy_bytes=0u;
    std::size_t retained_friction_source_capacity=0u;
    std::size_t device_partition_indirect_dispatches=0u;
    std::size_t resident_fused_workgroups=0u;
    bool resident_wide_schedule=false;
    bool resident_schedule_reuse_candidate=false;
    bool resident_schedule_reused=false;
    // Device-written descriptors, partition ranges, tasks, and ordinals
    // omitted from the host numerical input packet.
    std::size_t device_generated_bytes=0u;
    std::size_t omitted_partition_scratch_bytes=0u;
    std::size_t aliased_partition_scratch_bytes=0u;
    std::size_t device_source_copy_bytes=0u;
    std::size_t device_source_descriptors=0u;
    std::size_t host_descriptor_inputs=0u;
    std::size_t source_descriptor_upload_bytes=0u;
    // Native Sc initializes transient solver bodies from the resident
    // actor inverse masses; standalone Dy retains explicit input support.
    std::size_t device_initialized_bodies=0u;
    std::size_t device_body_upload_bytes=0u;
    std::size_t device_initialization_dispatches=0u;
    std::size_t device_world_inertia_bodies=0u;
    std::size_t host_inertia_upload_bytes=0u;
    std::size_t device_inertia_generated_bytes=0u;
    std::size_t world_inertia_numerical_bytes=0u;
    std::size_t device_world_motion_bodies=0u;
    std::size_t actor_local_upload_bytes=0u;
    std::size_t host_contact_source_bytes=0u;
    std::size_t retained_friction_source_bytes=0u;
    std::size_t prewitness_retained_friction_upload_bytes=0u;
    std::size_t late_retained_friction_upload_bytes=0u;
    std::size_t prewitness_retained_friction_direct_bytes=0u;
    std::size_t late_retained_friction_direct_bytes=0u;
    std::size_t resident_immovable_contact_bodies=0u;
    std::size_t inline_contact_body_bytes=0u;
    std::size_t actor_local_upload_spans=0u;
    std::size_t prewitness_actor_local_upload_bytes=0u;
    std::size_t prewitness_actor_local_upload_spans=0u;
    std::size_t prewitness_actor_metadata_reuses=0u;
    std::size_t device_upload_batches=0u;
    std::size_t reused_actor_local_poses=0u;
    std::size_t resident_velocity_reuses=0u;
    std::size_t prepared_velocity_updated_bodies=0u;
    std::size_t prepared_velocity_upload_bytes=0u;
    std::size_t device_joint_input_rows=0u;
    std::size_t device_joint_geometry_count=0u;
    std::size_t joint_row_input_bytes=0u;
    std::size_t compact_joint_source_bytes=0u;
    std::size_t joint_source_relocations=0u;
    std::size_t joint_numerical_bytes=0u;
    std::size_t single_anchor_pcm_patches=0u;
    std::size_t normal_numerical_bytes=0u;
    // Normal capacity omitted before submission.
    std::size_t local_normal_rows=0u;
    std::size_t friction_numerical_bytes=0u,local_friction_rows=0u;
    std::size_t shared_friction_basis_bytes=0u;
    std::size_t friction_row_map_bytes=0u;
    std::size_t local_joint_rows=0u;
    std::size_t device_joint_metadata_upload_bytes=0u;
    std::size_t prewitness_joint_source_upload_bytes=0u;
    std::size_t resident_joint_source_bytes=0u;
    std::size_t device_joint_metadata_upload_spans=0u;
    std::size_t device_joint_metadata_reuses=0u;
    std::size_t joint_admission_validation_visits=0u;
    std::size_t joint_admission_upload_bytes=0u;
    std::size_t device_preintegrated_bodies=0u;
    std::size_t force_mod_upload_bytes=0u;
    std::size_t free_velocity_readback_bytes=0u;
    std::size_t device_sleep_bodies=0u;
    std::size_t sleep_readback_bytes=0u;
};

// Dy's original per-task conflict partitions and prepared 1D rows are
// transferred as one transient source-heap allocation. The native Scene
// remains the sole source state owner. One submission orders all solver
// dispatches and preserves the position-phase motion snapshot.
class SourceDyDistanceNativeStage final {
public:
    SourceDyDistanceNativeStage(compute::Context& context,
        CudaDeviceAddressMap& addresses,SourceSapDmaNative& stream,
        physx::PxgHeapMemoryAllocator& allocator,NativeGpuDyShaders shaders,
        std::optional<NativeGpuDyShaders> convex_shaders=std::nullopt)
        : context_(context),addresses_(addresses),stream_(stream),
          arena_(allocator,physx::PxsHeapStats::eSOLVER),
          friction_history_(allocator,physx::PxsHeapStats::eSOLVER),
          previous_friction_history_(allocator,physx::PxsHeapStats::eSOLVER),
          actor_locals_(allocator,physx::PxsHeapStats::eSOLVER),
          joint_sources_(allocator,physx::PxsHeapStats::eSOLVER),
          retained_sources_(allocator,physx::PxsHeapStats::eSOLVER),
          contact_prep_sources_(allocator,physx::PxsHeapStats::eSOLVER),
          contact_material_sources_(allocator,physx::PxsHeapStats::eSOLVER),
          pcm_patch_sources_(allocator,physx::PxsHeapStats::eSOLVER),
          integration_records_(allocator,physx::PxsHeapStats::eSOLVER),
          actor_numerical_sources_(allocator,physx::PxsHeapStats::eSOLVER),
          retained_frame_input_(context,addresses,stream) {
        const auto& info=context_.device_info();
        if(info.max_workgroup_invocations<128u ||
           info.max_workgroup_size[0]<128u ||
           !info.max_workgroup_count[0] ||
           !info.max_storage_buffer_range)
            throw std::runtime_error("Source Dy GPU partition workgroup unavailable");
        alignment_=static_cast<std::size_t>(
            std::max<std::uint64_t>(4u,info.storage_buffer_offset_alignment));
        max_view_=info.max_storage_buffer_range;
        shaders_=std::move(shaders);
        convex_shaders_=std::move(convex_shaders);
        const auto format=shaders_.front().format;
        const auto validate=[format](const NativeGpuDyShaders& bundle) {
            for(const auto& shader:bundle)
                if(shader.bytes.empty() || shader.format!=format)
                    throw std::invalid_argument("Incomplete or incompatible Dy execution shader bundle");
        };
        validate(shaders_);
        if(convex_shaders_) {
            validate(*convex_shaders_);
            for(std::size_t i=0u;i<convex_shaders_->size();++i)
                if(!hull_integration(static_cast<NativeGpuDyStage>(i)))
                    (*convex_shaders_)[i]=compute::ShaderBinary{};
        }
    }
    SourceDyDistanceNativeStage(const SourceDyDistanceNativeStage&)=delete;
    SourceDyDistanceNativeStage& operator=(const SourceDyDistanceNativeStage&)=delete;
    ~SourceDyDistanceNativeStage() {
        for(const auto pipeline:pipelines_)
            if(pipeline)context_.destroy_compute_pipeline(pipeline);
        for(const auto pipeline:convex_pipelines_)
            if(pipeline)context_.destroy_compute_pipeline(pipeline);
        if(partition_dispatch_buffer_)
            context_.retire_buffer(partition_dispatch_buffer_);
        if(input_upload_buffer_)context_.retire_buffer(input_upload_buffer_);
        arena_.deallocate();
        friction_history_.deallocate();
        previous_friction_history_.deallocate();
        actor_locals_.deallocate();
        joint_sources_.deallocate();
        retained_sources_.deallocate();
        contact_prep_sources_.deallocate();
        contact_material_sources_.deallocate();
        pcm_patch_sources_.deallocate();
        integration_records_.deallocate();
        actor_numerical_sources_.deallocate();
    }
    native::GpuDyActorMetadataView actor_metadata() const noexcept {
        return {actor_state_,actor_metadata_valid,actor_pose_valid,
                actor_velocity_valid,actor_prewitness_staged,actor_numerical_valid_};
    }
    void invalidate_actor_metadata(BodyId id) noexcept {
        resident_pcm_layout_={};
        if(id<actor_state_.size())actor_state_[id]&=~actor_metadata_valid;
    }
    void invalidate_actor_numerical(BodyId id) noexcept {
        resident_pcm_layout_={};
        if(id<actor_numerical_valid_.size())actor_numerical_valid_[id]=0u;
    }
    void retire_rigid_actor(BodyId id) noexcept {
        if(id<actor_state_.size())actor_state_[id]=0u;
        invalidate_actor_numerical(id);
    }
    void invalidate_after_rollback() noexcept {
        release_motion_results();
        resident_schedule_committed_=false;
        resident_manager_seed_layout_={};
        resident_patch_seed_layout_={};
        resident_pcm_prep_storage_={};
        resident_pcm_material_storage_={};
        contact_tables_committed_=false;
        solved_since_commit_=false;
        committed_integration_count_=0u;
        actor_numerical_committed_=false;
        frame_packed_={};
        resident_pcm_material_revision_=0u;
        packed_.clear();
        contact_materials_.clear();
        resident_pcm_layout_={};
        pending_solve_.reset();
        admitted_source_words_={};
        admitted_contact_word_count_=0u;
        deferred_result_downloads_.clear();
        result_download_ranges_.clear();
        std::fill(actor_state_.begin(),actor_state_.end(),0u);
        std::fill(joint_source_valid_.begin(),joint_source_valid_.end(),0u);
        resident_joint_admission_revision_=0u;
        actor_local_live_slots_=0u;
        joint_source_live_slots_=0u;
        first_resident_joint_actor_=std::numeric_limits<std::size_t>::max();
        resident_joint_actor_end_=0u;
        if(history_relocation_pending_)
            physx::PxgCudaBuffer::swapBuffer(friction_history_,previous_friction_history_);
        history_relocation_pending_=false;
        friction_history_capacity_=friction_history_live_slots_;
        history_result_ready_=false;
        prewitness_joint_authored_updates_=false;
        prewitness_joint_source_slots_.clear();
        prewitness_joint_source_upload_bytes_=0u;
        prewitness_joint_source_upload_spans_=0u;
        discard_unconsumed_actor_sources();
        prewitness_retained_source_data_=nullptr;
        prewitness_retained_source_count_=0u;
        retained_source_address_=0u;
    }

    void discard_unconsumed_retained_friction_sources() noexcept {
        prewitness_retained_source_data_=nullptr;
        prewitness_retained_source_count_=0u;
        retained_source_address_=0u;
    }

    void enqueue_retained_friction_sources(
        std::span<const native::GpuDyRetainedFrictionCandidate> candidates) {
        if(pending_solve_ || prewitness_retained_source_data_)
            throw std::logic_error(
                "Dy retained friction source overlaps a numerical epoch");
        if(candidates.empty())return;
        upload_retained_friction_sources(candidates);
        prewitness_retained_source_data_=candidates.data();
        prewitness_retained_source_count_=candidates.size();
    }

    void enqueue_joint_sources(
        std::span<const native::GpuDyJointInput> inputs,bool authored_updates=false) {
        if(pending_solve_)
            throw std::logic_error("Dy joint source overlaps a numerical epoch");
        prewitness_joint_authored_updates_=authored_updates;
        prewitness_joint_source_slots_.clear();
        prewitness_joint_source_upload_bytes_=0u;
        prewitness_joint_source_upload_spans_=0u;
        if(inputs.empty())return;
        std::size_t capacity=joint_source_capacity_;
        for(const auto& joint:inputs) {
            if(joint.source_slot==0xffffffffu || joint.kind>4u)
                throw std::logic_error("Native Dy joint has invalid authored identity or kind");
            capacity=std::max(capacity,std::size_t(joint.source_slot)+1u);
            for(const auto id:{joint.rigid_a,joint.rigid_b})
                if(id!=0xffffffffu) {
                    first_resident_joint_actor_=std::min(first_resident_joint_actor_,std::size_t(id));
                    resident_joint_actor_end_=std::max(resident_joint_actor_end_,std::size_t(id)+1u);
                }
        }
        if(capacity>
               (std::numeric_limits<std::uint32_t>::max()-127u)/
                   sizeof(native::GpuDyJointInput) ||
           capacity>max_view_/sizeof(native::GpuDyJointInput))
            throw std::overflow_error("Native Dy joint sources exceed device view");
        joint_source_host_.resize(capacity);
        joint_source_valid_.resize(capacity,0u);
        if(capacity>joint_source_capacity_) {
            resident_joint_admission_revision_=0u;
            joint_sources_.allocateCopyPrefixAsync(
                capacity*sizeof(native::GpuDyJointInput)+127u,
                joint_source_live_slots_*sizeof(native::GpuDyJointInput),
                stream_,PX_FL);
            joint_source_capacity_=capacity;
        }
        for(const auto& joint:inputs) {
            const auto slot=joint.source_slot;
            const auto& previous=joint_source_host_[slot];
            if(!joint_source_valid_[slot] ||
               std::memcmp(&previous,&joint,sizeof(joint))!=0) {
                joint_source_valid_[slot]=0u;
                joint_source_host_[slot]=joint;
                prewitness_joint_source_slots_.push_back(slot);
            }
        }
        std::sort(prewitness_joint_source_slots_.begin(),
                  prewitness_joint_source_slots_.end());
        if(std::adjacent_find(prewitness_joint_source_slots_.begin(),
                              prewitness_joint_source_slots_.end())!=
           prewitness_joint_source_slots_.end())
            throw std::logic_error("Native Dy joint source admitted twice");
        auto& uploads=stream_.upload_scratch();
        uploads.clear();
        for(std::size_t i=0u;i<prewitness_joint_source_slots_.size();) {
            const auto first=prewitness_joint_source_slots_[i];
            auto last=first+1u;
            ++i;
            while(i<prewitness_joint_source_slots_.size() &&
                  prewitness_joint_source_slots_[i]==last) {
                ++last;
                ++i;
            }
            const auto bytes=std::size_t(last-first)*
                sizeof(native::GpuDyJointInput);
            uploads.push_back({
                joint_sources_.getDevicePtr()+std::size_t(first)*
                    sizeof(native::GpuDyJointInput),
                joint_source_host_.data()+first,bytes});
            prewitness_joint_source_upload_bytes_+=bytes;
        }
        prewitness_joint_source_upload_spans_=uploads.size();
        stream_.queue_uploads(uploads);
        if(!prewitness_joint_source_slots_.empty())
            joint_source_live_slots_=std::max(joint_source_live_slots_,
                std::size_t(prewitness_joint_source_slots_.back())+1u);
    }

    void accept_staged_joint_updates() noexcept {
        // The ordered stream owns authored uploads even without a numerical consumer.
        if(prewitness_joint_authored_updates_)
            for(const auto slot:prewitness_joint_source_slots_)
                joint_source_valid_[slot]=1u;
        prewitness_joint_authored_updates_=false;
        prewitness_joint_source_slots_.clear();
    }

    // Only accepted frames age idle numerical storage. Resident actor,
    // joint and friction history are independent of the frame arena.
    void commit_step() {
        discard_unconsumed_actor_sources();
        discard_unconsumed_retained_friction_sources();
        accept_staged_joint_updates();
        prewitness_joint_source_upload_bytes_=0u;
        prewitness_joint_source_upload_spans_=0u;
        const bool solved=std::exchange(solved_since_commit_,false);
        const auto observe=[solved](auto& storage,FrameWorkingSet& working_set) {
            if(working_set.should_contract(solved?storage.size():0u,
                                           storage.capacity())) {
                std::remove_reference_t<decltype(storage)>{}.swap(storage);
                working_set.reset();
            }
        };
        observe(packed_,contact_prep_working_set_);
        observe(contact_materials_,contact_material_working_set_);
        observe(host_anchor_inputs_,host_anchor_working_set_);
        observe(cpu_gu_managers_,cpu_gu_manager_working_set_);
        observe(manager_seeds_,manager_seed_working_set_);
        observe(explicit_manager_sources_,explicit_manager_source_working_set_);
        observe(friction_row_map_,friction_map_working_set_);
        if(!solved)resident_pcm_layout_={};
        if(solved)integration_working_set_.reset();
        else if(integration_working_set_.should_contract(0u,packed_integration_.capacity())) {
            std::vector<SourceDyPackedIntegrationNative>{}.swap(packed_integration_);
            std::vector<std::uint64_t>{}.swap(integration_ownership_);
            integration_records_.deallocateDeferred();
            committed_integration_count_=0u;
            integration_graph_capacity_=0u;
            integration_working_set_.reset();
            integration_device_working_set_.reset();
        }
        observe(sparse_candidate_ordinals_,sparse_candidate_working_set_);
        observe(prepared_velocity_components_,velocity_working_set_);
        observe(force_mod_components_,force_working_set_);
        observe(host_poses_,pose_working_set_);
        const auto retire_idle=[&](auto& buffer,auto& owner,FrameWorkingSet& working_set,bool used) {
            if(!used && buffer.getSize() && working_set.should_contract(0u,buffer.getSize())) {
                buffer.deallocateDeferred();
                owner={};
                working_set.reset();
            }
        };
        retire_idle(contact_prep_sources_,resident_pcm_prep_storage_,contact_prep_device_working_set_,
            solved && !frame_packed_.empty());
        retire_idle(contact_material_sources_,resident_pcm_material_storage_,contact_material_device_working_set_,
            solved && last_schedule_.contact_material_bytes!=0u);
        retire_idle(pcm_patch_sources_,resident_patch_seed_layout_,pcm_patch_device_working_set_,
            solved && last_schedule_.device_patch_seed_bytes!=0u);
        if(solved)return;
        resident_schedule_committed_=false;
        resident_manager_seed_layout_={};
        if(arena_.getSize() &&
           arena_working_set_.should_contract(0u,arena_.getSize())) {
            arena_.deallocateDeferred();
            arena_working_set_.reset();
        }
        if(actor_numerical_sources_.getSize() && actor_numerical_device_working_set_.should_contract(
               0u,actor_numerical_sources_.getSize())) {
            actor_numerical_sources_.deallocateDeferred();
            actor_numerical_committed_=false;
            std::vector<SourceDyActorNumericalNative>{}.swap(actor_numerical_);
            std::vector<std::uint8_t>{}.swap(actor_numerical_valid_);
            actor_numerical_device_working_set_.reset();
        }
        if(input_upload_buffer_ &&
           input_working_set_.should_contract(0u,input_upload_capacity_)) {
            stream_.retire_root(input_upload_buffer_);
            input_upload_buffer_=0u;
            input_upload_capacity_=0u;
            input_working_set_.reset();
        }
        update_partition_dispatch_storage(0u);
        upload_retained_friction_sources({});
    }

    // The Sc transaction accepts the numerical bank after all fallible publication.
    void accept_friction_history() noexcept {
        if(!history_result_ready_)return;
        completed_history_epoch_=history_epoch_;
        friction_history_live_slots_=friction_history_capacity_;
        history_relocation_pending_=false;
        history_result_ready_=false;
    }

    // Current allocations, independently of the last completed solve's metrics.
    std::array<std::size_t,8> transient_storage_capacities() const noexcept {
        return {arena_.getSize(),input_upload_capacity_,
                partition_dispatch_capacity_,
                packed_.capacity()*sizeof(SourceDyPackedContactPrepNative)+
                    contact_materials_.capacity()*sizeof(SourceDyContactMaterialNative)+
                    host_anchor_inputs_.capacity()*sizeof(HostAnchorInput)+
                    cpu_gu_managers_.capacity()*sizeof(std::uint32_t)+
                    manager_seeds_.capacity()*sizeof(SourceDyManagerSeedNative)+
                    explicit_manager_sources_.capacity()*sizeof(native::GpuDyContactManifold)+
                    friction_row_map_.capacity()*sizeof(std::uint32_t),
                packed_integration_.capacity()*sizeof(SourceDyPackedIntegrationNative)+
                    actor_numerical_.capacity()*sizeof(SourceDyActorNumericalNative)+
                    actor_numerical_valid_.capacity()*sizeof(std::uint8_t)+
                    integration_ownership_.capacity()*sizeof(std::uint64_t)+
                    sparse_candidate_ordinals_.capacity()*sizeof(std::uint32_t),
                prepared_velocity_components_.capacity()*sizeof(float),
                force_mod_components_.capacity()*sizeof(float),
                host_poses_.capacity()*sizeof(SourceDyHostPoseNative)};
    }

    void discard_unconsumed_actor_sources() noexcept {
        for(const auto id:prewitness_actor_slots_)
            actor_state_[id]&=~actor_prewitness_mask;
        prewitness_actor_slots_.clear();
        prewitness_actor_local_upload_bytes_=0u;
        prewitness_actor_local_upload_spans_=0u;
        prewitness_actor_metadata_reuses_=0u;
    }

    void enqueue_actor_sources(
        native::GpuDyIntegrationView inputs,std::size_t actor_slot_end) {
        if(pending_solve_)
            throw std::logic_error("Dy actor source overlaps a numerical epoch");
        if(inputs.empty()) {
            if(actor_slot_end)
                throw std::invalid_argument("Empty Dy actor batch has a source extent");
            return;
        }
        if(!actor_slot_end)
            throw std::invalid_argument("Dy actor batch lacks a source extent");
        const std::size_t first_staged_slot=prewitness_actor_slots_.size();
        pending_actor_locals_.clear();
        reserve_actor_local_slots(actor_slot_end);
        std::size_t needed_actor_slots=0u;
        constexpr std::size_t velocity_bytes=24u,sleep_bytes=28u;
        native::GpuDyBodyIntegrationInput scratch{};
        for(std::size_t i=0u;i<inputs.size();++i) {
            const auto source=inputs.source(i);
            const auto id=source.source_actor;
            if(!(source.active&1u) || id>=actor_slot_end ||
               id>(std::numeric_limits<std::uint32_t>::max()-128u)/
                      sizeof(SourceDyActorLocalNative))
                throw std::overflow_error(
                    "Pre-witness Dy actor lacks a valid source slot");
            needed_actor_slots=std::max(needed_actor_slots,std::size_t(id)+1u);
            const auto& input=inputs.authored(i,scratch);
            auto& resident=actor_local_host_[id];
            auto& state=actor_state_[id];
            const bool resident_metadata=
                (input.active&native::gpu_dy_resident_actor_metadata)!=0u;
            const bool immovable=(input.active&0x100u)!=0u;
            bool metadata_changed=false;
            if(resident_metadata) {
                if(!(state&actor_metadata_valid) ||
                   (!inputs.mutation_owned() &&
                    resident.inverse_mass!=input.source_inverse_mass))
                    throw std::logic_error("Dy actor metadata is not resident");
                ++prewitness_actor_metadata_reuses_;
            }else {
                metadata_changed=refresh_actor_metadata(
                    resident,input,(state&actor_metadata_valid)!=0u);
            }
            const bool reuse_pose=(input.active&native::gpu_dy_reuse_actor_pose)!=0u;
            if(reuse_pose && !(state&actor_pose_valid))
                throw std::logic_error("Dy staged pose is not resident");
            const bool pose_changed=!reuse_pose && refresh_actor_pose(
                resident,input,(state&actor_pose_mirror_valid)!=0u);
            if(!reuse_pose)state|=actor_pose_mirror_valid;
            // Resident responding actors supply current sleep state at integration.
            const bool sleep_changed=(!resident_metadata || immovable) &&
                (!(state&actor_metadata_valid) || !(state&actor_sleep_mirror_valid) ||
                 std::memcmp(&resident.wake_counter,
                             &input.wake_counter,sleep_bytes)!=0);
            std::uint8_t dirty=(metadata_changed?1u:0u)|
                (sleep_changed?4u:0u)|(pose_changed?8u:0u);
            if(!(state&(actor_metadata_valid|actor_velocity_valid)) &&
               !immovable) {
                std::memcpy(resident.linear_velocity,input.linear_velocity,
                            velocity_bytes);
                dirty|=2u;
            }
            if(immovable) {
                if(input.source_inverse_mass!=0.0f)
                    throw std::logic_error(
                        "Immovable Dy source has responding inverse mass");
                if(!(state&actor_metadata_valid) ||
                   std::memcmp(resident.linear_velocity,
                               input.linear_velocity,velocity_bytes)!=0) {
                    std::memcpy(resident.linear_velocity,
                                input.linear_velocity,velocity_bytes);
                    dirty|=2u;
                }
                state&=~actor_velocity_valid;
            }
            if(sleep_changed) {
                std::memcpy(&resident.wake_counter,
                            &input.wake_counter,sleep_bytes);
                state|=actor_sleep_mirror_valid;
            }
            state|=(metadata_changed?actor_prewitness_metadata:0u)|
                   (pose_changed?actor_prewitness_pose:0u);
            if(!(state&actor_prewitness_staged)) {
                state|=actor_prewitness_staged;
                prewitness_actor_slots_.push_back(id);
            }
            if(dirty)pending_actor_locals_.push_back({id,dirty});
        }
        if(needed_actor_slots!=actor_slot_end)
            throw std::invalid_argument("Dy actor batch source extent is not exact");
        build_actor_local_uploads();
        for(const auto& upload:actor_local_uploads_)
            prewitness_actor_local_upload_bytes_+=upload.bytes;
        prewitness_actor_local_upload_spans_+=actor_local_uploads_.size();
        stream_.queue_uploads(actor_local_uploads_);
        actor_local_live_slots_=std::max(actor_local_live_slots_,needed_actor_slots);
        for(std::size_t i=first_staged_slot;i<prewitness_actor_slots_.size();++i) {
            const auto id=prewitness_actor_slots_[i];
            actor_state_[id]|=actor_metadata_valid|actor_pose_valid;
        }
    }
    void solve(std::span<native::GpuDyDistanceBody> bodies,
               std::span<native::GpuDyJointRow> rows,
               std::span<const native::GpuDyDistanceDescriptor> descriptors,
               std::span<const std::uint32_t> partition_ends,
               std::span<const std::uint32_t> body_ordinals,
               std::span<native::GpuDyDistanceTask> tasks,
               std::span<float> contact_forces,
               std::span<const native::GpuDyGuContactInput> cpu_gu,
               std::span<native::GpuDyFrictionWriteback> friction,
               std::span<const native::GpuDyFrictionAnchorInput> anchors,
               std::span<native::GpuDyContactPatch> patches,
               std::span<const native::GpuDyContactManifold> manifolds,
               std::span<const std::uint32_t> contact_order,
               std::span<const native::GpuDyContactPrepPair> contact_prep,
               native::GpuDyIntegrationView integration,
               std::span<native::GpuDyIntegratedPose> integrated_poses,
               CudaDeviceAddressMap::Address pcm_contacts,
               std::uint32_t pcm_pair_count,
               CudaDeviceAddressMap::Address shape_cache,
               CudaDeviceAddressMap::Address shape_bounds,
               CudaDeviceAddressMap::Address shape_geometry,
               std::uint32_t shape_capacity,
               CudaDeviceAddressMap::Address convex_vertices,
               std::uint32_t convex_vertex_count,
               bool device_partitions=false,
               std::span<native::GpuDyFrictionAnchorImpulse> anchor_impulses={},
               bool device_initial_bodies=false,
               bool device_world_motion=false,
               bool device_unconstrained_preparation=false,
               std::span<native::GpuDySleepState> sleep_states={},
               std::span<const native::GpuDyJointInput> joint_inputs={},
                std::span<const native::GpuDyJointSource> joint_records={},
                std::uint32_t pcm_edge_capacity=0u) {
        enqueue(bodies,rows,descriptors,partition_ends,body_ordinals,
                tasks,contact_forces,cpu_gu,friction,anchors,patches,
                manifolds,contact_order,contact_prep,integration,
                integrated_poses,pcm_contacts,pcm_pair_count,shape_cache,
                shape_bounds,shape_geometry,shape_capacity,convex_vertices,
                convex_vertex_count,device_partitions,anchor_impulses,
                device_initial_bodies,device_world_motion,
                device_unconstrained_preparation,sleep_states,joint_inputs,
                 std::nullopt,{},true,false,{},{},false,{},{},joint_records,
                 {},{},{},{},pcm_edge_capacity);
        finish();
        accept_friction_history();
    }
    void enqueue(native::GpuDyBodyView bodies,
               std::span<native::GpuDyJointRow> rows,
               std::span<const native::GpuDyDistanceDescriptor> descriptors,
               std::span<const std::uint32_t> partition_ends,
               native::GpuDyBodyOrdinalView body_ordinals,
               std::span<native::GpuDyDistanceTask> tasks,
               native::GpuDyOutputView<float> contact_forces,
               std::span<const native::GpuDyGuContactInput> cpu_gu,
               std::span<native::GpuDyFrictionWriteback> friction,
               std::span<const native::GpuDyFrictionAnchorInput> anchors,
               std::span<native::GpuDyContactPatch> dense_patches,
               std::span<const native::GpuDyContactManifold> dense_manifolds,
               std::span<const std::uint32_t> contact_order,
               std::span<const native::GpuDyContactPrepPair> contact_prep,
               native::GpuDyIntegrationView integration,
               std::span<native::GpuDyIntegratedPose> integrated_poses,
               CudaDeviceAddressMap::Address pcm_contacts,
               std::uint32_t pcm_refresh_count,
               CudaDeviceAddressMap::Address shape_cache,
               CudaDeviceAddressMap::Address shape_bounds,
               CudaDeviceAddressMap::Address shape_geometry,
               std::uint32_t shape_capacity,
               CudaDeviceAddressMap::Address convex_vertices,
               std::uint32_t convex_vertex_count,
               bool device_partitions=false,
               native::GpuDyOutputView<native::GpuDyFrictionAnchorImpulse> anchor_impulses={},
               bool device_initial_bodies=false,
               bool device_world_motion=false,
               bool device_unconstrained_preparation=false,
               std::span<native::GpuDySleepState> sleep_states={},
               std::span<const native::GpuDyJointInput> joint_inputs={},
               std::optional<SourceScDeviceIslandDyView> device_admission=std::nullopt,
               std::span<const compute::DownloadSpan> extra_downloads={},
               bool readback_device_task_records=true,
               bool compact_contact_admission=false,
               std::span<const native::GpuDyCompactContactPrep> compact_contact_prep={},
        std::span<const native::GpuDyRetainedFrictionCandidate> retained_candidates={},
        bool defer_result_dma=false,
        native::GpuDyWideScheduleBounds wide_bounds={},
        native::GpuDyResidentScheduleCapacity resident_capacity={},
         std::span<const native::GpuDyJointSource> joint_records={},
         native::GpuDyResidentManagerSources resident_managers={},
          native::GpuDyPcmPatchSources pcm_patches={},
          native::GpuDyContactSources contact_sources={},
          SourceDyShapeAdmission shape_admission={},
          std::uint32_t pcm_edge_capacity=0u,
          std::uint64_t joint_admission_revision=0u) {
        const bool edge_contact_admission=device_admission &&
            device_admission->layout.edge_contact_admission;
        const auto pcm_source_count=pcm_patches.seeds.empty()
            ?std::size_t(pcm_refresh_count):pcm_patches.size();
        const auto compact_prep_base=edge_contact_admission?pcm_source_count:0u;
        if((pcm_refresh_count || pcm_source_count) &&
           (!pcm_contacts || std::max<std::size_t>(pcm_refresh_count,pcm_source_count)>pcm_edge_capacity))
            throw std::invalid_argument("Dy PCM contact stream lacks its EdgeIndex extent");
        if(pcm_patches.seeds.empty()!=(pcm_patches.size()==0u) ||
           (!pcm_patches.seeds.empty() &&
            ((edge_contact_admission?!pcm_patches.preps.empty():
                pcm_patches.preps.size()<pcm_source_count ||
                pcm_patches.preps.data()!=compact_contact_prep.data()) ||
             pcm_patches.seeds.size()<pcm_source_count ||
             pcm_patches.candidates.size()!=pcm_patches.seeds.size())))
            throw std::invalid_argument("Dy PCM patch source extent differs from producer");
        const native::GpuDyContactPatchView patches{dense_patches,pcm_patches};
        const bool direct_manager_sources=!resident_managers.candidate_edges.empty();
        if((!dense_manifolds.empty() && direct_manager_sources) ||
           (!direct_manager_sources &&
            (!resident_managers.source_indices.empty() || !resident_managers.pcm.empty() ||
             !resident_managers.gu.empty() || !resident_managers.preps.empty())) ||
           (direct_manager_sources &&
            (resident_managers.pcm.data()!=pcm_patches.seeds.data() ||
             resident_managers.pcm.size()!=pcm_patches.seeds.size() ||
             resident_managers.pcm_count!=pcm_patches.size() ||
             (edge_contact_admission?
                !resident_managers.preps.empty() || !resident_managers.source_indices.empty():
                resident_managers.source_indices.size()!=pcm_patches.seeds.size() ||
                resident_managers.preps.size()!=compact_contact_prep.size() ||
                resident_managers.preps.data()!=compact_contact_prep.data()))))
            throw std::invalid_argument("Dy has conflicting contact manager sources");
        const native::GpuDyContactManagerView manifolds{dense_manifolds,resident_managers};
        if(pending_solve_ || motion_result_lease_ || history_relocation_pending_)
            throw std::logic_error("Source Dy numerical epoch already owned");
        if(previous_friction_history_.getSize())previous_friction_history_.deallocate();
        history_result_ready_=false;
        // Every attempt targets the bank opposite the committed epoch, including retries.
        const auto advance=((history_epoch_^completed_history_epoch_)&1u)!=0u?2u:1u;
        if(history_epoch_>((std::uint64_t{1}<<61u)-1u)-advance)
            throw std::overflow_error("Dy friction history epoch exhausted");
        history_epoch_+=advance;
        const auto prior_integration_count=std::exchange(committed_integration_count_,0u);
        const auto prior_graph_capacity=integration_graph_capacity_;
        const auto prior_integration_prefix=std::exchange(resident_integration_prefix_,
            ResidentIntegrationPrefix{});
        const auto prior_actor_numerical_count=actor_numerical_.size();
        const bool prior_actor_numerical=std::exchange(actor_numerical_committed_,false);
        if(!prior_actor_numerical)
            std::fill(actor_numerical_valid_.begin(),actor_numerical_valid_.end(),0u);
        const bool prior_schedule=std::exchange(resident_schedule_committed_,false);
        const auto prior_manager_seeds=std::exchange(
            resident_manager_seed_layout_,std::array<std::uint64_t,4>{});
        const auto prior_patch_seeds=std::exchange(
            resident_patch_seed_layout_,std::array<std::uint64_t,2>{});
        const auto prior_pcm_layout=std::exchange(resident_pcm_layout_,PcmManagerLayout{});
        const auto prior_pcm_material_revision=std::exchange(resident_pcm_material_revision_,0u);
        const bool prior_contact_tables=std::exchange(contact_tables_committed_,false);
        const auto prior_pcm_prep_storage=std::exchange(
            resident_pcm_prep_storage_,std::array<std::uint64_t,2>{});
        const auto prior_pcm_material_storage=std::exchange(
            resident_pcm_material_storage_,std::array<std::uint64_t,2>{});
        frame_packed_={};
        std::size_t pcm_patch_fixup_end=0u;
        const auto prior_tasks=last_schedule_.device_admitted_tasks;
        last_schedule_={};
        if(!contact_prep.empty() && (edge_contact_admission || !compact_contact_prep.empty()))
            throw std::invalid_argument(
                "Native Dy contact preparation has multiple source representations");
        const std::size_t prep_count=
            contact_prep.size()+compact_prep_base+compact_contact_prep.size();
        if(prep_count>(std::numeric_limits<std::uint32_t>::max()-
                       source_dy_contact_frame_bytes)/sizeof(SourceDyPackedContactPrepNative))
            throw std::overflow_error("Source Dy contact prep descriptor overflow");
        const bool resident_contact_sources=!pcm_patches.seeds.empty() &&
            contact_prep.empty() && prep_count>=pcm_source_count &&
            direct_manager_sources &&
            device_admission && device_partitions && device_initial_bodies &&
            device_world_motion && integration.source_indexed(bodies.size()) &&
            !device_admission->deferred_body_remap;
        const bool resident_pcm_sources=resident_contact_sources &&
            prep_count==pcm_source_count && resident_managers.gu.empty();
        const auto& pcm_stream=contact_sources.pcm_stream;
        if(resident_contact_sources && defer_result_dma && compact_contact_admission &&
           !device_admission->admission_in_witness)
            throw std::logic_error("Resident PCM DMA requires joined device admission");
        const bool authored_pcm=resident_contact_sources &&
            device_admission->pcm_capacity.sources!=0u &&
            (!anchor_impulses.empty() || contact_sources.prefix_count==0u) &&
            !pcm_stream.preps.empty();
        if(edge_contact_admission && (!authored_pcm || !compact_contact_admission ||
           pcm_stream.preps.size()!=pcm_patches.seeds.size()))
            throw std::logic_error("Stable Sc contact admission requires edge-owned numerical sources");
        if(authored_pcm &&
           (pcm_stream.preps.size()<prep_count || pcm_stream.materials.empty() ||
            device_admission->contact_manager_capacity!=manifolds.size() ||
            pcm_stream.material_revision==0u || pcm_stream.prep_revision==0u ||
            pcm_stream.bounds.history_end>pcm_edge_capacity))
            throw std::logic_error("Sc PCM numerical input stream has invalid extent");
        last_schedule_.sc_pcm_preps=authored_pcm;
        bool reuse_material_table=authored_pcm
            ?prior_pcm_material_revision==pcm_stream.material_revision
            :prep_count!=0u && packed_.size()==prep_count && !contact_materials_.empty();
        const bool retained_pcm_materials=contact_sources.retained_pcm_materials;
        if(retained_pcm_materials &&
           (!contact_prep.empty() || prep_count!=pcm_source_count ||
            !pcm_contacts || !pcm_source_count))
            throw std::logic_error("Retained Dy material table lacks its PCM source");
        const bool reuse_retained_pcm=!authored_pcm && retained_pcm_materials &&
            prior_actor_numerical && reuse_material_table;
        const bool retain_endpoint_tags=reuse_retained_pcm &&
            device_admission && device_partitions && device_initial_bodies &&
            device_world_motion && !device_admission->deferred_body_remap &&
            direct_manager_sources && !pcm_patches.seeds.empty();
        if((resident_pcm_sources || authored_pcm) &&
           pcm_patches.seeds.size()!=
               device_admission->exclusive_contacts.candidates.size())
            throw std::logic_error("Resident PCM endpoints lack their contact manager records");
        if(authored_pcm) {
            packed_.clear();
            contact_materials_.clear();
        }else {
            packed_.resize(prep_count);
            if(!reuse_material_table)contact_materials_.clear();
        }
        std::unordered_map<SourceDyContactMaterialNative,std::uint32_t,
                           SourceDyContactMaterialHash> material_slots;
        std::size_t live_materials=0u;
        std::uint32_t last_material=0u;
        std::size_t prep_index=0u;
        std::array<float,4> contact_frame{};
        bool first_contact_source=true;
        std::size_t next_history_capacity_=authored_pcm
            ?std::max(friction_history_capacity_,pcm_stream.bounds.history_end)
            :friction_history_capacity_;
        const auto accept_frame=[&](const auto& source) {
            const std::array<float,4> coefficients{
                source.inv_dt,source.seconds,source.rigid_contact_bias,
                source.bounce_threshold};
            if(first_contact_source) {
                contact_frame=coefficients;
                first_contact_source=false;
            }else if(std::memcmp(contact_frame.data(),coefficients.data(),
                                 sizeof(contact_frame))!=0)
                throw std::invalid_argument(
                    "Dy contact sources disagree on frame timestep coefficients");
        };
        const auto append_source=[&](const auto& source,const auto& coefficients,
                                     std::uint32_t manager_edge,std::uint32_t pcm_index) {
            const SourceDyContactMaterialNative material{
                std::bit_cast<std::uint32_t>(coefficients.rest_distance),
                std::bit_cast<std::uint32_t>(coefficients.pair_slop),
                std::bit_cast<std::uint32_t>(coefficients.restitution),
                std::bit_cast<std::uint32_t>(coefficients.damping),
                std::bit_cast<std::uint32_t>(coefficients.max_penetration_bias),
                static_cast<std::uint32_t>(coefficients.acceleration_spring),
                std::bit_cast<std::uint32_t>(coefficients.max_contact_impulse)};
            if(reuse_material_table) {
                const auto prior=packed_[prep_index].material;
                if(prior<contact_materials_.size() &&
                   prior<=live_materials && contact_materials_[prior]==material) {
                    last_material=prior;
                    live_materials=std::max(live_materials,std::size_t(prior)+1u);
                }else {
                    // Exact first-use order preserves the already verified prefix.
                    contact_materials_.resize(live_materials);
                    for(std::uint32_t i=0u;i<live_materials;++i)
                        material_slots.emplace(contact_materials_[i],i);
                    reuse_material_table=false;
                }
            }
            if(!reuse_material_table &&
               (contact_materials_.empty() || contact_materials_[last_material]!=material)) {
                const auto [slot,inserted]=material_slots.try_emplace(
                    material,static_cast<std::uint32_t>(contact_materials_.size()));
                if(inserted)contact_materials_.push_back(material);
                last_material=slot->second;
            }
            packed_[prep_index++]={0xffffffffu,0xffffffffu,last_material,
                pcm_index==0xffffffffu?0xffffffffu:manager_edge,
                source.cpu_gu_offset};
            if(pcm_index==0xffffffffu)return;
            if(!pcm_contacts || pcm_index>=pcm_source_count ||
               manager_edge>=pcm_edge_capacity)
                throw std::logic_error(
                    "Source Dy PCM contact provenance is invalid");
            next_history_capacity_=std::max(next_history_capacity_,
                std::size_t(manager_edge)+1u);
        };
        const auto append_compact_source=[&](std::size_t i) {
            const auto& prep=compact_contact_prep[i];
            const auto edge=prep.manager_edge;
            if(edge>=contact_sources.candidates.size())
                throw std::logic_error("Dy compact contact source lost its EdgeIndex");
            const auto& material=contact_sources.candidates[edge].material;
            if(!material.prepared)
                throw std::logic_error("Dy compact contact source lacks its material");
            const bool reserved=prep.pcm_source==native::gpu_dy_reserved_pcm_source;
            if(reserved!=(i<pcm_patches.size()))
                throw std::logic_error("Dy PCM preparation disagrees with reservation membership");
            append_source(prep,material,edge,
                reserved?static_cast<std::uint32_t>(i):prep.pcm_source);
        };
        {
        FYZZ_PROFILE_SCOPE("dy.pack_contact_materials");
        for(const auto& source:contact_prep) {
            accept_frame(source);
            append_source(source,source,source.pcm_edge,source.pcm_pair_index);
        }
        if(prep_count && contact_prep.empty()) {
            const auto& frame=contact_sources.frame;
            if(!(frame.seconds>0.0f) || frame.inv_dt!=1.0f/frame.seconds ||
               frame.seconds!=integration.frame_seconds())
                throw std::logic_error("Dy compact contact sources lack their frame owner");
            accept_frame(frame);
            if(reuse_retained_pcm) {
                // Unresolved dynamic tags belong to the retained source.
                // Other numerical references are resolved for this frame.
                if(!retain_endpoint_tags)
                    for(auto& packed:packed_) {
                        packed.body0_source=0xffffffffu;
                        packed.body1_source=0xffffffffu;
                    }
                live_materials=contact_materials_.size();
            }else if(!resident_pcm_sources && !authored_pcm)
                for(std::size_t i=0u;i<compact_contact_prep.size();++i)
                    append_compact_source(i);
        }
        FYZZ_PROFILE_COUNTER("dy.retained_pcm_material_sources",
            reuse_retained_pcm?prep_count:0u);
        }
        if(resident_capacity.tasks || resident_capacity.body_ordinals) {
            if(!device_admission || !resident_capacity.tasks ||
               !tasks.empty() || !body_ordinals.empty() ||
               readback_device_task_records)
                throw std::invalid_argument("Dy resident capacity conflicts with host schedule");
        }
        const auto task_capacity=resident_capacity.tasks
            ?resident_capacity.tasks:tasks.size();
        const auto ordinal_capacity=resident_capacity.tasks
            ?resident_capacity.body_ordinals:body_ordinals.size();
        const auto task_bytes=task_capacity*sizeof(native::GpuDyDistanceTask);
        const auto ordinal_bytes=ordinal_capacity*sizeof(std::uint32_t);
        if(device_admission &&
           task_capacity>source_sc_indirect_task_limit(context_.device_info()))
            throw std::out_of_range(
                "Device Sc compact tasks exceed indirect GPU Dy launch capacity");

        const bool mapped_motion=integrated_poses.empty() &&
            device_world_motion && device_unconstrained_preparation &&
            integration.mutation_owned();
        if((!contact_forces.has_host_rows() || !anchor_impulses.has_host_rows()) &&
           !mapped_motion)
            throw std::invalid_argument("Dy device contact extent requires mapped result ownership");
        if(!bodies.has_host_rows() &&
           !(mapped_motion && device_initial_bodies))
            throw std::invalid_argument("Dy device body extent requires mapped motion ownership");
        if(integration.size()<bodies.size() ||
           (!mapped_motion && integrated_poses.size()!=integration.size()) ||
           (task_capacity==0u && integration.size()==bodies.size()))
            throw std::invalid_argument(
                "Source Dy GPU integrateCore inputs do not match solver bodies");
        last_integrated_body_count_=0u;
        last_schedule_.resident_immovable_contact_bodies=0u;
        last_schedule_.inline_contact_body_bytes=0u;
        if(device_initial_bodies && !device_partitions)
            throw std::invalid_argument(
                "Source Dy device body initialization requires device partitions");
        const auto narrow=[](std::size_t value) {
            if(value>=std::numeric_limits<std::uint32_t>::max())
                throw std::overflow_error("Source Dy GPU exceeds 32-bit view ABI");
            return static_cast<std::uint32_t>(value);
        };
        const auto free_bodies=integration.size()-bodies.size();
        const bool source_indexed_integration=integration.source_indexed(bodies.size());
        const auto scheduled_prefix=integration.scheduled_prefix();
        if(scheduled_prefix.count &&
           (scheduled_prefix.count<bodies.size() ||
            scheduled_prefix.count>integration.size() || !source_indexed_integration))
            throw std::logic_error("Scheduled Dy integration has invalid source extent");
        // The independent range starts at a reserved graph capacity, not
        // at the current graph count. Capacity growth relocates bytes only.
        integration_graph_count_=bodies.size();
        integration_graph_capacity_=scheduled_prefix.count
            ?std::max(prior_graph_capacity,
                std::bit_ceil(std::max<std::size_t>(bodies.size(),1u))):0u;
        const bool same_integration_layout=
            (prior_graph_capacity!=0u)==(integration_graph_capacity_!=0u);
        const auto prior_graph_count=prior_integration_prefix.graph_count;
        const auto prior_free_count=prior_graph_capacity && prior_integration_count
            ?prior_integration_count-prior_graph_count:0u;
        const auto prior_record_exists=[&](std::size_t ordinal) {
            if(!same_integration_layout || !prior_integration_count)return false;
            if(!integration_graph_capacity_)return ordinal<prior_integration_count;
            return ordinal<bodies.size()?ordinal<prior_graph_count:
                ordinal-bodies.size()<prior_free_count;
        };
        const ResidentIntegrationPrefix integration_prefix_identity{
            scheduled_prefix.actor_order_epoch,scheduled_prefix.count,bodies.size()};
        const bool retain_integration_prefix=mapped_motion && scheduled_prefix.complete &&
            scheduled_prefix.count!=0u && source_indexed_integration &&
            integration.ownership().empty() && scheduled_prefix.actor_order_epoch!=0u &&
            prior_actor_numerical && same_integration_layout &&
            prior_integration_count>=prior_integration_prefix.count &&
            prior_integration_prefix.actor_order_epoch==scheduled_prefix.actor_order_epoch;
        const auto retained_graph_count=retain_integration_prefix
            ?std::min(prior_graph_count,bodies.size()):0u;
        const auto retained_free_count=retain_integration_prefix && scheduled_prefix.retains_records
            ?std::min(prior_integration_prefix.count-prior_graph_count,
                      scheduled_prefix.count-bodies.size()):0u;
        const auto retained_source=[&](std::size_t ordinal) {
            return ordinal<bodies.size()?ordinal<retained_graph_count:
                ordinal-bodies.size()<retained_free_count;
        };
        bool device_generated_inertia=device_world_motion;
        bool has_shape_targets=false;
        std::size_t active_bodies=0u,needed_actor_slots=0u;
        std::size_t first_actor_slot=std::numeric_limits<std::size_t>::max();
        std::size_t first_joint_kinematic_slot=std::numeric_limits<std::size_t>::max();
        std::size_t joint_kinematic_slot_end=0u;
        std::size_t active_prefix_end=0u,active_prefix_count=0u;
        bool exclusively_responding_rows=true;
        constexpr auto invalid=std::numeric_limits<std::uint32_t>::max();
        std::size_t integration_admission_visits=0u;
        std::size_t actor_numerical_reuses=0u,actor_numerical_property_reads=0u;
        const bool mutation_owned_numerical=device_world_motion && integration.mutation_owned();
        actor_numerical_dirty_.clear();
        actor_numerical_uploads_.clear();
        constexpr auto integration_stride=sizeof(SourceDyPackedIntegrationNative);
        const auto integration_storage_count=integration_graph_capacity_ && free_bodies
            ?integration_graph_capacity_+free_bodies:integration.size();
        if(integration_storage_count>(std::numeric_limits<std::uint32_t>::max()-127u)/
                                         integration_stride ||
           integration_storage_count>max_view_/integration_stride)
            throw std::overflow_error("Source Dy packed body inputs exceed address space");
        const auto integration_record_bytes=integration_storage_count*integration_stride;
        const auto host_retained_integration_count=same_integration_layout && prior_integration_count
            ?std::min(packed_integration_.size(),integration_storage_count):0u;
        constexpr auto conditional_flags=source_dy_conditional_integration_flag|
            source_dy_wake_integration_flag;
        if(retain_integration_prefix) {
            const auto remove_record=[&](std::size_t slot) {
                const auto flags=packed_integration_[slot].active&conditional_flags;
                conditional_motion_count_-=flags!=0u;
                awake_sleep_candidate_count_-=flags==source_dy_conditional_integration_flag;
            };
            for(std::size_t i=bodies.size();i<prior_graph_count;++i)
                remove_record(i);
            for(std::size_t i=free_bodies;i<prior_free_count;++i)
                remove_record(prior_graph_capacity+i);
        }
        const auto relocated_free_count=same_integration_layout &&
            integration_graph_capacity_!=prior_graph_capacity
            ?std::min(prior_free_count,free_bodies):0u;
        packed_integration_.resize(integration_storage_count);
        if(relocated_free_count)
            std::move_backward(packed_integration_.begin()+prior_graph_capacity,
                packed_integration_.begin()+prior_graph_capacity+relocated_free_count,
                packed_integration_.begin()+integration_graph_capacity_+relocated_free_count);
        integration_record_uploads_.clear();
        last_schedule_.integration_record_upload_bytes=0u;
        if(relocated_free_count) {
            const auto bytes=relocated_free_count*integration_stride;
            integration_record_uploads_.push_back({integration_graph_capacity_*integration_stride,
                packed_integration_.data()+integration_graph_capacity_,bytes});
            last_schedule_.integration_record_upload_bytes=bytes;
        }
        last_schedule_.integration_record_upload_spans=0u;
        last_schedule_.integration_payload_reads=0u;
        last_schedule_.resident_integration_records=0u;
        last_schedule_.unchanged_integration_records=0u;
        // Coalesce changed records and short gaps in the resident source stream.
        const auto queue_integration_record=[&](std::size_t ordinal) {
            const auto slot=integration_record_slot(ordinal);
            if(ordinal>=bodies.size() && ordinal-bodies.size()<relocated_free_count)return;
            const auto& prior=packed_integration_[slot];
            const auto address=slot*integration_stride;
            if(!integration_record_uploads_.empty()) {
                auto& span=integration_record_uploads_.back();
                const auto end=span.destination+span.bytes;
                const bool same_range=!integration_graph_capacity_ ||
                    (slot<integration_graph_capacity_)==
                    (span.destination<integration_graph_capacity_*integration_stride);
                if(same_range && address>=end && address-end<=2u*integration_stride) {
                    const auto extension=std::size_t(address-end)+integration_stride;
                    span.bytes+=extension;
                    last_schedule_.integration_record_upload_bytes+=extension;
                    return;
                }
            }
            integration_record_uploads_.push_back({address,&prior,integration_stride});
            last_schedule_.integration_record_upload_bytes+=integration_stride;
        };
        const auto publish_integration_record=[&](std::size_t ordinal,
                                            const SourceDyPackedIntegrationNative& record) {
            auto& prior=integration_record(ordinal);
            if(prior_record_exists(ordinal) &&
               std::memcmp(&prior,&record,integration_stride)==0)return;
            prior=record;
            queue_integration_record(ordinal);
        };
        host_poses_.clear();
        last_resident_pose_count_=0u;
        last_schedule_.device_world_inertia_bodies=0u;
        last_schedule_.actor_local_upload_bytes=0u;
        last_schedule_.actor_local_upload_spans=0u;
        last_schedule_.reused_actor_local_poses=0u;
        last_schedule_.resident_velocity_reuses=0u;
        last_schedule_.prepared_velocity_updated_bodies=0u;
        last_schedule_.prepared_velocity_upload_bytes=0u;
        last_schedule_.force_mod_upload_bytes=0u;
        last_schedule_.free_velocity_readback_bytes=0u;
        pending_actor_locals_.clear();
        prepared_velocity_components_.clear();
        force_mod_components_.clear();
        if(!retain_integration_prefix) {
            conditional_motion_count_=0u;
            awake_sleep_candidate_count_=0u;
        }
        deactivated_motion_sources_.clear();
        std::size_t compact_result_rows=0u;
        native::GpuDyBodyIntegrationInput authored{};
        last_schedule_.integration_packing_visits=0u;
        const auto inactive_flags=8u|(source_indexed_integration
            ?source_dy_compact_result_flag:0u);
        const auto admit_source=[&](std::size_t ordinal) {
            ++integration_admission_visits;
            auto input=integration.admission_source(ordinal,actor_metadata());
            const bool resolve_shape=shape_admission.resolve && !(input.active&16u);
            if(resolve_shape) {
                const auto flags=input.active&
                    (32u|native::gpu_dy_source_indexed_integration|
                     native::gpu_dy_conditional_integration|
                     native::gpu_dy_wake_integration|
                     native::gpu_dy_staged_actor_local|
                     native::gpu_dy_resident_actor_metadata|
                    native::gpu_dy_actor_motion_mask|native::gpu_dy_force_source_mask);
                if(!input.active || input.source_element==invalid)
                    input.active=(input.active&1u)|flags;
                else {
                    bool resident=(input.active&4u)!=0u;
                    input.source_element=shape_admission.resolve(
                        shape_admission.owner,input.source_element,resident);
                    input.active=1u|flags;
                    if(input.source_element==invalid)
                        input.source_shape_count=0u;
                    else if(resident)input.active|=2u;
                }
            }
            integration.publish_admission(ordinal,input,resolve_shape);
            const bool active=(input.active&1u)!=0u;
            const auto id=active
                ?(device_world_motion?input.source_actor:narrow(ordinal)):invalid;
            const bool resident_metadata=active &&
                (input.active&native::gpu_dy_resident_actor_metadata);
            const bool staged_metadata=active &&
                (input.active&native::gpu_dy_staged_actor_local);
            const bool reuse_metadata=resident_metadata || staged_metadata;
            if(reuse_metadata) {
                const auto required=actor_metadata_valid|
                    (staged_metadata?actor_prewitness_staged|actor_pose_valid:0u);
                if(!device_world_motion || id>=actor_state_.size() ||
                   (actor_state_[id]&required)!=required)
                    throw std::logic_error("Dy integration metadata is not resident");
            }
            const auto inverse_mass=mutation_owned_numerical && reuse_metadata
                ?actor_local_host_[id].inverse_mass
                :integration.inverse_mass(ordinal,input);
            if(reuse_metadata && !mutation_owned_numerical &&
               actor_local_host_[id].inverse_mass!=inverse_mass)
                throw std::logic_error("Dy integration metadata disagrees with its source");
            if(ordinal<bodies.size()) {
                if(active) {
                    active_prefix_end=std::max(active_prefix_end,ordinal+1u);
                    ++active_prefix_count;
                }
                exclusively_responding_rows&=active && inverse_mass>0.0f;
                if((input.active&native::gpu_dy_source_indexed_integration) &&
                   !source_indexed_integration)
                    throw std::logic_error("Dy source disagrees with numerical addressing mode");
                if(device_initial_bodies && device_world_motion &&
                   !active && inverse_mass!=0.0f)
                    throw std::logic_error(
                        "Native Dy inactive solver row has nonzero inverse mass");
                if(active && (input.active&32u)==0u)
                    device_generated_inertia=false;
            }
            if(input.active && input.source_shape_count) {
                if(input.source_element==invalid ||
                   input.source_element>=shape_capacity ||
                   input.source_shape_count>shape_capacity ||
                   input.source_shape_count>(std::numeric_limits<std::uint32_t>::max()>>6u))
                    throw std::out_of_range(
                        "Source Dy attached shape span exceeds AABB capacity");
                has_shape_targets=true;
            }
            if(!active)return input;
            ++active_bodies;
            if(id==invalid ||
               id>(invalid-128u)/sizeof(SourceDyActorLocalNative))
                throw std::overflow_error(
                    "Source Dy rigid actor local-pose index exceeds GPU address space");
            const auto reuse=input.active&native::gpu_dy_actor_motion_mask;
            if(reuse) {
                const auto required=
                    ((reuse&native::gpu_dy_reuse_actor_pose)?actor_pose_valid:0u)|
                    ((reuse&native::gpu_dy_reuse_actor_velocity)?actor_velocity_valid:0u)|
                    ((reuse&native::gpu_dy_reuse_actor_sleep)
                        ?actor_metadata_valid|actor_velocity_valid:0u);
                if(!device_world_motion || id>=actor_state_.size() ||
                   (actor_state_[id]&required)!=required)
                    throw std::logic_error("Dy motion reuse lacks resident state");
            }
            needed_actor_slots=std::max(needed_actor_slots,std::size_t(id)+1u);
            reserve_actor_local_host_slots(needed_actor_slots);
            first_actor_slot=std::min(first_actor_slot,std::size_t(id));
            if(needed_actor_slots>actor_numerical_.size()) {
                actor_numerical_.resize(needed_actor_slots);
                actor_numerical_valid_.resize(needed_actor_slots,0u);
            }
            auto& prior=actor_numerical_[id];
            if(actor_numerical_valid_[id] && mutation_owned_numerical &&
               prior.source_element==input.source_element &&
               (prior.shape_count_and_locks>>6u)==input.source_shape_count) {
                ++actor_numerical_reuses;
            }else {
                const auto properties=integration.numerical_properties(ordinal,input);
                ++actor_numerical_property_reads;
                const SourceDyActorNumericalNative numerical{
                    (properties.lock_flags&63u)|(input.source_shape_count<<6u),
                    input.source_element,properties.counted_interactions};
                if(!actor_numerical_valid_[id] || prior!=numerical) {
                    prior=numerical;
                    actor_numerical_valid_[id]=1u;
                    actor_numerical_dirty_.push_back(id);
                }else ++actor_numerical_reuses;
            }
            return input;
        };
        const auto pack_source=[&](std::size_t ordinal,
                                   const native::GpuDyIntegrationSource& source) {
            ++last_schedule_.integration_packing_visits;
            if(device_world_motion && !source.active) {
                SourceDyPackedIntegrationNative record{};
                if(source_indexed_integration && ordinal>=bodies.size())
                    throw std::logic_error("Free Dy source is not active");
                // World-motion holes own neither a standalone delta nor an actor.
                record.active=inactive_flags;
                if(!prior_record_exists(ordinal) ||
                   integration_record(ordinal).active!=record.active)
                    publish_integration_record(ordinal,record);
                return;
            }
            const auto record_seconds=integration.record_seconds(ordinal);
            const bool dormant=(source.active&native::gpu_dy_wake_integration)!=0u;
            auto active=(source.active&1u)|
                (device_world_motion && (source.active&1u) ?(8u|128u):0u)|
                (device_world_motion && (source.active&32u) ?source_dy_device_inertia_flag:0u)|
                ((source.active&native::gpu_dy_conditional_integration)
                    ?source_dy_conditional_integration_flag:0u)|
                ((source.active&native::gpu_dy_wake_integration)
                    ?source_dy_wake_integration_flag:0u);
            if((active&source_dy_wake_integration_flag) &&
               !(active&source_dy_conditional_integration_flag))
                throw std::logic_error("Dormant Dy source lacks conditional integration");
            if((active&source_dy_conditional_integration_flag) &&
               (!source_indexed_integration || !(source.active&1u) ||
                (ordinal>=bodies.size() && (!mapped_motion || dormant))))
                throw std::logic_error("Conditional Dy integration lacks a Sc source");
            // Bits [8:13] are exact authored velocity-change components;
            // Bits 14 and 15 select device inertia and conditional integration.
            if((active&source_dy_device_inertia_flag)!=0u)
                ++last_schedule_.device_world_inertia_bodies;
            if(device_unconstrained_preparation && (source.active&1u))
                active|=64u;
            const auto id=device_world_motion?source.source_actor:narrow(ordinal);
            const auto actor_slot=(source.active&1u)?id:invalid;
            std::uint32_t result_pose=invalid;
            if(source_indexed_integration && (source.active&1u)) {
                result_pose=integration_graph_capacity_?0u:narrow(compact_result_rows);
                ++compact_result_rows;
            }

            // Dormant motion is initialized on device admission. Other
            // resident sources retain their complete numerical state.
            const auto resident_source=native::gpu_dy_resident_actor_metadata|
                (dormant?native::gpu_dy_reuse_actor_pose:native::gpu_dy_actor_motion_mask)|
                native::gpu_dy_force_mask_present|1u;
            if(device_world_motion && device_unconstrained_preparation &&
               (source.active&resident_source)==resident_source &&
               !(source.active&native::gpu_dy_staged_actor_local) &&
               (source.active&(native::gpu_dy_force_component_mask<<
                               native::gpu_dy_force_mask_shift))==0u) {
                auto& state=actor_state_[id];
                if(!(state&actor_prewitness_metadata))
                    ++last_schedule_.reused_actor_local_poses;
                if(!(state&actor_prewitness_pose))++last_resident_pose_count_;
                ++last_schedule_.resident_velocity_reuses;
                ++last_schedule_.resident_integration_records;
                state&=~actor_velocity_valid;
                active|=32u|(source_indexed_integration
                    ?source_dy_compact_result_flag:0u);
                auto& prior=integration_record(ordinal);
                if(prior_record_exists(ordinal) &&
                   prior.active==active && prior.actor_slot==actor_slot &&
                   prior.pose_index==result_pose &&
                   std::bit_cast<std::uint32_t>(prior.seconds)==
                       std::bit_cast<std::uint32_t>(record_seconds)) {
                    ++last_schedule_.unchanged_integration_records;
                }else {
                    prior={record_seconds,active,result_pose,actor_slot,invalid,invalid};
                    queue_integration_record(ordinal);
                }
                return;
            }
            SourceDyPackedIntegrationNative record{};
            record.seconds=record_seconds;
            record.active=active;
            record.actor_slot=actor_slot;
            const native::GpuDyBodyIntegrationInput* payload=nullptr;
            const auto load_input=[&]() -> const native::GpuDyBodyIntegrationInput& {
                if(!payload) {
                    payload=&integration.authored(ordinal,source,authored);
                    ++last_schedule_.integration_payload_reads;
                }
                return *payload;
            };
            if(source.active&1u) {
                auto& state=actor_state_[id];
                const bool resident_valid=(state&actor_metadata_valid)!=0u;
                const bool resident_velocity_valid=(state&actor_velocity_valid)!=0u;
                const bool resident_velocity_mirror_valid=(state&actor_pose_mirror_valid)!=0u;
                std::uint8_t dirty=0u;
                if(source.active&native::gpu_dy_staged_actor_local) {
                    if((state&actor_prewitness_metadata)==0u)
                        ++last_schedule_.reused_actor_local_poses;
                    if((state&actor_prewitness_pose)==0u)
                        ++last_resident_pose_count_;
                }else {
                    if(!(source.active&native::gpu_dy_resident_actor_metadata) &&
                       refresh_actor_metadata(actor_local_host_[id],
                                              load_input(),resident_valid)) {
                        state&=~actor_metadata_valid;
                        dirty|=1u;
                    }else if((state&actor_prewitness_metadata)==0u)
                        ++last_schedule_.reused_actor_local_poses;
                    // Authored and restored poses re-seed only their actor slot.
                    // Unchanged integrated poses remain the next device input.
                    if(device_world_motion) {
                        bool pose_changed=false;
                        if(!(source.active&native::gpu_dy_reuse_actor_pose)) {
                            pose_changed=refresh_actor_pose(actor_local_host_[id],load_input(),
                                (state&actor_pose_mirror_valid)!=0u);
                            state|=actor_pose_mirror_valid;
                        }
                        if(pose_changed) {
                            state&=~actor_metadata_valid;
                            dirty|=8u;
                        }else if((state&actor_prewitness_pose)==0u)
                            ++last_resident_pose_count_;
                    }
                }
                std::uint32_t changed=0u;
                const bool prior=device_world_motion &&
                    (state&actor_velocity_valid);
                const auto velocity_begin=prepared_velocity_components_.size();
                if(!dormant && !(source.active&native::gpu_dy_reuse_actor_velocity)) {
                    const auto& input=load_input();
                    const float* prepared[2]{input.linear_velocity,input.angular_velocity};
                    if(mutation_owned_numerical) {
                        changed=prior
                            ?integration.authored_velocity_components(id)
                            :native::gpu_dy_velocity_components;
                        for(auto bits=changed;bits;bits&=bits-1u) {
                            const auto component=std::countr_zero(bits);
                            prepared_velocity_components_.push_back(
                                prepared[component/3u][component%3u]);
                        }
                    }else {
                        const auto& resident=actor_local_host_[id];
                        const float* previous[2]{resident.linear_velocity,resident.angular_velocity};
                        const bool mirror_valid=prior && resident_velocity_mirror_valid;
                        for(unsigned stream=0u;stream<2u;++stream)
                            for(unsigned axis=0u;axis<3u;++axis)
                                if(!mirror_valid ||
                                   std::bit_cast<std::uint32_t>(prepared[stream][axis])!=
                                   std::bit_cast<std::uint32_t>(previous[stream][axis])) {
                                    changed|=1u<<(stream*3u+axis);
                                    prepared_velocity_components_.push_back(prepared[stream][axis]);
                                }
                    }
                }
                if(changed==0u) {
                    ++last_schedule_.resident_velocity_reuses;
                }else {
                    record.active|=changed<<8u;
                    record.velocity_offset=narrow(velocity_begin*sizeof(float));
                    ++last_schedule_.prepared_velocity_updated_bodies;
                }
                // Dy retains sleep accumulators; Sc may also edit wake
                // state between device frames and must re-authorize it.
                auto& cached=actor_local_host_[id];
                constexpr auto sleep_bytes=28u;
                if(!dormant && !(source.active&native::gpu_dy_reuse_actor_sleep)) {
                    const auto& input=load_input();
                    if(!resident_valid || !(state&actor_sleep_mirror_valid) ||
                       std::memcmp(&cached.wake_counter,
                                   &input.wake_counter,sleep_bytes)!=0) {
                        std::memcpy(&cached.wake_counter,
                                    &input.wake_counter,sleep_bytes);
                        state&=~actor_metadata_valid;
                        dirty|=4u;
                    }
                    state|=actor_sleep_mirror_valid;
                }
                // Every published body must explicitly reestablish its
                // committed velocity after a successful device solve.
                state&=~actor_velocity_valid;
                if(!resident_valid && !resident_velocity_valid &&
                   !(state&actor_pose_valid))dirty=15u;
                if(dirty)pending_actor_locals_.push_back({id,dirty});
                if(device_unconstrained_preparation) {
                    record.active|=32u;
                    const bool exact_mask=(source.active&native::gpu_dy_force_mask_present)!=0u;
                    std::uint32_t mask=exact_mask
                        ?(source.active>>native::gpu_dy_force_mask_shift)&
                            native::gpu_dy_force_component_mask:0u;
                    const auto force_begin=force_mod_components_.size();
                    if(mask || !exact_mask) {
                        const auto& input=load_input();
                        const float* streams[4]{
                            input.pending_linear_velocity_delta,
                            input.pending_linear_acceleration,
                            input.pending_angular_velocity_delta,
                            input.pending_angular_acceleration};
                        if(exact_mask) {
                            for(auto bits=mask;bits;bits&=bits-1u) {
                                const auto component=std::countr_zero(bits);
                                force_mod_components_.push_back(
                                    streams[component/3u][component%3u]);
                            }
                        }else {
                            constexpr std::array<float,3> zero{};
                            for(unsigned stream=0u;stream<4u;++stream) {
                                if(std::memcmp(streams[stream],zero.data(),sizeof(zero))==0)
                                    continue;
                                for(unsigned axis=0u;axis<3u;++axis) {
                                    const auto value=streams[stream][axis];
                                    if(std::bit_cast<std::uint32_t>(value)!=0u) {
                                        mask|=1u<<(stream*3u+axis);
                                        force_mod_components_.push_back(value);
                                    }
                                }
                            }
                        }
                    }
                    record.active|=mask<<16u;
                    if(mask)record.force_offset=narrow(force_begin*sizeof(float));
                }
            }else if(source.active&16u) {
                // Infinite-mass kinematic joints contribute current
                // velocity without creating a GPU-integrated actor.
                if(source.active&native::gpu_dy_staged_actor_local) {
                    constexpr auto required=actor_prewitness_staged|
                        actor_metadata_valid|actor_pose_valid;
                    if(!device_world_motion || id>=actor_state_.size() ||
                       (actor_state_[id]&required)!=required ||
                       actor_local_host_[id].inverse_mass!=0.0f)
                        throw std::logic_error("Dy kinematic joint lacks staged actor state");
                    record.active=16u|8u|128u;
                    record.actor_slot=id;
                    first_joint_kinematic_slot=std::min(first_joint_kinematic_slot,std::size_t(id));
                    joint_kinematic_slot_end=std::max(joint_kinematic_slot_end,std::size_t(id)+1u);
                }else {
                    const auto& input=load_input();
                    record.active=16u|(63u<<8u)|(device_world_motion?8u:0u);
                    record.velocity_offset=narrow(
                        prepared_velocity_components_.size()*sizeof(float));
                    prepared_velocity_components_.insert(
                        prepared_velocity_components_.end(),
                        input.linear_velocity,input.linear_velocity+3u);
                    prepared_velocity_components_.insert(
                        prepared_velocity_components_.end(),
                        input.angular_velocity,input.angular_velocity+3u);
                    ++last_schedule_.prepared_velocity_updated_bodies;
                }
            }
            if(source_indexed_integration) {
                record.active|=source_dy_compact_result_flag;
                if(source.active&1u)record.pose_index=result_pose;
                else if(ordinal>=bodies.size())
                    throw std::logic_error("Free Dy source is not active");
            }else if((source.active&1u) && device_world_motion) {
                record.pose_index=invalid;
            }else if((source.active&1u) && (source.active&2u)) {
                if(!(actor_numerical_[id].shape_count_and_locks>>6u) ||
                   actor_numerical_[id].source_element==invalid)
                    throw std::logic_error("Source Dy resident pose lacks Sc ElementSim");
                record.pose_index=invalid;
                ++last_resident_pose_count_;
            } else if(source.active&1u) {
                record.pose_index=narrow(host_poses_.size()*sizeof(SourceDyHostPoseNative));
                const auto& input=load_input();
                SourceDyHostPoseNative pose{};
                std::memcpy(pose.position,input.position,sizeof(pose.position));
                std::memcpy(pose.orientation,input.orientation,sizeof(pose.orientation));
                host_poses_.push_back(pose);
            }
            publish_integration_record(ordinal,record);
        };
        const auto ownership=integration.ownership();
        constexpr auto reusable_source=native::gpu_dy_resident_actor_metadata|
            native::gpu_dy_actor_motion_mask|native::gpu_dy_force_mask_present|1u;
        integration_recheck_.clear();
        if(retain_integration_prefix) {
            for(const auto prior:integration_transient_ordinals_) {
                const auto ordinal=prior<prior_graph_count?std::size_t(prior):
                    bodies.size()+(prior-prior_graph_count);
                if((prior<prior_graph_count)==(ordinal<bodies.size()) &&
                   retained_source(ordinal))
                    integration_recheck_.push_back(narrow(ordinal));
            }
            for(const auto ordinal:scheduled_prefix.dirty_ordinals) {
                if(ordinal>=scheduled_prefix.count)
                    throw std::logic_error("Retained Dy integration edit exceeds source extent");
                if(retained_source(ordinal))integration_recheck_.push_back(ordinal);
            }
            std::sort(integration_recheck_.begin(),integration_recheck_.end());
            integration_recheck_.erase(std::unique(integration_recheck_.begin(),integration_recheck_.end()),
                integration_recheck_.end());
        }
        integration_transient_ordinals_.clear();
        const auto visit_source=[&](std::size_t ordinal) {
            const auto prior=retain_integration_prefix && prior_record_exists(ordinal)
                ?integration_record(ordinal).active&conditional_flags:0u;
            if(native::gpu_dy_source_owned(ownership,ordinal)) {
                const auto source=admit_source(ordinal);
                pack_source(ordinal,source);
                if(ordinal<scheduled_prefix.count &&
                   (!(source.active&native::gpu_dy_wake_integration) ||
                    integration_record(ordinal).force_offset!=invalid) &&
                   ((source.active&reusable_source)!=reusable_source ||
                    (source.active&native::gpu_dy_staged_actor_local)!=0u ||
                    (source.active&(native::gpu_dy_force_component_mask<<native::gpu_dy_force_mask_shift))!=0u))
                    integration_transient_ordinals_.push_back(narrow(ordinal));
            }else pack_source(ordinal,{});
            if(mapped_motion) {
                const auto current=integration_record(ordinal).active&conditional_flags;
                if(prior!=current) {
                    if(prior==source_dy_conditional_integration_flag)
                        --awake_sleep_candidate_count_;
                    if(current==source_dy_conditional_integration_flag)
                        ++awake_sleep_candidate_count_;
                    conditional_motion_count_-=prior!=0u;
                    conditional_motion_count_+=current!=0u;
                }
            }
        };
        if(device_world_motion && !ownership.empty()) {
            // A retained hole has no numerical source. Visit owned rows,
            // released rows, and rows without a committed record.
            constexpr auto all=std::numeric_limits<std::uint64_t>::max();
            const auto low_bits=[](std::size_t count) {
                return count>=64u?std::numeric_limits<std::uint64_t>::max():
                    (std::uint64_t{1}<<count)-1u;
            };
            const bool same_holes=integration_inactive_flags_==inactive_flags;
            for(std::size_t word=0u;word<ownership.size();++word) {
                const auto first=word*64u;
                const auto extent=low_bits(integration.size()-first);
                const auto retained=first<host_retained_integration_count
                    ?low_bits(host_retained_integration_count-first):0u;
                const auto prior=same_holes && word<integration_ownership_.size()
                    ?integration_ownership_[word]:all;
                const auto visits=(ownership[word]|prior|~retained)&extent;
                for(auto bits=visits;bits;bits&=bits-1u)
                    visit_source(first+std::countr_zero(bits));
            }
            integration_ownership_.assign(ownership.begin(),ownership.end());
        }else {
            std::size_t first=0u;
            if(retain_integration_prefix) {
                if(scheduled_prefix.first_actor>=scheduled_prefix.actor_end)
                    throw std::logic_error("Retained Dy integration prefix has invalid extent");
                const auto retained=retained_graph_count+retained_free_count-integration_recheck_.size();
                active_bodies=compact_result_rows=retained;
                active_prefix_end=retained_graph_count;
                const auto rechecked_bodies=std::lower_bound(integration_recheck_.begin(),
                    integration_recheck_.end(),active_prefix_end)-integration_recheck_.begin();
                active_prefix_count=active_prefix_end-static_cast<std::size_t>(rechecked_bodies);
                first_actor_slot=scheduled_prefix.first_actor;
                needed_actor_slots=scheduled_prefix.actor_end;
                has_shape_targets=scheduled_prefix.shape_targets;
                exclusively_responding_rows=scheduled_prefix.positive_mass;
                actor_numerical_reuses=retained;
                last_resident_pose_count_=retained;
                last_schedule_.retained_integration_prefix_records=retained;
                last_schedule_.resident_integration_records=retained;
                last_schedule_.unchanged_integration_records=retained;
                last_schedule_.reused_actor_local_poses=retained;
                last_schedule_.resident_velocity_reuses=retained;
                last_schedule_.device_world_inertia_bodies=active_prefix_count;
                for(const auto ordinal:integration_recheck_)visit_source(ordinal);
                first=retained_graph_count;
            }
            for(std::size_t ordinal=first;ordinal<bodies.size();++ordinal)
                visit_source(ordinal);
            for(std::size_t ordinal=bodies.size()+retained_free_count;
                ordinal<integration.size();++ordinal)
                visit_source(ordinal);
            integration_ownership_.clear();
        }
        if(mapped_motion && scheduled_prefix.count)
            resident_integration_prefix_=integration_prefix_identity;
        integration_inactive_flags_=device_world_motion?inactive_flags:0u;
        exclusively_responding_rows&=active_prefix_count==bodies.size();
        if(source_indexed_integration && active_bodies-active_prefix_count!=free_bodies)
            throw std::logic_error("Free Dy source is not active");
        if(has_shape_targets && (!shape_cache || !shape_bounds || !shape_geometry))
            throw std::logic_error("Source Sc GPU integration shape buffers are missing");
        if(source_indexed_integration &&
           (!device_admission || device_admission->deferred_body_remap ||
            !compact_contact_admission || !device_unconstrained_preparation ||
            !device_world_motion))
            throw std::logic_error("Source-indexed integration requires resident Sc admission");
        // A sparse list earns its transfer only when it removes whole groups.
        const bool sparse_candidates=source_indexed_integration &&
            active_prefix_count<=active_prefix_end/2u &&
            (active_prefix_count+free_bodies+127u)/128u<
                (active_prefix_end+free_bodies+127u)/128u;
        sparse_candidate_ordinals_.clear();
        if(sparse_candidates) {
            sparse_candidate_ordinals_.reserve(active_prefix_count);
            visit_active_integration_prefix(ownership,active_prefix_end,active_prefix_count,
                [&](std::size_t ordinal) {
                    sparse_candidate_ordinals_.push_back(narrow(ordinal));
                });
        }
        const auto free_prefix=source_indexed_integration
            ?(sparse_candidates?active_prefix_count:active_prefix_end):0u;
        std::size_t first_immovable_slot=std::numeric_limits<std::size_t>::max();
        std::size_t immovable_slot_end=0u;
        const auto active_integration_count=source_indexed_integration
            ?active_bodies:ordinal_capacity+free_bodies;
        const auto descriptor_capacity=device_admission
            ?std::size_t(device_admission->response_capacity)
            :descriptors.size();
        const bool edge_contact_tokens=device_admission &&
            !device_admission->exclusive_contacts.order.empty();
        if(edge_contact_tokens && !compact_contact_admission)
            throw std::invalid_argument("Complete Sc graphs require compact contact publication");
        if(compact_contact_admission &&
           (!device_admission ||
            device_admission->contact_manager_capacity!=manifolds.size()))
            throw std::invalid_argument(
                "Source Dy compact admission requires the complete Sc candidate table");
        if(device_unconstrained_preparation &&
           (mapped_motion?!sleep_states.empty():sleep_states.size()!=integration.size()))
            throw std::invalid_argument(
                "Source GPU Dy sleep-state outputs do not match body ordinals");
        const auto partition_count=device_admission
            ? descriptor_capacity
            : device_partitions
                ? (task_capacity==0u?0u:tasks.back().partition_end)
                : partition_ends.size();
        if(partition_count>std::numeric_limits<std::uint32_t>::max()/4u)
            throw std::overflow_error("Source Dy partition arena exceeds 32-bit offsets");
        if(device_partitions) {
            build_device_launch_plan(tasks,descriptors,narrow(partition_count),
                                     narrow(descriptor_capacity),
                                     narrow(ordinal_capacity),
                                     narrow(bodies.size()),
                                     device_admission.has_value(),task_capacity);
        } else {
            build_launch_plan(tasks,partition_ends,narrow(descriptors.size()),
                              narrow(ordinal_capacity));
        }
        const bool resident_wide=wide_bounds.stages!=0u;
        if(resident_wide) {
            if(!source_indexed_integration || !device_admission ||
               !device_partitions || !device_initial_bodies || !descriptors.empty())
                throw std::logic_error("Resident wide Dy requires source-indexed admission");
            build_resident_launch_plan(wide_bounds,bodies.size(),
                                       descriptor_capacity,task_capacity);
        }
        last_schedule_.integration_admission_visits=integration_admission_visits;
        last_schedule_.integration_admission_materializations=
            integration.materializes_admission()?integration_admission_visits:0u;
        last_schedule_.integration_source_bytes=integration.materializes_admission()
            ?integration.size()*sizeof(native::GpuDySourceIdentity):0u;
        last_schedule_.integration_record_bytes=integration.size()*sizeof(SourceDyPackedIntegrationNative);
        last_schedule_.free_candidate_scan_rows=free_prefix;
        last_schedule_.free_candidate_ordinal_bytes=sparse_candidates
            ?active_prefix_count*sizeof(std::uint32_t):0u;
        last_schedule_.host_descriptor_inputs=descriptors.size();
        last_schedule_.host_contact_source_bytes=
            contact_prep.size_bytes()+compact_contact_prep.size_bytes();
        last_schedule_.retained_friction_source_bytes=
            retained_candidates.size_bytes();
        last_schedule_.device_initialized_bodies=device_initial_bodies?bodies.size():0u;
        last_schedule_.device_body_upload_bytes=device_initial_bodies
            ? (device_world_motion?0u:bodies.size()*sizeof(float))
            : bodies.size_bytes();
        last_schedule_.device_world_motion_bodies=
            device_world_motion?ordinal_capacity:0u;
        if(device_unconstrained_preparation &&
           (!device_world_motion || !device_initial_bodies))
            throw std::invalid_argument(
                "GPU preintegration requires native device body ownership");
        last_schedule_.device_preintegrated_bodies=
            device_unconstrained_preparation
                ?active_integration_count:0u;
        last_schedule_.device_sleep_bodies=
            last_schedule_.device_preintegrated_bodies;
        const bool canonical_joints=joint_admission_revision!=0u;
        const auto joint_source_count=canonical_joints && device_admission
            ?std::size_t(device_admission->joint_source_count):joint_records.size();
        const bool compact_joint_rows=joint_source_count!=0u;
        if((!compact_joint_rows && !joint_inputs.empty()) ||
           (compact_joint_rows && (!rows.empty() || !device_world_motion)) ||
           (prewitness_joint_authored_updates_ && !joint_inputs.empty()) ||
           (compact_joint_rows && !prewitness_joint_authored_updates_ &&
            joint_records.size()!=joint_inputs.size()))
            throw std::invalid_argument("Source Dy joint geometry requires compact native sources");
        std::size_t logical_joint_rows=rows.size();
        std::size_t first_joint_slot=std::numeric_limits<std::size_t>::max();
        std::size_t joint_slot_end=0u;
        if(canonical_joints) {
            if(!compact_joint_rows || !joint_records.empty() || !descriptors.empty() ||
               !prewitness_joint_authored_updates_ || !device_admission ||
               device_admission->layout.node_count>bodies.size() ||
               !joint_source_live_slots_ || prewitness_joint_source_slots_.size()>joint_source_count ||
               resident_capacity.joint_rows<joint_source_count ||
               resident_capacity.joint_rows>std::numeric_limits<std::uint32_t>::max())
                throw std::logic_error("Canonical Dy joint admission lacks authored sources");
            first_joint_slot=0u;
            joint_slot_end=joint_source_live_slots_;
            logical_joint_rows=resident_capacity.joint_rows;
            last_schedule_.device_joint_metadata_reuses=
                joint_source_count-prewitness_joint_source_slots_.size();
        }else if(compact_joint_rows) {
            last_schedule_.joint_admission_validation_visits=joint_records.size();
            if(++joint_row_source_epoch_==0u) {
                std::fill(joint_row_source_seen_.begin(),joint_row_source_seen_.end(),0u);
                joint_row_source_epoch_=1u;
            }
            for(std::size_t i=0u;i<joint_records.size();++i) {
                const auto& record=joint_records[i];
                const auto slot=record.source_slot;
                if(slot==0xffffffffu ||
                   std::size_t(slot)+1u>
                       (std::numeric_limits<std::uint32_t>::max()-127u)/sizeof(native::GpuDyJointInput) ||
                   std::size_t(slot)+1u>max_view_/sizeof(native::GpuDyJointInput))
                    throw std::overflow_error("Native Dy joint source exceeds device view");
                const native::GpuDyJointInput* input=nullptr;
                if(prewitness_joint_authored_updates_) {
                    if(slot>=joint_source_capacity_ || slot>=joint_source_valid_.size())
                        throw std::logic_error("Authored joint source was not staged");
                    if(joint_source_valid_[slot])
                        ++last_schedule_.device_joint_metadata_reuses;
                    else if(!std::binary_search(prewitness_joint_source_slots_.begin(),
                                               prewitness_joint_source_slots_.end(),slot))
                        throw std::logic_error("Authored joint source was not staged");
                    input=&joint_source_host_[slot];
                }else input=&joint_inputs[i];
                if(input->source_slot!=slot || input->source_generation!=record.source_generation)
                    throw std::logic_error("Dy joint source identity disagrees with resident geometry");
                if(slot>=joint_row_source_seen_.size())
                    joint_row_source_seen_.resize(std::size_t(slot)+1u,0u);
                if(joint_row_source_seen_[slot]==joint_row_source_epoch_)
                    throw std::logic_error("Source Dy joint input lacks a unique source");
                joint_row_source_seen_[slot]=joint_row_source_epoch_;
                first_joint_slot=std::min(first_joint_slot,std::size_t(slot));
                joint_slot_end=std::max(joint_slot_end,std::size_t(slot)+1u);
                const auto kind=input->kind;
                const auto count=kind==0u?1u:kind==2u?3u:kind==1u?6u:5u;
                if(kind>4u || (record.row_count&255u)!=count ||
                   (record.row_count&~0x3ffu)!=0u ||
                   record.row_offset!=logical_joint_rows ||
                   logical_joint_rows>std::numeric_limits<std::uint32_t>::max()-count)
                    throw std::logic_error("Source Dy joint kind and row extent disagree");
                logical_joint_rows+=count;
            }
        }
        last_schedule_.device_joint_input_rows=compact_joint_rows
            ?logical_joint_rows:std::count_if(rows.begin(),rows.end(),
                [](const auto& row){return row.reserved==1u;});
        last_schedule_.device_joint_geometry_count=joint_source_count;
        last_schedule_.device_joint_metadata_upload_bytes=
            prewitness_joint_source_upload_bytes_;
        last_schedule_.device_joint_metadata_upload_spans=
            prewitness_joint_source_upload_spans_;
        last_schedule_.prewitness_joint_source_upload_bytes=
            prewitness_joint_source_upload_bytes_;
        last_schedule_.prewitness_actor_local_upload_bytes=
            prewitness_actor_local_upload_bytes_;
        last_schedule_.prewitness_actor_local_upload_spans=
            prewitness_actor_local_upload_spans_;
        last_schedule_.prewitness_actor_metadata_reuses=
            prewitness_actor_metadata_reuses_;
        FYZZ_PROFILE_COUNTER("dy.prewitness_actor_metadata_reuses",
                             prewitness_actor_metadata_reuses_);
        const bool source_descriptors=device_partitions &&
            device_initial_bodies && device_world_motion;
        std::size_t source_descriptor_full_count=0u;
        for(const auto& descriptor:descriptors) {
            const auto count=descriptor.row_count&255u;
            if(source_descriptors) {
                if(descriptor.index>=0x40000000u)
                    throw std::overflow_error(
                        "Sc source descriptor index exceeds device token range");
                if(count && !compact_joint_rows) {
                    if(source_descriptor_full_count>=0x40000000u)
                        throw std::overflow_error(
                            "Dy source descriptor table exceeds device token range");
                    ++source_descriptor_full_count;
                }
            }
            if(!count)continue;
            if(compact_joint_rows) {
                if(descriptor.index>=joint_records.size() ||
                   (joint_records[descriptor.index].row_count&255u)!=count)
                    throw std::logic_error("Source Dy descriptor exceeds joint source storage");
                continue;
            }
            if(descriptor.index>=logical_joint_rows ||
               count>logical_joint_rows-descriptor.index)
                throw std::logic_error("Source Dy joint descriptor exceeds row storage");
            if(rows[descriptor.index].reserved==2u)
                throw std::logic_error("Source Dy native joint requires a compact source");
        }
        if(contact_sources.prefix_count &&
           (pcm_patches.seeds.empty() ||
            prep_count<pcm_source_count))
            throw std::invalid_argument("Sparse PCM anchors lack their patch sources");
        if(contact_sources.prefix_count>std::numeric_limits<std::size_t>::max()-anchors.size())
            throw std::overflow_error("Source Dy friction anchor count overflow");
        const auto anchor_count=contact_sources.prefix_count+anchors.size();
        const bool compact_friction=!anchor_impulses.empty();
        constexpr auto anchor_result_stride=sizeof(native::GpuDyFrictionAnchorResult);
        last_schedule_.anchor_position_result_bytes=compact_friction
            ?anchor_impulses.size()*sizeof(Vec3):0u;
        if(compact_friction && !friction.empty())
            throw std::invalid_argument(
                "Source Dy friction cannot return rows and anchors together");
        if(compact_friction && anchor_impulses.size()!=anchor_count)
            throw std::invalid_argument("Source Dy anchor report count mismatch");
        if(anchor_count>std::numeric_limits<std::size_t>::max()/2u)
            throw std::overflow_error("Source Dy friction count overflow");
        const auto friction_count=compact_friction
            ? anchor_impulses.size()*2u:friction.size();
        if(friction_count>std::numeric_limits<std::size_t>::max()/
                             sizeof(native::GpuDyFrictionRow) ||
           friction_count%2u || anchor_count!=friction_count/2u)
            throw std::logic_error("Source friction rows lack paired anchors");

        last_schedule_.omitted_pcm_anchor_reservation_bytes=
            contact_sources.prefix_count*sizeof(native::GpuDyFrictionAnchorInput);
        last_friction_writeback_bytes_=compact_friction
            ? anchor_impulses.size()*anchor_result_stride
            : friction.size()*sizeof(native::GpuDyFrictionWriteback);
        std::size_t reused_pcm_rows=0u;
        std::size_t pcm_numerical_bound=0u;
        std::size_t cpu_gu_rows=0u;
        const auto next_joint_capacity=std::max(joint_source_capacity_,joint_slot_end);
        if(next_joint_capacity>
               (std::numeric_limits<std::uint32_t>::max()-127u)/
                   sizeof(native::GpuDyJointInput) ||
           next_joint_capacity>max_view_/sizeof(native::GpuDyJointInput))
            throw std::overflow_error("Native Dy resident joints exceed device view");
        last_schedule_.resident_joint_source_bytes=
            next_joint_capacity*sizeof(native::GpuDyJointInput);
        joint_source_dirty_.clear();
        joint_source_late_upload_slots_.clear();
        if(!prewitness_joint_authored_updates_) {
            joint_source_host_.resize(next_joint_capacity);
            joint_source_valid_.resize(next_joint_capacity,0u);
            for(const auto& joint:joint_inputs) {
                const auto slot=joint.source_slot;
                const bool valid=joint_source_valid_[slot]!=0u;
                const bool staged=!valid &&
                    std::binary_search(prewitness_joint_source_slots_.begin(),
                                       prewitness_joint_source_slots_.end(),slot);
                const bool unchanged=(valid || staged) &&
                    std::memcmp(&joint_source_host_[slot],&joint,sizeof(joint))==0;
                if(valid && unchanged) {
                    ++last_schedule_.device_joint_metadata_reuses;
                    continue;
                }
                // A rejected frame never commits source-slot residency.
                joint_source_valid_[slot]=0u;
                joint_source_dirty_.push_back(slot);
                if(!unchanged) {
                    joint_source_host_[slot]=joint;
                    joint_source_late_upload_slots_.push_back(slot);
                }
            }
            std::sort(joint_source_dirty_.begin(),joint_source_dirty_.end());
            std::sort(joint_source_late_upload_slots_.begin(),
                      joint_source_late_upload_slots_.end());
            if(std::adjacent_find(joint_source_dirty_.begin(),
                                  joint_source_dirty_.end())!=joint_source_dirty_.end())
                throw std::logic_error("Native Dy joint slot admitted more than once");
        }
        std::span<const SourceDyContactMaterialNative> frame_materials;
        std::size_t material_bytes=0u,prep_bytes=0u,static_begin=0u;
        const auto finish_materials=[&]() {
            if(authored_pcm)frame_materials=pcm_stream.materials;
            else {
                if(reuse_material_table)contact_materials_.resize(live_materials);
                frame_materials=contact_materials_;
            }
            material_bytes=frame_materials.size_bytes();
            prep_bytes=prep_count?source_dy_contact_frame_bytes:0u;
            last_schedule_.contact_material_bytes=material_bytes;
            last_schedule_.contact_material_table_reused=reuse_material_table;
            if(cpu_gu.size_bytes()>std::numeric_limits<std::uint32_t>::max()-prep_bytes)
                throw std::overflow_error(
                    "Source Gu contact-prep arena exceeds address space");
            static_begin=prep_bytes+cpu_gu.size_bytes();
        };
        if(!resident_pcm_sources && !authored_pcm)finish_materials();
        inline_bodies_.clear();
        if(++inline_body_epoch_==0u) {
            std::fill(inline_body_slots_.begin(),inline_body_slots_.end(),
                      InlineBodySlot{});
            inline_body_epoch_=1u;
        }
        bool pending_device_contact_references=false;
        std::size_t dynamic_contact_refs=0u;
        const bool deferred_contact_endpoints=device_admission &&
            device_world_motion && !device_admission->deferred_body_remap &&
            source_descriptors;
        const auto ref_body=[&](float inverse_mass,std::uint32_t source_ordinal,
                                std::uint32_t ordinal,BodyId actor,
                                const native::GpuDyContactPrepBody* inline_body) -> std::uint32_t {
            if(ordinal!=invalid && source_ordinal!=invalid &&
               ordinal!=source_ordinal)
                throw std::logic_error(
                    "Source Dy descriptor disagrees with prepared contact body");
            if(ordinal==invalid)ordinal=source_ordinal;
            if(ordinal==native::gpu_dy_unresolved_solver_ordinal) {
                if(!deferred_contact_endpoints || actor==invalid ||
                   !std::isfinite(inverse_mass) || inverse_mass<0.f)
                    throw std::logic_error(
                        "Device contact source cannot defer its numerical body");
                // Descriptor expansion resolves the admitted source endpoint.
                pending_device_contact_references=true;
                return 0xfffffffdu;
            }
            // An awake zero-inverse-mass dynamic still has source motion.
            // GPU preintegration owns it, unlike static/kinematic inline
            // participants whose velocities Sc prepares independently.
            const auto input=ordinal<integration.size()
                ?integration.source(ordinal):native::GpuDyIntegrationSource{};
            if(input.active&1u) {
                if(ordinal>=bodies.size() || ordinal>=invalid/4u ||
                   (device_world_motion && actor!=invalid &&
                    input.source_actor!=actor))
                    throw std::logic_error(
                        "Active source Dy contact body has no matching solver row");
                const auto admitted_mass=mutation_owned_numerical
                    ?actor_local_host_[input.source_actor].inverse_mass
                    :device_world_motion?integration.inverse_mass(ordinal,input)
                        :bodies[ordinal].inverse_mass;
                if(inverse_mass!=admitted_mass)
                    throw std::logic_error(
                        "Active source Dy contact body has no matching solver mass");
                return (ordinal<<2u)|1u;
            }
            if(inverse_mass>0.f)
                throw std::logic_error(
                    "Responding source Dy contact body has no solver ordinal");
            // Fixed and kinematic actors use the staged actor-local pool.
            if(device_world_motion && actor!=invalid &&
               actor<actor_state_.size() &&
               (actor_state_[actor]&actor_metadata_valid) &&
               actor_local_host_[actor].inverse_mass==0.0f) {
                const auto offset=std::uint64_t(actor)*sizeof(SourceDyActorLocalNative);
                if(offset>invalid-sizeof(SourceDyActorLocalNative))
                    throw std::overflow_error(
                        "Resident contact actor source exceeds tagged address space");
                ++last_schedule_.resident_immovable_contact_bodies;
                first_immovable_slot=std::min(first_immovable_slot,std::size_t(actor));
                immovable_slot_end=std::max(immovable_slot_end,std::size_t(actor)+1u);
                return static_cast<std::uint32_t>(offset)|3u;
            }
            if(!inline_body)
                throw std::logic_error(
                    "Scene Dy contact source omitted its resident actor-local input");
            if(actor!=invalid && actor<inline_body_slots_.size()) {
                const auto& slot=inline_body_slots_[actor];
                if(slot.epoch==inline_body_epoch_) {
                    const auto& saved=inline_bodies_[slot.index];
                    auto expected=*inline_body;
                    expected.solver_ordinal=ordinal;
                    if(std::memcmp(&saved,&expected,sizeof(expected))!=0)
                        throw std::logic_error(
                            "Source Dy immovable actor has inconsistent contact inputs");
                    return narrow(static_begin+slot.index*
                        sizeof(native::GpuDyContactPrepBody));
                }
            }
            if(inline_bodies_.size()>=(
                std::numeric_limits<std::uint32_t>::max()-static_begin)/
                    sizeof(native::GpuDyContactPrepBody))
                throw std::overflow_error("Source Dy inline contact body overflow");
            const auto offset=static_begin+inline_bodies_.size()*
                sizeof(native::GpuDyContactPrepBody);
            inline_bodies_.push_back(*inline_body);
            inline_bodies_.back().solver_ordinal=ordinal;
            if(actor!=invalid) {
                if(actor>=inline_body_slots_.size())
                    inline_body_slots_.resize(std::size_t(actor)+1u);
                inline_body_slots_[actor]={
                    inline_body_epoch_,
                    static_cast<std::uint32_t>(inline_bodies_.size()-1u)};
            }
            return narrow(offset); // An aligned offset; low bit clear.
        };
        const auto pack_manager=[&](const native::GpuDyContactManifold& manager,
                                std::uint32_t row0,std::uint32_t row1) {
            if(manager.prep_index>=prep_count)
                throw std::logic_error("Source Dy contact prep index invalid");
            auto& target=packed_[manager.prep_index];
            if(retain_endpoint_tags) {
                if(target.pcm_edge()!=compact_contact_prep[manager.prep_index].manager_edge ||
                   compact_contact_prep[manager.prep_index].pcm_source!=native::gpu_dy_reserved_pcm_source ||
                   manager.prep_index!=manager.patch_offset)
                    throw std::logic_error("Retained PCM contact prep lost its unique manager");
                // Device expansion resolves both dynamic endpoints from Sc.
                if(target.body0_source==0xfffffffdu && target.body1_source==0xfffffffdu) {
                    pending_device_contact_references=true;
                    ++last_schedule_.retained_dynamic_contact_refs;
                    ++dynamic_contact_refs;
                    return;
                }
            }else if(target.body0_source!=0xffffffffu || target.body1_source!=0xffffffffu)
                throw std::logic_error("Source Dy contact prep is not unique");
            if(!compact_contact_prep.empty()) {
                const auto& source=compact_contact_prep[manager.prep_index];
                target.body0_source=ref_body(source.inverse_mass0,
                    source.solver_ordinal0,row0,source.source_body0,nullptr);
                target.body1_source=ref_body(source.inverse_mass1,
                    source.solver_ordinal1,row1,source.source_body1,nullptr);
            }else {
                const auto& source=contact_prep[manager.prep_index];
                target.body0_source=ref_body(source.body0.inverse_mass,
                    source.body0.solver_ordinal,row0,source.source_body0,&source.body0);
                target.body1_source=ref_body(source.body1.inverse_mass,
                    source.body1.solver_ordinal,row1,source.source_body1,&source.body1);
            }
            if(target.body0_source==0xfffffffdu && target.body1_source==0xfffffffdu)
                ++dynamic_contact_refs;
        };
        // Validate source ownership and pack device-admitted contact inputs.
        std::size_t compact_anchor_count=0u;
        constexpr auto anchor_stride=sizeof(native::GpuDyFrictionAnchorInput);
        constexpr auto max_anchor_count=
            std::numeric_limits<std::uint32_t>::max()/anchor_stride;
        const bool early_retained=prewitness_retained_source_data_!=nullptr;
        if(early_retained &&
           (retained_candidates.data()!=prewitness_retained_source_data_ ||
            retained_candidates.size()!=prewitness_retained_source_count_))
            throw std::logic_error(
                "Pre-witness retained friction source changed before Dy admission");
        std::size_t selected_retained=authored_pcm?retained_candidates.size():0u;
        std::size_t exclusive_pcm_rows=0u,exclusive_gu_rows=0u;
        bool single_patch_managers=true,single_point_managers=true;
        host_anchor_inputs_.clear();
        cpu_gu_managers_.clear();
        // Resident Sc response tokens select the only managers that Dy authors.
        const bool device_manager_sources=source_indexed_integration &&
            source_descriptors && prep_count!=0u && !manifolds.empty();
        const bool device_anchor_publication=direct_manager_sources && compact_friction;
        if(direct_manager_sources &&
           (!device_manager_sources || !device_admission ||
            (!contact_forces.empty() && contact_forces.has_host_rows())))
            throw std::logic_error("Resident manager sources require device publication");
        const bool direct_pcm_patches=!pcm_patches.seeds.empty();
        if(direct_pcm_patches && (!device_manager_sources || !direct_manager_sources))
            throw std::logic_error("Resident PCM patch sources require resident manager identity");
        if(direct_manager_sources && pcm_source_count && !direct_pcm_patches)
            throw std::logic_error("Resident PCM manager lacks patch sources");
        manager_seeds_.clear();
        explicit_manager_sources_.clear();
        if(device_manager_sources) {
            if(pcm_source_count>patches.size())
                throw std::logic_error("Resident PCM patch prefix exceeds source capacity");
            if(!direct_manager_sources)
                manager_seeds_.reserve(manifolds.size());
        }
        // History selection does not change retained numerical ownership.
        const bool resident_pcm_layout=!authored_pcm && resident_pcm_sources &&
            defer_result_dma && cpu_gu.empty() && patches.dense.empty() && anchors.empty() &&
            retained_candidates.empty() && pcm_patches.sequence!=0u;
        const bool reuse_pcm_layout=resident_pcm_layout && retain_endpoint_tags &&
            device_admission->retained_edges && contact_sources.retained_pcm_reservation &&
            prior_pcm_layout.sequence!=0u &&
            pcm_patches.sequence-1u==prior_pcm_layout.sequence &&
            prep_count==prior_pcm_layout.prep_count &&
            manifolds.size()==prior_pcm_layout.manager_count &&
            contact_forces.size()==prior_pcm_layout.contact_rows &&
            friction_count==prior_pcm_layout.friction_rows;
        friction_row_map_.clear();
        std::size_t local_friction_rows=0u,shared_friction_anchors=0u;
        const bool sc_pcm_capacity=(resident_pcm_sources || authored_pcm) &&
            (device_anchor_publication || friction_count==0u) &&
            device_admission->pcm_capacity.sources!=0u;
        last_schedule_.sc_pcm_capacity=sc_pcm_capacity;
        if(sc_pcm_capacity) {
            const auto& capacity=device_admission->pcm_capacity;
            if(capacity.sources!=pcm_source_count ||
               capacity.normal_rows>contact_forces.size() ||
               capacity.friction_rows>friction_count ||
               (resident_pcm_sources && (capacity.normal_rows!=contact_forces.size() ||
                                         capacity.friction_rows!=friction_count)) ||
               (authored_pcm && capacity.friction_rows!=contact_sources.prefix_count*2u) ||
               capacity.local_normal_rows>capacity.normal_rows ||
               capacity.local_friction_rows>capacity.friction_rows)
                throw std::logic_error("Sc PCM numerical capacity differs from source extent");
            reused_pcm_rows=pcm_numerical_bound=capacity.normal_rows;
            exclusive_pcm_rows=capacity.local_normal_rows;
            local_friction_rows=capacity.local_friction_rows;
            shared_friction_anchors=capacity.shared_bases;
            single_point_managers=capacity.multi_point_sources==0u;
            last_schedule_.single_anchor_pcm_patches=capacity.single_anchors;
        }
        bool scattered_local_friction=false;
        const auto friction_blocks=(anchor_count+31u)/32u;
        // One block owns both anchor masks and the final exclusive prefix.
        const auto materialize_friction_map=[&]() {
            friction_row_map_.assign(2u+3u*friction_blocks,0u);
            const auto prefix=local_friction_rows/2u;
            for(std::size_t i=0u;i<prefix/32u;++i)
                friction_row_map_[2u+i*3u]=0xffffffffu;
            if(prefix%32u)
                friction_row_map_[2u+(prefix/32u)*3u]=
                    (1u<<static_cast<unsigned>(prefix%32u))-1u;
            // Before materialization shared pairs form a contiguous global prefix.
            for(std::size_t i=0u;i<shared_friction_anchors/16u;++i)
                friction_row_map_[3u+i*3u]=0xaaaaaaaau;
            if(shared_friction_anchors%16u)
                friction_row_map_[3u+(shared_friction_anchors/16u)*3u]=
                    0xaaaaaaaau&((1u<<static_cast<unsigned>(
                        2u*(shared_friction_anchors%16u)))-1u);
        };
        const auto reserve_local_friction=[&](const native::GpuDyContactPatch& patch) {
            ++last_schedule_.local_friction_source_visits;
            const auto capacity=(patch.broken&0x80000000u)!=0u
                ?((patch.broken&native::gpu_dy_pcm_single_anchor)!=0u?2u:4u)
                :patch.anchor_count*2u;
            if(capacity!=2u && capacity!=4u)return;
            if(device_anchor_publication) {
                local_friction_rows+=capacity;
                return;
            }
            if(patch.row_offset%2u || patch.row_offset>=friction_count ||
               capacity>friction_count-patch.row_offset)
                throw std::logic_error("Exclusive Dy friction source range invalid");
            scattered_local_friction|=patch.row_offset!=local_friction_rows;
            if(!friction_row_map_.empty() || scattered_local_friction ||
               shared_friction_anchors) {
                if(friction_row_map_.empty())materialize_friction_map();
                auto index=std::size_t(patch.row_offset)/2u;
                auto remaining=capacity/2u;
                while(remaining) {
                    const auto shift=static_cast<unsigned>(index%32u);
                    const auto count=std::min(remaining,32u-shift);
                    const auto bits=((1u<<count)-1u)<<shift;
                    const auto block=2u+(index/32u)*3u;
                    auto& mask=friction_row_map_[block];
                    auto& continuation=friction_row_map_[block+1u];
                    if(mask&bits)
                        throw std::logic_error("Exclusive Dy friction source aliases another owner");
                    mask|=bits;
                    shared_friction_anchors-=std::popcount(continuation&bits);
                    continuation&=~bits;
                    index+=count;
                    remaining-=count;
                }
            }
            local_friction_rows+=capacity;
        };
        {
        FYZZ_PROFILE_SCOPE("dy.pack_contact_managers");
        if(authored_pcm) {
            const auto& bounds=pcm_stream.bounds;
            if(!sc_pcm_capacity || bounds.immovable_end>actor_local_live_slots_ ||
               contact_sources.pcm_history_sources>pcm_source_count)
                throw std::logic_error("Sc PCM numerical ownership exceeds its source extent");
            first_immovable_slot=bounds.first_immovable;
            immovable_slot_end=bounds.immovable_end;
            pending_device_contact_references=bounds.pending_refs;
            dynamic_contact_refs=bounds.dynamic_pairs;
            last_schedule_.resident_immovable_contact_bodies=bounds.immovable_refs;
            last_schedule_.retained_dynamic_contact_refs=reuse_material_table?dynamic_contact_refs:0u;
            last_schedule_.device_friction_history_sources=contact_sources.pcm_history_sources;
            resident_pcm_material_revision_=pcm_stream.material_revision;
        }else if(reuse_pcm_layout) {
            if(!sc_pcm_capacity) {
                reused_pcm_rows=prior_pcm_layout.reused_rows;
                pcm_numerical_bound=prior_pcm_layout.normal_bound;
                exclusive_pcm_rows=prior_pcm_layout.exclusive_rows;
                local_friction_rows=prior_pcm_layout.local_rows;
                single_point_managers=prior_pcm_layout.single_point;
                last_schedule_.single_anchor_pcm_patches=prior_pcm_layout.single_anchors;
            }
            first_immovable_slot=prior_pcm_layout.first_immovable;
            immovable_slot_end=prior_pcm_layout.immovable_end;
            pending_device_contact_references=prior_pcm_layout.pending_refs;
            dynamic_contact_refs=prior_pcm_layout.dynamic_refs;
            last_schedule_.resident_immovable_contact_bodies=prior_pcm_layout.immovable_refs;
            last_schedule_.retained_dynamic_contact_refs=dynamic_contact_refs;
            if(contact_sources.pcm_history_sources>pcm_source_count)
                throw std::logic_error("Resident PCM history exceeds source count");
            last_schedule_.device_friction_history_sources=contact_sources.pcm_history_sources;
        }
        const bool resident_preparations=resident_pcm_sources || authored_pcm;
        if(!reuse_pcm_layout)for(std::size_t i=authored_pcm?pcm_source_count:0u,
                end=resident_preparations?prep_count:manifolds.size();i<end;++i) {
            const auto edge=resident_preparations?
                compact_contact_prep[i-compact_prep_base].manager_edge:invalid;
            const auto manager=[&] {
                if(edge_contact_admission) {
                    const auto gu=i-pcm_source_count;
                    const auto record=gu<resident_managers.gu.size()
                        ?resident_managers.gu[gu]:native::GpuDyContactManifold{};
                    if(edge>=pcm_stream.preps.size() ||
                       compact_contact_prep[gu].pcm_source!=invalid ||
                       (record.patch_count && record.prep_index!=i) ||
                       pcm_stream.preps[edge].source!=(record.patch_count
                           ?native::gpu_dy_gu_manager_bit|narrow(gu):invalid))
                        throw std::logic_error("Sc Gu numerical source lost its edge owner");
                    return record;
                }
                if(resident_preparations &&
                   (edge>=resident_managers.source_indices.size() ||
                    resident_managers.source_indices[edge]==invalid ||
                    (resident_managers.source_indices[edge]&0x7fffffffu)!=i))
                    throw std::logic_error("Resident numerical preparation lost its manager");
                if(authored_pcm && (edge>=pcm_stream.preps.size() ||
                   compact_contact_prep[i].pcm_source!=invalid ||
                   pcm_stream.preps[edge].source!=(resident_managers.source_indices[edge]==i
                       ?native::gpu_dy_gu_manager_bit|narrow(i-pcm_source_count):invalid)))
                    throw std::logic_error("Sc Gu numerical source lost its manager");
                return resident_preparations?manifolds.by_edge(edge):manifolds[i];
            }();
            if(resident_pcm_sources && !authored_pcm) {
                ++last_schedule_.fused_pcm_source_visits;
                if(compact_contact_prep[i].pcm_source!=native::gpu_dy_reserved_pcm_source)
                    throw std::logic_error("PCM preparation lost its source manager");
                if(!reuse_retained_pcm)append_compact_source(i);
            }else ++last_schedule_.manager_source_visits;
            if(!manager.patch_count) {
                if(device_manager_sources && !direct_manager_sources)
                    manager_seeds_.push_back(invalid);
                continue;
            }
            single_patch_managers &= manager.patch_count==1u;
            if(manager.prep_index>=prep_count ||
               (authored_pcm && manager.patch_offset<pcm_source_count) ||
               manager.patch_offset>patches.size() ||
               manager.patch_count>patches.size()-manager.patch_offset)
                throw std::logic_error(
                    "Source Dy contact preparation has invalid source bounds");
            if(device_admission && !authored_pcm)
                pack_manager(manager,invalid,invalid);
            const auto& pair=authored_pcm?pcm_stream.preps[edge]:
                packed_.at(manager.prep_index);
            const bool pcm=pair.pcm_edge()!=invalid;
            if(pcm && (manager.patch_count!=1u ||
                       manager.patch_offset>=patches.size() ||
                       manager.contact_count!=0u ||
                       manager.order_offset!=0xffffffffu))
                throw std::logic_error(
                    "Source PCM numerical count must be device-authored");
            const auto first_patch=patches[manager.patch_offset];
            const auto capacity=pcm?first_patch.contact_count:manager.contact_count;
            if(!sc_pcm_capacity || !pcm)single_point_managers &= capacity<=1u;
            const bool exclusive=(!sc_pcm_capacity || !pcm) && device_admission && capacity!=0u &&
                (pcm || capacity==1u) && manager.patch_count==1u &&
                (resident_preparations?device_admission->exclusive_contacts.contains_edge(edge):
                    device_admission->exclusive_contacts.contains(i));
            const auto source_begin=pcm
                ?manager.source_order_offset:manager.order_offset;
            if(source_begin>contact_forces.size() ||
               capacity>contact_forces.size()-source_begin)
                throw std::logic_error(
                    "Source Dy Gu contact preparation range invalid");
            if(pcm) {
                if(pair.cpu_gu_offset!=0xffffffffu)
                    throw std::logic_error(
                        "Source PCM pair unexpectedly owns CPU Gu geometry");
                if(!sc_pcm_capacity) {
                    reused_pcm_rows+=capacity;
                    pcm_numerical_bound+=std::min<std::size_t>(capacity,4u);
                    if(exclusive)exclusive_pcm_rows+=std::min<std::size_t>(capacity,4u);
                }
            } else {
                if(pair.cpu_gu_offset==0xffffffffu ||
                   pair.cpu_gu_offset>cpu_gu.size() ||
                   capacity>cpu_gu.size()-pair.cpu_gu_offset)
                    throw std::logic_error(
                        "Source CPU Gu contact inputs are incomplete");
                if(!device_manager_sources)cpu_gu_managers_.push_back(narrow(i));
                cpu_gu_rows+=capacity;
                exclusive_gu_rows+=exclusive;
            }
            if(device_manager_sources) {
                if(pcm) {
                    const auto patch=direct_pcm_patches?manager.prep_index:
                        (compact_contact_prep.empty()
                            ?contact_prep[manager.prep_index].pcm_pair_index
                            :compact_contact_prep[manager.prep_index].pcm_source);
                    if(manager.patch_offset!=patch ||
                       manager.patch_offset>=pcm_source_count)
                        throw std::logic_error("Resident PCM patch lost its producer slot");
                }else if(manager.patch_offset<pcm_source_count)
                    throw std::logic_error("CPU Gu patch aliases resident PCM source");
                if(!direct_manager_sources) {
                    auto source=manager;
                    if(!pcm)source.source_order_offset=source.order_offset;
                    manager_seeds_.push_back(manager.prep_index);
                    if(explicit_manager_sources_.empty())explicit_manager_sources_.resize(prep_count);
                    auto& target=explicit_manager_sources_[manager.prep_index];
                    if(target.patch_count)
                        throw std::logic_error("Explicit Dy preparation has duplicate ownership");
                    target=source;
                }
            }
            for(std::size_t i=manager.patch_offset;
                i<manager.patch_offset+manager.patch_count;++i) {
                auto patch=i==manager.patch_offset?first_patch:patches[i];
                const bool probe_history=(patch.broken&native::gpu_dy_pcm_probe_history)!=0u;
                if(probe_history &&
                   (patch.broken&native::gpu_dy_pcm_resident_history)==0u)
                    throw std::logic_error("PCM history probe lacks device ownership");
                if((patch.broken&native::gpu_dy_pcm_resident_history)!=0u) {
                    if(!pcm || (!probe_history && completed_history_epoch_==0u) ||
                       (patch.broken&0x80000000u)==0u ||
                       (patch.broken&0x78000000u)!=0u ||
                       patch.anchor_count!=0u)
                        throw std::logic_error("Invalid resident PCM history source");
                    ++last_schedule_.device_friction_history_sources;
                }
                if(pcm && (patch.broken&0x80000000u)!=0u &&
                   patch.anchor_count!=0u) {
                    patch.broken|=0x40000000u;
                    patches.set_flags(i,patch.broken);
                    pcm_patch_fixup_end=std::max(pcm_patch_fixup_end,i+1u);
                }
                if((patch.broken&native::gpu_dy_pcm_single_anchor)!=0u) {
                    if(!pcm || (patch.broken&0x80000000u)==0u ||
                       (patch.broken&(0x30000000u|native::gpu_dy_pcm_resident_history))!=0u ||
                       patch.contact_count!=1u || patch.anchor_count!=0u ||
                       (!direct_pcm_patches && (patch.row_offset>friction_count ||
                        2u>friction_count-patch.row_offset)))
                        throw std::logic_error("Source PCM single-anchor capacity invalid");
                    if(!sc_pcm_capacity)++last_schedule_.single_anchor_pcm_patches;
                }
                if(patch.anchor_count>2u ||
                   (!(direct_pcm_patches && pcm) && (patch.row_offset%2u ||
                    patch.row_offset/2u>anchor_count ||
                    patch.anchor_count>anchor_count-patch.row_offset/2u)))
                    throw std::logic_error(
                        "Source GPU friction patch has invalid anchor rows");
                if(!pcm || (patch.broken&0x40000000u)!=0u) {
                    if(patch.anchor_count>max_anchor_count-compact_anchor_count)
                        throw std::overflow_error(
                            "Source GPU compact friction input count exceeds address space");
                    compact_anchor_count+=patch.anchor_count;
                    if(patch.anchor_count)
                        host_anchor_inputs_.push_back({narrow(i),
                            pcm?manager.prep_index:invalid});
                }
                if((!sc_pcm_capacity || !pcm) && exclusive)reserve_local_friction(patch);
                else if((!sc_pcm_capacity || !pcm) && (((patch.broken&0x80000000u)!=0u &&
                         (patch.broken&native::gpu_dy_pcm_single_anchor)==0u) ||
                        patch.anchor_count==2u)) {
                    // A continuation anchor shares its patch's tangent basis.
                    const auto second=std::size_t(patch.row_offset)/2u+1u;
                    if(!device_anchor_publication && second>=anchor_count)
                        throw std::logic_error("Dy two-anchor patch exceeds source capacity");
                    if(device_anchor_publication) {
                        ++shared_friction_anchors;
                    }else if(friction_row_map_.empty() && !local_friction_rows &&
                       patch.row_offset==shared_friction_anchors*4u) {
                        ++shared_friction_anchors;
                    }else if(!friction_row_map_.empty() ||
                             second>=local_friction_rows/2u) {
                        if(friction_row_map_.empty())materialize_friction_map();
                        const auto block=2u+(second/32u)*3u;
                        auto& continuation=friction_row_map_[block+1u];
                        const auto bit=1u<<(second%32u);
                        if(continuation&bit)
                            throw std::logic_error("Dy friction continuation aliases another patch");
                        if((friction_row_map_[block]&bit)==0u) {
                            continuation|=bit;
                            ++shared_friction_anchors;
                        }
                    }
                }
                if((patch.broken&0x10000000u)!=0u) {
                    const auto count=(patch.broken>>8u)&63u;
                    const auto first=patch.reserved;
                    if((patch.broken&0x80000000u)==0u ||
                       count==0u || count>32u ||
                       first>retained_candidates.size() ||
                       count>retained_candidates.size()-first)
                        throw std::logic_error(
                            "Device PCM retained candidates have invalid bounds");
                    std::uint32_t prior=0xffffffffu;
                    for(std::size_t j=first;j<first+count;++j) {
                        const auto& candidate=retained_candidates[j];
                        if(candidate.source_ordinal>=32u ||
                           (prior!=0xffffffffu &&
                            candidate.source_ordinal<=prior) ||
                           candidate.anchor_count==0u ||
                           candidate.anchor_count>2u)
                            throw std::logic_error(
                                "Device PCM retained candidate is invalid");
                        prior=candidate.source_ordinal;
                    }
                    selected_retained+=count;
                }
            }
        }
        }
        if(resident_pcm_sources || authored_pcm) {
            if(!authored_pcm && !reuse_retained_pcm && prep_index!=prep_count)
                throw std::logic_error("PCM material preparation lost source extent");
            finish_materials();
        }
        frame_packed_=authored_pcm?pcm_stream.preps:
            std::span<const SourceDyPackedContactPrepNative>{packed_};
        if(next_history_capacity_>
           (std::numeric_limits<std::uint32_t>::max()-127u)/source_dy_friction_history_stride)
            throw std::overflow_error(
                "Source GPU friction history exceeds address space");
        const std::size_t history_bytes=next_history_capacity_*source_dy_friction_history_stride;
        // Device-admitted PCM source windows may contain non-touching
        // candidates. Only admitted responses use working rows.
        FYZZ_PROFILE_COUNTER("dy.retained_dynamic_contact_refs",
                             last_schedule_.retained_dynamic_contact_refs);
        const auto source_rows=reused_pcm_rows+cpu_gu_rows;
        if(cpu_gu_rows!=cpu_gu.size() ||
           source_rows>contact_forces.size() ||
           ((!device_admission || !compact_contact_admission) &&
            source_rows!=contact_forces.size()))
            throw std::logic_error(
                "Source Gu contact preparation exceeds numerical row capacity");
        // Device prefixes address compact normal rows independently of
        // source force windows. PCM emits at most four rows per response.
        const auto numerical_contact_rows=device_admission
            ?cpu_gu_rows-exclusive_gu_rows+
                std::min(pcm_numerical_bound-exclusive_pcm_rows,descriptor_capacity*4u)
            :contact_forces.size();
        if(!device_admission) {
            for(const auto& desc:descriptors) {
                if((desc.row_count&255u)!=0u)continue;
                if(desc.index>=manifolds.size())
                    throw std::logic_error("Source contact descriptor has no manager");
                const auto& manager=manifolds[desc.index];
                if(manager.patch_count)
                    pack_manager(manager,desc.row0,desc.row1);
            }
        }
        const auto compact_anchor_bytes=compact_anchor_count*anchor_stride;
        if(compact_anchor_bytes>
           std::numeric_limits<std::uint32_t>::max()-prep_bytes-
               cpu_gu.size_bytes())
            throw std::overflow_error(
                "Source GPU compact friction inputs exceed address space");
        // A manager excluded by the source island/partition pass has no
        // GPU reader; only scheduled descriptors require body references.
        const std::size_t inline_body_bytes=
            inline_bodies_.size()*sizeof(native::GpuDyContactPrepBody);
        const std::size_t friction_map_begin=static_begin+inline_body_bytes;
        if(friction_map_begin>std::numeric_limits<std::uint32_t>::max())
            throw std::overflow_error("Dy friction source offset exceeds address space");
        const auto stride=sizeof(native::GpuDyRetainedFrictionCandidate);
        const std::size_t retained_bytes=selected_retained*stride;
        const auto retained_source_count=retained_candidates.size();
        if(!early_retained)
            upload_retained_friction_sources(retained_candidates);
        const bool direct=retained_frame_input_.direct();
        last_schedule_.retained_friction_source_capacity=direct
            ?retained_frame_input_.capacity():retained_sources_.getSize();
        last_schedule_.retained_friction_source_bytes=retained_bytes;
        last_schedule_.prewitness_retained_friction_upload_bytes=
            early_retained && !direct?prewitness_retained_source_count_*stride:0u;
        last_schedule_.prewitness_retained_friction_direct_bytes=
            early_retained && direct?prewitness_retained_source_count_*stride:0u;
        last_schedule_.late_retained_friction_upload_bytes=
            !early_retained && !direct?retained_source_count*stride:0u;
        last_schedule_.late_retained_friction_direct_bytes=
            !early_retained && direct?retained_source_count*stride:0u;
        // Edge-owned preparations carry Gu suffix addresses; PCM slots are assigned by Sc.
        const bool mapless_managers=direct_manager_sources && direct_pcm_patches &&
            (edge_contact_admission ||
             (resident_managers.gu.empty() && pcm_source_count==manifolds.size()));
        const std::span<const SourceDyManagerSeedNative> manager_seed_view=
            mapless_managers?std::span<const SourceDyManagerSeedNative>{}:
            direct_manager_sources?resident_managers.source_indices:
                std::span<const SourceDyManagerSeedNative>{manager_seeds_};
        const std::span<const native::GpuDyContactManifold> gu_manager_view=
            direct_manager_sources?resident_managers.gu:
                std::span<const native::GpuDyContactManifold>{explicit_manager_sources_};
        const auto manager_seed_bytes=manager_seed_view.size_bytes();
        const auto gu_manager_bytes=gu_manager_view.size_bytes();
        const auto gu_base=direct_manager_sources?pcm_source_count:0u;
        const std::size_t manager_header_bytes=device_manager_sources?16u:0u;
        // Resident numerical managers address the reservation slots, not
        // the complete candidate roster used by Sc publication.
        const auto manager_count=device_manager_sources?prep_count:manifolds.size();
        const auto manager_bytes=manager_count*sizeof(native::GpuDyContactManifold);
        const auto pcm_patch_seed_bytes=device_manager_sources
            ?(direct_pcm_patches?pcm_patches.seeds.size_bytes():
                pcm_source_count*sizeof(SourceDyExplicitPcmPatchNative)):0u;
        const auto gu_patch_seed_bytes=device_manager_sources
            ?(patches.size()-pcm_source_count)*sizeof(native::GpuDyContactPatch):0u;
        const auto inline_pcm_patch_bytes=direct_pcm_patches?0u:pcm_patch_seed_bytes;
        const auto patch_seed_bytes=inline_pcm_patch_bytes+gu_patch_seed_bytes;
        last_schedule_.device_patch_seed_bytes=pcm_patch_seed_bytes+gu_patch_seed_bytes;
        last_schedule_.device_patch_storage_bytes=device_manager_sources
            ?patches.size_bytes():0u;
        last_schedule_.device_manager_seed_bytes=manager_seed_bytes+gu_manager_bytes;
        last_schedule_.device_manager_storage_bytes=device_manager_sources
            ?manager_bytes:0u;
        reserve_actor_local_slots(needed_actor_slots);
        constexpr auto actor_numerical_stride=sizeof(SourceDyActorNumericalNative);
        if(actor_local_capacity_>(std::numeric_limits<std::uint32_t>::max()-127u)/
                                  actor_numerical_stride)
            throw std::overflow_error("Dy actor numerical extent exceeds address space");
        const auto actor_numerical_bytes=needed_actor_slots*actor_numerical_stride;
        const auto actor_numerical_extent=actor_numerical_.size()*actor_numerical_stride;
        last_schedule_.actor_numerical_bytes=actor_numerical_bytes;
        last_schedule_.actor_numerical_upload_bytes=0u;
        last_schedule_.actor_numerical_upload_spans=0u;
        last_schedule_.actor_numerical_reuses=actor_numerical_reuses;
        last_schedule_.actor_numerical_property_reads=actor_numerical_property_reads;
        last_schedule_.actor_publication_mirror_bytes=0u;
        last_schedule_.integration_record_upload_spans=integration_record_uploads_.size();
        // Actor order need not match solver order. Adjacent dirty slots
        // share an upload without transferring unaffected actor properties.
        if(!std::is_sorted(actor_numerical_dirty_.begin(),actor_numerical_dirty_.end()))
            std::sort(actor_numerical_dirty_.begin(),actor_numerical_dirty_.end());
        for(std::size_t i=0u;i<actor_numerical_dirty_.size();) {
            const auto first=actor_numerical_dirty_[i++];
            auto end=first+1u;
            while(i<actor_numerical_dirty_.size() && actor_numerical_dirty_[i]==end) {
                ++end;++i;
            }
            const auto bytes=std::size_t(end-first)*actor_numerical_stride;
            actor_numerical_uploads_.push_back({
                std::size_t(first)*actor_numerical_stride,
                actor_numerical_.data()+first,bytes});
            last_schedule_.actor_numerical_upload_bytes+=bytes;
        }
        last_schedule_.actor_numerical_upload_spans=actor_numerical_uploads_.size();
        if(source_indexed_integration && compact_result_rows!=active_bodies)
            throw std::logic_error("Dy compact result rows disagree with active inputs");
        if(sparse_candidates && sparse_candidate_ordinals_.size()!=active_prefix_count)
            throw std::logic_error("Dy free candidate list disagrees with active inputs");
        constexpr std::size_t integration_header_bytes=108u;
        const std::size_t packed_input_bytes=integration_header_bytes;
        if(prepared_velocity_components_.size()>
           (std::numeric_limits<std::uint32_t>::max()-packed_input_bytes)/
               sizeof(float))
            throw std::overflow_error(
                "Source Dy prepared velocity updates exceed address space");
        const std::size_t velocity_bytes=prepared_velocity_components_.size()*
            sizeof(float);
        const std::size_t force_begin=packed_input_bytes+velocity_bytes;
        if(force_mod_components_.size()>
           (std::numeric_limits<std::uint32_t>::max()-force_begin)/
               sizeof(float))
            throw std::overflow_error(
                "Source Dy velocity modification stream exceeds address space");
        const std::size_t force_bytes=force_mod_components_.size()*
            sizeof(float);
        last_schedule_.force_mod_upload_bytes=force_bytes;
        const std::size_t host_pose_begin=force_begin+force_bytes;
        if(host_poses_.size()>
           (std::numeric_limits<std::uint32_t>::max()-host_pose_begin)/
               sizeof(SourceDyHostPoseNative))
            throw std::overflow_error("Source Dy authored poses exceed address space");
        const std::size_t mass_offset=host_pose_begin+
            host_poses_.size()*sizeof(SourceDyHostPoseNative);
        last_schedule_.prepared_velocity_upload_bytes=velocity_bytes;
        const bool upload_body_masses=device_initial_bodies &&
            !device_world_motion;
        if(upload_body_masses &&
           bodies.size()>(std::numeric_limits<std::uint32_t>::max()-
                          mass_offset)/sizeof(float))
            throw std::overflow_error(
                "Source Dy device solver-body masses exceed address space");
        const std::size_t mass_bytes=upload_body_masses
            ? bodies.size()*sizeof(float):0u;
        // Numerical row addresses follow the stable geometry slots.
        const auto joint_table_bytes=canonical_joints
            ?joint_source_count*sizeof(std::uint32_t):joint_records.size_bytes();
        const auto joint_admission_bytes=joint_table_bytes+
            (joint_admission_revision?sizeof(std::uint32_t):0u);
        const auto joint_table_begin=next_joint_capacity*sizeof(native::GpuDyJointInput);
        if(joint_admission_bytes>std::numeric_limits<std::uint32_t>::max()-127u-
                                    joint_table_begin ||
           joint_table_begin+joint_admission_bytes>max_view_)
            throw std::overflow_error("Source Dy joint table exceeds device view");
        const auto joint_storage_bytes=joint_table_begin+joint_admission_bytes;
        const std::size_t sparse_candidate_begin=mass_offset+mass_bytes;
        const auto sparse_candidate_bytes=
            sparse_candidate_ordinals_.size()*sizeof(std::uint32_t);
        if(sparse_candidate_bytes>std::numeric_limits<std::uint32_t>::max()-
                                   sparse_candidate_begin)
            throw std::overflow_error("Source Dy sparse candidate list exceeds address space");
        const std::size_t integration_bytes=sparse_candidate_begin+sparse_candidate_bytes;
        last_schedule_.compact_joint_source_bytes=joint_records.size_bytes();
        last_schedule_.joint_row_input_bytes=compact_joint_rows?0u:rows.size_bytes();
        // Contact-only native rigid bodies derive their world inertia from
        // resident actor mass properties. Separate that GPU-written matrix
        // from the compact authored input without adding a dispatch.
        if(bodies.size()>
           std::numeric_limits<std::uint32_t>::max()/(9u*sizeof(float)))
            throw std::overflow_error("Source Dy inertia work exceeds address space");
        const std::size_t full_inertia_bytes=bodies.size()*9u*sizeof(float);
        const std::size_t symmetric_inertia_bytes=bodies.size()*6u*sizeof(float);
        last_schedule_.host_inertia_upload_bytes=
            device_generated_inertia?0u:full_inertia_bytes;
        last_schedule_.device_inertia_generated_bytes=
            device_generated_inertia?symmetric_inertia_bytes:0u;
        last_host_pose_upload_bytes_=host_poses_.size()*sizeof(SourceDyHostPoseNative);
        const auto lane_task=[](const native::GpuDyDistanceTask& task) {
            return task.descriptor_end==task.descriptor_begin+1u &&
                   task.partition_end==task.partition_begin+1u &&
                   task.body_end>task.body_begin &&
                   task.body_end-task.body_begin<=2u;
        };
        const bool host_lane_packing=source_descriptors && !device_admission &&
            task_capacity>1u && wide_tasks_.empty();
        // Classify each host-packed task once; its descriptor owns either
        // a joint row block or a contact manager's normal rows.
        last_schedule_.host_lane_packed_tasks=0u;
        local_joint_rows_.clear();
        local_normal_managers_.clear();
        std::size_t local_joint_row_count=0u,host_local_normal_rows=0u;
        if(host_lane_packing) {
            for(const auto& task:tasks) {
                if(!lane_task(task))continue;
                ++last_schedule_.host_lane_packed_tasks;
                if(task.descriptor_begin>=descriptors.size())
                    throw std::logic_error("Packed Dy task exceeds descriptor inputs");
                const auto& desc=descriptors[task.descriptor_begin];
                const auto joint_count=desc.row_count&255u;
                if(joint_count!=0u) {
                    if(!compact_joint_rows)continue;
                    if(joint_count>6u || desc.index>=joint_records.size() ||
                       joint_count>logical_joint_rows-local_joint_row_count)
                        throw std::logic_error("Packed Dy joint row extent exceeds native capacity");
                    local_joint_rows_.push_back(desc.index);
                    local_joint_row_count+=joint_count;
                    continue;
                }
                if(desc.index>=manifolds.size())
                    throw std::logic_error("Packed Dy contact manager is invalid");
                const auto& manager=manifolds[desc.index];
                if(manager.patch_count!=1u)continue;
                const auto& patch=patches[manager.patch_offset];
                const bool pcm=packed_.at(manager.prep_index).pcm_edge()!=invalid;
                const auto count=pcm?patch.contact_count:manager.contact_count;
                if(count!=0u && count<=4u &&
                   (pcm || (count==1u && patch.contact_count==1u))) {
                    local_normal_managers_.push_back(desc.index);
                    host_local_normal_rows+=count;
                }
            }
            std::sort(local_joint_rows_.begin(),local_joint_rows_.end());
            if(std::adjacent_find(local_joint_rows_.begin(),local_joint_rows_.end())!=
                   local_joint_rows_.end())
                throw std::logic_error("Packed Dy joint has multiple numerical owners");
            std::sort(local_normal_managers_.begin(),local_normal_managers_.end());
            if(std::adjacent_find(local_normal_managers_.begin(),local_normal_managers_.end())!=
                   local_normal_managers_.end() ||
               host_local_normal_rows>numerical_contact_rows)
                throw std::logic_error("Packed Dy contact has multiple numerical owners");
        }
        const bool packed_only=host_lane_packing &&
            last_schedule_.host_lane_packed_tasks==task_capacity;
        // Single-capacity tasks keep the combined color/body initialization.
        // A larger singleton graph needs no cooperative numerical commands.
        const bool device_packed_only=source_indexed_integration && task_capacity>1u &&
            device_admission && device_admission->singleton_contact_topology &&
            !resident_wide && logical_joint_rows==0u && !manifolds.empty();
        last_schedule_.device_packed_only=device_packed_only;
        const bool needs_colors=!(packed_only || device_packed_only);
        // Shared nonresponding rows can consume preparation from other lanes.
        const bool local_body_preparation=!needs_colors && exclusively_responding_rows &&
            ordinal_capacity==bodies.size();
        const bool local_solver_bodies=packed_only ||
            (device_packed_only && local_body_preparation);
        const bool local_world_inertia=local_body_preparation && device_generated_inertia;
        const auto inertia_bytes=local_world_inertia?0u:
            device_generated_inertia?symmetric_inertia_bytes:full_inertia_bytes;
        last_schedule_.world_inertia_numerical_bytes=inertia_bytes;
        const auto materialized_normal_rows=numerical_contact_rows-host_local_normal_rows;
        // Host-packed tasks identify their local managers after classification.
        // Resident admission already reserved its local friction in source order.
        for(const auto i:local_normal_managers_)
            reserve_local_friction(patches[manifolds[i].patch_offset]);
        if(local_friction_rows>friction_count)
            throw std::logic_error("Dy private friction exceeds source capacity");
        const auto materialized_friction_rows=friction_count-local_friction_rows;
        if(materialized_friction_rows>
           std::numeric_limits<std::uint32_t>::max()/sizeof(native::GpuDyFrictionRow))
            throw std::overflow_error("Dy friction numerical allocation exceeds address space");
        constexpr std::size_t friction_anchor_bytes=104u,friction_basis_bytes=24u;
        std::size_t friction_bytes=materialized_friction_rows/2u*friction_anchor_bytes;
        if(reuse_pcm_layout && !sc_pcm_capacity) {
            friction_bytes=prior_pcm_layout.friction_bytes;
            last_schedule_.shared_friction_basis_bytes=prior_pcm_layout.shared_basis_bytes;
        }else if(device_anchor_publication) {
            // Source extents bound the arena; correlation assigns its addresses.
            if(shared_friction_anchors>materialized_friction_rows/4u)
                throw std::logic_error("Dy shared friction exceeds source capacity");
            const auto saved=shared_friction_anchors*friction_basis_bytes;
            friction_bytes-=saved;
            last_schedule_.shared_friction_basis_bytes=saved;
        }else if(shared_friction_anchors && friction_row_map_.empty() &&
           !local_friction_rows && shared_friction_anchors*4u==friction_count) {
            // Uniform two-anchor storage requires no rank table.
            const auto saved=shared_friction_anchors*friction_basis_bytes;
            friction_bytes-=saved;
            friction_row_map_={0xfffffffcu,narrow(friction_bytes)};
            last_schedule_.shared_friction_basis_bytes=saved;
        }else if(shared_friction_anchors) {
            if(friction_row_map_.empty())materialize_friction_map();
            std::size_t physical=0u,local_anchors=0u,shared=0u;
            for(std::size_t block=0u;block<friction_blocks;++block) {
                const auto count=std::min<std::size_t>(32u,anchor_count-block*32u);
                const auto offset=2u+block*3u;
                const auto local=std::popcount(friction_row_map_[offset]);
                const auto continuation=std::popcount(friction_row_map_[offset+1u]);
                if(std::size_t(local)+continuation>count)
                    throw std::logic_error("Dy friction rank exceeds source capacity");
                friction_row_map_[offset+2u]=narrow(physical);
                local_anchors+=local;
                shared+=continuation;
                physical+=(count-local)*friction_anchor_bytes-
                    continuation*friction_basis_bytes;
            }
            if(local_anchors*2u!=local_friction_rows ||
               shared!=shared_friction_anchors ||
               physical+shared*friction_basis_bytes!=friction_bytes)
                throw std::logic_error("Dy compact friction storage disagrees with row capacity");
            friction_row_map_[0]=0xfffffffdu;
            friction_row_map_[1]=narrow(physical);
            friction_bytes=physical;
            last_schedule_.shared_friction_basis_bytes=shared*friction_basis_bytes;
        }else if(!local_friction_rows) {
            friction_row_map_.clear();
        }else if(!materialized_friction_rows) {
            friction_row_map_.assign(1u,0u);
        }else if(!scattered_local_friction) {
            friction_row_map_={narrow(materialized_friction_rows)|0x80000000u,
                               narrow(local_friction_rows)};
        }else {
            // Without shared bases, compact the masks in place to two words.
            std::size_t local_anchors=0u;
            for(std::size_t block=0u;block<friction_blocks;++block) {
                const auto mask=friction_row_map_[2u+block*3u];
                friction_row_map_[1u+block*2u]=mask;
                friction_row_map_[2u+block*2u]=narrow(local_anchors);
                local_anchors+=std::popcount(mask);
            }
            if(local_anchors*2u!=local_friction_rows)
                throw std::logic_error("Dy friction map disagrees with numerical allocation");
            friction_row_map_.resize(1u+2u*friction_blocks);
            friction_row_map_[0]=narrow(materialized_friction_rows);
        }
        if(resident_pcm_layout && inline_bodies_.empty() && compact_anchor_count==0u &&
           pcm_patch_fixup_end==0u && host_anchor_inputs_.empty()) {
            resident_pcm_layout_={
                .sequence=pcm_patches.sequence,.prep_count=prep_count,
                .manager_count=manifolds.size(),.contact_rows=contact_forces.size(),
                .friction_rows=friction_count,
                .reused_rows=reused_pcm_rows,.normal_bound=pcm_numerical_bound,
                .exclusive_rows=exclusive_pcm_rows,.local_rows=local_friction_rows,
                .friction_bytes=friction_bytes,
                .shared_basis_bytes=last_schedule_.shared_friction_basis_bytes,
                .first_immovable=first_immovable_slot,.immovable_end=immovable_slot_end,
                .immovable_refs=last_schedule_.resident_immovable_contact_bodies,
                .dynamic_refs=dynamic_contact_refs,
                .single_anchors=last_schedule_.single_anchor_pcm_patches,
                .pending_refs=pending_device_contact_references,
                .single_point=single_point_managers};
        }
        last_schedule_.friction_row_map_bytes=friction_row_map_.size()*sizeof(std::uint32_t);
        const auto device_friction_map_bytes=device_manager_sources
            ?last_schedule_.friction_row_map_bytes:0u;
        if(device_friction_map_bytes>std::numeric_limits<std::uint32_t>::max()-friction_map_begin)
            throw std::overflow_error("Dy friction source map exceeds address space");
        const auto patch_seed_begin=friction_map_begin+device_friction_map_bytes;
        if(patch_seed_bytes>std::numeric_limits<std::uint32_t>::max()-patch_seed_begin)
            throw std::overflow_error("Dy patch source table exceeds address space");
        const auto manager_seed_begin=patch_seed_begin+patch_seed_bytes;
        if(std::uint64_t(manager_seed_begin)+manager_header_bytes+
           manager_seed_bytes+gu_manager_bytes>std::numeric_limits<std::uint32_t>::max())
            throw std::overflow_error("Dy manager source table exceeds address space");
        const auto compact_prep_bytes=manager_seed_begin+manager_header_bytes+
            manager_seed_bytes+gu_manager_bytes;
        last_schedule_.friction_numerical_bytes=friction_bytes;
        last_schedule_.local_friction_rows=local_friction_rows;
        constexpr std::size_t normal_row_bytes=44u;
        if(materialized_normal_rows>std::numeric_limits<std::size_t>::max()/normal_row_bytes)
            throw std::overflow_error("Source Dy contact row byte count overflow");
        const auto contact_bytes=materialized_normal_rows*normal_row_bytes;
        last_schedule_.normal_numerical_bytes=contact_bytes;
        last_schedule_.local_normal_rows=host_local_normal_rows+
            exclusive_pcm_rows+exclusive_gu_rows;
        const auto materialized_joint_rows=logical_joint_rows-local_joint_row_count;
        last_schedule_.local_joint_rows=local_joint_row_count;
        const auto raw_descriptor_count=source_descriptors && needs_colors
            ?descriptor_capacity:0u;
        const auto device_color_count=needs_colors && (device_admission || !source_descriptors)
            ?descriptor_capacity:0u;
        const auto resident_stage_words=resident_wide
            ?3ull*(descriptor_capacity/native::gpu_dy_cross_group_color_min):0ull;
        const auto color_body_count=needs_colors?bodies.size():0u;
        const auto host_token_count=source_descriptors && !device_admission
            ?descriptor_capacity:0u;
        const std::size_t partition_header_bytes=source_descriptors
            ?(device_admission?64u:24u):20u;
        if(device_admission &&
           (!source_descriptors || !device_admission->work ||
            !device_admission->task_dispatch.buffer || task_capacity==0u))
            throw std::invalid_argument(
                "Source Dy device island admission requires resident numerical task launch");
        if(device_admission) {
            const auto& layout=device_admission->layout;
            if(pending_device_contact_references &&
               device_admission->contact_manager_capacity!=manifolds.size())
                throw std::logic_error("Sc device endpoints require a complete Dy source table");
            if(compact_contact_admission &&
               (layout.contact_admissions>layout.body_admissions ||
                layout.body_admissions>layout.contact_publication_count ||
                layout.contact_publication_count>layout.bytes ||
                (device_admission->contact_manager_capacity!=0u &&
                 layout.bytes-layout.contact_publication_count<sizeof(std::uint32_t)) ||
                (!edge_contact_admission &&
                 ((std::size_t(device_admission->contact_manager_capacity)+31u)/32u)*
                    sizeof(std::uint32_t)!=layout.body_admissions-layout.contact_admissions) ||
                (edge_contact_admission &&
                 (pcm_stream.preps.size()+31u)/32u>
                    (layout.body_admissions-layout.contact_admissions)/sizeof(std::uint32_t)) ||
                ((std::size_t(layout.node_count)+31u)/32u)*sizeof(std::uint32_t)!=
                    layout.contact_publication_count-layout.body_admissions))
                throw std::out_of_range(
                    "Source Sc device contact admission exceeds its view");
            if(device_admission->deferred_body_remap &&
               (layout.body_remap<=layout.body_order ||
                layout.body_remap>layout.joint_remap ||
                layout.joint_remap>layout.bytes ||
                std::uint64_t(layout.node_count)*sizeof(std::uint32_t)>
                    layout.joint_remap-layout.body_remap))
                throw std::out_of_range(
                    "Dy deferred body remap exceeds the Sc work allocation");
            if(device_admission->deferred_joint_remap &&
               (layout.joint_remap<=layout.body_remap ||
                layout.joint_remap>layout.bytes ||
                device_admission->joint_source_count>
                    (layout.bytes-layout.joint_remap)/sizeof(std::uint32_t)))
                throw std::out_of_range(
                    "Dy deferred joint remap exceeds the Sc work allocation");
            if(layout.bytes<sizeof(SourceScDeviceIslandHeader) ||
               layout.roots!=sizeof(SourceScDeviceIslandHeader) ||
               layout.roots>layout.counts ||
               layout.counts>layout.admissions ||
               layout.admissions>layout.tasks ||
               std::uint64_t(layout.node_count)*sizeof(std::uint32_t)>
                   layout.counts-layout.roots ||
               std::uint64_t(layout.node_count)*sizeof(SourceScDeviceIslandCount)>
                   layout.admissions-layout.counts ||
               (source_indexed_integration && active_prefix_end>layout.node_count) ||
               layout.tasks>layout.block_offsets ||
               layout.block_offsets>layout.response_order ||
               layout.response_order>layout.body_order ||
               layout.body_order>layout.response_tokens ||
               layout.response_tokens>layout.response_extents ||
               layout.response_extents>layout.response_prefixes ||
               layout.response_prefixes>layout.contact_admissions ||
               layout.contact_admissions>layout.bytes ||
               task_bytes>layout.block_offsets-layout.tasks ||
               ordinal_bytes>layout.response_tokens-layout.body_order ||
               descriptor_capacity>
                   (layout.body_order-layout.response_order)/sizeof(std::uint32_t) ||
               descriptor_capacity>
                   (layout.response_extents-layout.response_tokens)/
                       sizeof(std::uint32_t) ||
               descriptor_capacity>
                   (layout.response_prefixes-layout.response_extents)/
                       sizeof(std::uint32_t) ||
               (layout.device_contact_prefix &&
                descriptor_capacity>
                   (layout.contact_admissions-layout.response_prefixes)/
                       (3u*sizeof(std::uint32_t))))
                throw std::out_of_range(
                    "Source Sc device admission capacity exceeds its typed stream");
        }
        const bool resolve_contact_admission=edge_contact_tokens || authored_pcm ||
            pending_device_contact_references || (direct_manager_sources && !mapless_managers);
        const std::uint64_t partition_input_bytes=device_partitions
            ?partition_header_bytes+
                std::uint64_t(host_token_count)*4ull+
                (source_descriptors
                    ?4ull+std::uint64_t(source_descriptor_full_count)*16ull
                    :std::uint64_t(descriptor_capacity)*16ull)
            :0ull;
        const std::uint64_t partition_workspace_bytes=device_partitions
            ?std::uint64_t(device_color_count)*4ull+
                std::uint64_t(raw_descriptor_count)*16ull+
                resident_stage_words*4ull+
                std::uint64_t(color_body_count)*12ull
            :0ull;
        if(partition_input_bytes+partition_workspace_bytes>
           std::numeric_limits<std::uint32_t>::max())
            throw std::overflow_error(
                "Device Dy partition storage exceeds address space");
        // Only staged coloring has a global lifetime boundary before
        // numerical row preparation. Resident schedules retain their
        // descriptor maps and stage list, but not endpoint color state.
        const bool staged_colors=device_partitions &&
            (!wide_tasks_.empty() || resident_wide);
        const std::size_t color_alias_bytes=staged_colors
            ?(resident_wide?color_body_count*12u:
                static_cast<std::size_t>(partition_workspace_bytes)):0u;
        const auto dedicated_workspace_bytes=
            static_cast<std::size_t>(partition_workspace_bytes)-color_alias_bytes;
        last_schedule_.device_source_descriptors=
            source_descriptors?descriptor_capacity:0u;
        last_schedule_.source_descriptor_upload_bytes=source_descriptors
            ?host_token_count*sizeof(std::uint32_t)+
                source_descriptor_full_count*sizeof(native::GpuDyDistanceDescriptor)
            :descriptors.size_bytes();
        constexpr std::size_t native_joint_row_bytes=52u;
        const auto joint_row_bytes=compact_joint_rows?native_joint_row_bytes:
            sizeof(native::GpuDyJointRow);
        if(materialized_joint_rows>std::numeric_limits<std::uint32_t>::max()/joint_row_bytes)
            throw std::overflow_error("Device Dy joint rows exceed 32-bit view");
        const auto joint_numerical_bytes=materialized_joint_rows*joint_row_bytes;
        last_schedule_.joint_numerical_bytes=joint_numerical_bytes;
        constexpr std::size_t count=18u;
        // The integration prefix describes Sc/SAP views and the launch
        // table. Solver-body ordinals precede the free-body suffix.
        const auto solver_body_bytes=local_solver_bodies?0u:bodies.size_bytes();
        last_schedule_.solver_body_numerical_bytes=solver_body_bytes;
        const std::array<std::size_t,count> bytes{
            solver_body_bytes,joint_numerical_bytes,
            (needs_colors?descriptor_capacity:0u)*sizeof(native::GpuDyDistanceDescriptor),
            (needs_colors?partition_count:0u)*sizeof(std::uint32_t),
            device_admission?0u:ordinal_bytes,
            device_admission?0u:task_bytes,
            contact_bytes,friction_bytes,
            patches.size_bytes()+(device_manager_sources?0u:last_schedule_.friction_row_map_bytes),
            manager_bytes,contact_order.size_bytes(),
            compact_prep_bytes,
            integration_bytes,compact_anchor_bytes,
            tiles_.size()*sizeof(WorkTile),
            static_cast<std::size_t>(partition_input_bytes),inertia_bytes,
            dedicated_workspace_bytes};
        const std::array<std::size_t,count> elements{
            bodies.size(),compact_joint_rows?joint_source_count:logical_joint_rows,
            descriptor_capacity,partition_count,
            ordinal_capacity,task_capacity,materialized_normal_rows,friction_count,
            patches.size(),manager_count,contact_order.size(),
            authored_pcm?pcm_stream.preps.size():prep_count,integration.size(),compact_anchor_count,
            tiles_.size(),device_partitions?1u:0u,bodies.size(),0u};
        const std::array<const void*,count> sources{
            bodies.data(),rows.data(),
            device_partitions?nullptr:descriptors.data(),
            device_partitions?nullptr:partition_ends.data(),
            body_ordinals.data(),tasks.data(),nullptr,nullptr,
            patches.dense.data(),
            manifolds.dense.data(),contact_order.data(),
            contact_prep.data(),nullptr,nullptr,tiles_.data(),
            nullptr,nullptr,nullptr};
        // Both full contact and friction solver rows live on device.
        // Sc returns normal impulses and compact per-anchor friction;
        // standalone conformance may return complete tangent/force rows.
        constexpr std::array<std::size_t,6> output_inputs{
            0u,5u,6u,7u,8u,12u};
        if(device_anchor_publication && anchor_impulses.has_host_rows())
            throw std::logic_error("Resident Dy anchors require device publication");
        last_schedule_.device_anchor_publication=device_anchor_publication;
        const std::size_t patch_report_stride=device_anchor_publication?12u:
            device_admission?8u:4u;
        const std::array<std::size_t,6> output_strides{
            device_unconstrained_preparation?52u:48u,
            4u,4u,compact_friction?anchor_result_stride:16u,patch_report_stride,32u};
        static_assert(offsetof(native::GpuDyJointRow,applied_force)==60u &&
                      offsetof(native::GpuDyDistanceTask,error)==32u &&
                      offsetof(native::GpuDyContactPoint,applied_force)==52u &&
                      offsetof(native::GpuDyFrictionRow,applied_force)==48u &&
                      offsetof(native::GpuDyContactPatch,broken)==12u);
        const auto patch_report_count=edge_contact_admission
            ?pcm_stream.preps.size()+patches.dense.size():patches.size();
        std::array<std::size_t,6> result_offsets{};
        std::size_t output_bytes=0u;
        for(std::size_t i=0;i<output_inputs.size();++i) {
            const auto n=source_indexed_integration && (i==0u || i==5u)
                ?compact_result_rows:i==0u && device_unconstrained_preparation
                ?integration.size():i==1u && device_admission
                ?0u:i==2u?contact_forces.size():i==3u && compact_friction
                    ?anchor_impulses.size():i==4u?patch_report_count:elements[output_inputs[i]];
            if(n>(std::numeric_limits<std::uint32_t>::max()-output_bytes)/
                output_strides[i])
                throw std::overflow_error("Source Dy writeback exceeds 32-bit view ABI");
            result_offsets[i]=output_bytes;
            output_bytes+=n*output_strides[i];
        }
        const std::size_t free_velocity_bytes=
            device_unconstrained_preparation?free_bodies*24u:0u;
        const auto pose_result_bytes=output_bytes-result_offsets[5];
        const auto body_result_bytes=result_offsets[1]-result_offsets[0];
        last_schedule_.body_result_bytes=body_result_bytes+pose_result_bytes;
        last_schedule_.omitted_inactive_result_bytes=source_indexed_integration
            ?(integration.size()-compact_result_rows)*84u:0u;
        const std::size_t device_header_offset=output_bytes;
        if(device_admission) {
            if(output_bytes>std::numeric_limits<std::uint32_t>::max()-16u)
                throw std::overflow_error("Resident Sc admission report exceeds view");
            output_bytes+=16u;
        }
        if(resident_wide) {
            constexpr auto schedule_bytes=2u*sizeof(std::uint32_t);
            if(output_bytes>std::numeric_limits<std::uint32_t>::max()-schedule_bytes)
                throw std::overflow_error("Resident Dy schedule output exceeds view");
            output_bytes+=schedule_bytes;
        }
        // Only awake sleep candidates can emit a new deactivation. The
        // event reservation precedes its initialized report in the result tail.
        const auto motion_event_offset=output_bytes;
        std::size_t motion_report_offset=0u;
        if(mapped_motion && conditional_motion_count_) {
            constexpr auto header_bytes=sizeof(SourceDyMotionReportNative);
            if(output_bytes>std::numeric_limits<std::uint32_t>::max()-header_bytes ||
               awake_sleep_candidate_count_>
                   (std::numeric_limits<std::uint32_t>::max()-output_bytes-header_bytes)/
                       sizeof(std::uint32_t))
                throw std::overflow_error("Dy motion report exceeds view");
            motion_report_offset=output_bytes+
                awake_sleep_candidate_count_*sizeof(std::uint32_t);
            output_bytes=motion_report_offset+header_bytes;
        }
        last_schedule_.motion_report_readback_bytes=output_bytes-motion_event_offset;
        // Source-indexed integration publishes by numerical address;
        // only remapped or diagnostic consumers need the ordinal list.
        const bool readback_body_ordinals=device_admission &&
            (!source_indexed_integration || readback_device_task_records);
        const std::size_t device_error_offset=output_bytes;
        const std::size_t readback_bytes=output_bytes+(device_admission?8u:0u);
        const std::size_t wide_task_header_bytes=resident_wide?8u:0u;
        const auto wide_task_capacity=resident_wide
            ?wide_bounds.nodes/native::gpu_dy_wide_task_threshold:0u;
        const auto wide_task_list_bytes=std::size_t(wide_task_capacity)*sizeof(std::uint32_t);
        last_schedule_.resident_wide_task_list_bytes=wide_task_list_bytes;
        const std::size_t device_task_offset=readback_bytes;
        const std::size_t device_task_bytes=
            device_admission && readback_device_task_records
                ?task_bytes:0u;
        const std::size_t host_result_bytes=device_task_offset+device_task_bytes;
        if(device_admission &&
           (host_result_bytes<device_task_offset ||
            host_result_bytes>std::numeric_limits<std::uint32_t>::max() ||
            (readback_body_ordinals && ordinal_bytes>
                std::numeric_limits<std::uint32_t>::max()-host_result_bytes)))
            throw std::overflow_error(
                "Resident Sc Dy scheduling result exceeds address space");
        last_schedule_.device_task_readback_bytes=device_task_bytes;
        last_schedule_.device_epoch_error_readback_bytes=
            device_admission?8u:0u;
        last_schedule_.device_contact_admission_readback_bytes=
            compact_contact_admission
                ?device_admission->layout.body_admissions-
                    device_admission->layout.contact_admissions+
                    (device_admission->contact_manager_capacity!=0u?sizeof(std::uint32_t):0u):0u;
        last_schedule_.device_body_admission_readback_bytes=
            compact_contact_admission
                ?((std::size_t(device_admission->layout.node_count)+31u)/32u)*
                    sizeof(std::uint32_t):0u;
        last_schedule_.free_velocity_readback_bytes=free_velocity_bytes;
        last_schedule_.sleep_readback_bytes=
            device_unconstrained_preparation
                ?active_integration_count*28u:0u;
        // Both writable contact and friction arenas follow all source
        // inputs. The existing GPU preparation owns the complete rows.
        // Device coloring owns its workspace and sorted descriptors.
        // Place those ranges after the upload cutoff; compact anchors
        // must remain adjacent to contact rows.
        // Resident Sc tasks and body ordinals are GPU copy destinations,
        // not CPU packet inputs. Keep them beyond the host upload cutoff,
        // alongside Dy's other device-written numerical ranges.
        const std::array<std::size_t,count-2u> source_order=device_admission
            ? std::array<std::size_t,count-2u>{
                1u,8u,9u,10u,12u,14u,15u,11u,13u,6u,7u,0u,2u,3u,4u,5u}
            : device_initial_bodies
                ? std::array<std::size_t,count-2u>{
                1u,5u,8u,4u,9u,10u,12u,14u,15u,11u,13u,6u,7u,0u,2u,3u}
            : device_partitions
                ? std::array<std::size_t,count-2u>{
                    0u,1u,5u,8u,4u,9u,10u,12u,14u,15u,11u,13u,6u,7u,2u,3u}
                : std::array<std::size_t,count-2u>{
                    0u,1u,5u,8u,2u,3u,4u,9u,10u,12u,14u,15u,11u,13u,6u,7u};
        std::array<std::size_t,count> order{};
        std::size_t order_count=0u;
        for(const auto slot:source_order) {
            if(device_manager_sources && (slot==8u || slot==9u))continue;
            if(!device_generated_inertia && slot==13u)
                order[order_count++]=16u;
            if(slot!=1u || !compact_joint_rows)
                order[order_count++]=slot;
            if(device_manager_sources && slot==7u) {
                order[order_count++]=8u;
                order[order_count++]=9u;
            }
        }
        if(device_generated_inertia)order[order_count++]=16u;
        order[order_count++]=17u;
        if(compact_joint_rows)order[order_count++]=1u;
        if(order_count!=count)
            throw std::logic_error("Source Dy arena placement omitted a view");
        last_schedule_.device_generated_bytes=device_partitions
            ? bytes[2]+bytes[3]+
                (device_admission
                    ?ordinal_bytes+task_bytes:0u):0u;
        std::array<std::size_t,count> offsets{};
        // Solver output precedes transient inputs and device working rows.
        // EdgeIndex-keyed anchor history occupies its own resident allocation.
        // Internal raw-buffer tables need only 16-byte alignment.
        constexpr std::size_t table_alignment=16u;
        const auto align_table=[](std::size_t bytes) {
            return (bytes+table_alignment-1u)&~(table_alignment-1u);
        };
        // Motion counters and epoch errors share the input upload prefix.
        const std::size_t upload_begin=motion_report_offset?motion_report_offset:
            device_admission?device_error_offset:align_table(output_bytes);
        std::size_t total=align_table(readback_bytes+wide_task_header_bytes);
        std::size_t padding_bytes=total-readback_bytes-wide_task_header_bytes;
        std::size_t color_alias_offset=0u;
        for(const auto i:order) {
            if((i==14u || i==15u || i==17u) && !bytes[i])continue;
            if(i==16u && local_world_inertia)continue;
            if((local_solver_bodies && i==0u) ||
               (!needs_colors && (i==2u || i==3u)))continue;
            if(i==1u && compact_joint_rows && !bytes[i])continue;
            const auto prefix=i==12u?7u*sizeof(std::uint32_t):0u;
            const auto view_bytes=std::max<std::size_t>(bytes[i],4u)+prefix;
            if(total>std::numeric_limits<std::uint32_t>::max()-table_alignment ||
               view_bytes>std::numeric_limits<std::uint32_t>::max()-total)
                throw std::overflow_error("Source Dy solver arena too large");
            offsets[i]=total+prefix;
            // Anchor input ends exactly at the writable contact arena.
            // GPU-only PCM can omit that trailing region while retaining
            // one contiguous source upload and the original dispatch.
            const auto next=i==13u?total+view_bytes:
                align_table(total+view_bytes);
            padding_bytes+=next-total-bytes[i]-prefix;
            total=next;
            if(i==7u && color_alias_bytes) {
                color_alias_offset=align_table(offsets[6]);
                if(color_alias_offset>total ||
                   color_alias_bytes>std::numeric_limits<std::uint32_t>::max()-
                       color_alias_offset-table_alignment)
                    throw std::overflow_error("Dy aliased color workspace exceeds arena");
                last_schedule_.aliased_partition_scratch_bytes=
                    std::min(color_alias_bytes,total-color_alias_offset);
                const auto alias_end=color_alias_offset+color_alias_bytes;
                if(alias_end>total) {
                    total=align_table(alias_end);
                    padding_bytes+=total-alias_end;
                }
            }
        }
        narrow(total);
        const auto partition_output_offset=total;
        if(partition_output_count_>
           (std::numeric_limits<std::uint32_t>::max()-total)/sizeof(WorkTile))
            throw std::overflow_error("Device Dy partition tiles exceed arena");
        total+=partition_output_count_*sizeof(WorkTile);
        const auto mode_output_offset=total;
        if(resident_wide) {
            // Per task: current mode, retained descriptor/body ranges,
            // and the exact end of the conflict partition stream.
            constexpr std::size_t schedule_stride=24u;
            if(total>std::numeric_limits<std::uint32_t>::max() ||
               task_capacity>(std::numeric_limits<std::uint32_t>::max()-total)/
                    schedule_stride)
                throw std::overflow_error("Resident Dy task schedule exceeds arena");
            total+=task_capacity*schedule_stride;
            if(wide_task_list_bytes>std::numeric_limits<std::uint32_t>::max()-total)
                throw std::overflow_error("Resident Dy wide task list exceeds arena");
            total+=wide_task_list_bytes;
        }
        narrow(total);
        if(total>max_view_ || total>std::numeric_limits<std::uint32_t>::max())
            throw std::overflow_error("Source Dy numerical arena exceeds address space");
        const auto arena_bytes=total;
        last_schedule_.numerical_arena_bytes=arena_bytes;
        last_schedule_.numerical_arena_padding_bytes=padding_bytes;
        // The contact shader addresses anchors backward from contactBias.
        // Host staging stops at the writable contact arena.
        const auto input_end=offsets[6];
        last_schedule_.omitted_partition_scratch_bytes=
            static_cast<std::size_t>(partition_workspace_bytes);
        const std::size_t uploaded_bytes=input_end-upload_begin;
        const bool contract_input=input_working_set_.should_contract(
            uploaded_bytes,input_upload_capacity_);
        if(uploaded_bytes>input_upload_capacity_ || contract_input ||
           (input_upload_buffer_ && stream_.buffer_in_use(input_upload_buffer_))) {
            const auto capacity=contract_input?uploaded_bytes:
                uploaded_bytes>input_upload_capacity_
                    ?std::max(uploaded_bytes,std::min(input_upload_capacity_*2u,
                        std::size_t(std::numeric_limits<std::uint32_t>::max())))
                    :input_upload_capacity_;
            const auto replacement=context_.create_buffer(
                capacity,compute::MemoryPlacement::Upload);
            try {
                if(input_upload_buffer_)stream_.retire_root(input_upload_buffer_);
            }catch(...) {
                context_.retire_buffer(replacement);
                throw;
            }
            input_upload_buffer_=replacement;
            input_upload_capacity_=capacity;
            input_working_set_.reset();
        }
        struct InputMap {
            compute::Context& context;
            compute::BufferId buffer;
            std::uint8_t* data;
            ~InputMap() { if(data)context.unmap_buffer(buffer); }
            void close() { context.unmap_buffer(buffer); data=nullptr; }
        } input_map{context_,input_upload_buffer_,static_cast<std::uint8_t*>(
            context_.map_buffer(input_upload_buffer_,compute::HostMapAccess::Write))};
        // Packet writers initialize live inputs; alignment gaps and
        // zero-extent views have no numerical reader.
        const auto write_input=[&](std::size_t offset,const void* data,
                                   std::size_t size) {
            if(!size)return;
            if(offset<upload_begin || offset>input_end || size>input_end-offset)
                throw std::out_of_range("Dy host input has no upload span");
            std::memcpy(input_map.data+(offset-upload_begin),data,size);
        };
        // Pack only host-owned anchors directly into the mapped input.
        // Their backward offsets address the adjacent contact-row arena.
        std::size_t anchor_cursor=0u;
        last_schedule_.host_anchor_input_patches=host_anchor_inputs_.size();
        for(const auto& input:host_anchor_inputs_) {
            const auto patch=patches[input.patch];
            const auto distance=narrow(
                (compact_anchor_count-anchor_cursor)*anchor_stride);
            const auto first=patch.row_offset/2u;
            if(first<contact_sources.prefix_count)
                throw std::logic_error("Host anchors cannot occupy a resident PCM window");
            write_input(offsets[13]+anchor_cursor*anchor_stride,
                        anchors.data()+(first-contact_sources.prefix_count),
                        patch.anchor_count*anchor_stride);
            anchor_cursor+=patch.anchor_count;
            if(input.prep!=invalid)
                packed_[input.prep].cpu_gu_offset=distance;
            else patches.set_reserved(input.patch,distance);
        }
        if(anchor_cursor!=compact_anchor_count)
            throw std::logic_error("Dy compact anchor packing disagrees with allocation");
        for(std::size_t i=0;i<count;++i)
            if(i!=6u && i!=7u && i!=8u && i!=11u && i!=12u &&
               i!=13u && i!=15u && i!=16u && i!=17u && bytes[i] &&
               (!compact_joint_rows || i!=1u) &&
               (!device_initial_bodies || i!=0u) &&
               (!device_partitions || (i!=2u && i!=3u)) &&
               (!device_admission || (i!=4u && i!=5u)) &&
               (!device_manager_sources || i!=9u) &&
               (i!=4u || !body_ordinals.generated()))
                write_input(offsets[i],sources[i],bytes[i]);
        if(!device_admission && body_ordinals.generated() && ordinal_bytes) {
            const auto offset=offsets[4];
            if(offset<upload_begin || offset>input_end || ordinal_bytes>input_end-offset)
                throw std::out_of_range("Dy task ordinals have no upload span");
            auto* target=input_map.data+(offset-upload_begin);
            for(std::size_t i=0u;i<body_ordinals.size();++i) {
                const auto ordinal=body_ordinals[i];
                std::memcpy(target+i*sizeof(ordinal),&ordinal,sizeof(ordinal));
            }
        }
        if(device_manager_sources) {
            const auto seed_base=offsets[11]+patch_seed_begin;
            if(!direct_pcm_patches)for(std::size_t i=0u;i<pcm_source_count;++i) {
                const auto patch=patches[i];
                if(patch.contact_count>4u || patch.anchor_count>2u ||
                   patch.order_offset!=0u)
                    throw std::logic_error("Resident PCM patch has invalid source extent");
                const SourceDyExplicitPcmPatchNative seed{
                    patch.row_offset,{patch.contact_count|(patch.anchor_count<<8u),
                    patch.broken,patch.static_friction,patch.dynamic_friction,patch.reserved}};
                write_input(seed_base+i*sizeof(seed),&seed,sizeof(seed));
            }
            if(gu_patch_seed_bytes)
                write_input(seed_base+inline_pcm_patch_bytes,
                            patches.dense.data()+(direct_pcm_patches?0u:pcm_source_count),
                            gu_patch_seed_bytes);
            write_input(offsets[11]+friction_map_begin,friction_row_map_.data(),
                        device_friction_map_bytes);
        }else {
            write_input(offsets[8],patches.dense.data(),patches.size_bytes());
            if(!friction_row_map_.empty()) {
                write_input(offsets[8]+patches.size_bytes(),friction_row_map_.data(),
                            last_schedule_.friction_row_map_bytes);
                for(std::size_t i=0u;i<patches.size();++i) {
                    const auto flags=patches[i].broken|0x02000000u;
                    write_input(offsets[8]+i*sizeof(native::GpuDyContactPatch)+
                                offsetof(native::GpuDyContactPatch,broken),&flags,sizeof(flags));
                }
            }
        }
        // Source order is independent of the physical normal row base.
        last_schedule_.cpu_gu_manager_fixups=device_manager_sources
            ?0u:cpu_gu_managers_.size();
        if(!device_manager_sources)for(const auto i:cpu_gu_managers_) {
            const auto source=manifolds[i].order_offset;
            write_input(offsets[9]+std::size_t(i)*sizeof(native::GpuDyContactManifold)+
                        offsetof(native::GpuDyContactManifold,source_order_offset),
                        &source,sizeof(source));
        }
        std::size_t local_normal_cursor=0u,physical_normal_row=0u;
        if(!local_normal_managers_.empty())
        for(std::size_t i=0u;i<manifolds.size();++i) {
            const auto& manager=manifolds[i];
            if(!manager.patch_count)continue;
            const bool pcm=packed_.at(manager.prep_index).pcm_edge()!=invalid;
            const auto address=offsets[9]+i*sizeof(native::GpuDyContactManifold);
            const bool local=local_normal_cursor<local_normal_managers_.size() &&
                local_normal_managers_[local_normal_cursor]==i;
            const auto count=pcm?patches[manager.patch_offset].contact_count:
                manager.contact_count;
            constexpr std::uint32_t local_normal_row=0xfffffffeu;
            const auto row=local?local_normal_row:narrow(physical_normal_row);
            if(local)++local_normal_cursor;
            else physical_normal_row+=count;
            write_input(address+offsetof(native::GpuDyContactManifold,order_offset),
                        &row,sizeof(row));
        }
        if(local_normal_cursor!=local_normal_managers_.size() ||
           (!local_normal_managers_.empty() && physical_normal_row!=materialized_normal_rows))
            throw std::logic_error("Packed Dy normal ownership disagrees with allocation");
        if(prep_bytes) {
            write_input(offsets[11],contact_frame.data(),sizeof(contact_frame));
            const auto gu_begin=narrow(prep_bytes);
            write_input(offsets[11]+sizeof(contact_frame),&gu_begin,sizeof(gu_begin));
            const std::array<std::uint32_t,5> source_views{
                device_manager_sources?narrow(manager_seed_begin):0u,
                device_manager_sources?narrow(patch_seed_begin):0u,
                device_friction_map_bytes?narrow(friction_map_begin):0u,
                device_manager_sources?narrow(pcm_source_count):0u,
                pcm_edge_capacity};
            write_input(offsets[11]+20u,source_views.data(),sizeof(source_views));
        }
        if(!cpu_gu.empty())
            write_input(offsets[11]+prep_bytes,
                        cpu_gu.data(),cpu_gu.size_bytes());
        if(!inline_bodies_.empty())
            write_input(offsets[11]+static_begin,
                        inline_bodies_.data(),inline_bodies_.size()*
                            sizeof(native::GpuDyContactPrepBody));
        last_schedule_.inline_contact_body_bytes=
            inline_bodies_.size()*sizeof(native::GpuDyContactPrepBody);
        if(device_partitions) {
            const auto n=descriptor_capacity;
            const auto workspace=bytes[17]?offsets[17]-offsets[15]:
                color_alias_bytes?color_alias_offset-offsets[15]:0u;
            const auto color_begin=source_descriptors && !device_admission
                ?partition_header_bytes:workspace;
            const auto raw_end=workspace+device_color_count*4u+
                raw_descriptor_count*16u;
            const auto body_state_begin=resident_wide
                ?color_alias_offset-offsets[15]:raw_end;
            const auto stage_list_begin=resident_wide
                ?raw_end:body_state_begin+color_body_count*12u;
            // Host tokens alias color slots. Raw descriptors precede
            // endpoint coloring state; resident tiles retain stage ends.
            const std::array<std::uint32_t,5> scratch_header{
                narrow(partition_header_bytes),narrow(color_begin),
                narrow(stage_list_begin),narrow(body_state_begin),
                tiles_.empty()?0u:narrow(offsets[14])};
            write_input(offsets[15],scratch_header.data(),
                        sizeof(scratch_header));
            if(source_descriptors) {
                // Sc's response tokens follow its body ordinals in the
                // same allocation; Dy writes only its own color scratch.
                const auto token_offset=device_admission
                    ?narrow(device_admission->layout.response_tokens-
                            device_admission->layout.body_order):0u;
                write_input(offsets[15]+20u,
                            &token_offset,sizeof(token_offset));
                if(device_admission) {
                    const auto task_offset=narrow(
                        device_admission->layout.tasks);
                    write_input(offsets[15]+24u,
                                &task_offset,sizeof(task_offset));
                    const auto extent_offset=narrow(
                        device_admission->layout.response_extents-
                        device_admission->layout.body_order);
                    write_input(offsets[15]+28u,
                                &extent_offset,sizeof(extent_offset));
                    const std::uint32_t retained_task_count=invalid;
                    write_input(offsets[15]+32u,
                                &retained_task_count,sizeof(retained_task_count));
                    const auto contact_prefix_offset=
                        device_admission->layout.device_contact_prefix
                        ?narrow(device_admission->layout.response_prefixes-
                                device_admission->layout.body_order):0u;
                    write_input(offsets[15]+44u,
                                &contact_prefix_offset,
                                sizeof(contact_prefix_offset));
                    const auto body_remap_offset=
                        device_admission->deferred_body_remap
                        ?narrow(device_admission->layout.body_remap-
                                device_admission->layout.body_order):0u;
                    write_input(offsets[15]+48u,
                                &body_remap_offset,
                                sizeof(body_remap_offset));
                    const auto joint_remap_offset=
                        device_admission->deferred_joint_remap
                        ?narrow(device_admission->layout.joint_remap-
                                device_admission->layout.body_order):0u;
                    write_input(offsets[15]+52u,
                                &joint_remap_offset,
                                sizeof(joint_remap_offset));
                    const auto joint_count=
                        device_admission->joint_source_count;
                    write_input(offsets[15]+56u,
                                &joint_count,sizeof(joint_count));
                    const auto counts=source_indexed_integration
                        ?narrow(device_admission->layout.counts):0u;
                    write_input(offsets[15]+60u,
                                &counts,sizeof(counts));
                    const std::array<std::uint32_t,2> epoch_errors{
                        0u,std::numeric_limits<std::uint32_t>::max()};
                    const std::array<std::uint32_t,2> error_and_response_order{
                        narrow(device_error_offset),
                        resolve_contact_admission
                            ?narrow(device_admission->layout.response_order-
                                    device_admission->layout.tasks):0u};
                    if(motion_report_offset) {
                        const SourceDyMotionReportNative report{
                            narrow(active_bodies),0u,invalid,narrow(awake_sleep_candidate_count_)};
                        write_input(motion_report_offset,&report,sizeof(report));
                    }
                    write_input(device_error_offset,
                                epoch_errors.data(),sizeof(epoch_errors));
                    if(resident_wide) {
                        const std::array<std::uint32_t,2> wide_header{
                            0u,narrow(wide_task_capacity)};
                        write_input(readback_bytes,wide_header.data(),sizeof(wide_header));
                    }
                    write_input(offsets[15]+36u,
                                error_and_response_order.data(),sizeof(error_and_response_order));
                }
                const auto table=offsets[15]+partition_header_bytes+
                    host_token_count*4u;
                const auto total=narrow(source_descriptor_full_count);
                if(table<offsets[15] ||
                   table-offsets[15]>bytes[15] ||
                   sizeof(total)+std::size_t(total)*
                       sizeof(native::GpuDyDistanceDescriptor)>
                       bytes[15]-(table-offsets[15]))
                    throw std::logic_error(
                        "Source Dy descriptor table exceeds scratch allocation");
                write_input(table,&total,sizeof(total));
                // Resident admission supplies its own tokens. Host-owned
                // tokens and full descriptors are written directly to transfer storage.
                if(!device_admission || total) {
                    std::size_t full_index=0u;
                    auto token_offset=offsets[15]+partition_header_bytes;
                    auto full_offset=table+sizeof(total);
                    for(const auto& desc:descriptors) {
                        std::uint32_t token;
                        if((desc.row_count&255u)==0u)
                            token=0xc0000000u|desc.index;
                        else if(compact_joint_rows)
                            token=0x80000000u|desc.index;
                        else {
                            token=narrow(full_index++);
                            write_input(full_offset,&desc,sizeof(desc));
                            full_offset+=sizeof(desc);
                        }
                        if(!device_admission) {
                            write_input(token_offset,&token,sizeof(token));
                            token_offset+=sizeof(token);
                        }
                    }
                    if(full_index!=total)
                        throw std::logic_error("Source Dy descriptor count changed during packing");
                }
            }else if(n)
                write_input(offsets[15]+partition_header_bytes,
                            descriptors.data(),descriptors.size_bytes());
        }
        if(!prepared_velocity_components_.empty())
            write_input(offsets[12]+packed_input_bytes,
                        prepared_velocity_components_.data(),velocity_bytes);
        if(!force_mod_components_.empty())
            write_input(offsets[12]+force_begin,
                        force_mod_components_.data(),force_bytes);
        if(!host_poses_.empty())
            write_input(offsets[12]+host_pose_begin,
                        host_poses_.data(),last_host_pose_upload_bytes_);
        if(upload_body_masses)
            for(std::size_t i=0;i<bodies.size();++i)
                write_input(offsets[12]+mass_offset+i*4u,
                            &bodies[i].inverse_mass,sizeof(float));
        const auto allocation_bytes=arena_bytes+127u;
        const auto resize_source=[&](auto& buffer,FrameWorkingSet& working_set,
                std::size_t bytes,std::size_t retained) {
            if(!bytes)return;
            if(bytes>max_view_ || bytes>std::numeric_limits<std::uint32_t>::max()-127u)
                throw std::overflow_error("Dy numerical source exceeds device view");
            const auto previous=buffer.getSize();
            const auto required=bytes+127u;
            const bool contract=working_set.should_contract(required,previous);
            if(contract)buffer.resizeCopyPrefixAsync(required,retained,stream_,PX_FL);
            else buffer.allocateCopyPrefixAsync(required,retained,stream_,PX_FL);
            if(contract || buffer.getSize()!=previous)working_set.reset();
        };
        resize_source(integration_records_,integration_device_working_set_,integration_record_bytes,
            host_retained_integration_count*integration_stride);
        resize_source(actor_numerical_sources_,actor_numerical_device_working_set_,actor_numerical_extent,
            prior_actor_numerical?prior_actor_numerical_count*actor_numerical_stride:0u);
        const auto previous_capacity=arena_.getSize();
        const bool contract_arena=arena_working_set_.should_contract(
            allocation_bytes,previous_capacity);
        if(contract_arena) {
            arena_.resizeCopyPrefixAsync(allocation_bytes,0u,stream_,PX_FL);
            arena_working_set_.reset();
        }else {
            arena_.allocateCopyPrefixAsync(allocation_bytes,0u,stream_,PX_FL);
            if(arena_.getSize()!=previous_capacity)arena_working_set_.reset();
        }
        const bool arena_replaced=contract_arena || arena_.getSize()!=previous_capacity;
        const auto arena_address=arena_.getDevicePtr();
        for(auto& span:actor_numerical_uploads_)
            span.destination+=actor_numerical_sources_.getDevicePtr();
        for(auto& span:integration_record_uploads_)
            span.destination+=integration_records_.getDevicePtr();
        last_schedule_.numerical_arena_capacity=arena_.getSize();
        last_schedule_.friction_history_bytes=history_bytes;
        if(history_bytes>max_view_)
            throw std::overflow_error("Dy friction history exceeds device view");
        if(history_bytes && history_bytes+127u>friction_history_.getSize()) {
            const auto retained_bytes=friction_history_live_slots_*source_dy_friction_history_stride;
            const auto old_capacity=friction_history_.getSize();
            const auto limit=std::min<std::size_t>(max_view_,
                std::numeric_limits<std::uint32_t>::max()-127u)+127u;
            const auto grown=old_capacity>limit/2u?limit:old_capacity*2u;
            previous_friction_history_.allocate(std::max(history_bytes+127u,grown),PX_FL);
            try {
                if(retained_bytes)
                    stream_.queue_device_copy(previous_friction_history_.getDevicePtr(),
                        friction_history_.getDevicePtr(),retained_bytes);
            } catch (...) {
                previous_friction_history_.deallocate();
                throw;
            }
            physx::PxgCudaBuffer::swapBuffer(friction_history_,previous_friction_history_);
            history_relocation_pending_=true;
            last_schedule_.friction_history_copy_bytes=retained_bytes;
        }
        last_schedule_.friction_history_capacity=friction_history_.getSize();
        friction_history_capacity_=next_history_capacity_;
        if(next_joint_capacity!=joint_source_capacity_ ||
           (joint_storage_bytes && joint_storage_bytes+127u>joint_sources_.getSize())) {
            resident_joint_admission_revision_=0u;
            joint_sources_.allocateCopyPrefixAsync(
                joint_storage_bytes+127u,
                joint_source_live_slots_*sizeof(native::GpuDyJointInput),
                stream_,PX_FL);
            joint_source_capacity_=next_joint_capacity;
        }
        const auto address=arena_address;
        const auto manager_offset=offsets[11]+manager_seed_begin;
        const bool immutable_pcm_managers=mapless_managers && gu_manager_view.empty();
        const std::array<std::uint64_t,4> manager_layout{
            address+manager_offset,manager_header_bytes+manager_seed_bytes,gu_base,
            manifolds.size()};
        // The implicit manager header ends the transient source packet.
        const bool retain_managers=immutable_pcm_managers &&
            (authored_pcm || reuse_retained_pcm) &&
            prior_actor_numerical && !arena_replaced &&
            manager_layout==prior_manager_seeds &&
            device_generated_inertia && compact_anchor_bytes==0u;
        std::size_t transfer_bytes=uploaded_bytes;
        if(retain_managers) {
            if(manager_offset<upload_begin ||
               manager_offset+manager_header_bytes+manager_seed_bytes>offsets[13] ||
               offsets[13]+4u!=input_end)
                throw std::logic_error("Retained Dy manager seeds do not end the input packet");
            transfer_bytes=manager_offset-upload_begin;
            last_schedule_.retained_manager_seed_bytes=manager_seed_bytes;
        }else if(device_manager_sources) {
            const std::array<std::uint32_t,4> header{
                narrow(gu_base)|(mapless_managers?0x80000000u:0u),
                narrow(gu_manager_view.size()),narrow(manifolds.size()),
                direct_manager_sources && !mapless_managers
                    ?narrow(manager_seed_view.size()):0u};
            write_input(manager_offset,header.data(),sizeof(header));
            write_input(manager_offset+manager_header_bytes,
                        manager_seed_view.data(),manager_seed_bytes);
            write_input(manager_offset+manager_header_bytes+manager_seed_bytes,
                        gu_manager_view.data(),gu_manager_bytes);
        }
        if(immutable_pcm_managers)resident_manager_seed_layout_=manager_layout;
        const auto packed_bytes=frame_packed_.size_bytes();
        contact_source_uploads_.clear();
        const auto stage_contact_table=[&](auto records,auto& storage,FrameWorkingSet& working_set,
                const std::array<std::uint64_t,2>& prior,auto& next,bool retainable,
                std::uint64_t revision,std::uint64_t base_revision,
                std::span<const std::uint32_t> dirty,std::size_t& upload_bytes) {
            if(records.empty())return;
            constexpr auto stride=sizeof(typename decltype(records)::element_type);
            const auto bytes=records.size_bytes();
            if(bytes>max_view_ || bytes>std::numeric_limits<std::uint32_t>::max()-127u)
                throw std::overflow_error("Dy contact source exceeds device view");
            const bool valid=retainable && prior_contact_tables && prior[0]!=0u &&
                (prior[0]==revision || prior[0]==base_revision);
            const auto retained=valid?std::min<std::size_t>(prior[1],records.size()):0u;
            const auto required=bytes+127u,previous=storage.getSize();
            const bool contract=working_set.should_contract(required,previous);
            if(contract)storage.resizeCopyPrefixAsync(required,retained*stride,stream_,PX_FL);
            else storage.allocateCopyPrefixAsync(required,retained*stride,stream_,PX_FL);
            if(contract || storage.getSize()!=previous) {
                working_set.reset();
                last_schedule_.contact_source_copy_bytes+=retained*stride;
            }
            const auto add=[&](std::size_t first,std::size_t end) {
                if(first==end)return;
                const auto size=(end-first)*stride;
                contact_source_uploads_.push_back({storage.getDevicePtr()+first*stride,
                    records.data()+first,size});
                upload_bytes+=size;
            };
            if(!valid)add(0u,records.size());
            else {
                std::size_t first=0u,end=0u;
                const auto merge=[&](std::size_t begin,std::size_t last) {
                    if(begin==last)return;
                    if(begin==end && first!=end)end=last;
                    else {add(first,end);first=begin;end=last;}
                };
                if(prior[0]!=revision)for(const auto slot:dirty) {
                    if(slot>=records.size())throw std::logic_error("Invalid dirty contact slot");
                    if(slot>=retained)break;
                    merge(slot,std::size_t(slot)+1u);
                }
                merge(retained,records.size());
                add(first,end);
            }
            if(retainable)next={revision,records.size()};
        };
        stage_contact_table(frame_packed_,contact_prep_sources_,contact_prep_device_working_set_,
            prior_pcm_prep_storage,
            resident_pcm_prep_storage_,authored_pcm,pcm_stream.prep_revision,pcm_stream.prep_base_revision,
            pcm_stream.dirty_preps,last_schedule_.contact_prep_upload_bytes);
        stage_contact_table(frame_materials,contact_material_sources_,contact_material_device_working_set_,
            prior_pcm_material_storage,
            resident_pcm_material_storage_,authored_pcm,pcm_stream.material_revision,pcm_stream.material_base_revision,
            pcm_stream.dirty_materials,last_schedule_.contact_material_upload_bytes);
        last_schedule_.retained_contact_prep_bytes=packed_bytes-last_schedule_.contact_prep_upload_bytes;
        last_schedule_.retained_contact_material_bytes=material_bytes-last_schedule_.contact_material_upload_bytes;
        last_schedule_.contact_source_upload_spans=contact_source_uploads_.size();
        if(direct_pcm_patches) {
            stage_contact_table(std::span<const SourceDyPcmPatchSeedNative>{pcm_patches.seeds},
                pcm_patch_sources_,pcm_patch_device_working_set_,prior_patch_seeds,
                resident_patch_seed_layout_,authored_pcm && pcm_patches.sequence!=0u,
                pcm_patches.sequence,pcm_patches.sequence?pcm_patches.sequence-1u:0u,
                pcm_patches.dirty_slots,last_schedule_.pcm_patch_seed_upload_bytes);
            last_schedule_.retained_patch_seed_bytes=
                pcm_patch_seed_bytes-last_schedule_.pcm_patch_seed_upload_bytes;
        }
        last_schedule_.contact_prep_storage_capacity=contact_prep_sources_.getSize();
        last_schedule_.contact_material_storage_capacity=contact_material_sources_.getSize();
        last_schedule_.mapped_input_bytes=transfer_bytes;
        if(partition_dispatch_count_ &&
           ((device_admission && !resident_wide) ||
            partition_dispatch_count_>max_view_/16u ||
            partition_dispatch_count_>std::numeric_limits<std::uint32_t>::max()/16u))
            throw std::out_of_range("Device Dy partition dispatch extent exceeds view");
        const bool partition_dispatch_replaced=
            update_partition_dispatch_storage(partition_dispatch_count_*16u);
        if(resident_wide) {
            // Retained endpoints, scatter positions, partition ends
            // and tiles occupy device-only ranges of this exact layout.
            const std::array<std::uint64_t,16> layout{
                address,offsets[15],offsets[17],offsets[2],offsets[3],offsets[14],
                partition_output_offset,mode_output_offset,task_capacity,
                descriptor_capacity,bodies.size(),wide_bounds.nodes,
                wide_bounds.stages,partition_output_count_,
                partition_dispatch_count_,total};
            const bool reuse=prior_schedule && !partition_dispatch_replaced &&
                layout==resident_schedule_layout_ && partition_dispatch_buffer_ &&
                partition_dispatch_count_<=partition_dispatch_capacity_/16u;
            resident_schedule_layout_=layout;
            last_schedule_.resident_schedule_reuse_candidate=reuse;
            const auto retained_task_count=reuse?narrow(prior_tasks):invalid;
            write_input(offsets[15]+32u,
                        &retained_task_count,sizeof(retained_task_count));
        }
        // Adjacent Sc constraint slot edits share one DMA into the
        // resident Dy allocation, not the transient solver-row upload.
        joint_source_uploads_.clear();
        for(std::size_t i=0u;i<joint_source_late_upload_slots_.size();) {
            const auto first=joint_source_late_upload_slots_[i];
            auto last=first+1u;
            ++i;
            while(i<joint_source_late_upload_slots_.size() &&
                  joint_source_late_upload_slots_[i]==last) {
                ++last;
                ++i;
            }
            joint_source_uploads_.push_back({
                joint_sources_.getDevicePtr()+std::size_t(first)*
                    sizeof(native::GpuDyJointInput),
                joint_source_host_.data()+first,
                std::size_t(last-first)*sizeof(native::GpuDyJointInput)});
            last_schedule_.device_joint_metadata_upload_bytes+=
                std::size_t(last-first)*sizeof(native::GpuDyJointInput);
        }
        last_schedule_.device_joint_metadata_upload_spans+=
            joint_source_uploads_.size();
        std::array<std::uint32_t,32> params{};
        for(std::size_t i=0;i<11u;++i)
            params[i<6u?6u+i:17u+i-6u]=narrow(elements[i]);
        params[30]=narrow(elements[11]);
        for(std::size_t i=0;i<5u;++i)
            params[22u+i]=narrow(result_offsets[i]);
        if(convex_vertex_count && !convex_shaders_)
            throw std::logic_error(
                "Cooked convex Dy integration requires the hull-capable solver shaders");
        const bool convex=convex_vertex_count!=0u;
        compute::DispatchCommand dispatch{};
        std::uint32_t arena_bias=0u;
        dispatch.buffers.push_back(source_native_view(
            addresses_,arena_address,arena_bytes,alignment_,0u,
            compute::BufferAccess::ReadWrite,arena_bias,max_view_));
        params[28]=arena_bias;
        // A Dy-only scene has no PCM contact buffer. Its source rows
        // never index this slot; reuse the existing solver allocation.
        dispatch.buffers.push_back(source_native_view(
            addresses_,pcm_source_count?pcm_contacts:address,
            pcm_source_count?source_allocation_bytes(pcm_edge_capacity,84u):total,
            alignment_,1u,compute::BufferAccess::Read,
            params[31],max_view_));
        std::array<std::uint32_t,27> integration_header{
            0u,0u,0u,shape_capacity,narrow(ordinal_capacity),
            narrow(descriptor_capacity),narrow(task_capacity),
            device_partitions?narrow(std::size_t(params[28])+offsets[15]):
                (tiles_.empty()?0u:narrow(std::size_t(params[28])+offsets[14])),
            narrow(integration.size()),
            device_initial_bodies
                ? (device_world_motion?invalid
                    :narrow(std::size_t(params[28])+offsets[12]+mass_offset))
                :0u,
            local_world_inertia?invalid:
                (narrow(std::size_t(params[28])+offsets[16])|
                    (device_generated_inertia?1u:0u)),
            0u,0u,0u,0u,0u,std::bit_cast<std::uint32_t>(integration.frame_seconds()),0u,
            narrow(patch_report_stride)|(edge_contact_admission?0x80000000u:0u),
            0u,0u,narrow(friction_bytes),
            joint_admission_revision?narrow(logical_joint_rows):0u,0u,
            narrow(motion_report_offset),narrow(integration_graph_capacity_),
            narrow(patch_report_count)};
        const auto bind_shape=[&](CudaDeviceAddressMap::Address source,
                                  std::uint32_t stride,std::uint32_t slot,
                                  compute::BufferAccess access,
                                  std::uint32_t& bias) {
            return source_native_view(
                addresses_,has_shape_targets?source:address,
                has_shape_targets?source_allocation_bytes(shape_capacity,stride):total,
                alignment_,slot,access,bias,max_view_);
        };
        dispatch.buffers.push_back(bind_shape(
            shape_cache,32u,2u,compute::BufferAccess::ReadWrite,
            integration_header[0]));
        dispatch.buffers.push_back(bind_shape(
            shape_bounds,24u,3u,compute::BufferAccess::ReadWrite,
            integration_header[1]));
        dispatch.buffers.push_back(bind_shape(
            shape_geometry,64u,4u,compute::BufferAccess::Read,
            integration_header[2]));
        // Stable BodyIds index one actor-local and world-motion state pool.
        // The transient body stream carries only the per-actor byte offset.
        first_immovable_slot=std::min(first_immovable_slot,first_joint_kinematic_slot);
        immovable_slot_end=std::max(immovable_slot_end,joint_kinematic_slot_end);
        // Canonical joint identities retain actor-local access across frames.
        if(canonical_joints) {
            first_immovable_slot=std::min(first_immovable_slot,first_resident_joint_actor_);
            immovable_slot_end=std::max(immovable_slot_end,
                std::min(resident_joint_actor_end_,actor_local_live_slots_));
        }
        const auto actor_slot_end=std::max(needed_actor_slots,immovable_slot_end);
        last_schedule_.actor_view_bytes=actor_slot_end*sizeof(SourceDyActorLocalNative);
        last_schedule_.joint_view_bytes=compact_joint_rows?joint_storage_bytes:0u;
        std::uint32_t actor_local_bias=0u;
        dispatch.buffers.push_back(source_native_view(
            addresses_,actor_slot_end
                ?actor_locals_.getDevicePtr():address,
            actor_slot_end
                ?actor_slot_end*sizeof(SourceDyActorLocalNative):total,
            alignment_,5u,compute::BufferAccess::Read,
            actor_local_bias,max_view_));
        if(actor_slot_end && std::uint64_t(actor_local_bias)+
            last_schedule_.actor_view_bytes>std::numeric_limits<std::uint32_t>::max())
            throw std::overflow_error("Dy actor-local view exceeds address space");
        // Hull integration has a reserved slot in every Dy pipeline layout.
        dispatch.buffers.push_back(source_native_view(
            addresses_,convex_vertex_count?convex_vertices:address,
            convex_vertex_count?source_allocation_bytes(convex_vertex_count,12u):total,
            alignment_,6u,compute::BufferAccess::Read,
            params[27],max_view_));
        // All Sc admission views share one device allocation. Dy writes
        // only transient task fields; Sc owns the input identities.
        std::uint32_t resident_ordinal_bias=0u;
        std::uint32_t resident_task_bias=0u;
        dispatch.buffers.push_back(source_native_view(
            addresses_,device_admission
                ?device_admission->work:address,
            device_admission?device_admission->layout.bytes:total,
            alignment_,7u,
            compute::BufferAccess::ReadWrite,
            resident_task_bias,max_view_));
        if(device_admission) {
            const auto base=std::size_t(resident_task_bias);
            resident_ordinal_bias=narrow(
                base+device_admission->layout.body_order);
            resident_task_bias=narrow(
                base+device_admission->layout.tasks);
            if(joint_admission_revision)
                integration_header[23]=narrow(base+device_admission->layout.admissions);
        }
        std::uint32_t joint_source_bias=0u;
        dispatch.buffers.push_back(source_native_view(
            addresses_,joint_slot_end
                ?joint_sources_.getDevicePtr():address,
            joint_slot_end
                ?last_schedule_.joint_view_bytes:total,
            alignment_,8u,
            compute::BufferAccess::Read,joint_source_bias,max_view_));
        std::uint32_t retained_bias=0u;
        if(retained_source_count) {
            const auto retained_view=source_native_view(
                addresses_,retained_source_address_,
                retained_source_count*sizeof(native::GpuDyRetainedFrictionCandidate),
                alignment_,9u,
                compute::BufferAccess::Read,retained_bias,max_view_);
            dispatch.buffers.push_back(retained_view);
        }else {
            std::uint32_t dummy_bias=0u;
            dispatch.buffers.push_back(source_native_view(
                addresses_,address,total,alignment_,
                9u,compute::BufferAccess::Read,
                dummy_bias,max_view_));
        }
        std::uint32_t history_bias=0u;
        const std::uint32_t history_slot=10u;
        dispatch.buffers.push_back(source_native_view(
            addresses_,history_bytes?friction_history_.getDevicePtr():address,
            history_bytes?history_bytes:total,alignment_,history_slot,
            compute::BufferAccess::ReadWrite,history_bias,max_view_));
        std::array<std::uint32_t,6> contact_source_biases{
            0u,0u,retained_bias,narrow(retained_source_count),0u,
            // The aligned admission base carries the preparation and token identity bits.
            resolve_contact_admission
                ?narrow(std::size_t(resident_task_bias)-device_admission->layout.tasks+
                    device_admission->layout.admissions)|(authored_pcm?1u:0u)|
                    (edge_contact_tokens?2u:0u):0u};
        dispatch.buffers.push_back(source_native_view(addresses_,
            packed_bytes?contact_prep_sources_.getDevicePtr():address,
            packed_bytes?packed_bytes:total,alignment_,11u,compute::BufferAccess::Read,
            contact_source_biases[0],max_view_));
        dispatch.buffers.push_back(source_native_view(addresses_,
            material_bytes?contact_material_sources_.getDevicePtr():address,
            material_bytes?material_bytes:total,alignment_,12u,compute::BufferAccess::Read,
            contact_source_biases[1],max_view_));
        dispatch.buffers.push_back(source_native_view(addresses_,
            direct_pcm_patches?pcm_patch_sources_.getDevicePtr():address,
            direct_pcm_patches?pcm_patch_seed_bytes:total,alignment_,13u,compute::BufferAccess::Read,
            contact_source_biases[4],max_view_));
        if(prep_bytes)write_input(offsets[11]+40u,contact_source_biases.data(),sizeof(contact_source_biases));
        const auto integration_base=std::size_t(params[28])+offsets[12];
        const auto velocity_base=integration_base+packed_input_bytes;
        const auto force_base=integration_base+force_begin;
        const auto pose_base=integration_base+host_pose_begin;
        dispatch.buffers.push_back(source_native_view(addresses_,
            integration_record_bytes?integration_records_.getDevicePtr():address,
            integration_record_bytes?integration_record_bytes:total,alignment_,14u,
            compute::BufferAccess::Read,integration_header[11],max_view_));
        dispatch.buffers.push_back(source_native_view(addresses_,
            actor_numerical_bytes?actor_numerical_sources_.getDevicePtr():address,
            actor_numerical_bytes?actor_numerical_bytes:total,alignment_,15u,
            compute::BufferAccess::Read,integration_header[17],max_view_));
        integration_header[12]=actor_local_bias;
        integration_header[13]=narrow(velocity_base);
        integration_header[14]=narrow(force_base);
        integration_header[15]=narrow(pose_base);
        if(!device_generated_inertia) {
            constexpr std::array<float,9> zero_inertia{};
            for(std::size_t i=0u;i<bodies.size();++i) {
                const auto source=integration.source(i);
                const bool host_inertia=!device_world_motion ||
                    ((source.active&1u) && !(source.active&32u));
                write_input(offsets[16]+i*9u*sizeof(float),
                            host_inertia?integration.authored(i,authored).sqrt_inverse_inertia:
                                         zero_inertia.data(),
                            9u*sizeof(float));
            }
        }
        // Canonical row addresses are device-owned; host-ordered sources retain their records.
        const auto joint_table_bias=compact_joint_rows
            ?narrow(std::size_t(joint_source_bias)+joint_table_begin):0u;
        const std::array<std::uint32_t,7> source_header{
            static_cast<std::uint32_t>(history_epoch_),
            static_cast<std::uint32_t>(history_epoch_>>32u),
            static_cast<std::uint32_t>(completed_history_epoch_),
            static_cast<std::uint32_t>(completed_history_epoch_>>32u),
            history_bias,joint_source_bias,joint_table_bias};
        write_input(offsets[12]-sizeof(source_header),
                    source_header.data(),sizeof(source_header));
        if(canonical_joints) {
            if(joint_admission_revision!=resident_joint_admission_revision_) {
                joint_row_address_init_.assign(joint_source_count+1u,invalid);
                joint_row_address_init_.back()=0u;
                joint_source_uploads_.push_back({
                    joint_sources_.getDevicePtr()+joint_table_begin,
                    joint_row_address_init_.data(),joint_admission_bytes});
                last_schedule_.joint_admission_upload_bytes=joint_admission_bytes;
            }
        }else if(compact_joint_rows) {
            auto records=joint_records;
            if(!local_joint_rows_.empty()) {
                relocated_joint_records_.assign(joint_records.begin(),joint_records.end());
                records=relocated_joint_records_;
                std::size_t local_cursor=0u,local_row_count=0u;
                for(std::size_t i=local_joint_rows_.front();i<joint_records.size();++i) {
                    const auto& joint=joint_records[i];
                    const auto count=joint.row_count&255u;
                    const bool local=local_cursor<local_joint_rows_.size() &&
                        local_joint_rows_[local_cursor]==i;
                    if(joint.row_offset<local_row_count)
                        throw std::logic_error("Packed Dy joint row extent disagrees with owner");
                    const auto row=local?invalid:narrow(joint.row_offset-local_row_count);
                    if(local) {
                        ++local_cursor;
                        local_row_count+=count;
                    }
                    relocated_joint_records_[i].row_offset=row;
                    ++last_schedule_.joint_source_relocations;
                }
                if(local_cursor!=local_joint_rows_.size() ||
                   local_row_count!=local_joint_row_count)
                    throw std::logic_error("Source Dy numerical row ownership disagrees with allocation");
            }
            joint_source_uploads_.push_back({
                joint_sources_.getDevicePtr()+joint_table_begin,
                records.data(),joint_table_bytes});
            last_schedule_.joint_admission_upload_bytes=joint_admission_bytes;
        }
        resident_joint_admission_revision_=joint_admission_revision;
        // Changed actor-local fields share contiguous source DMA spans.
        build_actor_local_uploads();
        for(const auto& upload:actor_local_uploads_)
            last_schedule_.actor_local_upload_bytes+=upload.bytes;
        last_schedule_.actor_local_upload_spans=actor_local_uploads_.size();
        if(sparse_candidate_bytes)
            write_input(offsets[12]+sparse_candidate_begin,
                        sparse_candidate_ordinals_.data(),sparse_candidate_bytes);
        write_input(offsets[12],
                    integration_header.data(),sizeof(integration_header));
        const auto previous_spans=stream_.submission_stats().upload_spans;
        const auto previous_batches=stream_.submission_stats().upload_batches;
        auto& uploads=stream_.upload_scratch();
        uploads.reserve(joint_source_uploads_.size()+actor_local_uploads_.size()+
                        integration_record_uploads_.size()+actor_numerical_uploads_.size()+
                        contact_source_uploads_.size());
        uploads.insert(uploads.end(),actor_numerical_uploads_.begin(),
                       actor_numerical_uploads_.end());
        uploads.insert(uploads.end(),joint_source_uploads_.begin(),
                       joint_source_uploads_.end());
        uploads.insert(uploads.end(),actor_local_uploads_.begin(),
                       actor_local_uploads_.end());
        uploads.insert(uploads.end(),integration_record_uploads_.begin(),
                       integration_record_uploads_.end());
        uploads.insert(uploads.end(),contact_source_uploads_.begin(),contact_source_uploads_.end());
        input_map.close();
        const auto target=addresses_.resolve(address+upload_begin,transfer_bytes);
        const compute::CopyCommand staged{input_upload_buffer_,0u,
            target.buffer,target.offset,transfer_bytes};
        stream_.queue_uploads(uploads,std::span(&staged,1u));
        actor_local_live_slots_=std::max(actor_local_live_slots_,needed_actor_slots);
        if(!joint_source_dirty_.empty())
            joint_source_live_slots_=std::max(joint_source_live_slots_,
                std::size_t(joint_source_dirty_.back())+1u);
        accept_staged_joint_updates();
        prewitness_joint_source_upload_bytes_=0u;
        prewitness_joint_source_upload_spans_=0u;
        discard_unconsumed_actor_sources();
        last_schedule_.device_upload_batches=
            stream_.submission_stats().upload_batches-previous_batches;
        last_upload_spans_=stream_.submission_stats().upload_spans-
                           previous_spans-joint_source_uploads_.size()-
                           actor_local_uploads_.size()-
                           integration_record_uploads_.size()-actor_numerical_uploads_.size()-
                           contact_source_uploads_.size();
        for(std::size_t i=0;i<11u;++i)
            params[i<6u?i:i+6u]=narrow(
                static_cast<std::size_t>(params[28])+offsets[i]);
        if(local_solver_bodies) {
            // Local solver state has no arena address; bit one selects lane preparation.
            params[0]=local_body_preparation?3u:1u;
        }
        if(compact_joint_rows) {
            // Bit zero selects generated joint rows.
            if(params[1]&1u)
                throw std::logic_error("Source Dy joint arena is not word aligned");
            params[1]|=1u;
        }
        if(device_admission) {
            params[4]=resident_ordinal_bias;
            params[5]=resident_task_bias;
        }
        params[29]=narrow(
            static_cast<std::size_t>(params[28])+offsets[11]);
        params[11]=narrow(
            static_cast<std::size_t>(params[28])+offsets[12]);
        const auto parameter_storage=std::make_shared<compute::DispatchParameterStorage>();
        const auto max_groups=context_.device_info().max_workgroup_count[0];
        const auto partition_output_bias=narrow(
            std::size_t(params[28])+partition_output_offset);
        const auto resident_mode_bias=resident_wide
            ?narrow(std::size_t(params[28])+mode_output_offset):params[23];
        if(resident_wide)params[23]=resident_mode_bias;
        const auto declare_phase_accesses=[&](compute::DispatchResources& declaration,
                                              Launch phase,bool packed,
                                              bool prepare_partition,bool independent_joint) {
            using A=compute::BufferAccess;
            auto& accesses=declaration.accesses;
            const bool fused=phase==Launch::Fused;
            const bool terminal=phase==Launch::PublishAndFreeBodies;
            const bool free=phase==Launch::FreeBodies || terminal;
            const bool integrates=packed || free || phase==Launch::Integrate ||
                                  phase==Launch::CompactIntegrate;
            const bool independent=phase==Launch::Independent;
            const bool contact_phase=!independent || !independent_joint;
            const bool joint_phase=!independent || independent_joint;
            const bool solves=fused || independent || phase==Launch::Partition;
            const bool snapshots=fused || independent || phase==Launch::Motion ||
                (phase==Launch::CompactPrepare && device_partitions && !device_initial_bodies);
            const bool prepares=packed || (independent && device_initial_bodies) ||
                phase==Launch::CompactPrepare || phase==Launch::Prepare || prepare_partition;
            const bool colors=phase==Launch::Color;
            const bool expands=source_descriptors && (colors || packed);
            const bool admits_extents=expands ||
                (!source_descriptors &&
                 (packed || phase==Launch::CompactPrepare || phase==Launch::Prepare));
            const bool initializes=(fused && packed && local_body_preparation) ||
                phase==Launch::InitializeBodies ||
                (phase==Launch::Color && device_initial_bodies && !resident_wide);
            const bool publishes=fused || phase==Launch::Independent ||
                phase==Launch::Color || phase==Launch::CompactPrepare ||
                phase==Launch::CompactIntegrate || phase==Launch::PublishErrors || terminal;
            const auto region=[&](std::uint32_t slot,std::size_t offset,
                                  std::size_t size,A access) {
                if(size)
                    accesses.push_back({slot,
                        {declaration.buffers[slot].accessed_extent().offset+offset,size},
                        access});
            };
            const auto arena_region=[&](std::size_t offset,std::size_t size,A access) {
                region(0u,offset,size,access);
            };
            const auto table=[&](std::size_t index,A access) {
                arena_region(offsets[index],bytes[index],access);
            };
            const auto binding=[&](std::uint32_t slot,A access) {
                accesses.push_back({slot,declaration.buffers[slot].accessed_extent(),access});
            };
            const std::uint32_t island_slot=7u;
            const auto sc_region=[&](std::size_t offset,std::size_t size,A access) {
                region(island_slot,offset,size,access);
            };
            const bool reads_ordinals=snapshots || (integrates && !free);
            const bool task_access=terminal ||
                (!free && phase!=Launch::InitializeBodies);
            const bool task_writes=task_access &&
                phase!=Launch::PublishErrors && !terminal;
            const auto integration_read_bytes=initializes || prepares || solves || integrates
                ?bytes[12]:integration_header_bytes;
            if(device_anchor_publication && prepares && contact_phase) {
                constexpr std::size_t allocator_offset=76u;
                arena_region(offsets[12]-7u*sizeof(std::uint32_t),
                    7u*sizeof(std::uint32_t)+allocator_offset,A::Read);
                arena_region(offsets[12]+allocator_offset,2u*sizeof(std::uint32_t),A::ReadWrite);
                arena_region(offsets[12]+allocator_offset+2u*sizeof(std::uint32_t),
                    integration_read_bytes-allocator_offset-2u*sizeof(std::uint32_t),A::Read);
            }else arena_region(offsets[12]-7u*sizeof(std::uint32_t),
                7u*sizeof(std::uint32_t)+integration_read_bytes,A::Read);
            if(integration_record_bytes)binding(14u,A::Read);
            if(actor_numerical_bytes)binding(15u,A::Read);
            const bool allocates_joint_rows=joint_admission_revision && prepares &&
                joint_phase && !packed && !independent;
            if(allocates_joint_rows)declaration.buffers[8].access=A::ReadWrite;
            if(compact_joint_rows && (colors || packed ||
               (joint_phase && (prepares || solves))))
                region(8u,joint_table_begin,
                    allocates_joint_rows?joint_admission_bytes:joint_table_bytes,
                    allocates_joint_rows?A::ReadWrite:A::Read);
            if(device_partitions) {
                if(colors)table(15u,A::ReadWrite);
                else
                    arena_region(offsets[15],
                        packed?bytes[15]:partition_header_bytes,A::Read);
            }
            if(device_admission) {
                if(publishes)
                    arena_region(device_error_offset,8u,A::ReadWrite);
                const auto& layout=device_admission->layout;
                sc_region(0u,sizeof(SourceScDeviceIslandHeader),A::Read);
                if(source_indexed_integration && (initializes || free)) {
                    sc_region(layout.roots,
                        std::size_t(layout.node_count)*sizeof(std::uint32_t),A::Read);
                    sc_region(layout.counts,
                        std::size_t(layout.node_count)*sizeof(SourceScDeviceIslandCount),A::Read);
                }
                if(task_access)
                    sc_region(layout.tasks,task_bytes,
                        task_writes?A::ReadWrite:A::Read);
                if(expands) {
                    const auto response_bytes=descriptor_capacity*sizeof(std::uint32_t);
                    if(resolve_contact_admission)
                        sc_region(layout.admissions,layout.tasks-layout.admissions,A::Read);
                    if(resolve_contact_admission)
                        sc_region(layout.response_order,response_bytes,A::Read);
                    sc_region(layout.response_tokens,response_bytes,A::Read);
                    sc_region(layout.response_extents,response_bytes,A::Read);
                    if(layout.device_contact_prefix)
                        sc_region(layout.response_prefixes,response_bytes*3u,A::Read);
                }
                if(canonical_joints && (expands || (joint_phase && prepares)) &&
                   !(expands && resolve_contact_admission))
                    sc_region(layout.admissions,joint_source_count*sizeof(SourceScDeviceIslandAdmission),A::Read);
                if(expands && device_admission->deferred_joint_remap)
                    sc_region(layout.joint_remap,
                        device_admission->joint_source_count*sizeof(std::uint32_t),
                        A::Read);
                if(initializes || reads_ordinals || colors) {
                    sc_region(layout.body_order,ordinal_bytes,A::Read);
                    if(device_admission->deferred_body_remap)
                        sc_region(layout.body_remap,
                                  std::size_t(layout.node_count)*sizeof(std::uint32_t),A::Read);
                }
            }else {
                if(task_access)table(5u,task_writes?A::ReadWrite:A::Read);
                if(reads_ordinals)table(4u,A::Read);
            }

            // Fused and packed launches combine these numerical phases.
            if((solves || snapshots) && !local_solver_bodies)table(0u,A::ReadWrite);
            else if(initializes)table(0u,A::Write);
            else if(prepares || (integrates && !free))table(0u,A::Read);
            if(joint_phase && (prepares || solves))table(1u,A::ReadWrite);
            else if(colors && !compact_joint_rows)table(1u,A::Read);
            if(packed && device_admission)table(2u,A::Read);
            if(packed && resident_wide)
                arena_region(partition_output_offset,
                    partition_output_count_*sizeof(WorkTile),A::Read);
            if(!packed) {
                if(colors) {
                    table(2u,A::ReadWrite);
                    table(3u,A::ReadWrite);
                    table(17u,A::ReadWrite);
                    arena_region(color_alias_offset,color_alias_bytes,A::ReadWrite);
                }else {
                    if(prepares || solves)table(2u,A::Read);
                    if(solves || phase==Launch::CompactPrepare)table(3u,A::Read);
                }
                if(prepares || solves || snapshots || (integrates && !free)) {
                    table(14u,A::Read);
                    arena_region(partition_output_offset,
                        partition_output_count_*sizeof(WorkTile),A::Read);
                }
            }
            if(contact_phase) {
                if(solves) {
                    table(6u,A::ReadWrite);
                    table(7u,A::ReadWrite);
                }else if(prepares) {
                    table(6u,A::Write);
                    table(7u,A::Write);
                }
                if(admits_extents || prepares || solves) {
                    arena_region(offsets[8],patches.size_bytes(),A::ReadWrite);
                    if(!device_manager_sources)
                        arena_region(offsets[8]+patches.size_bytes(),
                            last_schedule_.friction_row_map_bytes,A::Read);
                    table(9u,admits_extents?A::ReadWrite:A::Read);
                    table(10u,expands && device_admission?A::ReadWrite:A::Read);
                    table(11u,A::Read);
                    if(packed_bytes)binding(11u,A::Read);
                    if(material_bytes)binding(12u,A::Read);
                    if(direct_pcm_patches && expands)binding(13u,A::Read);
                }
                if(prepares)table(13u,A::Read);
                if((prepares || solves) && pcm_source_count && history_bytes)
                    region(history_slot,0u,history_bytes,A::ReadWrite);
            }
            if(initializes)table(16u,
                prepares || integrates?A::ReadWrite:A::Write);
            else if(prepares || (integrates && !free))table(16u,A::Read);
            if(colors && resident_wide) {
                arena_region(mode_output_offset,task_capacity*24u,A::ReadWrite);
                arena_region(mode_output_offset+task_capacity*24u,wide_task_list_bytes,A::Write);
                arena_region(readback_bytes,wide_task_header_bytes,A::ReadWrite);
            }
            else if((fused || phase==Launch::Independent ||
                     phase==Launch::CompactPrepare) && resident_wide)
                arena_region(mode_output_offset,task_capacity*4u,A::Read);

            // Solver impulse and integration results occupy disjoint
            // streams. Free flight never accesses numerical solver rows.
            if(prepare_partition) {
                // Initial wide execution publishes history and patch reports.
                if(device_admission && compact_friction)
                    arena_region(result_offsets[3],result_offsets[4]-result_offsets[3],A::Write);
                arena_region(result_offsets[4],
                    result_offsets[5]-result_offsets[4],A::ReadWrite);
            }else if(solves && contact_phase)
                arena_region(result_offsets[2],
                    result_offsets[5]-result_offsets[2],A::ReadWrite);
            else {
                if(admits_extents)
                    arena_region(result_offsets[2],
                        result_offsets[3]-result_offsets[2],A::Write);
                if(contact_phase && prepares && device_admission && compact_friction)
                    arena_region(result_offsets[3],result_offsets[4]-result_offsets[3],A::Write);
                if(contact_phase && (admits_extents ||
                    (prepares && (pcm_source_count || device_anchor_publication))))
                    arena_region(result_offsets[4],
                        result_offsets[5]-result_offsets[4],A::ReadWrite);
            }
            if(integrates) {
                const auto result_region=[&](std::size_t slot,std::size_t bytes) {
                    const auto offset=result_offsets[slot];
                    if(source_indexed_integration) {
                        const auto prefix_bytes=active_prefix_count*output_strides[slot];
                        if(!free)
                            arena_region(offset,prefix_bytes,A::Write);
                        else if(!free_prefix)
                            arena_region(offset+prefix_bytes,bytes-prefix_bytes,A::Write);
                        else
                            arena_region(offset,bytes,A::Write);
                    }else {
                        const auto solver_bytes=bodies.size()*output_strides[slot];
                        if(free)
                            arena_region(offset+solver_bytes,bytes-solver_bytes,A::Write);
                        else
                            arena_region(offset,solver_bytes,A::Write);
                    }
                };
                result_region(0u,body_result_bytes);
                result_region(5u,pose_result_bytes);
                if(motion_report_offset) {
                    if(free)
                        arena_region(motion_event_offset,
                            last_schedule_.motion_report_readback_bytes,A::ReadWrite);
                    else
                        arena_region(motion_report_offset+8u,sizeof(std::uint32_t),A::ReadWrite);
                }
            }
            if(publishes && !device_admission)
                arena_region(result_offsets[1],
                    task_capacity*sizeof(std::uint32_t),A::Write);
            if(device_admission && (phase==Launch::PublishErrors || terminal))
                arena_region(device_header_offset,16u,A::Write);

            if(contact_phase && (admits_extents || prepares || solves) && pcm_source_count)
                binding(1u,A::Read);
            if((initializes || prepares || integrates) && has_shape_targets) {
                binding(2u,integrates?A::ReadWrite:A::Read);
                if(integrates)binding(3u,A::Write);
                binding(4u,A::Read);
                if(integrates && convex_vertex_count)binding(6u,A::Read);
            }
            if(initializes || prepares || integrates) {
                constexpr auto stride=sizeof(SourceDyActorLocalNative);
                const auto actor_region=[&](std::size_t first,std::size_t end,A access) {
                    if(first<end)region(5u,first*stride,(end-first)*stride,access);
                };
                if(initializes || integrates) {
                    actor_region(first_actor_slot,needed_actor_slots,A::ReadWrite);
                    if(prepares || (initializes && joint_kinematic_slot_end)) {
                        // Immovable endpoints outside the dynamic range are read-only.
                        actor_region(first_immovable_slot,
                            std::min(immovable_slot_end,first_actor_slot),A::Read);
                        actor_region(std::max(first_immovable_slot,needed_actor_slots),
                            immovable_slot_end,A::Read);
                    }
                }else {
                    actor_region(std::min(first_actor_slot,first_immovable_slot),
                                 actor_slot_end,A::Read);
                }
            }
            if(((joint_phase && prepares) || (canonical_joints && expands)) &&
               first_joint_slot<joint_slot_end)
                region(island_slot+1u,first_joint_slot*sizeof(native::GpuDyJointInput),
                    (joint_slot_end-first_joint_slot)*sizeof(native::GpuDyJointInput),A::Read);
            if(contact_phase && prepares && retained_source_count)binding(island_slot+2u,A::Read);
        };
        // Phase declarations are frame-local; launches own only their parameters.
        constexpr auto packed_phase=static_cast<std::size_t>(Launch::Independent)+1u;
        constexpr auto initial_partition_phase=packed_phase+1u;
        constexpr auto independent_joint_phase=initial_partition_phase+1u;
        std::array<std::shared_ptr<const compute::DispatchResources>,independent_joint_phase+1u> phases{};
        const auto phase_resources=[&](Launch phase,bool packed,bool prepare_partition=false,
                                       bool independent_joint=false) {
            auto& entry=phases[packed?packed_phase:prepare_partition?initial_partition_phase:
                independent_joint?independent_joint_phase:static_cast<std::size_t>(phase)];
            if(!entry) {
                compute::DispatchResources declaration{dispatch.buffers,{}};
                const bool integrates=packed || phase==Launch::Integrate ||
                                      phase==Launch::CompactIntegrate ||
                                      phase==Launch::FreeBodies ||
                                      phase==Launch::PublishAndFreeBodies;
                declaration.buffers[2].access=integrates ? compute::BufferAccess::ReadWrite
                                                     : compute::BufferAccess::Read;
                declaration.buffers[3].access=integrates ? compute::BufferAccess::Write
                                                     : compute::BufferAccess::Read;
                const bool writes_actor_velocities=integrates ||
                    phase==Launch::InitializeBodies ||
                    (phase==Launch::Color && device_initial_bodies && !resident_wide);
                declaration.buffers[5].access=writes_actor_velocities
                    ?compute::BufferAccess::ReadWrite
                    :compute::BufferAccess::Read;
                declare_phase_accesses(declaration,phase,packed,prepare_partition,independent_joint);
                entry=std::make_shared<const compute::DispatchResources>(std::move(declaration));
            }
            return entry;
        };
        compute::DispatchCommand launch_command{};
        const bool packed_contacts=!manifolds.empty();
        const bool packed_joints=logical_joint_rows!=0u;
        const auto emit_packed=[&](bool contacts,bool joints,bool indirect) {
            if(!contacts && !joints)
                throw std::logic_error("Packed Dy launch has no constraint sources");
            const auto emit=[&](NativeGpuDyStage stage) {
                launch_command.pipeline=execution_pipeline(stage,convex);
                launch_command.append_parameters(parameter_storage,params);
                stream_.commands().emplace_back(launch_command);
                ++last_schedule_.dispatches;
                if(indirect)++last_schedule_.device_packed_indirect_dispatches;
                if(stage==NativeGpuDyStage::PackedJoint)
                    ++last_schedule_.packed_joint_dispatches;
                else {
                    ++last_schedule_.packed_contact_dispatches;
                    if(stage==NativeGpuDyStage::PackedLocalPoint ||
                       stage==NativeGpuDyStage::PackedHostPoint)
                        ++last_schedule_.packed_point_dispatches;
                    if(stage==NativeGpuDyStage::PackedSinglePatch)
                        ++last_schedule_.packed_single_patch_dispatches;
                    if(stage==NativeGpuDyStage::PackedLocalContact ||
                       stage==NativeGpuDyStage::PackedLocalPoint)
                        ++last_schedule_.packed_local_contact_dispatches;
                    if(stage==NativeGpuDyStage::PackedHostContact ||
                       stage==NativeGpuDyStage::PackedHostPoint)
                        ++last_schedule_.packed_host_contact_dispatches;
                }
            };
            // Both programs inspect the same immutable task identities in a mixed batch.
            if(contacts && joints)params[10]|=0x40000000u;
            else params[10]&=~0x40000000u;
            if(contacts) {
                auto stage=NativeGpuDyStage::PackedContact;
                if(single_patch_managers) {
                    stage=NativeGpuDyStage::PackedSinglePatch;
                    if(!joints && indirect && device_packed_only && local_body_preparation)
                        stage=single_point_managers?NativeGpuDyStage::PackedLocalPoint:
                            NativeGpuDyStage::PackedLocalContact;
                    else if(!joints && !indirect && packed_only)
                        stage=single_point_managers?NativeGpuDyStage::PackedHostPoint:
                            NativeGpuDyStage::PackedHostContact;
                }
                emit(stage);
            }
            if(joints)emit(NativeGpuDyStage::PackedJoint);
        };
        const auto launch=[&](Launch phase,TileRange range,std::uint32_t iteration=0u,
                              bool resident_packed=false,bool independent_joint=false) {
            if(!range.count)return;
            const bool initial_partition=resident_wide && phase==Launch::Partition &&
                iteration==0u;
            const auto mode=phase==Launch::Fused?NativeGpuDyStage::Fused:
                phase==Launch::Independent?(independent_joint?
                    NativeGpuDyStage::IndependentJoint:NativeGpuDyStage::Independent):
                phase==Launch::Color?NativeGpuDyStage::Color:
                (phase==Launch::Prepare || phase==Launch::CompactPrepare)
                    ?NativeGpuDyStage::Prepare:
                initial_partition?NativeGpuDyStage::WideInitial:
                phase==Launch::Partition?NativeGpuDyStage::Wide:NativeGpuDyStage::Auxiliary;
            if(!resident_packed)launch_command.pipeline=execution_pipeline(mode,convex);
            params[23]=device_admission &&
                (phase==Launch::PublishErrors || phase==Launch::PublishAndFreeBodies)
                ?narrow(device_header_offset):resident_mode_bias;
            launch_command.resources=phase_resources(phase,resident_packed,initial_partition,
                                                      independent_joint);
            const bool free=phase==Launch::FreeBodies ||
                            phase==Launch::PublishAndFreeBodies;
            params[10]=(iteration<<4u)|static_cast<std::uint32_t>(phase)|
                (compact_friction?0x20000000u:0u)|
                (device_partitions?0x80000000u:0u)|
                (device_admission && !free?0x08000000u:0u)|
                (resident_wide && !free?0x04000000u:0u)|
                (device_packed_only &&
                 (phase==Launch::PublishErrors || phase==Launch::PublishAndFreeBodies)
                    ?0x40000000u:0u);
            // Compact tasks have no cross-workgroup dependencies. Their
            // workgroup count is published by the Sc device prefix, so
            // dispatch directly from that result instead of recopying a
            // host task count into the launch command.
            const bool compact_phase=phase==Launch::Fused || phase==Launch::Independent ||
                phase==Launch::CompactPrepare || phase==Launch::CompactIntegrate;
            const auto count_compact=[&]() {
                if(phase==Launch::CompactPrepare)
                    ++last_schedule_.compact_preparation_dispatches;
                if(phase==Launch::Independent)
                    ++last_schedule_.independent_dispatches;
                if(phase==Launch::CompactIntegrate)
                    ++last_schedule_.compact_integration_dispatches;
            };
            if(device_admission && (compact_phase || phase==Launch::Color) &&
               wide_tasks_.empty() && !resident_wide) {
                if(range.begin!=0u || range.count!=task_capacity ||
                   range.count>source_sc_indirect_task_limit(context_.device_info()))
                    throw std::out_of_range(
                        "Source device Sc task launch exceeds compact dispatch bounds");
                params[8]=0u;
                launch_command.groups={1u,1u,1u};
                launch_command.indirect=device_admission->task_dispatch;
                launch_command.append_parameters(parameter_storage,params);
                stream_.commands().emplace_back(launch_command);
                launch_command.indirect.reset();
                ++last_schedule_.dispatches;
                if(phase==Launch::Fused)
                    ++last_schedule_.device_island_indirect_dispatches;
                else if(phase==Launch::Color)
                    ++last_schedule_.compact_color_dispatches;
                else count_compact();
                return;
            }
            const bool resident_tiles=resident_wide &&
                (compact_phase || phase==Launch::Integrate);
            if(resident_tiles ||
               (phase==Launch::Partition && partition_dispatch_count_)) {
                if(phase==Launch::Partition)params[10]|=0x10000000u;
                for(std::size_t group=0u;group<range.count;group+=max_groups) {
                    if(resident_wide && phase==Launch::Partition) {
                        // The device assigns the stage's tile base;
                        // each indirect chunk supplies its local offset.
                        params[8]=narrow(std::size_t(params[28])+offsets[14]+
                            range.begin*sizeof(WorkTile));
                        params[23]=narrow(group*sizeof(WorkTile));
                    }else params[8]=narrow(std::size_t(partition_output_bias)+
                        (resident_packed?range.begin-group:range.begin+group)*
                            sizeof(WorkTile));
                    launch_command.groups={1u,1u,1u};
                    launch_command.indirect=compute::DispatchIndirectArgs{
                        partition_dispatch_buffer_,
                        (range.dispatch_begin+group/max_groups)*16u};
                    if(resident_packed)
                        emit_packed(packed_contacts,packed_joints,true);
                    else {
                        launch_command.append_parameters(parameter_storage,params);
                        stream_.commands().emplace_back(launch_command);
                        ++last_schedule_.dispatches;
                        if(phase==Launch::Partition)
                            ++last_schedule_.device_partition_indirect_dispatches;
                        if(phase==Launch::Fused)
                            ++last_schedule_.device_island_indirect_dispatches;
                        count_compact();
                        if(initial_partition)++last_schedule_.wide_initial_dispatches;
                    }
                }
                launch_command.indirect.reset();
                return;
            }
            launch_command.indirect.reset();
            for(std::size_t group=0;group<range.count;) {
                const auto count=std::min<std::size_t>(max_groups,range.count-group);
                params[8]=narrow(range.begin+group);
                launch_command.groups={narrow(count),1u,1u};
                launch_command.append_parameters(parameter_storage,params);
                stream_.commands().emplace_back(launch_command);
                ++last_schedule_.dispatches;
                if(phase==Launch::Color && wide_tasks_.empty() && !resident_wide)
                    ++last_schedule_.compact_color_dispatches;
                count_compact();
                group+=count;
            }
        };
        const auto launch_packed=[&](std::size_t first,std::size_t count,
                                     bool contacts,bool joints) {
            launch_command.resources=phase_resources(Launch::Fused,true);
            launch_command.indirect.reset();
            const auto maximum=std::min<std::size_t>(
                std::size_t(max_groups)*128u,0x003fffffu);
            for(std::size_t offset=0u;offset<count;) {
                const auto task_count=std::min(maximum,count-offset);
                params[8]=narrow(first+offset);
                params[10]=(narrow(task_count)<<4u)|
                    static_cast<std::uint32_t>(Launch::Fused)|
                    0x10000000u|0x80000000u|
                    (compact_friction?0x20000000u:0u);
                launch_command.groups={narrow((task_count+127u)/128u),1u,1u};
                emit_packed(contacts,joints,false);
                offset+=task_count;
            }
        };
        const auto launch_device_packed=[&]() {
            launch_command.resources=phase_resources(Launch::Fused,true);
            params[8]=source_sc_indirect_group_limits(context_.device_info())[0];
            params[10]=static_cast<std::uint32_t>(Launch::Fused)|
                0x80000000u|0x08000000u|(compact_friction?0x20000000u:0u)|
                (device_packed_only?0x10000000u:0u);
            launch_command.groups={1u,1u,1u};
            launch_command.indirect=device_admission->task_dispatch;
            launch_command.indirect->offset+=offsetof(SourceScDeviceIslandDispatch,packed);
            emit_packed(packed_contacts,packed_joints,true);
            launch_command.indirect.reset();
        };
        // Small single-task scenes initialize within their color group.
        // Other compact tasks use globally ordered body preparation.
        if(device_initial_bodies && !bodies.empty() && !local_body_preparation &&
           wide_tasks_.empty() &&
           (task_capacity!=1u || bodies.size()>128u)) {
            const auto before=last_schedule_.dispatches;
            launch(Launch::InitializeBodies,
                {0u,(bodies.size()+127u)/128u});
            last_schedule_.device_initialization_dispatches=
                last_schedule_.dispatches-before;
        }
        if(device_partitions && (!wide_tasks_.empty() || resident_wide))
            launch(Launch::Color,{0u,task_capacity+
                (device_initial_bodies && !resident_wide
                    ? (bodies.size()+127u)/128u : 0u)});
        if(partition_dispatch_count_) {
            // Color ends now own the exact cross-workgroup tile ranges.
            auto build=dispatch;
            build.pipeline=execution_pipeline(NativeGpuDyStage::TileSchedule,convex);
            build.accesses.clear();
            const auto slot=9u;
            build.buffers[slot]={slot,partition_dispatch_buffer_,0u,
                partition_dispatch_count_*16u,compute::BufferAccess::ReadWrite};
            build.indirect.reset();
            build.buffers[2].access=compute::BufferAccess::Read;
            build.buffers[3].access=compute::BufferAccess::Read;
            build.buffers[5].access=compute::BufferAccess::Read;
            using A=compute::BufferAccess;
            const auto build_region=[&](std::uint32_t binding,std::size_t offset,
                                        std::size_t size,A access) {
                if(size)
                    build.accesses.push_back({binding,
                        {build.buffers[binding].accessed_extent().offset+offset,size},
                        access});
            };
            build_region(0u,offsets[12],integration_header_bytes,A::Read);
            build_region(0u,offsets[15],
                source_descriptors?(device_admission?64u:24u):20u,
                resident_wide?A::ReadWrite:A::Read);
            build_region(0u,offsets[3],bytes[3],A::Read);
            build_region(0u,offsets[14],bytes[14],
                resident_wide?A::ReadWrite:A::Read);
            build_region(0u,partition_output_offset,
                partition_output_count_*sizeof(WorkTile),A::Write);
            build_region(slot,0u,partition_dispatch_count_*16u,
                resident_wide?A::ReadWrite:A::Write);
            if(resident_wide) {
                const auto& layout=device_admission->layout;
                const auto island_slot=7u;
                build_region(island_slot,0u,sizeof(SourceScDeviceIslandHeader),A::Read);
                build_region(island_slot,layout.tasks,task_bytes,A::ReadWrite);
                build_region(0u,mode_output_offset,task_capacity*24u+wide_task_list_bytes,A::Read);
                build_region(0u,readback_bytes,wide_task_header_bytes,A::Read);
                const auto stage_bytes=static_cast<std::size_t>(
                    resident_stage_words*sizeof(std::uint32_t));
                build_region(0u,offsets[17]+bytes[17]-stage_bytes,stage_bytes,A::Read);
                build_region(0u,device_header_offset+16u,8u,A::Write);
                build_region(0u,device_error_offset,8u,A::ReadWrite);
            }else
                build_region(0u,offsets[5],bytes[5],A::ReadWrite);
            auto arguments=params;
            arguments[7]=partition_output_bias;
            arguments[9]=max_groups;
            arguments[10]=static_cast<std::uint32_t>(Launch::BuildPartitionTiles);
            arguments[17]=narrow(partition_header_begin_);
            arguments[18]=narrow(partition_task_begin_);
            arguments[19]=narrow(wide_tasks_.size());
            const auto reservations=partition_tiles_.size()+(resident_wide?2u:0u);
            if(resident_wide) {
                arguments[10]|=0x0c000000u;
                arguments[18]=wide_bounds.stages;
                arguments[19]=narrow(task_capacity);
                arguments[21]=narrow(descriptor_capacity);
                arguments[24]=narrow(device_header_offset+16u);
            }
            build.share_resources();
            for(std::size_t first=0u;first<reservations;first+=max_groups) {
                arguments[8]=narrow(first);
                build.groups={narrow(std::min<std::size_t>(
                    max_groups,reservations-first)),1u,1u};
                build.append_parameters(parameter_storage,arguments);
                stream_.commands().emplace_back(build);
                ++last_schedule_.dispatches;
            }
        }
        const auto launch_compact=[&](TileRange range) {
            launch(Launch::CompactPrepare,range);
            if(device_partitions) {
                if(packed_contacts || !packed_joints)launch(Launch::Independent,range);
                if(packed_joints)launch(Launch::Independent,range,0u,false,true);
            }
            launch(Launch::Fused,range);
            launch(Launch::CompactIntegrate,range);
        };
        if(last_schedule_.host_lane_packed_tasks) {
            for(std::size_t first=0u;first<task_capacity;) {
                const bool packed=lane_task(tasks[first]);
                bool contacts=false,joints=false;
                std::size_t end=first;
                do {
                    if(packed) {
                        const bool joint=(descriptors[tasks[end].descriptor_begin].
                                          row_count&255u)!=0u;
                        joints|=joint;
                        contacts|=!joint;
                    }
                    ++end;
                }while(end<task_capacity && lane_task(tasks[end])==packed);
                if(packed)launch_packed(first,end-first,contacts,joints);
                else {
                    launch(Launch::Color,{first,end-first});
                    launch_compact({first,end-first});
                }
                first=end;
            }
        }else {
            if(!device_packed_only) {
                if(device_partitions && wide_tasks_.empty() && !resident_wide)
                    launch(Launch::Color,fused_tiles_);
                launch_compact(fused_tiles_);
            }
            if(packed_contacts || packed_joints) {
                if(resident_wide)
                    launch(Launch::Fused,packed_tiles_,0u,true);
                else if(device_admission && wide_tasks_.empty())
                    launch_device_packed();
            }
        }
        if(!wide_tasks_.empty() || resident_wide) {
            // The existing arena write dependencies order each dispatch
            // across workgroups. A relative partition from every wide
            // task can execute together because their body writes are disjoint.
            if(!resident_wide) {
                const auto before_preparation=last_schedule_.dispatches;
                launch(Launch::Prepare,prep_tiles_);
                last_schedule_.constraint_preparation_dispatches=
                    last_schedule_.dispatches-before_preparation;
            }
            for(std::uint32_t iteration=0u;iteration<wide_iterations_;++iteration) {
                for(const auto range:partition_tiles_)
                    if(iteration<range.iterations)
                        launch(Launch::Partition,range,iteration);
                if(!resident_wide && iteration<position_ends_.size() &&
                   position_ends_[iteration]) {
                    const auto before=last_schedule_.dispatches;
                    launch(Launch::Motion,body_tiles_,iteration);
                    last_schedule_.motion_capture_dispatches+=last_schedule_.dispatches-before;
                }
            }
            launch(Launch::Integrate,body_tiles_);
        }
        // Error aggregation and free flight have disjoint destinations
        // and consume the completed numerical epoch independently.
        // Terminal dispatches do not consume contact preparation parameters.
        params[29]=sparse_candidate_bytes
            ?narrow(integration_base+sparse_candidate_begin):0u;
        params[30]=narrow(free_prefix);
        const auto free_groups=(free_prefix+free_bodies+127u)/128u;
        const auto error_groups=(task_capacity+127u)/128u;
        if(device_admission && error_groups && free_groups) {
            launch(Launch::PublishAndFreeBodies,{0u,error_groups+free_groups});
        } else {
            if(device_admission || !wide_tasks_.empty() || resident_wide)
                launch(Launch::PublishErrors,{0u,error_groups});
            launch(Launch::FreeBodies,{0u,free_groups});
        }
        std::array<compute::DownloadSpan,4u> downloads{};
        std::size_t download_count=0u,download_bytes=0u,mapped_bytes=0u;
        const auto append_download=[&](CudaDeviceAddressMap::Address source,
                                       std::size_t bytes,void* destination) {
            if(!bytes)return;
            const auto mapped=addresses_.resolve(source,bytes);
            downloads[download_count++]={mapped.buffer,mapped.offset,
                destination,bytes,destination==nullptr};
            download_bytes+=bytes;
            if(!destination)mapped_bytes+=bytes;
        };
        result_download_ranges_.clear();
        append_download(address,readback_bytes,nullptr);
        admitted_response_tokens_.clear();
        admitted_source_words_={};
        admitted_contact_word_count_=0u;
        if(device_admission) {
            const auto& view=*device_admission;
            append_download(view.work+view.layout.tasks,device_task_bytes,nullptr);
            if(readback_body_ordinals)
                append_download(view.work+view.layout.body_order,ordinal_bytes,nullptr);
            if(compact_contact_admission) {
                admitted_contact_word_count_=
                    (view.layout.body_admissions-view.layout.contact_admissions)/sizeof(std::uint32_t);
                admitted_source_words_=view.admission_words;
                if(admitted_source_words_.size()!=admitted_contact_word_count_+
                    (std::size_t(view.layout.node_count)+31u)/32u+
                    (view.contact_manager_capacity!=0u))
                    throw std::logic_error("Sc compact admission lacks its publication extent");
                if(view.admission_in_witness)
                    download_bytes+=admitted_source_words_.size_bytes();
                else append_download(view.work+view.layout.contact_admissions,
                    admitted_source_words_.size_bytes(),admitted_source_words_.data());
            }else {
                admitted_response_tokens_.resize(descriptor_capacity);
                append_download(view.work+view.layout.response_tokens,
                    admitted_response_tokens_.size()*sizeof(std::uint32_t),
                    admitted_response_tokens_.data());
            }
        }
        last_schedule_.mapped_result_bytes=mapped_bytes;
        // The final readback shares the numerical dispatch submission.
        // Neither its staging nor Sc's preceding witness DMA is joined.
        pending_solve_.emplace(PendingSolve{
            .bodies=bodies,.tasks=tasks,.contact_forces=contact_forces,
            .friction=friction,.anchor_impulses=anchor_impulses,
            .patches=patches,.integration=integration,
            .integrated_poses=integrated_poses,.sleep_states=sleep_states,
            .descriptors=descriptors,.body_ordinals=body_ordinals,
            .source_to_solver_row=device_admission
                ?device_admission->source_to_solver_row:
                 std::span<const std::uint32_t>{},
            .compact_contact_admission=compact_contact_admission,
            .source_indexed_integration=source_indexed_integration,
            .active_prefix_end=active_prefix_end,
            .active_prefix_count=active_prefix_count,
            .active_body_count=active_bodies,
            .response_capacity=descriptor_capacity,
            .task_capacity=task_capacity,.ordinal_capacity=ordinal_capacity,
            .manifolds=manifolds,.contact_order=contact_order,
            .edge_indexed_preps=authored_pcm,.edge_contact_admission=edge_contact_admission,
            .compact_contact_source_count=contact_prep.empty()?prep_count:0u,
            .pcm_anchor_prefix=contact_sources.prefix_count,
            .result_offsets=result_offsets,
            .output_bytes=output_bytes,
            .device_admission=device_admission.has_value(),
            .readback_device_task_records=readback_device_task_records,
            .readback_body_ordinals=readback_body_ordinals,
            .source_descriptors=source_descriptors,
            .device_header_offset=device_header_offset,
            .device_error_offset=device_error_offset,
            .motion_report_offset=motion_report_offset,
            .friction_count=friction_count,
            .uploaded_bytes=transfer_bytes+last_schedule_.integration_record_upload_bytes+
                last_schedule_.actor_numerical_upload_bytes+
                last_schedule_.contact_prep_upload_bytes+last_schedule_.contact_material_upload_bytes+
                last_schedule_.pcm_patch_seed_upload_bytes,
            .download_bytes=download_bytes,
            .cpu_gu_bytes=cpu_gu.size_bytes(),
            .reused_pcm_rows=reused_pcm_rows,
            .compact_anchor_bytes=compact_anchor_bytes,
            .prep_bytes=prep_bytes+packed_bytes+material_bytes,.inline_body_bytes=inline_body_bytes,
            .compact_friction=compact_friction,
            .patch_report_stride=patch_report_stride,
            .anchor_result_stride=anchor_result_stride,
            .device_unconstrained_preparation=device_unconstrained_preparation,
            .device_world_motion=device_world_motion});
        if(defer_result_dma) {
            if(!extra_downloads.empty())
                throw std::logic_error("Deferred Dy readback already has PCM spans");
            deferred_result_downloads_.assign(
                downloads.begin(),downloads.begin()+download_count);
            stream_.submit();
        }else if(extra_downloads.empty())
            stream_.begin_numerical_fetch(
                std::span(downloads.data(),download_count));
        else {
            deferred_result_downloads_.assign(
                downloads.begin(),downloads.begin()+download_count);
            deferred_result_downloads_.insert(deferred_result_downloads_.end(),
                extra_downloads.begin(),extra_downloads.end());
            stream_.begin_numerical_fetch(deferred_result_downloads_);
            deferred_result_downloads_.clear();
        }
        prewitness_retained_source_data_=nullptr;
        prewitness_retained_source_count_=0u;
        retained_source_address_=0u;
    }
    bool has_queued_solve() const noexcept {
        return pending_solve_.has_value();
    }
    bool has_deferred_result_dma() const noexcept {
        return !deferred_result_downloads_.empty();
    }
    void enqueue_deferred_result_dma(
            std::span<const compute::DownloadSpan> extra_downloads) {
        if(!pending_solve_ || deferred_result_downloads_.empty())
            throw std::logic_error("Source Dy result DMA has no submitted solve");
        auto& pending=*pending_solve_;
        // Sc publishes the exact normal-result prefix with numerical admission.
        if(pending.compact_contact_admission && pending.source_indexed_integration &&
           !pending.readback_device_task_records && !pending.readback_body_ordinals &&
           pending.patches.pcm.size()!=0u &&
           (pending.compact_friction || pending.friction_count==0u) &&
           pending.compact_contact_source_count &&
           frame_packed_.size()>=pending.patches.pcm.size() &&
           !pending.manifolds.resident.candidate_edges.empty()) {
            const auto& pcm=pending.patches.pcm;
            const auto admitted=admitted_contact_sources();
            const auto whole=deferred_result_downloads_.front();
            const auto& offsets=pending.result_offsets;
            // Bound copy fragmentation independently of candidate count.
            // The three contact sections share the admitted source traversal.
            constexpr std::size_t merge_gap=256u,max_section_spans=32u;
            std::array<std::array<ResultDownloadRange,max_section_spans>,3> sections;
            std::array<std::size_t,3> counts{};
            const auto add_range=[&](std::size_t section,std::size_t first,
                                     std::size_t end) {
                if(first==end)return;
                if(first>end || first<offsets[section+2u] ||
                   end>offsets[section+3u])
                    throw std::logic_error("Dy witness result range exceeds its section");
                auto& count=counts[section];
                auto& ranges=sections[section];
                if(count) {
                    auto& last=ranges[count-1u];
                    if(first<last.begin)
                        throw std::logic_error("Dy witness result windows are not ordered");
                    if(first<=last.end || first-last.end<=merge_gap ||
                       count==max_section_spans) {
                        last.end=std::max(last.end,end);
                        return;
                    }
                }
                ranges[count++]={first,end};
            };
            const auto report_stride=pending.patch_report_stride;
            std::size_t emitted_anchor_bound=0u;
            // Admission selects the patch-report and anchor owners.
            for(std::size_t word=0u;word<admitted.size();++word) {
                for(auto bits=admitted[word];bits;bits&=bits-1u) {
                    const auto source=word*32u+std::countr_zero(bits);
                    const auto& managers=pending.manifolds;
                    if(source>=(pending.edge_contact_admission?
                        frame_packed_.size():managers.size()))
                        throw std::logic_error("Dy result DMA lost its admitted manager");
                    const auto edge=pending.edge_contact_admission?static_cast<std::uint32_t>(source):
                        managers.resident.candidate_edges[source];
                    std::size_t report=edge;
                    if(pending.edge_contact_admission) {
                        if(frame_packed_[edge].pcm_edge()==0xffffffffu)continue; // Gu suffix.
                        if(frame_packed_[edge].pcm_edge()!=edge)
                            throw std::logic_error("Dy PCM result lost its edge owner");
                    }else {
                        const auto manager=managers.by_edge(edge);
                        if(!manager.patch_count)
                            throw std::logic_error("Dy result DMA has no admitted numerical manager");
                        const auto i=manager.prep_index;
                        if(i>=pcm.size())continue;
                        const auto prep=pending.edge_indexed_preps?edge:i;
                        if(prep>=frame_packed_.size() || frame_packed_[prep].pcm_edge()!=edge ||
                           pcm.preps[i].manager_edge!=edge)
                            throw std::logic_error("Dy PCM result lost its preparation owner");
                        report=i;
                    }
                    ++last_schedule_.pcm_result_source_visits;
                    const auto& seed=pcm.seeds[edge];
                    if((seed.counts&255u)==0u)
                        throw std::logic_error("Dy PCM result has no numerical capacity");
                    if((seed.flags&0x80000000u)!=0u) {
                        const auto anchors=(seed.flags&native::gpu_dy_pcm_single_anchor)!=0u?1u:2u;
                        emitted_anchor_bound+=anchors;
                    }
                    add_range(2u,offsets[4]+report*report_stride,
                                 offsets[4]+(report+1u)*report_stride);
                }
            }
            const auto normal_count=admitted_source_words_.back();
            if(normal_count>(offsets[3]-offsets[2])/sizeof(float))
                throw std::logic_error("Dy normal publication exceeds its result capacity");
            add_range(0u,offsets[2],offsets[2]+std::size_t(normal_count)*sizeof(float));
            const auto anchor_capacity=(offsets[4]-offsets[3])/pending.anchor_result_stride;
            if(pending.pcm_anchor_prefix>anchor_capacity ||
               emitted_anchor_bound>pending.pcm_anchor_prefix)
                throw std::logic_error("Dy anchor publication exceeds witness bound");
            const auto anchor_bound=emitted_anchor_bound+anchor_capacity-pending.pcm_anchor_prefix;
            add_range(1u,offsets[3],offsets[3]+anchor_bound*pending.anchor_result_stride);
            const auto pcm_report_extent=pending.edge_contact_admission?
                frame_packed_.size():pcm.size();
            add_range(2u,offsets[4]+pcm_report_extent*report_stride,offsets[5]);
            if(offsets[2])result_download_ranges_.push_back({0u,offsets[2]});
            for(std::size_t section=0u;section<sections.size();++section)
                result_download_ranges_.insert(result_download_ranges_.end(),
                    sections[section].begin(),sections[section].begin()+counts[section]);
            if(offsets[5]<whole.bytes)
                result_download_ranges_.push_back({offsets[5],whole.bytes});
            // Merge exactly adjacent sections without expanding their extents.
            std::size_t write=0u;
            for(const auto range:result_download_ranges_) {
                if(write && result_download_ranges_[write-1u].end>=range.begin)
                    result_download_ranges_[write-1u].end=
                        std::max(result_download_ranges_[write-1u].end,range.end);
                else result_download_ranges_[write++]=range;
            }
            result_download_ranges_.resize(write);
            std::size_t bytes=0u;
            for(const auto range:result_download_ranges_)bytes+=range.end-range.begin;
            if(bytes<=whole.bytes && whole.bytes-bytes>=merge_gap) {
                const auto omitted=whole.bytes-bytes;
                pending.download_bytes-=omitted;
                last_schedule_.mapped_result_bytes-=omitted;
                last_schedule_.omitted_contact_result_bytes=omitted;
                last_schedule_.contact_result_download_spans=result_download_ranges_.size();
                deferred_result_downloads_.erase(deferred_result_downloads_.begin());
                deferred_result_downloads_.insert(deferred_result_downloads_.begin(),
                    result_download_ranges_.size(),whole);
                for(std::size_t i=0u;i<result_download_ranges_.size();++i) {
                    auto& download=deferred_result_downloads_[i];
                    const auto range=result_download_ranges_[i];
                    download.source_offset+=range.begin;
                    download.bytes=range.end-range.begin;
                }
            }else result_download_ranges_.clear();
        }
        deferred_result_downloads_.insert(deferred_result_downloads_.end(),
            extra_downloads.begin(),extra_downloads.end());
        stream_.begin_numerical_fetch(deferred_result_downloads_);
        deferred_result_downloads_.clear();
    }
    void finish() {
        if(!pending_solve_ || has_deferred_result_dma())
            throw std::logic_error("No queued source Dy numerical result DMA");
        // Sc owns the PCM witness publication. Numerical results can
        // finish after their device dependency without observing it.
        auto pending=std::move(*pending_solve_);
        pending_solve_.reset();
        const auto bodies=pending.bodies;
        auto tasks=pending.tasks;
        const auto contact_forces=pending.contact_forces;
        const auto friction=pending.friction;
        const auto anchor_impulses=pending.anchor_impulses;
        const auto patches=pending.patches;
        const auto integration=pending.integration;
        const auto integrated_poses=pending.integrated_poses;
        const auto sleep_states=pending.sleep_states;
        const auto descriptors=pending.descriptors;
        const auto body_ordinals=pending.body_ordinals;
        const auto manifolds=pending.manifolds;
        const auto contact_order=pending.contact_order;
        const auto prep_count=frame_packed_.size();
        const auto result_offsets=pending.result_offsets;
        const auto patch_report_stride=pending.patch_report_stride;
        const auto output_bytes=pending.output_bytes;
        const auto friction_count=pending.friction_count;
        const auto uploaded_bytes=pending.uploaded_bytes;
        const auto reused_pcm_rows=pending.reused_pcm_rows;
        std::size_t admitted_pcm_rows=0u;
        const auto compact_anchor_bytes=pending.compact_anchor_bytes;
        const auto prep_bytes=pending.prep_bytes;
        const auto inline_body_bytes=pending.inline_body_bytes;
        const auto compact_friction=pending.compact_friction;
        const auto device_unconstrained_preparation=
            pending.device_unconstrained_preparation;
        const auto device_world_motion=pending.device_world_motion;
        auto result=stream_.finish_numerical_fetch();
        const auto dense_result=result_download_ranges_.empty()
            ?result.view(0u):std::span<const std::uint8_t>{};
        for(std::size_t i=0u;i<result_download_ranges_.size();++i)
            result_download_ranges_[i].mapped=result.view(i);
        std::array<std::size_t,6> range_cache{};
        const auto result_at=[&](std::size_t section,std::size_t offset,
                                 std::size_t bytes) -> const std::uint8_t* {
            return result_window(dense_result,range_cache[section],offset,bytes).data();
        };
        const auto* body_data=result_at(0u,0u,result_offsets[2]);
        const auto* pose_data=result_at(5u,result_offsets[5],
            output_bytes-result_offsets[5]+(pending.device_admission?8u:0u));
        std::span<const std::uint8_t> device_ordinals;
        const auto device_body_index=[&](std::size_t ordinal) {
            std::uint32_t index=0u;
            std::memcpy(&index,device_ordinals.data()+ordinal*sizeof(index),
                        sizeof(index));
            if(!pending.source_to_solver_row.empty()) {
                if(index>=pending.source_to_solver_row.size())
                    throw std::logic_error("Source Dy GPU body source ordinal invalid");
                index=pending.source_to_solver_row[index];
                if(index>=bodies.size())
                    throw std::logic_error("Source Dy GPU mapped solver row invalid");
            }
            return index;
        };
        bool invalid_device_admission=false;
        if(pending.device_admission) {
            std::array<std::uint32_t,4> admitted{};
            std::memcpy(admitted.data(),
                pose_data+(pending.device_header_offset-result_offsets[5]),sizeof(admitted));
            invalid_device_admission=
                admitted[0]!=0u || admitted[1]>pending.task_capacity ||
                admitted[2]>pending.ordinal_capacity ||
                admitted[3]>pending.response_capacity;
            if(!invalid_device_admission) {
                last_schedule_.device_admitted_tasks=admitted[1];
                last_schedule_.device_admitted_bodies=admitted[2];
                last_schedule_.device_admitted_descriptors=admitted[3];
                if(last_schedule_.resident_wide_schedule) {
                    std::array<std::uint32_t,2> schedule{};
                    std::memcpy(schedule.data(),pose_data+
                        (pending.device_header_offset+16u-result_offsets[5]),8u);
                    const auto wide=schedule[0]&0x7fffffffu;
                    last_schedule_.resident_schedule_reused=(schedule[0]&0x80000000u)!=0u;
                    if(wide>admitted[1] || schedule[1]>admitted[1]-wide)
                        throw std::logic_error("Resident Dy task or tile count is invalid");
                    last_schedule_.wide_tasks=wide;
                    last_schedule_.resident_fused_workgroups=schedule[1];
                }
                if(pending.readback_device_task_records) {
                    if(admitted[1])
                        std::memcpy(tasks.data(),
                            result.view(1u).data(),
                            admitted[1]*sizeof(native::GpuDyDistanceTask));
                    for(std::size_t i=admitted[1];i<tasks.size();++i)
                        tasks[i].error=0u;
                    tasks=tasks.first(admitted[1]);
                }
                if(pending.readback_body_ordinals) {
                    if(admitted[2])
                        device_ordinals=result.view(1u+
                            (pending.readback_device_task_records && pending.task_capacity!=0u))
                            .first(admitted[2]*sizeof(std::uint32_t));
                    // Validate remapped rows before publishing any numerical results.
                    if(!pending.source_to_solver_row.empty())
                        for(std::size_t i=0u;i<admitted[2];++i)
                            device_body_index(i);
                }else if(device_world_motion)
                    last_schedule_.device_world_motion_bodies=admitted[2];
            }
        }
        if(pending.device_admission) {
            std::array<std::uint32_t,2> errors{};
            std::memcpy(errors.data(),
                pose_data+(pending.device_error_offset-result_offsets[5]),sizeof(errors));
            if(errors[0]!=0u)
                throw std::overflow_error(
                    "Source Dy GPU solver task "+std::to_string(errors[1])+
                    " rejected flags "+std::to_string(errors[0]));
        }else {
            for(std::size_t i=0;i<tasks.size();++i)
                std::memcpy(&tasks[i].error,
                    body_data+result_offsets[1]+i*4u,4u);
            for(std::size_t i=0u;i<tasks.size();++i)
                if(tasks[i].error!=0u)
                    throw std::overflow_error(
                        "Source Dy GPU solver task "+std::to_string(i)+
                        " rejected flags "+std::to_string(tasks[i].error));
        }
        if(invalid_device_admission)
            throw std::overflow_error(
                "Resident Sc Dy scheduling result exceeds declared capacities");
        // The GPU task stream defines body writeback ownership; its
        // descriptor ordinals need not match the CPU's public Gu index
        // permutation. Source-manager identity owns contact/patch output.
        const auto read_pcm_extent=[&](std::size_t report_index,std::size_t capacity,
                                       std::uint32_t& report) {
            admitted_pcm_rows+=capacity;
            std::memcpy(&report,result_at(4u,result_offsets[4]+
                report_index*patch_report_stride,sizeof(report)),sizeof(report));
            if((report&source_dy_pcm_extent_valid_bit)==0u)
                throw std::logic_error(
                    "Source Dy resident PCM contact extent was not published");
            const auto count=(report>>source_dy_pcm_extent_shift)&
                source_dy_pcm_extent_count_mask;
            if(count>capacity || count>4u)
                throw std::logic_error("Source Dy resident PCM contact extent exceeds capacity");
            return count;
        };
        const auto device_normal_begin=[&](std::size_t report_index,std::size_t count) {
            std::uint32_t offset=0u;
            std::memcpy(&offset,result_at(4u,result_offsets[4]+
                report_index*patch_report_stride+4u,4u),4u);
            if(offset>contact_forces.size() || count>contact_forces.size()-offset)
                throw std::logic_error("Device Dy normal publication exceeds capacity");
            return std::size_t(offset);
        };
        const auto publish_contact=[&](std::size_t source,bool require_prepared) {
            if(source>=(pending.edge_contact_admission?
                frame_packed_.size():manifolds.size()))
                throw std::logic_error("Source Dy manager writeback index invalid");
            if(pending.edge_contact_admission && frame_packed_[source].pcm_edge()!=0xffffffffu) {
                if(frame_packed_[source].pcm_edge()!=source)
                    throw std::logic_error("Admitted PCM contact lost its edge owner");
                const auto& seed=patches.pcm.seeds[source];
                const auto capacity=seed.counts&255u;
                if(!capacity || capacity>contact_forces.size())
                    throw std::logic_error("Admitted PCM contact lacks numerical capacity");
                std::uint32_t report=0u;
                const auto count=read_pcm_extent(source,capacity,report);
                device_normal_begin(source,count);
                const auto anchors=(seed.flags&0x80000000u)!=0u
                    ?(report>>1u)&3u:seed.counts>>8u;
                const auto anchor_capacity=(seed.flags&native::gpu_dy_pcm_single_anchor)!=0u
                    ?1u:2u;
                if(anchors>anchor_capacity ||
                   (anchors && (!compact_friction || patch_report_stride!=12u)))
                    throw std::logic_error("Source Dy PCM friction writeback range invalid");
                patches.pcm.candidates[source].pcm_report=report;
                return;
            }
            const auto manager=[&] {
                if(!pending.edge_contact_admission)return manifolds[source];
                const auto gu=frame_packed_[source].source&~native::gpu_dy_gu_manager_bit;
                if(gu>=manifolds.resident.gu.size())
                    throw std::logic_error("Admitted Gu contact lost its numerical source");
                return manifolds.resident.gu[gu];
            }();
            if(!manager.patch_count) {
                if(require_prepared)
                    throw std::logic_error(
                        "Resident Sc contact admission has no prepared manager");
                return;
            }
            if(manager.patch_offset>patches.size() ||
               manager.patch_count>patches.size()-manager.patch_offset)
                throw std::logic_error("Source Dy contact writeback range invalid");
            const auto prep=pending.edge_contact_admission?source:
                pending.edge_indexed_preps
                ?manifolds.resident.preps[manager.prep_index].manager_edge
                :manager.prep_index;
            const auto origin=prep<prep_count
                ?frame_packed_[prep]:SourceDyPackedContactPrepNative{};
            const bool resident=origin.pcm_edge()!=0xffffffffu;
            const auto report_first=pending.edge_contact_admission
                ?prep_count+manager.patch_offset-patches.pcm.size():manager.patch_offset;
            const bool resident_extent=pending.source_descriptors &&
                manager.patch_count==1u && resident;
            const std::size_t capacity=resident_extent
                ?patches[manager.patch_offset].contact_count
                :manager.contact_count;
            const auto source_begin=resident_extent
                ?manager.source_order_offset:manager.order_offset;
            if(source_begin>contact_forces.size() ||
               capacity>contact_forces.size()-source_begin)
                throw std::logic_error("Source Dy contact writeback range invalid");
            // PCM's patch reserves a window; its exact count comes
            // from the GPU result rather than the host manifold.
            std::size_t exact_contacts=capacity;
            std::uint32_t extent_report=0u;
            if(resident_extent)
                exact_contacts=read_pcm_extent(report_first,capacity,extent_report);
            const auto publication_begin=pending.device_admission
                ?device_normal_begin(report_first,exact_contacts):source_begin;
            std::size_t written=0u;
            for(std::size_t patch_index=manager.patch_offset;
                patch_index<manager.patch_offset+manager.patch_count;
                ++patch_index) {
                auto patch=patches[patch_index];
                constexpr std::uint32_t direct=0x80000000u;
                const std::size_t begin=resident
                    ?manager.source_order_offset:patch.order_offset&~direct;
                if(!resident && (patch.order_offset&direct)!=0u)
                    throw std::logic_error(
                        "Source CPU Gu patch unexpectedly has PCM contact order");
                const std::size_t limit=resident
                    ?contact_forces.size():contact_order.size();
                const auto count=resident_extent
                    ?exact_contacts:std::size_t(patch.contact_count);
                if(begin>limit || count>limit-begin ||
                   written>exact_contacts ||
                   count>exact_contacts-written)
                    throw std::logic_error(
                        "Source Dy contact patch order is invalid");
                if(resident) {
                    if(begin<source_begin ||
                       begin>source_begin+exact_contacts ||
                       count>source_begin+exact_contacts-begin)
                        throw std::logic_error("Source Dy contact writeback index invalid");
                    if(count && contact_forces.has_host_rows())
                        std::memcpy(contact_forces.data()+begin,
                            result_at(2u,result_offsets[2]+(publication_begin+begin-source_begin)*sizeof(float),
                                      count*sizeof(float)),count*sizeof(float));
                }else for(std::size_t k=0u;k<count;++k) {
                    const auto index=contact_order[begin+k];
                    if(index<source_begin ||
                       index>=source_begin+exact_contacts)
                        throw std::logic_error(
                            "Source Dy contact writeback index invalid");
                    if(contact_forces.has_host_rows())
                        std::memcpy(&contact_forces[index],
                            result_at(2u,result_offsets[2]+(publication_begin+index-source_begin)*4u,4u),4u);
                }
                if(resident_extent)
                    patch.contact_count=static_cast<std::uint32_t>(count);
                written+=count;
                const bool pcm_growth=(patch.broken&0x80000000u)!=0u;
                // The report retains contact extent and selected witness identity.
                std::uint32_t report=extent_report;
                if(!resident_extent && (pcm_growth || patch.anchor_count))
                    std::memcpy(&report,
                        result_at(4u,result_offsets[4]+
                            (report_first+patch_index-manager.patch_offset)*patch_report_stride,4u),4u);
                const auto anchor_count=pcm_growth?(report>>1u)&3u:
                    patch.anchor_count;
                const auto anchor_capacity=(patch.broken&native::gpu_dy_pcm_single_anchor)!=0u
                    ?1u:2u;
                if(anchor_count>anchor_capacity ||
                   (patch_report_stride!=12u && (patch.row_offset>friction_count ||
                    anchor_count*2u>friction_count-patch.row_offset)))
                    throw std::logic_error(
                        "Source Dy friction writeback range invalid");
                if(compact_friction) {
                    if(patch.row_offset&1u)
                        throw std::logic_error(
                            "Source Dy friction anchor range is misaligned");
                    if(anchor_count && anchor_impulses.has_host_rows()) {
                        const auto first=patch.row_offset/2u;
                        const auto stride=pending.anchor_result_stride;
                        const auto* records=result_at(3u,result_offsets[3]+first*stride,
                            anchor_count*stride);
                        for(std::size_t i=0u;i<anchor_count;++i)
                            std::memcpy(anchor_impulses.data()+first+i,records+i*stride,
                                sizeof(native::GpuDyFrictionAnchorImpulse));
                    }
                }else {
                    for(std::size_t k=patch.row_offset;
                        k<patch.row_offset+anchor_count*2u;++k) {
                        const auto* result=
                            result_at(3u,result_offsets[3]+k*16u,16u);
                        std::memcpy(&friction[k].tangent,result,12u);
                        std::memcpy(&friction[k].applied_force,result+12u,4u);
                    }
                }
                if(pcm_growth) {
                    patch.anchor_count=anchor_count;
                    patch.reserved=report;
                    patch.broken=report&1u;
                }else if(anchor_count)patch.broken=report&1u;
                patches.publish(patch_index,patch,report);
            }
            if(written!=exact_contacts)
                throw std::logic_error(
                    "Source Dy contact writeback omitted Gu rows");
        };
        {
        FYZZ_PROFILE_SCOPE("dy.contact_result_decode");
        if(pending.device_admission) {
            if(pending.compact_contact_admission) {
                const auto contact_sources=admitted_contact_sources();
                if(!pending.edge_contact_admission && contact_sources.size()!=
                    (manifolds.size()+31u)/32u)
                    throw std::logic_error(
                        "Resident Sc returned an invalid candidate admission mask");
                std::size_t admitted=0u;
                for(std::size_t word=0u;word<contact_sources.size();
                    ++word) {
                    std::uint32_t bits=contact_sources[word];
                    while(bits) {
                        const auto source=word*32u+std::countr_zero(bits);
                        publish_contact(source,true);
                        ++admitted;
                        bits&=bits-1u;
                    }
                }
                if(admitted>last_schedule_.device_admitted_descriptors)
                    throw std::logic_error(
                        "Resident Sc contact admission exceeds numerical responses");
                if(last_schedule_.device_manager_storage_bytes)
                    last_schedule_.device_manager_authored_count=admitted;
            } else {
                // Diagnostic callers retain the full typed response view.
                for(std::size_t i=0u;
                    i<last_schedule_.device_admitted_descriptors;++i) {
                    const std::uint32_t token=admitted_response_tokens_[i];
                    const auto type=token>>30u;
                    if(type==0u || type==2u)continue;
                    if(type!=3u)
                        throw std::logic_error(
                            "Resident Sc returned an invalid response token");
                    const auto index=token&0x3fffffffu;
                    publish_contact(index,false);
                }
            }
        }else for(const auto& task:tasks)
            for(std::size_t i=task.descriptor_begin;
                i<task.descriptor_end;++i) {
                const auto& desc=descriptors[i];
                if((desc.row_count&255u)==0u)publish_contact(desc.index,false);
            }
        }
        // Sc owns host motion; Dy retains device authorization only.
        const bool sc_motion_publication=device_world_motion && integration.mutation_owned();
        const bool mapped_motion=sc_motion_publication &&
            device_unconstrained_preparation && integrated_poses.empty();
        const auto mirror_actor=[&](std::size_t index,bool free_body,
                                    const SourceDyPackedIntegrationNative& record) {
            if(!(record.active&1u) ||
               (!device_world_motion && !device_unconstrained_preparation))return;
            const auto id=record.actor_slot;
            if(id>=actor_state_.size())
                throw std::logic_error("Dy result has no resident actor owner");
            auto& state=actor_state_[id];
            if(sc_motion_publication) {
                state|=actor_velocity_valid|actor_pose_valid;
                state&=~(actor_pose_mirror_valid|actor_sleep_mirror_valid);
                return;
            }
            auto& resident=actor_local_host_[id];
            if(device_world_motion) {
                if(free_body) {
                    const auto velocity=integration.read_free_velocity(index);
                    for(unsigned axis=0u;axis<3u;++axis)
                        resident.linear_velocity[axis]=
                            (actor_numerical_[id].shape_count_and_locks&(1u<<axis))
                                ?0.0f:velocity.linear_velocity[axis];
                    std::memcpy(resident.angular_velocity,
                                velocity.angular_velocity,
                                sizeof(resident.angular_velocity));
                }else {
                    std::memcpy(resident.linear_velocity,
                                bodies[index].linear_delta,
                                sizeof(resident.linear_velocity));
                    std::memcpy(resident.angular_velocity,
                                bodies[index].angular_state,
                                sizeof(resident.angular_velocity));
                }
                state|=actor_velocity_valid;
                last_schedule_.actor_publication_mirror_bytes+=24u;
            }
            if(device_unconstrained_preparation) {
                const auto& sleep=sleep_states[index];
                for(const auto component:sleep.linear_acc)
                    if(!std::isfinite(component))
                        throw std::overflow_error(
                            "Source GPU sleep linear accumulator is not finite");
                for(const auto component:sleep.angular_acc)
                    if(!std::isfinite(component))
                        throw std::overflow_error(
                            "Source GPU sleep angular accumulator is not finite");
                if(!std::isfinite(sleep.wake_counter) || sleep.wake_counter<0.0f)
                    throw std::overflow_error(
                        "Source GPU wake counter is not finite");
                resident.wake_counter=sleep.wake_counter;
                std::memcpy(resident.sleep_linear_acc,sleep.linear_acc,
                            sizeof(sleep.linear_acc));
                std::memcpy(resident.sleep_angular_acc,sleep.angular_acc,
                            sizeof(sleep.angular_acc));
                state|=actor_sleep_mirror_valid;
                last_schedule_.actor_publication_mirror_bytes+=28u;
            }
            if(device_world_motion) {
                const auto& pose=integrated_poses[index];
                std::memcpy(resident.world_position,pose.position,
                            sizeof(resident.world_position));
                std::memcpy(resident.world_orientation,pose.orientation,
                            sizeof(resident.world_orientation));
                state|=actor_pose_valid|actor_pose_mirror_valid;
                last_schedule_.actor_publication_mirror_bytes+=28u;
            }
        };
        const auto fetch_pose=[&](std::size_t index,std::size_t row,std::uint32_t active) {
            const auto* input=pose_data+row*sizeof(native::GpuDyIntegratedPose);
            auto& pose=integrated_poses[index];
            std::memcpy(&pose,input,sizeof(pose));
            const auto valid=pose.valid;
            if(valid==native::gpu_dy_integration_inactive &&
               (active&source_dy_conditional_integration_flag))
                return false;
            if(valid!=1u)
                throw std::overflow_error("Source Dy GPU integrateCore rejected a body");
            ++last_integrated_body_count_;
            return true;
        };
        const auto each_body_source=[&](auto&& visit) {
            if(pending.source_indexed_integration) {
                if(!sparse_candidate_ordinals_.empty()) {
                    for(const auto index:sparse_candidate_ordinals_)visit(index);
                }else {
                    visit_active_integration_prefix(integration.ownership(),
                        pending.active_prefix_end,pending.active_prefix_count,visit);
                }
            }else {
                const auto checked_visit=[&](std::uint32_t index) {
                    if(index>=bodies.size())
                        throw std::logic_error("Source Dy GPU body index invalid");
                    visit(index);
                };
                if(pending.readback_body_ordinals)
                    for(std::size_t i=0u;i<device_ordinals.size()/sizeof(std::uint32_t);++i)
                        checked_visit(device_body_index(i));
                else
                    for(std::size_t i=0u;i<body_ordinals.size();++i)
                        checked_visit(body_ordinals[i]);
            }
        };
        // One result ordinal governs motion publication and device authorization.
        const auto publish_body=[&](std::size_t index,bool free_body) {
            const auto& record=integration_record(index);
            if(device_world_motion && !(record.active&1u))return;
            const auto row=pending.source_indexed_integration && !integration_graph_capacity_
                ?record.pose_index:index;
            const bool has_pose=(free_body || (record.active&1u)) &&
                fetch_pose(index,row,record.active);
            if(!free_body &&
               (record.active&source_dy_conditional_integration_flag) &&
               !has_pose)return;
            if(device_unconstrained_preparation) {
                const auto* output=body_data+result_offsets[0]+row*52u;
                if(free_body)integration.publish_free_velocity(index,output);
                else std::memcpy(&bodies[index],output,24u);
                std::memcpy(&sleep_states[index],output+24u,
                            sizeof(native::GpuDySleepState));
            }else if(!free_body)
                std::memcpy(&bodies[index],
                    body_data+result_offsets[0]+index*48u,48u);
            mirror_actor(index,free_body,record);
        };
        {
            FYZZ_PROFILE_SCOPE("dy.motion_result_admission");
            if(mapped_motion) {
                last_integrated_body_count_=pending.active_body_count;
                if(pending.motion_report_offset) {
                    const auto* address=pose_data+
                        (pending.motion_report_offset-result_offsets[5]);
                    SourceDyMotionReportNative report;
                    std::memcpy(&report,address,sizeof(report));
                    if(report.rejected_ordinal!=std::numeric_limits<std::uint32_t>::max())
                        throw std::overflow_error(
                            "Source Dy GPU integrateCore rejected body "+
                            std::to_string(report.rejected_ordinal));
                    if(report.integrated_count>pending.active_body_count ||
                       report.deactivation_count>awake_sleep_candidate_count_ ||
                       report.deactivation_count>pending.active_body_count-report.integrated_count)
                        throw std::logic_error("Source Dy motion report exceeds numerical extent");
                    last_integrated_body_count_=report.integrated_count;
                    deactivated_motion_sources_.resize(report.deactivation_count);
                    if(report.deactivation_count)
                        std::memcpy(deactivated_motion_sources_.data(),
                            address-awake_sleep_candidate_count_*sizeof(std::uint32_t),
                            deactivated_motion_sources_.size()*sizeof(std::uint32_t));
                }
            }else {
                each_body_source([&](std::size_t index) {publish_body(index,false);});
                for(std::size_t index=bodies.size();index<integration.size();++index)
                    publish_body(index,true);
            }
        }
        if(device_unconstrained_preparation && pending.source_indexed_integration) {
            last_schedule_.device_preintegrated_bodies=last_integrated_body_count_;
            last_schedule_.device_sleep_bodies=last_integrated_body_count_;
        }
        for(const auto& dirty:pending_actor_locals_)
            actor_state_[dirty.first]|=actor_metadata_valid;
        last_transfer_bytes_={uploaded_bytes,pending.download_bytes};
        last_reused_pcm_contact_rows_=pending.compact_contact_admission
            ?admitted_pcm_rows:reused_pcm_rows;
        last_omitted_pcm_upload_bytes_=
            last_reused_pcm_contact_rows_*sizeof(native::GpuDyContactPoint);
        last_cpu_gu_geometry_bytes_=pending.cpu_gu_bytes;
        last_friction_anchor_upload_bytes_=compact_anchor_bytes;
        // The completed copy preserves the committed bank in the current allocation.
        history_relocation_pending_=false;
        history_result_ready_=true;
        last_friction_prepared_rows_=friction_count;
        // The device accepted each changed joint only after all source
        // task results and their lifetime checks were published.
        for(const auto slot:joint_source_dirty_)
            joint_source_valid_[slot]=1u;
        const auto source_count=pending.edge_indexed_preps
            ?pending.compact_contact_source_count:prep_count;
        last_contact_prep_upload_saving_=
            static_cast<std::int64_t>(source_count*
                sizeof(native::GpuDyContactPrepPair))-
            static_cast<std::int64_t>(
                prep_bytes+inline_body_bytes+
                last_schedule_.retained_friction_source_bytes);
        committed_integration_count_=integration.size();
        actor_numerical_committed_=true;
        contact_tables_committed_=last_schedule_.sc_pcm_preps;
        resident_schedule_committed_=last_schedule_.resident_wide_schedule;
        solved_since_commit_=true;
        if(mapped_motion) {
            motion_result_body_data_=body_data;
            motion_result_pose_data_=pose_data;
            motion_result_rows_=(result_offsets[1]-result_offsets[0])/52u;
            motion_result_source_indexed_=pending.source_indexed_integration;
            mapped_result_offsets_=result_offsets;
            mapped_anchor_result_stride_=pending.anchor_result_stride;
            mapped_result_dense_=dense_result;
            mapped_contact_ranges_={range_cache[2],range_cache[3],range_cache[4]};
            mapped_patch_report_stride_=patch_report_stride;
            motion_result_lease_.emplace(std::move(result));
        }else result_download_ranges_.clear();
    }
    native::GpuDyMotionResult motion_result(std::size_t index) const {
        if(!motion_result_lease_ || index>=committed_integration_count_)
            throw std::logic_error("Source Dy mapped motion result has no owner");
        native::GpuDyMotionResult out{};
        const auto& record=integration_record(index);
        if(!(record.active&1u))return out;
        const auto row=motion_result_source_indexed_ && !integration_graph_capacity_
            ?record.pose_index:index;
        if(row>=motion_result_rows_)
            throw std::logic_error("Source Dy mapped motion row exceeds readback");
        std::memcpy(&out.pose,motion_result_pose_data_+row*sizeof(out.pose),sizeof(out.pose));
        if(out.pose.valid==1u) {
            const auto* body=motion_result_body_data_+row*52u;
            std::memcpy(&out.velocity,body,sizeof(out.velocity));
            std::memcpy(&out.sleep,body+sizeof(out.velocity),sizeof(out.sleep));
        }
        return out;
    }
    native::GpuDyMotionResult consume_motion_result(std::size_t index) {
        const auto result=motion_result(index);
        const auto& record=integration_record(index);
        if(!(record.active&1u))return result;
        if(result.pose.valid==native::gpu_dy_integration_inactive &&
           (record.active&source_dy_conditional_integration_flag))return result;
        if(result.pose.valid!=1u)
            throw std::overflow_error("Source Dy GPU integrateCore rejected a body");
        auto& state=actor_state_[record.actor_slot];
        state|=actor_velocity_valid|actor_pose_valid;
        state&=~(actor_pose_mirror_valid|actor_sleep_mirror_valid);
        return result;
    }
    std::span<const std::uint8_t> contact_result(std::size_t section,
            std::size_t first,std::size_t count,std::size_t stride) const {
        if(!motion_result_lease_ || (section!=2u && section!=3u))
            throw std::logic_error("Source Dy mapped contact result has no owner");
        const auto begin=mapped_result_offsets_[section];
        const auto extent=(mapped_result_offsets_[section+1u]-begin)/stride;
        if(first>extent || count>extent-first)
            throw std::logic_error("Source Dy mapped contact result exceeds extent");
        auto cursor=mapped_contact_ranges_[section-2u];
        return result_window(mapped_result_dense_,cursor,
                             begin+first*stride,count*stride);
    }
    std::span<const std::uint8_t> normal_result(std::size_t patch,
            std::size_t first,std::size_t count) const {
        if(!motion_result_lease_)
            throw std::logic_error("Source Dy mapped normal result has no owner");
        if(mapped_patch_report_stride_>=8u) {
            const auto base=mapped_result_offsets_[4];
            const auto patches=(mapped_result_offsets_[5]-base)/mapped_patch_report_stride_;
            if(patch>=patches)
                throw std::logic_error("Device Dy normal result has no patch owner");
            auto cursor=mapped_contact_ranges_[2];
            std::uint32_t offset=0u;
            const auto bytes=result_window(mapped_result_dense_,cursor,base+patch*mapped_patch_report_stride_+4u,4u);
            std::memcpy(&offset,bytes.data(),sizeof(offset));
            first=offset;
        }
        return contact_result(2u,first,count,sizeof(float));
    }
    std::span<const std::uint8_t> anchor_result(std::size_t patch,
            std::size_t first,std::size_t count) const {
        if(!motion_result_lease_)
            throw std::logic_error("Source Dy mapped anchor result has no owner");
        if(mapped_patch_report_stride_==12u && count) {
            const auto base=mapped_result_offsets_[4];
            if(patch>=(mapped_result_offsets_[5]-base)/mapped_patch_report_stride_)
                throw std::logic_error("Device Dy anchor result has no patch owner");
            auto cursor=mapped_contact_ranges_[2];
            std::uint32_t offset=0u;
            const auto bytes=result_window(mapped_result_dense_,cursor,
                base+patch*mapped_patch_report_stride_+8u,4u);
            std::memcpy(&offset,bytes.data(),sizeof(offset));
            first=offset;
        }
        return contact_result(3u,first,count,mapped_anchor_result_stride_);
    }
    std::size_t anchor_result_stride() const noexcept {
        return mapped_anchor_result_stride_;
    }
    void read_friction_history(std::span<const std::uint32_t> edges,
            std::span<native::GpuDyFrictionHistoryRecord> records) {
        if(edges.size()!=records.size() || pending_solve_ || motion_result_lease_ ||
           history_result_ready_ || history_relocation_pending_)
            throw std::logic_error("Dy friction acquisition requires a committed numerical epoch");
        if(edges.empty())return;
        if(completed_history_epoch_==0u)
            throw std::logic_error("Dy has no committed friction history");
        std::vector<compute::DownloadSpan> downloads;
        downloads.reserve(edges.size());
        constexpr auto record_bytes=sizeof(native::GpuDyFrictionHistoryRecord);
        for(std::size_t i=0u;i<edges.size();++i) {
            if(edges[i]>=friction_history_live_slots_)
                throw std::out_of_range("Dy friction acquisition exceeds committed edge capacity");
            const auto address=friction_history_.getDevicePtr()+
                std::size_t(edges[i])*source_dy_friction_history_stride+
                (completed_history_epoch_&1u)*record_bytes;
            const auto mapped=addresses_.resolve(address,record_bytes);
            downloads.push_back({mapped.buffer,mapped.offset,&records[i],record_bytes,false});
        }
        stream_.fetch(downloads);
        for(const auto& record:records)
            if(record.epoch()!=completed_history_epoch_ || record.count()>2u)
                throw std::logic_error("Dy friction acquisition selected an obsolete edge record");
    }
    void release_motion_results() noexcept {
        result_download_ranges_.clear();
        mapped_result_dense_={};
        mapped_contact_ranges_={};
        motion_result_lease_.reset();
        motion_result_body_data_=nullptr;
        motion_result_pose_data_=nullptr;
        motion_result_rows_=0u;
    }
    std::size_t last_resident_pose_count() const noexcept {
        return last_resident_pose_count_;
    }
    std::size_t last_host_pose_upload_bytes() const noexcept {
        return last_host_pose_upload_bytes_;
    }
    bool has_awake_sleep_candidates() const noexcept {
        return awake_sleep_candidate_count_!=0u;
    }
    std::span<const std::uint32_t> deactivated_motion_sources() const noexcept {
        return deactivated_motion_sources_;
    }
    std::size_t last_integrated_body_count() const noexcept {
        return last_integrated_body_count_;
    }
    SourceDyLaunchStats last_schedule() const noexcept { return last_schedule_; }
    std::span<const std::uint32_t> admitted_response_tokens() const noexcept {
        return {admitted_response_tokens_.data(),
            std::min(admitted_response_tokens_.size(),
                     last_schedule_.device_admitted_descriptors)};
    }
    std::span<const std::uint32_t> admitted_contact_sources() const noexcept {
        return std::span<const std::uint32_t>{admitted_source_words_}.first(
            admitted_contact_word_count_);
    }
    std::span<const std::uint32_t> admitted_body_sources() const noexcept {
        return std::span<const std::uint32_t>{admitted_source_words_}.subspan(
            admitted_contact_word_count_,admitted_source_words_.size()-
            admitted_contact_word_count_-(admitted_contact_word_count_!=0u));
    }
    std::pair<std::size_t,std::size_t> last_transfer_bytes() const noexcept {
        return last_transfer_bytes_;
    }
    std::size_t last_reused_pcm_contact_rows() const noexcept {
        return last_reused_pcm_contact_rows_;
    }
    std::size_t last_omitted_pcm_upload_bytes() const noexcept {
        return last_omitted_pcm_upload_bytes_;
    }
    std::size_t last_cpu_gu_geometry_bytes() const noexcept {
        return last_cpu_gu_geometry_bytes_;
    }
    std::size_t last_upload_spans() const noexcept {
        return last_upload_spans_;
    }
    std::size_t last_friction_anchor_upload_bytes() const noexcept {
        return last_friction_anchor_upload_bytes_;
    }
    std::size_t last_friction_writeback_bytes() const noexcept {
        return last_friction_writeback_bytes_;
    }
    std::size_t last_friction_prepared_rows() const noexcept {
        return last_friction_prepared_rows_;
    }
    std::int64_t last_contact_prep_upload_saving() const noexcept {
        return last_contact_prep_upload_saving_;
    }
private:
    friend struct SourceScDeviceIslandFixture;
    std::size_t integration_record_slot(std::size_t ordinal) const noexcept {
        return integration_graph_capacity_ && ordinal>=integration_graph_count_
            ?integration_graph_capacity_+(ordinal-integration_graph_count_):ordinal;
    }
    SourceDyPackedIntegrationNative& integration_record(std::size_t ordinal) noexcept {
        return packed_integration_[integration_record_slot(ordinal)];
    }
    const SourceDyPackedIntegrationNative& integration_record(std::size_t ordinal) const noexcept {
        return packed_integration_[integration_record_slot(ordinal)];
    }
    template<class Visitor>
    void visit_active_integration_prefix(std::span<const std::uint64_t> ownership,
            std::size_t end,std::size_t count,Visitor&& visit) const {
        if(count==end) {
            for(std::size_t ordinal=0u;ordinal<end;++ordinal)visit(ordinal);
            return;
        }
        if(ownership.empty()) {
            for(std::size_t ordinal=0u;ordinal<end;++ordinal)
                if(integration_record(ordinal).active&1u)visit(ordinal);
            return;
        }
        for(std::size_t word=0u;word<(end+63u)/64u;++word) {
            for(auto bits=ownership[word];bits;bits&=bits-1u) {
                const auto ordinal=word*64u+std::countr_zero(bits);
                if(ordinal<end && (integration_record(ordinal).active&1u))
                    visit(ordinal);
            }
        }
    }

    // The authored mass frame and dynamics are two contiguous input ranges.
    static bool refresh_actor_metadata(SourceDyActorLocalNative& resident,
            const native::GpuDyBodyIntegrationInput& input,bool valid) {
        using Input=native::GpuDyBodyIntegrationInput;
        using Local=SourceDyActorLocalNative;
        constexpr auto frame_begin=offsetof(Input,mass_local_position);
        constexpr auto dynamics_begin=offsetof(Input,source_inverse_mass);
        constexpr auto frame_bytes=offsetof(Local,inverse_mass);
        constexpr auto metadata_bytes=offsetof(Local,linear_velocity);
        constexpr auto dynamics_bytes=metadata_bytes-frame_bytes;
        static_assert(offsetof(Input,source_shape_count)-frame_begin==frame_bytes &&
                      offsetof(Input,mass_local_orientation)-frame_begin==
                          offsetof(Local,orientation) &&
                      offsetof(Input,pending_linear_velocity_delta)-dynamics_begin==
                          dynamics_bytes &&
                      offsetof(Input,linear_damping)-dynamics_begin==
                          offsetof(Local,linear_damping)-frame_bytes &&
                      offsetof(Input,angular_damping)-dynamics_begin==
                          offsetof(Local,angular_damping)-frame_bytes &&
                      offsetof(Input,max_linear_speed_squared)-dynamics_begin==
                          offsetof(Local,max_linear_speed_squared)-frame_bytes &&
                      offsetof(Input,max_angular_speed_squared)-dynamics_begin==
                          offsetof(Local,max_angular_speed_squared)-frame_bytes &&
                      offsetof(Input,inverse_inertia_local)-dynamics_begin==
                          offsetof(Local,inverse_inertia_local)-frame_bytes &&
                      offsetof(Input,dynamics_flags)-dynamics_begin==
                          offsetof(Local,dynamics_flags)-frame_bytes);
        const auto* source=reinterpret_cast<const std::byte*>(&input);
        auto* target=reinterpret_cast<std::byte*>(&resident);
        if(valid && std::memcmp(target,source+frame_begin,frame_bytes)==0 &&
           std::memcmp(target+frame_bytes,source+dynamics_begin,dynamics_bytes)==0)
            return false;
        std::memcpy(target,source+frame_begin,frame_bytes);
        std::memcpy(target+frame_bytes,source+dynamics_begin,dynamics_bytes);
        return true;
    }

    static bool refresh_actor_pose(SourceDyActorLocalNative& resident,
            const native::GpuDyBodyIntegrationInput& input,bool valid) {
        constexpr auto source_offset=offsetof(native::GpuDyBodyIntegrationInput,
                                              actor_position);
        constexpr auto target_offset=offsetof(SourceDyActorLocalNative,world_position);
        constexpr auto bytes=sizeof(SourceDyActorLocalNative)-target_offset;
        static_assert(sizeof(native::GpuDyBodyIntegrationInput)-source_offset==bytes &&
                      offsetof(native::GpuDyBodyIntegrationInput,actor_orientation)-
                          source_offset==offsetof(SourceDyActorLocalNative,world_orientation)-
                          target_offset);
        const auto* source=reinterpret_cast<const std::byte*>(&input)+source_offset;
        auto* target=reinterpret_cast<std::byte*>(&resident)+target_offset;
        if(valid && std::memcmp(target,source,bytes)==0)return false;
        std::memcpy(target,source,bytes);
        return true;
    }

    // Host updates preserve the GPU-owned dynamic velocity interval.
    void build_actor_local_uploads() {
        const auto by_actor=[](const auto& a,const auto& b){return a.first<b.first;};
        if(!std::is_sorted(pending_actor_locals_.begin(),pending_actor_locals_.end(),
                           by_actor))
            std::sort(pending_actor_locals_.begin(),pending_actor_locals_.end(),
                      by_actor);
        std::size_t packed=0u;
        for(const auto dirty:pending_actor_locals_) {
            if(packed && pending_actor_locals_[packed-1u].first==dirty.first)
                pending_actor_locals_[packed-1u].second|=dirty.second;
            else pending_actor_locals_[packed++]=dirty;
        }
        pending_actor_locals_.resize(packed);
        actor_local_uploads_.clear();
        constexpr std::array<std::size_t,5> boundary{
            0u,offsetof(SourceDyActorLocalNative,linear_velocity),
            offsetof(SourceDyActorLocalNative,wake_counter),
            offsetof(SourceDyActorLocalNative,world_position),
            sizeof(SourceDyActorLocalNative)};
        for(const auto& dirty:pending_actor_locals_) {
            const auto* host=reinterpret_cast<const std::byte*>(
                actor_local_host_.data()+dirty.first);
            const auto base=actor_locals_.getDevicePtr()+
                std::size_t(dirty.first)*sizeof(SourceDyActorLocalNative);
            for(std::size_t field=0u;field<4u;++field) {
                if((dirty.second&(1u<<field))==0u)continue;
                const auto offset=boundary[field];
                const auto bytes=boundary[field+1u]-offset;
                const auto address=base+offset;
                const auto* source=host+offset;
                if(!actor_local_uploads_.empty()) {
                    auto& previous=actor_local_uploads_.back();
                    if(previous.destination+previous.bytes==address &&
                       static_cast<const std::byte*>(previous.data)+
                           previous.bytes==source) {
                        previous.bytes+=bytes;
                        continue;
                    }
                }
                actor_local_uploads_.push_back({address,source,bytes});
            }
        }
    }
    void reserve_actor_local_host_slots(std::size_t needed_actor_slots) {
        if(needed_actor_slots<=actor_local_host_.size() &&
           needed_actor_slots<=actor_state_.size())return;
        const auto prior=actor_local_host_.size();
        const auto capacity=std::max(needed_actor_slots,
            prior+std::max(prior,std::size_t(8u)));
        if(capacity>(std::numeric_limits<std::uint32_t>::max()-128u)/
                        sizeof(SourceDyActorLocalNative) ||
           capacity>max_view_/sizeof(SourceDyActorLocalNative))
            throw std::overflow_error(
                "Source Dy rigid actor local-pose pool exceeds GPU view");
        actor_local_host_.resize(capacity);
        actor_state_.resize(capacity,0u);
    }
    void reserve_actor_local_slots(std::size_t needed_actor_slots) {
        reserve_actor_local_host_slots(needed_actor_slots);
        if(needed_actor_slots>actor_local_capacity_) {
            const auto capacity=actor_local_host_.size();
            actor_locals_.allocateCopyPrefixAsync(
                capacity*sizeof(SourceDyActorLocalNative)+127u,
                actor_local_live_slots_*sizeof(SourceDyActorLocalNative),
                stream_,PX_FL);
            actor_local_capacity_=capacity;
        }
    }
    struct PendingSolve {
        native::GpuDyBodyView bodies{};
        std::span<native::GpuDyDistanceTask> tasks{};
        native::GpuDyOutputView<float> contact_forces{};
        std::span<native::GpuDyFrictionWriteback> friction{};
        native::GpuDyOutputView<native::GpuDyFrictionAnchorImpulse> anchor_impulses{};
        native::GpuDyContactPatchView patches{};
        native::GpuDyIntegrationView integration{};
        std::span<native::GpuDyIntegratedPose> integrated_poses{};
        std::span<native::GpuDySleepState> sleep_states{};
        std::span<const native::GpuDyDistanceDescriptor> descriptors{};
        native::GpuDyBodyOrdinalView body_ordinals{};
        std::span<const std::uint32_t> source_to_solver_row{};
        bool compact_contact_admission=false;
        bool source_indexed_integration=false;
        std::size_t active_prefix_end=0u,active_prefix_count=0u,active_body_count=0u;
        std::size_t response_capacity=0u;
        std::size_t task_capacity=0u,ordinal_capacity=0u;
        native::GpuDyContactManagerView manifolds{};
        std::span<const std::uint32_t> contact_order{};
        bool edge_indexed_preps=false,edge_contact_admission=false;
        std::size_t compact_contact_source_count=0u;
        std::size_t pcm_anchor_prefix=0u;

        std::array<std::size_t,6> result_offsets{};
        std::size_t output_bytes=0u;
        bool device_admission=false;
        bool readback_device_task_records=true;
        bool readback_body_ordinals=true;
        bool source_descriptors=false;
        std::size_t device_header_offset=0u,device_error_offset=0u,motion_report_offset=0u;
        std::size_t friction_count=0u;
        std::size_t uploaded_bytes=0u,download_bytes=0u,cpu_gu_bytes=0u,reused_pcm_rows=0u;
        std::size_t compact_anchor_bytes=0u,prep_bytes=0u;
        std::size_t inline_body_bytes=0u;
        bool compact_friction=false;
        std::size_t patch_report_stride=4u;
        std::size_t anchor_result_stride=sizeof(native::GpuDyFrictionAnchorImpulse);
        bool device_unconstrained_preparation=false;
        bool device_world_motion=false;
    };
    std::optional<PendingSolve> pending_solve_{};
    // Sc borrows the completed numerical rows through postSolver.
    std::optional<compute::Context::ReadbackLease> motion_result_lease_;
    const std::uint8_t* motion_result_body_data_=nullptr;
    const std::uint8_t* motion_result_pose_data_=nullptr;
    std::size_t motion_result_rows_=0u;
    bool motion_result_source_indexed_=false;
    std::array<std::size_t,6> mapped_result_offsets_{};
    std::size_t mapped_anchor_result_stride_=sizeof(native::GpuDyFrictionAnchorImpulse);
    std::span<const std::uint8_t> mapped_result_dense_{};
    // Immutable range hints shared by the contact publication readers.
    std::array<std::size_t,3> mapped_contact_ranges_{};
    std::size_t mapped_patch_report_stride_=4u;
    std::vector<compute::DownloadSpan> deferred_result_downloads_;
    struct ResultDownloadRange {
        std::size_t begin,end;
        std::span<const std::uint8_t> mapped{};
    };
    std::vector<ResultDownloadRange> result_download_ranges_;
    std::span<const std::uint8_t> result_window(
            std::span<const std::uint8_t> dense,std::size_t& cached,
            std::size_t offset,std::size_t bytes) const {
        if(!bytes)return {};
        if(result_download_ranges_.empty()) {
            if(offset>dense.size() || bytes>dense.size()-offset)
                throw std::logic_error("Dy result exceeds mapped extent");
            return dense.subspan(offset,bytes);
        }
        const auto contains=[&](const auto& range) {
            return offset>=range.begin && offset<=range.end &&
                   bytes<=range.end-offset;
        };
        if(!contains(result_download_ranges_[cached])) {
            if(cached+1u<result_download_ranges_.size() &&
               contains(result_download_ranges_[cached+1u])) {
                ++cached;
            }else {
                const auto it=std::upper_bound(result_download_ranges_.begin(),
                    result_download_ranges_.end(),offset,
                    [](auto value,const auto& range){return value<range.begin;});
                if(it==result_download_ranges_.begin() || !contains(*(it-1)))
                    throw std::logic_error("Dy admitted result was excluded by its witness");
                cached=static_cast<std::size_t>(it-result_download_ranges_.begin()-1u);
            }
        }
        const auto& range=result_download_ranges_[cached];
        return range.mapped.subspan(offset-range.begin,bytes);
    }
    enum class Launch : std::uint32_t {
        Fused, Prepare, Partition=3u, Motion, Integrate, PublishErrors,
        FreeBodies, Color, InitializeBodies, BuildPartitionTiles,
        PublishAndFreeBodies, CompactIntegrate, CompactPrepare, Independent
    };
    struct WorkTile {
        std::uint32_t task,begin,end,reserved=0u;
    };
    static_assert(sizeof(WorkTile)==16u);
    struct TileRange {
        std::size_t begin=0u,count=0u;
        std::uint32_t iterations=0u;
        std::size_t dispatch_begin=0u;
    };

    void build_device_launch_plan(
        std::span<const native::GpuDyDistanceTask> tasks,
        std::span<const native::GpuDyDistanceDescriptor> descriptors,
        std::uint32_t partition_count,std::uint32_t response_capacity,
        std::uint32_t ordinals,std::uint32_t bodies,
        bool resident_admission,std::size_t task_capacity) {
        constexpr std::uint32_t threads=128u;
        constexpr std::uint32_t prep_managers=threads/4u;
        constexpr std::uint32_t wide_min=native::gpu_dy_wide_task_threshold;
        wide_tasks_.clear();
        tiles_.clear();
        partition_tiles_.clear();
        partition_output_count_=partition_dispatch_count_=0u;
        position_ends_.fill(false);
        wide_iterations_=0u;
        last_schedule_.device_colored_tasks=task_capacity;
        last_schedule_.device_colored_descriptors=response_capacity;
        last_schedule_.max_partition_groups=task_capacity?1u:0u;
        if(resident_admission) {
            // The host supplies numerical capacities, not runnable task
            // ranges. GPU Sc writes the compact tasks and their actual
            // count before device Dy dispatch, so unused slots cannot
            // enter the host's sequential task-range validation or
            // endpoint-degree analysis.
            degree_dynamic_.clear();
            degree_static_.clear();
            color_bounds_.clear();
            partition_endpoint_counts_.clear();
            fused_tiles_={0u,task_capacity};
            prep_tiles_={};
            body_tiles_={};
            return;
        }
        const bool has_wide_candidate=std::any_of(
            tasks.begin(),tasks.end(),[&](const auto& task) {
                return task.descriptor_end>=task.descriptor_begin &&
                    task.body_end>=task.body_begin &&
                    task.descriptor_end-task.descriptor_begin>=wide_min &&
                    task.body_end-task.body_begin>=wide_min;
            });
        if(has_wide_candidate) {
            degree_dynamic_.assign(bodies,0u);
            degree_static_.assign(bodies,0u);
            color_bounds_.assign(tasks.size(),0u);
            partition_endpoint_counts_.assign(tasks.size(),0u);
        }else {
            // Compact tasks are already GPU-colored. Do not zero or
            // rescan dense host endpoint-degree arrays for their launch.
            degree_dynamic_.clear();
            degree_static_.clear();
            color_bounds_.clear();
            partition_endpoint_counts_.clear();
        }
        fused_tiles_={0u,tasks.size()};
        prep_tiles_={};
        body_tiles_={};
        std::uint32_t descriptor_end=0u,partition_end=0u,body_end=0u;
        std::size_t partition_levels=0u;
        for(std::size_t task_id=0;task_id<tasks.size();++task_id) {
            const auto& task=tasks[task_id];
            if(task.descriptor_begin!=descriptor_end ||
               task.descriptor_end<descriptor_end ||
               task.descriptor_end>descriptors.size() ||
               task.partition_begin!=partition_end ||
               task.partition_end<partition_end ||
               task.partition_end>partition_count ||
               task.partition_end-partition_end!=
                   task.descriptor_end-descriptor_end ||
               task.body_begin!=body_end ||
               task.body_end<body_end || task.body_end>ordinals ||
               !task.position_iterations || task.position_iterations>255u ||
               task.velocity_iterations>255u)
                throw std::invalid_argument(
                    "Source device Dy task ranges are inconsistent");
            const auto count=task.descriptor_end-task.descriptor_begin;
            const auto writable=task.body_end-task.body_begin;
            // A task below either wide threshold always uses the
            // device-colored fused path; its host endpoint analysis
            // cannot change launch selection or partition semantics.
            if(count<wide_min || writable<wide_min) {
                descriptor_end=task.descriptor_end;
                partition_end=task.partition_end;
                body_end=task.body_end;
                continue;
            }
            last_schedule_.host_degree_scanned_descriptors+=count;
            std::size_t dynamic_edges=0u,static_edges=0u;
            for(std::uint32_t i=task.descriptor_begin;
                i<task.descriptor_end;++i) {
                const auto& desc=descriptors[i];
                const auto flags=desc.row_count&0x300u;
                if((desc.row_count&~0x3ffu)!=0u || !flags ||
                   (flags&0x100u && desc.row0>=bodies) ||
                   (flags&0x200u && desc.row1>=bodies))
                    throw std::invalid_argument(
                        "Sc device descriptor has invalid endpoint classification");
                if(flags==0x300u) {
                    ++dynamic_edges;
                    ++degree_dynamic_[desc.row0];
                    ++degree_dynamic_[desc.row1];
                }else {
                    ++static_edges;
                    const auto body=flags&0x100u?desc.row0:desc.row1;
                    ++degree_static_[body];
                }
            }
            // First-fit dynamic coloring can skip at most the colors
            // occupied by an edge's two endpoints. After that body
            // reserves its own static constraints in encounter order.
            // Taking the per-edge sum avoids combining unrelated global
            // maximum degrees, without computing any host color.
            std::size_t bound=0u;
            std::size_t max_dynamic_conflicts=0u;
            std::size_t max_static_degree=0u;
            for(std::uint32_t i=task.descriptor_begin;
                i<task.descriptor_end;++i) {
                const auto& desc=descriptors[i];
                const auto flags=desc.row_count&0x300u;
                if(flags==0x300u) {
                    // Dynamic edges color before static reservations.
                    // Count only dynamic-edge adjacency when estimating
                    // their guaranteed conflict-free first partition.
                    max_dynamic_conflicts=std::max(
                        max_dynamic_conflicts,
                        std::size_t(degree_dynamic_[desc.row0])+
                            degree_dynamic_[desc.row1]-1u);
                    const auto degree=std::size_t(degree_dynamic_[desc.row0])+
                                      degree_dynamic_[desc.row1]-1u;
                    const auto static_degree=std::max(
                        degree_static_[desc.row0],degree_static_[desc.row1]);
                    bound=std::max(bound,degree+static_degree);
                }else {
                    const auto body=flags&0x100u?desc.row0:desc.row1;
                    max_static_degree=std::max(
                        max_static_degree,
                        std::size_t(degree_static_[body]));
                    bound=std::max(bound,std::size_t(degree_static_[body]));
                }
            }
            // The integration ordinal list can omit bodies with
            // zero-response contact managers. Partitioning still
            // addresses those bodies, so count distinct dynamic
            // descriptor endpoints before retiring their degree data.
            std::size_t partition_endpoints=0u;
            const auto retire_endpoint=[&](std::uint32_t body) {
                if(degree_dynamic_[body] || degree_static_[body])
                    ++partition_endpoints;
                degree_dynamic_[body]=0u;
                degree_static_[body]=0u;
            };
            for(std::uint32_t i=task.descriptor_begin;
                i<task.descriptor_end;++i) {
                const auto& desc=descriptors[i];
                if(desc.row_count&0x100u)
                    retire_endpoint(desc.row0);
                if(desc.row_count&0x200u)
                    retire_endpoint(desc.row1);
            }
            partition_endpoint_counts_[task_id]=
                static_cast<std::uint32_t>(partition_endpoints);
            bound=std::min<std::size_t>(count,bound);
            color_bounds_[task_id]=static_cast<std::uint32_t>(bound);
            descriptor_end=task.descriptor_end;
            partition_end=task.partition_end;
            body_end=task.body_end;
            // The first dynamic partition is a maximal matching, so it
            // contains at least dynamic_edges/max_dynamic_conflicts
            // descriptors. Static constraints reserve colors afterward,
            // potentially skipping otherwise free low colors; they
            // contribute to the guarantee only for static-only tasks.
            // High-degree stars have many bodies but one useful lane per
            // color and must not create a quadratic tiled schedule.
            const std::size_t parallel_width=dynamic_edges
                ?(dynamic_edges-1u)/max_dynamic_conflicts+1u
                :static_edges?(static_edges-1u)/max_static_degree+1u:0u;
            const auto groups=(partition_endpoints+threads-1u)/threads;
            // Color count multiplied by conservative workgroups must not
            // exceed one tile per source descriptor. In particular, a
            // collection of connected high-degree hubs cannot amplify a
            // compact source graph into a quadratic upload and dispatch
            // schedule merely because its first matching is wide.
            if(writable<wide_min || count<wide_min ||
               parallel_width<threads || bound>std::size_t(count)/groups)
                continue;
            wide_tasks_.push_back(static_cast<std::uint32_t>(task_id));
            // Each color has at most one descriptor per dynamic
            // endpoint, including zero-response contact participants
            // omitted from the integration writeback ordinal stream.
            last_schedule_.max_partition_groups=std::max(
                last_schedule_.max_partition_groups,
                (partition_endpoints+threads-1u)/threads);
            partition_levels=std::max(partition_levels,bound);
            wide_iterations_=std::max(wide_iterations_,
                task.position_iterations+
                    std::max(task.velocity_iterations,1u));
            position_ends_[task.position_iterations-1u]=true;
        }
        if(descriptor_end!=descriptors.size() ||
           partition_end!=partition_count || body_end!=ordinals)
            throw std::invalid_argument(
                "Source device Dy task input stream is incomplete");
        if(wide_tasks_.empty())return;
        last_schedule_.wide_tasks=wide_tasks_.size();
        std::size_t wide_index=0u;
        for(std::size_t task=0;task<tasks.size();++task) {
            if(wide_index<wide_tasks_.size() &&
               task==wide_tasks_[wide_index])++wide_index;
            else tiles_.push_back({
                static_cast<std::uint32_t>(task),0u,0u});
        }
        fused_tiles_.count=tiles_.size();
        const auto append_tiles=[&](std::uint32_t task,
                                    std::uint32_t begin,
                                    std::uint32_t end,std::uint32_t step) {
            while(begin<end) {
                const auto next=begin+std::min(step,end-begin);
                tiles_.push_back({task,begin,next});
                begin=next;
            }
        };
        prep_tiles_.begin=tiles_.size();
        for(const auto id:wide_tasks_) {
            const auto& task=tasks[id];
            append_tiles(id,task.descriptor_begin,task.descriptor_end,
                         prep_managers);
        }
        prep_tiles_.count=tiles_.size()-prep_tiles_.begin;
        body_tiles_.begin=tiles_.size();
        for(const auto id:wide_tasks_) {
            const auto& task=tasks[id];
            append_tiles(id,task.body_begin,task.body_end,threads);
        }
        body_tiles_.count=tiles_.size()-body_tiles_.begin;
        // Endpoint degrees bound storage and command count. The GPU
        // generates exact tiles and dispatch arguments from color ends.
        partition_tiles_.resize(partition_levels);
        for(const auto id:wide_tasks_) {
            const auto& task=tasks[id];
            const auto endpoints=partition_endpoint_counts_[id];
            const auto tile_count=(std::size_t(endpoints)+threads-1u)/threads;
            for(std::uint32_t color=0u;color<color_bounds_[id];++color) {
                auto& range=partition_tiles_[color];
                range.count+=tile_count;
                range.iterations=std::max(range.iterations,
                    task.position_iterations+
                        std::max(task.velocity_iterations,1u));
            }
        }
        const auto max_groups=context_.device_info().max_workgroup_count[0];
        const auto narrow_tile=[](std::size_t value) {
            if(value>std::numeric_limits<std::uint32_t>::max())
                throw std::overflow_error("Device Dy partition reservation exceeds range");
            return static_cast<std::uint32_t>(value);
        };
        partition_header_begin_=tiles_.size();
        for(auto& range:partition_tiles_) {
            range.begin=partition_output_count_;
            range.dispatch_begin=partition_dispatch_count_;
            const auto chunks=(range.count-1u)/max_groups+1u;
            partition_output_count_+=range.count;
            partition_dispatch_count_+=chunks;
            tiles_.push_back({narrow_tile(range.begin),narrow_tile(range.count),
                              narrow_tile(range.dispatch_begin),narrow_tile(chunks)});
        }
        partition_task_begin_=tiles_.size();
        for(const auto task:wide_tasks_)
            tiles_.push_back({task,color_bounds_[task],
                narrow_tile((std::size_t(partition_endpoint_counts_[task])+
                             threads-1u)/threads),0u});
        last_schedule_.tile_bytes=tiles_.size()*sizeof(WorkTile);
        last_schedule_.device_partition_tile_bytes=
            partition_output_count_*sizeof(WorkTile);
    }

    void build_resident_launch_plan(native::GpuDyWideScheduleBounds bounds,
            std::size_t nodes,std::size_t responses,std::size_t task_capacity) {
        const auto max_groups=context_.device_info().max_workgroup_count[0];
        const auto wide_capacity=bounds.nodes/native::gpu_dy_wide_task_threshold;
        const auto body_groups=(std::size_t(bounds.nodes)+127u)/128u+wide_capacity;
        if(bounds.nodes>nodes || !wide_capacity || !bounds.stages || !bounds.iterations ||
           bounds.iterations>510u || bounds.stages>responses ||
           !task_capacity)
            throw std::logic_error("Resident Dy wide reservation is invalid");
        const auto narrow=[](std::size_t value) {
            if(value>std::numeric_limits<std::uint32_t>::max())
                throw std::overflow_error("Resident Dy schedule exceeds address space");
            return static_cast<std::uint32_t>(value);
        };
        const auto reserve=[&](TileRange& range,std::size_t count) {
            range={partition_output_count_,count,bounds.iterations,
                   partition_dispatch_count_};
            const auto chunks=(count-1u)/max_groups+1u;
            partition_output_count_+=count;
            partition_dispatch_count_+=chunks;
            tiles_.push_back({narrow(range.begin),narrow(count),
                              narrow(range.dispatch_begin),narrow(chunks)});
        };
        partition_header_begin_=0u;
        reserve(fused_tiles_,task_capacity);
        prep_tiles_={};
        reserve(body_tiles_,body_groups);
        // Wide colors and intervening local runs share a response-bounded
        // tile pool. Each stage reserves only its indirect commands.
        partition_tiles_.resize(bounds.stages);
        for(auto& range:partition_tiles_) {
            range={tiles_.size(),body_groups,bounds.iterations,
                   partition_dispatch_count_};
            const auto chunks=(body_groups-1u)/max_groups+1u;
            partition_dispatch_count_+=chunks;
            tiles_.push_back({0u,narrow(body_groups),
                              narrow(range.dispatch_begin),narrow(chunks)});
        }
        // A wide color of width w emits at most 2*floor(w/128) tiles.
        // Narrow runs contribute at most two tiles per wide color.
        const auto pool_capacity=static_cast<std::size_t>(
            std::min<std::uint64_t>(4ull*(responses/128u),
                std::uint64_t(bounds.stages)*body_groups));
        tiles_.push_back({narrow(partition_output_count_),narrow(pool_capacity),
                          0u,0u});
        partition_output_count_+=pool_capacity;
        // Compact cooperative and packed tiles share opposite ends of the
        // same reservation. Only their indirect argument ranges are distinct.
        const auto packed_capacity=(task_capacity-1u)/128u+1u;
        const auto packed_chunks=(packed_capacity-1u)/max_groups+1u;
        packed_tiles_={fused_tiles_.begin+fused_tiles_.count-1u,
                       packed_capacity,bounds.iterations,partition_dispatch_count_};
        tiles_.push_back({narrow(packed_tiles_.begin),narrow(packed_capacity),
                          narrow(packed_tiles_.dispatch_begin),narrow(packed_chunks)});
        partition_dispatch_count_+=packed_chunks;
        wide_iterations_=bounds.iterations;
        last_schedule_.resident_wide_schedule=true;
        last_schedule_.max_partition_groups=body_groups;
        last_schedule_.tile_bytes=tiles_.size()*sizeof(WorkTile);
        last_schedule_.device_partition_tile_bytes=
            pool_capacity*sizeof(WorkTile);
    }

    void build_launch_plan(std::span<const native::GpuDyDistanceTask> tasks,
                           std::span<const std::uint32_t> partitions,
                           std::uint32_t descriptors,std::uint32_t ordinals) {
        constexpr std::uint32_t threads=128u;
        constexpr std::uint32_t prep_managers=threads/4u;
        // Tile only when one partition can supply four full groups.
        // Smaller tasks keep their partition dependencies in one group.
        constexpr std::uint32_t wide_min=native::gpu_dy_wide_task_threshold;
        wide_tasks_.clear();
        tiles_.clear();
        partition_tiles_.clear();
        partition_output_count_=partition_dispatch_count_=0u;
        position_ends_.fill(false);
        wide_iterations_=0u;
        last_schedule_.max_partition_groups=tasks.empty()?0u:1u;
        fused_tiles_={0u,tasks.size()};
        prep_tiles_={};
        body_tiles_={};
        std::uint32_t descriptor_end=0u, partition_end=0u, body_end=0u;
        std::size_t partition_levels=0u;
        for(std::size_t index=0;index<tasks.size();++index) {
            const auto& task=tasks[index];
            if(task.descriptor_begin!=descriptor_end || task.descriptor_end<descriptor_end ||
               task.descriptor_end>descriptors || task.partition_begin!=partition_end ||
               task.partition_end<partition_end || task.partition_end>partitions.size() ||
               task.body_begin!=body_end || task.body_end<body_end || task.body_end>ordinals ||
               !task.position_iterations || task.position_iterations>255u ||
               task.velocity_iterations>255u)
                throw std::invalid_argument("Source Dy task ranges are invalid");
            std::uint32_t width=0u;
            for(std::uint32_t i=task.partition_begin;i<task.partition_end;++i) {
                const auto end=partitions[i];
                if(end<descriptor_end || end>task.descriptor_end)
                    throw std::invalid_argument("Source Dy partition exceeds its task");
                width=std::max(width,end-descriptor_end);
                descriptor_end=end;
            }
            if(descriptor_end!=task.descriptor_end)
                throw std::invalid_argument("Source Dy partitions do not cover their task");
            partition_end=task.partition_end;
            body_end=task.body_end;
            if(width<wide_min)continue;
            wide_tasks_.push_back(static_cast<std::uint32_t>(index));
            last_schedule_.max_partition_groups=std::max(
                last_schedule_.max_partition_groups,(std::size_t(width)+threads-1u)/threads);
            partition_levels=std::max(partition_levels,
                std::size_t(task.partition_end-task.partition_begin));
            wide_iterations_=std::max(wide_iterations_,
                task.position_iterations+std::max(task.velocity_iterations,1u));
            position_ends_[task.position_iterations-1u]=true;
        }
        if(descriptor_end!=descriptors || body_end!=ordinals || partition_end!=partitions.size())
            throw std::invalid_argument("Source Dy tasks do not cover their inputs");
        if(wide_tasks_.empty())return;
        last_schedule_.wide_tasks=wide_tasks_.size();

        std::size_t wide_index=0u;
        for(std::size_t index=0;index<tasks.size();++index) {
            if(wide_index<wide_tasks_.size() && index==wide_tasks_[wide_index])
                ++wide_index;
            else
                tiles_.push_back({static_cast<std::uint32_t>(index),0u,0u});
        }
        fused_tiles_.count=tiles_.size();
        const auto append_tiles=[&](std::uint32_t task,std::uint32_t begin,
                                    std::uint32_t end,std::uint32_t stride) {
            while(begin<end) {
                const auto next=begin+std::min(stride,end-begin);
                tiles_.push_back({task,begin,next});
                begin=next;
            }
        };
        prep_tiles_.begin=tiles_.size();
        for(const auto id:wide_tasks_) {
            const auto& task=tasks[id];
            append_tiles(id,task.descriptor_begin,task.descriptor_end,prep_managers);
        }
        prep_tiles_.count=tiles_.size()-prep_tiles_.begin;
        body_tiles_.begin=tiles_.size();
        for(const auto id:wide_tasks_) {
            const auto& task=tasks[id];
            append_tiles(id,task.body_begin,task.body_end,threads);
        }
        body_tiles_.count=tiles_.size()-body_tiles_.begin;

        // Count and scatter once in relative partition order. Every
        // iteration reuses these same work tiles and task ordinals.
        partition_tiles_.resize(partition_levels);
        const auto for_partitions=[&](auto&& visit) {
            for(const auto id:wide_tasks_) {
                const auto& task=tasks[id];
                auto begin=task.descriptor_begin;
                for(auto i=task.partition_begin;i<task.partition_end;++i) {
                    visit(id,partition_tiles_[i-task.partition_begin],begin,partitions[i]);
                    begin=partitions[i];
                }
            }
        };
        for_partitions([&](std::uint32_t id,TileRange& range,
                           std::uint32_t begin,std::uint32_t end) {
            range.count+=(std::size_t(end-begin)+threads-1u)/threads;
            const auto& task=tasks[id];
            range.iterations=std::max(range.iterations,
                task.position_iterations+std::max(task.velocity_iterations,1u));
        });
        auto end=tiles_.size();
        for(auto& range:partition_tiles_) {
            range.begin=end;
            end+=range.count;
            range.count=0u;
        }
        tiles_.resize(end);
        for_partitions([&](std::uint32_t id,TileRange& range,
                           std::uint32_t begin,std::uint32_t end) {
            while(begin<end) {
                const auto next=begin+std::min(threads,end-begin);
                tiles_[range.begin+range.count++]={id,begin,next};
                begin=next;
            }
        });
        last_schedule_.tile_bytes=tiles_.size()*sizeof(WorkTile);
    }

    bool update_partition_dispatch_storage(std::size_t bytes) {
        const bool contract=partition_dispatch_working_set_.should_contract(
            bytes,partition_dispatch_capacity_);
        if(bytes<=partition_dispatch_capacity_ && !contract)return false;
        const auto next=bytes?context_.create_buffer(
            bytes,compute::MemoryPlacement::DeviceLocal):0u;
        try {
            if(partition_dispatch_buffer_)stream_.retire_root(partition_dispatch_buffer_);
        }catch(...) {
            if(next)context_.retire_buffer(next);
            throw;
        }
        partition_dispatch_buffer_=next;
        partition_dispatch_capacity_=bytes;
        partition_dispatch_working_set_.reset();
        return true;
    }

    void upload_retained_friction_sources(
            std::span<const native::GpuDyRetainedFrictionCandidate> candidates) {
        if(candidates.empty()) {
            if(retained_frame_input_.direct())
                retained_frame_input_.observe_idle();
            else if(retained_sources_.getSize() &&
                    retained_sources_working_set_.should_contract(
                        0u,retained_sources_.getSize())) {
                retained_sources_.deallocateDeferred();
                retained_sources_working_set_.reset();
            }
            return;
        }
        const auto bytes=source_allocation_bytes(
            candidates.size(),sizeof(native::GpuDyRetainedFrictionCandidate));
        if(bytes>max_view_ ||
           bytes>std::numeric_limits<std::uint32_t>::max()-127u)
            throw std::out_of_range("Retained friction source exceeds device view");
        if(retained_frame_input_.direct()) {
            retained_source_address_=retained_frame_input_.write(
                candidates.data(),bytes);
            return;
        }
        const auto required=bytes+127u;
        const auto previous_capacity=retained_sources_.getSize();
        if(retained_sources_working_set_.should_contract(required,previous_capacity))
            retained_sources_.resizeCopyPrefixAsync(required,0u,stream_,PX_FL);
        else
            retained_sources_.allocateCopyPrefixAsync(required,0u,stream_,PX_FL);
        if(retained_sources_.getSize()!=previous_capacity)
            retained_sources_working_set_.reset();
        retained_source_address_=retained_sources_.getDevicePtr();
        auto& uploads=stream_.upload_scratch();
        uploads.push_back({retained_source_address_,candidates.data(),bytes});
        stream_.queue_uploads(uploads);
    }

    compute::Context& context_;
    CudaDeviceAddressMap& addresses_;
    SourceSapDmaNative& stream_;
    physx::PxgCudaBuffer arena_,friction_history_,previous_friction_history_;
    physx::PxgCudaBuffer actor_locals_;
    physx::PxgCudaBuffer joint_sources_;
    physx::PxgCudaBuffer retained_sources_;
    physx::PxgCudaBuffer contact_prep_sources_,contact_material_sources_,pcm_patch_sources_;
    physx::PxgCudaBuffer integration_records_,actor_numerical_sources_;
    SourceFrameInputArenaNative retained_frame_input_;
    NativeGpuDyShaders shaders_{};
    std::optional<NativeGpuDyShaders> convex_shaders_;
    std::array<compute::PipelineId,static_cast<std::size_t>(NativeGpuDyStage::Count)>
        pipelines_{},convex_pipelines_{};

    static constexpr bool hull_integration(NativeGpuDyStage stage) noexcept {
        return stage==NativeGpuDyStage::PackedContact ||
               stage==NativeGpuDyStage::PackedLocalContact ||
               stage==NativeGpuDyStage::PackedHostContact ||
               stage==NativeGpuDyStage::PackedLocalPoint ||
               stage==NativeGpuDyStage::PackedHostPoint ||
               stage==NativeGpuDyStage::PackedSinglePatch ||
               stage==NativeGpuDyStage::PackedJoint ||
               stage==NativeGpuDyStage::Auxiliary;
    }

    compute::PipelineId execution_pipeline(NativeGpuDyStage mode,bool convex) {
        convex=convex && hull_integration(mode);
        const auto index=static_cast<std::size_t>(mode);
        auto& id=(convex?convex_pipelines_:pipelines_)[index];
        if(id)return id;
        auto& shader=(convex?*convex_shaders_:shaders_)[index];
        constexpr std::array<const char*,static_cast<std::size_t>(NativeGpuDyStage::Count)> names{
            "dy.fused","dy.packed.contact","dy.wide","dy.auxiliary","dy.color","dy.tile_schedule",
            "dy.packed.joint","dy.independent.contact","dy.prepare","dy.wide.initial",
            "dy.packed.contact.local","dy.packed.contact.host",
            "dy.packed.point.local","dy.packed.point.host","dy.packed.single_patch",
            "dy.independent.joint"};
        constexpr std::array<const char*,static_cast<std::size_t>(NativeGpuDyStage::Count)> convex_names{
            "dy.convex.fused","dy.convex.packed.contact","dy.convex.wide","dy.convex.auxiliary",
            "dy.convex.color","dy.convex.tile_schedule","dy.convex.packed.joint",
            "dy.convex.independent.contact","dy.convex.prepare","dy.convex.wide.initial",
            "dy.convex.packed.contact.local","dy.convex.packed.contact.host",
            "dy.convex.packed.point.local","dy.convex.packed.point.host","dy.convex.packed.single_patch",
            "dy.convex.independent.joint"};
        const char* label=(convex?convex_names:names)[index];
        compute::ComputePipelineDesc desc{};
        desc.storage_buffer_binding_count=16u;
        // Dy suballocations share native resources; descriptor kinds must agree.
        desc.storage_buffer_views.assign(desc.storage_buffer_binding_count,
            compute::StorageBufferViewKind::RawReadWrite);
        desc.push_constant_bytes=128u;
        desc.shader=std::move(shader);
        const bool metrics=std::getenv("FYZZXYZZY_PIPELINE_METRICS")!=nullptr;
        if(metrics) {
            std::fprintf(stderr,"FYZZXYZZY_METRIC suite=dy pipeline=%s phase=compile_begin shader_bytes=%zu\n",
                         label,desc.shader.bytes.size());
            std::fflush(stderr);
        }
        const auto begin=std::chrono::steady_clock::now();
        try {
            id=context_.create_compute_pipeline(desc);
        }catch(...) {
            shader=std::move(desc.shader);
            throw;
        }
        if(metrics) {
            const auto ms=std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-begin).count();
            std::fprintf(stderr,"FYZZXYZZY_METRIC suite=dy pipeline=%s phase=compile_end wall_ms=%.3f\n",
                         label,ms);
            std::fflush(stderr);
        }
#if defined(FYZZXYZZY_PROFILE_GPU)
        context_.set_pipeline_profile_label(id,label);
#endif
        return id;
    }
    std::size_t alignment_=0u;
    std::uint64_t max_view_=0u;
    compute::BufferId input_upload_buffer_=0u;
    std::size_t input_upload_capacity_=0u;
    FrameWorkingSet input_working_set_,arena_working_set_;
    FrameWorkingSet retained_sources_working_set_;
    FrameWorkingSet contact_prep_device_working_set_,contact_material_device_working_set_,
                    pcm_patch_device_working_set_;
    FrameWorkingSet sparse_candidate_working_set_;
    FrameWorkingSet contact_prep_working_set_,contact_material_working_set_,
                    host_anchor_working_set_,cpu_gu_manager_working_set_,
                    manager_seed_working_set_,explicit_manager_source_working_set_,
                    friction_map_working_set_,integration_working_set_,
                    velocity_working_set_,force_working_set_,pose_working_set_;
    std::vector<std::uint32_t> admitted_response_tokens_;
    std::span<std::uint32_t> admitted_source_words_{};
    std::size_t admitted_contact_word_count_=0u;
    std::span<const SourceDyPackedContactPrepNative> frame_packed_;
    std::uint64_t resident_pcm_material_revision_=0u;
    std::vector<SourceDyPackedContactPrepNative> packed_;
    std::vector<SourceDyContactMaterialNative> contact_materials_;
    struct HostAnchorInput {
        std::uint32_t patch,prep;
    };
    std::vector<HostAnchorInput> host_anchor_inputs_;
    std::vector<std::uint32_t> cpu_gu_managers_;
    std::vector<SourceDyManagerSeedNative> manager_seeds_;
    std::vector<native::GpuDyContactManifold> explicit_manager_sources_;
    const native::GpuDyRetainedFrictionCandidate* prewitness_retained_source_data_=nullptr;
    std::size_t prewitness_retained_source_count_=0u;
    CudaDeviceAddressMap::Address retained_source_address_=0u;
    std::vector<SourceDyPackedIntegrationNative> packed_integration_;
    std::size_t integration_graph_capacity_=0u,integration_graph_count_=0u;
    std::vector<std::uint64_t> integration_ownership_;
    struct ResidentIntegrationPrefix {
        std::uint64_t actor_order_epoch=0u;
        std::size_t count=0u,graph_count=0u;
    } resident_integration_prefix_{};
    std::vector<std::uint32_t> integration_transient_ordinals_,integration_recheck_,
        deactivated_motion_sources_;
    std::size_t conditional_motion_count_=0u,awake_sleep_candidate_count_=0u;
    std::uint32_t integration_inactive_flags_=0u;
    std::vector<SourceSapUpload> integration_record_uploads_;
    std::size_t committed_integration_count_=0u;
    FrameWorkingSet integration_device_working_set_,actor_numerical_device_working_set_;
    std::vector<SourceDyActorNumericalNative> actor_numerical_;
    std::vector<std::uint8_t> actor_numerical_valid_;
    std::vector<std::uint32_t> actor_numerical_dirty_;
    std::vector<SourceSapUpload> actor_numerical_uploads_;
    bool actor_numerical_committed_=false;
    std::vector<std::uint32_t> sparse_candidate_ordinals_;
    std::vector<SourceDyHostPoseNative> host_poses_;
    std::vector<SourceDyActorLocalNative> actor_local_host_;
    enum ActorState : std::uint8_t {
        actor_metadata_valid=1u,
        actor_velocity_valid=2u,
        actor_pose_valid=4u,
        actor_prewitness_metadata=8u,
        actor_prewitness_pose=16u,
        actor_prewitness_staged=32u,
        actor_pose_mirror_valid=64u,
        actor_sleep_mirror_valid=128u,
        actor_prewitness_mask=actor_prewitness_metadata|actor_prewitness_pose|
            actor_prewitness_staged
    };
    std::vector<std::uint8_t> actor_state_;
    std::vector<float> prepared_velocity_components_,force_mod_components_;
    std::vector<std::pair<std::uint32_t,std::uint8_t>> pending_actor_locals_;
    std::vector<SourceSapUpload> actor_local_uploads_;
    std::size_t actor_local_capacity_=0u,actor_local_live_slots_=0u;
    std::vector<native::GpuDyJointInput> joint_source_host_;
    std::vector<std::uint8_t> joint_source_valid_;
    std::vector<std::uint32_t> joint_row_source_seen_;
    std::uint32_t joint_row_source_epoch_=0u;
    std::uint64_t resident_joint_admission_revision_=0u;
    std::vector<native::GpuDyJointSource> relocated_joint_records_;
    std::vector<std::uint32_t> joint_row_address_init_;
    std::vector<std::uint32_t> joint_source_dirty_,local_joint_rows_,local_normal_managers_,
                               friction_row_map_;
    std::vector<std::uint32_t> joint_source_late_upload_slots_;
    std::vector<std::uint32_t> prewitness_joint_source_slots_;
    bool prewitness_joint_authored_updates_=false;
    std::vector<std::uint32_t> prewitness_actor_slots_;
    std::size_t first_resident_joint_actor_=std::numeric_limits<std::size_t>::max();
    std::size_t resident_joint_actor_end_=0u;
    std::size_t prewitness_actor_local_upload_bytes_=0u;
    std::size_t prewitness_actor_local_upload_spans_=0u;
    std::size_t prewitness_actor_metadata_reuses_=0u;
    std::size_t prewitness_joint_source_upload_bytes_=0u;
    std::size_t prewitness_joint_source_upload_spans_=0u;
    std::vector<SourceSapUpload> joint_source_uploads_;
    std::size_t joint_source_capacity_=0u,joint_source_live_slots_=0u;
    struct InlineBodySlot {
        std::uint32_t epoch=0u,index=0u;
    };
    std::vector<native::GpuDyContactPrepBody> inline_bodies_;
    std::vector<InlineBodySlot> inline_body_slots_;
    std::uint32_t inline_body_epoch_=0u;
    struct PcmManagerLayout {
        std::uint64_t sequence=0u;
        std::size_t prep_count=0u,manager_count=0u,contact_rows=0u,friction_rows=0u;
        std::size_t reused_rows=0u,normal_bound=0u,exclusive_rows=0u,local_rows=0u,
                    friction_bytes=0u,shared_basis_bytes=0u;
        std::size_t first_immovable=0u,immovable_end=0u,immovable_refs=0u,
                    dynamic_refs=0u,single_anchors=0u;
        bool pending_refs=false,single_point=false;
    };
    PcmManagerLayout resident_pcm_layout_{};
    std::vector<std::uint32_t> wide_tasks_;
    std::vector<std::uint32_t> degree_dynamic_,degree_static_,color_bounds_;
    std::vector<std::uint32_t> partition_endpoint_counts_;
    std::vector<WorkTile> tiles_;
    std::vector<TileRange> partition_tiles_;
    TileRange fused_tiles_,packed_tiles_,prep_tiles_,body_tiles_;
    std::size_t partition_output_count_=0u,partition_dispatch_count_=0u;
    std::size_t partition_header_begin_=0u,partition_task_begin_=0u;
    compute::BufferId partition_dispatch_buffer_=0u;
    std::size_t partition_dispatch_capacity_=0u;
    FrameWorkingSet partition_dispatch_working_set_;
    std::array<std::uint64_t,16> resident_schedule_layout_{};
    std::array<std::uint64_t,4> resident_manager_seed_layout_{};
    std::array<std::uint64_t,2> resident_patch_seed_layout_{};
    std::array<std::uint64_t,2> resident_pcm_prep_storage_{},resident_pcm_material_storage_{};
    bool contact_tables_committed_=false;
    std::vector<SourceSapUpload> contact_source_uploads_;
    bool resident_schedule_committed_=false,solved_since_commit_=false;
    std::array<bool,255> position_ends_{};
    std::uint32_t wide_iterations_=0u;
    SourceDyLaunchStats last_schedule_{};
    // Actual packed device upload and ordered readback byte counts.
    std::pair<std::size_t,std::size_t> last_transfer_bytes_{};
    std::size_t last_friction_writeback_bytes_=0u;
    std::size_t last_integrated_body_count_=0u;
    std::size_t last_resident_pose_count_=0u;
    std::size_t last_host_pose_upload_bytes_=0u;
    std::size_t last_reused_pcm_contact_rows_=0u;
    std::size_t last_omitted_pcm_upload_bytes_=0u;
    std::size_t last_cpu_gu_geometry_bytes_=0u;
    std::size_t last_upload_spans_=0u;
    std::size_t last_friction_anchor_upload_bytes_=0u;
    std::size_t friction_history_capacity_=0u,friction_history_live_slots_=0u;
    std::uint64_t history_epoch_=0u,completed_history_epoch_=0u;
    bool history_result_ready_=false,history_relocation_pending_=false;
    std::size_t last_friction_prepared_rows_=0u;
    std::int64_t last_contact_prep_upload_saving_=0;
};

} // namespace fyzz::physx_gpu
