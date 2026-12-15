// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "fyzzxyzzy/world.h"
#include "fyzzxyzzy/convex.h"

#include <algorithm>
#include <atomic>
#include <array>
#include <bit>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <cmath>
#include <limits>
#include <memory>
#include <map>
#include <mutex>
#include <optional>
#include <exception>
#include <functional>
#include <stop_token>
#include <thread>
#include <span>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace fyzz::native {
// Native source callers retain these identifiers while the public World
// API uses the same canonical threshold report types and storage.
using ::fyzz::ForceThresholdChange;
using ::fyzz::ForceThresholdKey;
using ::fyzz::ForceThresholdReport;


// The exact rigid friction saturation expression from
// DySolverConstraints.cpp::{solveContact,solveContact_BStatic}.
// The original FMin(maxDyn,FMax(-maxDyn,candidate)) is defined even
// when a compliant spring makes maxDyn negative. This belongs to the
// production solver's source math, not a second test-only solver.
inline float source_contact_friction_limit(
    float candidate,float max_dynamic,bool saturated) noexcept {
    return saturated
        ? std::min(max_dynamic,std::max(-max_dynamic,candidate))
        : candidate;
}

// Source correspondence: BpBroadPhaseSap / BpBroadPhaseIntegerAABB.
// The scene exclusively owns actors, encoded bounds, overlap history and reports.
// An overlap candidate is not a narrowphase contact or a solved constraint.
struct Pair {
    BodyId a = 0;
    BodyId b = 0;
    friend bool operator==(const Pair&, const Pair&) = default;
    friend bool operator<(const Pair& lhs, const Pair& rhs) {
        return lhs.a < rhs.a || (lhs.a == rhs.a && lhs.b < rhs.b);
    }
};

// PxgAABBManager's native scene-facing shape input. Actor identity and
// authored geometry remain owned by this Scene. GPU SAP retains its own
// original volume-handle, AABB and projection history across updates.
// This is a borrowed per-update view, not an alternate simulation state.
struct GpuBroadphaseBox {
    enum class Motion : std::uint8_t { Static, Dynamic, Kinematic };
    ShapeId id=0;
    Vec3 position{}, half_extents{};
    Quat orientation{};
    float contact_offset=0.0f;
    Motion motion=Motion::Static;
    Transform local_pose{};
    ShapeId next_shape=std::numeric_limits<ShapeId>::max();
    std::uint32_t geometry_kind=0;
    std::uint32_t convex_vertex_offset=0;
    std::uint32_t convex_vertex_count=0;
    float convex_margin_half_extent=0.f;
    float capsule_half_height=0.f;
};

// Source PxgCudaBroadPhaseSap::fetchBroadPhaseResults produces the two
// completed actor-pair streams. The GPU source owner maps source volume
// handles to native scene actor IDs, purges duplicate records and retains
// both result arrays through this publication. No CPU broadphase oracle
// is accepted or consulted by this path.
struct GpuBroadphaseReports {
    std::span<const Pair> found;
    std::span<const Pair> lost;
    bool overflow=false;
    // Source SAP was rebuilt from zero previous GPU endpoints.
    // 'found' is the COMPLETE original BP overlap membership, not a
    // delta against previous Sc contacts (which omit non-dynamic pairs).
    bool full_rebuild=false;
    // A resident producer publishes complete finite membership on authored
    // refiltering. Ordinary frames retain the original delta contract.
    bool device_finite_membership=false;
    std::span<const Pair> finite_membership{};
};
// Source-ordered numerical coefficients depend on authored inputs, not
// on the current GPU PCM witness or physical touch.
struct GpuDyPairMaterial {
    float rest_distance=0.0f,pair_slop=0.0f;
    float max_contact_impulse=0.0f,max_penetration_bias=0.0f;
    float restitution=0.0f,damping=0.0f;
    float static_friction=0.0f,dynamic_friction=0.0f;
    bool acceleration_spring=false,disable_friction=false;
    bool disable_strong_friction=false,prepared=false;
};
struct GpuDyCandidateSource {
    GpuDyPairMaterial material{};
    Pair material_shapes{};
    std::uint32_t retained_first=0u,retained_count=0u;
    std::uint32_t friction_history_mask=0u,friction_eligible_mask=0u;
    bool resident_history=false,retained_full=false,probe_history=false;
    // Written for admitted managers by the completed numerical solve.
    std::uint32_t pcm_report=0u;
};
// Gu PCM contacts remain keyed by Sc's original contact-manager EdgeIndex.
// These are borrowed per-frame views; GPU state belongs to the same Sc edge.
struct GpuPcmBoxPair {
    ShapeId first=0,second=0;
    std::uint32_t edge=0;
    bool reset_cache=false;
    // One sphere witness, a bounded rounded/support manifold, or box clipping.
    std::uint32_t candidate_capacity=16u;
    // Infinite planes have no finite ElementSim geometry buffer. The
    // device sphere/box pair carries plane height and contact offset.
    bool plane_pair=false;
    float plane_height=0.0f;
    float contact_distance=0.0f;
    // Prior-touch seed for a cache reset, not a publication snapshot.
    bool previously_touching=false;
    // Sc classifies this bounded primitive manager. Its packed Gu
    // contact occupies the original PCM ordinal in the device stream;
    // general managers in the same batch remain GPU-owned.
    bool candidate_complete=false;
    bool host_generated=false;
    bool early_host_normal=false;
    // Stable finite manager identity is independent of refresh ordinal.
    bool routing_retained=false;
    // The producer has already authored this manager's native route.
    bool manager_route=false;
};
enum class GpuPcmTouchTransition : std::uint32_t {
    None=0,Found=1,Persists=2,Lost=3
};
struct GpuPcmBoxWorldPoint {
    Vec3 position{};
    float separation=0.0f;
};
// The same 84-byte Gu record is authored by bounded CPU primitives,
// published by the GPU PCM shader, and consumed by GPU Dy. Sc receives
// GPU records directly in its result arena without a second host copy.
// Packed counts: cached [0:2], status [3:5], selected [6:8],
// regenerated [9], emitted [10:12], touch transition [13:14].
struct GpuPcmBoxResult {
    std::uint32_t edge=0;
    std::uint32_t packed_counts=0;
    Vec3 normal{};
    std::array<GpuPcmBoxWorldPoint,4> points{};

    std::uint32_t cached_count() const noexcept {
        return packed_counts&7u;
    }
    std::uint32_t status() const noexcept {
        return (packed_counts>>3u)&7u;
    }
    std::uint32_t selected_and_regenerated() const noexcept {
        return ((packed_counts>>6u)&7u) |
            (((packed_counts>>9u)&1u)<<31u);
    }
    std::uint32_t count() const noexcept {
        return (packed_counts>>10u)&7u;
    }
    GpuPcmTouchTransition touch_transition() const noexcept {
        return static_cast<GpuPcmTouchTransition>((packed_counts>>13u)&3u);
    }
    void set_primitive(std::uint32_t count,bool previously_touching) noexcept {
        const std::uint32_t transition=count
            ?(previously_touching?2u:1u)
            :(previously_touching?3u:0u);
        packed_counts=count | (count<<6u) | (1u<<9u) |
            (count<<10u) | (transition<<13u);
    }
};
static_assert(sizeof(GpuPcmBoxWorldPoint)==16u);
static_assert(std::is_trivially_copyable_v<GpuPcmBoxResult> &&
              std::is_standard_layout_v<GpuPcmBoxResult> &&
              sizeof(GpuPcmBoxResult)==84u &&
              offsetof(GpuPcmBoxResult,packed_counts)==4u &&
              offsetof(GpuPcmBoxResult,normal)==8u &&
              offsetof(GpuPcmBoxResult,points)==20u);
// Transient source Dy 1D PGS buffer ABI. Original Sc actor IDs and
// task ownership remain with Scene; the GPU consumes resolved row slots.
struct GpuDyDistanceBody {
    float linear_delta[3]{};
    float angular_state[3]{};
    float motion_linear_delta[3]{};
    float motion_angular_state[3]{};
    float inverse_mass=0.0f;
    // Sc's world-motion result occupies the same first 48 bytes as the
    // standalone Dy delta return. Inverse mass remains the input tail.
    Vec3 final_linear_velocity() const noexcept {
        return {linear_delta[0],linear_delta[1],linear_delta[2]};
    }
    Vec3 final_angular_velocity() const noexcept {
        return {angular_state[0],angular_state[1],angular_state[2]};
    }
    Vec3 position_linear_velocity() const noexcept {
        return {motion_linear_delta[0],motion_linear_delta[1],motion_linear_delta[2]};
    }
    Vec3 position_angular_velocity() const noexcept {
        return {motion_angular_state[0],motion_angular_state[1],motion_angular_state[2]};
    }
};
static_assert(sizeof(GpuDyDistanceBody)==52u);
// Numerical extents need host storage only when the client owns rows.
template<class T>
class GpuDyOutputView {
public:
    GpuDyOutputView()=default;
    explicit GpuDyOutputView(std::size_t count):count_(count) {}
    GpuDyOutputView(std::span<T> rows):rows_(rows),count_(rows.size()) {}
    template<class Range>
        requires std::is_constructible_v<std::span<T>,Range&>
    GpuDyOutputView(Range& rows):GpuDyOutputView(std::span<T>{rows}) {}
    std::size_t size() const noexcept {return count_;}
    std::size_t size_bytes() const noexcept {return count_*sizeof(T);}
    bool empty() const noexcept {return count_==0u;}
    bool has_host_rows() const noexcept {return rows_.size()==count_;}
    T* data() const noexcept {return rows_.data();}
    T& operator[](std::size_t i) const {
        if(i>=rows_.size())throw std::logic_error("Dy output has no host row");
        return rows_[i];
    }
private:
    std::span<T> rows_{};
    std::size_t count_=0u;
};
using GpuDyBodyView=GpuDyOutputView<GpuDyDistanceBody>;
// Host task order borrows actor ownership; explicit numerical clients supply ordinals.
class GpuDyOrdinalView {
public:
    using Loader=std::uint32_t (*)(const void*,std::size_t);
    GpuDyOrdinalView()=default;
    GpuDyOrdinalView(std::span<const std::uint32_t> rows)
        :rows_(rows),count_(rows.size()) {}
    template<class Range>
        requires std::is_constructible_v<std::span<const std::uint32_t>,Range&>
    GpuDyOrdinalView(Range& rows)
        :GpuDyOrdinalView(std::span<const std::uint32_t>{rows}) {}
    GpuDyOrdinalView(std::size_t count,const void* owner,Loader loader)
        :count_(count),owner_(owner),loader_(loader) {
        if(!owner_ || !loader_)throw std::invalid_argument("Dy ordinal view lacks owner");
    }
    std::size_t size() const noexcept {return count_;}
    bool empty() const noexcept {return count_==0u;}
    bool generated() const noexcept {return loader_!=nullptr;}
    const std::uint32_t* data() const noexcept {return rows_.data();}
    std::uint32_t operator[](std::size_t i) const {
        if(i>=count_)throw std::out_of_range("Dy task ordinal exceeds extent");
        return loader_?loader_(owner_,i):rows_[i];
    }
private:
    std::span<const std::uint32_t> rows_{};
    std::size_t count_=0u;
    const void* owner_=nullptr;
    Loader loader_=nullptr;
};
using GpuDyBodyOrdinalView=GpuDyOrdinalView;
// Source-indexed dynamic bodies share one integration slot, regardless
// of whether their accurate component admits a numerical solver task.
inline constexpr std::uint32_t gpu_dy_source_indexed_integration=0x200u;
// Sleep-ready integration depends on the accurate component's activity.
inline constexpr std::uint32_t gpu_dy_conditional_integration=0x400u;
// A dormant source initializes sleep state only on admitted integration.
inline constexpr std::uint32_t gpu_dy_wake_integration=0x800u;
// Actor-local metadata and pose already belong to this source epoch.
inline constexpr std::uint32_t gpu_dy_staged_actor_local=0x1000u;
inline constexpr std::uint32_t gpu_dy_resident_actor_metadata=0x2000u;
// Sc motion publication authorizes these fields until an authored edit.
inline constexpr std::uint32_t gpu_dy_reuse_actor_pose=0x4000u;
inline constexpr std::uint32_t gpu_dy_reuse_actor_velocity=0x8000u;
inline constexpr std::uint32_t gpu_dy_reuse_actor_sleep=0x20000000u;
inline constexpr std::uint32_t gpu_dy_actor_motion_mask=
    gpu_dy_reuse_actor_pose|gpu_dy_reuse_actor_velocity|gpu_dy_reuse_actor_sleep;
inline constexpr std::uint32_t gpu_dy_velocity_components=63u;
inline constexpr std::uint32_t gpu_dy_all_motion_dirty=
    gpu_dy_actor_motion_mask|gpu_dy_velocity_components;
inline constexpr std::uint32_t gpu_dy_force_mask_present=0x10000000u;
inline constexpr unsigned gpu_dy_force_mask_shift=16u;
inline constexpr std::uint32_t gpu_dy_force_component_mask=0xfffu;
inline constexpr std::uint32_t gpu_dy_force_source_mask=
    gpu_dy_force_mask_present|(gpu_dy_force_component_mask<<gpu_dy_force_mask_shift);
struct GpuDyActorMetadataView {
    std::span<const std::uint8_t> state{};
    std::uint8_t valid_mask=0u,pose_mask=0u,velocity_mask=0u,staged_mask=0u;
    std::span<const std::uint8_t> numerical_valid{};
    bool numerical_contains(BodyId id) const noexcept {
        return id<numerical_valid.size() && numerical_valid[id]!=0u;
    }
    bool has(BodyId id,std::uint8_t mask) const noexcept {
        return mask && id<state.size() && (state[id]&mask)==mask;
    }
    bool contains(BodyId id) const noexcept {return has(id,valid_mask);}
    bool staged(BodyId id) const noexcept {return has(id,staged_mask);}
    std::uint32_t reusable_motion(BodyId id,std::uint32_t dirty) const noexcept {
        return ((has(id,pose_mask)?gpu_dy_reuse_actor_pose:0u)|
                (has(id,velocity_mask)?gpu_dy_reuse_actor_velocity:0u)|
                (has(id,valid_mask) && has(id,velocity_mask)
                    ?gpu_dy_reuse_actor_sleep:0u))&~dirty;
    }
};
inline constexpr std::uint32_t gpu_dy_integration_inactive=2u;
// DyBodyCoreIntegrator::integrateCore inputs.
struct GpuDyBodyIntegrationInput {
    float position[3]{},orientation[4]{};
    float linear_velocity[3]{},angular_velocity[3]{};
    float sqrt_inverse_inertia[9]{};
    std::uint32_t lock_flags=0u;
    float seconds=0.0f;
    std::uint32_t active=0u;
    // Sc actor index before source-owner lowering; ElementSim volume
    // handle in the GPU descriptor after source admission.
    std::uint32_t source_element=0xffffffffu;
    float mass_local_position[3]{};
    float mass_local_orientation[4]{0.0f,0.0f,0.0f,1.0f};
    std::uint32_t source_shape_count=0;
    // Stable Sc actor identity, independent of transient Dy row indices.
    std::uint32_t source_actor=0xffffffffu;
    float source_inverse_mass=0.0f;
    float linear_damping=0.0f,angular_damping=0.0f;
    float max_linear_speed_squared=0.0f,max_angular_speed_squared=0.0f;
    float inverse_inertia_local[3]{};
    std::uint32_t dynamics_flags=0u;
    float pending_linear_velocity_delta[3]{},pending_linear_acceleration[3]{};
    float pending_angular_velocity_delta[3]{},pending_angular_acceleration[3]{};
    float wake_counter=0.0f;
    float sleep_linear_acc[3]{},sleep_angular_acc[3]{};
    std::uint32_t counted_interactions=0u;
    // Sc actor frame for device-resident Dy motion admission.
    float actor_position[3]{},actor_orientation[4]{0.0f,0.0f,0.0f,1.0f};
};
static_assert(sizeof(GpuDyBodyIntegrationInput)==284u &&
              offsetof(GpuDyBodyIntegrationInput,lock_flags)==88u &&
              offsetof(GpuDyBodyIntegrationInput,mass_local_position)==104u &&
              offsetof(GpuDyBodyIntegrationInput,mass_local_orientation)==116u &&
              offsetof(GpuDyBodyIntegrationInput,source_shape_count)==132u &&
              offsetof(GpuDyBodyIntegrationInput,source_actor)==136u &&
              offsetof(GpuDyBodyIntegrationInput,source_inverse_mass)==140u &&
              offsetof(GpuDyBodyIntegrationInput,linear_damping)==144u &&
              offsetof(GpuDyBodyIntegrationInput,dynamics_flags)==172u &&
              offsetof(GpuDyBodyIntegrationInput,pending_linear_velocity_delta)==176u &&
              offsetof(GpuDyBodyIntegrationInput,wake_counter)==224u &&
              offsetof(GpuDyBodyIntegrationInput,counted_interactions)==252u &&
              offsetof(GpuDyBodyIntegrationInput,actor_position)==256u &&
              offsetof(GpuDyBodyIntegrationInput,actor_orientation)==268u);
// Retained ordinal identity contains no stable actor properties.
inline constexpr std::uint32_t gpu_dy_shape_target=0x40000000u;
struct GpuDySourceIdentity {
    std::uint32_t active=0u,source_actor=0xffffffffu;
};
static_assert(sizeof(GpuDySourceIdentity)==8u);
// Shape addressing is consumed during admission.
struct GpuDyIntegrationSource {
    std::uint32_t active=0u,source_actor=0xffffffffu;
    std::uint32_t source_element=0xffffffffu,source_shape_count=0u;
};
static_assert(sizeof(GpuDyIntegrationSource)==16u);
struct GpuDyActorNumericalProperties {
    std::uint32_t lock_flags=0u,counted_interactions=0u;
};
// An empty ownership view denotes a dense source range.
inline bool gpu_dy_source_owned(std::span<const std::uint64_t> ownership,
                                std::size_t ordinal) noexcept {
    return ownership.empty() ||
        (ownership[ordinal/64u]&(std::uint64_t{1}<<(ordinal%64u)))!=0u;
}
struct GpuDyIntegratedVelocity {
    float linear_velocity[3]{},angular_velocity[3]{};
};
static_assert(sizeof(GpuDyIntegratedVelocity)==24u);

// Sc sources supply authored fields on demand; explicit numerical clients
// supply their own payload. Both feed the same numerical packer.
struct GpuDyScheduledIntegrationPrefix {
    std::span<const std::uint32_t> dirty_ordinals{};
    std::uint64_t actor_order_epoch=0u;
    std::size_t count=0u;
    std::size_t first_actor=std::numeric_limits<std::size_t>::max(),actor_end=0u;
    bool complete=false,shape_targets=false,positive_mass=true,retains_records=false;
};
class GpuDyIntegrationView {
public:
    using Loader=void (*)(const void*,const GpuDyIntegrationSource&,
                          float,bool,GpuDyBodyIntegrationInput&);
    using MassLoader=float (*)(const void*,const GpuDyIntegrationSource&);
    using NumericalLoader=GpuDyActorNumericalProperties (*)(
        const void*,const GpuDyIntegrationSource&);
    using VelocityMask=std::uint32_t (*)(const void*,BodyId);
    using AdmissionLoader=GpuDyIntegrationSource (*)(const void*,std::size_t,
                                                     GpuDyActorMetadataView);
    GpuDyIntegrationView()=default;
    GpuDyIntegrationView(std::span<GpuDyBodyIntegrationInput> inputs)
        : explicit_(inputs) {}
    template<class Range>
        requires std::is_constructible_v<std::span<GpuDyBodyIntegrationInput>,Range&>
    GpuDyIntegrationView(Range& inputs):explicit_(inputs) {}
    GpuDyIntegrationView(std::span<GpuDySourceIdentity> sources,
                         std::span<GpuDyIntegratedVelocity> free_velocities,
                         const void* owner,float seconds,bool staging,Loader loader,
                         MassLoader mass_loader,NumericalLoader numerical_loader,
                         std::span<const std::uint64_t> ownership={},
                         VelocityMask velocity_mask=nullptr,
                         AdmissionLoader admission_loader=nullptr,
                         bool source_indexed=false,
                         GpuDyScheduledIntegrationPrefix scheduled_prefix={},
                         std::span<GpuDySourceIdentity> independent_sources={})
        : sources_(sources),independent_sources_(independent_sources),
          free_velocities_(free_velocities),ownership_(ownership),
          owner_(owner),seconds_(seconds),staging_(staging),loader_(loader),
          mass_loader_(mass_loader),numerical_loader_(numerical_loader),
          velocity_mask_(velocity_mask),admission_loader_(admission_loader),
          source_indexed_(source_indexed),scheduled_prefix_(scheduled_prefix) {
        if(!loader_ || !mass_loader_ || !numerical_loader_ || !owner_ ||
           free_velocities_.size()>sources_.size() ||
           (!independent_sources_.empty() &&
            (staging_ || !source_indexed_ || !ownership_.empty() || !free_velocities_.empty())) ||
           (staging_ && (!free_velocities_.empty() || !ownership_.empty() || admission_loader_)) ||
           (!staging_ && !admission_loader_) ||
           (!ownership_.empty() && ownership_.size()!=(sources_.size()+63u)/64u))
            throw std::invalid_argument("Invalid Dy integration source view");
        const auto tail=sources_.size()%64u;
        if(!ownership_.empty() && tail && (ownership_.back()>>tail))
            throw std::logic_error("Dy numerical ownership exceeds source extent");
    }
    std::size_t size() const noexcept {
        return loader_?sources_.size()+independent_sources_.size():explicit_.size();
    }
    bool empty() const noexcept {return size()==0u;}
    float frame_seconds() const noexcept {return loader_?seconds_:0.0f;}
    bool mutation_owned() const noexcept {return velocity_mask_!=nullptr;}
    bool source_indexed(std::size_t body_count) const noexcept {
        if(loader_)return source_indexed_;
        return std::any_of(explicit_.begin(),explicit_.begin()+body_count,
            [](const auto& input) {
                return (input.active&gpu_dy_source_indexed_integration)!=0u;
            });
    }
    std::uint32_t authored_velocity_components(BodyId id) const {
        if(!velocity_mask_ || staging_)
            throw std::logic_error("Dy velocity components lack an authored owner");
        return velocity_mask_(owner_,id);
    }
    std::span<const std::uint64_t> ownership() const noexcept {return ownership_;}
    GpuDyScheduledIntegrationPrefix scheduled_prefix() const noexcept {return scheduled_prefix_;}
    float record_seconds(std::size_t i) const noexcept {
        return loader_?0.0f:explicit_[i].seconds;
    }
    GpuDyIntegrationSource source(std::size_t i) const noexcept {
        if(loader_) {
            if(!gpu_dy_source_owned(ownership_,i))return {};
            const auto& identity=source_identity(i);
            return {identity.active,identity.source_actor};
        }
        const auto& a=explicit_[i];
        return {a.active,a.source_actor,a.source_element,a.source_shape_count};
    }
    float inverse_mass(std::size_t i,const GpuDyIntegrationSource& a) const {
        return loader_?mass_loader_(owner_,a):explicit_[i].source_inverse_mass;
    }
    GpuDyActorNumericalProperties numerical_properties(
        std::size_t i,const GpuDyIntegrationSource& a) const {
        if(loader_)return numerical_loader_(owner_,a);
        return {explicit_[i].lock_flags,explicit_[i].counted_interactions};
    }
    bool materializes_admission() const noexcept {return admission_loader_!=nullptr;}
    GpuDyIntegrationSource admission_source(std::size_t i,GpuDyActorMetadataView metadata) const {
        return admission_loader_?admission_loader_(owner_,i,metadata):source(i);
    }
    void publish_admission(std::size_t i,const GpuDyIntegrationSource& a,
                           bool shape_resolved) const noexcept {
        if(admission_loader_) {
            source_identity(i)={a.active|(a.source_shape_count?gpu_dy_shape_target:0u),
                                a.source_actor};
        }else if(shape_resolved && !loader_) {
            auto& out=explicit_[i];
            out.active=a.active;
            out.source_element=a.source_element;
            out.source_shape_count=a.source_shape_count;
        }
    }
    const GpuDyBodyIntegrationInput& authored(
        std::size_t i,const GpuDyIntegrationSource& source,
        GpuDyBodyIntegrationInput& scratch) const {
        if(!loader_)return explicit_[i];
        if(!gpu_dy_source_owned(ownership_,i))
            throw std::logic_error("Dy authored payload has no numerical owner");
        loader_(owner_,source,seconds_,staging_,scratch);
        return scratch;
    }
    const GpuDyBodyIntegrationInput& authored(
        std::size_t i,GpuDyBodyIntegrationInput& scratch) const {
        return authored(i,source(i),scratch);
    }
    void publish_free_velocity(std::size_t i,const void* output) const {
        const auto* data=static_cast<const std::byte*>(output);
        if(loader_) {
            auto& v=free_velocity(i);
            std::memcpy(&v,data,sizeof(v));
        }else {
            auto& v=explicit_[i];
            std::memcpy(v.linear_velocity,data,12u);
            std::memcpy(v.angular_velocity,data+12u,12u);
        }
    }
    GpuDyIntegratedVelocity read_free_velocity(std::size_t i) const {
        if(loader_)return free_velocity(i);
        const auto& v=explicit_[i];
        GpuDyIntegratedVelocity result{};
        std::copy_n(v.linear_velocity,3u,result.linear_velocity);
        std::copy_n(v.angular_velocity,3u,result.angular_velocity);
        return result;
    }
private:
    GpuDySourceIdentity& source_identity(std::size_t i) const noexcept {
        return i<sources_.size()?sources_[i]:independent_sources_[i-sources_.size()];
    }
    GpuDyIntegratedVelocity& free_velocity(std::size_t i) const {
        const auto begin=sources_.size()-free_velocities_.size();
        if(i<begin || i>=sources_.size())
            throw std::logic_error("Dy free velocity has no source slot");
        return free_velocities_[i-begin];
    }
    std::span<GpuDyBodyIntegrationInput> explicit_{};
    std::span<GpuDySourceIdentity> sources_{},independent_sources_{};
    std::span<GpuDyIntegratedVelocity> free_velocities_{};
    std::span<const std::uint64_t> ownership_{};
    const void* owner_=nullptr;
    float seconds_=0.0f;
    bool staging_=false;
    Loader loader_=nullptr;
    MassLoader mass_loader_=nullptr;
    NumericalLoader numerical_loader_=nullptr;
    VelocityMask velocity_mask_=nullptr;
    AdmissionLoader admission_loader_=nullptr;
    bool source_indexed_=false;
    GpuDyScheduledIntegrationPrefix scheduled_prefix_{};
};
struct GpuDyIntegratedPose {
    float position[3]{},orientation[4]{};
    std::uint32_t valid=0u;
};
static_assert(sizeof(GpuDyIntegratedPose)==32u);
struct GpuDySleepState {
    float linear_acc[3]{},angular_acc[3]{},wake_counter=0.0f;
};
static_assert(sizeof(GpuDySleepState)==28u &&
              offsetof(GpuDySleepState,wake_counter)==24u);
struct GpuDyMotionResult {
    GpuDyIntegratedVelocity velocity;
    GpuDyIntegratedPose pose;
    GpuDySleepState sleep;
};
struct GpuDyJointRow {
    float axis[3]{},angular_a[3]{},angular_b[3]{};
    float inverse_mass_a=0.0f,inverse_mass_b=0.0f;
    std::uint32_t reserved=0u;
    float constant=0.0f,unbiased_constant=0.0f;
    float velocity_multiplier=0.0f,applied_force=0.0f;
};
static_assert(sizeof(GpuDyJointRow)==64u &&
              offsetof(GpuDyJointRow,constant)==48u &&
              offsetof(GpuDyJointRow,applied_force)==60u);
// Source-ordered Sc joint admission. Rigid actor frames come from the
// resident Dy BodyId pool; static endpoint frames are authored inputs.
struct GpuDyJointInput {
    float local_a_position[3]{},local_a_orientation[4]{};
    float local_b_position[3]{},local_b_orientation[4]{};
    float actor_a_position[3]{},actor_a_orientation[4]{};
    float actor_b_position[3]{},actor_b_orientation[4]{};
    float center_a[3]{},center_b[3]{};
    float distance_length=0.0f;
    std::uint32_t kind=0u;
    // Stable ScConstraintSim identity, independent of solver row order.
    std::uint32_t source_slot=0xffffffffu,source_generation=0u;
    std::uint32_t rigid_a=0xffffffffu,rigid_b=0xffffffffu;
};
static_assert(sizeof(GpuDyJointInput)==160u &&
              offsetof(GpuDyJointInput,actor_a_position)==56u &&
              offsetof(GpuDyJointInput,actor_b_position)==84u &&
              offsetof(GpuDyJointInput,center_a)==112u &&
              offsetof(GpuDyJointInput,center_b)==124u &&
              offsetof(GpuDyJointInput,kind)==140u &&
              offsetof(GpuDyJointInput,source_slot)==144u &&
              offsetof(GpuDyJointInput,source_generation)==148u &&
              offsetof(GpuDyJointInput,rigid_a)==152u &&
              offsetof(GpuDyJointInput,rigid_b)==156u);
// Scene GPU contact indices address Sc candidates; CPU PGS contact
// indices address Gu manifolds. GPU joint indices address compact sources;
// CPU and explicit numerical joint indices address row ranges.
struct GpuDyDistanceDescriptor {
    std::uint32_t index=0,row0=0,row1=0,row_count=0;
};
static_assert(sizeof(GpuDyDistanceDescriptor)==16u);
// Host-ordered admission supplies numerical endpoint and row ordinals.
struct GpuDyJointSource {
    std::uint32_t row0=0xffffffffu,row1=0xffffffffu,row_count=0u;
    std::uint32_t row_offset=0u;
    std::uint32_t source_slot=0xffffffffu,source_generation=0u;
};
static_assert(sizeof(GpuDyJointSource)==24u &&
              offsetof(GpuDyJointSource,row_offset)==12u &&
              offsetof(GpuDyJointSource,source_slot)==16u);
struct GpuDyDistanceTask {
    std::uint32_t descriptor_begin=0,descriptor_end=0;
    std::uint32_t partition_begin=0,partition_end=0;
    std::uint32_t body_begin=0,body_end=0;
    std::uint32_t position_iterations=0,velocity_iterations=0;
    std::uint32_t error=0u;
};
static_assert(sizeof(GpuDyDistanceTask)==36u);
// Stable Sc edge identities and typed Dy numerical table bounds.
// Complete candidate graphs use BodyId endpoints; explicit numerical
// subgraphs use solver-node ordinals.
struct GpuDyIslandEdge {
    std::uint32_t edge_index=0;
    std::uint32_t node_a=0xffffffffu,node_b=0xffffffffu;
    std::uint32_t source_index=0,kind=0;
};
static_assert(sizeof(GpuDyIslandEdge)==20u);
// Complete candidate streams derive typed source indices from stream order.
// Ordered joint records carry authored constraint slots; contact records
// are addressed by their stable manager slots.
inline constexpr std::uint32_t gpu_dy_candidate_response_bit=1u<<17u;
inline constexpr std::uint32_t gpu_dy_candidate_kinematic_bit=1u<<22u;
inline constexpr std::uint32_t gpu_dy_candidate_kinematic_awake_bit=1u<<19u;
inline constexpr std::uint32_t gpu_dy_candidate_active_bit=1u<<20u;
inline constexpr std::uint32_t gpu_dy_candidate_sleeping_bit=1u<<21u;
inline constexpr std::uint32_t gpu_dy_candidate_activity_mask=
    gpu_dy_candidate_active_bit|gpu_dy_candidate_sleeping_bit;
// Endpoints retain their authored BodyIds, including immovable actors.
// Admission projects them using the resident actor motion class.
struct GpuDyCandidateEdge {
    std::uint32_t edge_index=0;
    BodyId node_a=0xffffffffu,node_b=0xffffffffu;
    std::uint32_t kind=0;
};
static_assert(sizeof(GpuDyCandidateEdge)==16u);
// Contact producer ownership is authored with the manager, not the refresh roster.
inline constexpr std::uint32_t gpu_dy_candidate_pcm_bit=0x80000000u;
// The contact-manager slot is the identity; it is not part of the payload.
// Response eligibility belongs to the resident actor words.
struct GpuDyCandidateContact {
    BodyId node_a=0xffffffffu,node_b=0xffffffffu;
    std::uint32_t kind=0u;
};
static_assert(sizeof(GpuDyCandidateContact)==12u);
struct GpuDyContactOrderEdit {
    std::size_t prior_index=0u;
    std::uint32_t inserted_manager=0xffffffffu;
};
struct GpuDyContactTopologySource {
    std::span<const std::uint32_t> handles{};
    std::span<const GpuDyContactOrderEdit> edits{};
    std::span<const GpuDyCandidateContact> records{};
    std::span<const std::uint32_t> dirty_records{};
    bool rebuild=false;
    bool enabled=false;
};
// Committed Gu touch participates in connectivity without a numerical source.
inline constexpr std::uint32_t gpu_dy_island_retained_contact_bit=64u;
// Complete candidate contact edges carry the lifecycle-owned isolation
// classification for host capacity reservation, not numerical admission.
inline constexpr std::uint32_t gpu_dy_island_isolated_contact_bit=128u;
// CPU Gu uses the shared EdgeIndex journal. Bits 0–1 record touch,
// bits 8–15 encode exact contact count, and bit 17 marks that extent.
struct GpuGuTouchRecord {
    std::uint32_t edge_index=0u,touch_bits=0u;
};
static_assert(sizeof(GpuGuTouchRecord)==8u);
// Actor-local sleep state; the device owns wake reach.
inline constexpr std::uint32_t gpu_dy_speculative_wake_sleeping=1u<<19u;
// Both Sc endpoint admission and Dy wide-task scheduling use this gate.
// Compact tasks never require host endpoint-degree analysis.
inline constexpr std::uint32_t gpu_dy_wide_task_threshold=4u*128u;
inline constexpr std::uint32_t gpu_dy_cross_group_color_min=129u;
// Device-owned schedule ranges have no host records.
struct GpuDyResidentScheduleCapacity {
    std::size_t tasks=0u,body_ordinals=0u,joint_rows=0u;
};
// Candidate topology bounds the portable indirect command envelope.
struct GpuDyWideScheduleBounds {
    std::uint32_t nodes=0u,stages=0u,iterations=0u;
    std::array<std::uint32_t,8> position_ends{};
};

// DyContactPrep normal and friction rows use source PxReal arithmetic
// with separate Gu-indexed contact-force writeback.
// CPU-origin Gu geometry is uploaded in source contact order. Every
// prepared Dy contact row itself is generated in the GPU solver arena.
struct GpuDyGuContactInput {
    float normal[3]{},position[3]{};
    float separation=0.0f;
};
static_assert(sizeof(GpuDyGuContactInput)==28u);
struct GpuDyContactPoint {
    float normal[3]{},angular_a[3]{},angular_b[3]{};
    float velocity_multiplier=0.0f,impulse_multiplier=1.0f;
    float biased_error=0.0f,unbiased_error=0.0f;
    float applied_force=0.0f;
};
static_assert(sizeof(GpuDyContactPoint)==56u &&
              offsetof(GpuDyContactPoint,velocity_multiplier)==36u &&
              offsetof(GpuDyContactPoint,applied_force)==52u);
// The GPU constructs two tangent rows from each Sc-owned, body-local
// friction anchor. Standalone conformance may retrieve the solved rows.
struct GpuDyFrictionAnchorInput {
    float local_a[3]{},local_b[3]{};
};
static_assert(sizeof(GpuDyFrictionAnchorInput)==24u);
struct GpuDyFrictionPatchHistory {
    Pair pair{};
    // CPU-owned correlation retains body-local normals and anchors.
    Vec3 normal{};
    float static_friction=0.5f;
    float dynamic_friction=0.5f;
    float restitution=0.2f;
    float damping=0.0f;
    bool acceleration_spring=false;
    bool disable_friction=false;
    bool disable_strong_friction=false;
    Vec3 body0_normal{};
    Vec3 body1_normal{};
    std::array<Vec3,2> body0_anchors{};
    std::array<Vec3,2> body1_anchors{};
    std::array<std::uint16_t,2> contact_ids{};
    Vec3 bounds_min{}, bounds_max{};
    std::size_t row_offset = 0;
    std::uint16_t contact_count = 0;
    std::uint8_t anchor_count = 0;
    bool broken = false;
};

inline constexpr float gpu_dy_rigid_contact_bias=0.8f;
inline constexpr float gpu_dy_bounce_threshold=-2.0f;
struct GpuDyContactFrame {
    float inv_dt=0.0f,seconds=0.0f;
    float rigid_contact_bias=gpu_dy_rigid_contact_bias;
    float bounce_threshold=gpu_dy_bounce_threshold;
};
// Stable actor references and material slots form the resident PCM input ABI.
inline constexpr std::uint32_t gpu_dy_actor_local_stride=144u;
inline constexpr std::uint32_t gpu_dy_pending_contact_body=0xfffffffdu;
inline constexpr std::uint32_t gpu_dy_gu_manager_bit=0x80000000u;
struct GpuDyPackedContactPrep {
    std::uint32_t body0_source=0xffffffffu,body1_source=0xffffffffu,material=0xffffffffu;
    // PCM EdgeIndex or tagged Gu manager suffix index.
    std::uint32_t source=0xffffffffu,cpu_gu_offset=0xffffffffu;
    std::uint32_t pcm_edge() const noexcept {
        return (source&gpu_dy_gu_manager_bit)!=0u?0xffffffffu:source;
    }
    bool operator==(const GpuDyPackedContactPrep&) const noexcept=default;
};
static_assert(sizeof(GpuDyPackedContactPrep)==20u);
using GpuDyNumericalMaterial=std::array<std::uint32_t,7>;
struct GpuDyNumericalMaterialHash {
    std::size_t operator()(const GpuDyNumericalMaterial& key) const noexcept {
        std::size_t value=0u;
        for(const auto word:key)
            value^=word+0x9e3779b9u+(value<<6u)+(value>>2u);
        return value;
    }
};
struct GpuDyPcmEndpointBounds {
    std::size_t first_immovable=std::numeric_limits<std::size_t>::max(),immovable_end=0u;
    std::size_t immovable_refs=0u,dynamic_pairs=0u,history_end=0u;
    bool pending_refs=false;
};
struct GpuDyPcmContactStream {
    std::span<const GpuDyPackedContactPrep> preps{}; // EdgeIndex slots
    std::span<const GpuDyNumericalMaterial> materials{};
    GpuDyPcmEndpointBounds bounds{};
    std::uint64_t material_revision=0u,prep_revision=0u;
    std::uint64_t material_base_revision=0u,prep_base_revision=0u;
    std::span<const std::uint32_t> dirty_materials{},dirty_preps{};
};
// Sc supplies authored materials and the reserved PCM output extent.
struct GpuDyContactSources {
    std::size_t prefix_count=0u;
    std::span<const GpuDyCandidateSource> candidates{};
    GpuDyContactFrame frame{};
    bool retained_pcm_materials=false;
    bool retained_pcm_reservation=false;
    std::size_t pcm_history_sources=0u;
    GpuDyPcmContactStream pcm_stream{};
};
struct GpuDyRetainedFrictionCandidate {
    float body0_normal[3]{};
    std::uint32_t source_ordinal=0u;
    std::array<GpuDyFrictionAnchorInput,2> anchors{};
    std::uint32_t anchor_count=0u;
    float body1_normal[3]{};
};
static_assert(sizeof(GpuDyRetainedFrictionCandidate)==80u &&
              offsetof(GpuDyRetainedFrictionCandidate,anchors)==16u &&
              offsetof(GpuDyRetainedFrictionCandidate,anchor_count)==64u &&
              offsetof(GpuDyRetainedFrictionCandidate,body1_normal)==68u);
struct GpuDyFrictionWriteback {
    float tangent[3]{};
    float applied_force=0.0f;
};
static_assert(sizeof(GpuDyFrictionWriteback)==16u &&
              offsetof(GpuDyFrictionWriteback,applied_force)==12u);
// The GPU combines the two solved tangent rows at each source anchor.
struct GpuDyFrictionAnchorImpulse {
    float world[3]{};
};
static_assert(sizeof(GpuDyFrictionAnchorImpulse)==12u);
struct GpuDyFrictionAnchorResult {
    GpuDyFrictionAnchorImpulse impulse;
    Vec3 position{};
};
static_assert(sizeof(GpuDyFrictionAnchorResult)==24u &&
              offsetof(GpuDyFrictionAnchorResult,position)==12u);
// Committed edge history is acquired only by a new numerical owner.
struct GpuDyFrictionHistoryRecord {
    std::uint32_t state=0u,epoch_low=0u;
    std::array<GpuDyFrictionAnchorInput,2> anchors{};
    Vec3 normal_a{},normal_b{};
    std::uint32_t count() const noexcept {return state&3u;}
    bool broken() const noexcept {return (state&4u)!=0u;}
    std::uint64_t epoch() const noexcept {
        return (std::uint64_t(state>>3u)<<32u)|epoch_low;
    }
};
static_assert(sizeof(GpuDyFrictionHistoryRecord)==80u &&
              offsetof(GpuDyFrictionHistoryRecord,anchors)==8u &&
              offsetof(GpuDyFrictionHistoryRecord,normal_a)==56u &&
              offsetof(GpuDyFrictionHistoryRecord,normal_b)==68u);
// The GPU friction row retains source PxReal coefficients and impulses.
struct GpuDyFrictionRow {
    float tangent[3]{},angular_a[3]{},angular_b[3]{};
    float velocity_multiplier=0.0f,bias=0.0f;
    float target_velocity=0.0f,applied_force=0.0f;
};
static_assert(sizeof(GpuDyFrictionRow)==52u &&
              offsetof(GpuDyFrictionRow,velocity_multiplier)==36u &&
              offsetof(GpuDyFrictionRow,applied_force)==48u);
// Fresh single-point PCM patches can grow only one anchor.
inline constexpr std::uint32_t gpu_dy_pcm_single_anchor=0x08000000u;
inline constexpr std::uint32_t gpu_dy_pcm_resident_history=0x01000000u;
inline constexpr std::uint32_t gpu_dy_pcm_probe_history=0x00400000u;
inline constexpr std::uint32_t gpu_dy_pcm_history_owned_report=0x400u;
inline constexpr std::uint32_t gpu_dy_pcm_history_retained_report=0x800u;
struct GpuDyContactPatch {
    std::uint32_t row_offset=0,contact_count=0,anchor_count=0,broken=0;
    float static_friction=0.0f,dynamic_friction=0.0f;
    std::uint32_t order_offset=0,reserved=0;
};
static_assert(sizeof(GpuDyContactPatch)==32u);

inline constexpr std::uint32_t gpu_dy_pcm_extent_valid_bit=1u<<30u;
inline constexpr std::uint32_t gpu_dy_pcm_extent_shift=16u;
inline constexpr std::uint32_t gpu_dy_pcm_extent_count_mask=7u;

// PCM patch inputs match the device expansion layout. Results carry only
// the existing packed extent and anchor report, independent of the input.
struct GpuDyPcmPatchSeed {
    std::uint32_t counts=0u,flags=0u;
    float static_friction=0.0f,dynamic_friction=0.0f;
    std::uint32_t retained=0u;

    GpuDyContactPatch source() const noexcept {
        return {0u,counts&255u,counts>>8u,flags,
            static_friction,dynamic_friction,0u,retained};
    }
    GpuDyContactPatch published(std::uint32_t report) const noexcept {
        auto patch=source();
        if((report&gpu_dy_pcm_extent_valid_bit)==0u)return patch;
        patch.contact_count=(report>>gpu_dy_pcm_extent_shift)&
            gpu_dy_pcm_extent_count_mask;
        if(flags&0x80000000u) {
            patch.anchor_count=(report>>1u)&3u;
            patch.reserved=report;
            patch.broken=report&1u;
        }else if(patch.anchor_count)patch.broken=report&1u;
        return patch;
    }
};
static_assert(sizeof(GpuDyPcmPatchSeed)==20u &&
              offsetof(GpuDyPcmPatchSeed,static_friction)==8u &&
              offsetof(GpuDyPcmPatchSeed,retained)==16u);

struct GpuDyPcmNumericalCapacity {
    std::size_t sources=0u,normal_rows=0u,friction_rows=0u;
    std::size_t local_normal_rows=0u,local_friction_rows=0u;
    std::size_t shared_bases=0u,single_anchors=0u,multi_point_sources=0u;

    bool operator==(const GpuDyPcmNumericalCapacity&) const noexcept=default;

    template<bool Remove=false>
    void accumulate(const GpuDyPcmPatchSeed& seed,bool exclusive) {
        const auto adjust=[](std::size_t& total,std::size_t count) {
            if constexpr(Remove) {
                if(count>total)
                    throw std::logic_error("PCM numerical capacity underflow");
                total-=count;
            }else total+=count;
        };
        adjust(sources,1u);
        const auto contacts=seed.counts&255u;
        if(!contacts)return;
        const bool single=(seed.flags&gpu_dy_pcm_single_anchor)!=0u;
        const auto friction=(seed.flags&0x80000000u)==0u?0u:single?2u:4u;
        if constexpr(!Remove) {
            if(normal_rows>=0x80000000u-contacts || friction_rows>=0x80000000u-4u)
                throw std::overflow_error("Source PCM numerical capacity exceeds row range");
        }
        adjust(normal_rows,contacts);
        adjust(friction_rows,friction);
        adjust(multi_point_sources,contacts!=1u);
        adjust(single_anchors,single);
        if(exclusive) {
            adjust(local_normal_rows,contacts);
            adjust(local_friction_rows,friction);
        }else adjust(shared_bases,friction==4u);
    }
};
// The Scene numerical path borrows every actor frame from Dy's resident
// pool. Source identities and inverse masses address the candidate material arena.
// Device admission resolves this responding-body reference after upload.
inline constexpr std::uint32_t gpu_dy_unresolved_solver_ordinal=0xfffffffeu;
inline constexpr std::uint32_t gpu_dy_reserved_pcm_source=0xfffffffeu;
struct GpuDyCompactContactPrep {
    std::uint32_t solver_ordinal0=0xffffffffu,solver_ordinal1=0xffffffffu;
    BodyId source_body0=0xffffffffu,source_body1=0xffffffffu;
    float inverse_mass0=0.0f,inverse_mass1=0.0f;
    // Resident PCM uses its manager identity; host tasks name a refresh slot.
    std::uint32_t pcm_source=0xffffffffu,manager_edge=0xffffffffu;
    std::uint32_t cpu_gu_offset=0xffffffffu;
};
static_assert(sizeof(GpuDyCompactContactPrep)==36u &&
              offsetof(GpuDyCompactContactPrep,pcm_source)==24u &&
              offsetof(GpuDyCompactContactPrep,cpu_gu_offset)==32u);

struct GpuDyIslandSources {
    std::uint32_t contact_managers=0u;
    std::uint32_t joint_sources=0u;
    std::uint32_t full_descriptors=0u;
    bool speculative_wake=false;
    // Nonzero edge revisions identify complete Sc candidate graphs.
    std::uint64_t edge_revision=0u;
    // Revision of explicit node words or canonical wake sources.
    std::uint64_t node_revision=0u;
    // The numerical reservation owner supplies exact aggregate capacity.
    GpuDyPcmNumericalCapacity pcm_capacity{};
    // Retired endpoint pairs follow explicit node words. Complete graphs
    // supply only bridges and seeds; activity resides in the actor table.
    std::uint32_t speculative_bridge_count=0u;
    // Participating BodyIds in integration order. Admission constructs
    // the inverse projection within the authored actor slot extent.
    std::span<const BodyId> actor_ids{};
    // Authored wake source identities follow the retired endpoint pairs.
    std::uint32_t speculative_seed_count=0u;
    std::uint32_t actor_slot_end=0u;
    // Complete graphs supply the extent and classification of their own stream.
    std::uint32_t response_capacity=0u;
    bool singleton_contacts=false;
    // Borrowed host views of the previously published resident topology.
    std::span<const GpuDyCandidateContact> contact_records{};
    std::span<const std::uint32_t> contact_order{};
    bool actor_roster_retained=false;
};

struct GpuDyPcmPatchSources {
    std::span<GpuDyPcmPatchSeed> seeds{};
    std::span<GpuDyCandidateSource> candidates{};
    std::size_t reservation_count=0u;
    // Dirty prefix relative to the immediately preceding source reservation.
    std::uint64_t sequence=0u;
    std::size_t dirty_end=std::numeric_limits<std::size_t>::max();
    std::span<const std::uint32_t> dirty_slots{};
    // The working PCM prefix selects persistent EdgeIndex seeds.
    std::span<const GpuDyCompactContactPrep> preps{};
    std::size_t size() const noexcept {return reservation_count;}
    GpuDyPcmPatchSeed& seed(std::size_t i) const noexcept {
        return seeds[preps[i].manager_edge];
    }
};

struct GpuDyContactPatchView {
    std::span<GpuDyContactPatch> dense{};
    GpuDyPcmPatchSources pcm{};

    std::size_t size() const noexcept {return pcm.size()+dense.size();}
    std::size_t size_bytes() const noexcept {return size()*sizeof(GpuDyContactPatch);}
    GpuDyContactPatch operator[](std::size_t i) const noexcept {
        return i<pcm.size()?pcm.seed(i).source():dense[i-pcm.size()];
    }
    void set_flags(std::size_t i,std::uint32_t flags) const noexcept {
        if(i<pcm.size())pcm.seed(i).flags=flags;
        else dense[i-pcm.size()].broken=flags;
    }
    void set_reserved(std::size_t i,std::uint32_t value) const noexcept {
        if(i<pcm.size())pcm.seed(i).retained=value;
        else dense[i-pcm.size()].reserved=value;
    }
    void publish(std::size_t i,const GpuDyContactPatch& patch,
                 std::uint32_t report) const noexcept {
        if(i<pcm.size())pcm.candidates[pcm.preps[i].manager_edge].pcm_report=report;
        else dense[i-pcm.size()]=patch;
    }
};
struct GpuDyContactManifold {
    // With no prepared patches, these fields carry the source body's
    // solver ordinals and endpoint flags until device partitioning.
    // No contact-prep or writeback path reads them in that state.
    std::uint32_t patch_offset=0,patch_count=0;
    std::uint32_t order_offset=0,contact_count=0;
    std::uint32_t prep_index=0xffffffffu;
    // Sc's source result slot is stable while Dy resolves working rows.
    std::uint32_t source_order_offset=0u;
};
static_assert(sizeof(GpuDyContactManifold)==24u);

// The contact owner selects its working numerical preparation.
struct GpuDyResidentManagerSources {
    std::span<const std::uint32_t> source_indices{}; // EdgeIndex slots
    std::span<const std::uint32_t> candidate_edges{};
    std::span<const GpuDyPcmPatchSeed> pcm{};
    // CPU Gu records use the preparation suffix after the PCM prefix.
    std::span<const GpuDyContactManifold> gu{};
    std::span<const GpuDyCompactContactPrep> preps{};
    std::size_t pcm_count=0u;
    std::uint32_t slot(std::size_t candidate) const noexcept {
        return source_indices[candidate_edges[candidate]];
    }
};

struct GpuDyContactManagerView {
    std::span<const GpuDyContactManifold> dense{};
    GpuDyResidentManagerSources resident{};

    std::size_t size() const noexcept {
        return resident.candidate_edges.empty()?dense.size():resident.candidate_edges.size();
    }
    bool empty() const noexcept {return size()==0u;}
    std::size_t size_bytes() const noexcept {return size()*sizeof(GpuDyContactManifold);}
    GpuDyContactManifold operator[](std::size_t index) const {
        if(resident.candidate_edges.empty())return dense[index];
        return by_edge(resident.candidate_edges[index]);
    }
    GpuDyContactManifold by_edge(std::uint32_t edge) const {
        if(resident.source_indices.empty())
            throw std::logic_error("Ordinal manager lookup requires compact sources");
        const auto slot=resident.source_indices[edge];
        if(slot==0xffffffffu)return {};
        const auto prep=slot&0x7fffffffu;
        if(prep<resident.pcm_count) {
            const auto& patch=resident.pcm[edge];
            if((patch.counts&255u)==0u)return {};
            return {prep,1u,0xffffffffu,0u,prep,0u};
        }
        if(slot&0x80000000u)return {};
        const auto gu=prep-resident.pcm_count;
        if(gu>=resident.gu.size() || resident.gu[gu].prep_index!=prep ||
           !resident.gu[gu].patch_count)
            throw std::logic_error("Resident Dy Gu manager lost its preparation slot");
        return resident.gu[gu];
    }
};

// DyContactPrepShared normal-row inputs, packed in the same source-owned
// GPU arena as the solver. Correlated friction patches retain Sc ownership.
struct GpuDyContactPrepBody {
    float position[3]{},linear_velocity[3]{},angular_velocity[3]{};
    float sqrt_inverse_inertia[9]{};
    float inverse_mass=0.0f;
    // Solver-row identity is shared with compact contact descriptors.
    // Static participants retain the invalid ordinal.
    std::uint32_t solver_ordinal=0xffffffffu;
    float orientation[4]{};
};
static_assert(sizeof(GpuDyContactPrepBody)==96u &&
              offsetof(GpuDyContactPrepBody,solver_ordinal)==76u &&
              offsetof(GpuDyContactPrepBody,orientation)==80u);
struct GpuDyContactPrepPair {
    GpuDyContactPrepBody body0{},body1{};
    float rest_distance=0.0f,pair_slop=0.0f;
    float restitution=0.0f,damping=0.0f;
    float max_penetration_bias=0.0f,inv_dt=0.0f;
    float seconds=0.0f,rigid_contact_bias=0.0f;
    float bounce_threshold=0.0f;
    std::uint32_t acceleration_spring=0u;
    // Numerical PCM source slot and persistent Gu EdgeIndex.
    std::uint32_t pcm_pair_index=0xffffffffu,pcm_edge=0u;
    // Source extractContacts's body-level contact impulse limit.
    float max_contact_impulse=0.0f;
    // Dense CPU Gu geometry offset for non-PCM managers only.
    std::uint32_t cpu_gu_offset=0xffffffffu;
    // Only the host packer reads these identities. Repeated immovable
    // participants share one inline Dy body in a numerical frame.
    BodyId source_body0=0xffffffffu,source_body1=0xffffffffu;
};
static_assert(sizeof(GpuDyContactPrepPair)==256u &&
              offsetof(GpuDyContactPrepPair,rest_distance)==192u &&
              offsetof(GpuDyContactPrepPair,max_contact_impulse)==240u &&
              offsetof(GpuDyContactPrepPair,cpu_gu_offset)==244u &&
              offsetof(GpuDyContactPrepPair,source_body0)==248u);

struct GpuConvexFaceSpan {
    std::uint32_t first_face=0;
    std::uint32_t face_count=0;
};

class GpuBroadphaseProducer {
public:
    virtual ~GpuBroadphaseProducer()=default;
    virtual void upload_convex_vertices(std::span<const Vec3>) {
        throw std::logic_error("GPU geometry owner cannot accept convex meshes");
    }
    virtual void upload_convex_geometry(
        std::span<const Vec3>,std::span<const GpuConvexFaceSpan>,
        std::span<const ConvexFace>,std::span<const std::uint32_t>) {
        throw std::logic_error("GPU geometry owner cannot accept convex faces");
    }
    virtual GpuBroadphaseReports advance(
        std::span<const GpuBroadphaseBox> live_boxes,
        bool force_update,bool geometry_dirty)=0;
    // Run Sc work that cannot observe SAP results while native GPU
    // report production is in flight. All report identity publication
    // still occurs after the producer's original fetch boundary.
    virtual GpuBroadphaseReports advance_overlapping(
        std::span<const GpuBroadphaseBox> live_boxes,
        bool force_update,bool geometry_dirty,
        const std::function<void()>& independent_sc_work,
        bool /*refilter_finite_membership*/=false) {
        if(independent_sc_work)independent_sc_work();
        return advance(live_boxes,force_update,geometry_dirty);
    }
    // ScShapeSim's authored transform/contact-distance changes and
    // ScPipeline::afterIntegration mark the original PxgAABBManager
    // changed-handle bitmap. No CPU geometry diff or parallel dirty list.
    // GPU PCM is explicit; source SAP-only worlds retain their existing
    // CPU narrowphase. An enabled producer must never fall back to CPU Gu.
    virtual bool has_gpu_pcm_box() const noexcept { return false; }
    // Native route mirrors are authored at manager admission. A rejected
    // epoch or direct producer operation can require replay of live owners.
    virtual bool begin_gpu_pcm_route_publication() noexcept {return false;}
    virtual bool gpu_pcm_resets_all_caches() const noexcept {return false;}
    virtual bool publish_gpu_pcm_manager_route(std::uint32_t,Pair,
        std::uint32_t,bool,bool,float,float) {return false;}
    virtual void reset_gpu_pcm_manager_cache(std::uint32_t,bool) {}
    virtual void retire_gpu_pcm_manager_route(std::uint32_t) noexcept {}
    // The existing scene stream submits GPU PCM without waiting for Sc.
    // Sc joins at its first GPU-owned contact consumer; input and result
    // spans remain alive until that join. The producer overwrites GPU
    // result headers and every published point, irrespective of old contents.
    virtual void enqueue_gpu_pcm_box_contacts(
        std::span<const GpuPcmBoxPair>,
        std::span<GpuPcmBoxResult>,
        std::uint32_t=0u,bool=false,bool retained_schedule=false,
        bool join_island_admission=false,
        GpuDyContactTopologySource candidate_topology={}) {
        (void)retained_schedule;
        (void)join_island_admission;
        (void)candidate_topology;
        throw std::logic_error("Source GPU PCM stages are not installed");
    }
    // Resident PCM borrows the canonical manager domain and output capacity.
    // Selection is necessary only for a partial refresh; the join returns its prefix.
    virtual void enqueue_gpu_pcm_resident_contacts(
        std::span<GpuPcmBoxResult>,std::uint32_t,bool,GpuDyContactTopologySource,bool) {
        throw std::logic_error("Resident GPU PCM is unavailable");
    }
    virtual std::span<const GpuPcmBoxResult> finish_gpu_pcm_box_contacts() {
        throw std::logic_error("Source GPU PCM publication is unavailable");
    }
    virtual void finish_deferred_gpu_pcm_points() {}
    // A mixed frame submits bounded CPU Gu into the resident source
    // contact stream as soon as those witnesses are available. Sc's
    // subsequent GPU witness join must not wait for this later upload.
    virtual void enqueue_cpu_gu_touch_history(
        std::span<const GpuGuTouchRecord>) {
        throw std::logic_error("Device Gu touch history is unavailable");
    }
    virtual void enqueue_host_pcm_contacts(
        std::span<const GpuPcmBoxPair>,
        std::span<const GpuPcmBoxResult>) {
        throw std::logic_error("Source GPU PCM host input is unavailable");
    }
    // Sc can generate bounded primitive Gu witnesses once, then upload
    // their existing source-ordered records for device Dy preparation.
    // General GPU PCM keeps device ownership of its contact generation.
    virtual bool supports_host_pcm_contacts() const noexcept { return false; }
    virtual void upload_host_pcm_contacts(
        std::span<const GpuPcmBoxPair>,
        std::span<const GpuPcmBoxResult>,
        std::uint32_t=0u) {
        throw std::logic_error("Source GPU host PCM stream unavailable");
    }
    virtual bool has_gpu_dy_distance() const noexcept { return false; }
    virtual void enqueue_gpu_dy_retained_friction_sources(
        std::span<const GpuDyRetainedFrictionCandidate>) {
        throw std::logic_error("Source GPU Dy retained friction input is unavailable");
    }
    virtual void enqueue_gpu_dy_joint_sources(
        std::span<const GpuDyJointInput>,bool /*authored_updates*/=false) {
        throw std::logic_error("Source GPU Dy joint source is unavailable");
    }
    virtual GpuDyActorMetadataView gpu_dy_actor_metadata() const noexcept {return {};}
    virtual void invalidate_gpu_dy_actor_metadata(BodyId) noexcept {}
    virtual void invalidate_gpu_dy_actor_numerical(BodyId) noexcept {}
    virtual void begin_gpu_dy_actor_sources() {
        throw std::logic_error("Source GPU Dy actor source is unavailable");
    }
    virtual void enqueue_gpu_dy_actor_sources(
        GpuDyIntegrationView,std::size_t) {
        throw std::logic_error("Source GPU Dy actor source is unavailable");
    }
    virtual std::uint32_t gpu_dy_direct_task_limit() const noexcept {
        return 0u;
    }
    // Complete candidate graphs remain borrowed until Dy consumes the
    // admission or the frame commits, discards or rolls back.
    virtual void enqueue_gpu_dy_island_admission(
        std::span<const GpuDyIslandEdge>,
        std::span<const std::uint32_t>,GpuDyIslandSources,
        bool /*early*/=false) {
        throw std::logic_error("Device Sc accurate-island admission is unavailable");
    }
    virtual void enqueue_gpu_dy_candidate_islands(
        std::span<const GpuDyCandidateEdge>,
        std::span<const std::uint32_t>,GpuDyIslandSources) {
        throw std::logic_error("Device Sc candidate-island admission is unavailable");
    }
    virtual void discard_gpu_dy_island_admission() {
        throw std::logic_error("Device Sc admission discard is unavailable");
    }
    virtual void enqueue_gpu_dy_distance(
        GpuDyBodyView,
        std::span<GpuDyJointRow>,
        std::span<const GpuDyDistanceDescriptor>,
        std::span<const std::uint32_t>,
        GpuDyBodyOrdinalView,
        std::span<GpuDyDistanceTask>,
        GpuDyOutputView<float>,
        std::span<const GpuDyGuContactInput>,
        std::span<GpuDyFrictionWriteback>,
        std::span<const GpuDyFrictionAnchorInput>,
        std::span<GpuDyContactPatch>,
        std::span<const GpuDyContactManifold>,
        std::span<const std::uint32_t>,
        std::span<const GpuDyContactPrepPair>,
        GpuDyIntegrationView,
        std::span<GpuDyIntegratedPose>,bool /*device_partitions*/=false,
        GpuDyOutputView<GpuDyFrictionAnchorImpulse> /*anchor_impulses*/={},
        bool /*device_initial_bodies*/=false,
        bool /*device_world_motion*/=false,
        bool /*device_unconstrained_preparation*/=false,
        std::span<GpuDySleepState> /*sleep_states*/={},
        std::span<const GpuDyJointInput> /*joint_inputs*/={},
        bool /*readback_device_task_records*/=true,
        bool /*compact_contact_admission*/=false,
        std::span<const GpuDyCompactContactPrep> /*compact_contact_prep*/={},
        std::span<const GpuDyRetainedFrictionCandidate> /*retained_candidates*/={},
        GpuDyWideScheduleBounds /*wide_bounds*/={},
        GpuDyResidentScheduleCapacity /*resident_capacity*/={},
        std::span<const GpuDyJointSource> /*joint_sources*/={},
        GpuDyResidentManagerSources /*resident_managers*/={},
        GpuDyPcmPatchSources /*pcm_patches*/={},
        GpuDyContactSources /*contact_sources*/={},
        std::uint64_t /*joint_admission_revision*/=0u) {
        throw std::logic_error("Source GPU Dy shader is not installed");
    }
    virtual std::size_t finish_gpu_dy_distance() {
        throw std::logic_error("Source GPU Dy result is not available");
    }
    // Before the join, only previously awake conditional sources can
    // require new deactivation publication. After it, the source ordinals
    // rejected by device activity admission identify those deactivations.
    virtual bool gpu_dy_has_awake_sleep_candidates() const {
        throw std::logic_error("Source GPU Dy sleep admission is unavailable");
    }
    virtual std::span<const std::uint32_t> gpu_dy_deactivated_motion_sources() const {
        throw std::logic_error("Source GPU Dy deactivated motion sources are unavailable");
    }
    virtual GpuDyMotionResult gpu_dy_motion_result(std::size_t) const {
        throw std::logic_error("Source GPU Dy motion result is unavailable");
    }
    virtual GpuDyMotionResult consume_gpu_dy_motion_result(std::size_t) {
        throw std::logic_error("Source GPU Dy motion result is unavailable");
    }
    virtual std::span<const std::uint8_t> gpu_dy_normal_results(std::size_t,std::size_t,std::size_t) const {
        throw std::logic_error("Source GPU Dy normal results are unavailable");
    }
    virtual std::span<const std::uint8_t> gpu_dy_anchor_results(std::size_t,std::size_t,std::size_t) const {
        throw std::logic_error("Source GPU Dy anchor results are unavailable");
    }
    virtual std::size_t gpu_dy_anchor_result_stride() const noexcept {
        return sizeof(GpuDyFrictionAnchorImpulse);
    }
    virtual void read_gpu_dy_friction_history(std::span<const std::uint32_t>,
            std::span<GpuDyFrictionHistoryRecord>) {
        throw std::logic_error("Source GPU Dy friction history is unavailable");
    }
    virtual void release_gpu_dy_motion_results() noexcept {}
    virtual std::span<const std::uint32_t> gpu_dy_admitted_response_tokens() const {
        throw std::logic_error("Source GPU Dy response admission is unavailable");
    }
    virtual std::span<const std::uint32_t> gpu_dy_admitted_contact_sources() const {
        throw std::logic_error("Source GPU Dy contact admission is unavailable");
    }
    virtual std::span<const std::uint32_t> gpu_dy_admitted_body_sources() const {
        throw std::logic_error("Source GPU Dy body admission is unavailable");
    }
    virtual void publish_device_integrated_pose(BodyId,float) {
        throw std::logic_error("Source GPU owner has no device pose cache");
    }
    virtual void mark_shape_bounds_changed(
        BodyId actor,float contact_offset)=0;
    virtual void set_device_shape_pose_cache_enabled(BodyId,bool) {
        throw std::logic_error("Source GPU owner cannot set shape pose cache admission");
    }
    // Candidate topology and iteration bounds are independent of activity and PCM touch.
    virtual void set_gpu_dy_candidate_actor(BodyId,std::uint32_t) {}
    virtual void set_gpu_dy_candidate_actor_activity(BodyId,std::uint32_t) noexcept {}
    virtual void set_gpu_dy_candidate_joint(std::uint32_t,Pair) {}
    virtual void configure_gpu_dy_candidate_envelope(bool,std::size_t) {}
    virtual GpuDyWideScheduleBounds gpu_dy_candidate_wide_bounds() const {
        throw std::logic_error("Device candidate envelope is unavailable");
    }
    virtual void retain_rigid_actor(BodyId) {}
    virtual void release_rigid_actor(BodyId) {}
    // Sc::ActorSim/ElementSim own original actor and element IDs.
    virtual void admit_shape(BodyId,GpuBroadphaseBox::Motion,float)=0;
    virtual void admit_shape_element(ShapeId shape,BodyId body,
                                    GpuBroadphaseBox::Motion motion,float offset) {
        if(shape!=body)throw std::logic_error("GPU producer lacks independent shape admission");
        admit_shape(shape,motion,offset);
    }
    virtual void admit_plane_element(ShapeId shape,BodyId body) {
        if(shape!=body)throw std::logic_error("GPU producer lacks independent plane admission");
        admit_plane(shape);
    }
    virtual void admit_aggregate_shape(AggregateId aggregate,ShapeId shape,BodyId body,
                                      GpuBroadphaseBox::Motion motion,float offset) {
        if(shape!=body)throw std::logic_error("GPU producer lacks compound aggregate admission");
        admit_aggregate_member(aggregate,shape,motion,offset);
    }
    virtual void admit_plane(BodyId) {
        throw std::logic_error("Source GPU owner has no Sc plane admission");
    }
    virtual AggregateId create_aggregate(std::uint32_t,bool) {
        throw std::logic_error("Source GPU broadphase has no aggregate stages");
    }
    virtual void destroy_aggregate(AggregateId) {
        throw std::logic_error("Source GPU broadphase has no aggregate stages");
    }
    virtual void remove_actor_from_aggregate(AggregateId,BodyId) {
        throw std::logic_error("Source GPU broadphase has no aggregate stages");
    }
    virtual void admit_aggregate_member(
        AggregateId,BodyId,GpuBroadphaseBox::Motion,float) {
        throw std::logic_error("Source GPU broadphase has no aggregate stages");
    }
    virtual void retire_shape(BodyId)=0;
    virtual void set_shape_simulation_enabled(BodyId,bool)=0;
    virtual void set_actor_motion(BodyId,GpuBroadphaseBox::Motion)=0;
    // Sc::Scene::postReportsCleanup follows fetched GPU/Sc publication.
    virtual void post_reports_cleanup()=0;
    // Sc publication accepts the speculative device contact and numerical history.
    virtual void commit_gpu_step() {}
    virtual bool needs_gpu_contact_rebuild() const noexcept {return false;}
    // Reject speculative device state while retaining committed contact history.
    virtual void invalidate_after_rollback() noexcept=0;
};

// Matches Gu::PxContactPoint semantics for the presently supported shapes:
// normal points from shape1 toward shape0, signed separation is negative
// for penetration. Contacts are geometry results, not solved impulses.
struct ContactPoint {
    Vec3 position{};
    Vec3 normal{};
    float separation = 0.0f;
};
// DyContactPrep.cpp::updateFrictionAnchorCountAndPosition and
// writeBackContactFriction: solver anchor impulses are vectors in world
// space, one per retained friction anchor. Host-visible reports are
// separate from the source PxReal solver rows.
struct FrictionImpulse {
    double x=0.0, y=0.0, z=0.0;
};
struct FrictionPatchWriteback {
    Pair pair{};
    std::uint8_t anchor_count=0;
    std::array<Vec3,2> anchor_positions{};
    std::array<FrictionImpulse,2> anchor_impulses{};
    bool broken=false;
};
struct ContactManifold {
    Pair pair{};
    // PhysX contact manager owns this stable island EdgeIndex; the Gu
    // manifold is simply its current generation of contact geometry.
    std::uint32_t edge_handle=std::numeric_limits<std::uint32_t>::max();
    // Source Sc GPU PCM ordinal in this frame's published Gu result
    // stream. The contact manager, not Dy, owns this provenance.
    std::uint32_t pcm_result_index=std::numeric_limits<std::uint32_t>::max();
    // Source contact streams use a scene-owned contiguous arena, not an
    // eight-vertex limit or an allocating vector for each manager.
    std::span<const ContactPoint> points{};
    std::size_t contact_offset = 0;
    std::uint8_t count = 0;
    // GuContactBoxBox collision-axis cache (mPairData), retained by pair.
    std::uint8_t collision_axis = 0;
    // Ordinal of this edge in Sc's pre-PCM candidate stream.
    std::uint32_t candidate_ordinal=std::numeric_limits<std::uint32_t>::max();
    // Transient source Dy contact constraints are held in the scene's
    // contiguous row arena, indexed by this manager's offset and count.
    std::size_t solver_offset = 0;
    std::size_t friction_patch_offset = 0;
    std::uint8_t friction_patch_count = 0;
    // Dy descriptor offsets apply only to the preparation epoch in
    // which this Gu manager was admitted through an active island.
    std::uint64_t prepared_friction_epoch = 0;
};

// Source translation: GuContactBoxBox's SAT and contact generation on
// caller-owned contact storage, preserving per-pair axis coherence.
std::uint8_t source_box_box_contacts(
    Vec3 half0, Vec3 position0, Quat rotation0,
    Vec3 half1, Vec3 position1, Quat rotation1,
    float contact_distance, std::uint8_t& previous_axis,
    std::span<ContactPoint> output);

// Source simple PCM contacts. These generators write original Gu contacts
// without a persistent witness cache.
std::uint8_t source_pcm_sphere_sphere(
    Vec3 center0,float radius0,Vec3 center1,float radius1,
    float contact_distance,std::span<ContactPoint> output);
std::uint8_t source_pcm_sphere_plane(
    Vec3 center,float radius,float plane_height,
    float contact_distance,std::span<ContactPoint> output);
std::uint8_t source_pcm_sphere_box(
    Vec3 center,float radius,Vec3 box_center,Quat box_orientation,
    Vec3 box_half_extents,float contact_distance,
    std::span<ContactPoint> output);
std::uint8_t source_gu_sphere_sphere(
    Vec3 center0,float radius0,Vec3 center1,float radius1,
    float contact_distance,std::span<ContactPoint> output);
std::uint8_t source_gu_sphere_box(
    Vec3 center,float radius,Vec3 box_center,Quat box_orientation,
    Vec3 box_half_extents,float contact_distance,
    std::span<ContactPoint> output);

// GuPCMContactBoxBox::doBoxBoxGenerateContacts: candidates are local to
// each participating shape, with normal stored in shape1's frame.
struct PcmContactCandidate {
    Vec3 local_a{}, local_b{}, normal_b{};
    float separation=0.0f;
};
struct PcmGjkWarmstart {
    std::array<std::uint32_t,4> a{},b{};
    std::uint8_t count=0;
};
struct PcmFiniteShape {
    Vec3 half_extents{},position{};
    Quat orientation{};
    float sphere_radius=0.f;
    std::span<const Vec3> hull_vertices{};
    std::span<const ConvexFace> hull_faces{};
    std::span<const std::uint32_t> hull_face_indices{};
    float capsule_half_height=0.f;
};
std::array<std::uint8_t,4> source_pcm_box_batch_selection(
    std::span<const PcmContactCandidate> contacts,float tolerance_length);
bool source_pcm_box_box_candidates(
    Vec3 half0,Vec3 position0,Quat rotation0,
    Vec3 half1,Vec3 position1,Quat rotation1,
    float contact_distance,std::span<PcmContactCandidate> candidates,
    std::size_t& count);

// GJK and EPA continuation for the source PCM box/box zero-face case.
// This returns only contacts accepted by the original GJK/EPA states;
// it never substitutes legacy Gu geometry.
bool source_pcm_box_box_gjk_epa(
    Vec3 half0,Vec3 position0,Quat rotation0,
    Vec3 half1,Vec3 position1,Quat rotation1,
    float contact_distance,PcmContactCandidate& contact,
    PcmGjkWarmstart* warmstart=nullptr);

// Finite convex contacts share Gu's simplex, EPA facets, and PCM witnesses.
// A sphere contributes its analytical radius after the polyhedral closest
// features are found; cooked hulls use their exact extreme vertices.
bool source_pcm_convex_gjk_epa(
    const PcmFiniteShape& first,const PcmFiniteShape& second,
    float contact_distance,PcmContactCandidate& contact,
    PcmGjkWarmstart* warmstart=nullptr);

// Construct clipped finite-face witnesses from cooked polygon topology.
// Uses the GJK/EPA witness for feature selection; edges and spheres retain
// that witness rather than fabricating a planar contact manifold.
std::uint8_t source_pcm_convex_face_contacts(
    const PcmFiniteShape& first,const PcmFiniteShape& second,
    float contact_distance,const PcmContactCandidate& witness,
    std::span<PcmContactCandidate> output);

class Scene final {
public:
    enum class ContactGenerator : std::uint8_t {
        DefaultPcm,
        DiagnosticLegacyGu
    };
    Scene() = default;
    ~Scene() noexcept;
    // Explicitly construct diagnostic Gu scenes without returning the
    // large Scene working set by value or changing the default mode.
    explicit Scene(ContactGenerator generator) noexcept
        : pcm_plane_box_enabled_(generator==ContactGenerator::DefaultPcm),
          pcm_box_box_enabled_(generator==ContactGenerator::DefaultPcm) {}
    Scene(const Scene&) = delete;
    Scene& operator=(const Scene&) = delete;
    // The production GPU SAP/AABB owner is attached before any actor is
    // admitted. A selected GPU scene never silently runs native CPU SAP.
    void set_gpu_broadphase(std::unique_ptr<GpuBroadphaseProducer> producer);
    // Select numerical Dy execution between completed frames. Sc, SAP,
    // PCM, contact history and published body state retain one owner.
    void set_gpu_dy_enabled(bool enabled);
    // Select the resident Sc island/response ordering for compact GPU
    // task graphs. GPU-generated touch controls connectivity; Sc retains
    // persistent identities and result publication.
    void set_gpu_dy_device_admission_enabled(bool enabled);
    Scene(Scene&&) = default;
    Scene& operator=(Scene&&) = default;
    // Configured only at World construction, before scene admission.
    void set_contact_notifications(bool enabled) noexcept {
        contact_notifications_=enabled;
    }
    // Configured at scene creation, before any native actors are admitted.
    // PhysX DyDynamicsContext::updatePostKinematic keeps each active
    // accurate island in its own solver task when this flag is enabled.
    void set_enhanced_determinism(bool enabled) noexcept {
        enhanced_determinism_=enabled;
    }
    // Select the primitive PCM generators before actor admission.
    // NativeCpu defaults to both; disabling a generator is an explicit
    // diagnostic selection of its independently retained legacy path.
    void set_pcm_plane_box(bool enabled) {
        if(!actors_.empty())
            throw std::logic_error(
                "PCM contact mode must be selected before scene admission");
        pcm_plane_box_enabled_=enabled;
    }
    // Source box-box PCM includes SAT/incident-face generation and
    // GJK/EPA continuation when SAT yields no face witnesses. Explicit
    // disablement selects the retained diagnostic Gu path.
    void set_pcm_box_box(bool enabled) {
        if(!actors_.empty())
            throw std::logic_error(
                "PCM box-box mode must be selected before scene admission");
        pcm_box_box_enabled_=enabled;
    }
    std::span<const ContactEvent> contact_events() const noexcept {
        return contact_events_;
    }
    std::span<const ContactEventPoint> contact_event_points() const noexcept {
        return contact_event_points_;
    }

    BodyId add_static_box(
        Vec3 half_extents,Vec3 position,
        std::optional<AggregateId> aggregate=std::nullopt);
    BodyId add_static_floor(float height);
    BodyId add_dynamic_box(
        Vec3 half_extents,Vec3 position,float density,
        std::optional<AggregateId> aggregate=std::nullopt);
    BodyId add_static_sphere(float radius,Vec3 position,
        std::optional<AggregateId> aggregate=std::nullopt);
    BodyId add_dynamic_sphere(float radius,Vec3 position,float density,
        std::optional<AggregateId> aggregate=std::nullopt);
    BodyId create_body(Transform pose,bool dynamic);
    ShapeId attach_box(BodyId body,Vec3 half_extents,Transform local_pose);
    ShapeId attach_sphere(BodyId body,float radius,Transform local_pose);
    ShapeId attach_capsule(BodyId body,float radius,float half_height,Transform local_pose);
    ShapeId attach_convex(BodyId body,
        std::shared_ptr<const ConvexMesh> mesh,Transform local_pose);
    void detach_shape(ShapeId shape);
    void set_shape_local_pose(ShapeId shape,Transform pose);
    void set_attached_shape_material(ShapeId shape,Material material);
    void set_attached_shape_enabled(ShapeId shape,bool enabled);
    void set_attached_shape_query_enabled(ShapeId shape,bool enabled);
    void set_attached_shape_offsets(ShapeId shape,float contact,float rest);
    void update_mass_properties(BodyId body,float density);
    BodyMassProperties body_mass_properties(BodyId body) const;
    AggregateId create_aggregate(std::uint32_t max_shapes,bool self_collision);
    void destroy_aggregate(AggregateId id);
    void remove_actor_from_aggregate(AggregateId id,BodyId actor);
    void set_position(BodyId id, Vec3 position);
    void set_pose(BodyId id, Vec3 position, Quat orientation);
    void set_velocity(BodyId id, Vec3 velocity);
    void set_angular_velocity(BodyId id, Vec3 velocity);
    void apply_torque_impulse(BodyId id, Vec3 impulse);
    void add_spatial_velocity_mod(BodyId id, Vec3 value,
                                  ForceMode mode, bool angular);
    void clear_spatial_velocity_mod(BodyId id, ForceMode mode, bool angular);
    // A finite contact-report threshold opts a dynamic body into the
    // source's low-level force-threshold stream. Default PX_MAX_REAL
    // disables it. Units are force; evaluation uses impulse > force*dt.
    void set_contact_report_threshold(BodyId id, float force);
    // One noncompliant PxsMaterialData per currently admitted shape.
    // A material change is consumed by next native contact preparation.
    void set_material(BodyId id, Material material);
    void set_shape_offsets(BodyId id, float contact_offset, float rest_offset);
    // ScShapeSim::onFlagChange withdraws/admit the existing shape
    // without removing the rigid actor or introducing another owner.
    void set_shape_simulation_enabled(BodyId id, bool enabled);
    void set_kinematic(BodyId id, bool enabled);
    void set_kinematic_target(BodyId id, Vec3 position, Quat orientation);
    // Joint families share the same ScConstraintSim, island edge and
    // generation-stamped public constraint ID.
    ConstraintId create_center_distance_constraint(
        BodyId a,BodyId b,float distance) {
        return create_anchored_distance_constraint(a,b,{},{},distance);
    }
    ConstraintId create_anchored_distance_constraint(
        BodyId a,BodyId b,Vec3 local_a,Vec3 local_b,float distance);
    ConstraintId create_fixed_constraint(
        BodyId a,BodyId b,Transform local_a,Transform local_b);
    ConstraintId create_spherical_constraint(
        BodyId a,BodyId b,Transform local_a,Transform local_b);
    ConstraintId create_revolute_constraint(
        BodyId a,BodyId b,Transform local_a,Transform local_b);
    ConstraintId create_prismatic_constraint(
        BodyId a,BodyId b,Transform local_a,Transform local_b);
    void retire_constraint(ConstraintId id);
    // Source ScBodyCore per-rigid body unconstrained Dy inputs; no
    // separate solver owner or scene-global parameter shadow.
    void set_dynamics(BodyId id, RigidBodyDynamics dynamics);
    void remove(BodyId id);
    BodyState body_state(BodyId id) const;
    std::optional<RaycastHit> raycast(
        Vec3 origin,Vec3 direction,float max_distance) const;
    std::vector<OverlapHit> overlap_sphere(Vec3 center,float radius) const;
    std::vector<OverlapHit> overlap_capsule(Vec3 a,Vec3 b,float radius) const;
    std::optional<SweepHit> sweep_sphere(
        Vec3 center,float radius,Vec3 direction,float max_distance) const;
    // Live source broadphase proxy ownership, excluding retired actor IDs.
    // Simulation-disabled actors retain their proxy identity but are not
    // admitted into an active SAP endpoint until re-enabled.
    std::size_t broadphase_registered_shape_count() const noexcept {
        return live_shape_ids_.size();
    }
    // BpBroadPhaseSap endpoint-motion diagnostics, derived from the
    // authoritative scene-owned endpoint list.
    std::size_t broadphase_endpoint_full_sort_count() const noexcept {
        return broadphase_endpoint_full_sort_count_;
    }
    std::size_t broadphase_endpoint_local_shift_count() const noexcept {
        return broadphase_endpoint_local_shift_count_;
    }
    std::size_t broadphase_incremental_pair_update_count() const noexcept {
        return broadphase_incremental_pair_update_count_;
    }
    std::size_t broadphase_endpoint_crossing_count() const noexcept {
        return broadphase_endpoint_crossing_count_;
    }
    std::size_t broadphase_activity_pocket_count() const noexcept {
        return broadphase_activity_pocket_count_;
    }
    std::size_t broadphase_activity_pocket_endpoint_count() const noexcept {
        return broadphase_activity_pocket_endpoint_count_;
    }
    std::size_t broadphase_activity_pocket_comparison_count() const noexcept {
        return broadphase_activity_pocket_comparisons_;
    }
    std::size_t broadphase_activity_pocket_relocation_count() const noexcept {
        return broadphase_activity_pocket_relocations_;
    }
    std::size_t broadphase_batch_stable_order_count() const noexcept {
        return broadphase_batch_stable_order_count_;
    }
    std::size_t broadphase_batch_direct_update_count() const noexcept {
        return broadphase_batch_direct_update_count_;
    }
    std::size_t broadphase_batch_merge_count() const noexcept {
        return broadphase_batch_merge_count_;
    }
    // ScBodyCore/PxsBodyCore's authoritative counter and the
    // Dy::sleepCheck readiness output. These are not yet island sleep
    // states: only the subsequent island deactivation stage may exclude
    // a node from simulation.
    float body_wake_counter(BodyId id) const {
        return require(id).wake_counter;
    }
    bool body_ready_for_sleep(BodyId id) const {
        return require(id).ready_for_sleep;
    }
    bool body_is_sleeping(BodyId id) const {
        return require(id).sleeping;
    }

    // One scene-owned collision progression: update bounds -> SAP ->
    // overlap publication -> source Gu narrowphase -> contact publication.
    // Collision-only queries return Gu geometry independent of a solver step.
    // Returned spans remain valid until the next successful advance.
    void advance_collision(bool force_update = false);
    // Native CPU scene owns free-body angular motion and source-derived
    // per-point normal/angular Dy contact rows in its original clock.
    // Per-point normal and friction anchors, contact partitions, final
    // normal/friction writeback and low-level threshold streams are active.
    // Additional joint families, CCD, heterogeneous materials, shape
    // callbacks and complete island/task execution remain N1 gates.
    void step(float seconds);
    std::span<const Pair> pairs() const noexcept { return previous_pairs_; }
    std::span<const Pair> found_pairs() const noexcept { return found_; }
    std::span<const Pair> lost_pairs() const noexcept { return lost_; }
    std::span<const ContactManifold> contacts() const noexcept {
        return manifolds_;
    }
    // DySolverConstraints.cpp::writeBackContact writes solved normal
    // impulses in Gu contact order; each manifold's contact_offset/count
    // indexes this flat scene-owned result. An advance_collision() call
    // invalidates writeback (geometry-only queries are not solver results).
    // Host-visible accumulated reports are separate from PxReal solver
    // rows. Friction anchors and threshold changes have their own streams.
    std::span<const double> solved_normal_impulses() const noexcept {
        return normal_impulse_writeback_;
    }
    // DyContactPrep/DySolverConstraints friction writeback mirrors current
    // manifold friction_patch_offset/count and carries the two source
    // tangent-row impulses per retained anchor. As with normal writeback,
    // values are invalidated by collision-only advancement.
    std::span<const FrictionPatchWriteback> solved_friction_patches() const noexcept {
        return friction_impulse_writeback_;
    }
    // The current source Dy threshold-change stream after a solver step.
    // Like contact-force writeback, geometry-only progression invalidates
    // the exposed reports; previous-frame exceeded-pair history persists
    // until the next actual solver step.
    std::span<const ForceThresholdReport> force_threshold_changes() const noexcept {
        return threshold_changes_;
    }
    // PxsSimpleIslandManager's persistent contact-manager edge identity.
    // One source edge survives physical touch loss while SAP overlap lives.
    // The invalid sentinel is returned once the overlap is retired.
    std::uint32_t contact_edge_index(Pair pair) const noexcept;
    bool contact_edge_connected(Pair pair) const noexcept;
    bool speculative_contact_edge_active(Pair pair) const noexcept;
    bool accurate_contact_edge_active(Pair pair) const noexcept;
    // Sc::InteractionFlag::eIS_ACTIVE for the admitted rigid contact
    // manager, distinct from both IslandSim edge-state bitfields.
    bool contact_interaction_active(Pair pair) const noexcept;
    std::size_t active_contact_interaction_count() const noexcept {
        return active_contact_interaction_count_;
    }
    std::size_t active_speculative_contact_edge_count() const noexcept {
        return speculative_islands_.active_edge_count;
    }
    std::size_t active_accurate_contact_edge_count() const noexcept {
        return accurate_islands_.active_edge_count;
    }
    // PxsIslandSim::mActiveIslands: independently owned, dense active
    // handle lists, not another connectivity graph or actor collection.
    std::span<const std::uint32_t> active_speculative_islands() const noexcept {
        return speculative_islands_.active_islands;
    }
    std::span<const std::uint32_t> active_accurate_islands() const noexcept {
        return accurate_islands_.active_islands;
    }
    // IslandSim::Node::mActiveRefCount, only for pairs with two
    // dynamic endpoints. Each IslandSim owns its own reference history.
    std::uint32_t speculative_active_reference_count(BodyId id) const noexcept {
        return id<speculative_islands_.active_reference_counts.size()
            ? speculative_islands_.active_reference_counts[id] : 0;
    }
    std::uint32_t accurate_active_reference_count(BodyId id) const noexcept {
        return id<accurate_islands_.active_reference_counts.size()
            ? accurate_islands_.active_reference_counts[id] : 0;
    }
    std::size_t active_contact_edge_count() const noexcept {
        return active_edge_handles_.size();
    }
    std::span<const Pair> found_contacts() const noexcept { return found_contacts_; }
    std::span<const Pair> lost_contacts() const noexcept { return lost_contacts_; }
    std::uint64_t frame_index() const noexcept { return frame_index_; }
    // The last successfully published solver-result generation. A Gu
    // collision-only publication invalidates solved reports and resets
    // this marker; failed steps restore its original value atomically.
    // Zero means this Scene exposes no completed Dy result at present.
    std::uint64_t solved_result_frame() const noexcept {
        return solved_result_frame_;
    }
    // Read-only solver instrumentation for source constraint partitioning.
    // Counts last-step nonempty conflict-free partition batches; the
    // shared static world row is not a dynamic partition participant.
    std::size_t solver_partition_count() const noexcept {
        return partition_ends_.size();
    }
    std::span<const std::size_t> indexed_contact_manager_order() const noexcept {
        return indexed_managers_;
    }
    // IG::SimpleIslandManager's speculative (BP candidate) and accurate
    // (physical touch) connectivity, limited to the admitted awake rigid
    // bodies. Static world contacts do not merge dynamic islands.
    std::size_t speculative_island_count() const noexcept {
        return speculative_island_count_;
    }
    std::size_t accurate_island_count() const noexcept {
        return accurate_island_count_;
    }
    // Source IslandSim persistent handle, independently owned by each
    // graph. Static/retired actors have no island.
    std::uint32_t speculative_island_id(BodyId id) const noexcept {
        return id<speculative_islands_.node_island.size()
            ? speculative_islands_.node_island[id] : IslandGraph::invalid;
    }
    std::uint32_t accurate_island_id(BodyId id) const noexcept {
        return id<accurate_islands_.node_island.size()
            ? accurate_islands_.node_island[id] : IslandGraph::invalid;
    }
    // Source IslandSim::Island::mRootNode: the surviving prior root
    // remains authoritative, while a split gets its failed-route
    // mVisitedNodes[0] root. Invalid IDs have no source island root.
    BodyId accurate_island_root(BodyId id) const noexcept {
        if(id>=accurate_islands_.node_island.size())
            return std::numeric_limits<BodyId>::max();
        const auto owner=accurate_islands_.node_island[id];
        return owner<accurate_islands_.islands.size() &&
               accurate_islands_.islands[owner].live
            ? accurate_islands_.islands[owner].root
            : std::numeric_limits<BodyId>::max();
    }
    // Source island static-contact counters used by the Dy::sleepCheck
    // stage. These differ between SAP candidates and Gu physical touches.
    std::size_t speculative_island_static_touches(BodyId id) const noexcept {
        if(id>=speculative_islands_.node_island.size())return 0;
        const auto h=speculative_islands_.node_island[id];
        return h<speculative_islands_.islands.size()
            ? speculative_islands_.islands[h].static_touches : 0;
    }
    std::size_t accurate_island_static_touches(BodyId id) const noexcept {
        if(id>=accurate_islands_.node_island.size())return 0;
        const auto h=accurate_islands_.node_island[id];
        return h<accurate_islands_.islands.size()
            ? accurate_islands_.islands[h].static_touches : 0;
    }
    std::uint64_t island_topology_revision() const noexcept {
        return island_topology_revision_;
    }
    // Internal source-island instrumentation: unlike the topology
    // revision, this advances only for complete component rebuilds.
    std::uint64_t island_full_rebuild_count() const noexcept {
        return island_full_rebuild_count_;
    }
    std::uint64_t island_local_split_count() const noexcept {
        return island_local_split_count_;
    }
    // Number of ownership snapshots, excluding source active-node
    // publication snapshots. A quiet step must leave this unchanged.
    std::uint64_t island_graph_checkpoint_count() const noexcept {
        return island_graph_checkpoint_count_;
    }
    std::size_t island_dirty_route_check_count() const noexcept {
        return island_dirty_route_checks_;
    }
    std::size_t island_fast_route_hit_count() const noexcept {
        return island_fast_route_hits_;
    }
    // Advisory source mHopCounts used by IslandSim::findRoute's
    // priority queue. UINT_MAX denotes an unestablished route.
    std::uint32_t accurate_cached_route_hops(BodyId id) const noexcept {
        return id<accurate_hops_.size() ? accurate_hops_[id] :
            std::numeric_limits<std::uint32_t>::max();
    }
    // Number of edited source edge instances saved for step rollback,
    // distinct from the number of historical contact-manager handles.
    std::size_t edge_rollback_journal_size() const noexcept {
        return step_checkpoint_.edge_undo.size();
    }
    // Number of actor motions recorded by the previous step checkpoint.
    std::size_t motion_rollback_journal_size() const noexcept {
        return step_checkpoint_.motions.size();
    }
    // The accurate IslandSim owns the active Dy batch permutation.
    std::size_t active_accurate_island_count() const noexcept {
        return accurate_islands_.active_islands.size();
    }
    // The independent speculative IslandSim owns its own rigid active
    // list, reverse indices and wakeIslands initial-active boundary.
    // These views are graph-owned; they do not duplicate actor state.
    std::span<const BodyId> active_speculative_nodes() const noexcept {
        return speculative_islands_.active_nodes;
    }
    std::span<const BodyId> newly_activated_speculative_nodes() const noexcept {
        return std::span<const BodyId>(speculative_islands_.active_nodes)
            .subspan(speculative_islands_.initial_active_node_count);
    }
    std::size_t speculative_active_node_index(BodyId id) const noexcept {
        return id<speculative_islands_.active_node_index.size()
            ? speculative_islands_.active_node_index[id] : invalid_instance;
    }
    // PxsIslandSim::mActiveNodes[eRIGID_BODY_TYPE] and
    // mActiveNodeIndex in the separate accurate graph. The invalid
    // index denotes an inactive node.
    std::span<const BodyId> active_accurate_nodes() const noexcept {
        return accurate_islands_.active_nodes;
    }
    // Source IslandSim::getNodesToActivate(eRIGID_BODY_TYPE) exposes
    // the suffix appended after wakeIslands captured its initial-active
    // count. This is an indexed view into the existing active nodes.
    std::span<const BodyId> newly_activated_accurate_nodes() const noexcept {
        return std::span<const BodyId>(accurate_islands_.active_nodes)
            .subspan(accurate_islands_.initial_active_node_count);
    }
    std::size_t accurate_active_node_index(BodyId id) const noexcept {
        return id<accurate_islands_.active_node_index.size()
            ? accurate_islands_.active_node_index[id] : invalid_instance;
    }
    // Source mActivatedEdges[eCONTACT_MANAGER] is the per-pass transition
    // list, not the set of all persistently active contact managers.
    std::span<const std::uint32_t>
    activated_speculative_contact_edges() const noexcept {
        return speculative_islands_.activated_edges;
    }
    std::span<const std::uint32_t>
    activated_accurate_contact_edges() const noexcept {
        return accurate_islands_.activated_edges;
    }
    // Third-pass IslandSim::mNodesToPutToSleep for admitted rigid nodes.
    // Distinct from Dy's prior-frame "ready" flags and from the
    // speculative graph's contact-interaction deactivation.
    std::span<const BodyId> deactivating_accurate_nodes() const noexcept {
        return accurate_islands_.nodes_to_deactivate;
    }
    // Separate source IslandSim::mActiveKinematicNodes lists.
    std::span<const BodyId> active_speculative_kinematics() const noexcept {
        return speculative_islands_.active_kinematic_nodes;
    }
    std::span<const BodyId> active_accurate_kinematics() const noexcept {
        return accurate_islands_.active_kinematic_nodes;
    }
    // Source IslandSim::getDeactivatingEdges(eCONTACT_MANAGER).
    // Each graph owns its separate edge-lifetime publication; indices
    // reference the one scene-owned contact manager slot arena.
    std::span<const std::uint32_t>
    deactivating_speculative_contact_edges() const noexcept {
        return speculative_islands_.deactivating_edges;
    }
    std::span<const std::uint32_t>
    deactivating_accurate_contact_edges() const noexcept {
        return accurate_islands_.deactivating_edges;
    }
    std::size_t largest_accurate_island_size() const noexcept {
        std::size_t largest=0;
        for(std::size_t i=1;i<accurate_island_offsets_.size();++i)
            largest=std::max(largest,
                accurate_island_offsets_[i]-accurate_island_offsets_[i-1]);
        return largest;
    }

private:
    // Native conformance probes source Gu contact runs against the
    // actual Dy preparation state without introducing test-only public
    // simulation operations or a second friction-correlation path.
    friend struct ContactCorrelationSourceFixture;
    friend struct GpuPcmFrictionAnchorFixture;
    friend struct SolverIterationSourceFixture;
    friend struct ConstraintIslandSourceFixture;
    friend struct SourceSapEndpointFixture;
    friend struct GpuSapSceneAdmissionFixture;
    friend struct NativeSapTimingFixture;
    friend struct NativeThirdPassTimingFixture;
    using EdgeIndex=std::uint32_t;
    enum class Motion : std::uint8_t { Static, Dynamic, Kinematic };
    enum class Geometry : std::uint8_t { Box, Plane, Sphere, Convex, Capsule };
    static constexpr std::uint32_t pcm_normal_capacity(Geometry a,Geometry b) noexcept {
        return (a==Geometry::Sphere || b==Geometry::Sphere) &&
               a!=Geometry::Convex && b!=Geometry::Convex?1u:4u;
    }
    // Node::NodeType is independent of actor kind. Kinematics retain
    // rigid node identity but no island assignment. Other node classes
    // require their own non-rigid simulation owners, not rigid Actor
    // records or arbitrary PGS solver-body substitutions.
    enum class IslandNodeType : std::uint8_t {
        RigidBody, Articulation, DeformableSurface, DeformableVolume,
        ParticleSystem, Count
    };
    static constexpr std::size_t island_node_type_count=
        static_cast<std::size_t>(IslandNodeType::Count);
    static constexpr std::size_t rigid_node_type_index=
        static_cast<std::size_t>(IslandNodeType::RigidBody);
    // Motion determines island participation independently of geometry.
    // Kinematics have rigid graph nodes but no solver island assignment.
    static constexpr bool rigid_node(Motion motion) noexcept {
        return motion!=Motion::Static;
    }
    struct Actor {
        Motion motion = Motion::Static;
        bool alive = false;
        ShapeId first_shape=std::numeric_limits<ShapeId>::max();
        std::uint32_t shape_count=0;
        ShapeId first_simulation_shape=std::numeric_limits<ShapeId>::max();
        std::uint32_t simulation_shape_count=0;
        Vec3 position{};
        Vec3 velocity{};
        Quat orientation{};
        Vec3 angular_velocity{};
        float density = 0.0f;
        float inverse_mass = 0.0f;
        float contact_report_threshold=std::numeric_limits<float>::max();
        Transform mass_local_pose{};
        // ScBodySim::BF_KINEMATIC_MOVED and its authored target pose.
        // Target velocity is computed when dt becomes known, then the
        // target pose is published in postSolver (not before Gu).
        bool kinematic_target_pending=false;
        bool kinematic_settling=false;
        bool kinematic_tracked=false;
        Vec3 kinematic_target_position{};
        Quat kinematic_target_orientation{};
        RigidBodyDynamics dynamics{};
        // PhysX PxMassProperties + ScBodyCore inverse inertia for a box
        // about its mass center, in actor-local principal axes.
        Vec3 inverse_inertia_local{};
        // A finite extremely small mass can be admitted by the legacy
        // translational solver even when PxReal angular inverse inertia
        // cannot be represented. Do not invent an angular tensor: reject
        // angular operations on those bodies until full source admission.
        bool angular_inertia_available = false;
        // PhysX ScBodySim::VelocityMod's per-step angular delta; consumed
        // by the existing scene clock, not a second force owner.
        Vec3 pending_angular_velocity_delta{};
        Vec3 pending_linear_velocity_delta{};
        Vec3 pending_linear_acceleration{};
        Vec3 pending_angular_acceleration{};
        std::uint32_t gpu_dy_motion_dirty=gpu_dy_all_motion_dirty;
        std::uint16_t gpu_dy_force_mask=0u;
        bool gpu_dy_actor_edit_pending=false;
        // ScBodyCore::BodyCore initializes the PxsBodyCore wake counter
        // to 20 * 0.02 seconds; Dy::sleepCheck accumulates unscaled
        // motion energies until this source counter expires.
        float wake_counter=0.4f;
        Vec3 sleep_linear_acc{}, sleep_angular_acc{};
        bool ready_for_sleep=false;
        bool sleeping=false;
        // Shape overlaps and constraints both contribute to the
        // PxsBodyCore lifetime interaction count used by Dy sleep.
        std::uint32_t num_counted_interactions=0;
        std::uint32_t joint_count=0;
        // IslandSim::Node::eACTIVATING, set by a genuine authored
        // sleep-to-wake transition; consumed by wakeIslands after Gu
        // publication. Active nodes do not reawaken peers every frame.
        bool activating=false;
        bool solver_row_prepared=false;
        // Transient Dy row mapping; generation survives frame rollback so
        // rejected rows can never be revived by reused Sc frame indices.
        std::size_t solver_row_index=0;
        std::uint64_t solver_row_generation=0;
        // PxsRigidBody::mLastCCDTransform: the pose at the start of
        // this frame's Dy integration. afterIntegration uses it only
        // when third-pass IslandSim deactivated this body concurrently.
        Vec3 last_ccd_position{};
        Quat last_ccd_orientation{};
        std::uint64_t last_ccd_generation=0;
    };
    static constexpr ShapeId invalid_shape=std::numeric_limits<ShapeId>::max();
    struct Shape {
        BodyId body=0;
        Geometry geometry=Geometry::Box;
        Motion motion=Motion::Static;
        bool alive=false;
        bool simulation_shape_enabled=true;
        bool query_shape_enabled=true;
        Vec3 half_extents{};
        float radius=0.0f;
        float capsule_half_height=0.0f;
        std::shared_ptr<const ConvexMesh> convex;
        std::uint32_t convex_vertex_offset=0;
        std::uint32_t convex_vertex_count=0;
        Transform local_pose{};
        Vec3 position{};
        Quat orientation{};
        Material material{};
        float contact_offset=0.02f,rest_offset=0.0f;
        ShapeId next=invalid_shape,previous=invalid_shape;
        ShapeId next_simulation_shape=invalid_shape;
        std::uint32_t gpu_broadphase_slot=invalid_shape;
        bool device_cache_supported=true;
        std::optional<AggregateId> aggregate;
        std::array<std::uint32_t,6> encoded_bounds{};
        bool cached_bounds_current=false;
    };
    struct QuerySphereCast;
    std::vector<OverlapHit> overlap_cast(const QuerySphereCast& cast) const;
    // DyRigidBodyToSolverBody.cpp::copyToSolverBodyData and
    // PxSolverDefs.h::PxSolverBody/PxSolverBodyData. These are
    // transient source solver state owned by this scene, not a second world.
    struct SolverBody {
        Vec3 linear_velocity_delta{};
        Vec3 angular_state{};
        // DyConstraintPartition.cpp reuses PxSolverBody::solverProgress
        // (partition bit mask), maxSolverNormalProgress (last dynamic
        // partition + 1), and maxSolverFrictionProgress (static edges).
        // These are transient per-frame scheduler fields on this SAME
        // source solver body; static world rows are never partition owners.
        std::uint32_t partition_mask = 0;
        std::size_t max_dynamic_partition = 0;
        std::size_t static_constraint_count = 0;
    };
    struct SolverBodyData {
        Vec3 linear_velocity{};
        Vec3 angular_velocity{};
        float inverse_mass = 0.0f;
        std::array<Vec3, 3> sqrt_inverse_inertia{};
        Vec3 position{};
        Quat orientation{};
    };
    struct SolverBodyRow {
        SolverBody solver{};
        SolverBodyData data{};
        // DySolverControl::saveMotionVelocities saves the solver deltas
        // after position iterations, before conclude/velocity iterations.
        // DyBodyCoreIntegrator uses this snapshot to advance the pose,
        // while the final solver deltas write back next-frame velocity.
        Vec3 motion_linear_delta{};
        Vec3 motion_angular_state{};
    };
    void admit_solver_ordinal(BodyId id,bool gpu_integration);
    SolverBodyRow& prepared_solver_row(BodyId id);
    bool prepare_solver_body(BodyId id,bool gpu_integration,bool claim_source);
    // Source: DySolverContact.h::SolverContactPoint and
    // DySolverConstraintsShared.h::solveDynamicContacts. Each generated
    // contact owns its individual effective mass, angular Jacobians,
    // bias and impulse; no manifold-level normal impulse approximation.
    struct SolverContactPoint {
        Vec3 normal{};
        Vec3 ra_x_n_sqrt_inertia{};
        Vec3 rb_x_n_sqrt_inertia{};
        float velocity_multiplier = 0.0f;
        // DyContactPrepShared's compliant spring recurrence, applied on
        // every PGS normal iteration; always 1.0f for noncompliant rows.
        float impulse_multiplier = 1.0f;
        float biased_error = 0.0f;
        float unbiased_error = 0.0f;
        float applied_force = 0.0f;
        // DyContactPrepShared::extractContacts supplies the minimum
        // PxsBodyCore contact-impulse limit (overridden per-point only
        // by the source contact-modification branch, still unadmitted).
        float max_impulse = std::numeric_limits<float>::max();
        std::size_t friction_patch = 0;
    };
    // DyFrictionPatch.h, DyCorrelationBuffer.h and DySolverContact.h:
    // persistent shape-local anchors, manager-correlated patches, and the
    // two source tangential constraint axes per anchor.
    using FrictionPatch=GpuDyFrictionPatchHistory;
    struct FrictionCorrelationFrame {
        struct Endpoint {
            Quat q{};
            Vec3 p{};
            bool orientation_valid=false,position_valid=false;
            const Quat& orientation(const Scene& scene,const Actor& actor) {
                if(!orientation_valid) {
                    q=scene.mass_orientation(actor);
                    orientation_valid=true;
                }
                return q;
            }
            const Vec3& position(const Scene& scene,const Actor& actor) {
                if(!position_valid) {
                    p=scene.mass_position(actor);
                    position_valid=true;
                }
                return p;
            }
        };
        Endpoint first{},second{};
    };
    bool cached_friction_patch_valid(
        const FrictionPatch& patch,const Actor& actor0,
        const Actor& actor1,FrictionCorrelationFrame& frame) const;
    struct SolverContactFriction {
        Vec3 tangent{};
        Vec3 ra_x_t_sqrt_inertia{};
        Vec3 rb_x_t_sqrt_inertia{};
        float velocity_multiplier = 0.0f;
        float bias = 0.0f;
        float target_velocity = 0.0f;
        float applied_force = 0.0f;
    };
    // BpBroadPhaseSap::mEndPointValues/mEndPointDatas: both min
    // and max for each of three axes, with the original encoded keys.
    struct Endpoint {
        std::uint32_t value=0;
        BodyId id=0;
        // PhysX SapBox1D::mMinMax gives direct index access to a
        // volume's min/max endpoint in every axis. Store the ordinal
        // in the compact live SapVolume registry, not the retired
        // BodyId high-water arena.
        std::uint32_t volume_slot=0;
        bool is_max=false;
    };
    // BpBroadPhaseSap::mBoxBoundsMinMax retained for source mUpdated
    // detection. Each live box has one owner, independent of its six
    // axis endpoint entries.
    struct SapVolume {
        BodyId id=0;
        std::array<std::uint32_t,6> published_bounds{};
        std::array<std::array<std::uint32_t,2>,3> endpoint_positions{};
    };
    BodyId add(Actor actor);
    ShapeId attach(BodyId body,Shape shape,
                   std::optional<AggregateId> aggregate=std::nullopt);
    Actor& require(BodyId id);
    const Actor& require(BodyId id) const;
    Shape& require_shape(ShapeId id);
    const Shape& require_shape(ShapeId id) const;
    Pair body_pair(Pair shapes) const noexcept;
    Vec3 mass_position(const Actor& actor) const noexcept;
    Quat mass_orientation(const Actor& actor) const noexcept;
    void refresh_shape_pose(Shape& shape) noexcept;
    void invalidate_body_shapes(BodyId body);
    void refresh_shape_links(BodyId body);
    static Transform validated_pose(Transform pose);
    // Shared Gu collision progression, independent of Dy solver execution.
    void advance_collision_internal(bool force_update,bool checkpointed,
                                    bool defer_device_points=false,
                                    float step_seconds=0.0f);
    void update_shape_bounds(Shape& shape);
    void publish_integrated_shape_bounds(BodyId id,Actor& actor,
                                         bool device_pose=false);
    void update_bounds();
    void after_integration_cached_bounds();
    void remember_pre_integration_pose(BodyId id) noexcept;
    void reconcile_integrated_deactivations();
    void calculate_kinematic_velocities(float inverse_dt);
    void prepare_unconstrained_velocities(float seconds);
    void publish_kinematic_targets();
    void update_pairs();
    struct GpuPairEdit {
        Pair pair;
        std::size_t prior_index;
        bool found;
    };
    std::span<const GpuPairEdit> update_gpu_pairs(
        bool force_update,const std::function<void()>& independent_sc_work);
    void publish_pairs(std::span<const GpuPairEdit> edits);
    void publish_pcm_manager_route(EdgeIndex edge);
    std::size_t remap_retained_candidate(Pair pair,std::size_t ordinal) const noexcept;
    void reset_pcm_cache(std::uint32_t edge);
    void invalidate_gpu_dy_contact_materials(std::uint32_t id,bool body_scope);
    GpuDyPairMaterial prepare_contact_material(ShapeId first,
                                             ShapeId second) const;
    void update_contacts(bool defer_device_points,float step_seconds,
                         bool reuse_submitted_sources,bool retain_actor_roster);
    void prepare_gpu_dy_contact_prep(EdgeIndex edge,float seconds);
    bool prepare_gpu_dy_contact_material(Pair pair,EdgeIndex edge,
        GpuDyCandidateSource& source) const;
    bool prepare_gpu_dy_contact_source(Pair pair,std::uint32_t edge,
        GpuDyCompactContactPrep& prep,GpuDyCandidateSource& source) const;
    std::size_t gpu_pcm_refresh_index(EdgeIndex edge) const noexcept;
    void sort_pcm_manager_edits(std::vector<EdgeIndex>& edits) const;
    bool gpu_dy_contact_isolated(Pair endpoints) const noexcept;
    struct GpuPcmReservationEdit {
        EdgeIndex edge;
        bool found;
    };
    void prepare_gpu_dy_candidate_contact_preps(float seconds,
                                               bool collect_immovable=false,
                                               bool reuse_submitted_sources=false,
                                               bool reserve_pcm_rows=false,
                                               bool retained_pcm_routing=false,
                                               bool retained_numerical_membership=false,
                                               bool retained_only_epoch=false,
                                               bool retain_actor_roster=false,
                                               std::optional<std::span<const GpuPcmReservationEdit>> reservation_edits={});
    void prepare_pcm_friction_source(EdgeIndex edge,bool retained_material);
    void materialize_gpu_pcm_manifold(const ContactManifold& manifold);
    void materialize_gpu_pcm_points();
    // Original contact-manager addEdge/setEdgeConnected/removeConnection
    // lifecycle, within the existing single scene-owned island pipeline.
    std::uint32_t allocate_contact_edge(Pair bodies,Pair shapes={});
    void change_counted_interactions(Pair pair, bool attach);
    void retire_destroyed_contact_edges();
    // IslandSim::addConnectionToGraph/removeConnectionInternal,
    // two source edge instances per contact manager, per graph.
    void link_contact_edge(std::uint32_t id, bool accurate);
    void unlink_contact_edge(std::uint32_t id, bool accurate);
    // PxsIslandSim's accurate island eCONTACT_MANAGER edge array:
    // append, concatenate on merge, and swap-last on retirement.
    void append_accurate_island_edge(std::uint32_t id, std::uint32_t island);
    void remove_accurate_island_edge(std::uint32_t id);
    void update_island_connectivity(bool speculative_only=false);
    bool repair_lost_island_graph(bool accurate);
    bool repair_lost_island_graphs_concurrently();
    bool worthwhile_parallel_route_work() const noexcept;
    struct RigidStepJoin;
    void run_third_pass_worker() noexcept;
    void dispatch_third_pass_worker(bool repair_only,
                                    std::size_t solver_first=invalid_instance,
                                    bool integrate_solver=false,
                                    float seconds=0.0f,
                                    RigidStepJoin* solver_join=nullptr,
                                    std::size_t contact_first=invalid_instance);
    void join_third_pass_worker() noexcept;
    bool complete_third_pass_worker();
    bool process_third_pass_island_task(bool accurate);
    void rebuild_accurate_island_offsets();
    // A dependency-ready, synchronous lowering of third-pass lost-edge
    // repair. Source activation and whole-island deactivation consume
    // already published readiness before this frame's solver begins.
    // Concurrent continuations and non-rigid callback consumers
    // remain open. Contact-manager deactivation lists are active.
    void third_pass_island_gen();
    void deactivate_ready_islands() noexcept;
    void deactivate_ready_accurate_islands() noexcept;
    void deactivate_accurate_island(std::uint32_t handle) noexcept;
    void publish_device_accurate_deactivations();
    void deactivate_ready_speculative_islands() noexcept;
    // Serial ScPipeline::activateEdgesInternal/postThirdPassIslandGen
    // consumption for rigid eCONTACT_MANAGER, using source edge outputs.
    void consume_contact_interaction_activity() noexcept;
    void consume_activated_contact_interactions() noexcept;
    void consume_deactivated_contact_interactions() noexcept;
    void clear_activated_edges(bool checkpointed) noexcept;
    void refresh_kinematic_node(BodyId id, bool accurate) noexcept;
    void activate_contact_edge(std::uint32_t id, bool accurate) noexcept;
    void deactivate_contact_edge(std::uint32_t id, bool accurate,
                                 bool publish) noexcept;
    void activate_node_contact_edges(BodyId node) noexcept;
    void synchronize_active_island_nodes(
        bool capture_speculative_order=false) noexcept;
    void synchronize_active_island_nodes_for_graph(
        bool accurate,bool capture_speculative_order,bool reconcile_membership) noexcept;
    void retire_active_node(BodyId id,bool accurate) noexcept;
    void retire_active_island(std::uint32_t handle,bool accurate) noexcept;
    // IslandSim::wakeIslands lowering, shared by collision-only and
    // full-frame source publications. No duplicated activation owner.
    void activate_published_islands() noexcept;
    void queue_node_activation(BodyId id);
    bool lost_island_edges_retain_routes(bool accurate);
    void split_lost_island(bool accurate,BodyId seed);
    void prepare_solver_tasks(bool retain_publication);
    void prepare_constraints(float seconds);
    void append_gpu_pcm_public_patch(ContactManifold& manifold,
        bool source_body_order,std::uint64_t next_cache_epoch);
    void prepare_resident_pcm_public_patch(ContactManifold& manifold,
        std::uint64_t next_cache_epoch);
    void prepare_submitted_friction_publication();
    void prepare_contact_constraints(ContactManifold& manifold,float seconds,
        bool gpu_normal_prep,bool source_body_order,bool prewitness,
        std::uint64_t next_cache_epoch);
    void pack_gpu_dy_contact_descriptor(const ContactManifold& manifold,
        std::span<const FrictionPatch> source_patches,bool early_device_admission,
        std::size_t& explicit_order_cursor);
    void invalidate_shape_contact_history(ShapeId id);
    void erase_body_friction_history(BodyId id);
    void invalidate_contact_history(std::uint32_t id,bool body_scope,bool reset_pcm);
    void invalidate_friction_history(EdgeIndex edge) noexcept;
    void acquire_gpu_friction_history(std::span<const std::uint32_t> edges);
    void wake_shape_partners(ShapeId id);
    void publish_cpu_gu_touch_history(
        std::span<const Pair> lost_pairs,
        std::span<const ContactManifold> previous_manifolds);
    void prepare_gpu_dy_device_islands(bool selected,std::size_t task_capacity);
    std::size_t solve_gpu_distance_constraints(float seconds,std::size_t integrated);
    void validate_gpu_integration(std::size_t integrated);
    std::size_t gpu_dy_body_index(BodyId id) const;
    std::size_t gpu_dy_source_body_index(BodyId id) const;
    std::size_t gpu_dy_find_source_body_index(BodyId id) const;
    void solve_constraint_task(std::size_t task_index);
    void integrate_solver_task(std::size_t task_index,float seconds,
                               std::vector<BodyId>& ready_nodes);
    void complete_solver_end_task(std::size_t task_index,float seconds,
                                  std::vector<BodyId>& ready_nodes);
    void begin_contact_writeback();
    void begin_normal_contact_writeback();
    void begin_friction_contact_writeback();
    void publish_gpu_friction_patch(const ContactManifold& manifold,
        std::size_t patch_index,const GpuDyContactPatch& returned,bool resident_pcm);
    struct ContactPublication {
        std::size_t patches=0u,admitted=0u;
    };
    ContactPublication publish_contact_range(std::size_t first,std::size_t last,bool deferred);
    void write_back_contacts(std::size_t first,std::size_t last);
    void update_threshold_stream(float seconds);
    void publish_contact_events();
    void publish_solver_bodies(std::size_t first,std::size_t last);

    std::vector<Actor> actors_;
    std::vector<Shape> shapes_;
    std::vector<Vec3> convex_vertices_;
    // The span table is indexed by the first vertex of each cooked resource;
    // other entries remain empty. Faces and boundary indices are immutable.
    std::vector<GpuConvexFaceSpan> convex_face_spans_;
    std::vector<ConvexFace> convex_faces_;
    std::vector<std::uint32_t> convex_face_indices_;
    std::size_t uploaded_convex_vertex_count_=0;
    std::size_t rigid_shape_count_=0;
    GpuDyJointInput pack_gpu_dy_joint_input(EdgeIndex edge) const;
    void invalidate_gpu_dy_joint_static_pose(BodyId id);
    void stage_gpu_dy_joint_sources();
    void prepare_gpu_dy_joint_sources(bool staged_sources);
    void mark_gpu_dy_actor_edit(BodyId id) noexcept;
    bool gpu_dy_actor_source_selected(BodyId id) const;
    void pack_gpu_dy_actor_input(
        BodyId id,GpuDyBodyIntegrationInput& input,std::uint32_t source_flags,
        bool include_motion) const;
    GpuDyIntegrationSource prepare_gpu_dy_integration_source(
        BodyId id,GpuDyActorMetadataView metadata) const;
    static void own_gpu_dy_source_ordinal(
        std::vector<std::uint64_t>& ownership,std::size_t ordinal);
    void own_gpu_dy_solver_source(BodyId id,std::size_t ordinal);
    void own_gpu_dy_dense_suffix(std::size_t first,std::size_t end);
    std::size_t gpu_dy_free_result_ordinal(std::size_t index) const;
    std::uint32_t gpu_dy_independent_slot(BodyId id) const noexcept;
    void append_gpu_dy_independent_source(BodyId id);
    void erase_gpu_dy_independent_source(BodyId id);
    std::size_t gpu_dy_scheduled_result_ordinal(BodyId id) const;
    std::size_t gpu_dy_integration_count() const noexcept {
        return gpu_dy_integration_sources_.size()+
            (gpu_dy_prewitness_solve_?gpu_dy_independent_sources_.size():0u);
    }
    GpuDyBodyOrdinalView gpu_dy_host_body_ordinals() const;
    enum class GpuDySourceMode { Claimed,Scheduled,Staging };
    GpuDyIntegrationView gpu_dy_integration_view(
        float seconds,GpuDySourceMode mode=GpuDySourceMode::Claimed);
    GpuDySourceIdentity gpu_dy_integration_source(std::size_t ordinal) const noexcept {
        if(gpu_dy_prewitness_solve_ && ordinal>=gpu_dy_integration_sources_.size())
            return gpu_dy_independent_sources_[ordinal-gpu_dy_integration_sources_.size()];
        return gpu_dy_source_owned(gpu_dy_integration_ownership_,ordinal)
            ?gpu_dy_integration_sources_[ordinal]:GpuDySourceIdentity{};
    }
    void load_gpu_dy_integration_input(const GpuDyIntegrationSource& source,
        float seconds,bool staging,GpuDyBodyIntegrationInput& input) const;
    void begin_gpu_dy_actor_staging();
    static std::uint32_t gpu_dy_authored_candidate_word(
        const Actor&,const RigidBodyDynamics&) noexcept;
    static std::uint32_t gpu_dy_candidate_activity_word(
        const Actor& actor) noexcept;
    void publish_gpu_dy_candidate_activity(BodyId id) noexcept;
    void append_gpu_dy_actor_source(BodyId id,bool immovable=false,
                                    bool include_dormant=false,
                                    bool collect_cached_nodes=false);
    void submit_gpu_dy_actor_staging();
    static constexpr EdgeIndex invalid_edge=std::numeric_limits<EdgeIndex>::max();
    static constexpr std::size_t invalid_instance=
        std::numeric_limits<std::size_t>::max();
    struct EdgeInstance {
        std::size_t next=invalid_instance;
        std::size_t prev=invalid_instance;
        bool linked=false;
    };
    // Gu::PersistentContactManifold, admitted plane/box specialization.
    // Shape-local anchors belong to the same persistent Sc manager edge
    // as touch/island state. No second cache owner or transient PCM world.
    // Persistent witnesses are expressed in each shape's local space.
    // Each normal belongs to the second shape's frame, as does depth.
    struct PcmPersistentContact {
        Vec3 local_a{}, local_b{}, normal_b{};
        float separation=0.0f;
    };
    struct PcmManifoldCache {
        std::array<PcmPersistentContact,4> points{};
        Vec3 relative_position{};
        Quat relative_rotation{};
        Quat orientation_a{}, orientation_b{};
        PcmGjkWarmstart warmstart{};
        std::uint8_t count=0;
        bool initialized=false;
        // Device Gu owns the persistent witness cache only for
        // managers whose contacts were generated by GPU PCM.
        bool device_history=false;
    };
    std::vector<PcmPersistentContact> pcm_plane_candidates_;
    std::vector<std::uint8_t> pcm_plane_chosen_;
    static void refresh_pcm_contact_points(
        PcmManifoldCache& cache, Vec3 position_a_in_b,
        Quat rotation_a_in_b, float projection_break);
    static void reduce_pcm_box_five(
        PcmManifoldCache& cache, const PcmPersistentContact& new_contact);
    static void reduce_pcm_box_batch(
        PcmManifoldCache& cache,
        std::span<const PcmContactCandidate> candidates,
        float tolerance_length);
    std::uint8_t generate_pcm_plane_box(
        const Shape& plane, const Shape& box, float contact_distance,
        PcmManifoldCache& cache, std::span<ContactPoint> output);
    std::uint8_t generate_pcm_box_box(
        const Shape& first, const Shape& second, float contact_distance,
        PcmManifoldCache& cache, std::span<ContactPoint> output);
    std::uint8_t generate_pcm_convex_pair(
        const Shape& first,const Shape& second,float contact_distance,
        PcmManifoldCache& cache,std::span<ContactPoint> output);
    static std::uint8_t publish_gpu_pcm_box_box(
        const GpuPcmBoxResult& gpu,PcmManifoldCache& cache,
        std::span<ContactPoint> output,bool defer_points,
        bool require_normal);
    enum class IslandEdgeType : std::uint8_t {
        ContactManager, Constraint
    };
    struct IslandEdge {
        IslandEdgeType type=IslandEdgeType::ContactManager;
        Pair pair{};                // PhysX mEdgeNodeIndices[2*EdgeIndex]
        bool live=false;            // allocated by addContactManager
        bool connected=false;       // source accurate mConnectedMap bit
        bool retiring=false;        // removeConnection, pending post-third-pass
        bool interaction_active=false; // Sc::InteractionFlag::eIS_ACTIVE
        // ScNPhaseCore::shouldSwapBodies decides oriented shape order
        // before constructing the persistent contact manager. Its
        // same-type rule puts the higher ActorID first, and its rigid
        // static rule puts the dynamic participant first. Canonical
        // BodyId ordering remains solely the edge/event lookup key.
        bool gu_order_reversed=false;
        // Geometry classification follows the contact manager lifetime.
        std::uint8_t pcm_candidate_capacity=0u;
        bool pcm_plane_pair=false;
        bool pcm_candidate_complete=false;
        bool pcm_manager_route=false;
        // ScConstraintSim owns authored 1D data; this edge stores
        // only the typed graph-to-constraint index.
        EdgeIndex constraint_id=invalid_edge;
        // Source IG::Edge::eINSERTED is distinct from the accurate
        // mConnectedMap bit. New Sc constraints can be destroyed before
        // the first island pass ever appends their edge to an island.
        bool indexed_accurate=false;
        PcmManifoldCache pcm_cache{};
        // IG::Edge::eACTIVE/eACTIVATING belong to independent IslandSims.
        std::uint8_t speculative_state=0, accurate_state=0;
        // PhysX mEdgeInstances[2*EdgeIndex + endpoint] for the separate
        // speculative and accurate IslandSim graphs.
        std::array<EdgeInstance,2> speculative{};
        std::array<EdgeInstance,2> accurate{};
        // Ordered accurate-island manager membership. These are links in
        // the existing source EdgeIndex slot, not another contact owner.
        EdgeIndex island_prev=invalid_edge, island_next=invalid_edge;
        Pair shapes{};
    };
    // Source HandleManager-style reusable slots. Active handles align
    // with the one authoritative sorted SAP pair stream; the slots own
    // lifecycle and accurate touch state, not another collision graph.
    std::vector<IslandEdge> island_edges_;
    // Constraint edges consume the same IslandSim EdgeIndex allocator
    // and intrusive endpoint heads as eCONTACT_MANAGER. Their persistent
    // identity is independent of overlapping Gu shape pairs.
    std::vector<EdgeIndex> active_constraint_handles_;
    // ScConstraintSim and Dy::Constraint::index are separate from the
    // IslandSim EdgeIndex, with recycled IDTracker indices.
    enum class JointKind : std::uint8_t { Distance, Fixed, Spherical, Revolute, Prismatic };
    struct ConstraintRecord {
        EdgeIndex edge=invalid_edge;
        float distance_length=0.0f;
        bool live=false;
        JointKind kind=JointKind::Distance;
        // Public world IDs encode this generation with the existing
        // recycled ScConstraintSim slot, not its reusable EdgeIndex.
        std::uint32_t generation=0;
        Transform local_a{},local_b{};
        bool swapped=false;
    };
    std::vector<ConstraintRecord> constraint_records_;
    std::vector<EdgeIndex> free_constraint_ids_;
    std::size_t live_joint_row_count_=0u;
    std::uint64_t gpu_dy_joint_admission_revision_=0u;
    static constexpr std::uint32_t joint_row_count(JointKind kind) noexcept {
        return kind==JointKind::Distance?1u:kind==JointKind::Spherical?3u:
            kind==JointKind::Fixed?6u:5u;
    }
    EdgeIndex add_constraint_edge(BodyId a, BodyId b);
    // Center-anchor equal-limit PxDistanceJoint: its source
    // Px1DConstraint has one translational row and no angular Jacobian.
    EdgeIndex add_distance_constraint(BodyId a,BodyId b,float length,
                                      Vec3 local_a={},Vec3 local_b={});
    EdgeIndex add_joint(BodyId a,BodyId b,ConstraintRecord record);
    ConstraintId joint_token(EdgeIndex edge) const noexcept;
    void remove_constraint_edge(EdgeIndex id);
    // One aggregate count, derived only from transitions on the same
    // authoritative EdgeIndex contact-manager slots.
    std::size_t active_contact_interaction_count_=0;
    std::vector<EdgeIndex> active_edge_handles_, next_edge_handles_;
    std::vector<EdgeIndex> retired_edge_handles_, free_edge_handles_;
    // Intrusive endpoint heads. Speculative contact adjacency includes
    // static actors for authored edits; they never become island nodes.
    std::vector<std::size_t> speculative_node_first_, accurate_node_first_;
    // PxsIslandSim::IslandSim owns persistent island handles, a per-node
    // island ID and intrusive island-node membership. This *replaces*
    // the provisional union/find roots/ranks; the contact-manager graph
    // above remains the sole authoritative source for connectivity.
    // Every dynamic rigid node belongs to exactly one live island in
    // each speculative/accurate graph, including isolated nodes.
    struct IslandGraph {
        using IslandId=std::uint32_t;
        static constexpr IslandId invalid=std::numeric_limits<IslandId>::max();
        struct Island {
            BodyId root=std::numeric_limits<BodyId>::max();
            BodyId tail=std::numeric_limits<BodyId>::max();
            std::size_t count=0;
            bool live=false;
            // Accurate graph: index into the contiguous Dy node ranges.
            std::uint32_t accurate_batch=invalid;
            // IslandSim::mIslandStaticTouchCount, updated on static-edge
            // found/lost and transferred on dynamic-island merges.
            std::size_t static_touches=0;
            // Per-island ordered eCONTACT_MANAGER edges. The indexed
            // descriptor stream reads these slots, not Gu pair order.
            EdgeIndex first_contact=invalid_edge, last_contact=invalid_edge;
            std::size_t contact_count=0;
            EdgeIndex first_constraint=invalid_edge, last_constraint=invalid_edge;
            std::size_t constraint_count=0;
            // mActiveIndex, invalid outside the source mActiveIslands list.
            std::size_t active_index=invalid_instance;
            // Per-node-type membership, distinct from the aggregate
            // island size used by source merge/split heuristics. A new
            // node category must never be admitted as a rigid body.
            std::array<std::size_t,island_node_type_count> node_type_counts{};
        };
        std::vector<Island> islands;
        std::vector<IslandId> active_islands;
        // Source mActivatingNodes order, independently published by
        // each IslandSim. This is a pending event stream, not a second
        // actor owner or a global sorted waking-body registry.
        std::vector<BodyId> activating_nodes;
        // Per-publication duplicate suppression for the source
        // mActivatingNodes stream. Stamped scratch, not another owner.
        std::vector<std::uint32_t> activating_seen;
        std::uint32_t activating_generation=0;
        // Reusable island-handle visit stamps for reconciling source
        // active-node transitions without walking dormant islands.
        std::vector<std::uint32_t> active_island_seen;
        std::uint32_t active_island_visit_stamp=0;
        std::vector<IslandId> node_island;
        // PxsIslandSim::Node::mType belongs to the IslandSim node slot,
        // not the rigid Actor class or a Dy PxSolverBody. Both graphs
        // retain their own copy of the node metadata and island IDs.
        std::vector<IslandNodeType> node_type;
        std::vector<BodyId> node_next, node_prev;
        // IslandSim::Node::mStaticTouchCount for live dynamic nodes.
        std::vector<std::uint32_t> node_static_touches;
        std::vector<IslandId> free_handles;
        // IslandSim::mActiveNodes / mActiveNodeIndex (rigid type).
        // markInactive uses swap-last, keeping the map O(1) to update.
        // The node IDs are references into actors_, not copied bodies.
        std::vector<BodyId> active_nodes;
        std::vector<std::size_t> active_node_index;
        // Kinematics remain outside the rigid active-node/PGS ranges.
        // Their indexed activity derives from live references or targets.
        std::vector<BodyId> active_kinematic_nodes;
        std::vector<std::size_t> active_kinematic_index;
        // IslandSim::mInitialActiveNodeCount[eRIGID_BODY_TYPE] splits
        // the original active prefix from the wakeIslands additions.
        // markInactive may shrink this prefix by relocating its tail.
        std::size_t initial_active_node_count=0;
        // Cleared at the next third pass; authoritative prior-frame
        // ready flags determine the members to deactivate.
        std::vector<BodyId> nodes_to_deactivate;
        // PxsIslandSim::deactivateNodeInternal emits each active
        // contact-manager edge when its last awake endpoint sleeps.
        // A lost/retired edge is not a sleep-deactivation event.
        std::vector<EdgeIndex> deactivating_edges;
        std::vector<EdgeIndex> activated_edges;
        std::size_t active_edge_count=0; // mActiveEdgeCount[eCONTACT_MANAGER]
        std::vector<EdgeIndex> deactivating_constraint_edges;
        std::vector<EdgeIndex> activated_constraint_edges;
        std::size_t active_constraint_edge_count=0; // mActiveEdgeCount[eCONSTRAINT]
        // IslandSim::Node::mActiveRefCount is incremented on
        // markEdgeActive and decremented on removeEdgeFromActivatingList
        // only if BOTH edge endpoints are non-static. These counts are
        // prerequisites for correct kinematic activation admission.
        std::vector<std::uint32_t> active_reference_counts;
    };
    IslandGraph speculative_islands_, accurate_islands_;
    // Each third-pass IslandSim independently excludes islands touched
    // by an active kinematic before examining prior Dy sleep readiness.
    std::uint32_t mark_kinematic_awake(IslandGraph& graph,
                                       bool accurate) noexcept;
    // Bound the noexcept motion journal by living rigid actors rather
    // than the historical BodyId watermark that includes retired actors.
    std::size_t live_dynamic_count_=0;
    // This is a sparse active-kinematic *reference stream* into actors_,
    // not another body registry. Includes one settling frame to zero
    // source kinematic velocities after the target was published.
    std::vector<BodyId> active_kinematic_targets_;
    // Dy::DynamicsContext::iterateIslandsNodes consumes the accurate
    // active-island node sequence. These are existing actor identifiers,
    // not a duplicated actor or solver-body registry.
    std::vector<BodyId> accurate_island_nodes_;
    std::vector<std::size_t> accurate_island_offsets_;
    // Independent IslandSim route traversal and split migration storage.
    // Generations retain capacity without scanning dormant actor slots.
    struct IslandRouteScratch {
        std::vector<BodyId> queue, predecessor, split_members;
        std::vector<EdgeIndex> predecessor_edge, split_edges;
        std::vector<std::uint32_t> seen, confirmed;
        std::uint32_t visit_stamp=0, confirmed_stamp=0;
    };
    IslandRouteScratch speculative_route_scratch_, accurate_route_scratch_;
    // Rare rigid sleep publication: process each speculative island
    // exactly once when its final member sleeps. Indexed by root BodyId
    // to avoid an O(all islands) scan or post-commit allocations.
    std::vector<std::uint32_t> speculative_sleep_seen_;
    std::uint32_t speculative_sleep_visit_stamp_=0;
    // Transient source third-pass candidate order. Accurate node sleep
    // and speculative edge loss nominate islands, but only speculative
    // mActiveIndex determines their deactivation publication order.
    // Reserve in the throwing checkpoint before noexcept island work.
    struct SpeculativeSleepCandidate {
        IslandGraph::IslandId handle;
        std::size_t discovery;
    };
    std::vector<SpeculativeSleepCandidate> speculative_sleep_order_;
    std::vector<IslandGraph::IslandId> accurate_device_sleep_order_;
    // Only contact-bearing owners affected by active-list mutations
    // participate in the retained manager publication permutation.
    struct ManagerPublicationGroup {
        IslandGraph::IslandId handle;
        std::size_t old_index;
    };
    struct ManagerPublicationEdit {
        std::size_t position,first;
        IslandGraph::IslandId handle;
        bool erase;
    };
    std::vector<ManagerPublicationGroup> changed_manager_groups_;
    std::vector<ManagerPublicationEdit> manager_publication_edits_;
    // Saved at the wake/third-pass boundary, BEFORE the active-node
    // reconciliation can swap-last and retire speculative split handles.
    // This is generation-stamped scratch, not another island owner.
    struct SpeculativePreRetirementIndex {
        std::size_t index=invalid_instance;
        std::uint32_t generation=0;
    };
    std::vector<SpeculativePreRetirementIndex>
        speculative_pre_retirement_index_;
    std::uint32_t speculative_pre_retirement_generation_=0;
    // Source processLostEdges can make a formerly awake speculative
    // island entirely inactive merely by disconnecting its last awake
    // member. Retain both resulting roots as third-pass candidates;
    // no duplicate actor registry or speculative-wide sleep scan.
    std::vector<BodyId> speculative_split_sleep_candidates_;
    // Dy::sleepCheck publishes the transition to source
    // Node::isReadyForSleeping for the NEXT island generation.
    // Feed the speculative producer directly, independently of the
    // accurate producer's mNodesToPutToSleep output.
    std::vector<BodyId> speculative_ready_nodes_;
    // Separate writable lanes for concurrently completing source
    // PxsSolverEndTask integration/sleepCheck continuations. Each is
    // merged in task order after the join, preserving ready-node order.
    std::vector<BodyId> solver_ready_caller_, solver_ready_worker_;
    // The two source ThirdPassTask producers mutate separate IslandSims.
    // Their shared checkpoint records both graph edge/reference fields:
    // serialize only that sparse recording + edge mutation, not the
    // graph scans or per-island deactivation itself.
    mutable std::mutex third_pass_edge_mutex_;
    // Counts actual worker dispatches; quiet frames do not create a thread.
    std::size_t concurrent_third_pass_dispatches_=0;
    std::size_t concurrent_lost_route_dispatches_=0;
    std::size_t overlapped_dy_preintegration_dispatches_=0;
    std::size_t third_pass_worker_start_count_=0;
    std::size_t concurrent_solver_dispatches_=0;
    std::size_t concurrent_integration_dispatches_=0;
    std::size_t concurrent_solver_worker_jobs_=0;
    std::size_t concurrent_contact_publications_=0;
    bool parallel_solver_enabled_=true;
    // Published by existing source contact/1D preparation, not a
    // second scan over all task descriptors on each active PGS frame.
    bool solver_kinematic_participant_=false;
    // Admit independent source PGS task groups only when both ranges
    // contain useful work; small tasks avoid the worker handoff.
    std::size_t parallel_solver_min_descriptors_=256;
    bool parallel_third_pass_enabled_=true;
    // Two route searches need enough graph-local endpoints to amortize
    // waking a second CPU worker. The source graph algorithms remain
    // unchanged; benchmarks can set this floor to zero for raw scaling.
    std::size_t parallel_third_pass_min_dirty_nodes_=256;
    // IslandSim::mDirtyMap, mFastRoute and mHopCounts lowerings for the
    // admitted all-awake rigid-node graph. Fast routes are advisory and
    // validated against current intrusive adjacency on every use.
    std::vector<BodyId> speculative_dirty_nodes_, accurate_dirty_nodes_;
    // IslandSim::mDirtyMap lowers to reusable per-graph membership bits.
    // Reset only touched nodes after a pass or a failed publication.
    std::vector<std::uint8_t> speculative_dirty_map_, accurate_dirty_map_;
    std::vector<BodyId> speculative_fast_route_, accurate_fast_route_;
    // Each cached hop refers directly to its source contact-manager edge.
    // Fast-path validation checks the slot and both linked instances,
    // never rescanning a high-degree node's intrusive adjacency.
    std::vector<EdgeIndex> speculative_fast_edge_, accurate_fast_edge_;
    std::vector<std::uint32_t> speculative_hops_, accurate_hops_;
    std::vector<std::uint64_t> speculative_hint_stamps_, accurate_hint_stamps_;
    std::uint64_t speculative_hint_epoch_=1, accurate_hint_epoch_=1;
    std::size_t island_dirty_route_checks_=0, island_fast_route_hits_=0;
    std::size_t speculative_island_count_ = 0;
    std::size_t accurate_island_count_ = 0;
    std::uint64_t island_topology_revision_ = 0;
    std::uint64_t island_full_rebuild_count_ = 0;
    std::uint64_t island_local_split_count_ = 0;
    std::uint64_t island_graph_checkpoint_count_ = 0;
    bool speculative_connectivity_prepared_=false;
    bool island_topology_dirty_ = true;
    // Source Dy rows are dense among current contact/1D participants.
    // Actor generation-stamped indices resolve their owning rows without
    // allocating transient state for retired or free-flight actors.
    std::vector<SolverBodyRow> solver_rows_;
    std::size_t solver_ordinal_count_=0u;
    // A failed frame restores the published frame index but deliberately
    // retains scratch rows. Unique preparation generations prevent those
    // rejected rows from being mistaken for current contact participants.
    // This is transient Dy state, not a second scene publication clock.
    std::uint64_t solver_preparation_generation_=0;
    // Reusable flat Dy normal-constraint stream; patch ownership and all
    // point offsets remain with this scene, not with allocating manifolds.
    std::vector<SolverContactPoint> solver_contact_points_;
    // GPU Dy keeps source Gu ordinals but no CPU numerical normal rows.
    std::size_t prepared_contact_rows_=0u;
    // DyFrictionCorrelation::ContactPatchData is constructed from
    // CONTIGUOUS runs of compatible Gu contacts before friction patch
    // correlation; one reused scratch arena, not per-manager objects.
    struct ContactPatchData {
        std::size_t start=0, count=0, next=invalid_instance;
        Vec3 normal{}, bounds_min{}, bounds_max{};
    };
    std::vector<ContactPatchData> contact_patch_scratch_;
    // The source correlates each contact run with a friction patch via
    // a reverse-linked list. Its ordered solver contact stream retains
    // global Gu row IDs, preserving original Gu-indexed writeback.
    std::vector<std::size_t> solver_contact_order_;
    // DySolverConstraints.cpp::writeBackContact output is indexed by the
    // same authoritative Gu contact offset, irrespective of Dy ordering.
    // Capacity persists, while output is explicitly invalidated on a
    // collision-only advancement.
    std::vector<double> normal_impulse_writeback_;
    std::vector<FrictionPatchWriteback> friction_impulse_writeback_;
    // DyThresholdTable::build and PxsForceThresholdTask's previous/current
    // exceeded-force streams and mapped change stream. Reused scene-owned
    // storage; BodyIds are stable within this scene's lifetime.
    struct ThresholdPair {
        ForceThresholdKey key{};
        double impulse=0.0;
        float threshold=0.0f;
    };
    // Reused authoritative-state checkpoint for the strong step failure
    // boundary. Transient solver rows/descriptors and scratch are rebuilt
    // on retry; only observable state and persistent contact history are
    // saved. This is a journal, not an independent scene or solver.
    struct StepCheckpoint {
        struct Motion {
            BodyId id=0;
            Vec3 position{}, velocity{}, angular_velocity{};
            Quat orientation{};
            Vec3 pending_angular_velocity_delta{};
            Vec3 pending_linear_velocity_delta{};
            Vec3 pending_linear_acceleration{};
            Vec3 pending_angular_acceleration{};
            float wake_counter=0.4f;
            Vec3 sleep_linear_acc{}, sleep_angular_acc{};
            bool ready_for_sleep=false;
            bool sleeping=false;
            bool activating=false;
            bool kinematic_target_pending=false;
            bool kinematic_settling=false;
            std::uint16_t gpu_dy_force_mask=0u;
        };
        struct ShapeBounds {
            ShapeId id;
            std::array<std::uint32_t,6> encoded_bounds;
            bool cached_bounds_current;
        };
        std::vector<ShapeBounds> shape_bounds;
        // Only dynamic motion is mutated by a step. Static geometry,
        // material ownership and immutable mass properties stay in actors_.
        std::vector<Motion> motions;
        // Pending prior-Dy readiness is a cross-frame island input.
        // Snapshot only the touched nodes, not every historical actor.
        std::vector<BodyId> speculative_ready_before;
        bool speculative_ready_consumed=false;
        // Sparse undo records for intrusive source EdgeInstances and
        // per-node list heads. Replayed in reverse order on failure;
        // unchanged or historically allocated slots incur no copies.
        struct EdgeUndo { EdgeIndex id; IslandEdge previous; };
        struct HintUndo {
            BodyId node;
            BodyId next;
            EdgeIndex edge;
            std::uint32_t hops;
            std::uint64_t stamp;
            bool accurate;
        };
        struct HeadUndo {
            BodyId node;
            bool accurate;
            std::size_t previous;
        };
        std::vector<EdgeUndo> edge_undo;
        struct ActivityUndo {
            EdgeIndex id;
            std::uint8_t speculative, accurate;
            bool interaction_active;
        };
        std::vector<ActivityUndo> activity_undo;
        // Share endpoint stamps for IslandSim active references and
        // ScBodySim lifetime interactions. Some newly admitted nodes
        // have no graph reference slots before the first island pass.
        struct ReferenceUndo {
            BodyId node;
            std::uint32_t speculative, accurate, counted_interactions;
        };
        std::vector<ReferenceUndo> reference_undo;
        std::size_t initial_speculative_references=0;
        std::size_t initial_accurate_references=0;
        // Each source IslandSim records and rolls back its own route hints.
        std::vector<HintUndo> speculative_hint_undo, accurate_hint_undo;
        std::vector<HeadUndo> head_undo;
        std::size_t initial_edges=0;
        std::size_t initial_active_interactions=0;
        std::size_t initial_speculative_hints=0, initial_accurate_hints=0;
        std::uint64_t speculative_hint_epoch=1, accurate_hint_epoch=1;
        std::size_t initial_speculative_heads=0;
        std::size_t initial_accurate_heads=0;
        std::vector<EdgeIndex> retired_handles, free_handles;
        bool handles_saved=false;
        // These prior caches remain in scene-owned scratch on rotation.
        std::uint64_t friction_cache_epoch=0, threshold_cache_epoch=0;
        // A quiet step reuses published Gu manifold storage. Save only
        // descriptor slots actually overwritten by Dy preparation or
        // writeback; dirty Gu republication is undone by arena swap.
        struct ManifoldSolverMetadata {
            std::size_t index=0;
            std::size_t solver_offset=0;
            std::size_t friction_patch_offset=0;
            std::uint8_t friction_patch_count=0;
            std::uint64_t prepared_friction_epoch=0;
        };
        std::vector<ManifoldSolverMetadata> quiet_manifold_metadata;
        bool quiet_manifold_undo_enabled=false;
        std::vector<double> normal_impulses;
        std::vector<FrictionPatchWriteback> friction_impulses;
        std::vector<ForceThresholdReport> threshold_changes;
        std::vector<std::size_t> partition_ends;
        // Structural and active-list snapshots are independently lazy.
        IslandGraph speculative_islands, accurate_islands;
        // Bit 0 is speculative, bit 1 accurate; published after copy.
        std::atomic<std::uint8_t> graph_ownership_mask{0};
        std::array<bool,2> active_nodes_saved{},active_islands_saved{};
        // Ordinary activity edits are reversible append/swap-last operations.
        struct ActiveEdit {
            std::uint32_t id;
            std::size_t index, prefix_tail=invalid_instance;
        };
        struct ActiveIslandEdit {
            std::uint32_t id, moved=IslandGraph::invalid;
            std::size_t index=invalid_instance;
        };
        std::array<std::vector<ActiveEdit>,2> active_node_edits;
        std::array<std::vector<ActiveIslandEdit>,2> active_island_edits;
        // Edge publication does not change component ownership. Journal
        // only the modified slots preceding a structural snapshot.
        struct IslandEdgeListUndo {
            IslandGraph::IslandId owner;
            EdgeIndex first,last;
            std::size_t count;
            bool constraint;
        };
        struct StaticTouchUndo {
            IslandGraph::IslandId owner;
            BodyId node;
            std::size_t total;
            std::uint32_t count;
            bool accurate;
        };
        std::vector<IslandEdgeListUndo> island_edge_list_undo;
        std::vector<StaticTouchUndo> static_touch_undo;
        std::vector<BodyId> accurate_nodes;
        std::vector<std::size_t> accurate_offsets;
        std::vector<std::size_t> indexed_managers;
        std::size_t speculative_count=0, accurate_count=0;
        std::uint64_t topology_revision=0, frame_index=0;
        std::uint64_t solved_result_frame=0;
        std::uint64_t full_rebuild_count=0;
        std::uint64_t local_split_count=0;
        std::uint64_t graph_checkpoint_count=0;
        std::size_t dirty_route_checks=0, fast_route_hits=0;
        std::uint64_t pair_epoch=0, contact_epoch=0;
        std::uint64_t manifold_lookup_generation=0;
        std::uint64_t quiet_event_epoch=0;
        bool topology_dirty=true, dirty=true;
        bool plane_pair_membership_dirty=false;
        bool authored_activation_pending=false;
        bool includes_solver_state=true;
        bool indexed_managers_saved=false;
        void capture(Scene& scene, bool capture_solver_state=true);
        void save_motion(Scene& scene, BodyId id) noexcept;
        void save_manifold_solver_metadata(Scene& scene,
                                           std::size_t index);
        void save_edge(const Scene& scene, EdgeIndex id);
        void save_activity(Scene& scene, EdgeIndex id) noexcept;
        void save_reference(Scene& scene, BodyId node) noexcept;
        void save_hint(const Scene& scene, BodyId node, bool accurate);
        void save_head(const Scene& scene, BodyId node, bool accurate);
        void save_handle_lists(const Scene& scene);
        void save_graph_ownership(Scene& scene, bool accurate);
        void save_island_edge_list(const Scene& scene,IslandGraph::IslandId owner,bool constraint);
        void save_static_touch(const Scene& scene,bool accurate,BodyId node,IslandGraph::IslandId owner);
        void save_active_nodes(Scene& scene,bool accurate) noexcept;
        void save_active_islands(Scene& scene,bool accurate) noexcept;
        void rollback(Scene& scene) noexcept;
    };
    StepCheckpoint step_checkpoint_;
    std::vector<std::uint64_t> motion_undo_generations_;
    std::uint64_t motion_undo_generation_=0;
    // Frame-local validity for source mLastCCDTransform on the rigid
    // Actor itself. Avoid a second per-body index or frame-wide reset.
    std::uint64_t rigid_integration_generation_=0;
    std::vector<std::uint64_t> manifold_undo_generations_;
    std::uint64_t manifold_undo_generation_=0;
    // Only changed EdgeIndex states are journaled for frame rollback.
    std::vector<std::uint64_t> activity_undo_generations_;
    std::uint64_t activity_undo_generation_=0;
    std::vector<std::uint64_t> reference_undo_generations_;
    std::uint64_t reference_undo_generation_=0;
    // Only an in-progress failure-atomic publication may journal activity.
    // Quiet collision queries mutate no rollback state and remain noexcept.
    bool activity_checkpoint_active_=false;
    std::size_t threshold_reporter_count_=0;
    std::vector<ThresholdPair> threshold_current_;
    std::vector<ThresholdPair> threshold_previous_;
    std::uint64_t threshold_cache_epoch_=0;
    std::vector<ForceThresholdReport> threshold_changes_;
    // Dy's partitioned descriptor carries source-ordered solver body IDs
    // directly. Resolve Sc edge/Gu orientation once before every PGS pass;
    // preserve 16-byte indexed records for portable device execution.
    struct ConstraintDescriptor {
        std::uint32_t index=0;
        BodyId body0=0, body1=0;
        std::uint32_t row_count=0;
    };
    static_assert(sizeof(ConstraintDescriptor)==16u &&
                  alignof(ConstraintDescriptor)==4u);
    // Stable conflict scatter resolves source ActorIDs to dense solver
    // row indices; the static-world participant has no writable row.
    using SolverConstraintDescriptor=GpuDyDistanceDescriptor;
    static_assert(sizeof(SolverConstraintDescriptor)==16u &&
                  alignof(SolverConstraintDescriptor)==4u);
    static constexpr std::uint32_t invalid_solver_row=
        std::numeric_limits<std::uint32_t>::max();
    std::vector<ConstraintDescriptor> constraint_descriptors_;
    std::vector<std::size_t> constraint_partitions_;
    // Reusable unassigned descriptor list for each 32-bit mask wave.
    std::vector<std::size_t> pending_dynamic_constraints_;
    // DyDynamicsBase::iterateIslandsIslandEdges source-indexed manager
    // sequence, expressed as indices into the authoritative Gu manifolds.
    // Both the constraint partitioner and its stable output consume it.
    std::vector<std::size_t> indexed_managers_;
    // Additional eCONSTRAINT 1D rows are indexed by their existing
    // island EdgeIndex, never stored as shape-contact managers.
    std::vector<EdgeIndex> indexed_joints_;
    struct JointRow {
        // The partitioned source descriptor owns this row's edge endpoints.
        Vec3 axis{};
        Vec3 angular_a{},angular_b{};
        float inverse_mass_a=0.0f,inverse_mass_b=0.0f;
        float constant=0.0f,unbiased_constant=0.0f;
        float velocity_multiplier=0.0f,applied_force=0.0f;
    };
    std::vector<JointRow> joint_rows_;
    // DyDynamicsContext::updatePostKinematic's contiguous source task
    // groups: cumulative offsets into indexed_managers_. The admitted
    // rigid-only default batches 128 bodies or until one contact exists.
    // Scratch boundaries only; source islands and Gu managers own data.
    // Serial lowering of DyDynamicsContext task chains. Iteration counts
    // come from the MAXIMUM of each chain's active PxsBodyCore counts,
    // and are never promoted to a scene-global maximum.
    struct SolverTask {
        std::size_t first_batch=0, batch_end=0;
        std::size_t manager_end=0, partition_end=0;
        std::size_t constraint_end=0, solver_body_end=0;
        std::uint8_t position_iterations=0, velocity_iterations=0;
        std::size_t joint_end=0;
        std::size_t gpu_free_end=0;
    };
    // CPU lowering of ScPipeline's two producers of mPostSolver:
    // PxsSolverEndTask for each Dy active-island task chain and
    // mProcessLostContactsTask3 after the speculative/accurate third
    // pass. A chain is complete only after its rigid bodies have been
    // integrated and sleep-checked. This is a frame-local dependency
    // join, not a second scheduler, a task queue or a persistent owner.
    struct RigidStepJoin {
        std::span<std::uint32_t> solver_completion_stamps{};
        std::uint32_t completion_generation=0;
        std::size_t outstanding_solver_tasks=0;
        // The caller and source task worker may finish different Dy
        // chains in either order; serialize only the completion edge.
        std::mutex solver_completion_mutex;
        bool accurate_third_pass_joined=false;
        bool speculative_third_pass_joined=false;
        bool third_pass_joined=false;
        bool lost_contacts_joined=false;
        bool solver_dispatched=false;
        bool post_solver_completed=false;
        bool after_integration_completed=false;
        bool finalization_completed=false;
        bool results_published=false;
        void finish_accurate_third_pass();
        void finish_speculative_third_pass();
        void finish_third_pass();
        void finish_lost_contacts();
        void dispatch_solver_tasks(std::span<std::uint32_t> stamps,
                                   std::uint32_t generation);
        void finish_solver_task(std::size_t task_index);
        void require_post_solver() const;
        void finish_post_solver();
        void finish_after_integration();
        void finish_finalization();
        void publish_results();
    };
    std::vector<SolverTask> solver_tasks_;
    std::size_t gpu_dy_responding_island_count_=0u;
    // Frame-local PxsSolverEndTask completions are keyed by the actual
    // task descriptor; stamps avoid allocating/clearing a new registry.
    std::vector<std::uint32_t> solver_task_completion_stamps_;
    std::uint32_t solver_task_completion_generation_=0;
    struct IndexedManifold {
        std::size_t index=invalid_instance;
        std::uint64_t generation=0;
    };
    // The live Gu manager-to-island-edge index is rebuilt ONLY when
    // narrowphase publishes a new contact arena. An unchanged geometry
    // epoch reuses it across all PGS frames, including dormant scenes.
    // Staging has its own buffer so a rejected contact publication
    // restores both the Gu arena and this index with reversible swaps.
    std::vector<IndexedManifold> manifold_by_edge_;
    std::vector<IndexedManifold> next_manifold_by_edge_;
    std::uint64_t indexed_manifold_generation_=0;
    std::uint64_t manifold_lookup_generation_=0;
    std::vector<SolverConstraintDescriptor> ordered_constraints_;
    std::vector<std::size_t> partition_ends_;
    std::vector<std::size_t> partition_cursors_;
    // Correlation and friction constraint streams retain capacity across
    // frames, while patches carry actor-local anchors across contact frames.
    std::vector<FrictionPatch> friction_patches_;
    std::vector<FrictionPatch> next_friction_patches_;
    // The original PxcNp manager is the friction-history owner. Rotate
    // this bounded span index together with the source friction arena.
    struct FrictionManagerSpan {
        Pair pair{};
        std::size_t offset=0;
        std::uint8_t count=0;
        bool resident_history=false;
        std::uint64_t epoch=0;
    };
    std::vector<FrictionManagerSpan> friction_by_edge_;
    std::vector<FrictionManagerSpan> next_friction_by_edge_;
    std::uint64_t friction_cache_epoch_=0;
    std::vector<SolverContactFriction> solver_friction_rows_;
    // GPU Dy retains source tangent offsets without CPU numerical rows.
    std::size_t prepared_friction_rows_=0u;
    // DyDynamics::mWorldSolverBody / mWorldSolverBodyData: one zero-mass
    // solver body shared by all static collision participants.
    SolverBodyRow world_solver_row_{};
    // Prepared contact bodies for the current frame; avoids re-preparing
    // free-flight actors before the original island owner is integrated.
    std::vector<BodyId> solver_active_ids_;
    std::vector<BodyId> gpu_dy_solver_kinematic_ids_;
    // Reused transient upload/readback spans, converted directly from
    // the original source Dy task, constraint and body row storage.
    std::size_t gpu_dy_body_count_=0u;
    // Staging and dense solver ownership borrow the identity stream before publication.
    std::vector<GpuDySourceIdentity> gpu_dy_integration_sources_,gpu_dy_actor_staging_sources_;
    // Independent motion owns relative slots, not graph or result ordinals.
    static constexpr std::uint32_t gpu_dy_independent_bit=0x80000000u;
    std::vector<GpuDySourceIdentity> gpu_dy_independent_sources_;
    std::vector<std::uint64_t> gpu_dy_integration_ownership_;
    std::vector<BodyId> gpu_dy_free_ids_;
    bool gpu_dy_pose_ready_=false;
    bool gpu_dy_source_body_order_=false;
    std::vector<GpuDyJointSource> gpu_dy_joint_sources_;
    std::size_t gpu_dy_joint_admission_prepared_count_=0u;
    // Packing storage for authored edits or host-ordered numerical sources.
    std::vector<GpuDyJointInput> gpu_dy_joint_input_scratch_;
    std::vector<std::uint32_t> gpu_dy_joint_dirty_slots_;
    std::vector<BodyId> gpu_dy_immovable_pose_edits_;
    bool gpu_dy_joint_geometry_valid_=false,gpu_dy_joint_geometry_staged_=false;
    std::size_t gpu_dy_joint_prepared_count_=0u,gpu_dy_joint_geometry_visits_=0u;
    std::vector<GpuGuTouchRecord> gpu_dy_gu_touches_;
    std::vector<GpuDyDistanceTask> gpu_dy_tasks_;
    std::vector<GpuDyCandidateEdge> gpu_dy_island_joint_edges_;
    std::vector<GpuDyCandidateContact> gpu_dy_island_contact_edges_;
    std::vector<std::uint32_t> gpu_dy_island_dirty_contacts_;
    std::vector<GpuDyContactOrderEdit> gpu_dy_island_contact_order_edits_;
    std::size_t gpu_dy_candidate_edge_count() const noexcept {
        return gpu_dy_island_joint_edges_.size()+active_edge_handles_.size();
    }
    std::vector<GpuDyIslandEdge> gpu_dy_late_island_edges_;
    std::vector<std::uint32_t> gpu_dy_island_node_flags_;
    std::uint64_t gpu_dy_early_graph_revision_=0u;
    std::uint64_t gpu_dy_actor_order_epoch_=0u;
    std::uint64_t gpu_dy_early_wake_revision_=0u;
    std::uint32_t gpu_dy_early_graph_response_capacity_=0u;
    std::size_t gpu_dy_early_graph_non_singleton_count_=0u;
    std::size_t gpu_dy_early_graph_dynamic_link_count_=0u;
    // Occupied actor-ID blocks bound the dense graph roster without
    // reconstructing its extent on removal of an extremal actor.
    std::map<BodyId,std::uint64_t> gpu_dy_graph_actor_blocks_;
    std::size_t gpu_dy_graph_shape_sources_=0u;
    std::size_t gpu_dy_graph_nonpositive_mass_sources_=0u;
    std::size_t gpu_dy_graph_missing_inertia_sources_=0u;
    std::size_t gpu_dy_graph_metadata_visits_=0u;
    GpuDyScheduledIntegrationPrefix gpu_dy_graph_integration_prefix() const noexcept {
        GpuDyScheduledIntegrationPrefix prefix{};
        if(!gpu_dy_graph_actor_blocks_.empty()) {
            const auto& first=*gpu_dy_graph_actor_blocks_.begin();
            const auto& last=*gpu_dy_graph_actor_blocks_.rbegin();
            prefix.first_actor=std::size_t(first.first)*64u+std::countr_zero(first.second);
            prefix.actor_end=std::size_t(last.first)*64u+std::bit_width(last.second);
        }
        prefix.positive_mass=gpu_dy_graph_nonpositive_mass_sources_==0u;
        prefix.shape_targets=gpu_dy_graph_shape_sources_!=0u;
        return prefix;
    }
    bool gpu_dy_early_graph_valid_=false;
    bool gpu_dy_pcm_refresh_membership_valid_=false;
    std::vector<EdgeIndex> gpu_dy_pcm_refresh_edits_;
    std::vector<BodyId> gpu_dy_pcm_woken_nodes_;
    bool gpu_dy_pcm_schedule_reusable_=false;
    bool gpu_dy_pcm_refresh_has_misses_=false;
    std::size_t gpu_dy_pcm_route_visits_=0u;
    std::vector<BodyId> gpu_dy_early_actor_ids_;
    std::vector<std::uint32_t> gpu_dy_source_ordinals_;
    GpuDyActorMetadataView gpu_dy_actor_metadata_view_{};
    std::vector<std::uint32_t> gpu_dy_actor_selection_epochs_;
    std::vector<BodyId> gpu_dy_actor_edits_;
    bool gpu_dy_all_dynamic_selected_=false;
    bool gpu_dy_activity_retainable_=false;
    bool gpu_dy_activity_reused_=false;
    std::uint32_t gpu_dy_actor_selection_epoch_=0u;
    std::size_t gpu_dy_actor_stage_slot_end_=0u;
    std::size_t gpu_dy_selected_actor_count_=0u;
    std::size_t gpu_dy_actor_staging_bypasses_=0u;
    std::size_t gpu_dy_staged_node_count_=0u;
    GpuDyScheduledIntegrationPrefix gpu_dy_staged_integration_prefix_{};
    std::vector<std::uint32_t> gpu_dy_integration_dirty_ordinals_;
    bool gpu_dy_staged_free_sources_ready_=true;
    bool gpu_dy_cached_node_preparation_=false;
    // Joint source order follows descending constraint slots.
    std::size_t gpu_dy_early_joint_count_=0u;
    bool gpu_dy_early_islands_=false;
    bool gpu_dy_prewitness_solve_=false;
    std::size_t gpu_dy_prewitness_contact_rows_=0u;
    std::size_t gpu_dy_prewitness_friction_rows_=0u;
    std::size_t gpu_dy_contact_force_count_=0u;
    std::vector<GpuDyGuContactInput> gpu_dy_gu_inputs_;
    std::size_t gpu_dy_friction_impulse_count_=0u;
    std::vector<GpuDyFrictionAnchorInput> gpu_dy_friction_anchors_;
    std::size_t gpu_dy_pcm_anchor_prefix_=0u;
    std::size_t gpu_dy_anchor_count() const noexcept {
        return gpu_dy_pcm_anchor_prefix_+gpu_dy_friction_anchors_.size();
    }
    GpuDyContactFrame gpu_dy_contact_frame_{};
    std::vector<GpuDyPackedContactPrep> gpu_dy_pcm_preps_;
    bool gpu_dy_reserves_pcm(EdgeIndex edge) const noexcept {
        return edge<gpu_dy_pcm_preps_.size() && gpu_dy_pcm_preps_[edge].pcm_edge()==edge;
    }
    std::vector<GpuDyNumericalMaterial> gpu_dy_pcm_materials_;
    std::vector<std::size_t> gpu_dy_pcm_material_refs_;
    std::vector<std::uint32_t> gpu_dy_pcm_free_materials_,gpu_dy_pcm_retiring_materials_;
    std::unordered_map<GpuDyNumericalMaterial,std::uint32_t,GpuDyNumericalMaterialHash>
        gpu_dy_pcm_material_slots_;
    GpuDyPcmEndpointBounds gpu_dy_pcm_endpoint_bounds_{},gpu_dy_pcm_prefix_bounds_{};
    std::map<BodyId,std::size_t> gpu_dy_pcm_immovable_refs_;
    std::uint64_t gpu_dy_pcm_material_revision_=0u,gpu_dy_pcm_prep_revision_=0u;
    std::uint64_t gpu_dy_pcm_material_base_revision_=0u,gpu_dy_pcm_prep_base_revision_=0u;
    std::vector<std::uint32_t> gpu_dy_pcm_dirty_materials_,gpu_dy_pcm_dirty_preps_;
    bool gpu_dy_contact_stream_ready_=false;
    void release_gpu_dy_pcm_material(std::uint32_t slot);
    void resize_gpu_dy_pcm_preps(std::size_t count);
    void retire_gpu_dy_pcm_prep(EdgeIndex edge);
    void release_gpu_dy_pcm_endpoints(GpuDyPcmEndpointBounds& bounds,
                                       const GpuDyPackedContactPrep& record);
    void author_gpu_dy_pcm_prep(EdgeIndex edge,std::uint32_t source,
                               std::uint32_t cpu_gu_offset,
                               const GpuDyPairMaterial& material,bool count_endpoints);
    void finish_gpu_dy_pcm_materials();
    void finalize_gpu_dy_contact_stream();
    void advance_gpu_dy_pcm_material_revision();
    void advance_gpu_dy_pcm_prep_revision();
    GpuDyContactSources gpu_dy_contact_sources() const noexcept {
        const auto pcm_count=gpu_dy_pcm_reservation_count_;
        const bool retained=!gpu_dy_contact_preps_compacted_ &&
            pcm_count!=0u &&
            gpu_dy_reused_contact_preps_==pcm_count &&
            gpu_dy_contact_prep_pairs_.empty();
        return {gpu_dy_pcm_anchor_prefix_,gpu_dy_candidate_sources_,
                gpu_dy_contact_frame_,retained,
                retained && gpu_dy_pcm_sparse_reservation_ &&
                    (gpu_dy_pcm_layout_retained_ ||
                     (gpu_dy_reused_pcm_seed_pairs_==pcm_count &&
                      gpu_dy_pcm_patch_dirty_end_==0u)),
                gpu_dy_pcm_history_sources_,
                gpu_dy_contact_stream_ready_?GpuDyPcmContactStream{
                 gpu_dy_pcm_preps_,gpu_dy_pcm_materials_,
                 gpu_dy_pcm_endpoint_bounds_,gpu_dy_pcm_material_revision_,
                 gpu_dy_pcm_prep_revision_,gpu_dy_pcm_material_base_revision_,
                 gpu_dy_pcm_prep_base_revision_,gpu_dy_pcm_dirty_materials_,
                 gpu_dy_pcm_dirty_preps_}:GpuDyPcmContactStream{}};
    }
    std::vector<GpuDyContactPatch> gpu_dy_patches_;
    std::vector<GpuDyPcmPatchSeed> gpu_dy_pcm_patch_seeds_;
    std::size_t gpu_dy_pcm_reservation_count_=0u;
    std::uint64_t gpu_dy_pcm_patch_sequence_=0u;
    std::size_t gpu_dy_pcm_patch_dirty_end_=0u;
    std::vector<std::uint32_t> gpu_dy_pcm_patch_dirty_slots_;
    GpuDyPcmPatchSources gpu_dy_pcm_patch_sources() noexcept {
        if(gpu_dy_pcm_reservation_count_==0u)return {};
        return {gpu_dy_pcm_patch_seeds_,gpu_dy_candidate_sources_,
                gpu_dy_pcm_reservation_count_,
                gpu_dy_pcm_patch_sequence_,gpu_dy_pcm_patch_dirty_end_,
                gpu_dy_pcm_patch_dirty_slots_};
    }
    std::size_t gpu_dy_patch_count() const noexcept {
        return gpu_dy_pcm_reservation_count_+gpu_dy_patches_.size();
    }
    std::vector<GpuDyContactManifold> gpu_dy_manifolds_;
    std::vector<GpuDyContactManifold> gpu_dy_gu_managers_;
    GpuDyResidentManagerSources gpu_dy_resident_managers() const noexcept {
        if(gpu_dy_pcm_reservation_count_==0u)return {};
        return {{},active_edge_handles_,gpu_dy_pcm_patch_seeds_,
                gpu_dy_gu_managers_,{},gpu_dy_pcm_reservation_count_};
    }
    std::size_t gpu_dy_contact_manager_count() const noexcept {
        return gpu_dy_pcm_reservation_count_?active_edge_handles_.size():gpu_dy_manifolds_.size();
    }
    std::vector<std::uint32_t> gpu_dy_contact_order_;
    std::vector<std::size_t> gpu_dy_public_patch_permutation_;
    std::vector<GpuDyCompactContactPrep> gpu_dy_contact_prep_pairs_;
    std::vector<GpuDyRetainedFrictionCandidate> gpu_dy_history_candidates_;
    // Compact slots belong only to Gu and host-authored numerical tasks.
    static constexpr std::uint32_t unadmitted_dy_prep=0x80000000u;
    std::vector<std::uint32_t> gpu_dy_contact_prep_indices_;
    std::uint32_t gpu_dy_contact_prep_edge_slot(EdgeIndex edge) const noexcept {
        const auto slot=edge<gpu_dy_contact_prep_indices_.size()
            ?gpu_dy_contact_prep_indices_[edge]:0xffffffffu;
        return slot==0xffffffffu?slot:slot&~unadmitted_dy_prep;
    }
    std::uint32_t gpu_dy_contact_prep_slot(std::size_t source) const noexcept {
        return gpu_dy_contact_prep_edge_slot(active_edge_handles_[source]);
    }
    // retired slots never participate in the SAP workload again. Keep
    // registration in insertion order; retirement erases only its live
    // proxy. This is derived from the authoritative Actor::alive state.
    std::vector<BodyId> live_shape_ids_;
    // BpBroadPhaseSap's 3 axes of sorted min/max endpoint keys.
    // No second broadphase owner: volumes_ holds prior AABB witnesses,
    // and live_shape_ids_ remains the authoritative volume membership.
    std::array<std::vector<Endpoint>,3> sap_axis_endpoints_;
    std::vector<SapVolume> sap_volumes_;
    bool broadphase_endpoint_membership_dirty_=true;
    std::size_t broadphase_endpoint_full_sort_count_=0;
    std::size_t broadphase_endpoint_local_shift_count_=0;
    // BpBroadPhaseSap's mUpdated handles and candidate pair scratch.
    // Bounded native CPU pair updates retain the source pair registry
    // and its Found/Lost edge publication, not a second pair owner.
    bool broadphase_full_pair_update_=true;
    // Multi-update SAP can retain every BP pair when all six changed
    // endpoint keys remain in their prior per-axis ordering.
    bool broadphase_batch_pair_set_unchanged_=false;
    bool broadphase_batch_crossings_complete_=false;
    std::size_t broadphase_batch_stable_order_count_=0;
    std::size_t broadphase_batch_direct_update_count_=0;
    std::size_t broadphase_batch_merge_count_=0;
    // Compact temporary arrays for batch merging changed endpoints with
    // unchanged endpoint order. The SAP endpoints and pair registry remain
    // the sole authoritative broadphase representation.
    std::vector<Endpoint> sap_merge_changed_, sap_merge_output_;
    std::vector<BodyId> sap_merge_updated_ids_;
    std::vector<std::uint8_t> sap_merge_updated_flags_;
    std::vector<std::uint32_t> sap_merge_active_updated_;
    std::vector<std::uint32_t> sap_merge_active_unchanged_;
    std::vector<std::uint32_t> sap_merge_active_positions_;
    // Bp SAP activity pockets bound multi-update endpoint reorder work.
    struct ActivityPocket {
        std::size_t start=0,end=0;
    };
    std::vector<ActivityPocket> sap_activity_pockets_;
    std::vector<std::size_t> sap_list_next_, sap_list_prev_;
    std::vector<std::uint8_t> sap_endpoint_updated_;
    std::vector<Endpoint> sap_pocket_workspace_;
    std::size_t broadphase_activity_pocket_comparisons_=0;
    std::size_t broadphase_activity_pocket_relocations_=0;
    std::size_t broadphase_activity_pocket_count_=0;
    std::size_t broadphase_activity_pocket_endpoint_count_=0;
    std::size_t broadphase_incremental_pair_update_count_=0;
    std::size_t broadphase_endpoint_crossing_count_=0;
    // BpBroadPhaseSap::batchUpdateFewUpdates emits candidate changes
    // when min/max endpoints of different volumes cross on any axis.
    // Sorted/deduplicated for publication; never a second pair owner.
    std::vector<Pair> broadphase_crossed_pairs_;
    std::vector<BodyId> broadphase_updated_ids_;
    // mUpdated's compact indices into the scene-owned SapBox1D
    // registry. Prevent six complete endpoint scans for one mover.
    std::vector<std::uint32_t> broadphase_updated_volume_slots_;
    // Derived mUpdated axis mask: skip unchanged components without
    // rebuilding their sorted endpoint order or activity links.
    std::vector<std::uint8_t> broadphase_updated_axis_masks_;
    std::uint8_t broadphase_changed_axes_=0;
    std::vector<Pair> broadphase_candidate_deltas_;
    // Full SAP sweep's transient active intervals, divided by source
    // filtering class. Compact SapVolume slots support O(1) swap-last
    // endpoint retirement without indexing retired actor history.
    std::vector<std::uint32_t> sap_active_dynamic_slots_;
    std::vector<std::uint32_t> sap_active_static_slots_;
    std::vector<std::uint32_t> sap_active_positions_;

    // Bp SAP pair ownership is distinct from the Sc contact-manager edge
    // stream. Dense packed pairs, chained hash buckets and source pair-state
    // bits retain overlap identity across sparse endpoint updates.
    struct SapPairManager {
        static constexpr std::uint32_t invalid=
            std::numeric_limits<std::uint32_t>::max();
        enum : std::uint8_t {
            in_array=1, removed=2, newly_created=4, unknown=8
        };
        std::vector<Pair> active_pairs;
        std::vector<std::uint8_t> states;
        std::vector<std::uint32_t> next;
        std::vector<std::uint32_t> hash_table;
        std::vector<std::uint32_t> touched;
        std::vector<Pair> actual_deleted;
        static std::uint32_t hash(Pair pair) noexcept;
        std::uint32_t find(Pair pair) const noexcept;
        void rehash(std::size_t buckets);
        void add(Pair pair);
        void remove(Pair pair);
        void begin_full();
        void finish(std::vector<Pair>* created=nullptr,
                    std::vector<Pair>* deleted=nullptr);
        void remove_index(std::uint32_t index) noexcept;
        void reset() noexcept;
        void seed(std::span<const Pair> pairs);
    };
    SapPairManager sap_pairs_;
    // The GPU owner is the only broadphase producer in GPU mode; these
    // cached shape views are reused, never a duplicate SAP/pair registry.
    std::unique_ptr<GpuBroadphaseProducer> gpu_broadphase_;
    bool gpu_dy_enabled_=true;
    bool gpu_dy_device_admission_enabled_=false;
    bool gpu_dy_active() const noexcept {
        return gpu_dy_enabled_ && gpu_broadphase_ &&
            gpu_broadphase_->has_gpu_dy_distance();
    }
    std::vector<GpuBroadphaseBox> gpu_broadphase_boxes_;
    // This is a reusable Sc-to-BP input view, not an actor-state owner.
    // A rejected transaction revokes its validity before the next fetch.
    bool gpu_broadphase_snapshot_current_=false;
    std::uint64_t gpu_broadphase_snapshot_rebuilds_=0;
    bool sap_pair_registry_dirty_=true;
    // Sc's existing BP pair membership retains GPU-reported overlaps
    // that have no current contact manager. Explicit Sc refiltering
    // consumes it only on authored actor/shape or motion-class edits.
    bool gpu_pair_refilter_dirty_=false;
    std::size_t active_plane_count_=0;
    bool plane_pair_membership_dirty_=false;
    bool broadphase_pair_membership_changed_=true;
    std::vector<Pair> sap_created_pairs_,sap_deleted_pairs_;
    std::vector<GpuPairEdit> gpu_pair_edits_;
    std::vector<Pair> previous_pairs_;
    // Authored coefficients follow the contact manager's EdgeIndex lifetime.
    std::vector<GpuDyCandidateSource> gpu_dy_candidate_sources_;
    bool gpu_dy_materials_valid_=true;
    bool gpu_dy_contact_preps_compacted_=false;
    std::size_t gpu_dy_reused_contact_preps_=0u;
    std::size_t gpu_dy_reused_pcm_seed_pairs_=0u;
    std::size_t gpu_dy_skipped_pcm_preps_=0u;
    // Imported history offsets are frame-local; nominate their edge owners.
    std::vector<EdgeIndex> gpu_dy_pcm_imported_history_edges_;
    // Stable managers requiring numerical preparation, in pair order.
    std::vector<EdgeIndex> gpu_dy_pcm_recheck_;
    std::vector<EdgeIndex> gpu_dy_pcm_material_edits_;
    std::vector<std::uint32_t> gpu_dy_gu_candidate_ordinals_;
    std::vector<ContactManifold> gpu_dy_gu_publication_;
    bool gpu_dy_pcm_sparse_reservation_=false;
    GpuDyPcmNumericalCapacity gpu_dy_pcm_capacity_{};
    std::size_t gpu_dy_pcm_capacity_visits_=0u;
    std::size_t gpu_dy_pcm_history_sources_=0u;
    bool gpu_dy_pcm_layout_retained_=false;
    std::vector<Pair> pending_pairs_;
    std::vector<Pair> gpu_plane_pair_candidates_;
    // Sc's ordered contact-manager stream borrows these GPU per-frame
    // records; edge identity and rollback ownership remain with Sc.
    std::vector<GpuPcmBoxPair> gpu_pcm_pairs_;
    std::vector<GpuPcmBoxResult> gpu_pcm_results_;
    bool gpu_pcm_points_deferred_=false;
    // Publish swaps are reversible without copying the source-owned
    // contact/pair arenas. Rollback keeps externally held Gu spans valid.
    std::uint64_t pair_epoch_=0;
    std::uint64_t contact_epoch_=0;
    // Quiet publications rotate only Found/Lost event buffers, not the
    // authoritative pair/Gu arenas. Keep an independent rollback marker.
    std::uint64_t quiet_event_epoch_=0;
    std::vector<Pair> found_;
    std::vector<Pair> lost_;
    std::vector<Pair> next_found_, next_lost_;

    // Source ScNPhaseCore notification events and their current Gu contact
    // point windows are doubly buffered: a rejected Scene::step never
    // overwrites the previous externally observed event storage.
    // Event descriptors carry point offsets, not pointers to scratch.
    // Source contact streams (GuContactPlaneBox/GuContactBoxBox) are owned
    // here, not by a second narrowphase scene or external reference PxScene.
    // Reuse both vectors' allocations across frames, swap only at publish.
    std::vector<ContactManifold> manifolds_;
    std::vector<ContactManifold> next_manifolds_;
    // Double-buffer the source contact-point stream with manifold ownership.
    // Spans are assigned after fill, when growth can no longer invalidate them.
    std::vector<ContactPoint> contact_points_;
    std::vector<ContactPoint> next_contact_points_;
    // PxcCacheLocalContacts: an old contact buffer is retained in its
    // ORIGINAL generating frame until relative body motion exceeds
    // the source 1%-of-length / 1%-of-quaternion thresholds. Its points
    // must not be replaced by the midpoint contacts emitted on a hit.
    // The source PxcNpCacheStreamPair double buffers these compact
    // records and their flat byte arena for every active BP pair,
    // including records with zero contacts.
    struct CachedPose { Vec3 position{}; Quat orientation{}; };
    struct GuCacheRecord {
        Pair pair{};
        CachedPose pose0{}, pose1{};
        std::size_t offset=0;
        std::uint8_t count=0;
        std::uint8_t collision_axis=0;
        float contact_distance=0.0f;
    };
    std::vector<GuCacheRecord> gu_cache_records_, next_gu_cache_records_;
    std::vector<ContactPoint> gu_cached_points_, next_gu_cached_points_;
    // PxContactBuffer::MAX_CONTACTS, reused for all box-box candidates.
    std::array<ContactPoint, 255> box_contact_scratch_{};
    // Lazy scene-owned PCM working set, allocated once and reused
    // across managers. The arena is not authoritative rollback state.
    std::vector<PcmContactCandidate> pcm_candidate_scratch_;
    std::vector<Pair> found_contacts_;
    std::vector<Pair> lost_contacts_;
    std::vector<Pair> next_found_contacts_, next_lost_contacts_;
    // Source ScNPhaseCore touch events are emitted only if contact
    // notifications were requested when the World was constructed.
    bool contact_notifications_=false;
    bool enhanced_determinism_=false;
    // Match the production World default: supported primitive pairs use
    // persistent PCM contact managers. Legacy Gu requires explicit
    // diagnostic selection before admitting actors.
    bool pcm_plane_box_enabled_=true;
    bool pcm_box_box_enabled_=true;
    std::vector<ContactEvent> contact_events_;
    std::vector<ContactEvent> next_contact_events_;
    // Non-owning Gu-manifold indices for this frame's actual report
    // producers (active Dy managers and newly found physical touches).
    // Sorted by original Gu index before Sc report publication.
    std::vector<std::size_t> contact_report_managers_;
    std::vector<ContactEventPoint> contact_event_points_;
    std::vector<ContactEventPoint> next_contact_event_points_;
    std::uint64_t frame_index_ = 0;
    // Scene-owned result visibility marker, separate from Gu collision
    // progression and written only at the successful solver/fetch join.
    std::uint64_t solved_result_frame_=0;
    // One source wake-work indicator for authored transitions. A quiet
    // geometry query with no found edges avoids scanning all island
    // slots; active node flags remain on the authoritative actors.
    bool authored_activation_pending_=false;
    bool dirty_ = true;

    // Declared last: its stop-aware wait ends before any Scene graph,
    // mutex or condition variable storage is destroyed.
    struct ThirdPassWorkerState {
        std::mutex mutex;
        std::condition_variable cv;
        bool stopping=false, pending=false, done=false;
        bool outstanding=false, repair_only=false, split=false;
        bool integrate_solver=false;
        float seconds=0.0f;
        RigidStepJoin* solver_join=nullptr;
        std::size_t solver_first=invalid_instance, solver_end=0;
        std::size_t contact_first=invalid_instance,contact_end=0u;
        ContactPublication contact_publication{};
#if defined(FYZZXYZZY_PROFILE_GPU)
        std::uint64_t trace_id=0u,trace_origin=0u,trace_frame=0u;
#endif
        std::exception_ptr error;
        std::jthread worker;
        ~ThirdPassWorkerState() noexcept;
    };
    // Deferred allocation for scenes needing genuinely concurrent work.
    // Destroyed first, before the graph/checkpoint state it accesses.
    std::unique_ptr<ThirdPassWorkerState> third_pass_worker_state_;
};

} // namespace fyzz::native

namespace fyzz {
// Explicit source GPU broadphase injection. The producer must already
// own the original PxgAABBManager/PxgCudaBroadPhaseSap lifecycle; the
// native Sc/Dy scene takes ownership before any actor is admitted.
// NativePortableGpu stays unavailable until that original owner has
// a complete device/allocator construction path.
std::unique_ptr<WorldBackend> create_native_gpu_broadphase_backend(
    std::unique_ptr<native::GpuBroadphaseProducer> source_producer,
    bool contact_notifications, bool enhanced_determinism,
    bool pcm_plane_box, bool pcm_box_box,
    bool device_island_admission=false);
} // namespace fyzz
