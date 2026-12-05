// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace fyzz {

class ConvexMesh;

struct Vec3 {
    float x;
    float y;
    float z;
};

// PhysX PxQuat order (x, y, z, w). Source-owned body state uses an
// identity rotation by default; no external PhysX type leaks into SDK API.
struct Quat {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 1.0f;
};

struct Transform {
    Vec3 position{};
    Quat orientation{};
};

struct BodyMassProperties {
    float inverse_mass=0.0f;
    Vec3 inverse_inertia{};
    Transform mass_local_pose{};
};

// Reference PhysX CPU execution is transitional and isolated from the native
// FyzzXYZZY engine. Native execution must never silently select the reference.
enum class ExecutionMode : std::uint8_t {
    ReferencePhysXCpu,
    NativeCpu,
    NativePortableGpu,
    // Independent PhysX PGS reference with the source legacy Gu contact
    // generator selected explicitly, rather than default PCM.
    ReferencePhysXCpuLegacyGu,
};

struct WorldOptions {
    // The default reference selector is transitional through N4;
    // N1 native execution remains explicit through NativeCpu.
    ExecutionMode execution = ExecutionMode::ReferencePhysXCpu;
    // PxPairFlag eNOTIFY_TOUCH_{FOUND,PERSISTS,LOST} plus
    // eNOTIFY_CONTACT_POINTS. Disabled for original default filter policy.
    bool contact_notifications = false;
    // PxSceneFlag::eENABLE_ENHANCED_DETERMINISM. Preserves separate
    // accurate-island Dy solver task groups rather than batching them.
    bool enhanced_determinism = false;
    // NativeCPU uses scene-owned PCM manifolds for the admitted plane/box
    // and box/box pairs. Explicit false is reserved for independent
    // diagnostic legacy-Gu comparisons; reference modes ignore these.
    bool pcm_plane_box = true;
    bool pcm_box_box = true;
    // NativePortableGpu admits responding Sc islands on the device.
    // Sc retains contact publication and rollback ownership.
    bool gpu_device_island_admission = true;
    // Maximum found or lost broadphase pairs per GPU update, including
    // noncontacting AABB overlaps. Each stream has its own capacity.
    std::uint32_t gpu_sap_report_capacity = 32768u;
};

// Provider-neutral noncompliant contact material, matching PhysX
// PxsMaterialCombiner's rigid-material combine modes and friction flags.
// PhysX source PxsMaterialData: regular and compliant PGS materials.
enum class MaterialCombineMode : std::uint8_t {
    Average=0, Minimum=1, Multiply=2, Maximum=3
};
struct Material {
    float static_friction=0.5f;
    float dynamic_friction=0.5f;
    // Negative restitution is compliant stiffness in PhysX (e.g. -100).
    float restitution=0.2f;
    float damping=0.0f;
    MaterialCombineMode friction_combine=MaterialCombineMode::Average;
    MaterialCombineMode restitution_combine=MaterialCombineMode::Average;
    MaterialCombineMode damping_combine=MaterialCombineMode::Average;
    bool compliant_acceleration_spring=false;
    bool disable_friction=false;
    bool disable_strong_friction=false;
};

// PhysX PxRigidDynamicLockFlag bit positions. World-axis locks apply
// during the source solver-body integration/writeback, not to inertia.
enum RigidBodyLockFlag : std::uint32_t {
    LockLinearX  = 1u << 0,
    LockLinearY  = 1u << 1,
    LockLinearZ  = 1u << 2,
    LockAngularX = 1u << 3,
    LockAngularY = 1u << 4,
    LockAngularZ = 1u << 5,
};
constexpr std::uint32_t rigid_body_lock_mask =
    LockLinearX | LockLinearY | LockLinearZ |
    LockAngularX | LockAngularY | LockAngularZ;

// PhysX PxForceMode: per-second acceleration and per-step velocity
// changes are separately accumulated by ScBodySim::VelocityMod.
enum class ForceMode : std::uint8_t {
    Force, Impulse, Acceleration, VelocityChange
};

// ScBodyCore/PxsBodyCore::solverIterationCounts and
// DyDynamics::preIntegrationParallel rigid-body inputs. These values
// belong to each dynamic body, not to a second scene/global solver.
struct RigidBodyDynamics {
    float linear_damping=0.0f;
    float angular_damping=0.05f;
    float max_linear_velocity=1.0e16f;
    float max_angular_velocity=100.0f;
    // PxRigidBody::setMaxDepenetrationVelocity -> -penBiasClamp; the
    // default 1e32 reproduces the existing PxsBodyCore unrestricted bias.
    float max_depenetration_velocity=1.0e32f;
    // PxRigidBody::setMaxContactImpulse -> the minimum body cap is
    // assigned to each Gu contact before Dy preparation.
    float max_contact_impulse=std::numeric_limits<float>::max();
    // PxRigidBody::setContactSlopCoefficient. ScShapeInteraction uses the
    // maximum of the two body coefficients when preparing Dy constraints.
    float contact_slop_coefficient=0.0f;
    bool gravity_enabled=true;
    // PxRigidDynamicLockFlags; zero permits unrestricted rigid motion.
    std::uint32_t lock_flags=0;
    // PxRigidBodyFlag::eENABLE_GYROSCOPIC_FORCES. Disabled by default.
    bool gyroscopic_forces_enabled=false;
    // PxRigidBodyFlag::eRETAIN_ACCELERATIONS: preserve the per-second
    // force/torque acceleration across active solver frames. Per-step
    // velocity changes still apply once; sleep discards both streams.
    bool retain_accelerations=false;
    std::uint8_t position_iterations=4;
    std::uint8_t velocity_iterations=1;
};

using BodyId = std::uint32_t;
using ShapeId = std::uint32_t;
using AggregateId = std::uint32_t;
// World-visible identity includes a generation. Native IslandSim
// EdgeIndex and ScConstraintSim's recycled IDTracker slot are private.
using ConstraintId = std::uint64_t;

// DyThresholdTable / PxsForceThresholdTask reports changes in the
// exceeded normal-force stream after source solver writeback. Rigid
// dynamic/kinematic pairs retain both canonical actor IDs. Only actual
// static-world contacts share the one source world-node key.
enum class ForceThresholdChange : std::uint8_t { Found, Persists, Lost };
struct ForceThresholdKey {
    BodyId actor0=0;
    BodyId actor1=0;
    bool static_world=false;
    friend bool operator==(const ForceThresholdKey&,
                           const ForceThresholdKey&) = default;
    friend bool operator<(const ForceThresholdKey& a,
                          const ForceThresholdKey& b) {
        if (a.actor0!=b.actor0) return a.actor0<b.actor0;
        if (a.static_world!=b.static_world)
            return a.static_world<b.static_world;
        return a.actor1<b.actor1;
    }
};
struct ForceThresholdReport {
    ForceThresholdKey key{};
    double normal_impulse=0.0;
    float threshold=0.0f;
    ForceThresholdChange change=ForceThresholdChange::Found;
};

// ShapeInteraction / NPhaseCore user notification from a completed
// simulation fetch, not Gu broadphase found/lost overlap candidates.
enum class ContactEventKind : std::uint8_t { Found, Persists, Lost };
struct ContactEvent {
    BodyId body0=0, body1=0;
    ContactEventKind kind=ContactEventKind::Found;
    std::uint8_t contact_count=0;
    // Offset into World::contact_event_points(); each event owns a
    // contiguous current-frame Gu contact window, with no copying
    // inside each event and no pointer valid across scene publications.
    std::size_t point_offset=0;
    // Sum of the source per-contact normal impulse force buffer.
    // Compliant spring impulses can be signed; lost contacts report zero.
    double normal_impulse=0.0;
    ShapeId shape0=0, shape1=0;
};
// Original PxContactPairPoint normal geometry + per-Gu-contact signed
// normal force buffer. Tangential friction is reported separately at
// correlated anchors, not fabricated as per-point friction impulses.
struct ContactEventPoint {
    Vec3 position{};
    Vec3 normal{};
    float separation=0.0f;
    double normal_impulse=0.0;
};

struct BodyState {
    Vec3 position;
    Vec3 velocity;
    // Logical actor orientation, independent of provider-specific shape
    // alignment. For add_static_floor the +Y-normal floor starts at
    // identity even though reference PhysX rotates its internal +X plane.
    Quat orientation{};
    Vec3 angular_velocity{};
    // ScBodyCore::isSleeping: full-island deactivation, not merely
    // an exhausted wake counter on an otherwise active body.
    bool sleeping=false;
};

// A scene query reports the actual attachment, not only the owning actor.
// Hits inside a solid start at distance zero with normal opposite the ray.
struct RaycastHit {
    BodyId body=0;
    ShapeId shape=0;
    Vec3 position{};
    Vec3 normal{};
    float distance=0.0f;
};

struct SweepHit {
    BodyId body=0;
    ShapeId shape=0;
    Vec3 position{};
    Vec3 normal{};
    float distance=0.f;
    bool initial_overlap=false;
};

struct OverlapHit {
    BodyId body=0;
    ShapeId shape=0;
};

// SDK simulation backend. Each World owns exactly one implementation.
// Additional backends must reject unsupported scene operations explicitly.
class WorldBackend {
public:
    virtual ~WorldBackend() = default;
    virtual BodyId create_static_body(Transform) {
        throw std::logic_error("This backend cannot create a shapeless static actor");
    }
    virtual BodyId create_dynamic_body(Transform) {
        throw std::logic_error("This backend cannot create a shapeless dynamic actor");
    }
    virtual ShapeId attach_box_shape(BodyId,Vec3,Transform) {
        throw std::logic_error("This backend cannot attach box shapes");
    }
    virtual ShapeId attach_sphere_shape(BodyId,float,Transform) {
        throw std::logic_error("This backend cannot attach sphere shapes");
    }
    virtual ShapeId attach_capsule_shape(BodyId,float,float,Transform) {
        throw std::logic_error("This backend cannot attach capsule shapes");
    }
    virtual ShapeId attach_convex_shape(
        BodyId,std::shared_ptr<const ConvexMesh>,Transform) {
        throw std::logic_error("This backend cannot attach cooked convex shapes");
    }
    virtual void detach_shape(ShapeId) {
        throw std::logic_error("This backend cannot detach shapes");
    }
    virtual void set_shape_local_pose(ShapeId,Transform) {
        throw std::logic_error("This backend cannot author a shape local pose");
    }
    virtual void set_shape_material(ShapeId,Material) {
        throw std::logic_error("This backend cannot author shape material");
    }
    virtual void set_shape_simulation_enabled(ShapeId,bool) {
        throw std::logic_error("This backend cannot author shape flags");
    }
    virtual void set_shape_query_enabled(ShapeId,bool) {
        throw std::logic_error("This backend cannot author query flags");
    }
    virtual void set_shape_offsets(ShapeId,float,float) {
        throw std::logic_error("This backend cannot author shape offsets");
    }
    virtual void update_mass_properties(BodyId,float) {
        throw std::logic_error("This backend cannot calculate compound mass properties");
    }
    virtual BodyMassProperties body_mass_properties(BodyId) const {
        throw std::logic_error("This backend cannot expose rigid mass properties");
    }
    virtual BodyId add_static_box(Vec3 half_extents, Vec3 position) = 0;
    virtual BodyId add_static_floor(float height) = 0;
    virtual BodyId add_dynamic_box(Vec3 half_extents, Vec3 position, float density) = 0;
    virtual BodyId add_static_sphere(float,Vec3) {
        throw std::logic_error("This backend has no sphere geometry");
    }
    virtual BodyId add_dynamic_sphere(float,Vec3,float) {
        throw std::logic_error("This backend has no sphere geometry");
    }
    // A PxAggregate root has an original Sc ElementSim but is not a
    // standalone actor. Unsupported backends reject this contract.
    virtual AggregateId create_aggregate(std::uint32_t,bool) {
        throw std::logic_error("This backend has no PhysX aggregate owner");
    }
    virtual void destroy_aggregate(AggregateId) {
        throw std::logic_error("This backend has no PhysX aggregate owner");
    }
    virtual void remove_actor_from_aggregate(AggregateId,BodyId) {
        throw std::logic_error("This backend has no PhysX aggregate owner");
    }
    virtual BodyId add_static_box_to_aggregate(
        AggregateId,Vec3,Vec3) {
        throw std::logic_error("This backend cannot admit aggregate shapes");
    }
    virtual BodyId add_dynamic_box_to_aggregate(
        AggregateId,Vec3,Vec3,float) {
        throw std::logic_error("This backend cannot admit aggregate shapes");
    }
    // ScConstraintSim / Dy 1D center-anchor equal-limit distance row.
    virtual ConstraintId add_center_distance_constraint(
        BodyId, BodyId, float) {
        throw std::logic_error("This backend has no rigid distance constraints");
    }
    virtual ConstraintId add_anchored_distance_constraint(
        BodyId,BodyId,Vec3,Vec3,float) {
        throw std::logic_error("This backend has no anchored distance constraints");
    }
    virtual ConstraintId add_fixed_constraint(
        BodyId,BodyId,Transform,Transform) {
        throw std::logic_error("This backend has no fixed rigid constraints");
    }
    virtual ConstraintId add_spherical_constraint(
        BodyId,BodyId,Transform,Transform) {
        throw std::logic_error("This backend has no spherical rigid constraints");
    }
    virtual ConstraintId add_revolute_constraint(
        BodyId,BodyId,Transform,Transform) {
        throw std::logic_error("This backend has no revolute rigid constraints");
    }
    virtual ConstraintId add_prismatic_constraint(
        BodyId,BodyId,Transform,Transform) {
        throw std::logic_error("This backend has no prismatic rigid constraints");
    }
    virtual void remove_constraint(ConstraintId) {
        throw std::logic_error("This backend cannot retire a constraint");
    }
    // Explicit solver placement for GPU-backed native scenes.
    virtual void set_gpu_dy_enabled(bool) {
        throw std::logic_error("This backend has no selectable GPU Dy solver");
    }
    virtual void step(float seconds) = 0;
    virtual BodyState body_state(BodyId id) const = 0;
    virtual std::optional<RaycastHit> raycast(
        Vec3,Vec3,float) const {
        throw std::logic_error("This backend has no scene queries");
    }
    virtual std::vector<OverlapHit> overlap_sphere(Vec3,float) const {
        throw std::logic_error("This backend has no sphere overlap queries");
    }
    virtual std::vector<OverlapHit> overlap_capsule(Vec3,Vec3,float) const {
        throw std::logic_error("This backend has no capsule overlap queries");
    }
    virtual std::optional<SweepHit> sweep_sphere(Vec3,float,Vec3,float) const {
        throw std::logic_error("This backend has no sphere sweep queries");
    }
    virtual std::span<const ContactEvent> contact_events() const {
        return {};
    }
    virtual std::span<const ContactEventPoint> contact_event_points() const {
        return {};
    }
    virtual std::span<const ForceThresholdReport> force_threshold_changes() const {
        throw std::logic_error("This backend has no Dy force-threshold stream");
    }
    // All built-in CPU backends implement scene actor lifecycle. Additional
    // backends must reject unsupported operations explicitly.
    virtual void set_body_position(BodyId, Vec3) {
        throw std::logic_error("This backend cannot relocate an actor");
    }
    virtual void set_body_pose(BodyId, Vec3, Quat) {
        throw std::logic_error("This backend cannot author rigid pose");
    }
    virtual void remove_body(BodyId) {
        throw std::logic_error("This backend cannot remove an actor");
    }
    virtual void set_body_velocity(BodyId, Vec3) {
        throw std::logic_error("This backend cannot set linear velocity");
    }
    virtual void set_body_angular_velocity(BodyId, Vec3) {
        throw std::logic_error("This backend cannot set angular velocity");
    }
    virtual void apply_body_torque_impulse(BodyId, Vec3) {
        throw std::logic_error("This backend cannot apply a torque impulse");
    }
    virtual void add_body_force(BodyId, Vec3, ForceMode) {
        throw std::logic_error("This backend cannot apply a rigid force");
    }
    virtual void add_body_torque(BodyId, Vec3, ForceMode) {
        throw std::logic_error("This backend cannot apply a rigid torque");
    }
    virtual void clear_body_force(BodyId, ForceMode) {
        throw std::logic_error("This backend cannot clear a rigid force");
    }
    virtual void clear_body_torque(BodyId, ForceMode) {
        throw std::logic_error("This backend cannot clear a rigid torque");
    }
    virtual void set_body_material(BodyId, Material) {
        throw std::logic_error("This backend cannot author rigid material");
    }
    virtual void set_body_contact_report_threshold(BodyId, float) {
        throw std::logic_error("This backend cannot author rigid contact threshold");
    }
    // PxShape's contact and rest distances belong to the existing actor shape.
    virtual void set_body_kinematic_target(BodyId, Vec3, Quat) {
        throw std::logic_error("This backend cannot author kinematic targets");
    }
    virtual void set_body_kinematic(BodyId, bool) {
        throw std::logic_error("This backend has no kinematic rigid nodes");
    }
    virtual void set_body_simulation_shape_enabled(BodyId, bool) {
        throw std::logic_error("This backend cannot author shape simulation flags");
    }
    virtual void set_body_shape_offsets(BodyId, float, float) {
        throw std::logic_error("This backend cannot author shape offsets");
    }
    virtual void set_body_dynamics(BodyId, RigidBodyDynamics) {
        throw std::logic_error("This backend cannot author rigid dynamics");
    }
};

class World final {
public:
    World();
    explicit World(WorldOptions options);
    explicit World(std::unique_ptr<WorldBackend> backend);
    ~World();

    World(const World&) = delete;
    World& operator=(const World&) = delete;
    World(World&&) noexcept;
    World& operator=(World&&) noexcept;

    BodyId create_static_body(Transform pose={});
    BodyId create_dynamic_body(Transform pose={});
    ShapeId attach_box_shape(BodyId body,Vec3 half_extents,Transform local_pose={});
    ShapeId attach_sphere_shape(BodyId body,float radius,Transform local_pose={});
    // Capsule axis is local X; half_height excludes the hemispheres.
    ShapeId attach_capsule_shape(BodyId body,float radius,float half_height,
                                 Transform local_pose={});
    ShapeId attach_convex_shape(BodyId body,
        std::shared_ptr<const ConvexMesh> mesh,Transform local_pose={});
    void detach_shape(ShapeId shape);
    void set_shape_local_pose(ShapeId shape,Transform local_pose);
    void set_shape_material(ShapeId shape,Material material);
    void set_shape_simulation_enabled(ShapeId shape,bool enabled);
    void set_shape_query_enabled(ShapeId shape,bool enabled);
    void set_shape_offsets(ShapeId shape,float contact,float rest);
    void update_mass_properties(BodyId body,float density);
    BodyMassProperties body_mass_properties(BodyId body) const;

    BodyId add_static_box(Vec3 half_extents, Vec3 position);
    BodyId add_static_floor(float height);
    BodyId add_dynamic_box(Vec3 half_extents, Vec3 position, float density);
    BodyId add_static_sphere(float radius,Vec3 position);
    BodyId add_dynamic_sphere(float radius,Vec3 position,float density);
    AggregateId create_aggregate(std::uint32_t max_shapes,bool self_collision);
    void destroy_aggregate(AggregateId id);
    void remove_actor_from_aggregate(AggregateId id,BodyId actor);
    BodyId add_static_box_to_aggregate(
        AggregateId aggregate,Vec3 half_extents,Vec3 position);
    BodyId add_dynamic_box_to_aggregate(
        AggregateId aggregate,Vec3 half_extents,Vec3 position,float density);
    // Equal-limit, center-anchored, hard distance constraint. Joint
    // orientation/anchors, spring flags and breaking are not admitted.
    // ConstraintId is scoped to this World and invalid after removal.
    ConstraintId add_center_distance_constraint(
        BodyId a, BodyId b, float distance);
    // Equal-limit 1D joint with local anchors and source angular Jacobians.
    ConstraintId add_anchored_distance_constraint(
        BodyId a,BodyId b,Vec3 local_a,Vec3 local_b,float distance);
    // Lock the relative translation and rotation of two actor-local frames.
    // The joint does not change the actors' collision filtering.
    ConstraintId add_fixed_constraint(
        BodyId a,BodyId b,Transform local_a,Transform local_b);
    // Coincident local-frame origins; relative rotation remains unconstrained.
    ConstraintId add_spherical_constraint(
        BodyId a,BodyId b,Transform local_a,Transform local_b);
    // Coincident local-frame origins and aligned local X hinge axes.
    // Rotation about the shared axis is unconstrained.
    ConstraintId add_revolute_constraint(
        BodyId a,BodyId b,Transform local_a,Transform local_b);
    // Preserve relative orientation and transverse position while
    // permitting translation along the authored local X axis.
    ConstraintId add_prismatic_constraint(
        BodyId a,BodyId b,Transform local_a,Transform local_b);
    void remove_constraint(ConstraintId id);
    void set_gpu_dy_enabled(bool enabled);
    void step(float seconds);
    BodyState body_state(BodyId id) const;
    // Closest actual-geometry hit in world units, through attached query
    // shapes including simulation-disabled ones. Direction is normalized
    // internally. Queries use the last published scene pose.
    std::optional<RaycastHit> raycast(
        Vec3 origin,Vec3 direction,float max_distance) const;
    // All intersecting query-enabled attachments, including tangencies.
    // Floors occupy their lower half-space. Result order is unspecified.
    std::vector<OverlapHit> overlap_sphere(Vec3 center,float radius) const;
    // Segment endpoints are the capsule's hemisphere centers.
    std::vector<OverlapHit> overlap_capsule(Vec3 a,Vec3 b,float radius) const;
    // Closest hit of a translating sphere. Distance is in world units;
    // position is on the target surface. An initial overlap reports
    // distance zero, the starting center and normal opposite the direction.
    std::optional<SweepHit> sweep_sphere(
        Vec3 center,float radius,Vec3 direction,float max_distance) const;
    // Events are valid until the next completed World::step.
    std::span<const ContactEvent> contact_events() const;
    std::span<const ContactEventPoint> contact_event_points() const;
    // Native Dy threshold reports are low-level solver-node transitions,
    // distinct from per-shape Sc contact callbacks. The independent
    // PhysX CPU backend does not expose this internal source stream.
    std::span<const ForceThresholdReport> force_threshold_changes() const;
    void set_body_position(BodyId id, Vec3 position);
    // PxRigidActor::setGlobalPose, with logical identity for the SDK floor.
    void set_body_pose(BodyId id, Vec3 position, Quat orientation);
    void remove_body(BodyId id);
    void set_body_velocity(BodyId id, Vec3 velocity);
    void set_body_angular_velocity(BodyId id, Vec3 velocity);
    // Impulse is angular momentum in world coordinates (N*m*s).
    // Matches PxRigidDynamic::addTorque(..., PxForceMode::eIMPULSE).
    void apply_body_torque_impulse(BodyId id, Vec3 impulse);
    // ScBodySim::VelocityMod per-second and per-step spatial changes.
    // Source eFORCE/eIMPULSE use inverse mass/inertia; eACCELERATION
    // and eVELOCITY_CHANGE supply the velocity modifications directly.
    void add_body_force(BodyId id, Vec3 force,
                        ForceMode mode=ForceMode::Force);
    void add_body_torque(BodyId id, Vec3 torque,
                         ForceMode mode=ForceMode::Force);
    void clear_body_force(BodyId id, ForceMode mode=ForceMode::Force);
    void clear_body_torque(BodyId id, ForceMode mode=ForceMode::Force);
    void set_body_material(BodyId id, Material material);
    // PxRigidDynamic::setContactReportThreshold. PX_MAX_REAL disables.
    void set_body_contact_report_threshold(BodyId id, float force);
    // PhysX PxShape::setContactOffset / setRestOffset: both in metres.
    // Contact offset must be nonnegative and greater than rest offset.
    void set_body_shape_offsets(BodyId id, float contact_offset, float rest_offset);
    // PxShapeFlag::eSIMULATION_SHAPE on the existing single actor shape.
    // A disabled shape leaves the rigid actor in the scene, but withdraws
    // its collision candidate, contacts and island contact-manager edges.
    void set_body_simulation_shape_enabled(BodyId id, bool enabled);
    // eKINEMATIC flag transition for a rigid box. No kinematic-target
    // animation is admitted by this authoring call.
    void set_body_kinematic(BodyId id, bool enabled);
    // ScBodySim::calculateKinematicVelocity / updateKinematicPose.
    void set_body_kinematic_target(BodyId id, Vec3 position, Quat orientation);
    void set_body_dynamics(BodyId id, RigidBodyDynamics dynamics);

private:
    std::unique_ptr<WorldBackend> impl_;
};

} // namespace fyzz
