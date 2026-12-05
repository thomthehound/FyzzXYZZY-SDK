// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

#include "fyzzxyzzy/world.h"
#include "physx_foundation_lifetime.h"
#include <PxPhysicsAPI.h>
#include <extensions/PxDistanceJoint.h>
#include <extensions/PxFixedJoint.h>
#include <extensions/PxSphericalJoint.h>
#include <extensions/PxRevoluteJoint.h>
#include <extensions/PxPrismaticJoint.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace fyzz {
namespace {

physx::PxVec3 to_physx(Vec3 value) {
    return physx::PxVec3(value.x, value.y, value.z);
}

physx::PxTransform to_physx(Transform value) {
    const auto q=value.orientation;
    return physx::PxTransform(to_physx(value.position),physx::PxQuat(q.x,q.y,q.z,q.w));
}
Vec3 from_physx(const physx::PxVec3& value) {
    return {value.x, value.y, value.z};
}
Quat from_physx(const physx::PxQuat& value) {
    return {value.x, value.y, value.z, value.w};
}

// PhysX Foundation and Physics are process-level services, not individual
// World resources. Hold them as long as any CPU World needs them.
std::mutex& runtime_mutex() {
    static std::mutex mutex;
    return mutex;
}

struct PhysXRuntime {
    std::shared_ptr<physx_runtime::Foundation> foundation;
    physx::PxPhysics* physics = nullptr;

    PhysXRuntime() : foundation(physx_runtime::acquire_foundation()) {
        physics = PxCreatePhysics(
            PX_PHYSICS_VERSION,foundation->get(),
            physx::PxTolerancesScale(),false,nullptr);
        if(!physics)
            throw std::runtime_error("Failed to create PhysX physics");
    }

    ~PhysXRuntime() {
        // Prevent another CPU world from recreating PhysX while its previous
        // singleton is in the middle of releasing.
        std::lock_guard<std::mutex> guard(runtime_mutex());
        if(physics) physics->release();
    }
};

std::shared_ptr<PhysXRuntime> acquire_runtime() {
    static std::weak_ptr<PhysXRuntime> cached;
    std::lock_guard<std::mutex> guard(runtime_mutex());
    if (auto existing = cached.lock()) {
        return existing;
    }
    auto created = std::make_shared<PhysXRuntime>();
    cached = created;
    return created;
}

} // namespace

// Preserve PxDefaultSimulationFilterShader's group policy and only
// request original Sc contact notifications for surviving rigid pairs.
physx::PxFilterFlags source_touch_reporting_filter(
    physx::PxFilterObjectAttributes attributes0,
    physx::PxFilterData data0,
    physx::PxFilterObjectAttributes attributes1,
    physx::PxFilterData data1,
    physx::PxPairFlags& pair_flags,
    const void* constant_block, physx::PxU32 constant_block_size) {
    const auto filter=physx::PxDefaultSimulationFilterShader(
        attributes0,data0,attributes1,data1,pair_flags,
        constant_block,constant_block_size);
    if(!(filter & physx::PxFilterFlag::eSUPPRESS) &&
       !physx::PxFilterObjectIsTrigger(attributes0) &&
       !physx::PxFilterObjectIsTrigger(attributes1)) {
        pair_flags |= physx::PxPairFlag::eNOTIFY_TOUCH_FOUND |
                      physx::PxPairFlag::eNOTIFY_TOUCH_PERSISTS |
                      physx::PxPairFlag::eNOTIFY_TOUCH_LOST |
                      physx::PxPairFlag::eNOTIFY_CONTACT_POINTS;
    }
    return filter;
}

struct PhysXCpuWorld final : WorldBackend, physx::PxSimulationEventCallback {
    std::shared_ptr<PhysXRuntime> runtime;
    physx::PxDefaultCpuDispatcher* dispatcher = nullptr;
    physx::PxScene* scene = nullptr;
    physx::PxMaterial* material = nullptr;
    std::vector<physx::PxRigidActor*> actors;
    struct ShapeOwner {physx::PxShape* shape; BodyId body;};
    std::vector<ShapeOwner> shapes;
    struct RetiredShapeToken {physx::PxShape* address; std::uintptr_t token; bool retained=false;};
    std::vector<RetiredShapeToken> retired_shape_tokens;
    // Public tokens retain constraint lifetime and endpoints.
    struct JointOwner {
        physx::PxJoint* joint=nullptr;
        BodyId actor0=0,actor1=0;
        std::uint32_t generation=0;
    };
    std::vector<JointOwner> joints;
    std::vector<std::uint32_t> free_joint_ids;
    // Retain removed objects through callback fetch so allocator address
    // reuse cannot alias public actor or shape notification identities.
    struct RetiredActorToken {
        physx::PxRigidActor* address=nullptr;
        std::uintptr_t token=0;
    };
    std::vector<RetiredActorToken> retired_actor_tokens;
    bool contact_notifications=false;
    bool enhanced_determinism=false;
    std::vector<ContactEvent> published_contact_events;
    std::vector<ContactEvent> pending_contact_events;
    std::vector<ContactEventPoint> published_contact_points;
    std::vector<ContactEventPoint> pending_contact_points;
    // A C++ allocation/validation failure must never unwind through
    // PhysX's C++ task/callback frames. Surface it after fetchResults.
    std::exception_ptr callback_error;

    // Sc/NPhaseCore reports callbacks at PxScene::fetchResults on the
    // user's thread. The authoring-time userData token maps directly
    // back to the already-existing World actor ID without another
    // reverse-lookup registry or per-contact O(actor count) search.
    void onContact(const physx::PxContactPairHeader& header,
                   const physx::PxContactPair* pairs,
                   physx::PxU32 count) override {
        if(callback_error)return;
        try {
        if(!header.actors[0] || !header.actors[1])return;
        // PxContactPairHeaderFlag::eREMOVED_ACTOR_* forbids actor
        // dereference. Match the captured pointer address to the ID
        // token recorded before release. Live actors take the direct
        // zero-search userData path.
        const auto token_for=[&](unsigned index) -> std::uintptr_t {
            const bool removed=header.flags.isSet(index==0
                ? physx::PxContactPairHeaderFlag::eREMOVED_ACTOR_0
                : physx::PxContactPairHeaderFlag::eREMOVED_ACTOR_1);
            if(!removed)
                return reinterpret_cast<std::uintptr_t>(
                    header.actors[index]->userData);
            for(const auto& retired:retired_actor_tokens)
                if(retired.address==header.actors[index])
                    return retired.token;
            return 0;
        };
        const auto raw0=token_for(0);
        const auto raw1=token_for(1);
        if(!raw0 || !raw1)return;
        const BodyId a=static_cast<BodyId>(std::min(raw0,raw1)-1);
        const BodyId b=static_cast<BodyId>(std::max(raw0,raw1)-1);
        // PxContactPairPoint::normal is directed from shape1 toward
        // shape0. When the original callback actor pair order differs
        // from our canonical BodyId order, invert the normal together
        // with the actor ordering, not the normal force magnitude.
        const float normal_sign=raw0<=raw1 ? 1.0f : -1.0f;
        for(physx::PxU32 p=0;p<count;++p) {
            const auto& pair=pairs[p];
            const auto shape_token=[&](unsigned index) -> ShapeId {
                const bool removed=pair.flags.isSet(index==0
                    ? physx::PxContactPairFlag::eREMOVED_SHAPE_0:physx::PxContactPairFlag::eREMOVED_SHAPE_1);
                if(!removed)return static_cast<ShapeId>(reinterpret_cast<std::uintptr_t>(pair.shapes[index]->userData)-1);
                for(const auto& token:retired_shape_tokens)
                    if(token.address==pair.shapes[index])return static_cast<ShapeId>(token.token-1);
                throw std::logic_error("Removed reference shape has no lifetime token");
            };
            const ShapeId shape0=shape_token(raw0<=raw1?0:1);
            const ShapeId shape1=shape_token(raw0<=raw1?1:0);
            const bool found=pair.events.isSet(
                physx::PxPairFlag::eNOTIFY_TOUCH_FOUND);
            const bool lost=pair.events.isSet(
                physx::PxPairFlag::eNOTIFY_TOUCH_LOST);
            const bool persists=pair.events.isSet(
                physx::PxPairFlag::eNOTIFY_TOUCH_PERSISTS);
            if(!found && !lost && !persists)continue;
            double impulse=0.0;
            const std::uint8_t n=lost ? 0 : pair.contactCount;
            const auto offset=pending_contact_points.size();
            if(n>0) {
                // Original PxContactPair::extractContacts returns
                // source PxContactPairPoint position/normal/separation.
                // Contact force-buffer slots stay Gu-indexed; the
                // summed scalar below is not a fictitious manifold cap.
                std::array<physx::PxContactPairPoint,255> extracted{};
                const auto count=pair.extractContacts(extracted.data(),
                    static_cast<physx::PxU32>(extracted.size()));
                if(count!=n)
                    throw std::logic_error(
                        "Original PxContactPair contact count exceeds admitted Gu buffer");
                for(std::size_t i=0;i<count;++i) {
                    const double normal_force=pair.contactImpulses
                        ? static_cast<double>(pair.contactImpulses[i]):0.0;
                    impulse+=normal_force;
                    const Vec3 normal=from_physx(extracted[i].normal);
                    pending_contact_points.push_back({
                        from_physx(extracted[i].position),
                        {normal.x*normal_sign,normal.y*normal_sign,
                         normal.z*normal_sign},
                        extracted[i].separation,normal_force});
                }
            }
            pending_contact_events.push_back({
                a,b,found?ContactEventKind::Found:
                    lost?ContactEventKind::Lost:ContactEventKind::Persists,
                n,offset,impulse,shape0,shape1});
        }
        } catch (...) {
            callback_error=std::current_exception();
        }
    }
    void onConstraintBreak(physx::PxConstraintInfo*,physx::PxU32) override {}
    void onWake(physx::PxActor**,physx::PxU32) override {}
    void onSleep(physx::PxActor**,physx::PxU32) override {}
    void onTrigger(physx::PxTriggerPair*,physx::PxU32) override {}
    void onAdvance(const physx::PxRigidBody*const*,
                   const physx::PxTransform*,physx::PxU32) override {}

    std::span<const ContactEvent> contact_events() const override {
        return published_contact_events;
    }
    std::span<const ContactEventPoint> contact_event_points() const override {
        return published_contact_points;
    }

    void initialize(bool legacy_gu) {
        runtime = acquire_runtime();
        physx::PxSceneDesc descriptor(runtime->physics->getTolerancesScale());
        descriptor.gravity = physx::PxVec3(0.0f, -9.81f, 0.0f);
        dispatcher = physx::PxDefaultCpuDispatcherCreate(2);
        if (!dispatcher) {
            throw std::runtime_error("Failed to create PhysX CPU dispatcher");
        }
        descriptor.cpuDispatcher = dispatcher;
        descriptor.filterShader = contact_notifications
            ? source_touch_reporting_filter
            : physx::PxDefaultSimulationFilterShader;
        descriptor.simulationEventCallback = contact_notifications ? this : nullptr;
        // Keep stock PhysX PCM in ReferencePhysXCpu. The explicit Gu
        // conformance mode selects original source contactBoxBox/PlaneBox
        // rather than silently changing the default reference behavior.
        if (legacy_gu)
            descriptor.flags &= ~physx::PxSceneFlag::eENABLE_PCM;
        if (enhanced_determinism)
            descriptor.flags |=
                physx::PxSceneFlag::eENABLE_ENHANCED_DETERMINISM;
        // The CPU execution mode is explicit. Do not ever request eGPU
        // here: pinned ScScene.cpp converts eGPU to CPU eABP when the
        // CUDA GPU factory is unavailable, making the request look valid.
        descriptor.broadPhaseType = physx::PxBroadPhaseType::ePABP;
        scene = runtime->physics->createScene(descriptor);
        if (!scene) {
            throw std::runtime_error("Failed to create PhysX scene");
        }
        if (scene->getBroadPhaseType() != descriptor.broadPhaseType) {
            throw std::runtime_error(
                "PhysX scene did not admit the requested CPU broadphase");
        }
        // The two reference oracles must stay observably distinct.
        // Verify the admitted PxScene flags, not only the descriptor:
        // silently routing all reference worlds through legacy Gu would
        // make default PCM conformance tests nondiscriminating.
        if (scene->getFlags().isSet(physx::PxSceneFlag::eENABLE_PCM)
            == legacy_gu) {
            throw std::runtime_error(
                "PhysX scene admitted the wrong PCM contact mode");
        }
        if (scene->getFlags().isSet(
                physx::PxSceneFlag::eENABLE_ENHANCED_DETERMINISM)
            != enhanced_determinism)
            throw std::runtime_error(
                "PhysX scene admitted the wrong enhanced-determinism mode");

        material = runtime->physics->createMaterial(0.5f, 0.5f, 0.2f);
        if (!material) {
            throw std::runtime_error("Failed to create PhysX material");
        }
    }

    void release_retired_callbacks() noexcept {
        for(auto& token:retired_shape_tokens)
            if(token.retained)token.address->release();
        for(auto& token:retired_actor_tokens)token.address->release();
        retired_shape_tokens.clear();
        retired_actor_tokens.clear();
    }
    void cleanup() noexcept {
        for(auto& owner:joints)
            if(owner.joint)owner.joint->release();
        joints.clear();
        free_joint_ids.clear();
        for (physx::PxRigidActor* actor : actors)
            if (actor) actor->release();
        actors.clear();
        release_retired_callbacks();
        shapes.clear();
        if (material) {
            material->release();
            material = nullptr;
        }
        if (scene) {
            scene->release();
            scene = nullptr;
        }
        if (dispatcher) {
            dispatcher->release();
            dispatcher = nullptr;
        }
        // The runtime shared_ptr releases after per-world resources are gone.
    }

    ~PhysXCpuWorld() override { cleanup(); }

    explicit PhysXCpuWorld(bool legacy_gu,bool notify,
                          bool enhanced)
        :contact_notifications(notify),enhanced_determinism(enhanced) {
        try {
            initialize(legacy_gu);
        } catch (...) {
            cleanup();
            throw;
        }
    }

    physx::PxRigidActor& require_actor(BodyId id) const {
        if(id>=actors.size() || !actors[id])throw std::out_of_range("Unknown reference body ID");
        return *actors[id];
    }
    physx::PxShape& require_shape(ShapeId id) const {
        if(id>=shapes.size() || !shapes[id].shape)throw std::out_of_range("Unknown reference shape ID");
        return *shapes[id].shape;
    }
    BodyId create_static_body(Transform pose) override {
        return add(runtime->physics->createRigidStatic(physx::PxTransform(
            to_physx(pose.position),physx::PxQuat(pose.orientation.x,pose.orientation.y,pose.orientation.z,pose.orientation.w))));
    }
    BodyId create_dynamic_body(Transform pose) override {
        return add(runtime->physics->createRigidDynamic(physx::PxTransform(
            to_physx(pose.position),physx::PxQuat(pose.orientation.x,pose.orientation.y,pose.orientation.z,pose.orientation.w))));
    }
    ShapeId attach(BodyId body,const physx::PxGeometry& geometry,Transform pose) {
        auto& actor=require_actor(body);
        if(shapes.size()>=std::numeric_limits<ShapeId>::max())throw std::overflow_error("Shape IDs exhausted");
        shapes.reserve(shapes.size()+1);
        auto* shape=runtime->physics->createShape(geometry,*material,true);
        if(!shape)throw std::runtime_error("Reference shape creation failed");
        shape->setLocalPose(physx::PxTransform(to_physx(pose.position),
            physx::PxQuat(pose.orientation.x,pose.orientation.y,pose.orientation.z,pose.orientation.w)));
        if(!actor.attachShape(*shape)) {shape->release();throw std::runtime_error("Reference attachment failed");}
        const ShapeId id=static_cast<ShapeId>(shapes.size());
        shape->userData=reinterpret_cast<void*>(static_cast<std::uintptr_t>(id)+1);
        shapes.push_back({shape,body});
        shape->release();
        return id;
    }
    ShapeId attach_box_shape(BodyId body,Vec3 half,Transform pose) override {
        return attach(body,physx::PxBoxGeometry(to_physx(half)),pose);
    }
    ShapeId attach_sphere_shape(BodyId body,float radius,Transform pose) override {
        return attach(body,physx::PxSphereGeometry(radius),pose);
    }
    ShapeId attach_capsule_shape(BodyId body,float radius,float half_height,
                                 Transform pose) override {
        return attach(body,physx::PxCapsuleGeometry(radius,half_height),pose);
    }
    void detach_shape(ShapeId id) override {
        auto& shape=require_shape(id);
        if(contact_notifications) {
            retired_shape_tokens.push_back({&shape,static_cast<std::uintptr_t>(id)+1,true});
            shape.acquireReference();
        }
        require_actor(shapes[id].body).detachShape(shape);
        shapes[id].shape=nullptr;
    }
    void set_shape_local_pose(ShapeId id,Transform pose) override {
        require_shape(id).setLocalPose(physx::PxTransform(to_physx(pose.position),
            physx::PxQuat(pose.orientation.x,pose.orientation.y,pose.orientation.z,pose.orientation.w)));
    }
    void update_mass_properties(BodyId id,float density) override {
        auto* body=require_actor(id).is<physx::PxRigidBody>();
        if(!body)throw std::logic_error("Static body has no mass properties");
        const float old_mass=body->getMass();
        const auto old_inertia=body->getMassSpaceInertiaTensor();
        const auto old_pose=body->getCMassLocalPose();
        const bool ok=physx::PxRigidBodyExt::updateMassAndInertia(*body,density);
        const float mass=body->getInvMass();
        const auto inverse=body->getMassSpaceInvInertiaTensor();
        if(!ok || !std::isfinite(mass) || mass<=0.0f || !inverse.isFinite() || inverse.minElement()<=0.0f) {
            body->setMass(old_mass);body->setMassSpaceInertiaTensor(old_inertia);body->setCMassLocalPose(old_pose);
            throw std::invalid_argument("Reference compound mass/inertia outside supported range");
        }
    }
    BodyMassProperties body_mass_properties(BodyId id) const override {
        const auto* body=require_actor(id).is<physx::PxRigidBody>();
        if(!body)throw std::logic_error("Static body has no mass properties");
        const auto pose=body->getCMassLocalPose();
        return {body->getInvMass(),from_physx(body->getMassSpaceInvInertiaTensor()),
                {from_physx(pose.p),{pose.q.x,pose.q.y,pose.q.z,pose.q.w}}};
    }
    BodyId add_static_box(Vec3 half_extents, Vec3 position) override {
        return add(physx::PxCreateStatic(
            *runtime->physics, physx::PxTransform(to_physx(position)),
            physx::PxBoxGeometry(to_physx(half_extents)), *material));
    }

    BodyId add_static_floor(float height) override {
        auto* actor=runtime->physics->createRigidStatic(physx::PxTransform(physx::PxVec3(0,height,0)));
        if(!actor)throw std::runtime_error("Reference floor actor creation failed");
        auto* shape=runtime->physics->createShape(physx::PxPlaneGeometry(),*material,true);
        if(!shape) {actor->release();throw std::runtime_error("Reference floor shape creation failed");}
        shape->setLocalPose(physx::PxTransformFromPlaneEquation(physx::PxPlane(0,1,0,0)));
        if(!actor->attachShape(*shape)) {
            shape->release();actor->release();throw std::runtime_error("Reference floor attachment failed");
        }
        shape->release();
        return add(actor);
    }

    BodyId add_dynamic_box(Vec3 half_extents, Vec3 position, float density) override {
        return add(physx::PxCreateDynamic(
            *runtime->physics, physx::PxTransform(to_physx(position)),
            physx::PxBoxGeometry(to_physx(half_extents)), *material, density));
    }
    BodyId add_static_sphere(float radius,Vec3 position) override {
        return add(physx::PxCreateStatic(
            *runtime->physics,physx::PxTransform(to_physx(position)),
            physx::PxSphereGeometry(radius),*material));
    }
    BodyId add_dynamic_sphere(float radius,Vec3 position,float density) override {
        return add(physx::PxCreateDynamic(
            *runtime->physics,physx::PxTransform(to_physx(position)),
            physx::PxSphereGeometry(radius),*material,density));
    }

    ConstraintId add_center_distance_constraint(
        BodyId a,BodyId b,float distance) override {
        return add_anchored_distance_constraint(a,b,{},{},distance);
    }

    ConstraintId add_anchored_distance_constraint(
        BodyId a,BodyId b,Vec3 local_a,Vec3 local_b,float distance) override {
        return add_joint(a,b,[&] {
            auto* joint=physx::PxDistanceJointCreate(*runtime->physics,
                actors[a],physx::PxTransform(to_physx(local_a)),
                actors[b],physx::PxTransform(to_physx(local_b)));
            if(joint) {
                joint->setMinDistance(distance);
                joint->setMaxDistance(distance);
                joint->setTolerance(0.0f);
                joint->setDistanceJointFlag(
                    physx::PxDistanceJointFlag::eMIN_DISTANCE_ENABLED,true);
                joint->setDistanceJointFlag(
                    physx::PxDistanceJointFlag::eMAX_DISTANCE_ENABLED,true);
            }
            return joint;
        });
    }

    ConstraintId add_fixed_constraint(
        BodyId a,BodyId b,Transform local_a,Transform local_b) override {
        return add_joint(a,b,[&] {
            auto* joint=physx::PxFixedJointCreate(*runtime->physics,
                actors[a],to_physx(local_a),actors[b],to_physx(local_b));
            if(joint)joint->setConstraintFlag(
                physx::PxConstraintFlag::eCOLLISION_ENABLED,true);
            return joint;
        });
    }

    ConstraintId add_spherical_constraint(
        BodyId a,BodyId b,Transform local_a,Transform local_b) override {
        return add_joint(a,b,[&] {
            auto* joint=physx::PxSphericalJointCreate(*runtime->physics,
                actors[a],to_physx(local_a),actors[b],to_physx(local_b));
            if(joint)joint->setConstraintFlag(
                physx::PxConstraintFlag::eCOLLISION_ENABLED,true);
            return joint;
        });
    }

    ConstraintId add_revolute_constraint(
        BodyId a,BodyId b,Transform local_a,Transform local_b) override {
        return add_joint(a,b,[&] {
            auto* joint=physx::PxRevoluteJointCreate(*runtime->physics,
                actors[a],to_physx(local_a),actors[b],to_physx(local_b));
            if(joint)joint->setConstraintFlag(
                physx::PxConstraintFlag::eCOLLISION_ENABLED,true);
            return joint;
        });
    }

    ConstraintId add_prismatic_constraint(
        BodyId a,BodyId b,Transform local_a,Transform local_b) override {
        return add_joint(a,b,[&] {
            auto* joint=physx::PxPrismaticJointCreate(*runtime->physics,
                actors[a],to_physx(local_a),actors[b],to_physx(local_b));
            if(joint)joint->setConstraintFlag(
                physx::PxConstraintFlag::eCOLLISION_ENABLED,true);
            return joint;
        });
    }

    template<class Create>
    ConstraintId add_joint(BodyId a,BodyId b,Create create) {
        if(a==b || a>=actors.size() || b>=actors.size() || !actors[a] || !actors[b])
            throw std::out_of_range("Invalid reference joint endpoints");
        if(!actors[a]->is<physx::PxRigidDynamic>() &&
           !actors[b]->is<physx::PxRigidDynamic>())
            throw std::logic_error("Reference joint requires a dynamic actor");
        const bool recycled=!free_joint_ids.empty();
        if(!recycled && joints.size()>=std::numeric_limits<std::uint32_t>::max())
            throw std::overflow_error("Reference joint ID space exhausted");
        if(recycled && joints[free_joint_ids.back()].generation==
               std::numeric_limits<std::uint32_t>::max())
            throw std::overflow_error("Reference joint generation exhausted");
        if(!recycled)joints.reserve(joints.size()+1);
        auto* joint=create();
        if(!joint)throw std::runtime_error("Cannot create reference joint");
        std::uint32_t index,generation;
        if(recycled) {
            index=free_joint_ids.back();
            free_joint_ids.pop_back();
            generation=joints[index].generation+1;
            joints[index]={joint,a,b,generation};
        } else {
            index=static_cast<std::uint32_t>(joints.size());
            generation=1;
            joints.push_back({joint,a,b,generation});
        }
        return (static_cast<ConstraintId>(generation)<<32)|index;
    }
    void remove_constraint(ConstraintId id) override {
        const auto index=static_cast<std::uint32_t>(id);
        const auto generation=static_cast<std::uint32_t>(id>>32);
        if(!generation || index>=joints.size() ||
           !joints[index].joint ||
           joints[index].generation!=generation)
            throw std::out_of_range("Unknown or retired reference constraint");
        free_joint_ids.reserve(free_joint_ids.size()+1);
        joints[index].joint->release();
        joints[index].joint=nullptr;
        free_joint_ids.push_back(index);
    }

    void step(float seconds) override {
        if(contact_notifications) {
            callback_error=nullptr;
            pending_contact_events.clear();
            pending_contact_points.clear();
        }
        scene->simulate(seconds);
        if (!scene->fetchResults(true)) {
            throw std::runtime_error("PhysX simulation failed");
        }
        if(callback_error)
            std::rethrow_exception(callback_error);
        if(contact_notifications) {
            std::sort(pending_contact_events.begin(),
                      pending_contact_events.end(),
                      [](const ContactEvent& a,const ContactEvent& b) {
                          if(a.body0!=b.body0)return a.body0<b.body0;
                          if(a.body1!=b.body1)return a.body1<b.body1;
                          if(a.shape0!=b.shape0)return a.shape0<b.shape0;
                          if(a.shape1!=b.shape1)return a.shape1<b.shape1;
                          return static_cast<unsigned>(a.kind)<
                              static_cast<unsigned>(b.kind);
                      });
            // A callback can report several shape pairs. Each event's
            // offset was recorded during onContact, so sort only event
            // descriptors; point ranges remain in the same shared arena.
            published_contact_points.swap(pending_contact_points);
            published_contact_events.swap(pending_contact_events);
            // All callbacks referencing these retired actors were
            // consumed by this completed fetchResults boundary.
            release_retired_callbacks();
        }
    }

    void set_body_position(BodyId id, Vec3 position) override {
        if (id >= actors.size() || !actors[id])
            throw std::out_of_range("Unknown or retired FyzzXYZZY body ID");
        // Preserve PhysX's internal plane alignment and any box spin.
        auto pose = actors[id]->getGlobalPose();
        pose.p = to_physx(position);
        actors[id]->setGlobalPose(pose);
    }

    void set_body_pose(BodyId id, Vec3 position, Quat orientation) override {
        if (id >= actors.size() || !actors[id])
            throw std::out_of_range("Unknown or retired FyzzXYZZY body ID");
        for(const auto& owner:shapes)
            if(owner.shape && owner.body==id && owner.shape->getGeometry().getType()==physx::PxGeometryType::ePLANE) {
                const auto logical=physx::PxQuat(orientation.x,orientation.y,orientation.z,orientation.w).getNormalized();
                if(logical.x!=0.0f || logical.y!=0.0f || logical.z!=0.0f || std::abs(logical.w)!=1.0f)
                    throw std::logic_error("Horizontal floor cannot rotate");
            }
        actors[id]->setGlobalPose(physx::PxTransform(
            to_physx(position),physx::PxQuat(
                orientation.x,orientation.y,orientation.z,orientation.w)));
    }

    void remove_body(BodyId id) override {
        if (id >= actors.size() || !actors[id])
            throw std::out_of_range("Unknown or retired FyzzXYZZY body ID");
        auto* const actor=actors[id];
        // Reserve all public-lifetime slots and callback tokens before
        // any source actor/joint release. No partial retirement if an
        // allocation fails during this authored operation.
        std::size_t incident=0;
        for(const auto& owner:joints)
            incident+=owner.joint &&
                (owner.actor0==id || owner.actor1==id);
        free_joint_ids.reserve(
            free_joint_ids.size()+incident);
        if(contact_notifications) {
            retired_actor_tokens.reserve(retired_actor_tokens.size()+1);
            retired_shape_tokens.reserve(retired_shape_tokens.size()+actor->getNbShapes());
        }
        if(contact_notifications) {
            // Storage is reserved before any source lifetime transition.
            retired_actor_tokens.push_back({
                actor,static_cast<std::uintptr_t>(id)+1});
        }
        for(std::uint32_t index=0;index<joints.size();++index) {
            auto& owner=joints[index];
            if(owner.joint && (owner.actor0==id || owner.actor1==id)) {
                owner.joint->release();
                owner.joint=nullptr;
                free_joint_ids.push_back(index);
            }
        }
        for(ShapeId shape=0;shape<shapes.size();++shape)
            if(shapes[shape].shape && shapes[shape].body==id) {
                if(contact_notifications)retired_shape_tokens.push_back({shapes[shape].shape,static_cast<std::uintptr_t>(shape)+1});
                shapes[shape].shape=nullptr;
            }
        if(contact_notifications)scene->removeActor(*actor);
        else actor->release();
        actors[id] = nullptr;
    }

    void set_body_kinematic_target(BodyId id, Vec3 pos, Quat q) override {
        if(id>=actors.size() || !actors[id])
            throw std::out_of_range("Unknown or retired FyzzXYZZY body ID");
        auto* body=actors[id]->is<physx::PxRigidDynamic>();
        if(!body || !body->getRigidBodyFlags().isSet(
                physx::PxRigidBodyFlag::eKINEMATIC))
            throw std::logic_error("Kinematic target requires eKINEMATIC");
        body->setKinematicTarget(physx::PxTransform(
            to_physx(pos),physx::PxQuat(q.x,q.y,q.z,q.w)));
    }

    void set_body_kinematic(BodyId id, bool enabled) override {
        if(id>=actors.size() || !actors[id])
            throw std::out_of_range("Unknown or retired FyzzXYZZY body ID");
        auto* body=actors[id]->is<physx::PxRigidDynamic>();
        if(!body)
            throw std::logic_error("Kinematic flag requires a rigid dynamic");
        body->setRigidBodyFlag(physx::PxRigidBodyFlag::eKINEMATIC,enabled);
    }

    void set_body_simulation_shape_enabled(BodyId body,bool enabled) override {
        (void)require_actor(body);
        for(ShapeId i=0;i<shapes.size();++i)
            if(shapes[i].shape && shapes[i].body==body)set_shape_simulation_enabled(i,enabled);
    }
    void set_body_shape_offsets(BodyId body,float contact,float rest) override {
        (void)require_actor(body);
        for(ShapeId i=0;i<shapes.size();++i)
            if(shapes[i].shape && shapes[i].body==body)set_shape_offsets(i,contact,rest);
    }
    void set_body_material(BodyId body,Material material) override {
        (void)require_actor(body);
        for(ShapeId i=0;i<shapes.size();++i)
            if(shapes[i].shape && shapes[i].body==body)set_shape_material(i,material);
    }
    void set_shape_simulation_enabled(ShapeId id, bool enabled) override {
        auto* shape=&require_shape(id);
        shape->setFlag(physx::PxShapeFlag::eSIMULATION_SHAPE,enabled);
    }

    void set_shape_offsets(ShapeId id, float contact_offset,
                                float rest_offset) override {
        auto* shape=&require_shape(id);
        // PxShape validates each setter against the current opposite
        // distance. Apply the valid final pair in an order that preserves
        // the intermediate source invariant for either edit direction.
        if(contact_offset>shape->getRestOffset()) {
            shape->setContactOffset(contact_offset);
            shape->setRestOffset(rest_offset);
        } else {
            shape->setRestOffset(rest_offset);
            shape->setContactOffset(contact_offset);
        }
    }

    void set_shape_material(ShapeId id, Material source) override {
        auto* shape=&require_shape(id);
        // One source PxMaterial is authored on the EXISTING PhysX shape.
        // Shape::setMaterials retains its reference. Release the caller's
        // temporary reference after binding: no second material registry.
        physx::PxMaterial* authored=runtime->physics->createMaterial(
            source.static_friction,source.dynamic_friction,
            source.restitution);
        if (!authored)
            throw std::runtime_error("PhysX material creation failed");
        authored->setDamping(source.damping);
        authored->setDampingCombineMode(
            static_cast<physx::PxCombineMode::Enum>(source.damping_combine));
        authored->setFlag(physx::PxMaterialFlag::eCOMPLIANT_ACCELERATION_SPRING,
                          source.compliant_acceleration_spring);
        authored->setFrictionCombineMode(
            static_cast<physx::PxCombineMode::Enum>(source.friction_combine));
        authored->setRestitutionCombineMode(
            static_cast<physx::PxCombineMode::Enum>(source.restitution_combine));
        authored->setFlag(physx::PxMaterialFlag::eDISABLE_FRICTION,
                          source.disable_friction);
        authored->setFlag(physx::PxMaterialFlag::eDISABLE_STRONG_FRICTION,
                          source.disable_strong_friction);
        shape->setMaterials(&authored,1);
        authored->release();
    }

    void set_body_contact_report_threshold(BodyId id, float force) override {
        if(id>=actors.size() || !actors[id])
            throw std::out_of_range("Unknown or retired FyzzXYZZY body ID");
        auto* dynamic=actors[id]->is<physx::PxRigidDynamic>();
        if(!dynamic)
            throw std::logic_error("Source contact threshold requires dynamic actor");
        dynamic->setContactReportThreshold(force);
    }

    void set_body_dynamics(BodyId id, RigidBodyDynamics d) override {
        if(id>=actors.size() || !actors[id])
            throw std::out_of_range("Unknown or retired FyzzXYZZY body ID");
        auto* actor=actors[id]->is<physx::PxRigidDynamic>();
        if(!actor)
            throw std::logic_error("Static actors have no dynamic solver state");
        actor->setLinearDamping(d.linear_damping);
        actor->setAngularDamping(d.angular_damping);
        actor->setMaxLinearVelocity(d.max_linear_velocity);
        actor->setMaxAngularVelocity(d.max_angular_velocity);
        actor->setMaxDepenetrationVelocity(d.max_depenetration_velocity);
        actor->setMaxContactImpulse(d.max_contact_impulse);
        actor->setContactSlopCoefficient(d.contact_slop_coefficient);
        actor->setActorFlag(physx::PxActorFlag::eDISABLE_GRAVITY,
                            !d.gravity_enabled);
        actor->setSolverIterationCounts(d.position_iterations,
                                         d.velocity_iterations);
        actor->setRigidDynamicLockFlags(physx::PxRigidDynamicLockFlags(
            static_cast<physx::PxU8>(d.lock_flags)));
        actor->setRigidBodyFlag(
            physx::PxRigidBodyFlag::eENABLE_GYROSCOPIC_FORCES,
            d.gyroscopic_forces_enabled);
        actor->setRigidBodyFlag(
            physx::PxRigidBodyFlag::eRETAIN_ACCELERATIONS,
            d.retain_accelerations);
    }

    void set_body_velocity(BodyId id, Vec3 velocity) override {
        if (id >= actors.size() || !actors[id])
            throw std::out_of_range("Unknown or retired FyzzXYZZY body ID");
        auto* dynamic = actors[id]->is<physx::PxRigidDynamic>();
        if (!dynamic)
            throw std::logic_error("Static actors have no linear velocity");
        dynamic->setLinearVelocity(to_physx(velocity));
    }

    void set_body_angular_velocity(BodyId id, Vec3 velocity) override {
        if (id >= actors.size() || !actors[id])
            throw std::out_of_range("Unknown or retired FyzzXYZZY body ID");
        auto* dynamic = actors[id]->is<physx::PxRigidDynamic>();
        if (!dynamic)
            throw std::logic_error("Static actors have no angular velocity");
        dynamic->setAngularVelocity(to_physx(velocity));
    }

    void apply_body_torque_impulse(BodyId id, Vec3 impulse) override {
        add_body_torque(id,impulse,ForceMode::Impulse);
    }
    static physx::PxForceMode::Enum physx_force_mode(ForceMode mode) {
        switch(mode) {
        case ForceMode::Force:return physx::PxForceMode::eFORCE;
        case ForceMode::Impulse:return physx::PxForceMode::eIMPULSE;
        case ForceMode::Acceleration:return physx::PxForceMode::eACCELERATION;
        case ForceMode::VelocityChange:return physx::PxForceMode::eVELOCITY_CHANGE;
        }
        throw std::invalid_argument("Unknown PhysX force mode");
    }
    physx::PxRigidDynamic* dynamic_actor(BodyId id) const {
        if(id>=actors.size() || !actors[id])
            throw std::out_of_range("Unknown or retired FyzzXYZZY body ID");
        auto* dynamic=actors[id]->is<physx::PxRigidDynamic>();
        if(!dynamic)
            throw std::logic_error("Static actors cannot receive spatial force changes");
        return dynamic;
    }
    void add_body_force(BodyId id, Vec3 value, ForceMode mode) override {
        dynamic_actor(id)->addForce(to_physx(value),physx_force_mode(mode));
    }
    void add_body_torque(BodyId id, Vec3 value, ForceMode mode) override {
        dynamic_actor(id)->addTorque(to_physx(value),physx_force_mode(mode));
    }
    void clear_body_force(BodyId id, ForceMode mode) override {
        dynamic_actor(id)->clearForce(physx_force_mode(mode));
    }
    void clear_body_torque(BodyId id, ForceMode mode) override {
        dynamic_actor(id)->clearTorque(physx_force_mode(mode));
    }

    BodyState body_state(BodyId id) const override {
        if (id >= actors.size() || !actors[id]) {
            throw std::out_of_range("Unknown FyzzXYZZY body ID");
        }
        const auto* actor = actors[id];
        const auto pose = actor->getGlobalPose();
        const auto* dynamic = actor->is<physx::PxRigidDynamic>();
        // PxCreatePlane orients PhysX's local +X-normal plane to the SDK
        // floor's logical +Y normal. That private geometry conversion is
        // not a user-authored floor rotation. Preserve it internally for
        // collisions and pose translation, but never expose it as the
        // provider-neutral BodyState orientation.
        //
        // Inspect the existing PhysX shape rather than maintaining an
        // extra actor-ID/shape-kind mirror alongside "actors".
        Quat logical_orientation = from_physx(pose.q);
        if (!dynamic && actor->getNbShapes() == 1) {
            physx::PxShape* shape = nullptr;
            if (actor->getShapes(&shape, 1) == 1 &&
                shape->getGeometry().getType() == physx::PxGeometryType::ePLANE)
                logical_orientation = {}; // SDK's horizontal +Y floor
        }
        return {from_physx(pose.p),
                dynamic ? from_physx(dynamic->getLinearVelocity())
                        : Vec3{0.0f, 0.0f, 0.0f},
                logical_orientation,
                dynamic ? from_physx(dynamic->getAngularVelocity())
                        : Vec3{0.0f, 0.0f, 0.0f},
                dynamic && dynamic->isSleeping()};
    }

    BodyId add(physx::PxRigidActor* actor) {
        if (!actor) {
            throw std::runtime_error("PhysX failed to create a rigid actor");
        }
        const auto id = static_cast<BodyId>(actors.size());
        try {
            shapes.reserve(shapes.size()+actor->getNbShapes());
            actors.push_back(actor);
        } catch (...) {
            actor->release();
            throw;
        }
        if(contact_notifications)
            actor->userData=reinterpret_cast<void*>(
                static_cast<std::uintptr_t>(id)+1);
        for(physx::PxU32 i=0;i<actor->getNbShapes();++i) {
            physx::PxShape* shape=nullptr;
            actor->getShapes(&shape,1,i);
            shape->userData=reinterpret_cast<void*>(static_cast<std::uintptr_t>(shapes.size())+1);
            shapes.push_back({shape,id});
        }
        scene->addActor(*actor);
        return id;
    }
};

// The reference CPU engine is isolated from FyzzXYZZY's native World
// implementation. This factory must not be used by the native GPU path.
std::unique_ptr<WorldBackend> create_reference_physx_cpu_backend(
    bool legacy_gu,bool notify,bool enhanced_determinism) {
    return std::make_unique<PhysXCpuWorld>(
        legacy_gu,notify,enhanced_determinism);
}

} // namespace fyzz
