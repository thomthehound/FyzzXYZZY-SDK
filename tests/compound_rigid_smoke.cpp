// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0
#include "compound_rigid_cases.h"
#include <iostream>
namespace {
void verify_capsule_mass(fyzz::World& native,fyzz::World* reference) {
    using namespace fyzz;
    const auto create=[](World& w) {
        constexpr float q=0.7071067811865475f;
        const auto body=w.create_dynamic_body({});
        w.attach_capsule_shape(body,0.5f,0.75f,{{0.2f,0.1f,0.f},{0.f,0.f,q,q}});
        w.attach_box_shape(body,{0.25f,0.3f,0.4f},{{-0.6f,0.f,0.2f},{}});
        w.update_mass_properties(body,2.f);
        return body;
    };
    const auto body=create(native);
    const auto mass=native.body_mass_properties(body);
    const float expected=2.f*(3.14159265358979323846f*0.25f*(1.5f+2.f/3.f)+
                              8.f*0.25f*0.3f*0.4f);
    fyzz::test::compound_require(std::abs(mass.inverse_mass-1.f/expected)<1.e-6f,
        "Capsule compound mass differs from cylinder and hemispheres");
    if(reference) {
        const auto ref=create(*reference);
        fyzz::test::compound_compare_mass(mass,reference->body_mass_properties(ref));
        reference->remove_body(ref);
    }
    native.remove_body(body);
}
void verify_capsule_plane() {
    using namespace fyzz;
    World world({.execution=ExecutionMode::NativeCpu,.contact_notifications=true});
    const auto floor=world.add_static_floor(0.f);
    const auto body=world.create_dynamic_body({{0.f,0.49f,0.f},{}});
    const auto shape=world.attach_capsule_shape(body,0.5f,0.75f);
    world.update_mass_properties(body,1.f);
    Material frictionless{};
    frictionless.static_friction=0.f;
    frictionless.dynamic_friction=0.f;
    frictionless.restitution=0.f;
    world.set_body_material(floor,frictionless);
    world.set_body_material(body,frictionless);
    world.set_body_velocity(body,{0.f,-0.5f,0.f});
    RigidBodyDynamics dynamics{};
    dynamics.gravity_enabled=false;
    dynamics.angular_damping=0.f;
    dynamics.position_iterations=24u;
    dynamics.velocity_iterations=16u;
    world.set_body_dynamics(body,dynamics);
    world.step(1.f/120.f);
    const auto events=world.contact_events();
    fyzz::test::compound_require(events.size()==1u && events[0].body0==floor &&
        events[0].body1==body && events[0].shape1==shape &&
        events[0].contact_count==2u && events[0].normal_impulse>0.0,
        "Horizontal capsule plane lost its two supporting contacts");
    const auto points=world.contact_event_points();
    const auto& a=points[events[0].point_offset];
    const auto& b=points[events[0].point_offset+1u];
    fyzz::test::compound_require(std::abs(a.separation+0.01f)<1.e-5f &&
        std::abs(b.separation+0.01f)<1.e-5f &&
        std::abs(std::abs(a.position.x-b.position.x)-1.5f)<1.e-5f,
        "Capsule plane witnesses do not span its axial segment");
    const auto state=world.body_state(body);
    const auto mass=world.body_mass_properties(body);
    const double expected_velocity=-0.5+events[0].normal_impulse*mass.inverse_mass;
    if(!(state.velocity.y>-0.5f &&
         std::abs(state.angular_velocity.z)<0.02f &&
         std::abs(state.velocity.x)<1.e-5f &&
         std::abs(state.velocity.z)<1.e-5f &&
         std::abs(state.velocity.y-expected_velocity)<2.e-4)) {
        throw std::runtime_error("Capsule normal response: velocity=("+
            std::to_string(state.velocity.x)+","+
            std::to_string(state.velocity.y)+","+
            std::to_string(state.velocity.z)+"), omega_z="+
            std::to_string(state.angular_velocity.z)+
            ", impulses=("+std::to_string(a.normal_impulse)+","+
            std::to_string(b.normal_impulse)+"), expected_vy="+
            std::to_string(expected_velocity));
    }
    world.set_body_pose(body,{0.f,4.f,0.f},{});
    world.step(1.f/120.f);
    fyzz::test::compound_require(world.contact_events().size()==1u &&
        world.contact_events()[0].kind==ContactEventKind::Lost,
        "Capsule plane separation lost its event");
}
}
int main() {
    try {
        fyzz::World native({.execution=fyzz::ExecutionMode::NativeCpu,.contact_notifications=true});
#if FYZZXYZZY_ENABLE_PHYSX_SOURCE
        fyzz::World reference({.execution=fyzz::ExecutionMode::ReferencePhysXCpu,.contact_notifications=true});
        auto* comparison=&reference;
#else
        fyzz::World* comparison=nullptr;
#endif
        verify_capsule_mass(native,comparison);
        verify_capsule_plane();
        fyzz::test::compound_mass_and_motion(native,comparison);
        fyzz::test::compound_contact_lifetimes(native,comparison);
        fyzz::test::compound_default_contact_response(native,comparison);
        fyzz::test::compound_joint_response(native,comparison);
        fyzz::test::fixed_joint_response(native,comparison);
        fyzz::test::spherical_joint_response(native,comparison);
        fyzz::test::revolute_joint_response(native,comparison);
        fyzz::test::prismatic_joint_response(native,comparison);
        fyzz::test::compound_plane_box_device_pcm(native,nullptr);
        fyzz::test::compound_plane_sphere_device_pcm(native,nullptr);
        std::cout<<"compound rigid smoke: passed\n";
        return 0;
    }catch(const std::exception& error) {
        std::cerr<<"compound rigid smoke: "<<error.what()<<'\n';
        return 1;
    }
}
