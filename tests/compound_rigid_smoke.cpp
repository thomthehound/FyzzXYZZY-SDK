// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0
#include "capsule_cases.h"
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
    fyzz::World world({.execution=fyzz::ExecutionMode::NativeCpu,.contact_notifications=true});
    fyzz::test::capsule_plane(world);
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
