// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "compound_rigid_cases.h"
#include "fyzzxyzzy/convex.h"

namespace fyzz::test {
inline constexpr std::array<Vec3,8> unit_cube_vertices{{
    {-1,-1,-1},{1,-1,-1},{1,1,-1},{-1,1,-1},
    {-1,-1,1},{1,-1,1},{1,1,1},{-1,1,1}}};
inline constexpr std::array<ConvexTriangle,12> unit_cube_faces{{
    {0,2,1},{0,3,2},{4,5,6},{4,6,7},
    {0,1,5},{0,5,4},{3,7,6},{3,6,2},
    {0,4,7},{0,7,3},{1,2,6},{1,6,5}}};
inline void capsule_near(double a,double b,double tolerance,const char* message) {
    compound_require(std::isfinite(a)&&std::abs(a-b)<tolerance,message);
}
inline void capsule_contact_matrix(World& world,bool cooked) {
    const auto mesh=cooked?cook_convex_mesh(unit_cube_vertices,unit_cube_faces):nullptr;
    const auto fixed_box=world.add_static_box({1.f,1.f,1.f},{});
    const auto fixed_hull=world.create_static_body({{6.f,0.f,0.f},{}});
    if(mesh)world.attach_convex_shape(fixed_hull,mesh);
    else world.attach_box_shape(fixed_hull,{1.f,1.f,1.f});
    const auto fixed_sphere=world.add_static_sphere(0.5f,{12.f,0.f,0.f});
    const auto fixed_capsule=world.create_static_body({{18.f,0.f,0.f},{}});
    world.attach_capsule_shape(fixed_capsule,0.5f,0.75f);
    constexpr float q=0.7071067811865475f;
    const auto parallel_capsule=world.create_static_body({{24.f,0.f,0.f},{}});
    world.attach_capsule_shape(parallel_capsule,0.5f,0.75f);
    const auto embedded_box=world.add_static_box({1.f,1.f,1.f},{30.f,0.f,0.f});
    const auto end_sphere=world.add_static_sphere(0.5f,{36.f,0.f,0.f});
    const auto end_capsule=world.create_static_body({{42.f,0.f,0.f},{}});
    world.attach_capsule_shape(end_capsule,0.5f,0.75f);
    const std::array<BodyId,8> supports{
        fixed_box,fixed_hull,fixed_sphere,fixed_capsule,parallel_capsule,embedded_box,
        end_sphere,end_capsule};
    std::array<BodyId,8> moving{};
    std::array<ShapeId,8> shapes{};
    for(unsigned i=0u;i<moving.size();++i) {
        const float y=i<2u?1.4f:(i==5u?0.9f:i>=6u?0.8f:0.85f);
        const float x=6.f*float(i)+(i>=6u?1.05f:0.f);
        moving[i]=world.create_dynamic_body({{x,y,0.f},{}});
        const Quat orientation=i==3u?Quat{0.f,q,0.f,q}:Quat{};
        shapes[i]=i==7u?world.attach_sphere_shape(moving[i],0.5f):
            world.attach_capsule_shape(moving[i],0.5f,0.75f,{{},orientation});
        world.update_mass_properties(moving[i],1.f);
        RigidBodyDynamics dynamics{};
        dynamics.gravity_enabled=false;
        dynamics.position_iterations=24u;
        world.set_body_dynamics(moving[i],dynamics);
        world.set_body_velocity(moving[i],{0.f,-0.5f,0.f});
    }
    world.step(1.f/120.f);
    const auto events=world.contact_events();
    const auto points=world.contact_event_points();
    compound_require(events.size()==moving.size(),"Capsule finite pair contact count");
    for(unsigned i=0u;i<moving.size();++i) {
        const auto event=std::find_if(events.begin(),events.end(),[&](const auto& e) {
            return e.body0==supports[i] && e.body1==moving[i];
        });
        compound_require(event!=events.end() && event->shape1==shapes[i] &&
            event->kind==ContactEventKind::Found && event->contact_count>0u,
            "Capsule finite pair lost manager identity");
        const auto& point=points[event->point_offset];
        if(i>=6u) {
            const double distance=std::sqrt(0.3*0.3+0.8*0.8);
            compound_require(event->contact_count==1u,
                "Capsule end contact did not produce one witness");
            capsule_near(point.separation,distance-1.0,0.02,
                "Capsule end penetration");
            capsule_near(std::abs(point.normal.x),0.3/distance,0.02,
                "Capsule end axial normal");
            capsule_near(std::abs(point.normal.y),0.8/distance,0.02,
                "Capsule end radial normal");
        }else {
            capsule_near(point.separation,i<2u?-0.1:(i==5u?-0.6:-0.15),0.02,
                "Capsule finite pair penetration");
            compound_require(std::abs(point.normal.y)>0.95f,
                "Capsule finite pair lost contact normal");
        }
        compound_require(event->normal_impulse>0.0,
            "Capsule finite pair lost Dy response");
        if(i<2u || i==4u) {
            compound_require(event->contact_count==2u,
                "Capsule face or parallel pair collapsed its contact span");
            const auto& other=points[event->point_offset+1u];
            capsule_near(std::abs(point.position.x-other.position.x),1.5,0.005,
                "Capsule manifold lost its axial span");
            capsule_near(other.separation,point.separation,0.005,
                "Capsule manifold endpoint separation");
        }
    }
    world.detach_shape(shapes[2]);
    world.set_body_position(moving[3],{18.f,5.f,0.f});
    world.step(1.f/120.f);
    unsigned lost=0u;
    for(const auto& event:world.contact_events())
        if(event.kind==ContactEventKind::Lost &&
           (event.body1==moving[2] || event.body1==moving[3]))++lost;
    compound_require(lost==2u,"Capsule pair retirement lost its contact transition");
}

inline void capsule_plane(World& world) {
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
    compound_require(events.size()==1u && events[0].body0==floor &&
        events[0].body1==body && events[0].shape1==shape &&
        events[0].contact_count==2u && events[0].normal_impulse>0.0,
        "Horizontal capsule plane lost its two supporting contacts");
    const auto points=world.contact_event_points();
    const auto& a=points[events[0].point_offset];
    const auto& b=points[events[0].point_offset+1u];
    compound_require(std::abs(a.separation+0.01f)<1.e-5f &&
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
    compound_require(world.contact_events().size()==1u &&
        world.contact_events()[0].kind==ContactEventKind::Lost,
        "Capsule plane separation lost its event");
    world.remove_body(body);
    world.remove_body(floor);
}
}
