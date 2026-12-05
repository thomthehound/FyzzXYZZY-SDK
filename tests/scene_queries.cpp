// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

#include "fyzzxyzzy/convex.h"
#include "fyzzxyzzy/world.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

using namespace fyzz;
namespace {
void require(bool value,const char* message) {
    if(!value)throw std::runtime_error(message);
}
void near(float actual,float expected,float tolerance,const char* message) {
    require(std::isfinite(actual) && std::abs(actual-expected)<=tolerance,message);
}
void verify_boxes_and_attachment_poses() {
    World world({.execution=ExecutionMode::NativeCpu});
    const auto body=world.add_static_box({1.f,1.f,1.f},{0.f,0.f,0.f});
    auto hit=world.raycast({-3.f,0.f,0.f},{2.f,0.f,0.f},10.f);
    require(hit && hit->body==body,"Native scene box ray lost its body");
    near(hit->distance,2.f,1.e-5f,"Native box ray entry distance");
    near(hit->normal.x,-1.f,1.e-5f,"Native box ray normal");
    near(hit->position.x,-1.f,1.e-5f,"Native box ray position");
    for(const float magnitude:std::array{1.e-30f,1.e30f}) {
        hit=world.raycast({-3.f,0.f,0.f},{magnitude,0.f,0.f},10.f);
        require(hit && hit->body==body,
            "Finite nonzero ray direction lost the box");
        near(hit->distance,2.f,1.e-5f,
             "Ray direction scaling changed physical hit distance");
    }
    require(!world.raycast({-3.f,0.f,0.f},{1.f,0.f,0.f},1.99f),
        "Ray hit beyond its maximum distance");
    require(!world.raycast({-3.f,0.f,0.f},{-1.f,0.f,0.f},10.f),
        "Ray pointing away from a box hit it");
    hit=world.raycast({0.f,0.f,0.f},{1.f,0.f,0.f},10.f);
    require(hit.has_value(),"Ray starting inside box missed");
    near(hit->distance,0.f,1.e-6f,"Inside-box initial hit distance");
    near(hit->normal.x,-1.f,1.e-5f,"Inside-box initial hit normal");

    constexpr float s=0.7071067811865475f;
    const auto compound=world.create_static_body({{5.f,1.f,0.f},{0.f,0.f,s,s}});
    const auto attached=world.attach_box_shape(
        compound,{1.f,0.5f,0.5f},{{1.f,0.f,0.f},{}});
    hit=world.raycast({5.f,-2.f,0.f},{0.f,1.f,0.f},8.f);
    require(hit && hit->shape==attached && hit->body==compound,
        "Rotated compound attachment lost shape identity");
    near(hit->distance,3.f,1.e-4f,"Rotated compound box ray distance");
    near(hit->normal.y,-1.f,1.e-5f,"Rotated compound box ray normal");
    world.set_shape_local_pose(attached,{{2.f,0.f,0.f},{}});
    hit=world.raycast({5.f,-2.f,0.f},{0.f,1.f,0.f},8.f);
    require(hit && hit->shape==attached,"Moving compound shape lost query");
    near(hit->distance,4.f,1.e-4f,"Updated attachment pose not queried");
    world.set_body_pose(compound,{6.f,1.f,0.f},{0.f,0.f,s,s});
    hit=world.raycast({6.f,-2.f,0.f},{0.f,1.f,0.f},8.f);
    require(hit && hit->shape==attached,"Body pose edit lost query");
    near(hit->distance,4.f,1.e-4f,"Updated actor pose not queried");
}
void verify_sphere_flags_and_lifetime() {
    World world({.execution=ExecutionMode::NativeCpu});
    const auto body=world.create_static_body({});
    const auto shape=world.attach_sphere_shape(
        body,1.f,{{4.f,0.f,0.f},{}});
    auto hit=world.raycast({0.f,0.f,0.f},{1.f,0.f,0.f},10.f);
    require(hit && hit->shape==shape,"Attached sphere did not enter scene query");
    near(hit->distance,3.f,1.e-5f,"Sphere ray distance");
    near(hit->normal.x,-1.f,1.e-5f,"Sphere surface normal");
    const auto distant=world.raycast({-10000.f,0.f,0.f},{1.f,0.f,0.f},20000.f);
    require(distant && distant->shape==shape,"Distant sphere ray missed");
    near(distant->distance,10003.f,0.001f,
         "Distant sphere ray lost its physical radius");

    world.set_shape_simulation_enabled(shape,false);
    require(world.raycast({0.f,0.f,0.f},{1.f,0.f,0.f},10.f).has_value(),
        "Simulation flag incorrectly disabled scene query");
    world.set_shape_query_enabled(shape,false);
    require(!world.raycast({0.f,0.f,0.f},{1.f,0.f,0.f},10.f),
        "Query-disabled attachment remained visible");
    world.set_shape_query_enabled(shape,true);
    require(world.raycast({0.f,0.f,0.f},{1.f,0.f,0.f},10.f).has_value(),
        "Query-enabled attachment was not readmitted");
    world.detach_shape(shape);
    require(!world.raycast({0.f,0.f,0.f},{1.f,0.f,0.f},10.f),
        "Retired shape was returned by scene query");
}
void verify_closest_shape() {
    World world({.execution=ExecutionMode::NativeCpu});
    const auto farther=world.create_static_body({});
    const auto far_shape=world.attach_sphere_shape(
        farther,1.f,{{5.f,0.f,0.f},{}});
    const auto closer=world.create_static_body({});
    const auto near_shape=world.attach_sphere_shape(
        closer,0.5f,{{2.f,0.f,0.f},{}});
    auto hit=world.raycast({},{1.f,0.f,0.f},10.f);
    require(hit && hit->shape==near_shape && hit->body==closer,
        "Raycast did not choose nearest attached geometry");
    near(hit->distance,1.5f,1.e-5f,"Closest ray distance");
    world.set_shape_query_enabled(near_shape,false);
    hit=world.raycast({},{1.f,0.f,0.f},10.f);
    require(hit && hit->shape==far_shape && hit->body==farther,
        "Query flag did not expose next closest shape");
    near(hit->distance,4.f,1.e-5f,"Next closest ray distance");
    world.detach_shape(far_shape);
    require(!world.raycast({},{1.f,0.f,0.f},10.f),
        "Retired closest shape remained visible");
}
void verify_planes() {
    World world({.execution=ExecutionMode::NativeCpu});
    const auto floor=world.add_static_floor(1.f);
    auto hit=world.raycast({0.f,3.f,0.f},{0.f,-1.f,0.f},10.f);
    require(hit && hit->body==floor,"Floor ray lost plane actor");
    near(hit->distance,2.f,1.e-5f,"Floor ray distance");
    near(hit->normal.y,1.f,1.e-5f,"Floor ray normal from above");
    hit=world.raycast({0.f,-1.f,0.f},{0.f,1.f,0.f},10.f);
    require(hit.has_value(),"Floor ray from below missed");
    near(hit->distance,2.f,1.e-5f,"Floor ray from below distance");
    near(hit->normal.y,-1.f,1.e-5f,"Floor ray normal from below");
    require(!world.raycast({0.f,3.f,0.f},{1.f,0.f,0.f},10.f),
        "Parallel ray hit an infinite plane");
}
void verify_cooked_convex() {
    constexpr std::array<Vec3,8> vertices{{
        {99.f,-1.f,-1.f},{101.f,-1.f,-1.f},
        {101.f,1.f,-1.f},{99.f,1.f,-1.f},
        {99.f,-1.f,1.f},{101.f,-1.f,1.f},
        {101.f,1.f,1.f},{99.f,1.f,1.f}}};
    constexpr std::array<ConvexTriangle,12> triangles{{
        {0,2,1},{0,3,2},{4,5,6},{4,6,7},
        {0,1,5},{0,5,4},{3,7,6},{3,6,2},
        {0,4,7},{0,7,3},{1,2,6},{1,6,5}}};
    const auto mesh=cook_convex_mesh(vertices,triangles);
    World world({.execution=ExecutionMode::NativeCpu});
    const auto body=world.create_static_body({{-100.f,0.f,0.f},{}});
    const auto shape=world.attach_convex_shape(body,mesh);
    auto hit=world.raycast({-3.f,0.f,0.f},{1.f,0.f,0.f},10.f);
    require(hit && hit->body==body && hit->shape==shape,
        "Cooked convex ray lost geometry or attachment");
    near(hit->distance,2.f,1.e-4f,"Cooked convex face ray distance");
    near(hit->normal.x,-1.f,1.e-5f,"Cooked convex ray normal");
    require(!world.raycast({-3.f,3.f,0.f},{1.f,0.f,0.f},10.f),
        "Cooked convex exterior ray produced a hit");
    hit=world.raycast({0.f,0.f,0.f},{0.f,0.f,1.f},10.f);
    require(hit.has_value(),"Inside convex ray missed");
    near(hit->distance,0.f,1.e-6f,"Inside convex hit distance");
    near(hit->normal.z,-1.f,1.e-5f,"Inside convex hit normal");
    const auto contains=[&](Vec3 center,float radius) {
        const auto hits=world.overlap_sphere(center,radius);
        return hits.size()==1u && hits[0].body==body && hits[0].shape==shape;
    };
    require(contains({0.f,0.f,0.f},0.1f),"Sphere inside convex missed");
    require(contains({1.5f,0.f,0.f},0.5f),"Convex face tangency missed");
    require(!contains({1.4f,1.4f,0.f},0.5f),"Expanded convex planes reported a false edge overlap");
    require(contains({1.3f,1.3f,0.f},0.5f),"Convex edge overlap missed");
    require(!contains({1.3f,1.3f,1.3f},0.5f),"Convex corner false overlap");
    require(contains({1.25f,1.25f,1.25f},0.5f),"Convex vertex overlap missed");
}
void verify_sphere_overlap() {
    World world({.execution=ExecutionMode::NativeCpu});
    const auto body=world.create_static_body({});
    const auto box=world.attach_box_shape(body,{1.f,1.f,1.f});
    const auto sphere=world.attach_sphere_shape(body,0.5f,{{2.f,0.f,0.f},{}});
    const auto has=[](const auto& hits,ShapeId shape) {
        return std::any_of(hits.begin(),hits.end(),[&](const auto& h) {
            return h.shape==shape;
        });
    };
    auto hits=world.overlap_sphere({1.25f,0.f,0.f},0.5f);
    require(hits.size()==2u && has(hits,box) && has(hits,sphere) &&
        hits[0].body==body && hits[1].body==body,"Compound overlap lost shape identity");
    require(world.overlap_sphere({1.4f,1.4f,0.f},0.5f).empty(),
        "Box corner overlap used inflated bounds");
    world.set_shape_simulation_enabled(box,false);
    require(has(world.overlap_sphere({},0.25f),box),"Simulation flag excluded query shape");
    world.set_shape_query_enabled(box,false);
    require(world.overlap_sphere({},0.25f).empty(),"Disabled query shape remained visible");
    world.set_shape_query_enabled(box,true);
    constexpr float s=0.7071067811865475f;
    world.set_shape_local_pose(box,{{4.f,0.f,0.f},{0.f,0.f,s,s}});
    require(world.overlap_sphere({},0.25f).empty(),"Overlap used stale shape pose");
    require(has(world.overlap_sphere({4.f,0.f,0.f},0.25f),box),"Moved box overlap missed");
    world.detach_shape(box);
    require(world.overlap_sphere({4.f,0.f,0.f},0.25f).empty(),"Detached box remained visible");
    world.remove_body(body);
    require(world.overlap_sphere({2.f,0.f,0.f},0.25f).empty(),"Retired actor remained visible");
    const auto floor=world.add_static_floor(1.f);
    hits=world.overlap_sphere({0.f,1.5f,0.f},0.5f);
    require(hits.size()==1u && hits[0].body==floor,"Floor tangency missed");
    require(world.overlap_sphere({0.f,1.51f,0.f},0.5f).empty(),"Separated floor overlap");
    require(world.overlap_sphere({0.f,-5.f,0.f},0.1f).size()==1u,"Floor solid half-space missed");
    bool rejected=false;
    try {world.overlap_sphere({},0.f);}
    catch(const std::invalid_argument&) {rejected=true;}
    require(rejected,"Zero overlap radius admitted");
    rejected=false;
    try {world.overlap_sphere({0.f,std::numeric_limits<float>::infinity(),0.f},1.f);}
    catch(const std::invalid_argument&) {rejected=true;}
    require(rejected,"Nonfinite overlap center admitted");
}
void verify_input_validation() {
    World world({.execution=ExecutionMode::NativeCpu});
    bool rejected=false;
    try {world.raycast({},{},10.f);}
    catch(const std::invalid_argument&) {rejected=true;}
    require(rejected,"Zero ray direction not rejected");
    rejected=false;
    try {world.raycast({},{1.f,0.f,0.f},0.f);}
    catch(const std::invalid_argument&) {rejected=true;}
    require(rejected,"Zero ray distance not rejected");
    rejected=false;
    try {
        world.raycast({},{1.f,std::numeric_limits<float>::quiet_NaN(),0.f},10.f);
    } catch(const std::invalid_argument&) {rejected=true;}
    require(rejected,"Nonfinite ray direction not rejected");
}
}
int main() {
    verify_boxes_and_attachment_poses();
    verify_sphere_flags_and_lifetime();
    verify_closest_shape();
    verify_planes();
    verify_cooked_convex();
    verify_sphere_overlap();
    verify_input_validation();
}
