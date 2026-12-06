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
void verify_rounded_casts(World& world,BodyId body,ShapeId shape);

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
    verify_rounded_casts(world,body,shape);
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
void verify_rounded_casts(World& world,BodyId body,ShapeId shape) {
    const auto cast=[&](Vec3 center,float radius,Vec3 direction,float limit) {
        return world.sweep_sphere(center,radius,direction,limit);
    };
    auto hit=cast({-3.f,0.f,0.f},0.5f,{8.f,0.f,0.f},10.f);
    require(hit && hit->body==body && hit->shape==shape && !hit->initial_overlap,
        "Sphere cast lost face or attachment");
    near(hit->distance,1.5f,1.e-5f,"Sphere face cast distance");
    near(hit->position.x,-1.f,1.e-5f,"Sphere face target position");
    near(hit->normal.x,-1.f,1.e-5f,"Sphere face cast normal");
    require(!cast({-3.f,0.f,0.f},0.5f,{1.f,0.f,0.f},1.49f),
        "Sphere cast exceeded range");
    require(!cast({-3.f,0.f,0.f},0.5f,{-1.f,0.f,0.f},10.f),
        "Sphere cast moving away hit");

    hit=cast({-3.f,1.3f,0.f},0.5f,{1.f,0.f,0.f},10.f);
    require(hit && !hit->initial_overlap,"Rounded edge cast missed");
    near(hit->distance,1.6f,1.e-5f,"Rounded edge cast distance");
    near(hit->normal.x,-0.8f,1.e-5f,"Rounded edge normal x");
    near(hit->normal.y,0.6f,1.e-5f,"Rounded edge normal y");
    near(hit->position.x,-1.f,1.e-5f,"Rounded edge witness x");
    near(hit->position.y,1.f,1.e-5f,"Rounded edge witness y");

    hit=cast({-3.f,1.25f,1.25f},0.5f,{1.f,0.f,0.f},10.f);
    require(hit && !hit->initial_overlap,"Rounded vertex cast missed");
    near(hit->distance,2.f-std::sqrt(0.125f),1.e-5f,"Rounded vertex cast distance");
    near(hit->normal.x,-std::sqrt(0.5f),1.e-5f,"Rounded vertex normal x");
    near(hit->normal.y,0.5f,1.e-5f,"Rounded vertex normal y");
    near(hit->normal.z,0.5f,1.e-5f,"Rounded vertex normal z");
    require(!cast({-3.f,1.4f,1.4f},0.5f,{1.f,0.f,0.f},10.f),
        "Expanded bounds reported a false rounded vertex hit");

    hit=cast({-3.f,1.5f,0.f},0.5f,{1.f,0.f,0.f},10.f);
    require(hit && !hit->initial_overlap,"Grazing edge tangency missed");
    near(hit->distance,2.f,1.e-5f,"Grazing edge entry");
    near(hit->normal.y,1.f,1.e-5f,"Grazing edge normal");

    hit=cast({1.3f,1.3f,0.f},0.5f,{1.f,0.f,0.f},10.f);
    require(hit && hit->initial_overlap,"Initial rounded overlap missed");
    near(hit->distance,0.f,1.e-6f,"Initial sweep distance");
    near(hit->position.x,1.3f,1.e-6f,"Initial sweep starting center");
    near(hit->normal.x,-1.f,1.e-6f,"Initial sweep normal");

    auto overlaps=world.overlap_capsule({-3.f,1.3f,0.f},{3.f,1.3f,0.f},0.5f);
    require(overlaps.size()==1u && overlaps[0].body==body &&
        overlaps[0].shape==shape,"Capsule middle segment overlap missed");
    require(world.overlap_capsule({-3.f,1.4f,1.4f},{3.f,1.4f,1.4f},0.5f).empty(),
        "Capsule segment reported a false rounded corner overlap");
    require(world.overlap_capsule({-3.f,0.f,0.f},{-1.5f,0.f,0.f},0.5f).size()==1u,
        "Capsule end tangency missed");
    require(world.overlap_capsule({},{},0.1f).size()==1u,
        "Degenerate capsule failed sphere overlap");
}
void verify_sphere_casts() {
    World world({.execution=ExecutionMode::NativeCpu});
    const auto body=world.create_static_body({});
    const auto box=world.attach_box_shape(body,{1.f,1.f,1.f});
    verify_rounded_casts(world,body,box);
    world.detach_shape(box);

    constexpr float s=0.7071067811865475f;
    const auto rotated=world.attach_box_shape(
        body,{1.f,0.5f,0.25f},{{4.f,2.f,0.f},{0.f,0.f,s,s}});
    auto hit=world.sweep_sphere({4.f,-2.f,0.f},0.25f,{0.f,1.f,0.f},10.f);
    require(hit && hit->shape==rotated,"Rotated attachment sweep missed");
    near(hit->distance,2.75f,1.e-5f,"Rotated attachment sweep distance");
    near(hit->normal.y,-1.f,1.e-5f,"Rotated attachment sweep normal");
    world.set_shape_query_enabled(rotated,false);
    require(!world.sweep_sphere({4.f,-2.f,0.f},0.25f,{0.f,1.f,0.f},10.f),
        "Sweep returned a query-disabled shape");
    require(world.overlap_capsule({4.f,-2.f,0.f},{4.f,5.f,0.f},0.25f).empty(),
        "Capsule overlap returned a query-disabled shape");

    const auto sphere=world.attach_sphere_shape(body,1.f,{{5.f,0.f,0.f},{}});
    const auto nearer=world.attach_sphere_shape(body,0.5f,{{2.f,0.f,0.f},{}});
    hit=world.sweep_sphere({},0.5f,{1.f,0.f,0.f},10.f);
    require(hit && hit->shape==nearer,"Sphere sweep lost closest shape");
    near(hit->distance,1.f,1.e-6f,"Closest sphere sweep distance");
    near(hit->position.x,1.5f,1.e-6f,"Closest sphere target point");
    world.detach_shape(nearer);
    world.set_shape_simulation_enabled(sphere,false);
    hit=world.sweep_sphere({},0.5f,{1.f,0.f,0.f},10.f);
    require(hit && hit->shape==sphere,"Simulation flag disabled sphere sweep");
    near(hit->distance,3.5f,1.e-6f,"Sphere sweep after retirement");
    hit=world.sweep_sphere({-10000.f,0.f,0.f},0.5f,{1.e-30f,0.f,0.f},20000.f);
    require(hit && hit->shape==sphere,"Distant sphere cast missed");
    near(hit->distance,10003.5f,0.001f,"Distant sphere cast distance");

    world.remove_body(body);
    const auto floor=world.add_static_floor(1.f);
    hit=world.sweep_sphere({0.f,4.f,0.f},0.5f,{0.f,-1.f,0.f},10.f);
    require(hit && hit->body==floor,"Sphere sweep missed floor");
    near(hit->distance,2.5f,1.e-6f,"Sphere floor sweep distance");
    near(hit->position.y,1.f,1.e-6f,"Sphere floor target point");
    near(hit->normal.y,1.f,1.e-6f,"Sphere floor sweep normal");
    require(!world.sweep_sphere({0.f,4.f,0.f},0.5f,{1.f,0.f,0.f},10.f),
        "Parallel sphere sweep hit separated floor");
    hit=world.sweep_sphere({0.f,-4.f,0.f},0.5f,{0.f,1.f,0.f},10.f);
    require(hit && hit->initial_overlap,"Floor half-space sweep lost initial overlap");
    require(world.overlap_capsule({0.f,3.f,0.f},{0.f,1.5f,0.f},0.5f).size()==1u,
        "Capsule floor tangency missed");
    require(world.overlap_capsule({0.f,3.f,0.f},{0.f,1.51f,0.f},0.5f).empty(),
        "Separated capsule overlapped floor");
}
void verify_slanted_convex_cast() {
    constexpr std::array<Vec3,4> vertices{{
        {0,0,0},{1,0,0},{0,1,0},{0,0,1}}};
    constexpr std::array<ConvexTriangle,4> triangles{{
        {0,2,1},{0,1,3},{0,3,2},{1,2,3}}};
    World world({.execution=ExecutionMode::NativeCpu});
    const auto body=world.create_static_body({});
    const auto shape=world.attach_convex_shape(body,cook_convex_mesh(vertices,triangles));
    const auto hit=world.sweep_sphere({1.f,1.f,1.f},0.1f,{-1.f,-1.f,-1.f},3.f);
    require(hit && hit->shape==shape && !hit->initial_overlap,
        "Slanted convex face cast missed");
    near(hit->distance,2.f/std::sqrt(3.f)-0.1f,1.e-5f,"Slanted convex sweep distance");
    near(hit->normal.x,1.f/std::sqrt(3.f),1.e-5f,"Slanted convex face normal");
    near(hit->position.x,1.f/3.f,1.e-5f,"Slanted convex witness x");
    near(hit->position.y,1.f/3.f,1.e-5f,"Slanted convex witness y");
    near(hit->position.z,1.f/3.f,1.e-5f,"Slanted convex witness z");
    require(!world.sweep_sphere({0.8f,0.8f,2.f},0.1f,{0.f,0.f,-1.f},4.f),
        "Convex cast crossed only the enclosing AABB");
}
void verify_capsule_targets() {
    World world({.execution=ExecutionMode::NativeCpu});
    const auto body=world.create_static_body({});
    const auto shape=world.attach_capsule_shape(body,0.5f,1.f);
    auto ray=world.raycast({-3.f,0.f,0.f},{1.f,0.f,0.f},10.f);
    require(ray && ray->shape==shape,"Capsule axial ray missed");
    near(ray->distance,1.5f,1.e-5f,"Capsule end-cap ray distance");
    near(ray->normal.x,-1.f,1.e-5f,"Capsule end-cap ray normal");
    ray=world.raycast({0.f,-3.f,0.f},{0.f,1.f,0.f},10.f);
    require(ray && ray->shape==shape,"Capsule side ray missed");
    near(ray->distance,2.5f,1.e-5f,"Capsule cylinder ray distance");
    near(ray->normal.y,-1.f,1.e-5f,"Capsule cylinder ray normal");
    require(!world.raycast({1.4f,-3.f,0.4f},{0.f,1.f,0.f},10.f),
        "Capsule ray hit only the enclosing bounds");
    auto sweep=world.sweep_sphere({0.f,-3.f,0.f},0.25f,{0.f,1.f,0.f},10.f);
    require(sweep && sweep->shape==shape,"Swept sphere missed capsule cylinder");
    near(sweep->distance,2.25f,1.e-5f,"Capsule cylinder sweep distance");
    near(sweep->position.y,-0.5f,1.e-5f,"Capsule cylinder sweep witness");
    sweep=world.sweep_sphere({-3.f,0.f,0.f},0.25f,{1.f,0.f,0.f},10.f);
    require(sweep && sweep->shape==shape,"Swept sphere missed capsule cap");
    near(sweep->distance,1.25f,1.e-5f,"Capsule cap sweep distance");
    near(sweep->position.x,-1.5f,1.e-5f,"Capsule cap sweep witness");
    require(world.overlap_sphere({0.f,0.75f,0.f},0.25f).size()==1u,
        "Capsule side tangency missed");
    require(world.overlap_sphere({1.4f,0.4f,0.f},0.05f).empty(),
        "Capsule end-cap false overlap");
    require(world.overlap_capsule({0.f,-2.f,0.f},{0.f,2.f,0.f},0.2f).size()==1u,
        "Crossing capsule axes failed overlap");
    require(world.overlap_capsule({-1.f,0.8f,0.f},{1.f,0.8f,0.f},0.25f).empty(),
        "Separated parallel capsules overlapped");

    constexpr float q=0.7071067811865475f;
    world.set_shape_local_pose(shape,{{4.f,2.f,0.f},{0.f,0.f,q,q}});
    ray=world.raycast({4.f,-2.f,0.f},{0.f,1.f,0.f},10.f);
    require(ray && ray->shape==shape,"Rotated capsule ray missed");
    near(ray->distance,2.5f,1.e-5f,"Rotated capsule cap distance");
    world.set_shape_simulation_enabled(shape,false);
    require(world.overlap_sphere({4.f,2.f,0.f},0.1f).size()==1u,
        "Simulation-disabled capsule lost queries");
    world.set_shape_query_enabled(shape,false);
    require(world.overlap_sphere({4.f,2.f,0.f},0.1f).empty(),
        "Query-disabled capsule remained visible");
    world.detach_shape(shape);
    require(!world.raycast({4.f,-2.f,0.f},{0.f,1.f,0.f},10.f),
        "Retired capsule remained visible");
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
    rejected=false;
    try {world.sweep_sphere({},0.5f,{},10.f);}
    catch(const std::invalid_argument&) {rejected=true;}
    require(rejected,"Zero sweep direction admitted");
    rejected=false;
    try {world.sweep_sphere({},0.5f,{1.f,0.f,0.f},0.f);}
    catch(const std::invalid_argument&) {rejected=true;}
    require(rejected,"Zero sweep distance admitted");
    rejected=false;
    try {world.overlap_capsule({},{std::numeric_limits<float>::infinity(),0.f,0.f},0.5f);}
    catch(const std::invalid_argument&) {rejected=true;}
    require(rejected,"Nonfinite capsule endpoint admitted");
}
}
int main() {
    verify_boxes_and_attachment_poses();
    verify_sphere_flags_and_lifetime();
    verify_closest_shape();
    verify_planes();
    verify_cooked_convex();
    verify_sphere_overlap();
    verify_sphere_casts();
    verify_slanted_convex_cast();
    verify_capsule_targets();
    verify_input_validation();
}
