// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "fyzzxyzzy/world.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace fyzz::test::dense {
inline constexpr float radius=0.5f,spacing=0.99f,dt=1.f/120.f;
inline constexpr unsigned warmup=4u;

inline unsigned width_for(std::string_view scenario) {
    if(scenario=="hardware_dense_smoke")return 3u;
    if(scenario=="hardware_dense_1k")return 10u;
    if(scenario=="hardware_dense_10k")return 22u;
    if(scenario=="hardware_dense_100k")return 46u;
    throw std::invalid_argument("Unknown dense contact workload");
}
inline unsigned sample_count(unsigned width) {
    return width<=3u?4u:width<=10u?48u:16u;
}
inline double square(double v) {return v*v;}
inline double length_squared(Vec3 v) {
    return square(v.x)+square(v.y)+square(v.z);
}
inline void require(bool valid,const char* error) {
    if(!valid)throw std::runtime_error(error);
}
struct Quality {
    std::size_t active=0,near_pairs=0,overlap_pairs=0,largest=0;
    double max_penetration=0,rms_penetration=0,max_wall_penetration=0;
    double kinetic_per_mass=0,potential_per_mass=0;
};

// Geometry-derived diagnostics are independent of contact publication and
// solver ordering. Evaluate outside measured steps using a unit-width grid.
inline Quality observe(World& world,const std::vector<BodyId>& ids,float half) {
    Quality result;
    const auto count=ids.size();
    const double cutoff=2.0*radius+0.04;
    const auto width=static_cast<unsigned>(std::ceil(2.0*half/cutoff))+3u;
    const auto cell_count=std::size_t(width)*width*width;
    const auto key=[width](unsigned x,unsigned y,unsigned z) {
        return (std::size_t(z)*width+y)*width+x;
    };
    std::vector<std::vector<std::size_t>> cells(cell_count);
    std::vector<Vec3> points;
    points.reserve(count);
    std::vector<std::size_t> parent(count),sizes(count,1u);
    std::iota(parent.begin(),parent.end(),0u);
    const auto root=[&](std::size_t i) {
        while(parent[i]!=i) {parent[i]=parent[parent[i]];i=parent[i];}
        return i;
    };
    double sum_squared_penetration=0;
    for(const auto id:ids) {
        const auto s=world.body_state(id);
        require(std::isfinite(length_squared(s.position)) &&
                std::isfinite(length_squared(s.velocity)) &&
                std::isfinite(length_squared(s.angular_velocity)) &&
                std::isfinite(square(s.orientation.x)+square(s.orientation.y)+
                              square(s.orientation.z)+square(s.orientation.w)),
                "Dense contact published nonfinite state");
        const auto wall=std::max({std::abs(double(s.position.x)),
            std::abs(double(s.position.y)),std::abs(double(s.position.z))})+radius-half;
        result.max_wall_penetration=std::max(result.max_wall_penetration,wall);
        require(wall<0.25,"Dense contact escaped the confinement");
        result.active+=!s.sleeping;
        result.kinetic_per_mass+=0.5*length_squared(s.velocity)+
            0.2*radius*radius*length_squared(s.angular_velocity);
        result.potential_per_mass+=9.81*(double(s.position.y)+half);
        const auto coordinate=[&](float v) {
            const auto c=static_cast<int>(std::floor((double(v)+half)/cutoff))+1;
            require(c>=1 && c<static_cast<int>(width)-1,
                    "Dense contact escaped the diagnostic grid");
            return c;
        };
        const int x=coordinate(s.position.x),y=coordinate(s.position.y),
                  z=coordinate(s.position.z);
        const auto i=points.size();
        for(int dz=-1;dz<=1;++dz)
            for(int dy=-1;dy<=1;++dy)
                for(int dx=-1;dx<=1;++dx)
                    for(const auto j:cells[key(x+dx,y+dy,z+dz)]) {
                        const auto p=points[j];
                        const double d2=square(double(p.x)-s.position.x)+
                            square(double(p.y)-s.position.y)+square(double(p.z)-s.position.z);
                        if(d2>cutoff*cutoff)continue;
                        ++result.near_pairs;
                        auto a=root(i),b=root(j);
                        if(a!=b) {
                            if(sizes[a]<sizes[b])std::swap(a,b);
                            parent[b]=a;
                            sizes[a]+=sizes[b];
                        }
                        const double penetration=2.0*radius-std::sqrt(d2);
                        if(penetration>0) {
                            ++result.overlap_pairs;
                            result.max_penetration=std::max(result.max_penetration,penetration);
                            sum_squared_penetration+=square(penetration);
                        }
                    }
        cells[key(x,y,z)].push_back(i);
        points.push_back(s.position);
    }
    for(std::size_t i=0;i<count;++i)
        if(parent[i]==i)result.largest=std::max(result.largest,sizes[i]);
    if(result.overlap_pairs)
        result.rms_penetration=std::sqrt(sum_squared_penetration/result.overlap_pairs);
    result.kinetic_per_mass/=double(count);
    result.potential_per_mass/=double(count);
    return result;
}
inline void publish_quality(std::string_view scenario,std::string_view executor,
                            std::string_view phase,unsigned count,const Quality& q) {
    std::cout<<"FYZZXYZZY_METRIC suite=dense_quality scenario="<<scenario
             <<" executor="<<executor<<" phase="<<phase<<" bodies="<<count
             <<" active="<<q.active<<" near_pairs="<<q.near_pairs
             <<" overlap_pairs="<<q.overlap_pairs<<" largest_near_component="<<q.largest
             <<" max_penetration="<<q.max_penetration
             <<" rms_penetration="<<q.rms_penetration
             <<" max_wall_penetration="<<q.max_wall_penetration
             <<" kinetic_per_mass="<<q.kinetic_per_mass
             <<" potential_per_mass="<<q.potential_per_mass<<'\n';
}

inline void run(World& world,std::string_view scenario,std::string_view executor,
                bool gpu_dy=false,bool device_admission=false) {
    const unsigned width=width_for(scenario);
    const unsigned count=width*width*width;
    const unsigned measured=sample_count(width);
    const float origin=0.5f*spacing*float(width-1u);
    const float half=origin+radius-0.005f;
    Material material{};
    material.restitution=0.f;
    const auto wall=[&](Vec3 extents,Vec3 center) {
        const auto body=world.create_static_body({center,{}});
        const auto shape=world.attach_box_shape(body,extents);
        world.set_shape_material(shape,material);
        world.set_shape_offsets(shape,0.02f,0.f);
    };
    for(float sign:{-1.f,1.f}) {
        const float c=sign*(half+0.5f);
        wall({0.5f,half+1.f,half+1.f},{c,0.f,0.f});
        wall({half+1.f,0.5f,half+1.f},{0.f,c,0.f});
        wall({half+1.f,half+1.f,0.5f},{0.f,0.f,c});
    }
    std::vector<BodyId> ids;
    ids.reserve(count);
    RigidBodyDynamics dynamics{};
    dynamics.position_iterations=8u;
    dynamics.velocity_iterations=2u;
    dynamics.angular_damping=0.f;
    for(unsigned z=0;z<width;++z)
        for(unsigned y=0;y<width;++y)
            for(unsigned x=0;x<width;++x) {
                const auto body=world.create_dynamic_body(
                    {{spacing*float(x)-origin,spacing*float(y)-origin,
                      spacing*float(z)-origin},{}});
                const auto shape=world.attach_sphere_shape(body,radius);
                world.set_shape_material(shape,material);
                world.set_shape_offsets(shape,0.02f,0.f);
                world.update_mass_properties(body,1.f);
                world.set_body_dynamics(body,dynamics);
                world.set_body_velocity(body,{0.08f*(y%2u?1.f:-1.f),
                    0.04f*(z%2u?1.f:-1.f),0.08f*(x%2u?1.f:-1.f)});
                ids.push_back(body);
            }
    const auto initial=observe(world,ids,half);
    require(initial.largest==count &&
            initial.near_pairs==std::size_t(3u)*width*width*(width-1u),
            "Dense contact initial lattice is not one connected assembly");
    publish_quality(scenario,executor,"initial",count,initial);
    std::cout<<"FYZZXYZZY_METRIC suite=dense_config scenario="<<scenario
             <<" executor="<<executor<<" bodies="<<count<<" dt="<<dt
             <<" position_iterations=8 velocity_iterations=2"
             <<" warmup_frames="<<warmup<<" measured_frames="<<measured<<'\n';
    for(unsigned frame=0;frame<warmup;++frame)world.step(dt);
    const auto before=observe(world,ids,half);
    publish_quality(scenario,executor,"warmed",count,before);
    std::vector<double> timings;
    timings.reserve(measured);
    for(unsigned frame=0;frame<measured;++frame) {
        const auto tick=std::chrono::steady_clock::now();
        world.step(dt);
        timings.push_back(std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-tick).count());
    }
    const auto after=observe(world,ids,half);
    publish_quality(scenario,executor,"final",count,after);
    const bool sustained=before.active>=count/2u && after.active>=count/2u &&
        before.largest>=count/2u && after.largest>=count/2u &&
        before.near_pairs>=count && after.near_pairs>=count;
    std::cout<<"FYZZXYZZY_METRIC suite=dense_validity scenario="<<scenario
             <<" executor="<<executor<<" sustained="<<sustained<<'\n';
    require(sustained,"Dense workload did not sustain active connected contacts");
    for(std::size_t i=0;i<timings.size();++i)
        std::cout<<"FYZZXYZZY_METRIC suite=hardware_step scenario="<<scenario
                 <<" executor="<<executor<<" bodies="<<count<<" gpu_dy="<<gpu_dy
                 <<" device_admission="<<device_admission
                 <<" sample="<<i<<" step_ms="<<timings[i]<<'\n';
}
}
