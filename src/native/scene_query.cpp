// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

#include "native/scene.h"
#include "native/primitive_geometry.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>

namespace fyzz::native {
namespace {

float dot(Vec3 a,Vec3 b) noexcept {
    return a.x*b.x+a.y*b.y+a.z*b.z;
}
Vec3 subtract(Vec3 a,Vec3 b) noexcept {
    return {a.x-b.x,a.y-b.y,a.z-b.z};
}
Vec3 add_scaled(Vec3 a,Vec3 b,float distance) noexcept {
    return {a.x+b.x*distance,a.y+b.y*distance,a.z+b.z*distance};
}
Vec3 negate(Vec3 a) noexcept {
    return {-a.x,-a.y,-a.z};
}
Vec3 cross(Vec3 a,Vec3 b) noexcept {
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
Vec3 rotate(Quat q,Vec3 v) noexcept {
    const Vec3 u{q.x,q.y,q.z};
    const Vec3 c=cross(u,v);
    const Vec3 t{2.f*c.x,2.f*c.y,2.f*c.z};
    const Vec3 d=cross(u,t);
    return {v.x+q.w*t.x+d.x,
            v.y+q.w*t.y+d.y,
            v.z+q.w*t.z+d.z};
}
Vec3 rotate_inverse(Quat q,Vec3 v) noexcept {
    return rotate({-q.x,-q.y,-q.z,q.w},v);
}
struct LocalHit {
    float distance=0.f;
    Vec3 normal{};
};

// Intersect an inward half-space using the source geometry's exact
// supporting planes; no enlarged SAP bounds or contact offsets enter queries.
bool clip_plane(Vec3 normal,float distance,
                Vec3 origin,Vec3 direction,
                float& entry,float& exit,Vec3& entry_normal) noexcept {
    const float signed_distance=distance-dot(normal,origin);
    const float slope=dot(normal,direction);
    if(slope==0.f)return signed_distance>=0.f;
    const float t=signed_distance/slope;
    if(slope<0.f) {
        if(t>entry) {
            entry=t;
            entry_normal=normal;
        }
    } else {
        exit=std::min(exit,t);
    }
    return entry<=exit;
}

std::optional<LocalHit> ray_box(
    Vec3 origin,Vec3 direction,Vec3 half,float limit) noexcept {
    float entry=0.f,exit=limit;
    Vec3 normal=negate(direction);
    if(!clip_plane({1.f,0.f,0.f},half.x,origin,direction,entry,exit,normal) ||
       !clip_plane({-1.f,0.f,0.f},half.x,origin,direction,entry,exit,normal) ||
       !clip_plane({0.f,1.f,0.f},half.y,origin,direction,entry,exit,normal) ||
       !clip_plane({0.f,-1.f,0.f},half.y,origin,direction,entry,exit,normal) ||
       !clip_plane({0.f,0.f,1.f},half.z,origin,direction,entry,exit,normal) ||
       !clip_plane({0.f,0.f,-1.f},half.z,origin,direction,entry,exit,normal))
        return std::nullopt;
    return LocalHit{entry,normal};
}

std::optional<LocalHit> ray_convex(
    Vec3 origin,Vec3 direction,const ConvexMesh& mesh,float limit) noexcept {
    float entry=0.f,exit=limit;
    Vec3 normal=negate(direction);
    for(const ConvexFace& face:mesh.faces())
        if(!clip_plane(face.normal,face.distance,
            origin,direction,entry,exit,normal))
            return std::nullopt;
    return LocalHit{entry,normal};
}

std::optional<LocalHit> ray_sphere(
    Vec3 origin,Vec3 direction,float radius,float limit) noexcept {
    const float c=dot(origin,origin)-radius*radius;
    if(c<=0.f)return LocalHit{0.f,negate(direction)};
    const float b=dot(origin,direction);
    if(b>=0.f)return std::nullopt;
    // Project first: b*b-c subtracts nearly equal large values for
    // a distant small sphere and can erase its radius in float arithmetic.
    const Vec3 closest=add_scaled(origin,direction,-b);
    const float radial_square=radius*radius-dot(closest,closest);
    if(radial_square<0.f)return std::nullopt;
    const float distance=-b-std::sqrt(radial_square);
    if(!(distance>=0.f) || distance>limit)return std::nullopt;
    const Vec3 point=add_scaled(origin,direction,distance);
    const float length=std::sqrt(dot(point,point));
    if(!(length>0.f))return std::nullopt;
    return LocalHit{distance,{point.x/length,point.y/length,point.z/length}};
}
// Query distances and quadratic roots can lose small feature radii when
// the cast starts far from the target. Use wider scalar intermediates
// without changing the authored geometry or simulation representation.
struct QueryVec {
    double x,y,z;
    double operator[](unsigned i) const noexcept {
        return i==0u?x:i==1u?y:z;
    }
};

QueryVec query_vec(Vec3 v) noexcept {return {v.x,v.y,v.z};}
Vec3 narrow_vec(QueryVec v) noexcept {
    return {float(v.x),float(v.y),float(v.z)};
}
QueryVec operator+(QueryVec a,QueryVec b) noexcept {
    return {a.x+b.x,a.y+b.y,a.z+b.z};
}
QueryVec operator-(QueryVec a,QueryVec b) noexcept {
    return {a.x-b.x,a.y-b.y,a.z-b.z};
}
QueryVec operator*(QueryVec a,double s) noexcept {
    return {a.x*s,a.y*s,a.z*s};
}
double dot(QueryVec a,QueryVec b) noexcept {
    return a.x*b.x+a.y*b.y+a.z*b.z;
}
QueryVec cross(QueryVec a,QueryVec b) noexcept {
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
bool finite(QueryVec v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}
QueryVec unit(QueryVec v) noexcept {
    return v*(1.0/std::sqrt(dot(v,v)));
}
QueryVec rotate_query(Quat q,QueryVec v) noexcept {
    const QueryVec u{q.x,q.y,q.z};
    const double inverse_norm=1.0/(dot(u,u)+double(q.w)*q.w);
    const auto t=cross(u,v)*(2.0*inverse_norm);
    return v+t*q.w+cross(u,t);
}

QueryVec nearest_box(QueryVec p,QueryVec half) noexcept {
    return {std::clamp(p.x,-half.x,half.x),
            std::clamp(p.y,-half.y,half.y),
            std::clamp(p.z,-half.z,half.z)};
}
QueryVec nearest_capsule_axis(QueryVec p,double half_height) noexcept {
    return {std::clamp(p.x,-half_height,half_height),0.0,0.0};
}
struct QueryHit {
    double distance;
    QueryVec normal;
};

bool cast_bounds(QueryVec o,QueryVec d,QueryVec low,QueryVec high,
                 double radius,double limit) noexcept {
    double entry=0.0,exit=limit;
    for(unsigned axis=0u;axis<3u;++axis) {
        const double lo=low[axis]-radius,hi=high[axis]+radius;
        if(d[axis]==0.0 || limit==0.0) {
            if(o[axis]<lo || o[axis]>hi)return false;
            continue;
        }
        double a=(lo-o[axis])/d[axis],b=(hi-o[axis])/d[axis];
        if(a>b)std::swap(a,b);
        entry=std::max(entry,a);
        exit=std::min(exit,b);
        if(entry>exit)return false;
    }
    return true;
}

double segment_distance_squared(QueryVec p,QueryVec a,QueryVec b) noexcept {
    const auto e=b-a,v=p-a;
    const double length=dot(e,e);
    const double t=length>0.0?std::clamp(dot(v,e)/length,0.0,1.0):0.0;
    const auto delta=v-e*t;
    return dot(delta,delta);
}

struct PolyhedronView {
    std::span<const Vec3> vertices;
    std::span<const ConvexFace> faces;
    std::span<const std::uint32_t> indices;

    QueryVec vertex(std::uint32_t index) const noexcept {
        return query_vec(vertices[index]);
    }
    QueryVec anchor(const ConvexFace& face) const noexcept {
        return vertex(indices[face.first_index]);
    }
    bool contains_projection(const ConvexFace& face,QueryVec normal,
                             QueryVec p) const noexcept {
        for(std::uint32_t i=0u;i<face.index_count;++i) {
            const auto a=vertex(indices[face.first_index+i]);
            const auto b=vertex(indices[face.first_index+(i+1u)%face.index_count]);
            if(dot(normal,cross(b-a,p-a))<0.0)return false;
        }
        return true;
    }
    bool overlaps(QueryVec p,double radius) const noexcept {
        bool outside=false;
        for(const auto& face:faces) {
            const double distance=dot(unit(query_vec(face.normal)),p-anchor(face));
            if(distance>radius)return false;
            outside|=distance>0.0;
        }
        if(!outside)return true;
        for(const auto& face:faces) {
            const auto n=unit(query_vec(face.normal));
            if(std::abs(dot(n,p-anchor(face)))>radius)continue;
            if(contains_projection(face,n,p))return true;
            for(std::uint32_t i=0u;i<face.index_count;++i) {
                const auto a=vertex(indices[face.first_index+i]);
                const auto b=vertex(indices[face.first_index+(i+1u)%face.index_count]);
                if(segment_distance_squared(p,a,b)<=radius*radius)return true;
            }
        }
        return false;
    }
};

// Project onto the ray before solving for the entry root to avoid
// subtracting two large squared distances for a distant small feature.
std::optional<QueryHit> ball_entry(
    QueryVec o,QueryVec d,double radius,double limit) noexcept {
    if(dot(o,o)<=radius*radius)return QueryHit{0.0,d*(-1.0)};
    const double a=dot(d,d);
    const double b=dot(o,d);
    if(!(a>0.0) || b>=0.0)return std::nullopt;
    const double t=-b/a;
    const auto closest=o+d*t;
    const double radial=radius*radius-dot(closest,closest);
    if(radial<0.0)return std::nullopt;
    const double offset=std::sqrt(radial/a);
    const double entry=t-offset;
    if(entry<0.0 || entry>limit)return std::nullopt;
    return QueryHit{entry,unit(closest-d*offset)};
}

std::optional<QueryHit> cast_capsule(
    QueryVec o,QueryVec d,double half_height,double radius,double limit) noexcept {
    const auto nearest=nearest_capsule_axis(o,half_height);
    const auto gap=o-nearest;
    if(dot(gap,gap)<=radius*radius)return QueryHit{0.0,d*(-1.0)};
    if(limit==0.0)return std::nullopt;
    std::optional<QueryHit> hit;
    const auto accept=[&](QueryHit candidate) {
        if(!hit || candidate.distance<hit->distance) {
            hit=candidate;
            limit=candidate.distance;
        }
    };
    const auto side=ball_entry({0.0,o.y,o.z},{0.0,d.y,d.z},radius,limit);
    if(side && side->distance>0.0 &&
       std::abs(o.x+d.x*side->distance)<=half_height)
        accept(*side);
    for(const double x:{-half_height,half_height})
        if(const auto cap=ball_entry(o-QueryVec{x,0.0,0.0},d,radius,limit))
            accept(*cap);
    return hit;
}

std::optional<QueryHit> cast_polyhedron(
    PolyhedronView hull,QueryVec o,QueryVec d,double radius,double limit) noexcept {
    std::optional<QueryHit> hit;
    const auto accept=[&](double t,QueryVec normal) {
        if(t>=0.0 && t<=limit && (!hit || t<hit->distance)) {
            hit=QueryHit{t,normal};
            limit=t;
        }
    };
    // Face offsets, finite edge cylinders and vertex spheres form the
    // rounded convex boundary. Expanded planes alone do not form it.
    double entry=0.0,exit=limit;
    for(const auto& face:hull.faces) {
        const auto n=unit(query_vec(face.normal));
        const double speed=dot(n,d);
        const double separation=dot(n,o-hull.anchor(face))-radius;
        if(speed==0.0) {
            if(separation>0.0)return std::nullopt;
            continue;
        }
        const double t=-separation/speed;
        if(speed>0.0)exit=std::min(exit,t);
        else {
            entry=std::max(entry,t);
            if(t>=0.0 && t<=limit &&
               hull.contains_projection(face,n,o+d*t-n*radius))
                accept(t,n);
        }
        if(entry>exit)return std::nullopt;
    }
    limit=std::min(limit,exit);
    for(const auto& face:hull.faces)
        for(std::uint32_t i=0u;i<face.index_count;++i) {
            const auto ai=hull.indices[face.first_index+i];
            const auto bi=hull.indices[face.first_index+(i+1u)%face.index_count];
            // A closed outward-wound hull visits each edge in both directions.
            if(ai>=bi)continue;
            const auto a=hull.vertex(ai),e=hull.vertex(bi)-a;
            const double length=dot(e,e);
            if(!(length>0.0))continue;
            const auto v=o-a;
            const double along=dot(v,e)/length,rate=dot(d,e)/length;
            const auto radial=v-e*along,velocity=d-e*rate;
            const auto side=ball_entry(radial,velocity,radius,limit);
            if(side && side->distance>0.0) {
                const double u=along+rate*side->distance;
                if(u>=0.0 && u<=1.0)accept(side->distance,side->normal);
            }
        }
    for(const Vec3 v:hull.vertices)
        if(const auto vertex=ball_entry(o-query_vec(v),d,radius,limit))
            accept(vertex->distance,vertex->normal);
    return hit;
}

std::optional<QueryHit> cast_box(
    QueryVec o,QueryVec d,Vec3 half,double radius,double limit) noexcept {
    const auto h=query_vec(half);
    if(!cast_bounds(o,d,h*(-1.0),h,radius,limit))return std::nullopt;
    const auto outside=o-nearest_box(o,h);
    if(dot(outside,outside)<=radius*radius)return QueryHit{0.0,d*(-1.0)};
    if(limit==0.0)return std::nullopt;
    const std::array<Vec3,8> vertices{{
        {-half.x,-half.y,-half.z},{half.x,-half.y,-half.z},
        {half.x,half.y,-half.z},{-half.x,half.y,-half.z},
        {-half.x,-half.y,half.z},{half.x,-half.y,half.z},
        {half.x,half.y,half.z},{-half.x,half.y,half.z}}};
    constexpr std::array<ConvexFace,6> faces{{
        {{-1,0,0},0,0,4},{{1,0,0},0,4,4},
        {{0,-1,0},0,8,4},{{0,1,0},0,12,4},
        {{0,0,-1},0,16,4},{{0,0,1},0,20,4}}};
    constexpr std::array<std::uint32_t,24> indices{{
        0,4,7,3, 1,2,6,5, 0,1,5,4, 3,7,6,2, 0,3,2,1, 4,5,6,7}};
    return cast_polyhedron({vertices,faces,indices},o,d,radius,limit);
}

std::optional<QueryHit> cast_convex(
    QueryVec o,QueryVec d,const ConvexMesh& mesh,double radius,double limit) noexcept {
    if(!cast_bounds(o,d,query_vec(mesh.bounds_min()),query_vec(mesh.bounds_max()),
                    radius,limit))return std::nullopt;
    const PolyhedronView hull{mesh.vertices(),mesh.faces(),mesh.face_indices()};
    if(hull.overlaps(o,radius))return QueryHit{0.0,d*(-1.0)};
    if(limit==0.0)return std::nullopt;
    return cast_polyhedron(hull,o,d,radius,limit);
}

void validate_sphere(QueryVec center,float radius) {
    if(!finite(center) || !std::isfinite(radius) || !(radius>0.f))
        throw std::invalid_argument("Sphere query requires a finite center and positive radius");
}

} // namespace

PrimitivePointDistance point_distance_box(Vec3 point,Transform pose,Vec3 half) noexcept {
    const auto q=pose.orientation;
    const auto local=rotate_query({-q.x,-q.y,-q.z,q.w},
        query_vec(point)-query_vec(pose.position));
    const auto nearest=nearest_box(local,query_vec(half));
    const auto gap=local-nearest;
    return {dot(gap,gap),narrow_vec(query_vec(pose.position)+rotate_query(q,nearest))};
}
PrimitivePointDistance point_distance_rounded(
    Vec3 point,Transform pose,float radius,float half_height) noexcept {
    const auto q=pose.orientation;
    const auto local=rotate_query({-q.x,-q.y,-q.z,q.w},
        query_vec(point)-query_vec(pose.position));
    const auto core=nearest_capsule_axis(local,half_height);
    const auto gap=local-core;
    const double distance=std::sqrt(dot(gap,gap));
    if(distance<=radius)return {0.0,point};
    const double separation=distance-radius;
    const auto surface=core+gap*(double(radius)/distance);
    return {separation*separation,
            narrow_vec(query_vec(pose.position)+rotate_query(q,surface))};
}

struct Scene::QuerySphereCast {
    QueryVec origin;
    QueryVec direction;
    double radius;
    double limit;

    std::optional<QueryHit> against(const Shape& shape) const {
        const auto local_cast=[&](auto&& cast) {
            const auto q=shape.orientation;
            const Quat inverse{-q.x,-q.y,-q.z,q.w};
            const auto o=rotate_query(inverse,origin-query_vec(shape.position));
            const auto d=rotate_query(inverse,direction);
            auto hit=cast(o,d);
            if(hit && hit->distance>0.0)
                hit->normal=unit(rotate_query(q,hit->normal));
            return hit;
        };
        switch(shape.geometry) {
        case Geometry::Plane: {
            const double separation=origin.y-shape.position.y-radius;
            if(separation<=0.0)return QueryHit{0.0,direction*(-1.0)};
            if(direction.y>=0.0)return std::nullopt;
            const double t=-separation/direction.y;
            if(t>limit)return std::nullopt;
            return QueryHit{t,{0.0,1.0,0.0}};
        }
        case Geometry::Sphere:
            return ball_entry(origin-query_vec(shape.position),direction,
                              radius+shape.radius,limit);
        case Geometry::Capsule:
            return local_cast([&](QueryVec o,QueryVec d) {
                return cast_capsule(o,d,shape.capsule_half_height,
                                    radius+shape.radius,limit);
            });
        case Geometry::Box:
            return local_cast([&](QueryVec o,QueryVec d) {
                return cast_box(o,d,shape.half_extents,radius,limit);
            });
        case Geometry::Convex:
            return local_cast([&](QueryVec o,QueryVec d) {
                return cast_convex(o,d,*shape.convex,radius,limit);
            });
        }
        throw std::logic_error("Unsupported sphere cast geometry");
    }
};

void Scene::set_attached_shape_query_enabled(ShapeId id,bool enabled) {
    require_shape(id).query_shape_enabled=enabled;
}

std::optional<RaycastHit> Scene::raycast(
    Vec3 origin,Vec3 direction,float max_distance) const {
    const float direction_scale=std::max({
        std::abs(direction.x),std::abs(direction.y),std::abs(direction.z)});
    if(!std::isfinite(origin.x) || !std::isfinite(origin.y) ||
       !std::isfinite(origin.z) || !std::isfinite(direction.x) ||
       !std::isfinite(direction.y) || !std::isfinite(direction.z) ||
       !(direction_scale>0.f) || !std::isfinite(max_distance) ||
       !(max_distance>0.f))
        throw std::invalid_argument("Raycast requires finite origin, nonzero direction and positive range");

    // Normalize before squaring: every finite nonzero float direction is
    // valid, including magnitudes outside the range of a float dot product.
    direction={direction.x/direction_scale,direction.y/direction_scale,
               direction.z/direction_scale};
    const float length=std::sqrt(dot(direction,direction));
    direction={direction.x/length,direction.y/length,direction.z/length};
    std::optional<RaycastHit> closest;

    for(const ShapeId id:live_shape_ids_) {
        const Shape& shape=shapes_[id];
        if(!shape.query_shape_enabled)continue;
        const float limit=closest?closest->distance:max_distance;
        std::optional<LocalHit> local;

        if(shape.geometry==Geometry::Plane) {
            if(direction.y==0.f)continue;
            const float t=(shape.position.y-origin.y)/direction.y;
            if(t<0.f || t>limit)continue;
            const Vec3 normal=direction.y<0.f
                ?Vec3{0.f,1.f,0.f}:Vec3{0.f,-1.f,0.f};
            local=LocalHit{t,normal};
        } else {
            const Vec3 local_origin=rotate_inverse(
                shape.orientation,subtract(origin,shape.position));
            const Vec3 local_direction=rotate_inverse(shape.orientation,direction);
            switch(shape.geometry) {
            case Geometry::Box:
                local=ray_box(local_origin,local_direction,shape.half_extents,limit);
                break;
            case Geometry::Sphere:
                local=ray_sphere(local_origin,local_direction,shape.radius,limit);
                break;
            case Geometry::Capsule: {
                const auto hit=cast_capsule(query_vec(local_origin),
                    query_vec(local_direction),shape.capsule_half_height,
                    shape.radius,limit);
                if(hit)local=LocalHit{float(hit->distance),narrow_vec(hit->normal)};
                break;
            }
            case Geometry::Convex:
                if(cast_bounds(query_vec(local_origin),query_vec(local_direction),
                        query_vec(shape.convex->bounds_min()),
                        query_vec(shape.convex->bounds_max()),0.0,limit))
                    local=ray_convex(local_origin,local_direction,*shape.convex,limit);
                break;
            case Geometry::Plane:
                break;
            }
            if(local)
                local->normal=rotate(shape.orientation,local->normal);
        }
        if(!local || local->distance<0.f || local->distance>limit)
            continue;
        if(closest && (local->distance>closest->distance ||
           (local->distance==closest->distance && id>closest->shape)))
            continue;
        closest=RaycastHit{
            shape.body,id,add_scaled(origin,direction,local->distance),
            local->normal,local->distance};
    }
    return closest;
}
std::vector<OverlapHit> Scene::overlap_cast(const QuerySphereCast& cast) const {
    std::vector<OverlapHit> hits;
    for(const ShapeId id:live_shape_ids_) {
        const Shape& shape=shapes_[id];
        if(shape.query_shape_enabled && cast.against(shape))
            hits.push_back({shape.body,id});
    }
    return hits;
}

std::vector<OverlapHit> Scene::overlap_sphere(Vec3 center,float radius) const {
    validate_sphere(query_vec(center),radius);
    return overlap_cast({query_vec(center),{},radius,0.0});
}

std::vector<OverlapHit> Scene::overlap_capsule(Vec3 a,Vec3 b,float radius) const {
    validate_sphere(query_vec(a),radius);
    validate_sphere(query_vec(b),radius);
    const auto delta=query_vec(b)-query_vec(a);
    return overlap_cast({query_vec(a),delta,radius,dot(delta,delta)>0.0?1.0:0.0});
}

std::optional<SweepHit> Scene::sweep_sphere(
    Vec3 center,float radius,Vec3 direction,float max_distance) const {
    validate_sphere(query_vec(center),radius);
    const auto d=query_vec(direction);
    if(!finite(d) || !(dot(d,d)>0.0) || !std::isfinite(max_distance) ||
       !(max_distance>0.f))
        throw std::invalid_argument("Sphere sweep requires a finite nonzero direction and positive range");
    QuerySphereCast cast{query_vec(center),unit(d),radius,max_distance};
    std::optional<SweepHit> closest;
    for(const ShapeId id:live_shape_ids_) {
        const Shape& shape=shapes_[id];
        if(!shape.query_shape_enabled)continue;
        const auto hit=cast.against(shape);
        if(!hit || (closest && hit->distance==cast.limit && id>closest->shape))
            continue;
        cast.limit=hit->distance;
        const bool initial=hit->distance==0.0;
        const auto normal=initial?cast.direction*(-1.0):hit->normal;
        const auto point=initial?cast.origin:
            cast.origin+cast.direction*hit->distance-normal*cast.radius;
        closest=SweepHit{shape.body,id,narrow_vec(point),narrow_vec(normal),
                         float(hit->distance),initial};
    }
    return closest;
}

} // namespace fyzz::native
